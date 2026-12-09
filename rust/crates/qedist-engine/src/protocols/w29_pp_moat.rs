//! Wave 29 PP-Track #1 (`+ppmoat`): Zero-trust auto-detected disjoint check-family
//! sequential residual moat packing (`PP-MultiMoat`, Theorems `PP-MM.1..PP-MM.4`)
//! + exact `Lock-0` dead-site deduction + 9-counter exact `FibD4`.
//!
//! 100% pure scalar integer Rust: zero `#[target_feature]`, zero forbidden ISA,
//! zero heap allocations per DFS node, 100% node-stateless (`nodes(T) == nodes(1)`).

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::csr::CsrCode;

const END: u16 = u16::MAX;
const MAX_CHECKS: usize = 2048;
const MAX_GROUPS: usize = 8;
pub const MAX_PAIRS: usize = 15;

#[derive(Clone, Copy, Debug)]
struct PpEdge {
    nbr: u16, // END means SINK
    site: u16,
}

#[derive(Clone, Debug)]
struct PpPairGraph {
    a: usize,
    b: usize,
    split: u16,
    v_off: Vec<u16>,
    v_edges: Vec<PpEdge>,
}

#[derive(Clone, Debug)]
pub struct PpDisjointFams {
    pub n: usize,
    pub m: usize,
    pub nw: usize,
    pub groups: Vec<Vec<u16>>,
    /// `slot[r] = (family_idx, local_idx)` or `(u8::MAX, END)` if check `r` is uncovered.
    slot: Vec<(u8, u16)>,
    /// `owner[f][q] = local_idx` in `groups[f]` or `END`.
    owner: Vec<Vec<u16>>,
    /// Per-family bitmask (`nw` words) of sites `q < n` NOT covered by `groups[f]` (for `O(nw)` `FibD4`).
    uncovered_mask: Vec<Vec<u64>>,
    pairs: Vec<PpPairGraph>,
    /// Wave 29 PP-Track #2 (`+pp2s87`): verified post-moat `R H = A P` parity-quotient table.
    pub s87: Option<PpMoatS87>,
}

fn shape(n: usize, rows: &[Vec<u16>]) -> bool {
    n > 0
        && n < END as usize
        && (2..=MAX_CHECKS).contains(&rows.len())
        && rows.iter().all(|r| !r.is_empty() && r.len() <= 10)
        && rows.iter().flatten().all(|&q| (q as usize) < n)
}

fn mass(rows: &[Vec<u16>], g: &[u16]) -> usize {
    g.iter().map(|&r| rows[r as usize].len()).sum()
}

fn covered(n: usize, rows: &[Vec<u16>], g: &[u16]) -> bool {
    if g.is_empty() {
        return false;
    }
    let mut used = vec![false; n];
    let mut total = 0usize;
    for &r in g {
        for &q in &rows[r as usize] {
            if std::mem::replace(&mut used[q as usize], true) {
                return false;
            }
            total += 1;
        }
    }
    total * 2 >= n
}

impl PpDisjointFams {
    /// Zero-trust constructor: verifies every group is non-empty, pairwise check-disjoint,
    /// pairwise site-disjoint within each group, and builds pair graphs.
    pub fn checked(
        n: usize,
        rows: &[Vec<u16>],
        groups: Vec<Vec<u16>>,
        limit: usize,
    ) -> Option<Self> {
        Self::checked_with_ties(n, rows, groups, limit, false)
    }

    pub(crate) fn checked_with_ties(
        n: usize,
        rows: &[Vec<u16>],
        groups: Vec<Vec<u16>>,
        limit: usize,
        low_sink_ties: bool,
    ) -> Option<Self> {
        if !shape(n, rows) || !(2..=MAX_GROUPS).contains(&groups.len()) || limit == 0 {
            return None;
        }
        let m = rows.len();
        let nw = n.div_ceil(64);
        let mut slot = vec![(u8::MAX, END); m];
        let mut owner = vec![vec![END; n]; groups.len()];
        let mut uncovered_mask = vec![vec![0u64; nw]; groups.len()];

        for (a, g) in groups.iter().enumerate() {
            if g.is_empty() {
                return None;
            }
            for (j, &r) in g.iter().enumerate() {
                let ru = r as usize;
                if ru >= m || slot[ru].0 != u8::MAX {
                    return None;
                }
                slot[ru] = (a as u8, u16::try_from(j).ok()?);
                for &q in &rows[ru] {
                    if std::mem::replace(&mut owner[a][q as usize], j as u16) != END {
                        return None;
                    }
                }
            }
            for q in 0..n {
                if owner[a][q] == END {
                    uncovered_mask[a][q >> 6] |= 1u64 << (q & 63);
                }
            }
        }

        let mut order = Vec::new();
        for a in 0..groups.len() {
            for b in (a + 1)..groups.len() {
                let mut both = 0usize;
                let mut either = 0usize;
                for q in 0..n {
                    let x = owner[a][q] != END;
                    let y = owner[b][q] != END;
                    both += usize::from(x && y);
                    either += usize::from(x || y);
                }
                let second = if low_sink_ties {
                    n - (either - both)
                } else {
                    either
                };
                order.push((Reverse(both), Reverse(second), a, b));
            }
        }
        order.sort_unstable();

        let mut pairs = Vec::new();
        for (_, _, a, b) in order.into_iter().take(limit.min(MAX_PAIRS)) {
            let split = u16::try_from(groups[a].len()).ok()?;
            let mut edges = Vec::with_capacity(mass(rows, &groups[a]) + mass(rows, &groups[b]));
            let mut off = Vec::with_capacity(groups[a].len() + groups[b].len() + 1);
            off.push(0u16);
            for (side, other) in [(a, b), (b, a)] {
                for &r in &groups[side] {
                    for &q in &rows[r as usize] {
                        let v = owner[other][q as usize];
                        let nbr = if v == END || side == b { v } else { split + v };
                        edges.push(PpEdge { nbr, site: q });
                    }
                    off.push(u16::try_from(edges.len()).ok()?);
                }
            }
            pairs.push(PpPairGraph {
                a,
                b,
                split,
                v_off: off,
                v_edges: edges,
            });
        }
        if pairs.is_empty() {
            return None;
        }
        Some(Self {
            n,
            m,
            nw,
            groups,
            slot,
            owner,
            uncovered_mask,
            pairs,
            s87: None,
        })
    }

    pub fn num_pairs(&self) -> usize {
        self.pairs.len()
    }

    #[cfg(test)]
    pub(crate) fn bbc3_group_count(&self) -> usize {
        self.groups.len()
    }
}

/// Wave 29 BB-Track #3 (`+bbc3`: `BB-CosetMoat.1`): startup-local conflict bitset row (`m <= 2048`).
pub(crate) type ConflictRow = [u64; 32];

fn fill_conflicts(n: usize, rows: &[Vec<u16>], adj: &mut [ConflictRow]) -> bool {
    const M: usize = 2048;
    const NONE: u16 = u16::MAX;
    if n > 2 * M || rows.len() > M || adj.len() < rows.len() {
        return false;
    }
    adj[..rows.len()].fill([0; 32]);
    let mut head = [NONE; 2 * M];
    let mut next = [NONE; 10 * M];
    for (r, row) in rows.iter().enumerate() {
        if row.is_empty() || row.len() > 10 {
            return false;
        }
        for (i, &q) in row.iter().enumerate() {
            let q = q as usize;
            if q >= n {
                return false;
            }
            let mut e = head[q];
            while e != NONE {
                let s = e as usize / 10;
                if s == r {
                    return false;
                }
                adj[r][s / 64] |= 1u64 << (s % 64);
                adj[s][r / 64] |= 1u64 << (r % 64);
                e = next[e as usize];
            }
            let id = 10 * r + i;
            next[id] = head[q];
            head[q] = id as u16;
        }
    }
    true
}

fn bbc3_groups(n: usize, rows: &[Vec<u16>], labels: &[u16], count: usize) -> Vec<Vec<u16>> {
    let mut out = vec![Vec::new(); count];
    for (r, &g) in labels.iter().enumerate() {
        out[g as usize].push(r as u16);
    }
    out.retain(|g| !g.is_empty() && covered(n, rows, g));
    out.sort_unstable_by_key(|g| (Reverse(mass(rows, g)), g[0]));
    out.truncate(MAX_GROUPS);
    out
}

fn dynamic_groups(n: usize, rows: &[Vec<u16>], adj: &[ConflictRow]) -> Vec<Vec<u16>> {
    let m = rows.len();
    let nw = m.div_ceil(64);
    let mut left = [0u64; 32];
    for r in 0..m {
        left[r / 64] |= 1u64 << (r % 64);
    }
    let mut out = Vec::new();
    for _ in 0..16 {
        if out.len() == MAX_GROUPS || left[..nw].iter().all(|&w| w == 0) {
            break;
        }
        let mut avail = left;
        let mut deg = [0u16; 2048];
        for r in 0..m {
            if avail[r / 64] & (1u64 << (r % 64)) == 0 {
                continue;
            }
            deg[r] = (0..nw)
                .map(|w| (avail[w] & adj[r][w]).count_ones() as u16)
                .sum();
        }

        let mut group = Vec::new();
        loop {
            let mut best = None;
            for (w, &mask) in avail[..nw].iter().enumerate() {
                let mut a = mask;
                while a != 0 {
                    let r = 64 * w + a.trailing_zeros() as usize;
                    a &= a - 1;
                    let key = (deg[r], Reverse(rows[r].len()), r);
                    if best.map_or(true, |v| key < v) {
                        best = Some(key);
                    }
                }
            }
            let Some((_, _, r)) = best else { break };
            group.push(r as u16);
            let rb = 1u64 << (r % 64);
            left[r / 64] &= !rb;
            let mut removed = [0u64; 32];
            for w in 0..nw {
                let self_bit = if w == r / 64 { rb } else { 0 };
                removed[w] = avail[w] & (adj[r][w] | self_bit);
                avail[w] &= !removed[w];
            }
            for (w, &mask) in removed[..nw].iter().enumerate() {
                let mut a = mask;
                while a != 0 {
                    let u = 64 * w + a.trailing_zeros() as usize;
                    a &= a - 1;
                    for j in 0..nw {
                        let mut v = adj[u][j] & avail[j];
                        while v != 0 {
                            let s = 64 * j + v.trailing_zeros() as usize;
                            v &= v - 1;
                            deg[s] -= 1;
                        }
                    }
                }
            }
        }
        if covered(n, rows, &group) {
            group.sort_unstable();
            out.push(group);
        }
    }
    out
}

fn cyclic_colors(x: &[u16], y: &[u16], k: usize, dx: usize, dy: usize) -> Option<Vec<u16>> {
    let mut c = vec![u16::MAX; x.len()];
    let mut q = Vec::with_capacity(x.len());
    c[0] = 0;
    q.push(0usize);
    let mut i = 0;
    while i < q.len() {
        let r = q[i];
        i += 1;
        for (p, d) in [(x, dx), (y, dy)] {
            let s = p[r] as usize;
            let want = ((c[r] as usize + d) % k) as u16;
            if c[s] == u16::MAX {
                c[s] = want;
                q.push(s);
            } else if c[s] != want {
                return None;
            }
        }
    }
    (q.len() == x.len()).then_some(c)
}

fn bbc3_score(f: &PpDisjointFams) -> Vec<(usize, Reverse<usize>)> {
    f.pairs
        .iter()
        .map(|p| {
            let sinks = p.v_edges.iter().filter(|e| e.nbr == END).count();
            let both = (p.v_edges.len() - sinks) / 2;
            (both, Reverse(sinks))
        })
        .collect()
}

/// Wave 29 BB-Track #3 (`+bbc3`: `BB-CosetMoat.1`): subgroup check-orbit families + diagonal
/// cyclic colorings + dynamic MIS with minimum-`SINK` tie-breaking (`low_sink_ties = true`).
pub(crate) fn build_pp_disjoint_fams_w29(
    n: usize,
    rows: &[Vec<u16>],
    geo: &super::w29_bb_fib64::Geometry,
    limit: usize,
    adj: &mut [ConflictRow],
    legacy: Option<PpDisjointFams>,
) -> Option<PpDisjointFams> {
    if !shape(n, rows) || limit == 0 || !fill_conflicts(n, rows, adj) {
        return legacy;
    }
    let mut best = legacy;
    let mut score = best.as_ref().map(bbc3_score);
    let mut tried = std::collections::BTreeSet::new();
    let mut offer = |mut groups: Vec<Vec<u16>>| {
        if groups.len() < 2 {
            return;
        }
        for g in &mut groups {
            g.sort_unstable();
        }
        groups.sort_unstable();
        if !tried.insert(groups.clone()) {
            return;
        }
        let Some(f) = PpDisjointFams::checked_with_ties(n, rows, groups, limit, true) else {
            return;
        };
        let s = bbc3_score(&f);
        let wins = match (&score, &best) {
            (Some(old), Some(prev)) => s > *old || (s == *old && f.groups < prev.groups),
            _ => true,
        };
        if wins {
            score = Some(s);
            best = Some(f);
        }
    };

    for p in &geo.parts {
        offer(bbc3_groups(n, rows, &p.check, p.j));
    }
    for (i, a) in geo.actions.iter().enumerate() {
        for b in &geo.actions[..i] {
            for k in 2..=MAX_GROUPS {
                for dx in 0..k {
                    for dy in 0..k {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if let Some(c) = cyclic_colors(&a.check, &b.check, k, dx, dy) {
                            offer(bbc3_groups(n, rows, &c, k));
                        }
                    }
                }
            }
        }
    }
    offer(dynamic_groups(n, rows, adj));
    best
}

/// Hook A widened entry gate strictly under `+pp2radar` (`0` cost at `wt <= 4`).
/// Preserves every legacy Hook A call via `gap2 <= 28 || (pp2radar && radar_extra_a(...))`.
#[inline]
pub fn radar_extra_a(max_row: usize, wt: usize, eff_b: i64, gap2: i64) -> bool {
    if wt < 5 || eff_b < 0 || gap2 < 0 {
        return false;
    }
    let first = if max_row <= 6 { 8 } else { 6 };
    let cap = if (first..=10).contains(&wt) {
        2 * eff_b
    } else if max_row <= 6 {
        48
    } else if max_row <= 8 {
        36
    } else {
        28
    };
    gap2 <= cap
}

/// Exact integer Moat-Radar wake decision (zero rounding, works on any denominator `c = scale * d`).
/// Fires strictly when clean `S18-Cut` would skip (`raw_gap4 > legacy_cap4`) AND Hook A's surviving
/// moat slack `c * eff_b - total_ticks` is within `c * limit` (`10` for `w<=6`, `4` for `w>=9 && b<24`, else `6`).
#[inline]
pub fn radar_wake(
    max_row: usize,
    eff_b: i64,
    c: i64,
    total_ticks: i64,
    raw_gap4: i64,
    legacy_cap4: i64,
) -> bool {
    if eff_b < 0 || c <= 0 || raw_gap4 <= legacy_cap4 {
        return false;
    }
    let slack = c * eff_b - total_ticks;
    let limit = if max_row <= 6 {
        10
    } else if max_row >= 9 && eff_b < 24 {
        4
    } else {
        6
    };
    slack >= 0 && slack <= c * limit
}

#[derive(Clone, Debug)]
pub enum PpS87RhsSource {
    /// Verified `code.s87_*`: `v0 = state.s87_syn` directly (`O(1)`!).
    CodeS87Syn,
    /// Verified family-incidence quotient `R H = A P`: solve `A v0 = R s` from `fam_parity_mask: u8`.
    FamRref {
        piv_rows: Vec<(u8, u8)>, // (pivot_group_col, family_row_comb_mask)
        zero_rcombs: Vec<u8>,    // dependent family_row_comb_masks (must evaluate to 0!)
    },
}

#[derive(Clone, Debug)]
pub struct PpMoatS87 {
    pub k: usize,              // 2..=16
    pub rank: usize,           // k - log2(kernel.len())
    pub group_of: Vec<u8>,     // length n, values in 0..k
    pub kernel: Vec<u16>,      // length 1..=256 (exact power of 2, verified A z = 0)
    pub rhs_src: PpS87RhsSource,
}

impl PpMoatS87 {
    /// Build zero-trust family-incidence quotient from `PpDisjointFams` and CSR rows (`R H = A P`).
    pub fn from_fams(fams: &PpDisjointFams, rows: &[Vec<u16>]) -> Option<Self> {
        let n = fams.n;
        let j_fams = fams.groups.len();
        if !(2..=MAX_GROUPS).contains(&j_fams) {
            return None;
        }
        let mut sig = vec![0u8; n];
        for (a, g) in fams.groups.iter().enumerate() {
            let bit = 1u8 << a;
            for &r in g {
                for &q in &rows[r as usize] {
                    sig[q as usize] ^= bit;
                }
            }
        }
        let mut sigs = sig.clone();
        sigs.sort_unstable();
        sigs.dedup();
        let k = sigs.len();
        if !(2..=16).contains(&k) {
            return None;
        }
        let mut group_of = vec![0u8; n];
        for q in 0..n {
            group_of[q] = sigs.binary_search(&sig[q]).ok()? as u8;
        }
        let mut a_rows = vec![0u16; j_fams];
        for (gi, &s) in sigs.iter().enumerate() {
            for a in 0..j_fams {
                if ((s >> a) & 1) != 0 {
                    a_rows[a] |= 1u16 << gi;
                }
            }
        }
        // Zero-trust verification of `R H = A P` on EVERY site `0..n` (including zero-signature sites!).
        for a in 0..j_fams {
            for q in 0..n {
                let lhs = (sig[q] >> a) & 1;
                let rhs = ((a_rows[a] >> group_of[q]) & 1) as u8;
                if lhs != rhs {
                    return None;
                }
            }
        }
        // Exact GF(2) RREF on `a_rows` tracking family-row combination masks `rcomb[a]: u8`.
        let mut mat = a_rows.clone();
        let mut rcomb: Vec<u8> = (0..j_fams).map(|a| 1u8 << a).collect();
        let mut piv_rows: Vec<(u8, u8)> = Vec::new();
        let mut is_piv_col = [false; 16];
        let mut row_ptr = 0usize;
        for col in 0..k {
            let bit = 1u16 << col;
            let Some(rel) = (row_ptr..j_fams).find(|&r| (mat[r] & bit) != 0) else {
                continue;
            };
            mat.swap(row_ptr, rel);
            rcomb.swap(row_ptr, rel);
            for r in 0..j_fams {
                if r != row_ptr && (mat[r] & bit) != 0 {
                    mat[r] ^= mat[row_ptr];
                    rcomb[r] ^= rcomb[row_ptr];
                }
            }
            is_piv_col[col] = true;
            row_ptr += 1;
        }
        let rank = row_ptr;
        let nullity = k - rank;
        if rank == 0 || nullity > 8 {
            return None;
        }
        for r in 0..rank {
            let pcol = mat[r].trailing_zeros() as u8;
            piv_rows.push((pcol, rcomb[r]));
        }
        let mut zero_rcombs = Vec::new();
        for r in rank..j_fams {
            debug_assert_eq!(mat[r], 0);
            zero_rcombs.push(rcomb[r]);
        }
        let mut basis: Vec<u16> = Vec::with_capacity(nullity);
        for fcol in 0..k {
            if is_piv_col[fcol] {
                continue;
            }
            let mut v = 1u16 << fcol;
            for r in 0..rank {
                if ((mat[r] >> fcol) & 1) != 0 {
                    let pcol = mat[r].trailing_zeros() as usize;
                    v |= 1u16 << pcol;
                }
            }
            basis.push(v);
        }
        let ker_len = 1usize << nullity;
        let mut kernel = Vec::with_capacity(ker_len);
        kernel.push(0u16);
        for &bvec in &basis {
            let cur = kernel.len();
            for i in 0..cur {
                kernel.push(kernel[i] ^ bvec);
            }
        }
        let mut uniq = kernel.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() != ker_len {
            return None;
        }
        for &z in &kernel {
            for &ar in &a_rows {
                if ((ar & z).count_ones() & 1) != 0 {
                    return None;
                }
            }
        }
        Some(Self {
            k,
            rank,
            group_of,
            kernel,
            rhs_src: PpS87RhsSource::FamRref {
                piv_rows,
                zero_rcombs,
            },
        })
    }

    /// Build from already-verified `code.s87_*` if valid and complete (`covers_all_n`).
    /// Compatible with `w30c` widened `u32` `s87_syn` / `Box<[u32]>` `s87_ker_masks` (guarded `k <= 16`).
    pub fn from_csr_s87(code: &CsrCode) -> Option<Self> {
        let k = usize::from(code.s87_k_groups);
        let ker_len = usize::from(code.s87_ker_len);
        if !code.s87_active
            || !code.s87_covers_all_n
            || !(2..=16).contains(&k)
            || !(1..=256).contains(&ker_len)
            || !ker_len.is_power_of_two()
            || code.s87_ker_masks.len() < ker_len
            || code.s87_group_of.len() != code.n
            || code.s87_group_of.iter().any(|&g| usize::from(g) >= k)
        {
            return None;
        }
        let nullity = ker_len.trailing_zeros() as usize;
        if nullity >= k {
            return None;
        }
        let mask_lim = 1u32 << k;
        if code.s87_ker_masks[..ker_len].iter().any(|&z| z >= mask_lim) {
            return None;
        }
        Some(Self {
            k,
            rank: k - nullity,
            group_of: code.s87_group_of.clone(),
            kernel: code.s87_ker_masks[..ker_len]
                .iter()
                .map(|&z| z as u16)
                .collect(),
            rhs_src: PpS87RhsSource::CodeS87Syn,
        })
    }

    /// Pick whichever verified quotient (`code.s87_*` vs `PpDisjointFams`) has higher `(rank, k)`.
    pub fn build_best(code: &CsrCode, fams: &PpDisjointFams, rows: &[Vec<u16>]) -> Option<Self> {
        let a = Self::from_csr_s87(code);
        let b = Self::from_fams(fams, rows);
        match (a, b) {
            (Some(sa), Some(sb)) => {
                if (sb.rank, sb.k) > (sa.rank, sa.k) {
                    Some(sb)
                } else {
                    Some(sa)
                }
            }
            (Some(sa), None) => Some(sa),
            (None, Some(sb)) => Some(sb),
            (None, None) => None,
        }
    }

    /// Solve `A v0 = R s` in `O(rank)`. Returns `None` iff the syndrome is verified inconsistent!
    #[inline]
    pub fn solve_v0(&self, code_s87_syn: u16, fam_parity_mask: u8) -> Option<u16> {
        match &self.rhs_src {
            PpS87RhsSource::CodeS87Syn => Some(code_s87_syn),
            PpS87RhsSource::FamRref {
                piv_rows,
                zero_rcombs,
            } => {
                for &zc in zero_rcombs {
                    if ((fam_parity_mask & zc).count_ones() & 1) != 0 {
                        return None;
                    }
                }
                let mut v0 = 0u16;
                for &(pcol, rc) in piv_rows {
                    if ((fam_parity_mask & rc).count_ones() & 1) != 0 {
                        v0 |= 1u16 << pcol;
                    }
                }
                Some(v0)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct PpS87Query {
    pub s87_syn: u16,
    pub exact: bool,
    pub parity: Option<u32>,
    pub compute_locks: bool,
}

#[derive(Clone, Copy)]
struct Profile<const P: usize> {
    slots: i32,
    load: i64,
    pairs: [i32; P],
}

impl<const P: usize> Profile<P> {
    #[inline]
    fn empty() -> Self {
        Self {
            slots: 0,
            load: 0,
            pairs: [0; P],
        }
    }

    #[inline]
    fn add(&mut self, other: &Self, sign: i32) {
        self.slots += sign * other.slots;
        self.load += i64::from(sign) * other.load;
        for j in 0..P {
            self.pairs[j] += sign * other.pairs[j];
        }
    }

    #[inline]
    fn fits(&self, b: i32, exact: bool, dual: i64) -> bool {
        let room = b - self.slots;
        if room < 0 || (exact && (room & 1) != 0) {
            return false;
        }
        let mut left = room / 2;
        let mut score = self.load;
        for j in (0..P).rev() {
            let take = left.min(self.pairs[j]);
            score += i64::from(take) * j as i64;
            left -= take;
            if left == 0 {
                break;
            }
        }
        (!exact || left == 0) && score >= dual
    }
}

fn group_profile<const H: usize, const P: usize>(
    counts: &[i32; H],
    parity: usize,
    forced: Option<usize>,
) -> Option<Profile<P>> {
    let mut out = Profile::empty();
    let mut single = parity;
    if let Some(t) = forced {
        if counts[t] == 0 {
            return None;
        }
        out.slots = 1;
        out.load = t as i64;
        single ^= 1;
    }
    out.slots += single as i32;
    let mut carry = None;
    for t in (0..H).rev() {
        let mut n = counts[t] - i32::from(forced == Some(t));
        if n == 0 {
            continue;
        }
        if single != 0 {
            out.load += t as i64;
            single = 0;
            n -= 1;
        }
        if n == 0 {
            continue;
        }
        if let Some(previous) = carry.take() {
            out.pairs[previous + t] += 1;
            n -= 1;
        }
        out.pairs[2 * t] += n / 2;
        if (n & 1) != 0 {
            carry = Some(t);
        }
    }
    if single == 0 { Some(out) } else { None }
}

/// Exact unified `S87` (`H=5, P=9` for 4-tick D2; `H=9, P=17` for 8-tick D4) + per-group `Lock-0` floors.
/// Returns `true` iff some coset mask survives. When `locks` is `true`, a free site in group `i`
/// survives the relaxation iff its load is at least `floor[i]`.
#[allow(clippy::too_many_arguments)]
fn joint_s87<const H: usize, const P: usize>(
    counts: &[[i32; H]; 16],
    k: usize,
    v0: u16,
    kernel: &[u16],
    b: i32,
    exact: bool,
    parity: Option<u32>,
    dual: i64,
    locks: bool,
    floor: &mut [usize; 16],
) -> bool {
    debug_assert_eq!(P, 2 * H - 1);
    floor.fill(H);
    let mut ordinary = [[None; 2]; 16];
    for i in 0..k {
        for p in 0..2 {
            ordinary[i][p] = group_profile::<H, P>(&counts[i], p, None);
        }
    }

    let mut alive = false;
    'mask: for &z in kernel {
        let v = v0 ^ z;
        if let Some(required) = parity {
            if (v.count_ones() & 1) != required {
                continue;
            }
        }
        let mut total = Profile::<P>::empty();
        for i in 0..k {
            let p = usize::from((v >> i) & 1);
            match &ordinary[i][p] {
                Some(g) => total.add(g, 1),
                None => continue 'mask,
            }
        }
        if !total.fits(b, exact, dual) {
            continue;
        }
        alive = true;
        if !locks {
            return true;
        }
        for i in 0..k {
            if floor[i] == 0 {
                continue;
            }
            let p = usize::from((v >> i) & 1);
            let old = ordinary[i][p].as_ref().unwrap();
            total.add(old, -1);
            for t in 0..floor[i] {
                if counts[i][t] == 0 {
                    continue;
                }
                if let Some(g) = group_profile::<H, P>(&counts[i], p, Some(t)) {
                    total.add(&g, 1);
                    let ok = total.fits(b, exact, dual);
                    total.add(&g, -1);
                    if ok {
                        floor[i] = t;
                        break;
                    }
                }
            }
            total.add(old, 1);
        }
    }
    alive
}

/// Auto-detect and algebraically verify disjoint check families directly on `CsrCode`.
/// Startup cost: `< 2 ms` on all `n <= 2880, m <= 2048` codes; returns `None` cleanly on unstructured codes.
pub fn build_pp_disjoint_fams_from_csr(code: &CsrCode, limit: usize) -> Option<PpDisjointFams> {
    if code.n == 0
        || code.n >= END as usize
        || !(2..=MAX_CHECKS).contains(&code.m)
        || code.max_row == 0
        || code.max_row > 10
    {
        return None;
    }
    let mut rows: Vec<Vec<u16>> = Vec::with_capacity(code.m);
    for r in 0..code.m {
        let s = code.hr_off[r] as usize;
        let e = code.hr_off[r + 1] as usize;
        if s == e || e - s > 10 {
            return None;
        }
        let mut row: Vec<u16> = Vec::with_capacity(e - s);
        for &q in &code.hr_cols[s..e] {
            let qu = q as usize;
            if qu >= code.n {
                return None;
            }
            row.push(qu as u16);
        }
        rows.push(row);
    }
    let mut site_perms: Vec<Vec<u16>> = Vec::with_capacity(code.generators.len());
    for g in &code.generators {
        if g.len() == code.n && g.iter().all(|&q| q < code.n) {
            site_perms.push(g.iter().map(|&q| q as u16).collect());
        }
    }
    let mut fams = build_pp_disjoint_fams(code.n, &rows, &site_perms, limit)?;
    fams.s87 = PpMoatS87::build_best(code, &fams, &rows);
    Some(fams)
}

pub fn build_pp_disjoint_fams(
    n: usize,
    rows: &[Vec<u16>],
    site_perms: &[Vec<u16>],
    limit: usize,
) -> Option<PpDisjointFams> {
    if !shape(n, rows) {
        return None;
    }
    let mut canon = rows.to_vec();
    for r in &mut canon {
        r.sort_unstable();
        if r.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
    }
    let index: HashMap<Vec<u16>, u16> = canon
        .iter()
        .enumerate()
        .map(|(i, r)| (r.clone(), i as u16))
        .collect();
    let mut best: Vec<Vec<u16>> = Vec::new();
    let mut best_score = (0usize, 0usize);

    // Path A: generator-induced check cycles (finds exact 100%-check-coverage families on all 4 PP codes).
    if index.len() == rows.len() {
        for perm in site_perms {
            let mut used = vec![false; n];
            if perm.len() != n
                || perm
                    .iter()
                    .any(|&q| (q as usize) >= n || std::mem::replace(&mut used[q as usize], true))
            {
                continue;
            }
            let mut action = Vec::with_capacity(rows.len());
            for row in &canon {
                let mut image = [0u16; 10];
                for (j, &q) in row.iter().enumerate() {
                    image[j] = perm[q as usize];
                }
                image[..row.len()].sort_unstable();
                match index.get(&image[..row.len()]) {
                    Some(&r) => action.push(r),
                    None => break,
                }
            }
            if action.len() != rows.len() {
                continue;
            }
            let mut seen = vec![false; rows.len()];
            let mut groups = Vec::new();
            for i in 0..rows.len() {
                if seen[i] {
                    continue;
                }
                let mut g = Vec::new();
                let mut j = i;
                while !seen[j] {
                    seen[j] = true;
                    g.push(j as u16);
                    j = action[j] as usize;
                }
                if covered(n, rows, &g) {
                    g.sort_unstable();
                    groups.push(g);
                }
            }
            groups.sort_by_key(|g| (Reverse(mass(rows, g)), g[0]));
            groups.truncate(MAX_GROUPS);
            let score = (groups.len(), groups.iter().map(|g| mass(rows, g)).sum());
            if score > best_score || (score == best_score && groups < best) {
                best = groups;
                best_score = score;
            }
        }
    }

    // Path B: deterministic incremental dynamic min-conflict-degree MIS fallback
    // (`#1187/#1193`: unlocks `11/12` Option-B codes + perm-free CPMs while keeping negative BB tests `None`).
    if best.len() < 2 {
        best.clear();
        let m = rows.len();
        let mut site_rows: Vec<Vec<u16>> = vec![Vec::new(); n];
        for (ri, row) in rows.iter().enumerate() {
            for &q in row {
                site_rows[q as usize].push(ri as u16);
            }
        }
        let mut adj: Vec<Vec<u16>> = vec![Vec::new(); m];
        for (ri, row) in rows.iter().enumerate() {
            let mut nbrs = Vec::new();
            for &q in row {
                for &v in &site_rows[q as usize] {
                    if v as usize != ri {
                        nbrs.push(v);
                    }
                }
            }
            nbrs.sort_unstable();
            nbrs.dedup();
            adj[ri] = nbrs;
        }
        let mut pool = vec![true; m];
        let mut to_remove = Vec::new();
        for _ in 0..16 {
            if best.len() == MAX_GROUPS || !pool.iter().any(|&a| a) {
                break;
            }
            let mut avail = pool.clone();
            let mut cur_deg: Vec<u16> = (0..m)
                .map(|r| {
                    if !avail[r] {
                        0u16
                    } else {
                        adj[r].iter().filter(|&&v| avail[v as usize]).count() as u16
                    }
                })
                .collect();
            let mut g = Vec::new();
            loop {
                let mut best_r: Option<usize> = None;
                let mut best_key = (u16::MAX, Reverse(0usize), usize::MAX);
                for r in 0..m {
                    if !avail[r] {
                        continue;
                    }
                    let key = (cur_deg[r], Reverse(rows[r].len()), r);
                    if key < best_key {
                        best_key = key;
                        best_r = Some(r);
                    }
                }
                let Some(r) = best_r else {
                    break;
                };
                g.push(r as u16);
                to_remove.clear();
                to_remove.push(r);
                for &u in &adj[r] {
                    let uu = u as usize;
                    if avail[uu] {
                        to_remove.push(uu);
                    }
                }
                for &uu in &to_remove {
                    avail[uu] = false;
                }
                for &uu in &to_remove {
                    for &v in &adj[uu] {
                        let vv = v as usize;
                        if avail[vv] {
                            cur_deg[vv] -= 1;
                        }
                    }
                }
            }
            for &r in &g {
                pool[r as usize] = false;
            }
            if covered(n, rows, &g) {
                g.sort_unstable();
                best.push(g);
            }
        }
    }
    PpDisjointFams::checked(n, rows, best, limit)
}

pub struct View<'a> {
    pub free: &'a [u64],
    pub alive: Option<&'a [u64]>,
    pub terminals: &'a [u16],
    pub lo: &'a [u64],  // D2 load_ge1 or D4 b0
    pub hi: &'a [u64],  // D2 load_ge2 or D4 b1
    pub top: &'a [u64], // D4 b2; unused for D2
    pub total: u32,
    pub eff_b: u32,
}

#[inline(always)]
fn bit(words: &[u64], q: usize) -> u32 {
    ((words[q >> 6] >> (q & 63)) & 1) as u32
}

impl View<'_> {
    #[inline(always)]
    fn live(&self, q: usize) -> bool {
        bit(self.free, q) != 0 && self.alive.map_or(true, |a| bit(a, q) != 0)
    }

    #[inline(always)]
    fn load(&self, d: u32, q: usize) -> u32 {
        let a = bit(self.lo, q);
        let b = bit(self.hi, q);
        if d == 2 {
            debug_assert!(b <= a);
            (a + b).min(2)
        } else {
            let c = bit(self.top, q);
            debug_assert!(c == 0 || (a | b) == 0);
            (a + 2 * b + 4 * c).min(4)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    Exact,
    EvenWorkingCapacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Keep,
    BasePrune,
    OddConflict,
    PackedPrune,
}

struct Tags {
    epoch: u32,
    tag: Vec<u32>,
    dirty: Vec<u16>,
}

impl Tags {
    fn new(n: usize) -> Self {
        Self {
            epoch: 1,
            tag: vec![0; n],
            dirty: Vec::with_capacity(n),
        }
    }

    #[inline]
    fn reset(&mut self) {
        for &q in &self.dirty {
            self.tag[q as usize] = 0;
        }
        self.dirty.clear();
        self.epoch = self.epoch.wrapping_add(1).max(1);
    }

    #[inline(always)]
    fn has(&self, q: u16) -> bool {
        self.tag[q as usize] == self.epoch
    }

    #[inline(always)]
    fn mark(&mut self, q: u16) -> bool {
        if self.has(q) {
            return false;
        }
        self.tag[q as usize] = self.epoch;
        self.dirty.push(q);
        true
    }
}

/// Worker-local zero-alloc scratch (lazily boxed in `SearchState`; `0 B` when inactive).
pub struct PpMoatScratch {
    sites: Tags,
    pair_sites: Tags,
    vertices: Tags,
    left: Vec<u32>,
    dust: Vec<u8>,
    parent: Vec<i32>, // negative size at roots
    odd: Vec<bool>,
    head: Vec<u16>,
    tail: Vec<u16>,
    next: Vec<u16>,
    pos: Vec<u16>,
    active: Vec<u16>,
    todo: Vec<u16>,
    front: Vec<(u16, u16, u16, u8)>,
    pub terminals: Vec<u16>,
    pub dead: Vec<u16>,
    pub dual: u64,
    pub scale: u32,
    #[cfg(test)]
    trace: Vec<(Vec<u16>, u32)>,
}

impl PpMoatScratch {
    pub fn new(f: &PpDisjointFams) -> Self {
        let n = f.n;
        let v_cap = f.m + 1;
        let e_cap = f.pairs.iter().map(|p| p.v_edges.len()).max().unwrap_or(0);
        Self {
            sites: Tags::new(n),
            pair_sites: Tags::new(n),
            vertices: Tags::new(v_cap),
            left: vec![0; n],
            dust: vec![0; n],
            parent: vec![-1; v_cap],
            odd: vec![false; v_cap],
            head: vec![END; v_cap],
            tail: vec![END; v_cap],
            next: vec![END; e_cap],
            pos: vec![END; v_cap],
            active: Vec::with_capacity(v_cap),
            todo: Vec::with_capacity(v_cap),
            front: Vec::with_capacity(n),
            terminals: Vec::with_capacity(f.m),
            dead: Vec::with_capacity(n),
            dual: 0,
            scale: 0,
            #[cfg(test)]
            trace: Vec::new(),
        }
    }

    /// Populate `self.terminals` from `state.syndrome` bitset with zero heap allocation.
    pub fn fill_terminals_from_syndrome(&mut self, syndrome: &[u64], m: usize) {
        self.terminals.clear();
        let mw = m.div_ceil(64);
        for (wi, &word_in) in syndrome.iter().take(mw).enumerate() {
            let mut w = word_in;
            let base = wi << 6;
            while w != 0 {
                let r = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if r < m {
                    self.terminals.push(r as u16);
                }
            }
        }
    }

    #[inline(always)]
    fn touch(&mut self, v: u16, sink: u16) {
        if !self.vertices.mark(v) {
            return;
        }
        let i = v as usize;
        self.parent[i] = -1;
        self.odd[i] = false;
        self.pos[i] = END;
        self.head[i] = END;
        self.tail[i] = END;
        if v != sink {
            self.todo.push(v);
        }
    }

    #[inline(always)]
    fn root(&self, mut v: u16) -> u16 {
        while self.parent[v as usize] >= 0 {
            v = self.parent[v as usize] as u16;
        }
        v
    }

    #[inline(always)]
    fn show(&mut self, v: u16) {
        self.pos[v as usize] = self.active.len() as u16;
        self.active.push(v);
    }

    #[inline(always)]
    fn hide(&mut self, v: u16) {
        let i = self.pos[v as usize];
        if i == END {
            return;
        }
        let iu = i as usize;
        self.active.swap_remove(iu);
        if iu < self.active.len() {
            self.pos[self.active[iu] as usize] = i;
        }
        self.pos[v as usize] = END;
    }

    fn join(&mut self, u: u16, v: u16, sink: u16) {
        let mut x = self.root(u);
        let mut y = self.root(v);
        if x == y {
            return;
        }
        if y == sink || (x != sink && self.parent[x as usize] > self.parent[y as usize]) {
            std::mem::swap(&mut x, &mut y);
        }
        self.hide(x);
        self.hide(y);
        let (i, j) = (x as usize, y as usize);
        let child_size = self.parent[j];
        let child_odd = self.odd[j];
        self.parent[i] += child_size;
        self.parent[j] = x as i32;
        self.odd[i] ^= child_odd;
        if x == sink {
            return;
        }
        if self.head[j] != END {
            if self.tail[i] == END {
                self.head[i] = self.head[j];
            } else {
                self.next[self.tail[i] as usize] = self.head[j];
            }
            self.tail[i] = self.tail[j];
        }
        if self.odd[i] {
            self.show(x);
        }
    }

    #[inline(always)]
    fn append(&mut self, root: u16, edge: u16) {
        let r = root as usize;
        self.next[edge as usize] = END;
        if self.tail[r] == END {
            self.head[r] = edge;
        } else {
            self.next[self.tail[r] as usize] = edge;
        }
        self.tail[r] = edge;
    }

    #[inline(always)]
    fn init_site(&mut self, q: u16, v: &View<'_>, d: u32, grid: Grid) {
        let i = q as usize;
        if self.sites.mark(q) {
            self.left[i] = self.scale * (d - v.load(d, i));
        }
        if self.pair_sites.mark(q) {
            self.dust[i] = match grid {
                Grid::Exact => 0,
                Grid::EvenWorkingCapacity => (self.left[i] & 1) as u8,
            };
        }
    }

    #[inline(always)]
    fn residual(&self, q: u16, v: &View<'_>, d: u32) -> u32 {
        if self.sites.has(q) {
            self.left[q as usize]
        } else {
            self.scale * (d - v.load(d, q as usize))
        }
    }
}

pub fn run_pp_multimoat_d2(
    f: &PpDisjointFams,
    v: &View<'_>,
    s: &mut PpMoatScratch,
    grid: Grid,
) -> Decision {
    run(f, v, s, grid, 2, f.pairs.len(), None)
}

pub fn run_pp_multimoat_d4(
    f: &PpDisjointFams,
    v: &View<'_>,
    s: &mut PpMoatScratch,
    grid: Grid,
) -> Decision {
    run(f, v, s, grid, 4, f.pairs.len(), None)
}

pub fn run_pp_multimoat_d2_with_s87(
    f: &PpDisjointFams,
    v: &View<'_>,
    s: &mut PpMoatScratch,
    grid: Grid,
    max_pairs: usize,
    s87_cfg: Option<PpS87Query>,
) -> Decision {
    run(f, v, s, grid, 2, max_pairs, s87_cfg)
}

pub fn run_pp_multimoat_d4_with_s87(
    f: &PpDisjointFams,
    v: &View<'_>,
    s: &mut PpMoatScratch,
    grid: Grid,
    max_pairs: usize,
    s87_cfg: Option<PpS87Query>,
) -> Decision {
    run(f, v, s, grid, 4, max_pairs, s87_cfg)
}

fn run(
    f: &PpDisjointFams,
    v: &View<'_>,
    s: &mut PpMoatScratch,
    grid: Grid,
    d: u32,
    max_pairs: usize,
    s87_cfg: Option<PpS87Query>,
) -> Decision {
    s.sites.reset();
    s.dead.clear();
    s.dual = 0;
    let pair_limit = max_pairs.min(f.pairs.len());
    s.scale = match grid {
        Grid::Exact => {
            debug_assert!(f.pairs.len() <= MAX_PAIRS);
            1u32 << f.pairs.len()
        }
        Grid::EvenWorkingCapacity => 2,
    };
    #[cfg(test)]
    s.trace.clear();

    let budget = u64::from(d) * u64::from(v.eff_b);
    if u64::from(v.total) > budget {
        return Decision::BasePrune;
    }
    let target = (budget - u64::from(v.total)) * u64::from(s.scale);

    // Count odd terminals per family once so empty pairs skip in O(1) and `fam_parity_mask` is free.
    let mut fam_odd = [0u16; MAX_GROUPS];
    for &r in v.terminals {
        let (fa, _) = f.slot[r as usize];
        if (fa as usize) < MAX_GROUPS {
            fam_odd[fa as usize] += 1;
        }
    }
    let mut fam_parity_mask = 0u8;
    for a in 0..f.groups.len().min(MAX_GROUPS) {
        if (fam_odd[a] & 1) != 0 {
            fam_parity_mask |= 1u8 << a;
        }
    }

    for p in f.pairs.iter().take(pair_limit) {
        if fam_odd[p.a] == 0 && fam_odd[p.b] == 0 {
            continue;
        }
        let sink = (p.v_off.len() - 1) as u16;
        s.vertices.reset();
        s.pair_sites.reset();
        s.active.clear();
        s.todo.clear();
        s.touch(sink, sink);
        for &r in v.terminals {
            let (a, j) = f.slot[r as usize];
            let u = if a as usize == p.a {
                j
            } else if a as usize == p.b {
                p.split + j
            } else {
                continue;
            };
            if s.vertices.has(u) {
                continue;
            }
            s.touch(u, sink);
            s.odd[u as usize] = true;
            s.show(u);
        }

        loop {
            while let Some(u) = s.todo.pop() {
                let i = u as usize;
                for e in p.v_off[i]..p.v_off[i + 1] {
                    let h = p.v_edges[e as usize];
                    let q = h.site as usize;
                    if !v.live(q) {
                        continue;
                    }
                    s.init_site(h.site, v, d, grid);
                    let w = if h.nbr == END { sink } else { h.nbr };
                    if s.left[q] == u32::from(s.dust[q]) {
                        s.touch(w, sink);
                        s.join(u, w, sink);
                    } else {
                        let root = s.root(u);
                        if root != sink {
                            s.append(root, e);
                        }
                    }
                }
            }
            if s.active.is_empty() {
                break;
            }
            s.front.clear();
            let mut dt = u32::MAX;

            for k in 0..s.active.len() {
                let r = s.active[k];
                let i = r as usize;
                let mut prev = END;
                let mut e = s.head[i];
                let mut has_exit = false;
                while e != END {
                    let next = s.next[e as usize];
                    let h = p.v_edges[e as usize];
                    let w = if h.nbr == END { sink } else { h.nbr };
                    let seen = s.vertices.has(w);
                    let other = if seen { s.root(w) } else { w };
                    if other == r {
                        if prev == END {
                            s.head[i] = next;
                        } else {
                            s.next[prev as usize] = next;
                        }
                        if next == END {
                            s.tail[i] = prev;
                        }
                    } else {
                        has_exit = true;
                        let both = seen && s.pos[other as usize] != END;
                        if !both || r < other {
                            let rate = if both { 2u8 } else { 1u8 };
                            let q = h.site as usize;
                            let cap = s.left[q] - u32::from(s.dust[q]);
                            debug_assert!(cap > 0 && cap % u32::from(rate) == 0);
                            dt = dt.min(cap / u32::from(rate));
                            s.front.push((r, w, h.site, rate));
                        }
                        prev = e;
                    }
                    e = next;
                }
                if !has_exit {
                    return Decision::OddConflict;
                }
            }

            debug_assert!(dt != u32::MAX && dt > 0);
            #[cfg(test)]
            for &r in &s.active {
                let mut cut = Vec::new();
                for (i, &row) in f.groups[p.a].iter().chain(&f.groups[p.b]).enumerate() {
                    let u = i as u16;
                    if s.vertices.has(u) && s.root(u) == r {
                        cut.push(row);
                    }
                }
                s.trace.push((cut, dt));
            }
            s.dual += u64::from(dt) * (s.active.len() as u64);
            for k in 0..s.front.len() {
                let (r, w, site, rate) = s.front[k];
                let q = site as usize;
                let debit = dt * u32::from(rate);
                debug_assert!(debit <= s.left[q] - u32::from(s.dust[q]));
                s.left[q] -= debit;
                if s.left[q] == u32::from(s.dust[q]) {
                    s.touch(w, sink);
                    s.join(r, w, sink);
                }
            }
            if s.dual > target {
                return Decision::PackedPrune;
            }
        }
    }

    // Wave 29 PP-Track #2 (`+pp2s87`): unified exact post-moat `S87` (`5-bin`/`9-bin`) + `Lock-0` floors!
    let c = (s.scale * d) as usize;
    let rem = target - s.dual;
    let mut floor = [0usize; 16];
    let mut has_s87_floors = false;
    if let (Some(qcfg), Some(s87)) = (s87_cfg, f.s87.as_ref()) {
        if c == 4 || c == 8 {
            let Some(v0) = s87.solve_v0(qcfg.s87_syn, fam_parity_mask) else {
                return Decision::OddConflict;
            };
            let total_ticks = i64::from(s.scale) * i64::from(v.total) + (s.dual as i64);
            let alive = if c == 4 {
                let mut counts = [[0i32; 5]; 16];
                for i in 0..f.nw {
                    let mut word = v.free[i];
                    if let Some(al) = v.alive {
                        word &= al[i];
                    }
                    while word != 0 {
                        let q = (i << 6) + (word.trailing_zeros() as usize);
                        word &= word - 1;
                        if q < f.n {
                            let r = s.residual(q as u16, v, d) as usize;
                            debug_assert!(r <= 4);
                            counts[s87.group_of[q] as usize][4 - r] += 1;
                        }
                    }
                }
                joint_s87::<5, 9>(
                    &counts,
                    s87.k,
                    v0,
                    &s87.kernel,
                    v.eff_b as i32,
                    qcfg.exact,
                    qcfg.parity,
                    total_ticks,
                    qcfg.compute_locks,
                    &mut floor,
                )
            } else {
                let mut counts = [[0i32; 9]; 16];
                for i in 0..f.nw {
                    let mut word = v.free[i];
                    if let Some(al) = v.alive {
                        word &= al[i];
                    }
                    while word != 0 {
                        let q = (i << 6) + (word.trailing_zeros() as usize);
                        word &= word - 1;
                        if q < f.n {
                            let r = s.residual(q as u16, v, d) as usize;
                            debug_assert!(r <= 8);
                            counts[s87.group_of[q] as usize][8 - r] += 1;
                        }
                    }
                }
                joint_s87::<9, 17>(
                    &counts,
                    s87.k,
                    v0,
                    &s87.kernel,
                    v.eff_b as i32,
                    qcfg.exact,
                    qcfg.parity,
                    total_ticks,
                    qcfg.compute_locks,
                    &mut floor,
                )
            };
            if !alive {
                return Decision::PackedPrune;
            }
            has_s87_floors = qcfg.compute_locks && (0..s87.k).any(|i| floor[i] > 0);
        }
    }

    // Theorem PP-MM.2 + PP-Track #2 (Unified Single-Pass Ascending Exact `Lock-0`):
    // emit ONLY newly proved live dead sites in strictly ascending order (`0` duplicates!).
    let check_moat = s.dual > 0 && rem < u64::from(s.scale * d);
    if check_moat || has_s87_floors {
        let s87_ref = f.s87.as_ref();
        let nw = f.nw;
        for i in 0..nw {
            let mut word = v.free[i];
            if let Some(alive) = v.alive {
                word &= alive[i];
            }
            while word != 0 {
                let q = (i << 6) + (word.trailing_zeros() as usize);
                word &= word - 1;
                if q < f.n {
                    let r = s.residual(q as u16, v, d);
                    let dead_moat = check_moat && u64::from(r) > rem;
                    let dead_s87 = has_s87_floors
                        && s87_ref.is_some_and(|s87| {
                            (c - (r as usize)) < floor[s87.group_of[q] as usize]
                        });
                    if dead_moat || dead_s87 {
                        s.dead.push(q as u16);
                    }
                }
            }
        }
    }
    Decision::Keep
}

/// Fast 9-counter exact `FibD4` (`O(w * |G_f| + nw)` per family, zero heap, exact per Theorem PP-MM.4).
/// Returns `true` iff family `family` still admits a live site subset of cardinality `<= eff_b`
/// (respecting optional `exact` and `parity` of remaining cardinality) achieving total `D4` load `>= v.total`.
pub fn fib_d4_can_fast(
    f: &PpDisjointFams,
    code: &CsrCode,
    syndrome: &[u64],
    family: usize,
    v: &View<'_>,
    exact: Option<usize>,
    parity: Option<usize>,
) -> bool {
    fib_d4_can_fast_csr(
        f,
        &code.hr_off,
        &code.hr_cols,
        syndrome,
        family,
        v,
        exact,
        parity,
    )
}

#[allow(clippy::too_many_arguments)]
fn fib_d4_can_fast_csr(
    f: &PpDisjointFams,
    hr_off: &[u32],
    hr_cols: &[u32],
    syndrome: &[u64],
    family: usize,
    v: &View<'_>,
    exact: Option<usize>,
    parity: Option<usize>,
) -> bool {
    let b = f.n.min(v.eff_b as usize);
    let mut base_k = 0usize;
    let mut base_sum = 0u64;
    let mut row_pairs = [0u32; 9];

    for &r_u16 in &f.groups[family] {
        let r = r_u16 as usize;
        let is_odd = ((syndrome[r >> 6] >> (r & 63)) & 1) != 0;
        let s = hr_off[r] as usize;
        let e = hr_off[r + 1] as usize;
        let mut cnt = [0u8; 5];
        let mut live_len = 0usize;
        for &q_u32 in &hr_cols[s..e] {
            let q = q_u32 as usize;
            if v.live(q) {
                cnt[v.load(4, q) as usize] += 1;
                live_len += 1;
            }
        }
        if is_odd {
            if live_len == 0 {
                return false;
            }
            // Pop highest-load site for mandatory odd pick.
            for lv in (0..=4usize).rev() {
                if cnt[lv] > 0 {
                    cnt[lv] -= 1;
                    base_k += 1;
                    base_sum += lv as u64;
                    break;
                }
            }
        }
        // Pair remaining sites in descending load order into `row_pairs[0..=8]`.
        let mut carry: Option<usize> = None;
        for lv in (0..=4usize).rev() {
            let mut c = cnt[lv] as usize;
            if c == 0 {
                continue;
            }
            if let Some(prev) = carry.take() {
                row_pairs[prev + lv] += 1;
                c -= 1;
            }
            row_pairs[lv + lv] += (c >> 1) as u32;
            if (c & 1) != 0 {
                carry = Some(lv);
            }
        }
    }

    // Count uncovered live sites by D4 load (`0..=4`) in O(nw) wordwise popcnt!
    let mut u_cnt = [0u32; 5];
    let umask = &f.uncovered_mask[family];
    for w in 0..f.nw {
        let mut u = umask[w] & v.free[w];
        if let Some(alive) = v.alive {
            u &= alive[w];
        }
        if u == 0 {
            continue;
        }
        let b2 = v.top[w];
        let b1 = v.hi[w];
        let b0 = v.lo[w];
        let m4 = u & b2;
        let rem = u & !m4;
        let m3 = rem & b1 & b0;
        let m2 = rem & b1 & !b0;
        let m1 = rem & !b1 & b0;
        let m0 = rem & !b1 & !b0;
        u_cnt[4] += m4.count_ones();
        u_cnt[3] += m3.count_ones();
        u_cnt[2] += m2.count_ones();
        u_cnt[1] += m1.count_ones();
        u_cnt[0] += m0.count_ones();
    }

    // Test both uncovered parities `p_u in {0, 1}`!
    for p_u in 0..=1usize {
        let mut k0 = base_k;
        let mut sum = base_sum;
        let mut uc = u_cnt;
        if p_u == 1 {
            let mut popped = false;
            for lv in (0..=4usize).rev() {
                if uc[lv] > 0 {
                    uc[lv] -= 1;
                    k0 += 1;
                    sum += lv as u64;
                    popped = true;
                    break;
                }
            }
            if !popped {
                continue;
            }
        }
        if k0 > b {
            continue;
        }
        if let Some(par) = parity {
            if (k0 & 1) != par {
                continue;
            }
        }
        let target_k = if let Some(ex) = exact {
            if ex > b || ex < k0 || ((ex - k0) & 1) != 0 {
                continue;
            }
            ex
        } else {
            // Largest k <= b with k == k0 (mod 2) maximizes sum since all pair gains >= 0.
            let diff = b - k0;
            k0 + (diff & !1usize)
        };

        let mut pairs = row_pairs;
        let mut carry: Option<usize> = None;
        for lv in (0..=4usize).rev() {
            let mut c = uc[lv] as usize;
            if c == 0 {
                continue;
            }
            if let Some(prev) = carry.take() {
                pairs[prev + lv] += 1;
                c -= 1;
            }
            pairs[lv + lv] += (c >> 1) as u32;
            if (c & 1) != 0 {
                carry = Some(lv);
            }
        }

        let mut need_pairs = ((target_k - k0) >> 1) as u32;
        for g in (0..=8usize).rev() {
            if need_pairs == 0 {
                break;
            }
            let take = need_pairs.min(pairs[g]);
            sum += u64::from(take) * (g as u64);
            need_pairs -= take;
        }
        // Only check exact cardinality feasibility if `exact.is_some()` (need_pairs must be 0!).
        if exact.is_some() && need_pairs > 0 {
            continue;
        }
        if sum >= u64::from(v.total) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fib_d4_can_dp(
        f: &PpDisjointFams,
        rows: &[Vec<u16>],
        family: usize,
        v: &View<'_>,
        exact: Option<usize>,
        parity: Option<usize>,
        dp: &mut [i32],
    ) -> bool {
        let b = f.n.min(v.eff_b as usize);
        let dp = &mut dp[..=b];
        dp.fill(-1);
        dp[0] = 0;
        for &r in &f.groups[family] {
            let mut loads = [0i32; 10];
            let mut len = 0;
            for &q in &rows[r as usize] {
                if v.live(q as usize) {
                    loads[len] = v.load(4, q as usize) as i32;
                    len += 1;
                }
            }
            loads[..len].sort_unstable();
            let mut prefix = [0i32; 11];
            for t in 1..=len {
                prefix[t] = prefix[t - 1] + loads[len - t];
            }
            let first = v.terminals.contains(&r) as usize;
            for k in (0..=b).rev() {
                let mut best = -1;
                for t in (first..=k.min(len)).step_by(2) {
                    if dp[k - t] >= 0 {
                        best = best.max(dp[k - t] + prefix[t]);
                    }
                }
                dp[k] = best;
            }
        }
        for q in 0..f.n {
            if f.owner[family][q] != END || !v.live(q) {
                continue;
            }
            let load = v.load(4, q) as i32;
            for k in (1..=b).rev() {
                if dp[k - 1] >= 0 {
                    dp[k] = dp[k].max(dp[k - 1] + load);
                }
            }
        }
        (0..=b).any(|k| {
            exact.map_or(true, |e| e == k)
                && parity.map_or(true, |p| k % 2 == p)
                && i64::from(dp[k]) >= i64::from(v.total)
        })
    }

    fn rows_to_csr(rows: &[Vec<u16>]) -> (Vec<u32>, Vec<u32>) {
        let mut off = Vec::with_capacity(rows.len() + 1);
        let mut cols = Vec::new();
        off.push(0u32);
        for row in rows {
            for &q in row {
                cols.push(u32::from(q));
            }
            off.push(cols.len() as u32);
        }
        (off, cols)
    }

    fn rows_of(masks: &[u64], n: usize) -> Vec<Vec<u16>> {
        masks
            .iter()
            .map(|&r| {
                (0..n)
                    .filter(|&q| r >> q & 1 != 0)
                    .map(|q| q as u16)
                    .collect()
            })
            .collect()
    }

    fn syn(rows: &[u64], x: u64) -> u64 {
        rows.iter().enumerate().fold(0, |s, (i, &r)| {
            s | (u64::from((x & r).count_ones() & 1) << i)
        })
    }

    fn cpm(j: usize, l: usize, p: usize, strided: bool) -> (Vec<Vec<u16>>, Vec<u16>) {
        let n = l * p;
        let site = |b: usize, t: usize| {
            (n - 1 - if strided { t * l + b } else { b * p + t }) as u16
        };
        let mut rows = vec![Vec::new(); j * p];
        let mut perm = vec![0; n];
        for b in 0..l {
            for t in 0..p {
                perm[site(b, t) as usize] = site(b, (t + 1) % p);
            }
        }
        for a in 0..j {
            for t in 0..p {
                for b in 0..l {
                    if (b + 2 * a) % l < 8 {
                        rows[j * p - 1 - (t * j + a)].push(site(b, (t + a * b) % p));
                    }
                }
            }
        }
        (rows, perm)
    }

    #[test]
    fn detection() {
        for (j, l, p, strided) in [(3, 8, 7, false), (3, 8, 9, true), (6, 14, 11, false), (6, 14, 9, true)] {
            let (rows, perm) = cpm(j, l, p, strided);
            let f = build_pp_disjoint_fams(l * p, &rows, &[perm], 6).unwrap();
            assert_eq!(f.groups.len(), j);
            assert!(f.groups.iter().all(|g| covered(l * p, &rows, g)));
            assert!(build_pp_disjoint_fams(l * p, &rows, &[], 6).is_some());
        }
        let mut bb = Vec::new();
        for i in 0..13 {
            for j in 0..5 {
                let mut r: Vec<u16> = [0, 1, 3, 9]
                    .iter()
                    .map(|&k| (((i + k) % 13) * 5 + j) as u16)
                    .collect();
                for k in 0..4 {
                    r.push((65 + i * 5 + (j + k) % 5) as u16);
                }
                bb.push(r);
            }
        }
        assert!(build_pp_disjoint_fams(130, &bb, &[], 6).is_none());
        assert!(
            PpDisjointFams::checked(3, &[vec![0, 1], vec![1], vec![2]], vec![vec![0, 1], vec![2]], 1)
                .is_none()
        );
    }

    #[test]
    fn dyadic_chain() {
        let rows = rows_of(&[11, 1, 22, 2, 36, 4], 6);
        let groups = (0..6u16).map(|r| vec![r]).collect();
        let mut f = PpDisjointFams::checked(6, &rows, groups, 15).unwrap();
        f.pairs.retain(|p| p.a % 2 == 0 && p.b == p.a + 1);
        f.pairs.sort_by_key(|p| p.a);
        let mut s = PpMoatScratch::new(&f);
        let v = View {
            free: &[63],
            alive: None,
            terminals: &[0, 1, 2, 3, 4, 5],
            lo: &[7],
            hi: &[0],
            top: &[],
            total: 3,
            eff_b: 6,
        };
        assert_eq!(run_pp_multimoat_d2(&f, &v, &mut s, Grid::Exact), Decision::Keep);
        assert_eq!((s.scale, s.dual), (8, 18));
        assert_eq!(
            s.trace.iter().map(|x| x.1).collect::<Vec<_>>(),
            [4, 4, 2, 2, 3, 3]
        );
    }

    #[test]
    fn fiber_complements_full_moat() {
        let rows = rows_of(&[3, 28, 24], 5);
        let f = PpDisjointFams::checked(5, &rows, vec![vec![0, 1], vec![2]], 1).unwrap();
        let v = View {
            free: &[31],
            alive: None,
            terminals: &[0, 2],
            lo: &[4],
            hi: &[4],
            top: &[27],
            total: 5,
            eff_b: 2,
        };
        let mut s = PpMoatScratch::new(&f);
        assert_eq!(run_pp_multimoat_d4(&f, &v, &mut s, Grid::Exact), Decision::Keep);
        assert_eq!(s.dual, 2);
        assert!(s.dead.is_empty());
        assert!(!fib_d4_can_dp(&f, &rows, 0, &v, None, None, &mut [0; 3]));
        let (hr_off, hr_cols) = rows_to_csr(&rows);
        assert!(!fib_d4_can_fast_csr(&f, &hr_off, &hr_cols, &[0b101], 0, &v, None, None));
    }

    fn next(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *seed >> 32
    }

    // Returns a deterministic decision digest, also used with independent workers.
    fn witness_case(id: u64) -> u64 {
        let mut seed = id + 1;
        let n = 6 + (next(&mut seed) % 4) as usize;
        let all = (1u64 << n) - 1;
        let mut rows = vec![0u64; 6];
        for a in 0..3 {
            for q in 0..n {
                let j = (next(&mut seed) % 3) as usize;
                if j < 2 {
                    rows[2 * a + j] |= 1 << q;
                }
            }
        }
        let rs = rows_of(&rows, n);
        let Some(f) = PpDisjointFams::checked(n, &rs, vec![vec![0, 1], vec![2, 3], vec![4, 5]], 3)
        else {
            return 0;
        };
        let (hr_off, hr_cols) = rows_to_csr(&rs);
        let mut s = PpMoatScratch::new(&f);
        let free = all & !(next(&mut seed) & next(&mut seed) & next(&mut seed));
        let planted = next(&mut seed) & free;
        let rhs = if id % 3 == 0 {
            next(&mut seed) & 63
        } else {
            syn(&rows, planted)
        };
        let terminals: Vec<u16> = (0..6).filter(|&r| rhs >> r & 1 != 0).collect();
        let b = (next(&mut seed) % (n as u64 + 1)) as i32;
        let prefix_parity = (next(&mut seed) & 1) as i32;
        let mut digest = 0u64;

        for even in [false, true] {
            let eff = b - i32::from(even && (b & 1) != prefix_parity);
            let witnesses: Vec<u64> = (0..=all)
                .filter(|&x| {
                    let w = x.count_ones() as i32;
                    x & !free == 0
                        && syn(&rows, x) == rhs
                        && w <= eff
                        && (!even || (w & 1) == prefix_parity)
                        && (id % 5 != 0 || w == b)
                })
                .collect();
            if eff < 0 {
                assert!(witnesses.is_empty());
                continue;
            }
            let support = witnesses.iter().fold(0u64, |a, &x| a | x);
            for restrict in [false, true] {
                let alive = [free & (support | next(&mut seed))];
                let live = if restrict { alive[0] } else { free };
                for d in [2u32, 4] {
                    let mut l = vec![0u32; n];
                    let mut total = 0;
                    for _ in 0..12 {
                        let set = next(&mut seed) & 63;
                        if (set & rhs).count_ones() % 2 == 0 {
                            continue;
                        }
                        let mut cut = 0;
                        for (i, &r) in rows.iter().enumerate() {
                            if set >> i & 1 != 0 {
                                cut ^= r;
                            }
                        }
                        cut &= live;
                        if cut == 0 {
                            continue;
                        }
                        let room = (0..n)
                            .filter(|&q| cut >> q & 1 != 0)
                            .map(|q| d - l[q])
                            .min()
                            .unwrap();
                        if room == 0 {
                            continue;
                        }
                        let y = 1 + (next(&mut seed) % u64::from(room)) as u32;
                        total += y;
                        for q in 0..n {
                            if cut >> q & 1 != 0 {
                                l[q] += y;
                            }
                        }
                    }

                    let mut planes = [0u64; 3];
                    for q in 0..n {
                        let x = l[q];
                        let bits = if live >> q & 1 == 0 {
                            [1, 1, 1]
                        } else if d == 2 {
                            [(x >= 1) as u32, (x >= 2) as u32, 0]
                        } else {
                            [x & 1, (x >> 1) & 1, (x >> 2) & 1]
                        };
                        for j in 0..3 {
                            planes[j] |= u64::from(bits[j]) << q;
                        }
                    }
                    let fw = [free];
                    let v = View {
                        free: &fw,
                        alive: if restrict { Some(&alive) } else { None },
                        terminals: &terminals,
                        lo: &planes[0..1],
                        hi: &planes[1..2],
                        top: &planes[2..3],
                        total,
                        eff_b: eff as u32,
                    };
                    if d == 4 {
                        let mut dp = vec![0i32; n + 1];
                        let exact_opt = if id % 5 == 0 { Some(eff as usize) } else { None };
                        let parity_opt = if even { Some(prefix_parity as usize) } else { None };
                        for fam in 0..f.groups.len() {
                            let dp_res =
                                fib_d4_can_dp(&f, &rs, fam, &v, exact_opt, parity_opt, &mut dp);
                            let fast_res = fib_d4_can_fast_csr(
                                &f,
                                &hr_off,
                                &hr_cols,
                                &[rhs],
                                fam,
                                &v,
                                exact_opt,
                                parity_opt,
                            );
                            assert_eq!(
                                fast_res, dp_res,
                                "fib_d4_can_fast mismatch id={id} fam={fam} exact={exact_opt:?} parity={parity_opt:?}"
                            );
                            if !witnesses.is_empty() {
                                assert!(fast_res, "fib_d4 pruned live witness id={id} fam={fam}");
                            }
                        }
                    }
                    for grid in [Grid::Exact, Grid::EvenWorkingCapacity] {
                        let decision = run(&f, &v, &mut s, grid, d, f.pairs.len(), None);
                        let dead = s.dead.iter().fold(0u64, |a, &q| a | (1u64 << q));
                        assert!(s.dead.windows(2).all(|x| x[0] < x[1]));
                        assert_eq!(dead & !live, 0, "dead must be subset of live");
                        let mut paid = vec![0u32; n];
                        let mut ysum = 0u64;
                        for (set, y) in &s.trace {
                            let mut parity_c = 0u64;
                            let mut cut = 0;
                            for &r in set {
                                parity_c ^= (rhs >> r) & 1;
                                cut ^= rows[r as usize];
                            }
                            assert_eq!(parity_c, 1);
                            ysum += u64::from(*y);
                            for q in 0..n {
                                if (cut & live) >> q & 1 != 0 {
                                    paid[q] += *y;
                                }
                            }
                        }
                        assert_eq!(ysum, s.dual);
                        for q in 0..n {
                            if live >> q & 1 != 0 {
                                assert_eq!(
                                    s.scale * (d - l[q]),
                                    paid[q] + s.residual(q as u16, &v, d)
                                );
                            }
                        }
                        for &x in &witnesses {
                            assert_eq!(decision, Decision::Keep);
                            assert_eq!(x & dead, 0);
                        }
                        digest = digest.rotate_left(7) ^ dead ^ s.dual ^ decision as u64;
                    }
                }
            }
        }
        digest
    }

    #[test]
    fn exhaustive_witness_preservation_and_fib_d4_fast_matches_dp_1200() {
        for id in 0..1200 {
            witness_case(id);
        }
    }

    #[test]
    fn parallel_workers_agree() {
        let serial: Vec<_> = (0..64).map(witness_case).collect();
        let handles: Vec<_> = (0..4u64)
            .map(|t| {
                std::thread::spawn(move || {
                    (t..64)
                        .step_by(4)
                        .map(|i| (i, witness_case(i)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            for (i, value) in h.join().unwrap() {
                assert_eq!(serial[i as usize], value);
            }
        }
    }

    #[test]
    fn end_to_end_pp_cpm_nodes_t1_eq_t4_and_witness_parity() {
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;
        use crate::parallel::solve_problem;
        use crate::protocols::w6::W6Protocol;
        use crate::state::{SearchStatus, SolverConfig};
        use crate::w6_flags::W6Flags;

        // Synthetic 3x8 CPM (p = 5, n = 40, m = 15, w = 8) where Path A detects J = 3 disjoint families.
        let (rows_u16, perm_u16) = cpm(3, 8, 5, false);
        let n = 40usize;
        let checks: Vec<qedist_core::algebra::BitVec> = rows_u16
            .iter()
            .map(|r| {
                let sup: Vec<usize> = r.iter().map(|&q| q as usize).collect();
                qedist_core::algebra::BitVec::from_support(n, &sup).expect("bv")
            })
            .collect();
        let gen: Vec<usize> = perm_u16.iter().map(|&q| q as usize).collect();
        let prob = SectorProblem {
            label: "pp_cpm_3x8_p5".to_string(),
            sector: Sector::X,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: vec![gen],
        };
        let code = CsrCode::from_sector_problem(&prob).expect("csr");
        let fams = build_pp_disjoint_fams_from_csr(&code, MAX_PAIRS).expect("Path A CPM detected");
        assert_eq!(fams.groups.len(), 3);

        for cutoff in [4usize, 6, 8] {
            let mut base_cfg = SolverConfig::default();
            base_cfg.cutoff = cutoff;
            base_cfg.threads = 1;
            base_cfg.dual_sw_half_gate = true;
            base_cfg.even_passes = 3;
            base_cfg.even_max_attempts = 48;
            base_cfg.enable_s11b_2hop = true;
            base_cfg.enable_s11_w5 = true;
            base_cfg.w6 = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
            let (bwc, bproto) = W6Protocol::build(&code, &base_cfg);
            let br = solve_problem(&bwc, &base_cfg, bproto).expect("base");

            for tok in [
                "w25d-final+ppmoat",
                "w25d-final+ppmoat+ppnolock",
                "w25d-final+ppmoat+ppd4",
                "w25d-final+ppmoat+ppfib",
                "w25d-final+pp2radar",
                "w25d-final+pp2s87",
                "w25d-final+pp2branch",
                "w25d-final+pp2",
            ] {
                let mut c1 = base_cfg.clone();
                c1.w6 = W6Flags::from_protocol_token(tok).expect(tok);
                let (wc1, p1) = W6Protocol::build(&code, &c1);
                let r1 = solve_problem(&wc1, &c1, p1).expect("t1");
                assert_eq!(r1.status, br.status, "status mismatch {tok} cutoff={cutoff}");

                let mut c4 = c1.clone();
                c4.threads = 4;
                let (wc4, p4) = W6Protocol::build(&code, &c4);
                let r4 = solve_problem(&wc4, &c4, p4).expect("t4");
                assert_eq!(r4.status, br.status, "t4 status mismatch {tok} cutoff={cutoff}");
                if br.status == SearchStatus::Excluded {
                    assert_eq!(
                        r1.stats.nodes, r4.stats.nodes,
                        "W25-INT-09 violation under {tok} cutoff={cutoff}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod pp2_tests {
    use super::*;

    #[test]
    fn joint_matches_all_subsets() {
        let partitions = [[0usize, 1, 0, 1], [0, 0, 0, 1], [1, 2, 0, 1]];
        for ids in partitions {
            let k = 1 + *ids.iter().max().unwrap();
            let all = (1u16 << k) - 1;
            for pattern in 0..81 {
                let mut x = pattern;
                let mut load = [0usize; 4];
                let mut counts = [[0i32; 9]; 16];
                for q in 0..4 {
                    load[q] = [0, 4, 8][x % 3];
                    x /= 3;
                    counts[ids[q]][load[q]] += 1;
                }
                for v0 in 0..=all {
                    for b in 0..=5 {
                        for exact in [false, true] {
                            for parity in [None, Some(0), Some(1)] {
                                for dual in [0i64, 1, 8, 16, 17, 32, 33] {
                                    let mut any = false;
                                    let mut support = 0u16;
                                    for chosen in 0u16..16 {
                                        let size = chosen.count_ones() as i32;
                                        if size > b || (exact && size != b) {
                                            continue;
                                        }
                                        if let Some(p) = parity {
                                            if (size as u32 & 1) != p {
                                                continue;
                                            }
                                        }
                                        let mut v = 0u16;
                                        let mut sum = 0i64;
                                        for q in 0..4 {
                                            if chosen & (1 << q) != 0 {
                                                v ^= 1 << ids[q];
                                                sum += load[q] as i64;
                                            }
                                        }
                                        if (v == v0 || v == (v0 ^ all)) && sum >= dual {
                                            any = true;
                                            support |= chosen;
                                        }
                                    }
                                    let mut floor = [0; 16];
                                    let alive = joint_s87::<9, 17>(
                                        &counts,
                                        k,
                                        v0,
                                        &[0, all],
                                        b,
                                        exact,
                                        parity,
                                        dual,
                                        true,
                                        &mut floor,
                                    );
                                    assert_eq!(alive, any);
                                    for q in 0..4 {
                                        assert_eq!(
                                            alive && load[q] >= floor[ids[q]],
                                            support & (1 << q) != 0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fam_rref_matches_brute_force_syndromes() {
        let rows: Vec<Vec<u16>> = vec![
            vec![0, 1],
            vec![2, 3],
            vec![4, 5],
            vec![0, 2],
            vec![1, 4],
            vec![3, 5],
            vec![0, 3],
            vec![1, 5],
            vec![2],
        ];
        let groups = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let fams = PpDisjointFams::checked(6, &rows, groups, MAX_PAIRS).expect("fams");
        let s87 = PpMoatS87::from_fams(&fams, &rows).expect("from_fams");
        assert!(s87.rank >= 1 && s87.k <= 16);
        for x in 0u16..64 {
            let mut fam_par = 0u8;
            for (a, g) in fams.groups.iter().enumerate() {
                let mut odd = 0u32;
                for &r in g {
                    let mut p = 0u32;
                    for &q in &rows[r as usize] {
                        if ((x >> q) & 1) != 0 {
                            p ^= 1;
                        }
                    }
                    odd ^= p;
                }
                if odd != 0 {
                    fam_par |= 1u8 << a;
                }
            }
            let v0 = s87.solve_v0(0, fam_par).expect("consistent syndrome");
            let mut gx = 0u16;
            for q in 0..6 {
                if ((x >> q) & 1) != 0 {
                    gx ^= 1u16 << s87.group_of[q];
                }
            }
            let diff = gx ^ v0;
            assert!(
                s87.kernel.contains(&diff),
                "x={x:#x} gx={gx:#x} v0={v0:#x} not in kernel"
            );
        }
    }

    #[test]
    fn conjunction_covers_overlapping_and_prefix_options() {
        let child_support = |free: u64, possible: u64, dead: u64, forced: u64| -> u64 {
            free & ((possible & !dead) | forced)
        };
        for pivot in 1u64..16 {
            for row in 0u64..16 {
                for free in 0u64..16 {
                    for rhs in 0..2 {
                        for b in 0..=4 {
                            for prefix in [false, true] {
                                let valid = |x: u64| {
                                    x & !free == 0
                                        && x.count_ones() <= b
                                        && (x & pivot).count_ones() & 1 == 1
                                        && (x & row).count_ones() & 1 == rhs
                                };
                                let mut truth = 0;
                                for x in 0..16 {
                                    if valid(x) {
                                        truth |= x;
                                    }
                                }
                                let mut union = 0;
                                let mut before = 0;
                                for q in 0..4 {
                                    let bit = 1 << q;
                                    if free & pivot & bit == 0 {
                                        continue;
                                    }
                                    let mut alive = false;
                                    let mut rest = 0;
                                    for x in 0..16 {
                                        if valid(x)
                                            && x & bit != 0
                                            && (!prefix || x & before == 0)
                                        {
                                            alive = true;
                                            rest |= x & !bit;
                                        }
                                    }
                                    if alive {
                                        let possible = free & !bit;
                                        let dead = possible & !rest;
                                        union |= child_support(free, possible, dead, bit);
                                    } else if !prefix {
                                        assert_eq!(truth & bit, 0);
                                    }
                                    before |= bit;
                                }
                                assert_eq!(union, truth);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn radar_boundaries() {
        assert!(!radar_extra_a(8, 4, 24, 30));
        assert!(radar_extra_a(8, 6, 24, 48));
        assert!(!radar_extra_a(6, 7, 24, 49));
        assert!(radar_extra_a(6, 8, 24, 48));
        assert!(!radar_wake(8, 20, 4, 60, 16, 16));
        assert!(radar_wake(8, 20, 4, 56, 24, 16)); // slack = 80 - 56 = 24 <= 4*6
        assert!(!radar_wake(8, 20, 4, 55, 24, 16)); // slack = 25 > 24
        assert!(radar_wake(6, 20, 4, 40, 36, 32)); // slack = 40 <= 4*10
        assert!(radar_wake(9, 20, 4, 64, 24, 16)); // slack = 16 <= 4*4
        assert!(!radar_wake(9, 20, 4, 63, 24, 16)); // slack = 17 > 16
    }
}
