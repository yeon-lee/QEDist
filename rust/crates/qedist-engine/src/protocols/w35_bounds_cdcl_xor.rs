#![forbid(unsafe_code)]

use super::w35_bounds_mitm_table::{
    bit, image, ones, toggle, word_count, xor, Decision, Deps, NodeRef, SectorRef, Words,
};
use std::convert::TryFrom;
use std::mem::size_of;

#[derive(Debug, Clone, Copy)]
pub struct CdclLimits {
    pub max_conflicts: u64,
    pub max_word_ops: u64,
    pub max_learned_bytes: usize,
}

/// Raw row prices are independently checked against the node on entry.
/// Zero-priced rows may be present, including redundant rows.
pub struct Pricing<'a> {
    pub epoch: u64,
    pub scale: u8,
    pub row_prices: &'a [u8],
    pub deps: Deps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalMode {
    Lazy,
    Eager,
    Both,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub conflicts: u64,
    pub word_ops: u64,
    pub learned_bytes: usize,
    pub lazy_blocks: u64,
    pub eager_blocks: u64,
    pub backjumps: u64,
}

pub struct CdclScratch {
    pub mode: LogicalMode,
    /// First physical site in the wrapped decision order.
    pub anchor: u32,
    pub stats: Stats,
    residual: Vec<Words>,
}

impl Default for CdclScratch {
    fn default() -> Self {
        Self {
            mode: LogicalMode::Both, anchor: 0, stats: Stats::default(),
            residual: Vec::new(),
        }
    }
}

type Lit = usize;
type Work<T> = Result<T, ()>;

fn literal(v: usize, value: bool) -> Lit {
    2 * v + usize::from(!value)
}

fn var(lit: Lit) -> usize {
    lit / 2
}

fn positive(lit: Lit) -> bool {
    lit & 1 == 0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    Propagation,
    Eager,
    Model,
}

struct Conflict {
    clause: Vec<Lit>,
    origin: Origin,
}

enum Step {
    Quiet,
    Changed,
    Conflict(Conflict),
}

struct Core {
    values: Vec<i8>,
    levels: Vec<usize>,
    reason: Vec<Option<usize>>,
    trail: Vec<Lit>,
    starts: Vec<usize>,
    head: usize,
    clauses: Vec<Box<[Lit]>>,
    watch: Vec<Vec<usize>>,
    limits: CdclLimits,
    stats: Stats,
}

impl Core {
    fn new(n: usize, limits: CdclLimits) -> Work<Self> {
        let literals = n.checked_mul(2).ok_or(())?;
        Ok(Self {
            values: vec![-1; n], levels: vec![0; n], reason: vec![None; n],
            trail: Vec::with_capacity(n), starts: Vec::new(), head: 0,
            clauses: Vec::new(), watch: vec![Vec::new(); literals],
            limits, stats: Stats::default(),
        })
    }

    fn pay(&mut self, units: usize) -> Work<()> {
        let total = self.stats.word_ops.checked_add(u64::try_from(units).map_err(|_| ())?)
            .ok_or(())?;
        if total > self.limits.max_word_ops {
            return Err(());
        }
        self.stats.word_ops = total;
        Ok(())
    }

    fn truth(&self, lit: Lit) -> i8 {
        let value = self.values[var(lit)];
        if value < 0 {
            -1
        } else {
            i8::from((value == 1) == positive(lit))
        }
    }

    fn depth(&self) -> usize {
        self.starts.len()
    }

    fn assign(&mut self, lit: Lit, reason: Option<usize>) {
        let v = var(lit);
        debug_assert_eq!(self.values[v], -1);
        let depth = self.depth();
        self.values[v] = i8::from(positive(lit));
        self.levels[v] = depth;
        self.reason[v] = reason;
        self.trail.push(lit);
    }

    fn decide(&mut self, lit: Lit) {
        self.starts.push(self.trail.len());
        self.assign(lit, None);
    }

    fn undo(&mut self, level: usize) {
        if level >= self.depth() {
            return;
        }
        let keep = self.starts[level];
        for lit in self.trail.drain(keep..) {
            let v = var(lit);
            self.values[v] = -1;
            self.levels[v] = 0;
            self.reason[v] = None;
        }
        self.starts.truncate(level);
        self.head = self.head.min(keep);
    }

    /// Learned storage charges literal payload, clause descriptor and watch
    /// entries. Native reasons live in the same capped arena until node exit.
    fn store(&mut self, lits: Vec<Lit>, watched: bool) -> Work<usize> {
        let watches = if watched { lits.len().min(2) } else { 0 };
        let bytes = lits.len().checked_add(watches)
            .and_then(|x| x.checked_mul(size_of::<usize>()))
            .and_then(|x| x.checked_add(size_of::<Box<[Lit]>>()))
            .and_then(|x| x.checked_add(self.stats.learned_bytes)).ok_or(())?;
        if bytes > self.limits.max_learned_bytes {
            return Err(());
        }
        let id = self.clauses.len();
        self.clauses.try_reserve(1).map_err(|_| ())?;
        for &lit in lits.iter().take(watches) {
            self.watch[lit].try_reserve(1).map_err(|_| ())?;
        }
        for &lit in lits.iter().take(watches) {
            self.watch[lit].push(id);
        }
        self.clauses.push(lits.into_boxed_slice());
        self.stats.learned_bytes = bytes;
        Ok(id)
    }

    fn blocker(&mut self) -> Work<Vec<Lit>> {
        self.pay(self.trail.len())?;
        // Reverse trail order also places the highest-level watches first.
        Ok(self.trail.iter().rev().map(|p| p ^ 1).collect())
    }

    fn imply(&mut self, lit: Lit, mut antecedents: Vec<Lit>) -> Work<()> {
        debug_assert_eq!(self.truth(lit), -1);
        antecedents.push(lit);
        let id = self.store(antecedents, false)?;
        self.assign(lit, Some(id));
        Ok(())
    }

    fn propagate_watches(&mut self) -> Work<Option<Conflict>> {
        while self.head < self.trail.len() {
            let bad = self.trail[self.head] ^ 1;
            self.head += 1;
            let mut i = 0;
            while i < self.watch[bad].len() {
                self.pay(1)?;
                let id = self.watch[bad][i];
                let len = self.clauses[id].len();
                if len == 1 {
                    return Ok(Some(Conflict {
                        clause: vec![bad], origin: Origin::Propagation,
                    }));
                }
                if self.clauses[id][0] == bad {
                    self.clauses[id].swap(0, 1);
                }
                debug_assert_eq!(self.clauses[id][1], bad);
                let other = self.clauses[id][0];
                if self.truth(other) == 1 {
                    i += 1;
                    continue;
                }
                let mut replace = None;
                for j in 2..len {
                    self.pay(1)?;
                    if self.truth(self.clauses[id][j]) != 0 {
                        replace = Some(j);
                        break;
                    }
                }
                if let Some(j) = replace {
                    self.clauses[id].swap(1, j);
                    let moved = self.clauses[id][1];
                    self.watch[bad].swap_remove(i);
                    self.watch[moved].push(id);
                    continue;
                }
                if self.truth(other) == 0 {
                    self.pay(len)?;
                    return Ok(Some(Conflict {
                        clause: self.clauses[id].to_vec(), origin: Origin::Propagation,
                    }));
                }
                self.assign(other, Some(id));
                i += 1;
            }
        }
        Ok(None)
    }

    fn propagate_sum(&mut self, weights: &[u64], bound: u64) -> Work<Step> {
        self.pay(weights.len())?;
        let mut used = 0u64;
        let mut selected = Vec::new();
        for (v, &w) in weights.iter().enumerate() {
            if self.values[v] == 1 && w != 0 {
                used = used.checked_add(w).ok_or(())?;
                selected.push(literal(v, false));
            }
        }
        if used > bound {
            return Ok(Step::Conflict(Conflict {
                clause: selected, origin: Origin::Propagation,
            }));
        }
        let slack = bound - used;
        let mut changed = false;
        self.pay(weights.len())?;
        for (v, &w) in weights.iter().enumerate() {
            if self.values[v] < 0 && w > slack {
                self.pay(selected.len() + 1)?;
                self.imply(literal(v, false), selected.clone())?;
                changed = true;
            }
        }
        Ok(if changed { Step::Changed } else { Step::Quiet })
    }

    /// Resolve backwards through the trail until exactly one literal at
    /// the conflicting decision level remains.
    fn analyze(&mut self, mut clause: Vec<Lit>) -> Work<(Vec<Lit>, usize)> {
        let level = self.depth();
        self.pay(self.values.len())?;
        let mut seen = vec![false; self.values.len()];
        let mut out = vec![0];
        let mut path = 0usize;
        let mut cursor = self.trail.len();
        let mut skip = None;
        loop {
            self.pay(clause.len())?;
            for &q in &clause {
                let v = var(q);
                if skip == Some(v) || seen[v] || self.levels[v] == 0 {
                    continue;
                }
                seen[v] = true;
                if self.levels[v] == level {
                    path += 1;
                } else {
                    out.push(q);
                }
            }
            let p = loop {
                self.pay(1)?;
                cursor = cursor.checked_sub(1).ok_or(())?;
                let lit = self.trail[cursor];
                if seen[var(lit)] && self.levels[var(lit)] == level {
                    break lit;
                }
            };
            path = path.checked_sub(1).ok_or(())?;
            if path == 0 {
                out[0] = p ^ 1;
                break;
            }
            let id = self.reason[var(p)].ok_or(())?;
            clause = self.clauses[id].to_vec();
            skip = Some(var(p));
        }
        self.pay(out.len())?;
        if out.len() == 1 {
            return Ok((out, 0));
        }
        let best = (1..out.len()).max_by_key(|&i| self.levels[var(out[i])]).ok_or(())?;
        out.swap(1, best);
        let back = self.levels[var(out[1])];
        Ok((out, back))
    }

    /// true means a root conflict has already been proved.
    fn resolve(&mut self, conflict: Conflict) -> Work<bool> {
        let high = conflict.clause.iter().map(|&l| self.levels[var(l)]).max().unwrap_or(0);
        if high == 0 {
            return Ok(true);
        }
        if self.stats.conflicts >= self.limits.max_conflicts {
            return Err(());
        }
        self.stats.conflicts += 1;
        match conflict.origin {
            Origin::Eager => self.stats.eager_blocks += 1,
            Origin::Model => self.stats.lazy_blocks += 1,
            Origin::Propagation => {}
        }
        self.undo(high);
        if conflict.origin != Origin::Propagation {
            // Both blockers contain the entire relevant assignment and were
            // built in reverse trail order. Preserve the exact clause as well
            // as the independently derived asserting clause.
            self.store(conflict.clause.clone(), true)?;
        }
        let (learned, back) = self.analyze(conflict.clause)?;
        let asserting = learned[0];
        let id = self.store(learned, true)?;
        if high - back > 1 {
            self.stats.backjumps += 1;
        }
        self.undo(back);
        self.assign(asserting, Some(id));
        Ok(false)
    }
}

struct Equations {
    initial: Vec<Words>,
    sites: Vec<usize>,
}

impl Equations {
    fn new(
        core: &mut Core,
        sector: &SectorRef<'_>,
        node: &NodeRef<'_>,
        sites: Vec<usize>,
    ) -> Work<Self> {
        let n = sites.len();
        let width = word_count(n.checked_add(1).ok_or(())?);
        let rows = sector.rows as usize;
        core.pay(rows.checked_mul(width).ok_or(())?)?;
        let mut initial = vec![vec![0; width]; rows];
        for (v, &physical) in sites.iter().enumerate() {
            core.pay(sector.h[physical].len())?;
            for r in ones(&sector.h[physical]) {
                core.pay(1)?;
                toggle(&mut initial[r], v);
            }
        }
        for r in ones(node.syndrome) {
            toggle(&mut initial[r], n);
        }
        Ok(Self { initial, sites })
    }

    fn propagate(
        &self,
        core: &mut Core,
        residual: &mut Vec<Words>,
        sector: &SectorRef<'_>,
        target: Option<&[u64]>,
    ) -> Work<Step> {
        let n = self.sites.len();
        let width = word_count(n + 1);
        core.pay(width.checked_mul(self.initial.len()).ok_or(())?)?;
        residual.clone_from(&self.initial);
        let mut known = vec![0; width];
        let mut selected = vec![0; width];
        core.pay(core.trail.len())?;
        for &lit in &core.trail {
            toggle(&mut known, var(lit));
            if positive(lit) {
                toggle(&mut selected, var(lit));
            }
        }
        for row in residual.iter_mut() {
            core.pay(width)?;
            let mut parity = 0;
            for j in 0..width {
                parity ^= (row[j] & selected[j]).count_ones() & 1;
                row[j] &= !known[j];
            }
            if parity != 0 {
                toggle(row, n);
            }
        }

        let mut pivots = Vec::new();
        for v in 0..n {
            let rank = pivots.len();
            if rank == residual.len() {
                break;
            }
            if core.values[v] >= 0 {
                continue;
            }
            let mut found = None;
            for (i, row) in residual.iter().enumerate().skip(rank) {
                core.pay(1)?;
                if bit(row, v) {
                    found = Some(i);
                    break;
                }
            }
            let Some(i) = found else { continue };
            residual.swap(rank, i);
            core.pay(width)?;
            let pivot = residual[rank].clone();
            for (j, row) in residual.iter_mut().enumerate() {
                core.pay(1)?;
                if j != rank && bit(row, v) {
                    core.pay(width)?;
                    xor(row, &pivot);
                }
            }
            pivots.push(v);
        }

        for row in &residual[pivots.len()..] {
            core.pay(1)?;
            if bit(row, n) {
                return Ok(Step::Conflict(Conflict {
                    clause: core.blocker()?, origin: Origin::Propagation,
                }));
            }
        }
        let mut changed = false;
        for (&v, row) in pivots.iter().zip(residual.iter()) {
            core.pay(width)?;
            let rhs = bit(row, n);
            let weight: u64 = row.iter().map(|w| u64::from(w.count_ones())).sum();
            if weight == 1 + u64::from(rhs) {
                let reason = core.blocker()?;
                core.imply(literal(v, rhs), reason)?;
                changed = true;
            }
        }
        if changed {
            return Ok(Step::Changed);
        }

        let (Some(o), Some((_, logical))) = (target, sector.logical) else {
            return Ok(Step::Quiet);
        };
        // Free coordinates are zero in the particular solution. An assigned
        // one contributes its original logical column, as does an RHS-one pivot.
        core.pay(o.len())?;
        let mut label = vec![0; o.len()];
        core.pay(core.trail.len())?;
        for idx in 0..core.trail.len() {
            let lit = core.trail[idx];
            if positive(lit) {
                core.pay(o.len())?;
                xor(&mut label, &logical[self.sites[var(lit)]]);
            }
        }
        let mut pivot_var = vec![false; n];
        for (&v, row) in pivots.iter().zip(residual.iter()) {
            pivot_var[v] = true;
            if bit(row, n) {
                core.pay(o.len())?;
                xor(&mut label, &logical[self.sites[v]]);
            }
        }
        core.pay(o.len())?;
        if label != o {
            return Ok(Step::Quiet);
        }

        // For free coordinate j the homogeneous basis vector has bit j and
        // precisely the pivot bits whose RREF rows contain j.
        core.pay(o.len())?;
        let mut delta = vec![0; o.len()];
        for (j, &is_pivot) in pivot_var.iter().enumerate() {
            core.pay(1)?;
            if is_pivot || core.values[j] >= 0 {
                continue;
            }
            core.pay(o.len())?;
            delta.copy_from_slice(&logical[self.sites[j]]);
            for (&v, row) in pivots.iter().zip(residual.iter()) {
                core.pay(1)?;
                if bit(row, j) {
                    core.pay(o.len())?;
                    xor(&mut delta, &logical[self.sites[v]]);
                }
            }
            core.pay(o.len())?;
            if delta.iter().any(|&w| w != 0) {
                return Ok(Step::Quiet);
            }
        }
        Ok(Step::Conflict(Conflict { clause: core.blocker()?, origin: Origin::Eager }))
    }
}

struct Sum {
    weights: Vec<u64>,
    bound: u64,
}

enum PriceResult {
    Constraint(Sum),
    Impossible,
}

fn check_price(
    core: &mut Core,
    sector: &SectorRef<'_>,
    node: &NodeRef<'_>,
    sites: &[usize],
    price: &Pricing<'_>,
) -> Work<PriceResult> {
    if price.epoch != node.state_epoch || !matches!(price.scale, 4 | 16)
        || price.row_prices.len() != sector.rows as usize
    {
        return Err(());
    }
    let scale = i64::from(price.scale);
    let mut objective = 0i64;
    core.pay(node.syndrome.len())?;
    for r in ones(node.syndrome) {
        core.pay(1)?;
        objective = objective.checked_add(i64::from(price.row_prices[r])).ok_or(())?;
    }
    let mut weights = Vec::with_capacity(sites.len());
    for &v in sites {
        core.pay(sector.h[v].len())?;
        let mut load = 0i64;
        for r in ones(&sector.h[v]) {
            core.pay(1)?;
            load += i64::from(price.row_prices[r]);
            if load > scale {
                return Err(());
            }
        }
        weights.push((scale - load) as u64);
    }
    let gap = scale.checked_mul(node.remaining)
        .and_then(|x| x.checked_sub(objective)).ok_or(())?;
    Ok(if gap < 0 {
        PriceResult::Impossible
    } else {
        PriceResult::Constraint(Sum { weights, bound: gap as u64 })
    })
}

fn search(
    core: &mut Core,
    sector: &SectorRef<'_>,
    node: &NodeRef<'_>,
    price: Option<&Pricing<'_>>,
    scratch: &mut CdclScratch,
    sites: Vec<usize>,
) -> Work<Decision> {
    let deps = Deps(node.live_deps.0 | 1 | 2 | 4 | price.map_or(0, |p| p.deps.0));
    if node.remaining < 0 {
        return Ok(Decision::Exclude(deps));
    }
    let n = sites.len();
    let card = Sum { weights: vec![1; n], bound: node.remaining as u64 };
    let priced = match price {
        None => None,
        Some(p) => match check_price(core, sector, node, &sites, p)? {
            PriceResult::Impossible => return Ok(Decision::Exclude(deps)),
            PriceResult::Constraint(sum) => Some(sum),
        },
    };
    let equations = Equations::new(core, sector, node, sites)?;
    let eager_target = if scratch.mode == LogicalMode::Lazy {
        None
    } else if let Some((rows, cols)) = sector.logical {
        let width = word_count(rows as usize);
        core.pay(node.selected.len().saturating_add(width))?;
        core.pay(width.checked_mul(ones(node.selected).count()).ok_or(())?)?;
        Some(image(cols, node.selected, width))
    } else {
        None
    };

    loop {
        let mut step = if let Some(c) = core.propagate_watches()? {
            Step::Conflict(c)
        } else {
            core.propagate_sum(&card.weights, card.bound)?
        };
        if matches!(step, Step::Quiet) {
            if let Some(sum) = &priced {
                step = core.propagate_sum(&sum.weights, sum.bound)?;
            }
        }
        if matches!(step, Step::Quiet) {
            step = equations.propagate(
                core, &mut scratch.residual, sector, eager_target.as_deref(),
            )?;
        }

        let conflict = match step {
            Step::Changed => continue,
            Step::Conflict(c) => c,
            Step::Quiet => {
                core.pay(n)?;
                if let Some(v) = core.values.iter().position(|&value| value < 0) {
                    if core.stats.conflicts >= core.limits.max_conflicts {
                        return Err(());
                    }
                    core.decide(literal(v, false));
                    continue;
                }
                let mut full = node.selected.to_vec();
                for (v, &physical) in equations.sites.iter().enumerate() {
                    if core.values[v] == 1 {
                        toggle(&mut full, physical);
                    }
                }
                match sector.physical(&full, node.domain) {
                    Some(Some(w)) => return Ok(Decision::Witness(w)),
                    None => return Ok(Decision::Defer),
                    Some(None) => {}
                }
                // In eager mode a complete-frame trivial model already
                // conflicts in the affine check. A domain or terminal rejection
                // still excludes this one complete physical assignment.
                Conflict { clause: core.blocker()?, origin: Origin::Model }
            }
        };
        if core.resolve(conflict)? {
            return Ok(Decision::Exclude(deps));
        }
    }
}

pub fn decide_tail(
    sector: &SectorRef<'_>,
    node: &NodeRef<'_>,
    price: Option<&Pricing<'_>>,
    limits: CdclLimits,
    scratch: &mut CdclScratch,
) -> Decision {
    scratch.stats = Stats::default();
    let n = sector.n() as usize;
    let anchor = scratch.anchor as usize;
    if (n == 0 && anchor != 0) || (n != 0 && anchor >= n) || !sector.valid_node(node) {
        return Decision::Defer;
    }
    let sites: Vec<_> = (anchor..n).chain(0..anchor).filter(|&i| bit(node.live, i)).collect();
    let Ok(mut core) = Core::new(sites.len(), limits) else { return Decision::Defer };
    let answer = search(&mut core, sector, node, price, scratch, sites).unwrap_or(Decision::Defer);
    scratch.stats = core.stats;
    // Retain row capacities for the next call. The next equation system
    // overwrites all rows before reading them. Clauses and reasons die here.
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: CdclLimits = CdclLimits {
        max_conflicts: 100_000,
        max_word_ops: 100_000_000,
        max_learned_bytes: 32 << 20,
    };

    fn accept(_: &[u32]) -> bool { true }
    fn terminal(_: &[u32]) -> Option<bool> { Some(true) }

    #[test]
    fn trivial_model_preserves_nontrivial_superset() {
        let h = vec![vec![1], vec![1], vec![0], vec![0]];
        let l = vec![vec![0], vec![0], vec![0], vec![1]];
        let g = vec![vec![3], vec![4]];
        let sector = SectorRef::new(1, &h, &g, Some((1, &l)), &terminal).unwrap();
        let node = NodeRef {
            selected: &[1], fixed_zero: &[0], live: &[14], syndrome: &[1], logical: Some(&[0]),
            remaining: 2, state_epoch: 5, live_deps: Deps(1), domain: &accept,
        };
        for mode in [LogicalMode::Lazy, LogicalMode::Eager, LogicalMode::Both] {
            let mut scratch = CdclScratch { mode, ..Default::default() };
            assert_eq!(decide_tail(&sector, &node, None, LIMITS, &mut scratch),
                Decision::Witness(vec![0,1,3]));
            if mode == LogicalMode::Lazy {
                assert!(scratch.stats.lazy_blocks > 0);
            } else {
                assert!(scratch.stats.eager_blocks > 0);
                assert_eq!(scratch.stats.lazy_blocks, 0);
            }
        }
        // Lack of a certified L frame still permits exact G membership.
        let lazy = SectorRef::new(1, &h, &g, None, &terminal).unwrap();
        let bare = NodeRef { logical: None, ..node };
        assert_eq!(decide_tail(&lazy, &bare, None, LIMITS, &mut CdclScratch::default()),
            Decision::Witness(vec![0,1,3]));
    }

    #[test]
    fn conflict_and_storage_caps_are_deterministic() {
        let h = vec![vec![0]; 4];
        let l = vec![vec![1], vec![2], vec![4], vec![8]];
        let sector = SectorRef::new(1, &h, &[], Some((4, &l)), &terminal).unwrap();
        let reject = |_: &[u32]| false;
        let node = NodeRef {
            selected: &[0], fixed_zero: &[0], live: &[15], syndrome: &[0], logical: None,
            remaining: 4, state_epoch: 0, live_deps: Deps(0), domain: &reject,
        };
        let mut s = CdclScratch { mode: LogicalMode::Lazy, ..Default::default() };
        let limited = CdclLimits { max_conflicts: 1, ..LIMITS };
        assert_eq!(decide_tail(&sector, &node, None, limited, &mut s), Decision::Defer);
        let first = s.stats;
        assert_eq!(first.conflicts, 1);
        assert_eq!(decide_tail(&sector, &node, None, limited, &mut s), Decision::Defer);
        assert_eq!(s.stats, first);
        for limits in [
            CdclLimits { max_word_ops: 0, ..LIMITS },
            CdclLimits { max_learned_bytes: 0, ..LIMITS },
        ] {
            assert_eq!(decide_tail(&sector, &node, None, limits, &mut s), Decision::Defer);
        }
        assert!(matches!(decide_tail(&sector, &node, None, LIMITS, &mut s),
            Decision::Exclude(_)));
    }

    #[test]
    fn physical_verifier_unknown_defers() {
        let h = vec![vec![0]];
        let unknown = |_: &[u32]| None;
        let sector = SectorRef::new(1, &h, &[], None, &unknown).unwrap();
        let node = NodeRef {
            selected: &[1], fixed_zero: &[0], live: &[0], syndrome: &[0], logical: None,
            remaining: 0, state_epoch: 0, live_deps: Deps(0), domain: &accept,
        };
        assert_eq!(decide_tail(&sector, &node, None, LIMITS, &mut CdclScratch::default()),
            Decision::Defer);
    }

    #[test]
    fn sum_reasons_use_selected_antecedents_and_strict_excess() {
        let mut core = Core::new(4, LIMITS).unwrap();
        core.decide(literal(0, true));
        assert!(matches!(core.propagate_sum(&[2,3,4,0], 5).unwrap(), Step::Changed));
        assert_eq!(core.values, vec![1,-1,0,-1]);
        let id = core.reason[2].unwrap();
        assert_eq!(&*core.clauses[id], &[literal(0,false), literal(2,false)]);
        core.decide(literal(1, true));
        assert!(matches!(core.propagate_sum(&[2,3,4,0], 5).unwrap(), Step::Quiet));
        let Step::Conflict(c) = core.propagate_sum(&[1;4], 1).unwrap() else {
            panic!("selected pair must exceed cardinality one")
        };
        assert_eq!(c.clause, vec![literal(0,false), literal(1,false)]);
    }

    #[test]
    fn certified_price_uses_unrounded_gap_and_epoch() {
        let h = vec![vec![3], vec![1], vec![2], vec![0]];
        let sector = SectorRef::new(2, &h, &[], None, &terminal).unwrap();
        let node = NodeRef {
            selected: &[1], fixed_zero: &[0], live: &[14], syndrome: &[3], logical: None,
            remaining: 2, state_epoch: 9, live_deps: Deps(1), domain: &accept,
        };
        let p = Pricing { epoch: 9, scale: 4, row_prices: &[3,2], deps: Deps(1) };
        let mut core = Core::new(3, LIMITS).unwrap();
        let PriceResult::Constraint(sum) =
            check_price(&mut core, &sector, &node, &[1,2,3], &p).unwrap()
        else { panic!("gap three must survive") };
        assert_eq!((sum.weights.as_slice(), sum.bound), (&[1,2,4][..], 3));
        assert!(matches!(core.propagate_sum(&sum.weights, sum.bound).unwrap(), Step::Changed));
        assert_eq!(core.values, vec![-1,-1,0]);
        let mut scratch = CdclScratch::default();
        assert_eq!(decide_tail(&sector, &node, Some(&p), LIMITS, &mut scratch),
            Decision::Witness(vec![0,1,2]));
        let stale = Pricing { epoch: 8, ..p };
        assert_eq!(decide_tail(&sector, &node, Some(&stale), LIMITS, &mut scratch),
            Decision::Defer);
    }

    #[test]
    fn watches_first_uip_and_nonchronological_undo() {
        let mut c = Core::new(4, LIMITS).unwrap();
        let (a, b, q, d) = (literal(0,true), literal(1,true), literal(2,true), literal(3,true));
        c.store(vec![a^1, q^1, d], true).unwrap();
        c.store(vec![a^1, q^1, d^1], true).unwrap();
        c.decide(a);
        assert!(c.propagate_watches().unwrap().is_none());
        c.decide(b);
        assert!(c.propagate_watches().unwrap().is_none());
        c.decide(q);
        let conflict = c.propagate_watches().unwrap().unwrap();
        assert!(!c.resolve(conflict).unwrap());
        assert_eq!(c.depth(), 1);
        assert_eq!(c.values, vec![1,-1,0,-1]);
        assert_eq!(c.stats.backjumps, 1);
        assert!(c.propagate_watches().unwrap().is_none());
        c.undo(0);
        assert_eq!(c.values, vec![-1;4]);
        assert!(c.reason.iter().all(Option::is_none));
    }

    #[test]
    fn eager_empty_clause_and_high_logical_bit() {
        let h = vec![vec![0]];
        let trivial = vec![vec![0; 9]];
        let all_trivial =
            SectorRef::new(1, &h, &[vec![1]], Some((513, &trivial)), &terminal).unwrap();
        let node = NodeRef {
            selected: &[0], fixed_zero: &[0], live: &[1], syndrome: &[0], logical: None,
            remaining: 1, state_epoch: 0, live_deps: Deps(0), domain: &accept,
        };
        let limits = CdclLimits { max_conflicts: 0, max_learned_bytes: 0, ..LIMITS };
        let mut scratch = CdclScratch { mode: LogicalMode::Eager, ..Default::default() };
        assert!(matches!(decide_tail(&all_trivial, &node, None, limits, &mut scratch),
            Decision::Exclude(_)));
        let mut nontrivial = trivial;
        toggle(&mut nontrivial[0], 512);
        let sector = SectorRef::new(1, &h, &[], Some((513, &nontrivial)), &terminal).unwrap();
        assert_eq!(decide_tail(&sector, &node, None, LIMITS, &mut scratch),
            Decision::Witness(vec![0]));
    }

    fn small_image(cols: &[Words], mask: u64) -> u64 {
        cols.iter().enumerate().filter(|(i, _)| mask & (1u64 << i) != 0)
            .fold(0, |s, (_, c)| s ^ c[0])
    }

    #[test]
    fn differential_against_physical_enumeration() {
        let mut state = 0xc47a_192du32;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for case in 0..120 {
            let n = 1 + (random() % 7) as usize;
            let limit = 1u64 << n;
            let mask = limit - 1;
            let h: Vec<_> = (0..n).map(|i| vec![match case % 4 {
                0 => 0,
                1 => 1 << (i % 2),
                _ => u64::from(random() & 7),
            }]).collect();
            let l: Vec<_> = (0..n).map(|_| vec![u64::from(random() & 3)]).collect();
            let g: Vec<_> = (1..limit)
                .filter(|&x| small_image(&h,x) == 0 && small_image(&l,x) == 0)
                .map(|x| vec![x]).collect();
            let sector = SectorRef::new(3, &h, &g, Some((2, &l)), &terminal).unwrap();
            let p = u64::from(random()) & mask;
            let f = u64::from(random()) & mask & !p;
            let z = mask & !(p | f);
            let s = small_image(&h, p);
            let o = small_image(&l, p);
            for budget in 0..=n {
                let node = NodeRef {
                    selected: &[p], fixed_zero: &[z], live: &[f], syndrome: &[s],
                    logical: Some(&[o]), remaining: budget as i64, state_epoch: 7,
                    live_deps: Deps(1), domain: &accept,
                };
                let expected = (0..limit).any(|x| {
                    x & !f == 0 && x.count_ones() as usize <= budget
                        && small_image(&h, x) == s && small_image(&l, x) != o
                });
                for mode in [LogicalMode::Lazy, LogicalMode::Eager, LogicalMode::Both] {
                    let mut scratch = CdclScratch {
                        mode, anchor: (case as usize % n) as u32, ..Default::default()
                    };
                    let price = Pricing {
                        epoch: 7, scale: 4, row_prices: &[1,1,1], deps: Deps(1),
                    };
                    for pricing in [None, Some(&price)] {
                        let result = decide_tail(&sector, &node, pricing, LIMITS, &mut scratch);
                        match result {
                            Decision::Witness(w) => {
                                assert!(expected, "case {case}");
                                let full = w.iter().fold(0u64, |a, &i| a | (1u64 << i));
                                assert_eq!(full & p, p);
                                let tail = full ^ p;
                                assert_eq!(tail & !f, 0);
                                assert!(tail.count_ones() as usize <= budget);
                                assert_eq!(small_image(&h, full), 0);
                                assert_ne!(small_image(&l, full), 0);
                            }
                            Decision::Exclude(_) => assert!(!expected, "case {case}"),
                            Decision::Defer => panic!("unexpected cap or invalid node in case {case}"),
                        }
                    }
                }
            }
        }
    }
}
