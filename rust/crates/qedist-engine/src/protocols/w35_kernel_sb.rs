//! Wave 35 Kernel P3 & P4: Top-Ply Probe-Guided Strong Branching (plies 1..=5),
//! `LockedOptions` sibling-zero spine isolation (protecting the `111` adversary),
//! `W-2, W-1` Trace-Trained Row/Pivot Scoring, and Deterministic Integer `EPOCH_NODES = 4096`
//! Discounted-Success Bandit (`--bandit-coker-rows`, zero float / zero ISA drift).

use std::cmp::{Ordering, Reverse};
use std::mem;

/// Fixed logical node epoch for deterministic `--bandit-coker-rows` block updates (`pillar5 §3`).
pub const BANDIT_EPOCH_NODES: u64 = 4096;
/// Number of 64-row blocks active simultaneously in the 512-lane window (`8 * 64 = 512`).
pub const BANDIT_ACTIVE_BLOCKS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbTier {
    Other,
    One,
    Two,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeKind {
    D2Even,
    S12D4,
}

#[derive(Clone, Copy)]
pub struct SbGate {
    pub enabled: bool,
    pub tier: SbTier,
    pub wt: usize,
    pub budget: i32,
    pub parent_slack: i32,
    pub tier_two_s12_d4: bool,
}

#[derive(Clone, Copy)]
pub struct CandidateCheck<'a> {
    /// Stable original check ID.
    pub id: usize,
    /// Distinct, currently unassigned sites in canonical sibling order.
    pub options: &'a [usize],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeOutcome {
    Impossible,
    Open { child_slack: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceArm {
    Check,
    CokerRow,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceCountsEntry {
    pub hits: u64,
    pub trials: u64,
}

/// Adapter trait matching `prep_cache::TraceRowPivotView` (W35 Accelerator #3).
pub trait TraceCountsSource {
    fn counts(&self, arm: TraceArm, id: usize) -> TraceCountsEntry;
}

/// Worker-local trace accumulator for `--emit-trace-stats`.
#[derive(Clone, Debug)]
pub struct TracePivotTracker {
    checks: Vec<TraceCountsEntry>,
    rows: Vec<TraceCountsEntry>,
}

impl TracePivotTracker {
    pub fn new(checks: usize, rows: usize) -> Self {
        Self {
            checks: vec![TraceCountsEntry::default(); checks],
            rows: vec![TraceCountsEntry::default(); rows],
        }
    }

    #[inline]
    pub fn record(&mut self, arm: TraceArm, id: usize, hit: bool) {
        let table = match arm {
            TraceArm::Check => &mut self.checks,
            TraceArm::CokerRow => &mut self.rows,
        };
        if let Some(c) = table.get_mut(id) {
            c.trials = c.trials.saturating_add(1);
            c.hits = c.hits.saturating_add(u64::from(hit));
        }
    }

    pub fn merge(&mut self, other: &Self) {
        assert_eq!(self.checks.len(), other.checks.len());
        assert_eq!(self.rows.len(), other.rows.len());
        for (a, b) in self
            .checks
            .iter_mut()
            .zip(&other.checks)
            .chain(self.rows.iter_mut().zip(&other.rows))
        {
            a.hits = a.hits.saturating_add(b.hits);
            a.trials = a.trials.saturating_add(b.trials);
        }
    }
}

impl TraceCountsSource for TracePivotTracker {
    fn counts(&self, arm: TraceArm, id: usize) -> TraceCountsEntry {
        let table = match arm {
            TraceArm::Check => &self.checks,
            TraceArm::CokerRow => &self.rows,
        };
        table.get(id).copied().unwrap_or_default()
    }
}

/// Frozen `W-2, W-1` trace history used to bias check & 512-lane coker row ordering on `W`.
#[derive(Clone, Copy, Default)]
pub struct TraceHistory<'a> {
    pub w_minus_2: Option<&'a dyn TraceCountsSource>,
    pub w_minus_1: Option<&'a dyn TraceCountsSource>,
}

impl TraceHistory<'_> {
    fn rate(source: Option<&dyn TraceCountsSource>, arm: TraceArm, id: usize) -> Option<u32> {
        let c = source?.counts(arm, id);
        if c.trials == 0 {
            return None;
        }
        let hits = u128::from(c.hits.min(c.trials));
        let trials = u128::from(c.trials);
        Some((((hits + 1) << 16) / (trials + 2)) as u32)
    }

    /// Two-weight integer EWMA (`alpha = 2/3` for `W-1`), zero floating point.
    pub fn priority(&self, arm: TraceArm, id: usize) -> u32 {
        match (
            Self::rate(self.w_minus_2, arm, id),
            Self::rate(self.w_minus_1, arm, id),
        ) {
            (Some(a), Some(b)) => (a + 2 * b) / 3,
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => 1 << 15,
        }
    }

    pub fn order_rows(&self, rows: &mut [usize]) {
        rows.sort_unstable_by_key(|&r| (Reverse(self.priority(TraceArm::CokerRow, r)), r));
    }
}

/// Deterministic integer discounted-success bandit over 64-row coker blocks (`EPOCH_NODES = 4096`).
/// Strictly integer arithmetic -> 100% bit-identical across scalar/AVX2/AVX-512 & `gmt`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CokerRowBandit {
    pub epoch: u64,
    pub nodes_in_epoch: u64,
    pub priors_q16: Vec<u32>,
    pub hits_ema: Vec<u64>,
    pub evals_ema: Vec<u64>,
    pub delta_hits: Vec<u64>,
    pub delta_evals: Vec<u64>,
    pub active_blocks: Vec<usize>,
}

impl CokerRowBandit {
    pub fn new(priors_q16: Vec<u32>) -> Self {
        let n_blocks = priors_q16.len();
        let clamped: Vec<u32> = priors_q16.into_iter().map(|p| p.min(65_536)).collect();
        let mut s = Self {
            epoch: 0,
            nodes_in_epoch: 0,
            priors_q16: clamped,
            hits_ema: vec![0; n_blocks],
            evals_ema: vec![0; n_blocks],
            delta_hits: vec![0; n_blocks],
            delta_evals: vec![0; n_blocks],
            active_blocks: Vec::with_capacity(BANDIT_ACTIVE_BLOCKS.min(n_blocks)),
        };
        s.select_active_blocks();
        s
    }

    #[inline]
    pub fn record_block_eval(&mut self, block_id: usize, hit: bool) {
        if let Some(e) = self.delta_evals.get_mut(block_id) {
            *e = e.saturating_add(1);
        }
        if hit {
            if let Some(h) = self.delta_hits.get_mut(block_id) {
                *h = h.saturating_add(1);
            }
        }
    }

    /// Advance by one real logical node entry; refreshes active blocks every `BANDIT_EPOCH_NODES`.
    #[inline]
    pub fn on_node_enter(&mut self) -> bool {
        self.nodes_in_epoch += 1;
        if self.nodes_in_epoch < BANDIT_EPOCH_NODES {
            return false;
        }
        self.nodes_in_epoch = 0;
        self.epoch += 1;
        for b in 0..self.priors_q16.len() {
            self.hits_ema[b] = (self.hits_ema[b].saturating_mul(7) / 8)
                .saturating_add(self.delta_hits[b]);
            self.evals_ema[b] = (self.evals_ema[b].saturating_mul(7) / 8)
                .saturating_add(self.delta_evals[b]);
            self.delta_hits[b] = 0;
            self.delta_evals[b] = 0;
        }
        self.select_active_blocks();
        true
    }

    fn block_score(&self, b: usize) -> u64 {
        let num = (self.hits_ema[b] as u128)
            .saturating_mul(65_536)
            .saturating_add((self.priors_q16[b] as u128) * 16);
        let den = (self.evals_ema[b] as u128).saturating_add(16);
        (num / den) as u64
    }

    fn select_active_blocks(&mut self) {
        self.active_blocks.clear();
        let n = self.priors_q16.len();
        if n <= BANDIT_ACTIVE_BLOCKS {
            self.active_blocks.extend(0..n);
            return;
        }
        let explore = if self.epoch >= 1 {
            Some(((self.epoch - 1) as usize) % n)
        } else {
            None
        };
        let mut order: Vec<usize> = (0..n).filter(|&b| Some(b) != explore).collect();
        order.sort_unstable_by_key(|&b| (Reverse(self.block_score(b)), b));
        if let Some(ex) = explore {
            self.active_blocks.push(ex);
        }
        let need = BANDIT_ACTIVE_BLOCKS - self.active_blocks.len();
        self.active_blocks.extend(order.into_iter().take(need));
        // Always evaluate chosen blocks in canonical ascending block ID order.
        self.active_blocks.sort_unstable();
    }
}

/// Ordered sibling option package returned by Strong Branching (`turnkey_kernel_tier.md §5`).
/// `impossible` bit `j` refers strictly to `opts[j]` under the sibling-zero spine `opts[0..j] = 0`;
/// NEVER promote a `j > 0` spine prune into a parent-wide `block_site(opts[j])`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockedOptions {
    row: u32,
    opts: Vec<u32>,
    impossible: Vec<u64>,
}

impl LockedOptions {
    pub fn new(row: u32, opts: Vec<u32>) -> Self {
        let w = (opts.len() + 63) / 64;
        Self {
            row,
            opts,
            impossible: vec![0u64; w],
        }
    }

    #[inline]
    pub fn row(&self) -> u32 {
        self.row
    }

    #[inline]
    pub fn opts(&self) -> &[u32] {
        &self.opts
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.opts.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.opts.is_empty()
    }

    #[inline]
    pub fn mark_impossible(&mut self, j: usize) {
        assert!(j < self.opts.len());
        self.impossible[j / 64] |= 1u64 << (j & 63);
    }

    #[inline]
    pub fn is_impossible(&self, j: usize) -> bool {
        assert!(j < self.opts.len());
        (self.impossible[j / 64] >> (j & 63)) & 1 != 0
    }
}

/// Two literal planes for certified parent-valid forced facts.
pub struct ForcedFacts {
    sites: usize,
    planes: Vec<[u64; 2]>,
}

impl ForcedFacts {
    fn new(sites: usize) -> Self {
        let n = sites / 64 + usize::from(sites % 64 != 0);
        Self {
            sites,
            planes: vec![[0; 2]; n],
        }
    }

    fn clear(&mut self) {
        self.planes.fill([0; 2]);
    }

    pub fn mark(&mut self, site: usize, value: bool) {
        assert!(site < self.sites);
        self.planes[site / 64][usize::from(value)] |= 1u64 << (site & 63);
    }

    pub fn contains(&self, site: usize, value: bool) -> bool {
        assert!(site < self.sites);
        self.planes[site / 64][usize::from(value)] & (1u64 << (site & 63)) != 0
    }

    pub fn literals(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.planes.iter().enumerate().flat_map(|(word, pair)| {
            [false, true].into_iter().flat_map(move |value| {
                let mut bits = pair[usize::from(value)];
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    Some((word * 64 + b, value))
                })
            })
        })
    }

    fn any(&self) -> bool {
        self.planes.iter().any(|p| p[0] | p[1] != 0)
    }

    fn conflict(&self) -> bool {
        self.planes.iter().any(|p| p[0] & p[1] != 0)
    }

    fn intersect(&mut self, other: &Self) {
        for (a, b) in self.planes.iter_mut().zip(&other.planes) {
            a[0] &= b[0];
            a[1] &= b[1];
        }
    }

    fn union(&mut self, other: &Self) {
        for (a, b) in self.planes.iter_mut().zip(&other.planes) {
            a[0] |= b[0];
            a[1] |= b[1];
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbVisit {
    pub site: usize,
    /// Original sibling ordinal: child `j` MUST exclude `original_options[..ordinal]`.
    pub ordinal: usize,
    pub child_slack: i32,
}

pub enum SbSelection<'a> {
    Baseline,
    Impossible,
    /// Parent-valid forced literals certified across ALL surviving options of a check.
    Forced(&'a ForcedFacts),
    Branch {
        check_id: usize,
        visits: &'a [SbVisit],
    },
}

fn add_dyadic_term(digits: &mut Vec<i64>, mut d: i64) {
    loop {
        match digits.binary_search(&d) {
            Ok(i) => {
                digits.remove(i);
                d -= 1;
            }
            Err(i) => {
                digits.insert(i, d);
                return;
            }
        }
    }
}

fn compare_dyadic_sum(a: &[i64], b: &[i64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        let cmp = y.cmp(x);
        if cmp != Ordering::Equal {
            return cmp;
        }
    }
    a.len().cmp(&b.len())
}

/// Zero-allocation worker-local Strong Branching scratch for plies `1..=5`.
pub struct StrongBranchScratch {
    k: usize,
    max_options: usize,
    global: ForcedFacts,
    common: ForcedFacts,
    child: ForcedFacts,
    current: Vec<SbVisit>,
    best: Vec<SbVisit>,
    score: Vec<i64>,
    best_score: Vec<i64>,
}

impl StrongBranchScratch {
    pub fn new(sites: usize, max_options: usize, k: usize) -> Self {
        assert!((6..=10).contains(&k));
        Self {
            k,
            max_options,
            global: ForcedFacts::new(sites),
            common: ForcedFacts::new(sites),
            child: ForcedFacts::new(sites),
            current: Vec::with_capacity(max_options),
            best: Vec::with_capacity(max_options),
            score: Vec::with_capacity(max_options),
            best_score: Vec::with_capacity(max_options),
        }
    }

    /// Evaluate top `K` unsatisfied checks on `parent ∧ x[q]=1` (NO sibling-zero spine assumptions
    /// during parent-wide fact harvesting — `111`-adversary safe!).
    pub fn select<'a, F>(
        &'a mut self,
        gate: SbGate,
        candidates: &[CandidateCheck<'_>],
        history: TraceHistory<'_>,
        training: &mut TracePivotTracker,
        mut probe: F,
    ) -> SbSelection<'a>
    where
        F: FnMut(usize, ProbeKind, &mut ForcedFacts) -> ProbeOutcome,
    {
        if !gate.enabled
            || gate.tier == SbTier::Other
            || !(1..=12).contains(&gate.wt)
            || gate.budget < 12
            || candidates.is_empty()
        {
            return SbSelection::Baseline;
        }
        let kind = if gate.tier == SbTier::Two && gate.tier_two_s12_d4 {
            ProbeKind::S12D4
        } else {
            ProbeKind::D2Even
        };

        type Key = (usize, Reverse<u32>, usize, usize);
        let mut top: [Key; 10] = [(0, Reverse(0), 0, 0); 10];
        let mut count = 0;
        for (i, c) in candidates.iter().enumerate() {
            if c.options.is_empty() {
                return SbSelection::Impossible;
            }
            let key = (
                c.options.len(),
                Reverse(history.priority(TraceArm::Check, c.id)),
                c.id,
                i,
            );
            let pos = top[..count].partition_point(|old| old < &key);
            if pos < self.k {
                let end = (count + 1).min(self.k);
                top.copy_within(pos..end - 1, pos + 1);
                top[pos] = key;
                count = end;
            }
        }

        self.global.clear();
        self.best.clear();
        self.best_score.clear();
        let mut winner = None;
        for &(_, _, _, i) in &top[..count] {
            let c = &candidates[i];
            assert!(c.options.len() <= self.max_options);
            self.current.clear();
            self.score.clear();
            let mut aborted_early = false;

            for (ordinal, &site) in c.options.iter().enumerate() {
                self.child.clear();
                self.child.mark(site, true);
                let result = probe(site, kind, &mut self.child);
                // Only `ProbeOutcome::Impossible` or a certified contradiction in `self.child`
                // proves `parent ∧ x[site]=1` infeasible; an `Open { child_slack: < 0 }` score
                // MUST NEVER trigger a parent-wide block or prune!
                let certified_pruned =
                    matches!(result, ProbeOutcome::Impossible) || self.child.conflict();
                let slack = match result {
                    ProbeOutcome::Open { child_slack } if !certified_pruned => {
                        Some(child_slack.max(0))
                    }
                    _ => None,
                };
                training.record(TraceArm::Check, c.id, certified_pruned);
                let Some(child_slack) = slack else {
                    self.global.mark(site, false);
                    continue;
                };

                if self.current.is_empty() {
                    self.common.planes.copy_from_slice(&self.child.planes);
                } else {
                    self.common.intersect(&self.child);
                }
                self.current.push(SbVisit {
                    site,
                    ordinal,
                    child_slack,
                });
                add_dyadic_term(
                    &mut self.score,
                    i64::from(gate.parent_slack) - i64::from(child_slack),
                );
                // Wave-10 `C19-SB-EABORT` (`#174`/`#175` #1): abort losing candidates early ONLY
                // after `self.current.len() >= 2` (preserving `surv_cnt == 0/1` forced-unit harvest!).
                if winner.is_some()
                    && self.current.len() >= 2
                    && compare_dyadic_sum(&self.score, &self.best_score) != Ordering::Less
                {
                    aborted_early = true;
                    break;
                }
            }

            // CRITICAL `#175` #1 SOUNDNESS GUARD: NEVER publish partial `self.common` intersection
            // over an early-aborted candidate into `self.global` or update `winner`!
            if aborted_early {
                continue;
            }
            if self.current.is_empty() {
                return SbSelection::Impossible;
            }
            self.global.union(&self.common);
            if self.global.conflict() {
                return SbSelection::Impossible;
            }

            if winner.is_none()
                || compare_dyadic_sum(&self.score, &self.best_score) == Ordering::Less
            {
                mem::swap(&mut self.best_score, &mut self.score);
                mem::swap(&mut self.best, &mut self.current);
                winner = Some(c.id);
            }
        }

        if self.global.conflict() {
            return SbSelection::Impossible;
        }
        if self.global.any() {
            return SbSelection::Forced(&self.global);
        }
        self.best
            .sort_unstable_by_key(|v| (v.child_slack, v.ordinal));
        SbSelection::Branch {
            check_id: winner.expect("nonempty shortlist"),
            visits: &self.best,
        }
    }
}

// ============================================================================
// Wave-3 Addendum C §2 (`#46`): `j == 0` parent-scoped failed-literal harvest
// + bounded 2-ply top-2 finalist lookahead (`turnkey_w3_sb_straggler.md §2`).
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SbRow<const D: usize> {
    pub id: usize,
    pub len: usize,
    pub sites: [usize; D],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbKind {
    /// Exact closure for this child under the caller's query.
    Dead,
    Open,
    /// Valid witness or unresolved terminal (counts as 1 live leaf).
    Leaf,
}

#[derive(Clone, Copy, Debug)]
pub struct SbVisitObs<O> {
    pub kind: SbKind,
    pub observation: O,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbStop;

pub type SbAttempt<T> = Result<T, SbStop>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbCredit {
    pub probes: u32,
    pub ops: u32,
}

impl SbCredit {
    pub const DEFAULT_LOCAL: Self = Self {
        probes: 128,
        ops: 65_536,
    };
    pub const DEFAULT_TASK: Self = Self {
        probes: 4_096,
        ops: 1_048_576,
    };
}

pub struct SbWork<'a> {
    pub local: SbCredit,
    pub task: &'a mut SbCredit,
}

impl SbWork<'_> {
    #[inline]
    pub fn take(&mut self, probes: u32, ops: u32) -> SbAttempt<()> {
        if self.local.probes < probes
            || self.task.probes < probes
            || self.local.ops < ops
            || self.task.ops < ops
        {
            return Err(SbStop);
        }
        self.local.probes -= probes;
        self.task.probes -= probes;
        self.local.ops -= ops;
        self.task.ops -= ops;
        Ok(())
    }
}

pub trait SbAdapter<const D: usize> {
    type Mark: Copy;
    type Obs;
    type Acc;
    type Score: Copy + Ord;

    fn mark(&mut self) -> Self::Mark;
    fn undo(&mut self, mark: Self::Mark);

    fn candidate_count(&mut self, w: &mut SbWork<'_>) -> SbAttempt<usize>;
    fn candidate(&mut self, i: usize, w: &mut SbWork<'_>) -> SbAttempt<SbRow<D>>;
    fn enter(
        &mut self,
        row: &SbRow<D>,
        j: usize,
        w: &mut SbWork<'_>,
    ) -> SbAttempt<SbVisitObs<Self::Obs>>;

    fn start(&self, row: &SbRow<D>) -> Self::Acc;
    fn add(&self, acc: &mut Self::Acc, obs: Self::Obs);
    fn finish(&self, acc: Self::Acc) -> Self::Score;

    /// On marked scratch, start from exact restored parent, add ONLY `q = 1`, and return `true`
    /// only after a checked contradiction for this scope and cap.
    fn replay_one(&mut self, q: usize, w: &mut SbWork<'_>) -> SbAttempt<bool>;

    /// Real parent trail write (`q` free, no shadow mark active).
    fn install_zero(&mut self, q: usize);
    /// Returns `Ok(true)` if parent hit conflict/terminal (caller dispatches ordinary P0 contract).
    fn settle_parent(&mut self, w: &mut SbWork<'_>) -> SbAttempt<bool>;

    fn second_row(&mut self, w: &mut SbWork<'_>) -> SbAttempt<Option<SbRow<D>>>;
    fn wt(&self) -> usize;
    fn gap4(&self) -> i64;
}

struct SbSaved<'a, K: SbAdapter<D>, const D: usize> {
    k: &'a mut K,
    mark: K::Mark,
}

impl<K: SbAdapter<D>, const D: usize> Drop for SbSaved<'_, K, D> {
    fn drop(&mut self) {
        self.k.undo(self.mark);
    }
}

fn sb_marked<K: SbAdapter<D>, const D: usize, T>(
    k: &mut K,
    f: impl FnOnce(&mut K) -> SbAttempt<T>,
) -> SbAttempt<T> {
    let mark = k.mark();
    let saved = SbSaved::<K, D> { k, mark };
    f(&mut *saved.k)
}

fn sb_child<K: SbAdapter<D>, const D: usize, T>(
    k: &mut K,
    row: &SbRow<D>,
    j: usize,
    w: &mut SbWork<'_>,
    f: impl FnOnce(&mut K, SbVisitObs<K::Obs>, &mut SbWork<'_>) -> SbAttempt<T>,
) -> SbAttempt<T> {
    w.take(1, 0)?;
    sb_marked(k, |k| {
        let v = k.enter(row, j, w)?;
        f(k, v, w)
    })
}

#[derive(Clone, Copy)]
struct SbFinalist<S, const D: usize> {
    row: SbRow<D>,
    score: S,
    live: [bool; D],
}

impl<S: Copy + Ord, const D: usize> SbFinalist<S, D> {
    fn key(&self) -> (S, usize) {
        (self.score, self.row.id)
    }
}

enum SbPass<S, const D: usize> {
    Zero(usize),
    Ranked([Option<SbFinalist<S, D>>; 2]),
}

fn sb_first_pass<K: SbAdapter<D>, const D: usize>(
    k: &mut K,
    harvest: bool,
    w: &mut SbWork<'_>,
) -> SbAttempt<SbPass<K::Score, D>> {
    let mut top: [Option<SbFinalist<K::Score, D>>; 2] = [None, None];
    let count = k.candidate_count(w)?;
    for i in 0..count {
        let row = k.candidate(i, w)?;
        if row.len == 0 || row.len > D {
            return Err(SbStop);
        }
        let mut acc = k.start(&row);
        let mut live = [false; D];
        for j in 0..row.len {
            let v = sb_child(k, &row, j, w, |_, v, _| Ok(v))?;
            // CRITICAL SOUNDNESS INVARIANT (`#32`/`#46`): ONLY `j == 0` has no sibling-zero
            // assumptions; commit parent zero strictly after rollback + checked `replay_one`!
            if harvest && j == 0 && v.kind == SbKind::Dead {
                let q = row.sites[0];
                w.take(1, 1)?;
                if sb_marked(k, |k| k.replay_one(q, w))? {
                    return Ok(SbPass::Zero(q));
                }
            }
            live[j] = v.kind != SbKind::Dead;
            k.add(&mut acc, v.observation);
        }
        let f = SbFinalist {
            row,
            score: k.finish(acc),
            live,
        };
        if top[0].map_or(true, |best| f.key() < best.key()) {
            top[1] = top[0];
            top[0] = Some(f);
        } else if top[1].map_or(true, |next| f.key() < next.key()) {
            top[1] = Some(f);
        }
    }
    Ok(SbPass::Ranked(top))
}

fn sb_finalist_key<K: SbAdapter<D>, const D: usize>(
    k: &mut K,
    f: SbFinalist<K::Score, D>,
    w: &mut SbWork<'_>,
) -> SbAttempt<(usize, usize, K::Score, usize)> {
    let mut max = 0usize;
    let mut total = 0usize;
    for j in 0..f.row.len {
        if !f.live[j] {
            continue;
        }
        let fanout = sb_child(k, &f.row, j, w, |k, first, w| {
            match first.kind {
                SbKind::Dead => return Err(SbStop),
                SbKind::Leaf => return Ok(1),
                SbKind::Open => {}
            }
            let Some(row) = k.second_row(w)? else {
                return Ok(1);
            };
            if row.len == 0 || row.len > D {
                return Err(SbStop);
            }
            let mut live = 0usize;
            for g in 0..row.len {
                live += sb_child(k, &row, g, w, |_, grandchild, _| {
                    Ok(usize::from(grandchild.kind != SbKind::Dead))
                })?;
            }
            Ok(live)
        })?;
        max = max.max(fanout);
        total = total.checked_add(fanout).ok_or(SbStop)?;
    }
    Ok((max, total, f.score, f.row.id))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbPick {
    Row(usize),
    OrdinaryP0,
    FreshChampion,
}

/// Wave-3 Addendum C §2 tournament driver (`j == 0` failed-literal harvest + 2-ply top-2 lookahead).
pub fn select_two_ply_sb<K: SbAdapter<D>, const D: usize>(
    k: &mut K,
    harvest: bool,
    two_ply: bool,
    first_l2_root: bool,
    w: &mut SbWork<'_>,
) -> SbPick {
    loop {
        match sb_first_pass(k, harvest, w) {
            Err(SbStop) => return SbPick::FreshChampion,
            Ok(SbPass::Zero(q)) => {
                k.install_zero(q);
                match k.settle_parent(w) {
                    Ok(false) => continue,
                    Ok(true) => return SbPick::OrdinaryP0,
                    Err(SbStop) => return SbPick::FreshChampion,
                }
            }
            Ok(SbPass::Ranked([Some(a), Some(b)])) => {
                if two_ply && k.gap4() >= 8 && (k.wt() <= 4 || first_l2_root) {
                    if let Ok(ka) = sb_finalist_key(k, a, w) {
                        if let Ok(kb) = sb_finalist_key(k, b, w) {
                            if kb < ka {
                                return SbPick::Row(b.row.id);
                            }
                        }
                    }
                }
                return SbPick::Row(a.row.id);
            }
            Ok(SbPass::Ranked([Some(a), None])) => return SbPick::Row(a.row.id),
            Ok(SbPass::Ranked(_)) => return SbPick::OrdinaryP0,
        }
    }
}

// ============================================================================
// Wave-3 Addendum C §3 (`#46`): 64-entry verified FIFO conflict ring
// (`turnkey_w3_sb_straggler.md §3`).
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RingLit {
    pub site: usize,
    pub one: bool,
}

const EMPTY_RING_LIT: RingLit = RingLit {
    site: 0,
    one: false,
};

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RingScope {
    pub rhs: Box<[bool]>,
    pub hom: Box<[u64]>,
    pub other: Box<[u64]>,
}

struct RingEntry {
    scope: std::sync::Arc<RingScope>,
    prefix: Option<std::sync::Arc<[RingLit]>>,
    cap: u64,
    len: u8,
    lits: [RingLit; 8],
}

pub struct ProofBase<'a> {
    pub sites: usize,
    pub rows: &'a [&'a [usize]],
    pub root: &'a [RingLit],
}

pub struct ConflictRing<'a> {
    base: ProofBase<'a>,
    values: Vec<i8>,
    slots: [Option<RingEntry>; 64],
    next: usize,
    len: usize,
    pub verify_ops: u32,
}

fn ring_spend(fuel: &mut u32, n: usize) -> Option<()> {
    *fuel = fuel.checked_sub(u32::try_from(n).ok()?)?;
    Some(())
}

fn ring_seed(values: &mut [i8], lit: RingLit) -> Option<bool> {
    let slot = values.get_mut(lit.site)?;
    let value = lit.one as i8;
    if *slot == -1 {
        *slot = value;
        Some(false)
    } else {
        Some(*slot != value)
    }
}

/// Independent conservative XOR + absolute-cap verifier for `ConflictRing`.
/// `Some(true)` is the ONLY admissible contradiction certificate.
pub fn replay_conflict(
    base: &ProofBase<'_>,
    scope: &RingScope,
    prefix: &[RingLit],
    core: &[RingLit],
    cap: u64,
    values: &mut [i8],
    fuel: &mut u32,
) -> Option<bool> {
    if scope.rhs.len() != base.rows.len() || values.len() != base.sites {
        return None;
    }
    ring_spend(fuel, values.len())?;
    values.fill(-1);
    for &lit in base.root.iter().chain(prefix).chain(core) {
        ring_spend(fuel, 1)?;
        if ring_seed(values, lit)? {
            return Some(true);
        }
    }
    loop {
        ring_spend(fuel, values.len())?;
        let paid = u64::try_from(values.iter().filter(|&&v| v == 1).count()).ok()?;
        if paid > cap {
            return Some(true);
        }
        let mut changed = false;
        if paid == cap {
            ring_spend(fuel, values.len())?;
            for v in values.iter_mut() {
                if *v == -1 {
                    *v = 0;
                    changed = true;
                }
            }
        }
        for (r, sites) in base.rows.iter().enumerate() {
            ring_spend(fuel, 1)?;
            ring_spend(fuel, sites.len())?;
            let mut rhs = scope.rhs[r];
            let mut count = 0usize;
            let mut last = 0usize;
            for &q in *sites {
                match *values.get(q)? {
                    -1 => {
                        count += 1;
                        last = q;
                    }
                    0 => {}
                    1 => rhs = !rhs,
                    _ => return None,
                }
            }
            match count {
                0 if rhs => return Some(true),
                1 => {
                    values[last] = rhs as i8;
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed {
            return Some(false);
        }
    }
}

impl<'a> ConflictRing<'a> {
    pub fn new(base: ProofBase<'a>, verify_ops: u32) -> Self {
        Self {
            values: vec![-1; base.sites],
            base,
            slots: std::array::from_fn(|_| None),
            next: 0,
            len: 0,
            verify_ops,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn learn(
        &mut self,
        scope: std::sync::Arc<RingScope>,
        prefix: Option<std::sync::Arc<[RingLit]>>,
        cap: u64,
        proposed: &[RingLit],
    ) -> bool {
        if proposed.len() > 8 || proposed.iter().any(|l| l.site >= self.base.sites) {
            return false;
        }
        let mut lits = [EMPTY_RING_LIT; 8];
        let core = &mut lits[..proposed.len()];
        core.copy_from_slice(proposed);
        core.sort_unstable_by_key(|l| l.site);
        if core.windows(2).any(|p| p[0].site == p[1].site) {
            return false;
        }
        if replay_conflict(
            &self.base,
            &scope,
            prefix.as_deref().unwrap_or(&[]),
            core,
            cap,
            &mut self.values,
            &mut self.verify_ops,
        ) != Some(true)
        {
            return false;
        }
        self.slots[self.next] = Some(RingEntry {
            scope,
            prefix,
            cap,
            len: proposed.len() as u8,
            lits,
        });
        self.next = (self.next + 1) & 63;
        self.len = (self.len + 1).min(64);
        true
    }

    pub fn hit(
        &self,
        scope: &RingScope,
        prefix: &[RingLit],
        cap: u64,
        value: impl Fn(usize) -> Option<bool>,
    ) -> bool {
        let oldest = (self.next + 64 - self.len) & 63;
        for i in 0..self.len {
            let e = self.slots[(oldest + i) & 63].as_ref().unwrap();
            if cap > e.cap || e.scope.as_ref() != scope {
                continue;
            }
            if let Some(required) = e.prefix.as_deref() {
                if required != prefix {
                    continue;
                }
            }
            if e.lits[..usize::from(e.len)]
                .iter()
                .all(|l| value(l.site) == Some(l.one))
            {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_gate() -> SbGate {
        SbGate {
            enabled: true,
            tier: SbTier::One,
            wt: 1,
            budget: 16,
            parent_slack: 8,
            tier_two_s12_d4: false,
        }
    }

    #[test]
    fn adversary_111_sibling_spine_never_blocks_parent_b() {
        // Mandatory `turnkey_kernel_tier.md §5` adversary:
        // Constraint `a = b = c` with odd residual row `(a, b, c)`, order `[0, 1, 2]`.
        // Unique valid completion is `111` (all three = 1).
        // Under sibling-zero spine, child j=1 (`a=0, b=1`) is IMPOSSIBLE, yet `b=1` MUST NOT
        // be parent-blocked because `111` belongs to child j=0 (`a=1`)!
        let mut locked = LockedOptions::new(0, vec![0, 1, 2]);
        // Spine probe for j=0 (`a=1`): 111 survives -> live.
        // Spine probe for j=1 (`a=0, b=1`): impossible -> mark ONLY bit 1!
        locked.mark_impossible(1);
        // Spine probe for j=2 (`a=0, b=0, c=1`): impossible -> mark ONLY bit 2!
        locked.mark_impossible(2);
        assert!(!locked.is_impossible(0));
        assert!(locked.is_impossible(1));
        assert!(locked.is_impossible(2));

        // And StrongBranchScratch probing parent ∧ x[q]=1 sees 111 in all three children,
        // so it NEVER emits a false parent block on `b`!
        let mut sc = StrongBranchScratch::new(3, 3, 6);
        let mut train = TracePivotTracker::new(1, 0);
        let out = sc.select(
            test_gate(),
            &[CandidateCheck {
                id: 0,
                options: &[0, 1, 2],
            }],
            TraceHistory::default(),
            &mut train,
            |_q, _, facts| {
                // In parent ∧ x[q]=1 under a=b=c, all three are forced 1!
                facts.mark(0, true);
                facts.mark(1, true);
                facts.mark(2, true);
                ProbeOutcome::Open { child_slack: 5 }
            },
        );
        let SbSelection::Forced(f) = out else {
            panic!("expected forced 111");
        };
        assert!(f.contains(0, true) && f.contains(1, true) && f.contains(2, true));
        assert!(!f.contains(1, false));

        // Regression test (`#36` audit): `ProbeOutcome::Open { child_slack: -1 }` without
        // `Impossible` or `child.conflict()` MUST stay live and NEVER block/prune!
        let mut sc2 = StrongBranchScratch::new(3, 3, 6);
        let out2 = sc2.select(
            test_gate(),
            &[CandidateCheck {
                id: 0,
                options: &[0, 1, 2],
            }],
            TraceHistory::default(),
            &mut train,
            |_q, _, _facts| ProbeOutcome::Open { child_slack: -1 },
        );
        match out2 {
            SbSelection::Branch { check_id: 0, visits } => {
                assert_eq!(visits.len(), 3);
                assert!(visits.iter().all(|v| v.child_slack == 0));
            }
            _ => panic!("Open {{ child_slack: -1 }} must remain a live Branch, never Forced/Impossible"),
        }
    }

    #[test]
    fn exhaustive_three_bit_models_and_bandit_determinism() {
        for model in 0u16..256 {
            let parent: Vec<usize> = (0usize..8)
                .filter(|&x| model & (1u16 << x) != 0 && x.count_ones() % 2 == 1)
                .collect();
            let mut sc = StrongBranchScratch::new(3, 3, 6);
            let mut train = TracePivotTracker::new(1, 0);
            let options = [0, 1, 2];
            let out = sc.select(
                test_gate(),
                &[CandidateCheck {
                    id: 0,
                    options: &options,
                }],
                TraceHistory::default(),
                &mut train,
                |q, _, facts| {
                    let child: Vec<_> = parent
                        .iter()
                        .copied()
                        .filter(|x| x & (1usize << q) != 0)
                        .collect();
                    if child.is_empty() {
                        return ProbeOutcome::Impossible;
                    }
                    for j in 0..3 {
                        for value in [false, true] {
                            if child.iter().all(|&x| ((x >> j) & 1 != 0) == value) {
                                facts.mark(j, value);
                            }
                        }
                    }
                    ProbeOutcome::Open {
                        child_slack: q as i32,
                    }
                },
            );
            match out {
                SbSelection::Impossible => assert!(parent.is_empty()),
                SbSelection::Forced(f) => {
                    for (j, value) in f.literals() {
                        assert!(parent.iter().all(|&x| ((x >> j) & 1 != 0) == value));
                    }
                }
                SbSelection::Branch { visits, .. } => {
                    for &x in &parent {
                        let owners = visits
                            .iter()
                            .filter(|v| {
                                x & (1 << v.site) != 0
                                    && options[..v.ordinal].iter().all(|&j| x & (1 << j) == 0)
                            })
                            .count();
                        assert_eq!(owners, 1);
                    }
                }
                SbSelection::Baseline => panic!("gate should be active"),
            }
        }

        // Deterministic integer bandit over 12 blocks across 2 epochs (`BANDIT_EPOCH_NODES = 4096`)
        let mut b1 = CokerRowBandit::new((0..12u32).map(|i| 1000 * (i + 1)).collect());
        let mut b2 = b1.clone();
        assert_eq!(b1.active_blocks.len(), BANDIT_ACTIVE_BLOCKS);
        assert_eq!(b1.active_blocks, vec![4, 5, 6, 7, 8, 9, 10, 11]); // top 8 priors at epoch 0
        for step in 0..BANDIT_EPOCH_NODES {
            b1.record_block_eval(4, step % 2 == 0);
            b2.record_block_eval(4, step % 2 == 0);
            let flipped1 = b1.on_node_enter();
            let flipped2 = b2.on_node_enter();
            assert_eq!(flipped1, flipped2);
            assert_eq!(flipped1, step + 1 == BANDIT_EPOCH_NODES);
        }
        assert_eq!(b1, b2);
        // Epoch 1 must include exploration block 0 and stay canonically sorted!
        assert!(b1.active_blocks.contains(&0));
        assert!(b1.active_blocks.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn wave3_addendum_c_two_ply_and_verified_conflict_ring() {
        use std::sync::Arc;

        // 1. Two-ply finalist tie-break: row 0 has 2 live children with grandchild fanouts [5,5];
        //    row 1 has 3 live children with grandchild fanouts [1,1,1] -> row 1 MUST win!
        struct TwoPlyMock {
            depth: usize,
            cur_row: usize,
        }
        impl SbAdapter<6> for TwoPlyMock {
            type Mark = (usize, usize);
            type Obs = usize;
            type Acc = usize;
            type Score = usize;

            fn mark(&mut self) -> Self::Mark {
                (self.depth, self.cur_row)
            }
            fn undo(&mut self, m: Self::Mark) {
                self.depth = m.0;
                self.cur_row = m.1;
            }
            fn candidate_count(&mut self, _w: &mut SbWork<'_>) -> SbAttempt<usize> {
                Ok(2)
            }
            fn candidate(&mut self, i: usize, _w: &mut SbWork<'_>) -> SbAttempt<SbRow<6>> {
                if i == 0 {
                    Ok(SbRow {
                        id: 10,
                        len: 2,
                        sites: [0, 1, 0, 0, 0, 0],
                    })
                } else {
                    Ok(SbRow {
                        id: 20,
                        len: 3,
                        sites: [2, 3, 4, 0, 0, 0],
                    })
                }
            }
            fn enter(
                &mut self,
                row: &SbRow<6>,
                _j: usize,
                _w: &mut SbWork<'_>,
            ) -> SbAttempt<SbVisitObs<usize>> {
                self.depth += 1;
                if self.depth == 1 {
                    self.cur_row = row.id;
                }
                Ok(SbVisitObs {
                    kind: SbKind::Open,
                    observation: 1,
                })
            }
            fn start(&self, _row: &SbRow<6>) -> usize {
                0
            }
            fn add(&self, acc: &mut usize, obs: usize) {
                *acc += obs;
            }
            fn finish(&self, acc: usize) -> usize {
                acc
            }
            fn replay_one(&mut self, _q: usize, _w: &mut SbWork<'_>) -> SbAttempt<bool> {
                Ok(false)
            }
            fn install_zero(&mut self, _q: usize) {}
            fn settle_parent(&mut self, _w: &mut SbWork<'_>) -> SbAttempt<bool> {
                Ok(false)
            }
            fn second_row(&mut self, _w: &mut SbWork<'_>) -> SbAttempt<Option<SbRow<6>>> {
                if self.cur_row == 10 {
                    Ok(Some(SbRow {
                        id: 100,
                        len: 5,
                        sites: [0, 1, 2, 3, 4, 0],
                    }))
                } else {
                    Ok(Some(SbRow {
                        id: 200,
                        len: 1,
                        sites: [5, 0, 0, 0, 0, 0],
                    }))
                }
            }
            fn wt(&self) -> usize {
                2
            }
            fn gap4(&self) -> i64 {
                12
            }
        }
        let mut mock = TwoPlyMock {
            depth: 0,
            cur_row: 0,
        };
        let mut task_credit = SbCredit::DEFAULT_TASK;
        let mut work = SbWork {
            local: SbCredit::DEFAULT_LOCAL,
            task: &mut task_credit,
        };
        // With 2-ply disabled, row 10 (width 2 < 3) wins; with 2-ply enabled, row 20 ([1,1,1] < [5,5]) wins!
        assert_eq!(
            select_two_ply_sb(&mut mock, true, false, false, &mut work),
            SbPick::Row(10)
        );
        let mut work2 = SbWork {
            local: SbCredit::DEFAULT_LOCAL,
            task: &mut task_credit,
        };
        assert_eq!(
            select_two_ply_sb(&mut mock, true, true, false, &mut work2),
            SbPick::Row(20)
        );
        assert_eq!(mock.depth, 0);

        // 2. Verified 64-entry conflict ring: `a ^ b = 0`, core `a=1`, proved cap 1.
        //    Cap 1 and 0 MUST hit; cap 2 MUST miss; feasible paid `a=b=1` at cap 2 MUST survive!
        let r0: &[usize] = &[0, 1];
        let rows = [r0];
        let base = ProofBase {
            sites: 2,
            rows: &rows,
            root: &[],
        };
        let scope = Arc::new(RingScope {
            rhs: Box::new([false]),
            hom: Box::new([0]),
            other: Box::new([0]),
        });
        let mut ring = ConflictRing::new(base, 100_000);
        assert!(ring.learn(
            Arc::clone(&scope),
            None,
            1,
            &[RingLit { site: 0, one: true }]
        ));
        assert!(ring.hit(&scope, &[], 1, |q| (q == 0).then_some(true)));
        assert!(ring.hit(&scope, &[], 0, |q| (q == 0).then_some(true)));
        assert!(!ring.hit(&scope, &[], 2, |q| (q == 0).then_some(true)));
        // Signed core: `a ^ b = 1`, `a=0, b=0` contradicts; empty positive core MUST fail replay!
        let scope_odd = Arc::new(RingScope {
            rhs: Box::new([true]),
            hom: Box::new([0]),
            other: Box::new([0]),
        });
        assert!(!ring.learn(Arc::clone(&scope_odd), None, 2, &[]));
        assert!(ring.learn(
            Arc::clone(&scope_odd),
            None,
            2,
            &[
                RingLit {
                    site: 0,
                    one: false
                },
                RingLit {
                    site: 1,
                    one: false
                },
            ]
        ));
        assert!(ring.hit(&scope_odd, &[], 2, |_| Some(false)));
        assert!(!ring.hit(&scope_odd, &[], 2, |q| (q == 1).then_some(false)));
        // FIFO wraparound after 65 admissions: cap-bounded to 64 slots!
        for _ in 0..65 {
            assert!(ring.learn(
                Arc::clone(&scope),
                None,
                1,
                &[RingLit { site: 0, one: true }]
            ));
        }
        assert_eq!(ring.len(), 64);
    }

    #[test]
    fn test_w10_c19_sb_eabort_soundness_and_unclamped_m5_high_budget() {
        // 1. `#175` #1 regression: `C19-SB-EABORT` must abort candidate 1 after 2 survivors when
        //    its partial score is already >= best_score, AND MUST NOT leak partial `self.common`
        //    (spurious `x[9]=0` shared only by options 0..2, contradicted by option 2) into `global`!
        let mut sb = StrongBranchScratch::new(16, 8, 6);
        let mut tr = TracePivotTracker::new(4, 0);
        let cands = [
            CandidateCheck {
                id: 0,
                options: &[0, 1, 2],
            },
            CandidateCheck {
                id: 1,
                options: &[3, 4, 5],
            },
        ];
        let gate = SbGate {
            enabled: true,
            tier: SbTier::One,
            wt: 3,
            budget: 34,
            parent_slack: 128,
            tier_two_s12_d4: false,
        };
        let mut probed = Vec::new();
        let sel = sb.select(gate, &cands, TraceHistory::default(), &mut tr, |site, _, facts| {
            probed.push(site);
            match site {
                // Candidate 0: strong drop (delta = 10 -> score 3 * 2^-10)
                0 | 1 | 2 => ProbeOutcome::Open { child_slack: 118 },
                // Candidate 1 options 3,4: weak drop (delta = 1 -> 2 * 2^-1 >> 3 * 2^-10)
                // and both mark x[9]=0, while unprobed option 5 would have x[9]=1!
                3 | 4 => {
                    facts.mark(9, false);
                    ProbeOutcome::Open { child_slack: 127 }
                }
                5 => {
                    facts.mark(9, true);
                    ProbeOutcome::Open { child_slack: 127 }
                }
                _ => unreachable!(),
            }
        });
        assert_eq!(probed, vec![0, 1, 2, 3, 4], "option 5 must be skipped by C19-SB-EABORT");
        match sel {
            SbSelection::Branch { check_id, .. } => assert_eq!(check_id, 0),
            _ => panic!("partial common from early-aborted candidate must NOT emit Forced"),
        }

        // 2. Forced-unit harvest (`surv_cnt == 1`) must NOT be skipped by C19-SB-EABORT!
        let mut probed2 = Vec::new();
        let sel2 = sb.select(gate, &cands, TraceHistory::default(), &mut tr, |site, _, _| {
            probed2.push(site);
            match site {
                0 | 1 | 2 => ProbeOutcome::Open { child_slack: 118 },
                3 => ProbeOutcome::Impossible,
                4 => ProbeOutcome::Open { child_slack: 127 }, // 1 survivor only -> cannot abort!
                5 => ProbeOutcome::Impossible,
                _ => unreachable!(),
            }
        });
        assert_eq!(probed2, vec![0, 1, 2, 3, 4, 5]);
        match sel2 {
            SbSelection::Forced(facts) => {
                let lits: Vec<(usize, bool)> = facts.literals().collect();
                assert!(lits.contains(&(3, false)));
                assert!(lits.contains(&(4, true)));
                assert!(lits.contains(&(5, false)));
            }
            _ => panic!("expected Forced unit on candidate 1"),
        }

        // 3. Unclamped M5 at `wt=8, budget=34, parent_slack=128` (`d2_gap=60`): candidate 1 wins!
        let gate_w8 = SbGate {
            enabled: true,
            tier: SbTier::One,
            wt: 8,
            budget: 34,
            parent_slack: 128,
            tier_two_s12_d4: false,
        };
        let sel3 = sb.select(gate_w8, &cands, TraceHistory::default(), &mut tr, |site, _, _| {
            match site {
                0 | 1 | 2 => ProbeOutcome::Open { child_slack: 124 }, // delta = 4
                3 | 4 | 5 => ProbeOutcome::Open { child_slack: 120 }, // delta = 8 (strictly better!)
                _ => unreachable!(),
            }
        });
        match sel3 {
            SbSelection::Branch { check_id, .. } => assert_eq!(check_id, 1),
            _ => panic!("expected candidate 1 to win under unclamped slack"),
        }

        // 4. `#183` hygiene regression: if candidate 0 forces `x[3]=1` (`self.global.mark(3, true)`)
        //    and candidate 1 marks `x[3]=0` (`Impossible` on site 3) before early-aborting on `4, 5`,
        //    `self.global.conflict()` MUST return `SbSelection::Impossible` (NEVER conflicting `Forced`)!
        let cands_conflict = [
            CandidateCheck {
                id: 0,
                options: &[0, 1],
            },
            CandidateCheck {
                id: 1,
                options: &[3, 4, 5, 6],
            },
        ];
        let sel4 = sb.select(
            gate,
            &cands_conflict,
            TraceHistory::default(),
            &mut tr,
            |site, _, facts| match site {
                0 => {
                    facts.mark(3, true);
                    ProbeOutcome::Open { child_slack: 118 }
                }
                1 => {
                    facts.mark(3, true);
                    ProbeOutcome::Open { child_slack: 118 }
                }
                3 => ProbeOutcome::Impossible, // sets global(3, false) -> conflicts with (3, true)!
                4 | 5 => ProbeOutcome::Open { child_slack: 127 }, // triggers C19-SB-EABORT!
                6 => ProbeOutcome::Open { child_slack: 127 },
                _ => unreachable!(),
            },
        );
        assert!(
            matches!(sel4, SbSelection::Impossible),
            "conflicting global fact from early-aborted candidate must return Impossible"
        );
    }

    #[test]
    fn w4_ordered_adapter_111_never_harvests_conditional_later_sibling() {
        // Astra `#107` seal: drive `a^b^c=1, a^b=0, b^c=0` (`111` unique solution) through
        // `select_two_ply_sb` (`SbAdapter`). Under `j=1` (`a=0, b=1`), `a^b=0` is Dead,
        // while `j=0` (`a=1`) is Open. Ordered adapter MUST NOT harvest `b=0` (`install_zero`).
        struct Mock111 {
            zeros_installed: Vec<usize>,
            replay_calls: Vec<usize>,
        }
        impl SbAdapter<4> for Mock111 {
            type Mark = ();
            type Obs = u32;
            type Acc = u32;
            type Score = u32;
            fn mark(&mut self) {}
            fn undo(&mut self, _: ()) {}
            fn candidate_count(&mut self, _: &mut SbWork<'_>) -> SbAttempt<usize> {
                Ok(1)
            }
            fn candidate(&mut self, _: usize, _: &mut SbWork<'_>) -> SbAttempt<SbRow<4>> {
                Ok(SbRow { id: 0, sites: [1, 2, 3, 0], len: 3 })
            }
            fn enter(&mut self, _row: &SbRow<4>, j: usize, w: &mut SbWork<'_>) -> SbAttempt<SbVisitObs<u32>> {
                w.take(1, 1)?;
                // j=0 (a=1): Open; j=1 (a=0, b=1): Dead (violates a^b=0); j=2 (a=0, b=0, c=1): Dead (violates b^c=0).
                let kind = if j == 0 { SbKind::Open } else { SbKind::Dead };
                Ok(SbVisitObs { kind, observation: if j == 0 { 1 } else { 0 } })
            }
            fn start(&self, _: &SbRow<4>) -> u32 { 0 }
            fn add(&self, acc: &mut u32, obs: u32) { *acc += obs; }
            fn finish(&self, acc: u32) -> u32 { acc }
            fn replay_one(&mut self, q: usize, _: &mut SbWork<'_>) -> SbAttempt<bool> {
                // Astra `#147` seal: return `Ok(true)` and record call so deleting the `j == 0`
                // ordinal guard IMMEDIATELY triggers `install_zero` & fails this test!
                self.replay_calls.push(q);
                Ok(true)
            }
            fn install_zero(&mut self, q: usize) {
                self.zeros_installed.push(q);
            }
            fn settle_parent(&mut self, _: &mut SbWork<'_>) -> SbAttempt<bool> {
                Ok(false)
            }
            fn second_row(&mut self, _: &mut SbWork<'_>) -> SbAttempt<Option<SbRow<4>>> {
                Ok(None)
            }
            fn wt(&self) -> usize { 1 }
            fn gap4(&self) -> i64 { 8 }
        }
        let mut mock = Mock111 {
            zeros_installed: Vec::new(),
            replay_calls: Vec::new(),
        };
        let mut task = SbCredit { probes: 64, ops: 64 };
        let mut work = SbWork { local: SbCredit { probes: 64, ops: 64 }, task: &mut task };
        let pick = select_two_ply_sb(&mut mock, true, false, false, &mut work);
        assert_eq!(pick, SbPick::Row(0));
        assert!(
            mock.replay_calls.is_empty(),
            "ordered SbAdapter must NEVER call replay_one on conditional j>0 Dead sibling in 111! calls={:?}",
            mock.replay_calls
        );
        assert!(
            mock.zeros_installed.is_empty(),
            "ordered SbAdapter must NEVER install parent zero for conditional j>0 Dead sibling in 111!"
        );
    }
}
