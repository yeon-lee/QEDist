#![forbid(unsafe_code)]

//! Certified parity pricing and affine relaxations on physical CSS columns.
//! All bit vectors are LSB-first. Public matrix inputs are ordered physical rows.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::TryFrom;
use std::ops::Deref;
use std::ptr;

pub type WordSet<'a> = &'a [u64];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Deps(pub u8);

impl Deps {
    pub const STATE: Self = Self(1);
    pub const HOMOLOGY: Self = Self(2);
    pub const DOMAIN: Self = Self(4);

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

pub trait PublicDomain {
    fn preserves_perm(&self, perm: &[u32]) -> bool;
    fn preserves_translation(&self, support: &[u32]) -> bool;
    fn accepts_witness(&self, physical: &[u32]) -> bool;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrivialDomain;

impl PublicDomain for TrivialDomain {
    fn preserves_perm(&self, _perm: &[u32]) -> bool {
        true
    }

    fn preserves_translation(&self, _support: &[u32]) -> bool {
        true
    }

    fn accepts_witness(&self, _physical: &[u32]) -> bool {
        true
    }
}

#[derive(Clone, Copy)]
pub struct NodeRef<'a> {
    pub selected: WordSet<'a>,
    pub fixed_zero: WordSet<'a>,
    pub live: WordSet<'a>,
    pub syndrome: WordSet<'a>,
    pub logical: Option<WordSet<'a>>,
    pub remaining: i64,
    pub decision_ply: u32,
    pub state_epoch: u64,
    pub live_deps: Deps,
    pub domain: &'a dyn PublicDomain,
}

impl NodeRef<'_> {
    fn deps(&self) -> Deps {
        self.live_deps.union(Deps::STATE)
    }
}

pub enum Phase<'a> {
    FullLive,
    FirstD4(&'a Pricing<'a>),
    Repriced(&'a Pricing<'a>),
    OrderedChild {
        site: u32,
        earlier_siblings: &'a [u32],
    },
    Tail,
    HardTail,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    Witness(Vec<u32>),
}

fn words(bits: usize) -> usize {
    bits / 64 + usize::from(bits % 64 != 0)
}

fn shaped(value: &[u64], bits: usize) -> bool {
    let tail = bits % 64;
    value.len() == words(bits)
        && (tail == 0 || value.last().is_some_and(|w| w >> tail == 0))
}

fn bit(value: &[u64], index: usize) -> bool {
    value[index / 64] & (1_u64 << (index % 64)) != 0
}

fn set(value: &mut [u64], index: usize) {
    value[index / 64] |= 1_u64 << (index % 64);
}

fn ones(value: &[u64]) -> impl Iterator<Item = usize> + '_ {
    value.iter().enumerate().flat_map(|(i, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let offset = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(i * 64 + offset)
        })
    })
}

fn xor(dst: &mut [u64], src: &[u64]) {
    debug_assert_eq!(dst.len(), src.len());
    for (a, b) in dst.iter_mut().zip(src) {
        *a ^= *b;
    }
}

fn odd_dot(a: &[u64], b: &[u64]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0, |p, (x, y)| p ^ (x & y))
        .count_ones() % 2 != 0
}

fn first(value: &[u64]) -> Option<usize> {
    ones(value).next()
}

struct Basis {
    pivot: Vec<Option<Vec<u64>>>,
    rank: usize,
}

impl Basis {
    fn new(bits: usize) -> Self {
        Self {
            pivot: vec![None; bits],
            rank: 0,
        }
    }

    fn reduce(&self, row: &mut [u64]) -> Option<usize> {
        while let Some(p) = first(row) {
            match &self.pivot[p] {
                Some(other) => xor(row, other),
                None => return Some(p),
            }
        }
        None
    }

    fn insert(&mut self, mut row: Vec<u64>) {
        if let Some(p) = self.reduce(&mut row) {
            self.pivot[p] = Some(row);
            self.rank += 1;
        }
    }

    fn from_rows(bits: usize, rows: &[Vec<u64>]) -> Self {
        let mut result = Self::new(bits);
        for row in rows {
            result.insert(row.clone());
        }
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    X,
    Z,
}

/// Supply the original matrices used by the physical terminal verifier.
#[derive(Clone, Copy)]
pub struct TerminalCss<'a> {
    pub n: usize,
    pub hx: &'a [Vec<u64>],
    pub hz: &'a [Vec<u64>],
}

impl<'a> TerminalCss<'a> {
    fn matrices(self, side: Side) -> (&'a [Vec<u64>], &'a [Vec<u64>]) {
        match side {
            Side::X => (self.hz, self.hx),
            Side::Z => (self.hx, self.hz),
        }
    }

    /// Reference physical predicate, also usable to check a proposed frame.
    /// Weight and public-domain checks belong to the witness consumer.
    pub fn nontrivial_cycle(self, side: Side, physical: &[u64]) -> Option<bool> {
        let (h, g) = self.matrices(side);
        if !shaped(physical, self.n)
            || !h.iter().chain(g).all(|row| shaped(row, self.n))
        {
            return None;
        }
        if h.iter().any(|row| odd_dot(row, physical)) {
            return Some(false);
        }
        let basis = Basis::from_rows(self.n, g);
        Some(basis.reduce(&mut physical.to_vec()).is_some())
    }
}

#[derive(Clone, Copy)]
pub struct SectorBinding<'a> {
    pub side: Side,
    pub n: usize,
    pub h: &'a [Vec<u64>],
    pub g: &'a [Vec<u64>],
    pub l: &'a [Vec<u64>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    WrongSector,
    PhysicalOrderOrRows,
    Shape,
    CheckNotOrthogonal,
    LogicalNotOrthogonal,
    IncompleteLogicalFrame,
}

#[derive(Clone)]
struct Column {
    h: Vec<u64>,
    l: Vec<u64>,
}

impl Column {
    fn zero(m: usize, k: usize) -> Self {
        Self {
            h: vec![0; words(m)],
            l: vec![0; words(k)],
        }
    }

    fn add(&mut self, other: &Self) {
        xor(&mut self.h, &other.h);
        xor(&mut self.l, &other.l);
    }
}

pub struct SectorFrame<'a> {
    side: Side,
    h: &'a [Vec<u64>],
    columns: Vec<Column>,
    k: usize,
    complete: bool,
}

impl<'a> SectorBinding<'a> {
    pub fn check(
        self,
        requested: Side,
        terminal: TerminalCss<'_>,
    ) -> Result<SectorFrame<'a>, BindError> {
        if self.side != requested {
            return Err(BindError::WrongSector);
        }
        let (original_h, original_g) = terminal.matrices(requested);
        if self.n != terminal.n || self.h != original_h || self.g != original_g {
            return Err(BindError::PhysicalOrderOrRows);
        }
        if !site_ids_fit(self.n)
            || !self.h.iter().chain(self.g).chain(self.l)
                .all(|row| shaped(row, self.n))
        {
            return Err(BindError::Shape);
        }

        let g = Basis::from_rows(self.n, self.g);
        let mut hl = Basis::new(self.n);
        for (rows, error) in [
            (self.h, BindError::CheckNotOrthogonal),
            (self.l, BindError::LogicalNotOrthogonal),
        ] {
            for row in rows {
                if g.pivot.iter().flatten().any(|r| odd_dot(row, r)) {
                    return Err(error);
                }
                hl.insert(row.clone());
            }
        }
        if hl.rank != self.n - g.rank {
            return Err(BindError::IncompleteLogicalFrame);
        }
        Ok(SectorFrame::transpose(
            self.side, self.n, self.h, self.l, true,
        ))
    }
}

fn site_ids_fit(n: usize) -> bool {
    u32::try_from(n.saturating_sub(1)).is_ok()
}

/// Owned, pre-verified `A2` frame cached ONCE inside `W35BoundsContext` so `run_a2_full_live`
/// never recomputes `SectorBinding::check` per search node (`#91` #1).
pub struct OwnedSectorFrame {
    side: Side,
    h_len: usize,
    h_rank: usize,
    columns: Vec<Column>,
    k: usize,
    complete: bool,
}

impl OwnedSectorFrame {
    pub fn side(&self) -> Side {
        self.side
    }

    pub fn n(&self) -> usize {
        self.columns.len()
    }

    pub fn syndrome_rows(&self) -> usize {
        self.h_len
    }

    pub fn h_rank(&self) -> usize {
        self.h_rank
    }

    pub fn logical_rows(&self) -> usize {
        self.k
    }

    pub fn has_complete_logicals(&self) -> bool {
        self.complete
    }

    fn coherent_with_scratch(&self, node: &NodeRef<'_>, sc: &mut A2Scratch) -> bool {
        let n = self.n();
        if ![node.selected, node.fixed_zero, node.live]
            .into_iter()
            .all(|mask| shaped(mask, n))
            || !shaped(node.syndrome, self.h_len)
            || (self.complete && node.logical.is_some_and(|l| !shaped(l, self.k)))
        {
            return false;
        }
        for ((s, z), f) in node.selected.iter().zip(node.fixed_zero).zip(node.live) {
            if (s & z) | (s & f) | (z & f) != 0 {
                return false;
            }
        }
        let hw = words(self.h_len);
        let kw = words(self.k);
        if sc.work_h.len() < hw || sc.work_l.len() < kw {
            return false;
        }
        sc.work_h[..hw].fill(0);
        sc.work_l[..kw].fill(0);
        for v in ones(node.selected) {
            xor(&mut sc.work_h[..hw], &self.columns[v].h);
            xor(&mut sc.work_l[..kw], &self.columns[v].l);
        }
        &sc.work_h[..hw] == node.syndrome
            && (!self.complete || node.logical.is_none_or(|l| l == &sc.work_l[..kw]))
    }
}

/// Hard cap (`8 MiB`) on per-worker `A2Scratch` pivot pool to prevent OOM on large `m`.
const A2_MAX_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

/// Zero-allocation reusable scratch for `run_a2_full_live_owned` (`#90`/`#91`).
/// Uses compact slot indirection (`piv_slot[p]`) sized to `min(live_cnt, h_rank)` rather than
/// `m * ceil(m / 64)` and defers cleanly if required storage exceeds `A2_MAX_SCRATCH_BYTES`.
#[derive(Default)]
pub struct A2Scratch {
    hw: usize,
    kw: usize,
    pivots_h: Vec<u64>,
    pivots_l: Vec<u64>,
    piv_slot: Vec<u32>,
    piv_epoch: Vec<u32>,
    null_pivots: Vec<u64>,
    null_slot: Vec<u32>,
    null_epoch: Vec<u32>,
    epoch: u32,
    col_h: Vec<u64>,
    col_l: Vec<u64>,
    work_h: Vec<u64>,
    work_l: Vec<u64>,
}

impl A2Scratch {
    fn reset(&mut self, m: usize, k: usize, max_pivots: usize, max_null: usize) -> Option<u32> {
        let hw = words(m);
        let kw = words(k);
        let need_h = max_pivots.checked_mul(hw)?;
        let need_l = max_pivots.checked_mul(kw)?;
        let need_n = max_null.checked_mul(kw)?;
        let need_work = hw.checked_add(kw)?.checked_mul(2)?;
        let cap_h = self.pivots_h.capacity().max(need_h);
        let cap_l = self.pivots_l.capacity().max(need_l);
        let cap_n = self.null_pivots.capacity().max(need_n);
        let cap_work = self
            .col_h
            .capacity()
            .max(hw)
            .checked_add(self.col_l.capacity().max(kw))?
            .checked_add(self.work_h.capacity().max(hw))?
            .checked_add(self.work_l.capacity().max(kw))?
            .max(need_work);
        let cap_idx = self
            .piv_epoch
            .capacity()
            .max(m)
            .checked_add(self.piv_slot.capacity().max(m))?
            .checked_add(self.null_epoch.capacity().max(k))?
            .checked_add(self.null_slot.capacity().max(k))?;
        let total_bytes = cap_h
            .checked_add(cap_l)?
            .checked_add(cap_n)?
            .checked_add(cap_work)?
            .checked_mul(8)?
            .checked_add(cap_idx.checked_mul(4)?)?;
        if total_bytes > A2_MAX_SCRATCH_BYTES {
            return None;
        }
        self.hw = hw;
        self.kw = kw;
        fn grow_exact<T: Copy>(v: &mut Vec<T>, target: usize, fill: T) {
            if v.len() < target {
                if v.capacity() < target {
                    v.reserve_exact(target - v.len());
                }
                v.resize(target, fill);
            }
        }
        if self.piv_epoch.len() < m {
            grow_exact(&mut self.piv_epoch, m, 0);
            grow_exact(&mut self.piv_slot, m, 0);
            self.piv_epoch.fill(0);
        }
        if self.null_epoch.len() < k {
            grow_exact(&mut self.null_epoch, k, 0);
            grow_exact(&mut self.null_slot, k, 0);
            self.null_epoch.fill(0);
        }
        grow_exact(&mut self.pivots_h, need_h, 0);
        grow_exact(&mut self.pivots_l, need_l, 0);
        grow_exact(&mut self.null_pivots, need_n, 0);
        grow_exact(&mut self.col_h, hw, 0);
        self.col_h.truncate(hw);
        grow_exact(&mut self.col_l, kw, 0);
        self.col_l.truncate(kw);
        grow_exact(&mut self.work_h, hw, 0);
        self.work_h.truncate(hw);
        grow_exact(&mut self.work_l, kw, 0);
        self.work_l.truncate(kw);
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.piv_epoch.fill(0);
            self.null_epoch.fill(0);
            self.epoch = 1;
        }
        Some(self.epoch)
    }
}

impl<'a> SectorFrame<'a> {
    /// Convert a verified `SectorFrame` into an owned, lifetime-free `OwnedSectorFrame`,
    /// precomputing `rank(H)` once for `live_cnt <= rank + 96` admission gating.
    pub fn into_owned(self) -> OwnedSectorFrame {
        let h_rank = Basis::from_rows(self.columns.len(), self.h).rank;
        OwnedSectorFrame {
            side: self.side,
            h_len: self.h.len(),
            h_rank,
            columns: self.columns,
            k: self.k,
            complete: self.complete,
        }
    }

    fn transpose(
        side: Side,
        n: usize,
        h: &'a [Vec<u64>],
        l: &[Vec<u64>],
        complete: bool,
    ) -> Self {
        let mut columns = vec![Column::zero(h.len(), l.len()); n];
        for (i, row) in h.iter().enumerate() {
            for v in ones(row) {
                set(&mut columns[v].h, i);
            }
        }
        for (i, row) in l.iter().enumerate() {
            for v in ones(row) {
                set(&mut columns[v].l, i);
            }
        }
        Self { side, h, columns, k: l.len(), complete }
    }

    pub fn syndrome_only(
        terminal: TerminalCss<'a>,
        side: Side,
    ) -> Result<Self, BindError> {
        let (h, _) = terminal.matrices(side);
        if !site_ids_fit(terminal.n) || !h.iter().all(|r| shaped(r, terminal.n)) {
            return Err(BindError::Shape);
        }
        Ok(Self::transpose(side, terminal.n, h, &[], false))
    }

    pub fn side(&self) -> Side {
        self.side
    }

    pub fn n(&self) -> usize {
        self.columns.len()
    }

    pub fn syndrome_rows(&self) -> usize {
        self.h.len()
    }

    pub fn logical_rows(&self) -> usize {
        self.k
    }

    pub fn has_complete_logicals(&self) -> bool {
        self.complete
    }

    pub fn column(&self, site: usize) -> Option<(&[u64], &[u64])> {
        let c = self.columns.get(site)?;
        Some((&c.h, &c.l))
    }

    /// The caller supplies the executor's entire descendant live set. A branch
    /// option list alone cannot establish that contract.
    pub fn coherent(&self, node: &NodeRef<'_>) -> bool {
        let n = self.n();
        if ![node.selected, node.fixed_zero, node.live]
            .into_iter().all(|mask| shaped(mask, n))
            || !shaped(node.syndrome, self.h.len())
            || (self.complete && node.logical.is_some_and(|l| !shaped(l, self.k)))
        {
            return false;
        }
        for ((s, z), f) in node.selected.iter().zip(node.fixed_zero).zip(node.live) {
            if (s & z) | (s & f) | (z & f) != 0 {
                return false;
            }
        }
        let mut actual = Column::zero(self.h.len(), self.k);
        for v in ones(node.selected) {
            actual.add(&self.columns[v]);
        }
        actual.h == node.syndrome
            && (!self.complete || node.logical.is_none_or(|l| l == actual.l))
    }

    pub fn logical_negative_enabled(&self, node: &NodeRef<'_>) -> bool {
        self.complete && node.logical.is_some() && self.coherent(node)
    }
}

/// A selector consists exclusively of original H row indices. When reading a
/// persisted plan, pass its stored support for exact reconstruction checking.
pub struct RowPlan {
    pub stable_id: u32,
    pub selector: Vec<u32>,
    pub stored_support: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankError {
    DuplicateId,
    UnknownId,
    BadSelector,
    WrongSupport,
}

struct Lane {
    id: u32,
    selector: Vec<u32>,
}

pub struct DualBank512<'a> {
    frame: &'a SectorFrame<'a>,
    lanes: Vec<Lane>,
    by_site: Vec<[u64; 8]>,
}

impl<'a> DualBank512<'a> {
    /// Pass `|k| trace.top_k_coker_rows(k)` for a validated trace view.
    /// An empty ordering uses ascending certified stable IDs.
    pub fn from_trace(
        frame: &'a SectorFrame<'a>,
        plans: &[RowPlan],
        top_k_coker_rows: impl FnOnce(usize) -> Vec<u32>,
    ) -> Result<Self, BankError> {
        Self::build(frame, plans, &top_k_coker_rows(512))
    }

    pub fn build(
        frame: &'a SectorFrame<'a>,
        plans: &[RowPlan],
        preferred: &[u32],
    ) -> Result<Self, BankError> {
        let mut by_id = BTreeMap::new();
        for plan in plans {
            if by_id.insert(plan.stable_id, plan).is_some() {
                return Err(BankError::DuplicateId);
            }
        }
        if preferred.iter().any(|id| !by_id.contains_key(id)) {
            return Err(BankError::UnknownId);
        }

        let mut used_ids = BTreeSet::new();
        let mut used_supports = BTreeSet::new();
        let mut lanes = Vec::new();
        let mut by_site = vec![[0; 8]; frame.n()];
        for id in preferred.iter().chain(by_id.keys()) {
            if lanes.len() == 512 {
                break;
            }
            if !used_ids.insert(*id) {
                continue;
            }
            let plan = by_id[id];
            if plan.selector.windows(2).any(|w| w[0] >= w[1]) {
                return Err(BankError::BadSelector);
            }
            let mut support = vec![0; words(frame.n())];
            for &source in &plan.selector {
                let row = frame.h.get(source as usize).ok_or(BankError::BadSelector)?;
                xor(&mut support, row);
            }
            if let Some(stored) = &plan.stored_support {
                if ones(&support).ne(stored.iter().map(|&v| v as usize)) {
                    return Err(BankError::WrongSupport);
                }
            }
            if first(&support).is_none() || used_supports.contains(&support) {
                continue;
            }
            let lane = lanes.len();
            for v in ones(&support) {
                set(&mut by_site[v], lane);
            }
            used_supports.insert(support);
            lanes.push(Lane { id: *id, selector: plan.selector.clone() });
        }
        Ok(Self { frame, lanes, by_site })
    }

    pub fn len(&self) -> usize {
        self.lanes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lanes.is_empty()
    }

    pub fn lane(&self, i: usize) -> Option<(u32, &[u32])> {
        let lane = self.lanes.get(i)?;
        Some((lane.id, &lane.selector))
    }

    pub fn site_lanes(&self, v: usize) -> Option<&[u64; 8]> {
        self.by_site.get(v)
    }

    pub fn project(&self, syndrome: &[u64]) -> Option<[u64; 8]> {
        if !shaped(syndrome, self.frame.h.len()) {
            return None;
        }
        let mut out = [0; 8];
        for (i, lane) in self.lanes.iter().enumerate() {
            let odd = lane.selector.iter()
                .fold(false, |p, &j| p ^ bit(syndrome, j as usize));
            if odd {
                set(&mut out, i);
            }
        }
        Some(out)
    }
}

/// Public fields are readable through Pricing's shared Deref. Pricing exposes
/// no mutable dereference, public constructor, or replaceable deficit slice.
pub struct PriceFields<'a> {
    pub epoch: u64,
    pub scale: u8,
    pub objective: i64,
    pub deficit_by_site: &'a [u8],
    pub deps: Deps,
}

pub struct Pricing<'a> {
    fields: PriceFields<'a>,
    frame: &'a SectorFrame<'a>,
    snapshot: NodeRef<'a>,
    gap: i64,
}

impl<'a> Deref for Pricing<'a> {
    type Target = PriceFields<'a>;

    fn deref(&self) -> &Self::Target {
        &self.fields
    }
}

impl Pricing<'_> {
    pub fn gap_for(&self, frame: &SectorFrame<'_>, node: &NodeRef<'_>) -> Option<i64> {
        let s = &self.snapshot;
        let matches = ptr::eq(self.frame, frame)
            && self.epoch == node.state_epoch
            && s.remaining == node.remaining
            && s.live_deps == node.live_deps
            && s.selected == node.selected
            && s.fixed_zero == node.fixed_zero
            && s.live == node.live
            && s.syndrome == node.syndrome
            && s.logical == node.logical
            && s.decision_ply == node.decision_ply
            && ptr::eq(s.domain, node.domain);
        matches.then_some(self.gap)
    }
}

/// Recompute every integer coefficient from verified physical parity rows.
/// On failure scratch may have been overwritten, but no certificate escapes.
pub fn verify_integer_pricing<'a>(
    bank: &DualBank512<'a>,
    node: &NodeRef<'a>,
    scale: u8,
    prices: &[i64],
    premise_deps: Deps,
    scratch: &'a mut [u8],
) -> Option<Pricing<'a>> {
    if !matches!(scale, 4 | 16)
        || prices.len() != bank.len()
        || prices.iter().any(|&p| p < 0)
        || scratch.len() != bank.frame.n()
        || !bank.frame.coherent(node)
    {
        return None;
    }
    let demand = bank.project(node.syndrome)?;
    let mut objective = 0_i64;
    for i in ones(&demand) {
        objective = objective.checked_add(prices[i])?;
    }
    let q = i64::from(scale);
    let gap = q.checked_mul(node.remaining)?.checked_sub(objective)?;
    scratch.fill(0);
    for v in ones(node.live) {
        let mut load = 0_i64;
        for i in ones(&bank.by_site[v]) {
            load = load.checked_add(prices[i])?;
            if load > q {
                return None;
            }
        }
        scratch[v] = u8::try_from(q.checked_sub(load)?).ok()?;
    }
    Some(Pricing {
        fields: PriceFields {
            epoch: node.state_epoch,
            scale,
            objective,
            deficit_by_site: scratch,
            deps: node.deps().union(premise_deps),
        },
        frame: bank.frame,
        snapshot: *node,
        gap,
    })
}

#[derive(Default)]
struct Partners {
    sites: Vec<usize>,
    first: Option<(u8, usize)>,
    second: Option<(u8, usize)>,
}

impl Partners {
    fn push(&mut self, v: usize, d: u8) {
        self.sites.push(v);
        let item = (d, v);
        if self.first.is_none_or(|a| item < a) {
            self.second = self.first.replace(item);
        } else if self.second.is_none_or(|a| item < a) {
            self.second = Some(item);
        }
    }

    fn min_except(&self, v: usize) -> Option<u8> {
        let (cost, site) = self.first?;
        if site == v {
            self.second.map(|(d, _)| d)
        } else {
            Some(cost)
        }
    }
}

pub fn run_a1_even_partners(
    bank: &DualBank512<'_>,
    node: &NodeRef<'_>,
    price: &Pricing<'_>,
) -> Decision {
    let Some(gap) = price.gap_for(bank.frame, node) else {
        return Decision::Defer;
    };
    if gap < 0 {
        return Decision::Exclude(price.deps);
    }
    let Some(odd) = bank.project(node.syndrome) else {
        return Decision::Defer;
    };
    let mut rows: Vec<Partners> = (0..bank.len()).map(|_| Partners::default()).collect();
    for v in ones(node.live) {
        for i in ones(&bank.by_site[v]).filter(|&i| !bit(&odd, i)) {
            rows[i].push(v, price.deficit_by_site[v]);
        }
    }

    let mut zeros = Vec::new();
    let mut occupied = vec![usize::MAX; bank.frame.n()];
    for v in ones(node.live) {
        let mut cost = i64::from(price.deficit_by_site[v]);
        let mut forbidden = cost > gap;
        for i in ones(&bank.by_site[v]).filter(|&i| !bit(&odd, i)) {
            if forbidden {
                break;
            }
            let row = &rows[i];
            let Some(minimum) = row.min_except(v) else {
                forbidden = true;
                break;
            };
            if row.sites.iter().any(|&u| u != v && occupied[u] == v) {
                continue;
            }
            for &u in &row.sites {
                if u != v {
                    occupied[u] = v;
                }
            }
            let Some(next) = cost.checked_add(i64::from(minimum)) else {
                return Decision::Defer;
            };
            cost = next;
            forbidden = cost > gap;
        }
        if forbidden {
            // Sector construction verified the physical ID range.
            zeros.push(v as u32);
        }
    }
    if zeros.is_empty() {
        Decision::Defer
    } else {
        Decision::Apply(Deductions { ones: Vec::new(), zeros, deps: price.deps })
    }
}

struct Affine {
    pivots: Vec<Option<Column>>,
    null_labels: Basis,
}

impl Affine {
    fn new(frame: &SectorFrame<'_>) -> Self {
        Self {
            pivots: vec![None; frame.h.len()],
            null_labels: Basis::new(frame.k),
        }
    }

    fn insert(&mut self, mut c: Column) {
        while let Some(p) = first(&c.h) {
            match &self.pivots[p] {
                Some(row) => c.add(row),
                None => {
                    self.pivots[p] = Some(c);
                    return;
                }
            }
        }
        self.null_labels.insert(c.l);
    }

    /// target.l starts at the forbidden label. A zero final difference
    /// therefore means the particular solution has that label.
    fn exclusion(
        &self,
        target: &Column,
        use_logicals: bool,
        work: &mut Column,
    ) -> Option<Deps> {
        work.h.clone_from(&target.h);
        work.l.clone_from(&target.l);
        while let Some(p) = first(&work.h) {
            let Some(row) = &self.pivots[p] else {
                return Some(Deps(0));
            };
            work.add(row);
        }
        if use_logicals && self.null_labels.rank == 0 && first(&work.l).is_none() {
            Some(Deps::HOMOLOGY)
        } else {
            None
        }
    }
}

fn target(frame: &SectorFrame<'_>, node: &NodeRef<'_>) -> (Column, bool) {
    let mut value = Column::zero(frame.h.len(), frame.k);
    value.h.copy_from_slice(node.syndrome);
    if let (true, Some(logical)) = (frame.complete, node.logical) {
        value.l.copy_from_slice(logical);
        (value, true)
    } else {
        (value, false)
    }
}

pub fn run_a2_full_live(frame: &SectorFrame<'_>, node: &NodeRef<'_>) -> Decision {
    if !frame.coherent(node) {
        return Decision::Defer;
    }
    if node.remaining < 0 {
        return Decision::Exclude(node.deps());
    }
    let mut basis = Affine::new(frame);
    for v in ones(node.live) {
        basis.insert(frame.columns[v].clone());
    }
    let (rhs, logicals) = target(frame, node);
    match basis.exclusion(&rhs, logicals, &mut Column::zero(frame.h.len(), frame.k)) {
        Some(deps) => Decision::Exclude(node.deps().union(deps)),
        None => Decision::Defer,
    }
}

/// Zero-allocation owned-frame `A2` full-live triangular REF (`#90`/`#91`).
/// Produces bit-identical `Decision` to `run_a2_full_live` (or `Defer` if scratch cap exceeded).
pub fn run_a2_full_live_owned(
    frame: &OwnedSectorFrame,
    node: &NodeRef<'_>,
    sc: &mut A2Scratch,
) -> Decision {
    if ![node.selected, node.fixed_zero, node.live]
        .into_iter()
        .all(|mask| shaped(mask, frame.n()))
        || !shaped(node.syndrome, frame.h_len)
        || (frame.complete && node.logical.is_some_and(|l| !shaped(l, frame.k)))
    {
        return Decision::Defer;
    }
    let live_cnt: usize = node.live.iter().map(|w| w.count_ones() as usize).sum();
    let max_pivots = live_cnt.min(frame.h_rank);
    let max_null = frame.k.min(live_cnt);
    let Some(ep) = sc.reset(frame.h_len, frame.k, max_pivots, max_null) else {
        return Decision::Defer;
    };
    if !frame.coherent_with_scratch(node, sc) {
        return Decision::Defer;
    }
    if node.remaining < 0 {
        return Decision::Exclude(node.deps());
    }
    let hw = sc.hw;
    let kw = sc.kw;
    let mut used_h = 0usize;
    let mut null_rank = 0usize;
    for v in ones(node.live) {
        sc.col_h.copy_from_slice(&frame.columns[v].h);
        sc.col_l.copy_from_slice(&frame.columns[v].l);
        let mut inserted_h = false;
        while let Some(p) = first(&sc.col_h) {
            if sc.piv_epoch[p] == ep {
                let slot = sc.piv_slot[p] as usize;
                let ph_off = slot * hw;
                let pl_off = slot * kw;
                xor(&mut sc.col_h, &sc.pivots_h[ph_off..ph_off + hw]);
                xor(&mut sc.col_l, &sc.pivots_l[pl_off..pl_off + kw]);
            } else {
                if used_h >= max_pivots {
                    return Decision::Defer;
                }
                let slot = used_h;
                used_h += 1;
                let ph_off = slot * hw;
                let pl_off = slot * kw;
                sc.pivots_h[ph_off..ph_off + hw].copy_from_slice(&sc.col_h);
                sc.pivots_l[pl_off..pl_off + kw].copy_from_slice(&sc.col_l);
                sc.piv_slot[p] = slot as u32;
                sc.piv_epoch[p] = ep;
                inserted_h = true;
                break;
            }
        }
        if !inserted_h && kw > 0 {
            while let Some(pl) = first(&sc.col_l) {
                if sc.null_epoch[pl] == ep {
                    let nl_off = (sc.null_slot[pl] as usize) * kw;
                    xor(&mut sc.col_l, &sc.null_pivots[nl_off..nl_off + kw]);
                } else {
                    if null_rank >= max_null {
                        return Decision::Defer;
                    }
                    let slot = null_rank;
                    null_rank += 1;
                    let nl_off = slot * kw;
                    sc.null_pivots[nl_off..nl_off + kw].copy_from_slice(&sc.col_l);
                    sc.null_slot[pl] = slot as u32;
                    sc.null_epoch[pl] = ep;
                    break;
                }
            }
        }
    }
    sc.work_h.copy_from_slice(node.syndrome);
    let use_logicals = if let (true, Some(logical)) = (frame.complete, node.logical) {
        sc.work_l.copy_from_slice(logical);
        true
    } else {
        sc.work_l.fill(0);
        false
    };
    while let Some(p) = first(&sc.work_h) {
        if sc.piv_epoch[p] != ep {
            return Decision::Exclude(node.deps());
        }
        let slot = sc.piv_slot[p] as usize;
        let ph_off = slot * hw;
        let pl_off = slot * kw;
        xor(&mut sc.work_h, &sc.pivots_h[ph_off..ph_off + hw]);
        xor(&mut sc.work_l, &sc.pivots_l[pl_off..pl_off + kw]);
    }
    if use_logicals && null_rank == 0 && first(&sc.work_l).is_none() {
        Decision::Exclude(node.deps().union(Deps::HOMOLOGY))
    } else {
        Decision::Defer
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rung {
    Closed(Deps),
    CheapOpen,
    ExpensiveOpen,
    Capped,
}

fn shell(
    frame: &SectorFrame<'_>,
    node: &NodeRef<'_>,
    price: &Pricing<'_>,
    gap: i64,
    t: u8,
    cap: usize,
) -> Rung {
    if cap == 0 {
        return Rung::Capped;
    }
    let mut basis = Affine::new(frame);
    let mut expensive = Vec::new();
    for v in ones(node.live) {
        let d = price.deficit_by_site[v];
        if d <= t {
            basis.insert(frame.columns[v].clone());
        } else if i64::from(d) <= gap {
            expensive.push((d, v));
        }
    }
    expensive.sort_unstable();
    let (mut rhs, logicals) = target(frame, node);
    let mut work = Column::zero(frame.h.len(), frame.k);
    let Some(mut deps) = basis.exclusion(&rhs, logicals, &mut work) else {
        return Rung::CheapOpen;
    };

    // Increasing indices enumerate distinct sites. With d >= t + 1,
    // affordability also enforces the cardinality bound on expensive sites.
    let mut path: Vec<usize> = Vec::new();
    let mut next = 0;
    let mut room = gap;
    let mut visited = 1;
    loop {
        if let Some(&(d, v)) = expensive.get(next) {
            if i64::from(d) <= room {
                if visited == cap {
                    return Rung::Capped;
                }
                visited += 1;
                path.push(next);
                next += 1;
                room -= i64::from(d); // 0 <= d <= room
                rhs.add(&frame.columns[v]);
                match basis.exclusion(&rhs, logicals, &mut work) {
                    Some(child) => deps = deps.union(child),
                    None => return Rung::ExpensiveOpen,
                }
                continue;
            }
        }
        let Some(previous) = path.pop() else {
            return Rung::Closed(deps);
        };
        let (d, v) = expensive[previous];
        rhs.add(&frame.columns[v]);
        // Restores the exact value before the matching subtraction.
        room += i64::from(d);
        next = previous + 1;
    }
}

/// Includes t=0 and then uses the supplied distinct thresholds in increasing
/// order. `subset_cap` includes the empty set and is charged per rung.
pub fn run_a2_multi_shell(
    frame: &SectorFrame<'_>,
    node: &NodeRef<'_>,
    price: &Pricing<'_>,
    thresholds: &[u8],
    subset_cap: usize,
) -> Decision {
    let Some(gap) = price.gap_for(frame, node) else {
        return Decision::Defer;
    };
    if gap < 0 {
        return Decision::Exclude(price.deps);
    }
    let mut scheduled = [false; 17];
    scheduled[0] = true;
    for &t in thresholds {
        scheduled[usize::from(t.min(price.scale))] = true;
    }
    for (t, &enabled) in scheduled.iter().enumerate() {
        if enabled {
            match shell(frame, node, price, gap, t as u8, subset_cap) {
                Rung::Closed(deps) => return Decision::Exclude(price.deps.union(deps)),
                Rung::CheapOpen => break,
                Rung::ExpensiveOpen | Rung::Capped => {}
            }
        }
    }
    Decision::Defer
}

// Trace merger for the row-5 acceptance tests and the prep_cache trace writer.
// The reader verifies shard digests and supplies the common binding digest
// covering fingerprint, sector, physical/S2 order, bank and counter version.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceCount {
    pub id: u32,
    pub trials: u64,
    pub credits: u64,
    pub work: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceShard<'a> {
    pub binding: [u8; 32],
    pub cutoff: u32,
    pub start: u64,
    pub end: u64, // exclusive
    pub digest: [u8; 32],
    pub complete: bool,
    pub rows: &'a [TraceCount],
    pub sites: &'a [TraceCount],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError {
    BadShard,
    IncompatibleBinding,
    Overlap,
    BadCounters,
    Overflow,
}

#[derive(Debug, PartialEq, Eq)]
pub struct TraceTraining {
    pub binding: Option<[u8; 32]>,
    pub rows: Vec<TraceCount>,
    pub sites: Vec<TraceCount>,
}

type Totals = BTreeMap<u32, [u128; 3]>;

fn accumulate(records: &[TraceCount], totals: &mut Totals) -> Result<(), TraceError> {
    if records.windows(2).any(|w| w[0].id >= w[1].id) {
        return Err(TraceError::BadCounters);
    }
    for r in records {
        if r.credits > r.trials {
            return Err(TraceError::BadCounters);
        }
        let total = totals.entry(r.id).or_default();
        for (dst, src) in total.iter_mut().zip([r.trials, r.credits, r.work]) {
            *dst = dst.checked_add(u128::from(src)).ok_or(TraceError::Overflow)?;
        }
    }
    Ok(())
}

fn finish_counts(totals: Totals) -> Result<Vec<TraceCount>, TraceError> {
    totals.into_iter().map(|(id, [trials, credits, work])| {
        Ok(TraceCount {
            id,
            trials: u64::try_from(trials).map_err(|_| TraceError::Overflow)?,
            credits: u64::try_from(credits).map_err(|_| TraceError::Overflow)?,
            work: u64::try_from(work).map_err(|_| TraceError::Overflow)?,
        })
    }).collect()
}

pub fn merge_trace_shards(
    shards: &[TraceShard<'_>],
    target_w: u32,
) -> Result<TraceTraining, TraceError> {
    let mut sorted = shards.to_vec();
    sorted.sort_unstable_by_key(|s| (s.binding, s.cutoff, s.start, s.end, s.digest));
    let binding = sorted.first().map(|s| s.binding);
    let mut previous: Option<TraceShard<'_>> = None;
    let mut rows = Totals::new();
    let mut sites = Totals::new();
    for s in sorted {
        if Some(s.binding) != binding {
            return Err(TraceError::IncompatibleBinding);
        }
        if !s.complete || s.start >= s.end
            || !matches!(target_w.checked_sub(s.cutoff), Some(1 | 2))
        {
            return Err(TraceError::BadShard);
        }
        if let Some(p) = previous {
            if p == s {
                continue;
            }
            if p.cutoff == s.cutoff && s.start < p.end {
                return Err(TraceError::Overlap);
            }
        }
        accumulate(s.rows, &mut rows)?;
        accumulate(s.sites, &mut sites)?;
        previous = Some(s);
    }
    Ok(TraceTraining {
        binding,
        rows: finish_counts(rows)?,
        sites: finish_counts(sites)?,
    })
}

impl TraceTraining {
    fn ordered(records: &[TraceCount], k: usize) -> Vec<u32> {
        let mut sorted: Vec<_> = records.iter().collect();
        sorted.sort_unstable_by(|a, b| {
            let left = u128::from(a.credits) * u128::from(b.work.max(1));
            let right = u128::from(b.credits) * u128::from(a.work.max(1));
            right.cmp(&left)
                .then_with(|| b.credits.cmp(&a.credits))
                .then_with(|| b.trials.cmp(&a.trials))
                .then_with(|| a.id.cmp(&b.id))
        });
        sorted.into_iter().take(k).map(|r| r.id).collect()
    }

    pub fn top_k_coker_rows(&self, k: usize) -> Vec<u32> {
        Self::ordered(&self.rows, k)
    }

    pub fn site_pivot_order(&self) -> Vec<u32> {
        Self::ordered(&self.sites, self.sites.len())
    }

    pub fn encode_counts(records: &[TraceCount]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for r in records {
            bytes.extend_from_slice(&r.id.to_le_bytes());
            bytes.extend_from_slice(&0_u32.to_le_bytes());
            for count in [r.trials, r.credits, r.work] {
                bytes.extend_from_slice(&count.to_le_bytes());
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(values: &[u64]) -> Vec<Vec<u64>> {
        values.iter().map(|&v| vec![v]).collect()
    }

    fn identity(n: usize) -> Vec<Vec<u64>> {
        (0..n).map(|i| {
            let mut r = vec![0; words(n)];
            set(&mut r, i);
            r
        }).collect()
    }

    fn frame<'a>(
        n: usize,
        h: &'a [Vec<u64>],
        g: &'a [Vec<u64>],
        l: &'a [Vec<u64>],
    ) -> SectorFrame<'a> {
        SectorBinding { side: Side::X, n, h, g, l }
            .check(Side::X, TerminalCss { n, hx: g, hz: h }).unwrap()
    }

    fn raw(count: usize) -> Vec<RowPlan> {
        (0..count).map(|i| RowPlan {
            stable_id: i as u32,
            selector: vec![i as u32],
            stored_support: None,
        }).collect()
    }

    // The physical masks in small fixtures fit one word. Syndrome and
    // logical vectors have their actual widths, including zero words.
    struct Snapshot {
        p: [u64; 1],
        z: [u64; 1],
        f: [u64; 1],
        s: Vec<u64>,
        l: Vec<u64>,
        b: i64,
    }

    impl Snapshot {
        fn new(frame: &SectorFrame<'_>, p: u64, f: u64, b: i64) -> Self {
            assert!((1..64).contains(&frame.n()));
            let mut c = Column::zero(frame.h.len(), frame.k);
            for v in ones(&[p]) {
                c.add(&frame.columns[v]);
            }
            Self {
                p: [p],
                z: [((1_u64 << frame.n()) - 1) & !(p | f)],
                f: [f],
                s: c.h,
                l: c.l,
                b,
            }
        }

        fn node(&self) -> NodeRef<'_> {
            NodeRef {
                selected: &self.p,
                fixed_zero: &self.z,
                live: &self.f,
                syndrome: &self.s,
                logical: Some(&self.l),
                remaining: self.b,
                decision_ply: 1,
                state_epoch: 7,
                live_deps: Deps::DOMAIN,
                domain: &TrivialDomain,
            }
        }
    }

    fn locks(d: Decision) -> Vec<u32> {
        match d {
            Decision::Defer => Vec::new(),
            Decision::Apply(delta) => {
                assert!(delta.ones.is_empty());
                delta.zeros
            }
            other => panic!("unexpected decision {other:?}"),
        }
    }

    fn excluded(d: Decision) -> bool {
        matches!(d, Decision::Exclude(_))
    }

    #[test]
    fn sector_identity_orthogonality_rank_padding_and_terminal_equivalence() {
        let hx = rows(&[3, 3]);
        let hz = rows(&[12]);
        let logical = rows(&[3, 4, 0]);
        let terminal = TerminalCss { n: 4, hx: &hx, hz: &hz };
        let x = SectorBinding {
            side: Side::X, n: 4, h: &hz, g: &hx, l: &logical,
        };
        assert_eq!(x.check(Side::Z, terminal).err(), Some(BindError::WrongSector));
        let swapped = SectorBinding { h: &hx, g: &hz, ..x };
        assert_eq!(swapped.check(Side::X, terminal).err(),
                   Some(BindError::PhysicalOrderOrRows));

        let bad = rows(&[1]);
        let bad_terminal = TerminalCss { hz: &bad, ..terminal };
        assert_eq!(SectorBinding { h: &bad, ..x }.check(Side::X, bad_terminal).err(),
                   Some(BindError::CheckNotOrthogonal));
        assert_eq!(SectorBinding { l: &bad, ..x }.check(Side::X, terminal).err(),
                   Some(BindError::LogicalNotOrthogonal));
        assert_eq!(SectorBinding { l: &[], ..x }.check(Side::X, terminal).err(),
                   Some(BindError::IncompleteLogicalFrame));
        let padding = rows(&[16]);
        assert_eq!(SectorBinding { l: &padding, ..x }.check(Side::X, terminal).err(),
                   Some(BindError::Shape));

        let z_logical = rows(&[1, 12]);
        let z = SectorBinding {
            side: Side::Z, n: 4, h: &hx, g: &hz, l: &z_logical,
        };
        for bound in [x, z] {
            let f = bound.check(bound.side, terminal).unwrap();
            for p in 0..16 {
                let snap = Snapshot::new(&f, p, 0, 0);
                let labelled_cycle = first(&snap.s).is_none() && first(&snap.l).is_some();
                assert_eq!(terminal.nontrivial_cycle(bound.side, &[p]), Some(labelled_cycle));
            }
        }
    }

    #[test]
    fn parity_stars_disjoint_shared_empty_odd_equality() {
        let run = |n, masks: &[u64], p, live, b, prices: &[i64]| {
            let h = rows(masks);
            let l = identity(n);
            let f = frame(n, &h, &[], &l);
            let bank = DualBank512::build(&f, &raw(h.len()), &[]).unwrap();
            let snap = Snapshot::new(&f, p, live, b);
            let node = snap.node();
            let mut scratch = vec![0; n];
            let price = verify_integer_pricing(
                &bank, &node, 4, prices, Deps(0), &mut scratch,
            ).unwrap();
            locks(run_a1_even_partners(&bank, &node, &price))
        };
        assert!(run(3, &[3, 5], 0, 7, 2, &[0, 0]).contains(&0));
        assert!(!run(3, &[3, 5], 0, 7, 3, &[0, 0]).contains(&0));

        // Site 1 is the unique cheapest partner in both stars. Its cost
        // is 2, d[0] is 4 and g is 6. The valid tail is {0,1}.
        assert!(!run(5, &[7, 11, 18], 16, 15, 2, &[0, 0, 2]).contains(&0));
        assert!(run(2, &[3], 0, 1, 1, &[0]).contains(&0));
        assert!(!run(2, &[3], 2, 1, 1, &[0]).contains(&0));

        let mut ties = Partners::default();
        ties.push(8, 2);
        ties.push(3, 2);
        ties.push(1, 4);
        assert_eq!((ties.min_except(3), ties.min_except(8)), (Some(2), Some(2)));
    }

    #[test]
    fn integer_certificates_cannot_be_spliced_or_reused_on_another_snapshot() {
        let h = rows(&[3, 5]);
        let l = identity(3);
        let f = frame(3, &h, &[], &l);
        let bank = DualBank512::build(&f, &raw(2), &[]).unwrap();
        let snap = Snapshot::new(&f, 1, 6, 2);
        let n = snap.node();
        let mut a = [0; 3];
        let mut b = [0; 3];
        let mut c = [0; 3];
        let p = verify_integer_pricing(&bank, &n, 4, &[2, 3], Deps(0), &mut a).unwrap();
        assert_eq!((p.objective, p.gap_for(&f, &n)), (5, Some(3)));
        assert_eq!(p.deficit_by_site, &[0, 2, 1]);
        let x = verify_integer_pricing(&bank, &n, 4, &[4, 0], Deps(0), &mut b).unwrap();
        let y = verify_integer_pricing(&bank, &n, 4, &[0, 4], Deps(0), &mut c).unwrap();
        for price in [&x, &y] {
            assert_eq!(price.gap_for(&f, &n), Some(4));
            assert_eq!(run_a2_multi_shell(&f, &n, price, &[4], 10), Decision::Defer);
        }
        assert_eq!(y.deficit_by_site[1] + x.deficit_by_site[2], 8);
        assert!(p.gap_for(&f, &NodeRef { state_epoch: 8, ..n }).is_none());
        assert!(p.gap_for(&f, &NodeRef { live: &[2], ..n }).is_none());
        assert!(p.gap_for(&f, &NodeRef { remaining: 1, ..n }).is_none());

        let mut tmp = [0; 3];
        let shorter = NodeRef { remaining: 1, ..n };
        let neg = verify_integer_pricing(&bank, &shorter, 4, &[2, 3], Deps(0), &mut tmp)
            .unwrap();
        assert_eq!(neg.gap_for(&f, &shorter), Some(-1));
        assert!(excluded(run_a1_even_partners(&bank, &shorter, &neg)));
        assert!(excluded(run_a2_multi_shell(&f, &shorter, &neg, &[], 0)));

        for (q, ps, budget) in [
            (8, [0, 0], 2), (4, [-1, 0], 2), (4, [5, 0], 2),
            (4, [i64::MAX, 1], 2), (16, [1, 1], i64::MAX),
        ] {
            let nn = NodeRef { remaining: budget, ..n };
            assert!(verify_integer_pricing(&bank, &nn, q, &ps, Deps(0), &mut tmp).is_none());
        }
        let root = Snapshot::new(&f, 0, 7, 2);
        assert!(verify_integer_pricing(&bank, &root.node(), 4, &[2, 3],
                                       Deps(0), &mut tmp).is_none());
        let wide = verify_integer_pricing(&bank, &root.node(), 16, &[2, 3],
                                          Deps(0), &mut tmp).unwrap();
        assert_eq!(wide.objective, 0);
        assert_eq!(wide.deficit_by_site, &[11, 14, 13]);
    }

    #[test]
    fn full_live_unique_trivial_outside_check_missing_syndrome_and_high_labels() {
        let h = rows(&[3]);
        let g = rows(&[3]);
        let l = rows(&[4]);
        let f = frame(3, &h, &g, &l);
        let unique = Snapshot::new(&f, 1, 2, 2);
        assert!(excluded(run_a2_full_live(&f, &unique.node())));
        let all = Snapshot::new(&f, 1, 6, 2);
        assert_eq!(run_a2_full_live(&f, &all.node()), Decision::Defer);
        let missing = Snapshot::new(&f, 1, 4, 2);
        let fallback = SectorFrame::syndrome_only(
            TerminalCss { n: 3, hx: &g, hz: &h }, Side::X,
        ).unwrap();
        assert!(excluded(run_a2_full_live(&fallback, &missing.node())));
        assert_eq!(run_a2_full_live(&fallback, &unique.node()), Decision::Defer);
        assert_eq!(run_a2_full_live(&f, &NodeRef { logical: None, ..unique.node() }),
                   Decision::Defer);
        assert_eq!(run_a2_full_live(&f, &NodeRef { syndrome: &[0], ..unique.node() }),
                   Decision::Defer);

        for high in [64, 512, 701] {
            let mut labels = vec![vec![0]; high + 1];
            labels[high][0] = 1;
            let free = frame(1, &[], &[], &labels);
            let snap = Snapshot::new(&free, 0, 1, 1);
            assert_eq!(run_a2_full_live(&free, &snap.node()), Decision::Defer);
            // Unique attainable tail label is zero. The forbidden prefix
            // label differs only in the high coordinate.
            let selected = Snapshot::new(&free, 1, 0, 0);
            assert_eq!(run_a2_full_live(&free, &selected.node()), Decision::Defer);
        }
    }

    #[test]
    fn shell_cap_distinct_sites_and_nonzero_cheap_kernel() {
        let h = rows(&[3, 5]);
        let l = identity(3);
        let f = frame(3, &h, &[], &l);
        let bank = DualBank512::build(&f, &raw(2), &[]).unwrap();
        let snap = Snapshot::new(&f, 1, 2, 2);
        let n = snap.node();
        let mut bytes = [0; 3];
        let p = verify_integer_pricing(&bank, &n, 4, &[0, 0], Deps(0), &mut bytes)
            .unwrap();
        assert_eq!(run_a2_multi_shell(&f, &n, &p, &[], 1), Decision::Defer);
        assert!(excluded(run_a2_multi_shell(&f, &n, &p, &[], 2)));
        assert!(excluded(run_a2_multi_shell(&f, &n, &p, &[4], 1)));

        let h = rows(&[3]);
        let l = identity(2);
        let f = frame(2, &h, &[], &l);
        let bank = DualBank512::build(&f, &raw(1), &[]).unwrap();
        let snap = Snapshot::new(&f, 0, 3, 2);
        let n = snap.node();
        let mut bytes = [0; 2];
        let p = verify_integer_pricing(&bank, &n, 4, &[0], Deps(0), &mut bytes).unwrap();
        // Equal H columns, different L columns. Both expensive sites are
        // needed at t=0. At t=4 both belong to the cheap logical kernel.
        assert_eq!(shell(&f, &n, &p, 8, 0, 4), Rung::ExpensiveOpen);
        assert_eq!(shell(&f, &n, &p, 8, 4, 1), Rung::CheapOpen);
    }

    #[test]
    fn differential_all_small_nodes_budgets_prices_and_thresholds() {
        let h = rows(&[7, 11]);
        let l = identity(4);
        let f = frame(4, &h, &[], &l);
        let bank = DualBank512::build(&f, &raw(2), &[]).unwrap();

        for prefix in 0_u64..16 {
            for live in 0_u64..16 {
                if live & prefix != 0 {
                    continue;
                }
                for budget in 0_i64..=4 {
                    let snap = Snapshot::new(&f, prefix, live, budget);
                    let node = snap.node();
                    let cycles: Vec<u64> = (0_u64..16).filter(|&x| {
                        let physical = prefix ^ x;
                        x & !live == 0 && physical != 0 && h.iter().all(|row| {
                            (row[0] & physical).count_ones() % 2 == 0
                        })
                    }).collect();
                    assert_eq!(excluded(run_a2_full_live(&f, &node)), cycles.is_empty());

                    for prices in [[0, 0], [1, 2], [3, 1], [0, 4]] {
                        let mut bytes = [0; 4];
                        let p = verify_integer_pricing(
                            &bank, &node, 4, &prices, Deps(0), &mut bytes,
                        ).unwrap();
                        let feasible: Vec<_> = cycles.iter().copied()
                            .filter(|x| i64::from(x.count_ones()) <= budget).collect();
                        let a1 = run_a1_even_partners(&bank, &node, &p);
                        if excluded(a1.clone()) {
                            assert!(feasible.is_empty());
                        } else {
                            for v in locks(a1) {
                                assert!(feasible.iter().all(|x| x & (1 << v) == 0));
                            }
                        }
                        let gap = p.gap_for(&f, &node).unwrap();
                        if gap < 0 {
                            assert!(feasible.is_empty());
                            continue;
                        }
                        for t in 0..=4 {
                            let open = cycles.iter().any(|&x| {
                                let mut cost = 0_i64;
                                for v in ones(&[x]) {
                                    let d = p.deficit_by_site[v];
                                    if d > t {
                                        cost += i64::from(d);
                                    }
                                }
                                cost <= gap
                            });
                            let r = shell(&f, &node, &p, gap, t, 16);
                            assert_ne!(r, Rung::Capped);
                            assert_eq!(matches!(r, Rung::Closed(_)), !open);
                        }
                        if excluded(run_a2_multi_shell(&f, &node, &p, &[1, 2, 3, 4], 3)) {
                            assert!(feasible.is_empty());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bank_width_order_selectors_unused_lanes_and_deduplication() {
        for n in [0, 1, 511, 512, 513] {
            let h = identity(n);
            let f = frame(n, &h, &[], &[]);
            let bank = DualBank512::from_trace(&f, &raw(n), |k| {
                assert_eq!(k, 512);
                (0..n as u32).rev().take(k).collect()
            }).unwrap();
            assert_eq!(bank.len(), n.min(512));
            let mut s = vec![0; words(n)];
            for v in (0..n).step_by(3) {
                set(&mut s, v);
            }
            let projection = bank.project(&s).unwrap();
            let mut expected = [0; 8];
            for i in 0..bank.len() {
                let v = n - 1 - i;
                assert_eq!(bank.lane(i), Some((v as u32, &[v as u32][..])));
                let mut only = [0; 8];
                set(&mut only, i);
                assert_eq!(bank.site_lanes(v), Some(&only));
                if bit(&s, v) {
                    set(&mut expected, i);
                }
            }
            assert_eq!(projection, expected);
            if n == 513 {
                assert_eq!(bank.site_lanes(0), Some(&[0; 8]));
            }
        }

        let h = rows(&[3, 6, 5, 0]);
        let l = identity(3);
        let f = frame(3, &h, &[], &l);
        let mut plans = raw(4);
        plans.push(RowPlan {
            stable_id: 8, selector: vec![0, 1], stored_support: Some(vec![0, 2]),
        });
        let bank = DualBank512::build(&f, &plans, &[8, 8]).unwrap();
        assert_eq!(bank.len(), 3);
        assert_eq!(bank.lane(0), Some((8, &[0, 1][..])));
        assert!(bit(&bank.project(&[1]).unwrap(), 0));
        plans[4].stored_support = Some(vec![1]);
        assert_eq!(DualBank512::build(&f, &plans, &[8]).err(), Some(BankError::WrongSupport));
        plans[4].selector = vec![4];
        assert_eq!(DualBank512::build(&f, &plans, &[8]).err(), Some(BankError::BadSelector));
    }

    #[test]
    fn trace_delivery_bytes_ranking_conflicts_and_checked_sums() {
        let a = [
            TraceCount { id: 1, trials: 4, credits: 3, work: 6 },
            TraceCount { id: 8, trials: 4, credits: 2, work: 2 },
        ];
        let b = [TraceCount { id: 1, trials: 2, credits: 1, work: 2 }];
        let first = TraceShard {
            binding: [3; 32], cutoff: 42, start: 0, end: 8, digest: [1; 32],
            complete: true, rows: &a, sites: &b,
        };
        let next = TraceShard {
            start: 8, end: 12, digest: [2; 32], rows: &b, sites: &a, ..first
        };
        let expected = merge_trace_shards(&[first, next], 44).unwrap();
        let replay = merge_trace_shards(&[next, first, next, first], 44).unwrap();
        assert_eq!(expected, replay);
        for (x, y) in [(&expected.rows, &replay.rows), (&expected.sites, &replay.sites)] {
            assert_eq!(TraceTraining::encode_counts(x), TraceTraining::encode_counts(y));
            assert_eq!(TraceTraining::encode_counts(x).len(), 64);
        }
        assert_eq!(expected.top_k_coker_rows(512), vec![8, 1]);
        assert_eq!(expected.site_pivot_order(), vec![8, 1]);
        assert_eq!(merge_trace_shards(&[first, TraceShard { start: 7, ..next }], 44),
                   Err(TraceError::Overlap));
        assert_eq!(merge_trace_shards(&[first, TraceShard { rows: &b, ..first }], 44),
                   Err(TraceError::Overlap));
        assert_eq!(merge_trace_shards(&[first, TraceShard { binding: [0; 32], ..next }], 44),
                   Err(TraceError::IncompatibleBinding));
        let huge = [TraceCount { id: 1, trials: u64::MAX, credits: 0, work: 0 }];
        assert_eq!(merge_trace_shards(&[first, TraceShard { rows: &huge, ..next }], 44),
                   Err(TraceError::Overflow));
    }
}
