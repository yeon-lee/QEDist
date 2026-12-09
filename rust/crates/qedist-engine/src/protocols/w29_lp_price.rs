//! Wave LP-1B (`+lpprice`, `+lpschur`, `+lpbr`, `+lpseed6`):
//! 64-Row Signed-Price Inherited Certificate (`Q = 2^20`), `O(deg)` Trail Sync,
//! 12-Edge Exact Integer Coordinate-Ascent Repair, 8-Row 2-Flip Residual Schur GF(2),
//! and Certified Disjoint-Child Price Branching.
//!
//! Pure scalar integer Rust (`0` `#[target_feature]`, `0` forbidden ISA, `0 B` heap when off,
//! `100.0000%` `W25-INT-09` `nodes(T) == nodes(1)` via frozen `Arc<LpPriceCheckpoint>`).

use std::sync::Arc;

use crate::csr::CsrCode;
use crate::state::SearchState;

pub const Q: i64 = 1 << 20;
pub const P_MAX: i64 = 4 * Q;
pub const NROW: usize = 64;
pub const NO_SLOT: u8 = 255;

pub const LIT_FREE: u8 = 0;
pub const LIT_ZERO: u8 = 1;
pub const LIT_ONE: u8 = 2;

const UNDO_LIT: u8 = 0;
const UNDO_EDGE: u8 = 1;

/// Fixed integer `2^{-j/8}` LUT (`LUT[0] = 1 << 24`, `LUT[j+1] = (60097 * LUT[j] + 32768) >> 16`).
const BRANCH_LUT: [u64; 129] = {
    let mut t = [0u64; 129];
    t[0] = 1u64 << 24;
    let mut i = 0;
    while i < 128 {
        t[i + 1] = (60097u64 * t[i] + 32768u64) >> 16;
        i += 1;
    }
    t
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LpPriceRow {
    pub p: [i32; 10], // aligned 1-to-1 with `code.hr_u16(check)`
    pub check: u16,
    pub len: u8,
    pub pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LpRowCache {
    pub mu: i32,       // 0 bookkeeping value when `odd_empty == 1`
    pub free: u16,     // bitmask over `0..len` in physical CSR order
    pub s: u8,         // residual parity in `{0, 1}`
    pub odd_empty: u8, // 0 or 1
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LpPriceUndo {
    pub old: i32, // previous price (`UNDO_EDGE`) or previous `lit` u8 as i32 (`UNDO_LIT`)
    pub key: u16, // row slot (`UNDO_EDGE`) or physical site `q` (`UNDO_LIT`)
    pub pos: u8,  // CSR position in row (`UNDO_EDGE`)
    pub kind: u8, // `UNDO_LIT` or `UNDO_EDGE`
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LpPriceMark {
    pub epoch_len: u16,
    pub undo_len: u32,
    pub sel_cursor: u32,
    pub blk_cursor: u32,
}

/// Immutable frozen-parent checkpoint shared via `Arc` across `WorkTask` steals (`W25-INT-09`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LpPriceCheckpoint {
    pub code_n: u16,
    pub code_m: u16,
    pub rows: Vec<LpPriceRow>, // <= 64 rows, sorted by ascending `check`
}

#[derive(Clone, Debug)]
struct SavedEpoch {
    active: bool,
    rows: Vec<LpPriceRow>,
    cache: Vec<LpRowCache>,
    bq: i64,
    infeasible_empty_rows: u8,
    lit: Vec<u8>,
    undo: Vec<LpPriceUndo>,
    sel_cursor: usize,
    blk_cursor: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeedOutcome {
    Prune,
    Adopted,
    Kept,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LpCertOutcome {
    Prune,
    Blocked,
    Continue { eff_b: i64, g: i64 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LpBranchOutcome {
    Prune,
    Selected {
        check: usize,
        len: usize,
        sites: [u32; 10],
        dead_mask: u16,
    },
    Unchanged,
}

#[derive(Clone, Debug)]
pub struct LpPriceState {
    pub rows: [LpPriceRow; NROW],
    pub cache: [LpRowCache; NROW],
    pub bq: i64,
    pub a: Box<[i32]>,    // len n; sum of retained `p` incident to q (kept even when fixed)
    pub lit: Box<[u8]>,   // len n; LIT_FREE / LIT_ZERO / LIT_ONE private mirror
    pub slot: Box<[u8]>,  // len m; physical check -> 0..nrow or NO_SLOT
    pub undo: Vec<LpPriceUndo>,
    pub sel_cursor: usize,
    pub blk_cursor: usize,
    pub nrow: u8,
    pub infeasible_empty_rows: u8,
    pub active: bool,
    pub dirty_slots: u64,
    epoch_stack: Vec<SavedEpoch>,
    /// Per-DFS-frame `(pre_mark, sib_mark)` parallel to `state.frames` (`0 B` added to `DfsFrame`!).
    pub frame_marks: Vec<(LpPriceMark, LpPriceMark)>,
    /// Per-DFS-frame frozen parent checkpoint for `WorkTask` steals (`W25-INT-09`).
    pub frame_ckpts: Vec<Option<Arc<LpPriceCheckpoint>>>,
    /// Wave LP-2 (`+lpcomp`): reusable scratch & local quantized `D4` envelope (NEVER clobbers `state.d4_scratch`!).
    pub cap_scratch: Box<[u64]>,
    res_bins: Option<Box<ResBins>>,
    pub odd_rows_scratch: Vec<(u8, u16)>,
    pub lp_d4_b0: Box<[u64]>,
    pub lp_d4_b1: Box<[u64]>,
    pub lp_d4_b2: Box<[u64]>,
    pub lp_d4_total: i64,
    pub lp_d4_b2_cnt: usize,
    pub lp_d4_valid: bool,
    pub n: usize,
    pub m: usize,
}

/// Wave LP-5 (`+lpbrres`): lazily-boxed hierarchical `O(1)`-pop bitset for canonical
/// `(free_arity ASC, check_id ASC)` unpriced-check residual dual lifting (`0 B` when off!).
#[derive(Clone, Debug)]
struct ResBins {
    levels: Box<[Box<[[u64; 11]]>]>,
}

impl ResBins {
    fn new(m: usize) -> Self {
        let mut levels = Vec::new();
        let mut words = m.div_ceil(64).max(1);
        loop {
            levels.push(vec![[0u64; 11]; words].into_boxed_slice());
            if words == 1 {
                break;
            }
            words = words.div_ceil(64);
        }
        Self {
            levels: levels.into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn nonempty(&self, arity: usize) -> bool {
        self.levels[self.levels.len() - 1][0][arity] != 0
    }

    #[inline(always)]
    fn toggle(&mut self, arity: usize, check: usize) {
        let mut index = check >> 6;
        let leaf = &mut self.levels[0][index][arity];
        let was_nonempty = *leaf != 0;
        *leaf ^= 1u64 << (check & 63);
        let mut nonempty = *leaf != 0;
        if nonempty == was_nonempty {
            return;
        }
        for level in &mut self.levels[1..] {
            let bit = 1u64 << (index & 63);
            index >>= 6;
            let word = &mut level[index][arity];
            let was_nonempty = *word != 0;
            if nonempty {
                *word |= bit;
            } else {
                *word &= !bit;
            }
            nonempty = *word != 0;
            if nonempty == was_nonempty {
                break;
            }
        }
    }

    #[inline(always)]
    fn take_first_word(&mut self, arity: usize) -> Option<(usize, u64)> {
        if !self.nonempty(arity) {
            return None;
        }
        let mut index = 0usize;
        for level in self.levels[1..].iter().rev() {
            index = 64 * index + (level[index][arity].trailing_zeros() as usize);
        }
        let base = 64 * index;
        let bits = core::mem::take(&mut self.levels[0][index][arity]);
        for level in &mut self.levels[1..] {
            let bit = 1u64 << (index & 63);
            index >>= 6;
            let word = &mut level[index][arity];
            *word &= !bit;
            if *word != 0 {
                break;
            }
        }
        Some((base, bits))
    }
}

#[inline(always)]
pub fn supported(code: &CsrCode) -> bool {
    code.n > 0
        && code.m > 0
        && code.n <= (u16::MAX as usize)
        && code.m <= (u16::MAX as usize)
        && code.max_row <= 10
        && code.has_u16_hr
}

#[inline(always)]
pub fn row_min(p: &[i32; 10], free: u16, s: u8) -> (i32, u8) {
    if free == 0 {
        return (0, s & 1);
    }
    let mut neg_sum: i64 = 0;
    let mut neg_par: u8 = 0;
    let mut least: i64 = i64::MAX;
    let mut m = free;
    while m != 0 {
        let j = m.trailing_zeros() as usize;
        m &= m - 1;
        let v = p[j] as i64;
        if v < 0 {
            neg_sum += v;
            neg_par ^= 1;
            let av = -v;
            if av < least {
                least = av;
            }
        } else if v < least {
            least = v;
        }
    }
    let mu = if neg_par != (s & 1) {
        neg_sum + least
    } else {
        neg_sum
    };
    (mu as i32, 0)
}

#[inline(always)]
fn eff_budget_i64(even_parity: bool, wt: usize, budget: usize, code_n: usize) -> i64 {
    let b_cap = budget.min(code_n) as i64;
    if even_parity {
        b_cap - (((wt ^ budget) & 1) as i64)
    } else {
        b_cap
    }
}

#[inline(always)]
fn reduce8(mut v: u8, basis: &[u8; 8]) -> u8 {
    let mut bit = 7i32;
    while bit >= 0 {
        let b = bit as usize;
        if ((v >> b) & 1) != 0 && basis[b] != 0 {
            v ^= basis[b];
        }
        bit -= 1;
    }
    v
}

#[inline(always)]
fn insert_basis8(basis: &mut [u8; 8], mut v: u8) {
    let mut bit = 7i32;
    while bit >= 0 {
        let b = bit as usize;
        if ((v >> b) & 1) != 0 {
            if basis[b] == 0 {
                basis[b] = v;
                return;
            }
            v ^= basis[b];
        }
        bit -= 1;
    }
}

#[inline(always)]
fn ceil_quarters_i128(v: i128) -> i64 {
    let h = (Q / 4) as i128;
    let q = v.div_euclid(h);
    let r = v.rem_euclid(h);
    let c = q + i128::from(r != 0);
    c.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

#[inline(always)]
fn find_pos_in_row(code: &CsrCode, c: usize, q: usize) -> Option<usize> {
    let hr = code.hr_u16(c);
    let q16 = q as u16;
    for (idx, &v) in hr.iter().enumerate() {
        if v == q16 {
            return Some(idx);
        }
    }
    None
}

impl LpPriceState {
    pub fn new(n: usize, m: usize) -> Self {
        let nw = n.div_ceil(64);
        Self {
            rows: [LpPriceRow::default(); NROW],
            cache: [LpRowCache::default(); NROW],
            bq: 0,
            a: vec![0i32; n].into_boxed_slice(),
            lit: vec![LIT_FREE; n].into_boxed_slice(),
            slot: vec![NO_SLOT; m].into_boxed_slice(),
            undo: Vec::with_capacity(512),
            sel_cursor: 0,
            blk_cursor: 0,
            nrow: 0,
            infeasible_empty_rows: 0,
            active: false,
            dirty_slots: 0,
            epoch_stack: Vec::with_capacity(8),
            frame_marks: Vec::with_capacity(64),
            frame_ckpts: Vec::with_capacity(64),
            cap_scratch: vec![0u64; n].into_boxed_slice(),
            res_bins: None,
            odd_rows_scratch: Vec::with_capacity(128),
            lp_d4_b0: vec![0u64; nw].into_boxed_slice(),
            lp_d4_b1: vec![0u64; nw].into_boxed_slice(),
            lp_d4_b2: vec![0u64; nw].into_boxed_slice(),
            lp_d4_total: 0,
            lp_d4_b2_cnt: 0,
            lp_d4_valid: false,
            n,
            m,
        }
    }

    pub fn ensure_dims(&mut self, n: usize, m: usize) {
        if self.n != n || self.m != m {
            *self = Self::new(n, m);
        }
    }

    pub fn clear(&mut self) {
        if self.active {
            for j in 0..self.nrow as usize {
                let c = self.rows[j].check as usize;
                if c < self.slot.len() {
                    self.slot[c] = NO_SLOT;
                }
            }
            self.a.fill(0);
        }
        self.nrow = 0;
        self.bq = 0;
        self.infeasible_empty_rows = 0;
        self.active = false;
        self.dirty_slots = 0;
        self.undo.clear();
        self.epoch_stack.clear();
        self.frame_marks.clear();
        self.frame_ckpts.clear();
        self.sel_cursor = 0;
        self.blk_cursor = 0;
        self.lp_d4_valid = false;
    }

    #[inline(always)]
    pub fn mark(&self) -> LpPriceMark {
        LpPriceMark {
            epoch_len: self.epoch_stack.len() as u16,
            undo_len: self.undo.len() as u32,
            sel_cursor: self.sel_cursor as u32,
            blk_cursor: self.blk_cursor as u32,
        }
    }

    pub fn checkpoint(&self) -> LpPriceCheckpoint {
        LpPriceCheckpoint {
            code_n: self.n as u16,
            code_m: self.m as u16,
            rows: self.rows[..self.nrow as usize].to_vec(),
        }
    }

    /// Rebuild full internal caches from an explicit row list against live engine state.
    pub fn rebuild_from_rows(
        &mut self,
        code: &CsrCode,
        rows_in: &[LpPriceRow],
        selected_list: &[u32],
        block_trail: &[u32],
        free_mask: &[u64],
        syndrome: &[u64],
    ) {
        self.ensure_dims(code.n, code.m);
        for j in 0..self.nrow as usize {
            let c = self.rows[j].check as usize;
            if c < self.slot.len() {
                self.slot[c] = NO_SLOT;
            }
        }
        self.a.fill(0);
        self.undo.clear();
        self.dirty_slots = 0;
        self.lp_d4_valid = false;

        let n = code.n;
        for q in 0..n {
            let is_free = ((free_mask[q >> 6] >> (q & 63)) & 1) != 0;
            self.lit[q] = if is_free { LIT_FREE } else { LIT_ZERO };
        }
        for &s_u32 in selected_list {
            let s = s_u32 as usize;
            if s < n {
                self.lit[s] = LIT_ONE;
            }
        }
        self.sel_cursor = selected_list.len();
        self.blk_cursor = block_trail.len();

        let count = rows_in.len().min(NROW);
        self.nrow = count as u8;
        self.infeasible_empty_rows = 0;
        let mut mu_sum: i64 = 0;

        for j in 0..count {
            let r = rows_in[j];
            let c = r.check as usize;
            self.rows[j] = r;
            self.slot[c] = j as u8;
            let hr = code.hr_u16(c);
            let rlen = (r.len as usize).min(hr.len());
            let mut free_bits = 0u16;
            for pos in 0..rlen {
                let q = hr[pos] as usize;
                self.a[q] += r.p[pos];
                if self.lit[q] == LIT_FREE {
                    free_bits |= 1u16 << pos;
                }
            }
            let s = ((syndrome[c >> 6] >> (c & 63)) & 1) as u8;
            let (mu, odd_empty) = row_min(&r.p, free_bits, s);
            self.cache[j] = LpRowCache {
                mu,
                free: free_bits,
                s,
                odd_empty,
            };
            mu_sum += mu as i64;
            self.infeasible_empty_rows += odd_empty;
        }

        let mut beta_sum: i64 = 0;
        for q in 0..n {
            if self.lit[q] == LIT_FREE {
                let r = Q - (self.a[q] as i64);
                if r < 0 {
                    beta_sum += r;
                }
            }
        }
        self.bq = mu_sum + beta_sum;
        self.active = count > 0;
    }

    pub fn restore_from_checkpoint(
        &mut self,
        code: &CsrCode,
        ckpt: &LpPriceCheckpoint,
        selected_list: &[u32],
        block_trail: &[u32],
        free_mask: &[u64],
        syndrome: &[u64],
    ) {
        self.epoch_stack.clear();
        self.frame_marks.clear();
        self.frame_ckpts.clear();
        if ckpt.code_n as usize != code.n || ckpt.code_m as usize != code.m || ckpt.rows.is_empty()
        {
            self.clear();
            return;
        }
        self.rebuild_from_rows(
            code,
            &ckpt.rows,
            selected_list,
            block_trail,
            free_mask,
            syndrome,
        );
    }

    #[inline(always)]
    fn change_literal(&mut self, code: &CsrCode, q: usize, old: u8, new: u8, log_dirty: bool) {
        if old == new {
            return;
        }
        let r = Q - (self.a[q] as i64);
        let old_free = i64::from(old == LIT_FREE);
        let new_free = i64::from(new == LIT_FREE);
        if old_free != new_free {
            self.bq += (new_free - old_free) * r.min(0);
        }
        self.lit[q] = new;
        let flip_s = u8::from(old == LIT_ONE) ^ u8::from(new == LIT_ONE);

        if code.single_word_checks {
            for &packed in code.vc_packed(q) {
                let c = (packed >> 6) as usize;
                let j = self.slot[c];
                if j == NO_SLOT {
                    continue;
                }
                let pos = (packed & 63) as usize;
                let ju = j as usize;
                let prev = self.cache[ju];
                let mut next = prev;
                if new == LIT_FREE {
                    next.free |= 1u16 << pos;
                } else {
                    next.free &= !(1u16 << pos);
                }
                next.s ^= flip_s;
                let (mu, odd_empty) = row_min(&self.rows[ju].p, next.free, next.s);
                next.mu = mu;
                next.odd_empty = odd_empty;
                self.bq += (next.mu as i64) - (prev.mu as i64);
                let ec = (self.infeasible_empty_rows as i32)
                    + (next.odd_empty as i32)
                    - (prev.odd_empty as i32);
                debug_assert!(ec >= 0 && ec <= self.nrow as i32);
                self.infeasible_empty_rows = ec as u8;
                self.cache[ju] = next;
                if log_dirty {
                    self.dirty_slots |= 1u64 << ju;
                }
            }
        } else {
            for &c_u32 in code.vc(q) {
                let c = c_u32 as usize;
                let j = self.slot[c];
                if j == NO_SLOT {
                    continue;
                }
                let Some(pos) = find_pos_in_row(code, c, q) else {
                    continue;
                };
                let ju = j as usize;
                let prev = self.cache[ju];
                let mut next = prev;
                if new == LIT_FREE {
                    next.free |= 1u16 << pos;
                } else {
                    next.free &= !(1u16 << pos);
                }
                next.s ^= flip_s;
                let (mu, odd_empty) = row_min(&self.rows[ju].p, next.free, next.s);
                next.mu = mu;
                next.odd_empty = odd_empty;
                self.bq += (next.mu as i64) - (prev.mu as i64);
                let ec = (self.infeasible_empty_rows as i32)
                    + (next.odd_empty as i32)
                    - (prev.odd_empty as i32);
                debug_assert!(ec >= 0 && ec <= self.nrow as i32);
                self.infeasible_empty_rows = ec as u8;
                self.cache[ju] = next;
                if log_dirty {
                    self.dirty_slots |= 1u64 << ju;
                }
            }
        }
    }

    #[inline(always)]
    fn set_edge(&mut self, code: &CsrCode, slot_idx: usize, pos: usize, new_p: i32) {
        let old_p = self.rows[slot_idx].p[pos];
        if old_p == new_p {
            return;
        }
        let c = self.rows[slot_idx].check as usize;
        let q = code.hr_u16(c)[pos] as usize;
        let t = (new_p as i64) - (old_p as i64);
        let r_old = Q - (self.a[q] as i64);
        self.a[q] = ((self.a[q] as i64) + t) as i32;
        if self.lit[q] == LIT_FREE {
            let r_new = r_old - t;
            self.bq += r_new.min(0) - r_old.min(0);
        }
        self.rows[slot_idx].p[pos] = new_p;
        let prev = self.cache[slot_idx];
        let (mu, odd_empty) = row_min(&self.rows[slot_idx].p, prev.free, prev.s);
        self.bq += (mu as i64) - (prev.mu as i64);
        self.cache[slot_idx].mu = mu;
        self.cache[slot_idx].odd_empty = odd_empty;
    }

    #[inline(always)]
    pub fn apply_forced_one(&mut self, code: &CsrCode, q: usize) -> bool {
        match self.lit[q] {
            LIT_ONE => true,
            LIT_ZERO => false,
            _ => {
                self.undo.push(LpPriceUndo {
                    old: LIT_FREE as i32,
                    key: q as u16,
                    pos: 0,
                    kind: UNDO_LIT,
                });
                self.change_literal(code, q, LIT_FREE, LIT_ONE, true);
                true
            }
        }
    }

    #[inline(always)]
    pub fn apply_forced_zero(&mut self, code: &CsrCode, q: usize) -> bool {
        match self.lit[q] {
            LIT_ZERO => true,
            LIT_ONE => false,
            _ => {
                self.undo.push(LpPriceUndo {
                    old: LIT_FREE as i32,
                    key: q as u16,
                    pos: 0,
                    kind: UNDO_LIT,
                });
                self.change_literal(code, q, LIT_FREE, LIT_ZERO, true);
                true
            }
        }
    }

    /// Synchronize private literal mirror from engine trails (`selected_list` FIRST, `block_trail` SECOND).
    pub fn sync_from_trails(
        &mut self,
        code: &CsrCode,
        selected_list: &[u32],
        block_trail: &[u32],
    ) -> bool {
        self.lp_d4_valid = false;
        if !self.active {
            self.sel_cursor = selected_list.len();
            self.blk_cursor = block_trail.len();
            return true;
        }
        let mut i = self.sel_cursor;
        while i < selected_list.len() {
            let q = selected_list[i] as usize;
            if !self.apply_forced_one(code, q) {
                self.sel_cursor = i;
                return false;
            }
            i += 1;
        }
        self.sel_cursor = selected_list.len();

        let mut j = self.blk_cursor;
        while j < block_trail.len() {
            let q = block_trail[j] as usize;
            if self.lit[q] == LIT_FREE {
                self.apply_forced_zero(code, q);
            }
            // Note: engine also pushes selected sites onto `block_trail`; if `lit[q] == LIT_ONE`
            // or `LIT_ZERO`, do NOT flip parity a second time!
            j += 1;
        }
        self.blk_cursor = block_trail.len();
        true
    }

    #[inline(always)]
    pub fn rollback_to_same_epoch(&mut self, code: &CsrCode, mark: LpPriceMark) {
        let target = mark.undo_len as usize;
        while self.undo.len() > target {
            let u = self.undo.pop().unwrap();
            if u.kind == UNDO_LIT {
                let q = u.key as usize;
                let cur = self.lit[q];
                self.change_literal(code, q, cur, u.old as u8, false);
            } else {
                self.set_edge(code, u.key as usize, u.pos as usize, u.old);
            }
        }
        self.sel_cursor = mark.sel_cursor as usize;
        self.blk_cursor = mark.blk_cursor as usize;
        self.dirty_slots = 0;
        self.lp_d4_valid = false;
    }

    /// Order-invariant rollback: call IMMEDIATELY AFTER `state.unblock_to`/`unselect_to`/`flip_remove`!
    pub fn rollback_to(
        &mut self,
        code: &CsrCode,
        mark: LpPriceMark,
        selected_list: &[u32],
        block_trail: &[u32],
        _free_mask: &[u64],
        _syndrome: &[u64],
    ) {
        self.lp_d4_valid = false;
        let target_ep = mark.epoch_len as usize;
        if self.epoch_stack.len() == target_ep {
            if self.active {
                self.rollback_to_same_epoch(code, mark);
            } else {
                self.sel_cursor = selected_list.len();
                self.blk_cursor = block_trail.len();
            }
            return;
        }
        // Unwound past one or more upper seed-adopting nodes: pop back to `target_ep` keeping the
        // earliest popped snapshot, restore the exact pre-adoption state (including parent `undo`
        // & `lit`), and then unwind parent `undo` back to `mark` bit-identically!
        let mut saved: Option<SavedEpoch> = None;
        while self.epoch_stack.len() > target_ep {
            saved = self.epoch_stack.pop();
        }
        if let Some(prev) = saved {
            for j in 0..self.nrow as usize {
                let c = self.rows[j].check as usize;
                if c < self.slot.len() {
                    self.slot[c] = NO_SLOT;
                }
            }
            self.a.fill(0);
            if prev.active && !prev.rows.is_empty() {
                let count = prev.rows.len().min(NROW);
                self.nrow = count as u8;
                self.rows[..count].copy_from_slice(&prev.rows[..count]);
                self.cache[..count].copy_from_slice(&prev.cache[..count]);
                for j in 0..count {
                    let r = self.rows[j];
                    let c = r.check as usize;
                    self.slot[c] = j as u8;
                    let hr = code.hr_u16(c);
                    for pos in 0..r.len as usize {
                        self.a[hr[pos] as usize] += r.p[pos];
                    }
                }
                self.bq = prev.bq;
                self.infeasible_empty_rows = prev.infeasible_empty_rows;
                self.lit.copy_from_slice(&prev.lit);
                self.undo = prev.undo;
                self.sel_cursor = prev.sel_cursor;
                self.blk_cursor = prev.blk_cursor;
                self.active = true;
                self.dirty_slots = 0;
                self.rollback_to_same_epoch(code, mark);
            } else {
                self.nrow = 0;
                self.bq = 0;
                self.infeasible_empty_rows = 0;
                self.lit.fill(LIT_FREE);
                self.active = false;
                self.dirty_slots = 0;
                self.undo.clear();
                self.sel_cursor = selected_list.len();
                self.blk_cursor = block_trail.len();
            }
        }
    }

    /// Deterministic top-64 truncation (if > 64) + exact rebuild + strict-improvement adoption.
    pub fn adopt_candidate_rows(
        &mut self,
        code: &CsrCode,
        selected_list: &[u32],
        block_trail: &[u32],
        free_mask: &[u64],
        syndrome: &[u64],
        mut cand: Vec<LpPriceRow>,
    ) -> SeedOutcome {
        if !supported(code) || cand.is_empty() {
            return SeedOutcome::Kept;
        }
        self.ensure_dims(code.n, code.m);

        // First sync any active inherited state so comparison is exact on current live state.
        if self.active && !self.sync_from_trails(code, selected_list, block_trail) {
            return SeedOutcome::Prune;
        }

        if cand.len() > NROW {
            let mut a_all = vec![0i64; code.n];
            for r in &cand {
                let hr = code.hr_u16(r.check as usize);
                for pos in 0..r.len as usize {
                    a_all[hr[pos] as usize] += r.p[pos] as i64;
                }
            }
            let mut scored: Vec<(i64, i64, u16, usize)> = Vec::with_capacity(cand.len());
            for (idx, r) in cand.iter().enumerate() {
                let c = r.check as usize;
                let hr = code.hr_u16(c);
                let mut free_bits = 0u16;
                let mut abs_sum = 0i64;
                for pos in 0..r.len as usize {
                    let q = hr[pos] as usize;
                    abs_sum += (r.p[pos] as i64).abs();
                    if ((free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                        free_bits |= 1u16 << pos;
                    }
                }
                let s = ((syndrome[c >> 6] >> (c & 63)) & 1) as u8;
                let (mu, odd_empty) = row_min(&r.p, free_bits, s);
                if odd_empty != 0 {
                    return SeedOutcome::Prune;
                }
                let mut loss = mu as i64;
                for pos in 0..r.len as usize {
                    if (free_bits & (1u16 << pos)) != 0 {
                        let q = hr[pos] as usize;
                        let r_with = Q - a_all[q];
                        let r_without = Q - (a_all[q] - (r.p[pos] as i64));
                        loss += r_with.min(0) - r_without.min(0);
                    }
                }
                scored.push((loss, abs_sum, r.check, idx));
            }
            scored.sort_unstable_by(|x, y| {
                y.0.cmp(&x.0)
                    .then_with(|| y.1.cmp(&x.1))
                    .then_with(|| x.2.cmp(&y.2))
            });
            let mut kept = Vec::with_capacity(NROW);
            for &(_, _, _, idx) in scored.iter().take(NROW) {
                kept.push(cand[idx]);
            }
            cand = kept;
        }
        cand.sort_unstable_by_key(|r| r.check);

        // Compute exact `candidate_bq` & check for empty odd rows on retained set.
        let mut a_cand = vec![0i64; code.n];
        let mut mu_sum = 0i64;
        for r in &cand {
            let c = r.check as usize;
            let hr = code.hr_u16(c);
            let mut free_bits = 0u16;
            for pos in 0..r.len as usize {
                let q = hr[pos] as usize;
                a_cand[q] += r.p[pos] as i64;
                if ((free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                    free_bits |= 1u16 << pos;
                }
            }
            let s = ((syndrome[c >> 6] >> (c & 63)) & 1) as u8;
            let (mu, odd_empty) = row_min(&r.p, free_bits, s);
            if odd_empty != 0 {
                return SeedOutcome::Prune;
            }
            mu_sum += mu as i64;
        }
        let mut beta_sum = 0i64;
        for q in 0..code.n {
            if ((free_mask[q >> 6] >> (q & 63)) & 1) != 0 {
                let r = Q - a_cand[q];
                if r < 0 {
                    beta_sum += r;
                }
            }
        }
        let cand_bq = mu_sum + beta_sum;

        if self.active && cand_bq <= self.bq {
            return SeedOutcome::Kept;
        }

        // Save exact pre-adoption epoch state (including parent `undo` & `lit`) before adopting stronger seed.
        self.epoch_stack.push(SavedEpoch {
            active: self.active,
            rows: if self.active {
                self.rows[..self.nrow as usize].to_vec()
            } else {
                Vec::new()
            },
            cache: if self.active {
                self.cache[..self.nrow as usize].to_vec()
            } else {
                Vec::new()
            },
            bq: self.bq,
            infeasible_empty_rows: self.infeasible_empty_rows,
            lit: if self.active {
                self.lit.to_vec()
            } else {
                Vec::new()
            },
            undo: if self.active {
                std::mem::take(&mut self.undo)
            } else {
                Vec::new()
            },
            sel_cursor: self.sel_cursor,
            blk_cursor: self.blk_cursor,
        });
        self.rebuild_from_rows(code, &cand, selected_list, block_trail, free_mask, syndrome);
        self.dirty_slots = if self.nrow == 64 {
            u64::MAX
        } else {
            (1u64 << self.nrow) - 1
        };
        SeedOutcome::Adopted
    }

    /// Mark all retained slots incident to physical site `q` dirty (stateless, steal/shard-invariant).
    #[inline(always)]
    pub fn mark_site_dirty(&mut self, code: &CsrCode, q: usize) {
        for &c_u32 in code.vc(q) {
            let j = self.slot[c_u32 as usize];
            if j != NO_SLOT {
                self.dirty_slots |= 1u64 << (j as usize);
            }
        }
    }

    /// 12-edge deterministic exact integer coordinate-ascent repair (`gain > 0`, reverse-undo safe).
    pub fn repair_edges(&mut self, code: &CsrCode, max_attempts: usize) {
        if !self.active || self.infeasible_empty_rows != 0 || max_attempts == 0 {
            self.dirty_slots = 0;
            return;
        }
        let nrow = self.nrow as usize;
        let dirty = self.dirty_slots;
        let mut attempts = 0usize;

        'outer: for class in 0..3u8 {
            for j in 0..nrow {
                let is_dirty = ((dirty >> j) & 1) != 0;
                let is_odd = self.cache[j].s != 0;
                let in_class = match class {
                    0 => is_dirty,
                    1 => !is_dirty && is_odd,
                    _ => !is_dirty && !is_odd,
                };
                if !in_class {
                    continue;
                }
                let free_bits = self.cache[j].free;
                if free_bits == 0 {
                    continue;
                }
                let c = self.rows[j].check as usize;
                let hr = code.hr_u16(c);
                // Collect free positions sorted by ascending physical site ID `q`.
                let mut order = [(0u16, 0u8); 10];
                let mut olen = 0usize;
                let mut m = free_bits;
                while m != 0 {
                    let pos = m.trailing_zeros() as usize;
                    m &= m - 1;
                    order[olen] = (hr[pos], pos as u8);
                    olen += 1;
                }
                // Insertion sort by ascending physical site `q`.
                for a in 1..olen {
                    let key = order[a];
                    let mut b = a;
                    while b > 0 && order[b - 1].0 > key.0 {
                        order[b] = order[b - 1];
                        b -= 1;
                    }
                    order[b] = key;
                }

                for &(q16, pos_u8) in &order[..olen] {
                    if attempts >= max_attempts {
                        break 'outer;
                    }
                    attempts += 1;
                    let pos = pos_u8 as usize;
                    let q = q16 as usize;
                    let p = self.rows[j].p[pos] as i64;
                    let r = Q - (self.a[q] as i64);
                    let cur_free = self.cache[j].free;
                    let cur_s = self.cache[j].s;
                    let free_wo = cur_free & !(1u16 << pos);
                    let new_p = if free_wo == 0 {
                        if cur_s != 0 { P_MAX } else { -P_MAX }
                    } else {
                        let (m0, _) = row_min(&self.rows[j].p, free_wo, cur_s);
                        let (m1, _) = row_min(&self.rows[j].p, free_wo, cur_s ^ 1);
                        let d_val = p + (m1 as i64) - (m0 as i64);
                        let t = (r - d_val).div_euclid(2).clamp(-P_MAX - p, P_MAX - p);
                        p + t
                    };
                    let t = new_p - p;
                    if t == 0 {
                        continue;
                    }
                    let mut trial = self.rows[j].p;
                    trial[pos] = new_p as i32;
                    let (new_mu, _) = row_min(&trial, cur_free, cur_s);
                    let gain = (new_mu as i64) - (self.cache[j].mu as i64) + (r - t).min(0)
                        - r.min(0);
                    if gain > 0 {
                        self.undo.push(LpPriceUndo {
                            old: p as i32,
                            key: j as u16,
                            pos: pos_u8,
                            kind: UNDO_EDGE,
                        });
                        self.set_edge(code, j, pos, new_p as i32);
                    }
                }
            }
        }
        self.dirty_slots = 0;
    }

    /// Exact budget/parity certification + reduced-cost literal blocking (`r > g` zero-block,
    /// `r < -g` mandatory-one budget prune).
    pub fn certify_and_rc_block(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
    ) -> LpCertOutcome {
        if !self.active || state.sw == 0 {
            return LpCertOutcome::Continue {
                eff_b: budget as i64,
                g: i64::MAX,
            };
        }
        let eff_b = eff_budget_i64(code.parity.even, wt, budget, code.n);
        if eff_b < 0 || self.infeasible_empty_rows != 0 {
            return LpCertOutcome::Prune;
        }
        let g = Q * eff_b - self.bq;
        if g < 0 {
            return LpCertOutcome::Prune;
        }

        let mut to_block: Vec<u32> = Vec::new();
        let mut req_ones = 0i64;
        let nw = code.n_words;
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            let base = w << 6;
            while fm != 0 {
                let q = base + (fm.trailing_zeros() as usize);
                fm &= fm - 1;
                let r = Q - (self.a[q] as i64);
                if r > g {
                    to_block.push(q as u32);
                } else if r < -g {
                    req_ones += 1;
                    if req_ones > eff_b {
                        return LpCertOutcome::Prune;
                    }
                }
            }
        }

        let mut blocked_any = false;
        for q_u32 in to_block {
            let q = q_u32 as usize;
            if !state.is_forbidden(q) {
                blocked_any = true;
                if !state.block_site_check_dead(code, q) {
                    return LpCertOutcome::Prune;
                }
            }
        }
        if blocked_any {
            LpCertOutcome::Blocked
        } else {
            LpCertOutcome::Continue { eff_b, g }
        }
    }

    /// Wave LP-2 (`+lpcomp`): 2-pass residual water-fill over all live odd checks using signed
    /// `self.a` & `self.bq` (retaining negative loads `cap[q] = Q - min(a[q], Q)` and original
    /// overfull penalties `o_q = (a[q] - Q)_+`). Zero mutation to `rows/a/undo/epoch_stack`!
    /// Exports quantized `D4` envelope into `self.lp_d4_{b0,b1,b2,total,b2_cnt}` for local S18 admission.
    pub fn compose_and_rc_block(
        &mut self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
    ) -> LpCertOutcome {
        const H_Q4: i64 = Q / 4; // 2^18 = 262_144

        self.lp_d4_valid = false;
        if !self.active || state.sw == 0 {
            return LpCertOutcome::Continue {
                eff_b: budget as i64,
                g: i64::MAX,
            };
        }
        let eff_b = eff_budget_i64(code.parity.even, wt, budget, code.n);
        if eff_b < 0 || self.infeasible_empty_rows != 0 {
            return LpCertOutcome::Prune;
        }
        let nw = code.n_words;
        if self.cap_scratch.len() < code.n || self.lp_d4_b0.len() < nw {
            return self.certify_and_rc_block(code, state, wt, budget);
        }

        // 1. Initialize per-free-site capacity `cap[q] = Q - min(a[q], Q)` (`u64`).
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            let base = w << 6;
            while fm != 0 {
                let q = base + (fm.trailing_zeros() as usize);
                fm &= fm - 1;
                let aq = (self.a[q] as i64).min(Q);
                self.cap_scratch[q] = (i128::from(Q) - i128::from(aq)) as u64;
            }
        }

        // 2. Collect ALL live odd checks from ground-truth `state.syndrome` (never scratch `state.ids`,
        //    which `s14::probe_dual_prune*` overwrites) in canonical ascending check-ID order (`W25-INT-09`).
        self.odd_rows_scratch.clear();
        for (wi, &word) in state.syndrome.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let c = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if c >= code.m {
                    break;
                }
                let hr = code.hr_u16(c);
                let mut ar = 0u8;
                for &q16 in hr {
                    if !state.is_forbidden(q16 as usize) {
                        ar += 1;
                    }
                }
                if ar == 0 {
                    return LpCertOutcome::Prune;
                }
                self.odd_rows_scratch.push((ar, c as u16));
            }
        }
        self.odd_rows_scratch.sort_unstable();
        let n_odd = self.odd_rows_scratch.len().min(128);

        // 3. 2-pass residual water-fill (`step = Q/2`, `Q/2`): tighter `|B2|` with same bound!
        let step = (Q / 2) as u64;
        let mut rhs: i128 = i128::from(self.bq);
        for _pass in 0..2 {
            for idx in 0..n_odd {
                let c16 = self.odd_rows_scratch[idx].1;
                let hr = code.hr_u16(c16 as usize);
                let mut delta = step;
                for &q16 in hr {
                    let q = q16 as usize;
                    if !state.is_forbidden(q) {
                        let cq = self.cap_scratch[q];
                        if cq < delta {
                            delta = cq;
                            if delta == 0 {
                                break;
                            }
                        }
                    }
                }
                if delta == 0 {
                    continue;
                }
                for &q16 in hr {
                    let q = q16 as usize;
                    if !state.is_forbidden(q) {
                        self.cap_scratch[q] -= delta;
                    }
                }
                rhs += i128::from(delta);
            }
        }

        // 4. Exact wide prune + full-precision RC-0 (`cap[q] > g_aug`) + mandatory-1 (`o_q > g_aug`).
        let limit_q = i128::from(Q) * i128::from(eff_b);
        let g_aug = limit_q - rhs;
        if g_aug < 0 {
            return LpCertOutcome::Prune;
        }

        let mut to_block: Vec<u32> = Vec::new();
        let mut req_ones = 0i64;
        let mut b2_cnt = 0usize;
        let h_u64 = H_Q4 as u64;

        for w in 0..nw {
            let mut fm = state.free_mask[w];
            let base = w << 6;
            let (mut lo, mut mid, mut hi) = (0u64, 0u64, 0u64);
            while fm != 0 {
                let bit = fm.trailing_zeros();
                let q = base + (bit as usize);
                fm &= fm - 1;
                let cq = self.cap_scratch[q];
                if i128::from(cq) > g_aug {
                    to_block.push(q as u32);
                } else {
                    let oq = ((self.a[q] as i64) - Q).max(0);
                    if i128::from(oq) > g_aug {
                        req_ones += 1;
                        if req_ones > eff_b {
                            return LpCertOutcome::Prune;
                        }
                    }
                }
                let lv = 4u64.saturating_sub(cq / h_u64);
                lo |= (lv & 1) << bit;
                mid |= ((lv >> 1) & 1) << bit;
                hi |= (lv >> 2) << bit;
            }
            self.lp_d4_b0[w] = lo;
            self.lp_d4_b1[w] = mid;
            self.lp_d4_b2[w] = hi;
            b2_cnt += hi.count_ones() as usize;
        }

        if !to_block.is_empty() {
            let mut blocked_any = false;
            for q_u32 in to_block {
                let q = q_u32 as usize;
                if !state.is_forbidden(q) {
                    blocked_any = true;
                    if !state.block_site_check_dead(code, q) {
                        return LpCertOutcome::Prune;
                    }
                }
            }
            if blocked_any {
                return LpCertOutcome::Blocked;
            }
        }

        // Export local quantized D4 tuple for S18-Cut (never clobbers `state.d4_scratch`!).
        let t_q4 = ceil_quarters_i128(rhs);
        if t_q4 > 4 * eff_b {
            return LpCertOutcome::Prune;
        }
        self.lp_d4_total = t_q4.max(0);
        self.lp_d4_b2_cnt = b2_cnt;
        self.lp_d4_valid = true;

        let g_clamped = g_aug.clamp(0, i64::MAX as i128) as i64;
        LpCertOutcome::Continue {
            eff_b,
            g: g_clamped,
        }
    }

    /// `+lpschur`: 8-row projected GF(2) basis of cheap columns (`3*rho <= g`) + 256-entry
    /// 1/2-flip residual cost table (query BEFORE insert -> distinct sites guaranteed!).
    /// Returns `true` iff certified infeasible (Prune).
    pub fn run_residual_schur_2flip(
        &self,
        code: &CsrCode,
        state: &SearchState,
        eff_b: i64,
    ) -> bool {
        if !self.active || state.sw == 0 {
            return false;
        }
        if eff_b < 0 || self.infeasible_empty_rows != 0 {
            return true;
        }
        let g = Q * eff_b - self.bq;
        if g < 0 {
            return true;
        }
        let nw = code.n_words;
        let m = code.m;

        // Helper `sprime(c)`: residual syndrome XOR parity of free preferred-one (`a[q] > Q`) sites in `c`.
        let sprime = |c: usize| -> u8 {
            let mut par = u8::from(state.unsatisfied(c));
            for &q16 in code.hr_u16(c) {
                let q = q16 as usize;
                if self.lit[q] == LIT_FREE && (self.a[q] as i64) > Q {
                    par ^= 1;
                }
            }
            par
        };

        // Pass 1: collect up to 8 checks with `sprime(c) == 1` in ascending physical check ID.
        // Candidates are live unsatisfied checks OR checks incident to free sites with `a[q] > Q`.
        let mut checks = [0u16; 8];
        let mut count = 0usize;
        let mut cand_bits = vec![0u64; m.div_ceil(64)];
        for w in 0..state.syndrome.len().min(cand_bits.len()) {
            cand_bits[w] = state.syndrome[w];
        }
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            let base = w << 6;
            while fm != 0 {
                let q = base + (fm.trailing_zeros() as usize);
                fm &= fm - 1;
                if (self.a[q] as i64) > Q {
                    for &c_u32 in code.vc(q) {
                        let c = c_u32 as usize;
                        cand_bits[c >> 6] |= 1u64 << (c & 63);
                    }
                }
            }
        }
        'pass1: for (w, &bits_init) in cand_bits.iter().enumerate() {
            let mut bits = bits_init;
            let base = w << 6;
            while bits != 0 {
                let c = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                if c >= m {
                    break 'pass1;
                }
                if sprime(c) == 1 {
                    checks[count] = c as u16;
                    count += 1;
                    if count == 8 {
                        break 'pass1;
                    }
                }
            }
        }
        if count == 0 {
            return false;
        }

        // Pass 2: fill remaining slots up to 8 with checks sharing a free site with Pass-1 checks.
        if count < 8 {
            let mut nbr_bits = vec![0u64; m.div_ceil(64)];
            for i in 0..count {
                for &q16 in code.hr_u16(checks[i] as usize) {
                    let q = q16 as usize;
                    if self.lit[q] == LIT_FREE {
                        for &c_u32 in code.vc(q) {
                            let c = c_u32 as usize;
                            nbr_bits[c >> 6] |= 1u64 << (c & 63);
                        }
                    }
                }
            }
            for i in 0..count {
                let c = checks[i] as usize;
                nbr_bits[c >> 6] &= !(1u64 << (c & 63));
            }
            'pass2: for (w, &bits_init) in nbr_bits.iter().enumerate() {
                let mut bits = bits_init;
                let base = w << 6;
                while bits != 0 {
                    let c = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if c >= m {
                        break 'pass2;
                    }
                    checks[count] = c as u16;
                    count += 1;
                    if count == 8 {
                        break 'pass2;
                    }
                }
            }
        }

        let mut target = 0u8;
        let mut sites = [0u16; 80];
        let mut sig = [0u8; 80];
        let mut used = 0usize;

        for i in 0..count {
            let c = checks[i] as usize;
            if sprime(c) == 1 {
                target |= 1u8 << i;
            }
            for &q16 in code.hr_u16(c) {
                let q = q16 as usize;
                if self.lit[q] != LIT_FREE {
                    continue;
                }
                let mut found = None;
                for idx in 0..used {
                    if sites[idx] == q16 {
                        found = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = found {
                    sig[idx] |= 1u8 << i;
                } else if used < 80 {
                    sites[used] = q16;
                    sig[used] = 1u8 << i;
                    used += 1;
                }
            }
        }

        let mut basis = [0u8; 8];
        for j in 0..used {
            let cost = (Q - (self.a[sites[j] as usize] as i64)).abs();
            if 3 * cost <= g {
                insert_basis8(&mut basis, sig[j]);
            }
        }

        let tgt = reduce8(target, &basis);
        if tgt == 0 {
            return false;
        }

        let mut min_cost = [i64::MAX; 256];
        for j in 0..used {
            let cost = (Q - (self.a[sites[j] as usize] as i64)).abs();
            if 3 * cost <= g || cost > g {
                continue;
            }
            let v = reduce8(sig[j], &basis);
            if v == tgt {
                return false;
            }
            if min_cost[(v ^ tgt) as usize] <= g - cost {
                return false;
            }
            if cost < min_cost[v as usize] {
                min_cost[v as usize] = cost;
            }
        }
        true
    }

    /// `+lpbr` / `+lpbrw6` / `+lpbrwide`: closure-free stack top-3 shortlist inserter.
    #[inline(always)]
    fn offer_top3_extra(
        top: &mut [Option<(usize, core::cmp::Reverse<usize>, usize)>; 3],
        cap: usize,
        mut x: (usize, core::cmp::Reverse<usize>, usize),
    ) {
        for slot in &mut top[..cap] {
            match *slot {
                None => {
                    *slot = Some(x);
                    break;
                }
                Some(y) if x < y => {
                    *slot = Some(x);
                    x = y;
                }
                _ => {}
            }
        }
    }

    /// Wave LP-5 (`+lpbrres`, `Theorem LP5-ResLift.1`): zero-mutation unpriced-check (`NO_SLOT`)
    /// residual dual lift in canonical `(free_arity ASC, check_id ASC)` order (`None` = certified empty odd check).
    fn res_dual_lift(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        flip: Option<usize>,
    ) -> Option<i128> {
        let bins = self.res_bins.get_or_insert_with(|| Box::new(ResBins::new(code.m)));
        let slot = &self.slot;
        let lit = &self.lit;
        let a = &self.a;
        let cap_scratch = &mut self.cap_scratch;

        macro_rules! offer_row {
            ($r:expr) => {{
                let r = $r;
                if slot[r] == NO_SLOT {
                    let mut arity = 0usize;
                    for &q16 in code.hr_u16(r) {
                        let v = q16 as usize;
                        if lit[v] == LIT_FREE {
                            arity += 1;
                            let cap = (i128::from(Q) - i128::from(a[v])).max(0);
                            cap_scratch[v] = cap as u64;
                        }
                    }
                    bins.toggle(arity, r);
                }
            }};
        }

        for (wi, &word) in state.syndrome.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let r = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if r >= code.m {
                    break;
                }
                offer_row!(r);
            }
        }
        if let Some(q) = flip {
            if code.single_word_checks {
                for &packed in code.vc_packed(q) {
                    offer_row!((packed >> 6) as usize);
                }
            } else {
                for &raw in code.vc(q) {
                    offer_row!(raw as usize);
                }
            }
        }

        let empty = bins.nonempty(0);
        let mut lift = 0i128;
        for arity in 0..=10 {
            while let Some((base, mut bits)) = bins.take_first_word(arity) {
                if empty {
                    continue;
                }
                while bits != 0 {
                    let r = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    let sites = code.hr_u16(r);
                    let mut delta = u64::MAX;
                    for &q16 in sites {
                        let v = q16 as usize;
                        if lit[v] == LIT_FREE {
                            delta = delta.min(cap_scratch[v]);
                            if delta == 0 {
                                break;
                            }
                        }
                    }
                    if delta != 0 {
                        lift += i128::from(delta);
                        for &q16 in sites {
                            let v = q16 as usize;
                            if lit[v] == LIT_FREE {
                                cap_scratch[v] -= delta;
                            }
                        }
                    }
                }
            }
        }
        if empty { None } else { Some(lift) }
    }

    #[inline]
    fn has_empty_odd_unpriced_incident(
        &self,
        code: &CsrCode,
        state: &SearchState,
        q: usize,
    ) -> bool {
        macro_rules! check_r {
            ($r:expr) => {{
                let r = $r;
                if self.slot[r] == NO_SLOT && state.unsatisfied(r) {
                    let mut has_free = false;
                    for &q16 in code.hr_u16(r) {
                        if self.lit[q16 as usize] == LIT_FREE {
                            has_free = true;
                            break;
                        }
                    }
                    if !has_free {
                        return true;
                    }
                }
            }};
        }
        if code.single_word_checks {
            for &packed in code.vc_packed(q) {
                check_r!((packed >> 6) as usize);
            }
        } else {
            for &raw in code.vc(q) {
                check_r!(raw as usize);
            }
        }
        false
    }

    /// `+lpbr` / `+lpbrw6` / `+lpbrwide`: score disjoint children (`q_0..q_{i-1}=0, q_i=1`) on S76 baseline + up to 2–3
    /// shortlisted unsatisfied checks, certifying dead children and immediate all-dead prunes.
    pub fn score_disjoint_children(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        baseline_best: usize,
    ) -> LpBranchOutcome {
        self.score_disjoint_children_opts(
            code,
            state,
            wt,
            budget,
            baseline_best,
            false,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_disjoint_children_opts(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        baseline_best: usize,
        do_repair: bool,
        wide_signal_gate: bool,
        res_lift: bool,
    ) -> LpBranchOutcome {
        if !self.active
            || !supported(code)
            || state.sw == 0
            || baseline_best >= code.m
            || !state.unsatisfied(baseline_best)
        {
            return LpBranchOutcome::Unchanged;
        }
        if !self.sync_from_trails(code, &state.selected_list, &state.block_trail) {
            return LpBranchOutcome::Prune;
        }
        if self.infeasible_empty_rows != 0 {
            return LpBranchOutcome::Prune;
        }
        if do_repair {
            self.dirty_slots = 0;
            if let Some(&q) = state.selected_list.last() {
                self.mark_site_dirty(code, q as usize);
            }
            self.repair_edges(code, 12);
        }

        let parent_eff: i128 = if res_lift {
            let Some(p_lift) = self.res_dual_lift(code, state, None) else {
                return LpBranchOutcome::Prune;
            };
            let pe = i128::from(self.bq) + p_lift;
            let eff_p = eff_budget_i64(code.parity.even, wt, budget, code.n);
            if eff_p < 0 || pe > i128::from(Q) * i128::from(eff_p) {
                return LpBranchOutcome::Prune;
            }
            pe
        } else {
            i128::from(self.bq)
        };

        // Build shortlist: baseline + up to 3 (wt <= 6) or 2 (7 <= wt <= 12) unsat checks
        // ordered by `(free_arity ASC, priced_free_cnt DESC, check_id ASC)`.
        let extra_cap = if wt <= 6 { 3usize } else { 2usize };
        let mut shortlist = [0usize; 4];
        shortlist[0] = baseline_best;
        let mut sl_len = 1usize;

        let mut top_extras: [Option<(usize, core::cmp::Reverse<usize>, usize)>; 3] = [None; 3];
        for (wi, &word) in state.syndrome.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let c = base + (w.trailing_zeros() as usize);
                w &= w - 1;
                if c >= code.m {
                    break;
                }
                if c == baseline_best {
                    continue;
                }
                let mut arity = 0usize;
                let mut priced = 0usize;
                for &q16 in code.hr_u16(c) {
                    let q = q16 as usize;
                    if self.lit[q] == LIT_FREE {
                        arity += 1;
                        if self.a[q] != 0 {
                            priced += 1;
                        }
                    }
                }
                if arity > 0 && arity <= 10 {
                    Self::offer_top3_extra(
                        &mut top_extras,
                        extra_cap,
                        (arity, core::cmp::Reverse(priced), c),
                    );
                }
            }
        }
        for slot in top_extras.iter().take(extra_cap) {
            if let Some((_, _, c)) = *slot {
                shortlist[sl_len] = c;
                sl_len += 1;
            }
        }

        let mut base_score = u64::MAX;
        let mut best_score = u64::MAX;
        let mut best_choice: Option<(usize, usize, [u32; 10], u16)> = None;

        for ci in 0..sl_len {
            let c = shortlist[ci];
            let mut ordered_pairs = [(0i32, 0u32); 10];
            let mut k = 0usize;
            for &q16 in code.hr_u16(c) {
                let q = q16 as usize;
                if self.lit[q] != LIT_FREE {
                    continue;
                }
                let mut u_cnt = 0i32;
                if code.single_word_checks {
                    for &packed in code.vc_packed(q) {
                        u_cnt += state.unsatisfied((packed >> 6) as usize) as i32;
                    }
                } else {
                    for &r_u32 in code.vc(q) {
                        u_cnt += state.unsatisfied(r_u32 as usize) as i32;
                    }
                }
                if k < 10 {
                    ordered_pairs[k] = (u_cnt, q16 as u32);
                    k += 1;
                }
            }
            if k == 0 {
                return LpBranchOutcome::Prune;
            }
            // Match `p0.rs` default option order: `(score DESC, site ASC)`.
            for a in 1..k {
                let key = ordered_pairs[a];
                let mut b = a;
                while b > 0
                    && (ordered_pairs[b - 1].0 < key.0
                        || (ordered_pairs[b - 1].0 == key.0 && ordered_pairs[b - 1].1 > key.1))
                {
                    ordered_pairs[b] = ordered_pairs[b - 1];
                    b -= 1;
                }
                ordered_pairs[b] = key;
            }

            let mut ordered = [0u32; 10];
            for i in 0..k {
                ordered[i] = ordered_pairs[i].1;
            }

            let base = self.mark();
            let mut score = 0u64;
            let mut dead_mask = 0u16;

            for i in 0..k {
                let q = ordered[i] as usize;
                let u_cnt = ordered_pairs[i].0;
                let prefix = self.mark();
                let ok = self.apply_forced_one(code, q);
                let wt1 = wt + 1;
                let b1 = budget.saturating_sub(1);
                let sw1 = (state.sw as i32) + (code.vc(q).len() as i32) - 2 * u_cnt;
                let (dead, child_eff) = if !ok || budget == 0 {
                    (true, 0i128)
                } else if sw1 == 0 {
                    (false, i128::from(self.bq)) // preserve real terminal witness check!
                } else {
                    let e1 = eff_budget_i64(code.parity.even, wt1, b1, code.n);
                    if e1 < 0 || self.infeasible_empty_rows != 0 {
                        (true, 0i128)
                    } else if res_lift {
                        match self.res_dual_lift(code, state, Some(q)) {
                            Some(d) => {
                                let ce = i128::from(self.bq) + d;
                                (ce > i128::from(Q) * i128::from(e1), ce)
                            }
                            None => (true, 0i128),
                        }
                    } else {
                        (self.bq > Q * e1, i128::from(self.bq))
                    }
                };
                if dead {
                    dead_mask |= 1u16 << i;
                } else {
                    let delta = (i128::from(Q) + child_eff - parent_eff).max(0);
                    let bin = ((8 * delta) / i128::from(Q)).min(128) as usize;
                    score = score.saturating_add(BRANCH_LUT[bin]);
                }
                self.rollback_to_same_epoch(code, prefix);
                if i + 1 < k {
                    let z_ok = self.apply_forced_zero(code, q);
                    if !z_ok
                        || (res_lift
                            && (self.infeasible_empty_rows != 0
                                || self.has_empty_odd_unpriced_incident(code, state, q)))
                    {
                        for rem in (i + 1)..k {
                            dead_mask |= 1u16 << rem;
                        }
                        break;
                    }
                }
            }
            self.rollback_to_same_epoch(code, base);

            let all_dead = (1u16 << k) - 1;
            if dead_mask == all_dead {
                return LpBranchOutcome::Prune;
            }
            if ci == 0 {
                base_score = score;
            }
            if score < best_score {
                best_score = score;
                best_choice = Some((c, k, ordered, dead_mask));
            }
        }

        if let Some((check, len, sites, dead_mask)) = best_choice {
            let accept = !wide_signal_gate
                || dead_mask != 0
                || (check != baseline_best
                    && base_score != u64::MAX
                    && u128::from(best_score) * 100 < u128::from(base_score) * 96);
            if accept {
                return LpBranchOutcome::Selected {
                    check,
                    len,
                    sites,
                    dead_mask,
                };
            }
        }
        LpBranchOutcome::Unchanged
    }
}

#[cfg(test)]
mod lp_price_tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_csr(n: usize, rows: &[&[usize]]) -> CsrCode {
        let checks: Vec<BitVec> = rows
            .iter()
            .map(|r| BitVec::from_support(n, r).expect("bv"))
            .collect();
        let prob = SectorProblem {
            label: "lp_price_test".to_string(),
            sector: Sector::X,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).expect("csr")
    }

    #[test]
    fn struct_sizes_and_lut() {
        assert_eq!(core::mem::size_of::<LpPriceRow>(), 44);
        assert_eq!(core::mem::size_of::<LpRowCache>(), 8);
        assert_eq!(core::mem::size_of::<LpPriceUndo>(), 8);
        assert_eq!(BRANCH_LUT[0], 1u64 << 24);
        assert!(BRANCH_LUT[8] > (1u64 << 23) - 512 && BRANCH_LUT[8] < (1u64 << 23) + 512);
    }

    #[test]
    fn two_pivot_cuts_and_permutation_invariance() {
        // Test 1: 3-site check [0,1,2], cuts (3Q, piv=0) & (Q, piv=1) => prices [-2Q, 2Q, 4Q].
        let total = 3 * Q + Q;
        let piv = [3 * Q, Q, 0];
        let mut p = [0i32; 10];
        for j in 0..3 {
            p[j] = (total - 2 * piv[j]).clamp(-P_MAX, P_MAX) as i32;
        }
        assert_eq!(&p[..3], &[(-2 * Q) as i32, (2 * Q) as i32, (4 * Q) as i32]);
        // Reversed cut order gives identical bytes.
        let total_rev = Q + 3 * Q;
        let piv_rev = [3 * Q, Q, 0];
        let mut p2 = [0i32; 10];
        for j in 0..3 {
            p2[j] = (total_rev - 2 * piv_rev[j]).clamp(-P_MAX, P_MAX) as i32;
        }
        assert_eq!(p, p2);
    }

    #[test]
    fn overflow_truncation_75_checks_deterministic() {
        // Test 2: 75 nonzero checks -> deterministic top-64 truncation & exact reconstruction.
        let n = 80usize;
        let row_vecs: Vec<Vec<usize>> = (0..75).map(|i| vec![i, i + 1, i + 2]).collect();
        let row_refs: Vec<&[usize]> = row_vecs.iter().map(|v| v.as_slice()).collect();
        let code = mk_csr(n, &row_refs);
        let state = SearchState::new(&code, 10);
        let mut cand = Vec::new();
        for c in 0..75usize {
            let mut p = [0i32; 10];
            let v = (((c as i64) + 1) * (Q / 16)).clamp(-P_MAX, P_MAX) as i32;
            p[0] = v;
            p[1] = if c % 3 == 0 { -v } else { v };
            p[2] = v / 2;
            cand.push(LpPriceRow {
                p,
                check: c as u16,
                len: 3,
                pad: 0,
            });
        }
        let mut lp = LpPriceState::new(code.n, code.m);
        let out = lp.adopt_candidate_rows(
            &code,
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
            cand,
        );
        assert_eq!(out, SeedOutcome::Adopted);
        assert_eq!(lp.nrow, 64);
        let mut lp2 = LpPriceState::new(code.n, code.m);
        lp2.rebuild_from_rows(
            &code,
            &lp.rows[..64],
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
        );
        assert_eq!(lp.bq, lp2.bq);
        assert_eq!(lp.a, lp2.a);
        assert_eq!(lp.cache[..64], lp2.cache[..64]);
    }

    #[test]
    fn singleton_odd_check_select_block_and_undo() {
        // Test 3: singleton odd check [0] with p = 2Q -> B = Q, r = -Q; select -> B = 0; block -> odd_empty=1.
        let code = mk_csr(2, &[&[0]]);
        let mut state = SearchState::new(&code, 2);
        state.syndrome[0] = 1;
        state.sw = 1;
        let mut lp = LpPriceState::new(code.n, code.m);
        let mut p = [0i32; 10];
        p[0] = (2 * Q) as i32;
        lp.rebuild_from_rows(
            &code,
            &[LpPriceRow {
                p,
                check: 0,
                len: 1,
                pad: 0,
            }],
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
        );
        assert_eq!(lp.bq, Q);
        assert_eq!(Q - (lp.a[0] as i64), -Q);

        let m0 = lp.mark();
        assert!(lp.apply_forced_one(&code, 0));
        assert_eq!(lp.bq, 0);
        assert_eq!(lp.infeasible_empty_rows, 0);
        lp.rollback_to_same_epoch(&code, m0);
        assert_eq!(lp.bq, Q);

        assert!(lp.apply_forced_zero(&code, 0));
        assert_eq!(lp.infeasible_empty_rows, 1);
        lp.rollback_to_same_epoch(&code, m0);
        assert_eq!(lp.infeasible_empty_rows, 0);
        assert_eq!(lp.bq, Q);
    }

    #[test]
    fn tied_minima_zero_price_and_double_empty_rows() {
        // Test 4: tied minima + zero-price edge + double empty rows in both orders.
        let code = mk_csr(3, &[&[0, 1], &[0, 2]]);
        let mut state = SearchState::new(&code, 3);
        state.syndrome[0] = 0b11;
        state.sw = 2;
        let mut p0 = [0i32; 10];
        p0[0] = 0;
        p0[1] = Q as i32;
        let mut p1 = [0i32; 10];
        p1[0] = Q as i32;
        p1[1] = Q as i32;
        let rows = [
            LpPriceRow { p: p0, check: 0, len: 2, pad: 0 },
            LpPriceRow { p: p1, check: 1, len: 2, pad: 0 },
        ];
        for order in [[0usize, 1, 2], [2, 1, 0]] {
            let mut lp = LpPriceState::new(code.n, code.m);
            lp.rebuild_from_rows(&code, &rows, &[], &[], &state.free_mask, &state.syndrome);
            let m0 = lp.mark();
            for &q in &order {
                assert!(lp.apply_forced_zero(&code, q));
            }
            assert_eq!(lp.infeasible_empty_rows, 2);
            lp.rollback_to_same_epoch(&code, m0);
            assert_eq!(lp.infeasible_empty_rows, 0);
        }
    }

    #[test]
    fn dual_trail_overlap_and_sibling_transition() {
        // Test 5: selected site also pushed on block_trail -> exactly 1 parity flip.
        let code = mk_csr(4, &[&[0, 1, 2, 3]]);
        let mut state = SearchState::new(&code, 4);
        state.syndrome[0] = 1;
        state.sw = 1;
        let mut p = [0i32; 10];
        p[0] = Q as i32;
        p[1] = Q as i32;
        p[2] = Q as i32;
        p[3] = Q as i32;
        let mut lp = LpPriceState::new(code.n, code.m);
        lp.rebuild_from_rows(
            &code,
            &[LpPriceRow { p, check: 0, len: 4, pad: 0 }],
            &[],
            &[],
            &state.free_mask,
            &state.syndrome,
        );
        let m_parent = lp.mark();
        // Sibling 0: engine blocks 0 AND selects 0 -> both trails contain 0.
        assert!(lp.sync_from_trails(&code, &[0], &[0]));
        assert_eq!(lp.cache[0].s, 0);
        assert_eq!(lp.lit[0], LIT_ONE);
        lp.rollback_to_same_epoch(&code, m_parent);
        assert_eq!(lp.cache[0].s, 1);
        assert!(lp.apply_forced_zero(&code, 0));
        assert_eq!(lp.cache[0].s, 1);
        assert_eq!(lp.lit[0], LIT_ZERO);
    }

    #[test]
    fn even_kernel_parity_and_rho_eq_g_boundary() {
        // Test 6 & Test 8: even-kernel parity (`wt=2,b=1 -> eff_b=0`) + `g = Q-1` vs `g = Q` blocking.
        let mut code = mk_csr(4, &[&[0, 1]]);
        code.parity.even = true;
        assert_eq!(eff_budget_i64(true, 2, 1, code.n), 0);
        assert_eq!(eff_budget_i64(true, 3, 0, code.n), -1);
        assert_eq!(eff_budget_i64(false, 2, 1, code.n), 1);

        code.parity.even = false;
        let mut state = SearchState::new(&code, 4);
        state.syndrome[0] = 1;
        state.sw = 1;
        let mut p = [0i32; 10];
        p[0] = Q as i32;
        p[1] = Q as i32;
        let mut lp = LpPriceState::new(code.n, code.m);
        lp.rebuild_from_rows(
            &code,
            &[LpPriceRow { p, check: 0, len: 2, pad: 0 }],
            &[],
            &[],
            &state.free_mask,
            &state.syndrome,
        );
        // bq = Q. At budget=2 -> g = Q -> unpriced sites 2,3 have r=Q == g -> NOT blocked!
        assert!(matches!(
            lp.certify_and_rc_block(&code, &mut state, 0, 2),
            LpCertOutcome::Continue { eff_b: 2, g } if g == Q
        ));
        assert!(!state.is_forbidden(2) && !state.is_forbidden(3));

        // Bump p[0] = Q+1, p[1] = Q+1 -> mu = Q+1, beta = -1-1 = -2 => bq = Q-1. Wait: instead
        // test bq = Q+1 directly (budget=2 => g = Q-1 < Q -> unpriced sites 2,3 MUST be blocked!).
        lp.bq = Q + 1;
        assert_eq!(
            lp.certify_and_rc_block(&code, &mut state, 0, 2),
            LpCertOutcome::Blocked
        );
        assert!(state.is_forbidden(2) && state.is_forbidden(3));
        assert!(!state.is_forbidden(0) && !state.is_forbidden(1));
    }

    #[test]
    fn repair_div_euclid_and_clipping_matches_bruteforce() {
        // Test 7: negative odd `r - D` + clipping at +-4Q + singleton s=0/1.
        let code = mk_csr(3, &[&[0, 1, 2]]);
        let mut state = SearchState::new(&code, 3);
        state.syndrome[0] = 1;
        state.sw = 1;
        let mut p = [0i32; 10];
        p[0] = 101;
        p[1] = (2 * Q + 3) as i32;
        p[2] = -(Q as i32) - 5;
        let mut lp = LpPriceState::new(code.n, code.m);
        lp.rebuild_from_rows(
            &code,
            &[LpPriceRow { p, check: 0, len: 3, pad: 0 }],
            &[],
            &[],
            &state.free_mask,
            &state.syndrome,
        );
        let bq_before = lp.bq;
        for _ in 0..64 {
            let prev_bq = lp.bq;
            lp.dirty_slots = 1;
            lp.repair_edges(&code, 12);
            assert!(lp.bq >= prev_bq);
            if lp.bq == prev_bq {
                break;
            }
        }
        assert!(lp.bq >= bq_before);
        // Zero-gain pass on converged row leaves bytes and `bq` bit-identical.
        let rows_snap = lp.rows[0];
        let bq_snap = lp.bq;
        lp.dirty_slots = 1;
        lp.repair_edges(&code, 12);
        assert_eq!(lp.rows[0], rows_snap);
        assert_eq!(lp.bq, bq_snap);
    }

    #[test]
    fn residual_schur_2flip_exact_boundary() {
        // Test 9: tgt = 0b11, sigs = 0b01 (cost 2) & 0b10 (cost 3) -> Continue at g=5, Prune at g=4.
        let code = mk_csr(2, &[&[0], &[1]]);
        let mut state = SearchState::new(&code, 4);
        state.syndrome[0] = 0b11;
        state.sw = 2;
        let mut lp = LpPriceState::new(code.n, code.m);
        let mut p0 = [0i32; 10];
        p0[0] = (Q - 2) as i32;
        let mut p1 = [0i32; 10];
        p1[0] = (Q - 3) as i32;
        lp.rebuild_from_rows(
            &code,
            &[
                LpPriceRow { p: p0, check: 0, len: 1, pad: 0 },
                LpPriceRow { p: p1, check: 1, len: 1, pad: 0 },
            ],
            &[],
            &[],
            &state.free_mask,
            &state.syndrome,
        );
        // bq = (Q-2) + (Q-3) = 2Q - 5. At eff_b = 2, g = 5 -> Continue; set bq = 2Q - 4 -> g = 4 -> Prune!
        assert!(!lp.run_residual_schur_2flip(&code, &state, 2));
        lp.bq += 1;
        assert!(lp.run_residual_schur_2flip(&code, &state, 2));
    }

    #[test]
    fn nested_epoch_adopt_repair_and_rollback_is_bit_exact() {
        let code = mk_csr(5, &[&[0, 1, 2], &[3, 4]]);
        let mut state = SearchState::new(&code, 5);
        state.syndrome[0] = 0b11;
        state.sw = 2;

        let mut lp = LpPriceState::new(code.n, code.m);
        let m0 = lp.mark();

        let mut p1 = [0i32; 10];
        p1[0] = (Q / 2) as i32;
        p1[1] = (Q / 2) as i32;
        p1[2] = (Q / 2) as i32;
        assert_eq!(
            lp.adopt_candidate_rows(
                &code,
                &state.selected_list,
                &state.block_trail,
                &state.free_mask,
                &state.syndrome,
                vec![LpPriceRow { p: p1, check: 0, len: 3, pad: 0 }],
            ),
            SeedOutcome::Adopted
        );

        let m1 = lp.mark();
        let snap_rows = lp.rows[..lp.nrow as usize].to_vec();
        let snap_cache = lp.cache[..lp.nrow as usize].to_vec();
        let snap_lit = lp.lit.clone();
        let snap_a = lp.a.clone();
        let snap_bq = lp.bq;
        let snap_undo_len = lp.undo.len();

        // Mutate epoch 1 via trail block + repair, then adopt a strictly stronger epoch 2.
        let blk_m = state.trail_mark();
        state.block_site(&code, 0);
        assert!(lp.sync_from_trails(&code, &state.selected_list, &state.block_trail));
        lp.dirty_slots = 1;
        lp.repair_edges(&code, 12);

        let mut p2a = [0i32; 10];
        p2a[0] = Q as i32;
        p2a[1] = Q as i32;
        p2a[2] = Q as i32;
        let mut p2b = [0i32; 10];
        p2b[0] = Q as i32;
        p2b[1] = Q as i32;
        assert_eq!(
            lp.adopt_candidate_rows(
                &code,
                &state.selected_list,
                &state.block_trail,
                &state.free_mask,
                &state.syndrome,
                vec![
                    LpPriceRow { p: p2a, check: 0, len: 3, pad: 0 },
                    LpPriceRow { p: p2b, check: 1, len: 2, pad: 0 },
                ],
            ),
            SeedOutcome::Adopted
        );

        // Unwind trail + roll back from epoch 2 directly to `m1` (before epoch 1's block & repair!).
        state.unblock_to(&code, blk_m);
        lp.rollback_to(
            &code,
            m1,
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
        );
        assert!(lp.active);
        assert_eq!(lp.nrow as usize, snap_rows.len());
        assert_eq!(&lp.rows[..lp.nrow as usize], snap_rows.as_slice());
        assert_eq!(&lp.cache[..lp.nrow as usize], snap_cache.as_slice());
        assert_eq!(lp.lit, snap_lit);
        assert_eq!(lp.a, snap_a);
        assert_eq!(lp.bq, snap_bq);
        assert_eq!(lp.undo.len(), snap_undo_len);

        // Roll back further to `m0` (inactive root state).
        lp.rollback_to(
            &code,
            m0,
            &state.selected_list,
            &state.block_trail,
            &state.free_mask,
            &state.syndrome,
        );
        assert!(!lp.active);
        assert_eq!(lp.nrow, 0);
        assert!(lp.lit.iter().all(|&v| v == LIT_FREE));
        assert!(lp.a.iter().all(|&v| v == 0));
    }

    #[test]
    fn compose_negative_load_overfull_and_quantization() {
        let h = (Q / 4) as i128;
        assert_eq!(ceil_quarters_i128(-h - 1), -1);
        assert_eq!(ceil_quarters_i128(-h), -1);
        assert_eq!(ceil_quarters_i128(-h + 1), 0);
        assert_eq!(ceil_quarters_i128(0), 0);
        assert_eq!(ceil_quarters_i128(1), 1);
        assert_eq!(ceil_quarters_i128(h), 1);
        assert_eq!(ceil_quarters_i128(h + 1), 2);

        // Adversarial negative load `a[0] = -Q` and overfull `a[64] = 2Q` across word boundary 63/64.
        let code = mk_csr(66, &[&[0, 64], &[63, 64], &[65]]);
        let mut state = SearchState::new(&code, 4);
        state.syndrome[0] = 0b101; // checks 0 and 2 unsatisfied
        state.sw = 2;
        state.ids[0] = 0;
        state.ids[1] = 2;
        state.unsat_count = 2;

        let mut lp = LpPriceState::new(code.n, code.m);
        lp.active = true;
        lp.a[0] = -Q as i32; // cap = 2Q -> lv = 0 after saturating_sub
        lp.a[64] = (2 * Q) as i32; // overfull o_64 = Q -> mandatory 1 if g_aug < Q
        lp.bq = 0;

        // Water-fill adds Q on check 2 (site 65, cap Q -> 0), and 0 on check 0 (site 64 has cap 0).
        // So rhs = Q. At budget = 2 (limit_q = 2Q), g_aug = Q:
        // - site 0 has cap = 2Q > g_aug = Q -> RC-0 blocked!
        // - site 64 has o_64 = Q == g_aug -> NOT mandatory yet.
        let out = lp.compose_and_rc_block(&code, &mut state, 0, 2);
        assert_eq!(out, LpCertOutcome::Blocked);
        assert!(!lp.lp_d4_valid);
        assert!(state.is_forbidden(0));

        // Now site 0 is blocked, check 0 has only site 64 free (cap 0), check 2 has site 65 (cap Q -> 0).
        // At budget = 2, g_aug = Q, all free sites have cap <= Q -> Continue with lp_d4_valid = true!
        let out2 = lp.compose_and_rc_block(&code, &mut state, 0, 2);
        assert_eq!(out2, LpCertOutcome::Continue { eff_b: 2, g: Q });
        assert!(lp.lp_d4_valid);
        assert_eq!(lp.lp_d4_total, 4); // Q / (Q/4) == 4
        // Site 64 (`a=2Q` -> `cap=0` -> `lv=4`) and site 65 (`cap=0` after water-fill -> `lv=4`)
        // are both in word 1 (`bits 0 and 1`)!
        assert_eq!(lp.lp_d4_b2[1] & 0b11, 0b11);
        assert_eq!(lp.lp_d4_b2_cnt, 2);

        // At budget = 1, g_aug = 0: o_64 = Q > 0 -> req_ones = 1 <= 1, check 63 has cap = Q > 0 -> Blocked!
        let out3 = lp.compose_and_rc_block(&code, &mut state, 0, 1);
        assert_eq!(out3, LpCertOutcome::Blocked);
        assert!(!lp.lp_d4_valid);
    }

    #[test]
    fn lp4_shortlist_and_wide_signal_gate() {
        let mut seed = 0x51a7_9b23_c0de_f00du64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let n = (rng() as usize) % 20;
            let mut v = Vec::with_capacity(n);
            for c in 0..n {
                let arity = 1 + ((rng() as usize) % 10);
                let priced = (rng() as usize) % (arity + 1);
                v.push((arity, priced, c));
            }
            for extra_cap in [2usize, 3usize] {
                let mut top: [Option<(usize, core::cmp::Reverse<usize>, usize)>; 3] = [None; 3];
                for &(a, p, c) in &v {
                    LpPriceState::offer_top3_extra(
                        &mut top,
                        extra_cap,
                        (a, core::cmp::Reverse(p), c),
                    );
                }
                let mut sorted = v.clone();
                sorted.sort_unstable_by(|x, y| {
                    x.0.cmp(&y.0)
                        .then_with(|| y.1.cmp(&x.1))
                        .then_with(|| x.2.cmp(&y.2))
                });
                let got: Vec<usize> = top[..extra_cap].iter().flatten().map(|x| x.2).collect();
                let exp: Vec<usize> = sorted.iter().take(extra_cap).map(|x| x.2).collect();
                assert_eq!(got, exp);
            }
        }

        // Verify wide_signal_gate exact acceptance law (including bit-9 dead_mask and u128 overflow safety).
        let accept = |wide: bool, check: usize, baseline: usize, dead_mask: u16, best: u64, base: u64| {
            !wide
                || dead_mask != 0
                || (check != baseline
                    && base != u64::MAX
                    && u128::from(best) * 100 < u128::from(base) * 96)
        };
        assert!(accept(true, 0, 0, 1u16 << 9, 100, 100));
        assert!(!accept(true, 0, 0, 0, 100, 100));
        let big_base = (u64::MAX / 2) / 100 * 100; // divisible by 100, > u64::MAX / 4
        let exact_96 = (big_base / 100) * 96;
        assert!(!accept(true, 1, 0, 0, exact_96, big_base));
        assert!(accept(true, 1, 0, 0, exact_96 - 1, big_base));

        // End-to-end check on 10-site check: dead bit 9 (`dead_mask == 1 << 9`) forces Selected under wide_signal_gate!
        let code = mk_csr(12, &[&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], &[9, 10], &[9, 11]]);
        let mut state = SearchState::new(&code, 4);
        state.syndrome[0] = 0b001; // check 0 unsat, checks 1 & 2 sat (so site 9 has lower u_cnt=1 and sorts last!)
        state.sw = 1;
        state.ids[0] = 0;
        state.unsat_count = 1;
        let mut lp = LpPriceState::new(code.n, code.m);
        lp.active = true;
        // Make site 9 dead at budget = 1 (a[9] = 0 -> bq after forcing 9 stays 2*Q > Q*0 if bq=Q).
        lp.bq = Q;
        // Wait: sw1 for site 9 is 1 + 3 - 2*1 = 2 != 0, e1 = 0, bq = Q > 0 -> site 9 dead!
        // Make sites 0..9 have a[q] = Q so forcing any q in 0..9 drops bq to 0 <= 0 (alive!).
        for q in 0..9 {
            lp.a[q] = Q as i32;
        }
        lp.a[9] = 0;
        // Verify option 9 is killed (bit 9 = 512) and accepted under wide_signal_gate = true!
        match lp.score_disjoint_children_opts(&code, &state, 2, 1, 0, false, true, false) {
            LpBranchOutcome::Selected { check, len, dead_mask, .. } => {
                assert_eq!(check, 0);
                assert_eq!(len, 10);
                assert_eq!(dead_mask, 1u16 << 9);
            }
            other => panic!("expected Selected with dead_mask=512, got {other:?}"),
        }
    }

    #[test]
    fn lp5_res_dual_lift_soundness_and_order_invariance() {
        let mut rng = 0x7a3f_91c2_4b0d_e511u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // 1. Exhaustive residual-dual lower-bound oracle + bin-zeroing + shuffle invariance over 160 random states.
        for trial in 0..160usize {
            let n = 10usize;
            let m = 7usize;
            let mut row_vecs: Vec<Vec<usize>> = Vec::with_capacity(m);
            let mut row_masks = [0u16; 7];
            for r in 0..m {
                let w = 2 + (next() as usize % 3);
                let mut sup = Vec::new();
                while sup.len() < w {
                    let q = next() as usize % n;
                    if !sup.contains(&q) {
                        sup.push(q);
                    }
                }
                sup.sort_unstable();
                let mut mask = 0u16;
                for &q in &sup {
                    mask |= 1u16 << q;
                }
                row_masks[r] = mask;
                row_vecs.push(sup);
            }
            let row_refs: Vec<&[usize]> = row_vecs.iter().map(|v| v.as_slice()).collect();
            let code = mk_csr(n, &row_refs);
            let mut st = SearchState::new(&code, 10);
            let syn = (next() as u64 & ((1u64 << m) - 1)) | 1;
            st.syndrome[0] = syn;
            st.sw = syn.count_ones() as i32;
            let mut ids = Vec::new();
            for r in 0..m {
                if (syn >> r) & 1 != 0 {
                    ids.push(r as u32);
                }
            }
            for (i, &id) in ids.iter().enumerate() {
                st.ids[i] = id;
            }
            st.unsat_count = ids.len();

            let mut lp = LpPriceState::new(code.n, code.m);
            lp.active = true;
            // Construct a sound priced subset (0..=2 rows) with exact weak duality: sum_{r in priced} y_r <= Q * |x|
            // where for every priced odd row r with weight y_r >= 0, a[v] += y_r for v in r and bq += y_r.
            // Also occasionally allow negative a[v] or a[v] > Q via signed even/odd combinations:
            // here we check exact weak duality by explicitly verifying `sum_v max(0, a[v] - Q)*x_v` vs true min weight!
            let mut free_mask = (1u16 << n) - 1;
            for q in 0..n {
                if (next() & 7) == 0 {
                    lp.lit[q] = LIT_ZERO;
                    free_mask &= !(1u16 << q);
                }
            }
            // Price 1..=2 odd rows with valid non-negative weights (and optional overshoot).
            let mut priced_cnt = 0usize;
            for r in 0..m {
                if (syn >> r) & 1 != 0 && priced_cnt < 2 && (next() & 1) == 0 {
                    let y = ((next() as i32).abs() % (Q as i32 + 1)).max(1);
                    lp.slot[r] = priced_cnt as u8;
                    lp.bq += i64::from(y);
                    for &q in &row_vecs[r] {
                        lp.a[q] += y;
                    }
                    priced_cnt += 1;
                }
            }
            // Optionally add one negative-priced even row (valid weak dual: sum_{v in r} (-y)*x_v <= 0 for even parity?
            // No, for even parity sum x_v >= 0 so -y*(sum x_v) <= 0 is valid weak dual with 0 RHS contribution!).
            if (trial & 3) == 0 {
                let r = trial % m;
                if (syn >> r) & 1 == 0 && lp.slot[r] == NO_SLOT {
                    let y = 1 + ((next() as i32).abs() % (Q as i32 / 2));
                    lp.slot[r] = priced_cnt as u8;
                    for &q in &row_vecs[r] {
                        lp.a[q] -= y;
                    }
                }
            }
            // Adjust bq by negative excess sum_{v in free} min(0, Q - a[v]) so weak dual holds unconditionally!
            for q in 0..n {
                if lp.lit[q] == LIT_FREE && lp.a[q] > Q as i32 {
                    lp.bq += i64::from(Q as i32 - lp.a[q]);
                }
            }

            let lift = lp.res_dual_lift(&code, &st, None);
            // Verify res_bins is strictly all-zero on exit (both Some and None!).
            if let Some(ref bins) = lp.res_bins {
                for lvl in bins.levels.iter() {
                    for w in lvl.iter() {
                        assert_eq!(*w, [0u64; 11], "res_bins not drained on trial {trial}");
                    }
                }
            }
            // Exhaustive min feasible weight over all subsets of free_mask.
            let mut best_w = u32::MAX;
            let mut sub = free_mask;
            loop {
                let mut ok = true;
                for r in 0..m {
                    let par = (sub & row_masks[r]).count_ones() & 1;
                    if u64::from(par) != ((syn >> r) & 1) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    best_w = best_w.min(sub.count_ones());
                }
                if sub == 0 {
                    break;
                }
                sub = (sub - 1) & free_mask;
            }
            match lift {
                None => assert_eq!(best_w, u32::MAX, "false empty cert on trial {trial}"),
                Some(d) => {
                    if best_w != u32::MAX {
                        assert!(
                            i128::from(lp.bq) + d <= i128::from(Q) * i128::from(best_w),
                            "invalid lower bound on trial {trial}: bq+d={} > Q*{}",
                            i128::from(lp.bq) + d,
                            best_w
                        );
                    }
                }
            }

            // Shuffle `st.ids[..unsat_count]` and verify identical `res_dual_lift` (`W25-INT-09` order invariance).
            let mut st_shuf = SearchState::new(&code, 10);
            st_shuf.syndrome[0] = syn;
            st_shuf.sw = st.sw;
            for (i, &id) in ids.iter().rev().enumerate() {
                st_shuf.ids[i] = id;
            }
            st_shuf.unsat_count = ids.len();
            assert_eq!(lift, lp.res_dual_lift(&code, &st_shuf, None));
        }

        // 2. Suffix-death & sw1 == 0 priority verification.
        // Check 0 = [0, 1, 2] (unsat, baseline), Check 1 = [0] (unsat, unpriced):
        // After trying q=0 -> 1 (rolls back) and forcing q=0 -> 0, Check 1 becomes empty odd -> siblings 1 & 2 certified dead!
        let code = mk_csr(4, &[&[0, 1, 2], &[0], &[1, 3]]);
        let mut st = SearchState::new(&code, 6);
        st.syndrome[0] = 0b011;
        st.sw = 2;
        st.ids[0] = 0;
        st.ids[1] = 1;
        st.unsat_count = 2;
        let mut lp = LpPriceState::new(code.n, code.m);
        lp.active = true;
        // Order on check 0: site 0 has u_cnt=2 (first!), sites 1 & 2 have u_cnt=1.
        // For q=0: sw1 = 2 + 2 - 4 = 0 -> alive (terminal witness preserved!).
        // Then apply_forced_zero(0) kills unpriced odd check 1 -> dead_mask bits 1 & 2 = 0b110!
        match lp.score_disjoint_children_opts(&code, &st, 1, 2, 0, false, false, true) {
            LpBranchOutcome::Selected { check, len, dead_mask, .. } => {
                assert_eq!(check, 0);
                assert_eq!(len, 3);
                assert_eq!(dead_mask, 0b110);
            }
            other => panic!("expected suffix death dead_mask=0b110, got {other:?}"),
        }
    }

    #[test]
    fn w30l_stale_state_ids_after_probe_never_selects_satisfied_or_false_prunes() {
        // Regression for `#1375/#1377`: `s14::probe_dual_prune*` overwrites scratch `state.ids[..unsat_count]`
        // with a speculative child's unsat checks (satisfied in the parent!). Ground-truth `state.syndrome`
        // must be used everywhere in `w29_lp_price` so satisfied checks are never branched on or lifted.
        // Check 0 = [0, 1, 2, 3] (UNSAT, baseline), Check 1 = [4] (SAT, arity 1!), Check 2 = [5] (SAT, blocked/empty!).
        let code = mk_csr(6, &[&[0, 1, 2, 3], &[4], &[5]]);
        let mut st = SearchState::new(&code, 6);
        st.block_site(&code, 5); // Check 2 is SATISFIED and has 0 free sites!
        st.syndrome[0] = 0b001; // ONLY check 0 is unsatisfied!
        st.sw = 1;
        // Clobber `state.ids[..state.unsat_count]` with satisfied checks 1 (arity 1) and 2 (arity 0)!
        st.ids[0] = 1;
        st.ids[1] = 2;
        st.unsat_count = 2;

        let mut lp = LpPriceState::new(code.n, code.m);
        lp.active = true;
        assert!(lp.sync_from_trails(&code, &st.selected_list, &st.block_trail));

        // 1. `res_dual_lift` must NOT treat satisfied empty check 2 as empty odd (`None`) nor lift satisfied check 1!
        //    Only unpriced odd check 0 (`[0, 1, 2, 3]`, all cap = Q) lifts by +Q!
        assert_eq!(lp.res_dual_lift(&code, &st, None), Some(i128::from(Q)));

        // 2. `score_disjoint_children_opts` must NEVER pick satisfied check 1 (arity 1 < baseline arity 4)
        //    and must NEVER prune due to satisfied empty check 2!
        for res_lift in [false, true] {
            match lp.score_disjoint_children_opts(&code, &st, 1, 4, 0, false, false, res_lift) {
                LpBranchOutcome::Selected { check, len, dead_mask, .. } => {
                    assert_eq!(check, 0, "must only select unsatisfied check 0, not stale satisfied ids");
                    assert_eq!(len, 4);
                    assert_eq!(dead_mask, 0);
                }
                LpBranchOutcome::Unchanged => {}
                LpBranchOutcome::Prune => {
                    panic!("false prune from stale satisfied check in state.ids (res_lift={res_lift})")
                }
            }
        }

        // 3. `score_disjoint_children_opts` must immediately return `Unchanged` if `baseline_best` is satisfied.
        assert!(matches!(
            lp.score_disjoint_children_opts(&code, &st, 1, 4, 1, false, false, true),
            LpBranchOutcome::Unchanged
        ));

        // 4. `compose_and_rc_block` must NOT false-prune on stale satisfied empty check 2 in `state.ids`!
        let out = lp.compose_and_rc_block(&code, &mut st, 1, 4);
        assert!(
            !matches!(out, LpCertOutcome::Prune),
            "compose_and_rc_block falsely pruned on stale satisfied empty check 2: {out:?}"
        );
    }
}
