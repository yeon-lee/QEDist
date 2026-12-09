//! Zero-overhead compile-time gated (`--features midtree_forensics`) empirical mid-tree
//! X-ray telemetry for diagnosing where search nodes & branching factors live across depths.
//! Completely compiled out (`0 B / 0 ns`) in production GNU & static MUSL release builds.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::Serialize;

use crate::csr::CsrCode;
use crate::state::SearchState;

const MAX_SNAPS: usize = 32;
const SNAP_STRIDE: u64 = 1024;

#[derive(Clone, Debug, Serialize)]
pub struct S76CandRec {
    pub row: usize,
    pub surv: usize,
    pub b2_cnt: usize,
    pub child_g2: Vec<i64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MidtreeSnap {
    pub wt: usize,
    pub budget: usize,
    pub sw: usize,
    pub free_cnt: usize,
    pub d2_lb: i64,
    pub d4_valid: bool,
    pub d4_total: i64,
    pub d4_gap: i64,
    pub b2_cnt: usize,
    pub s87_syn: u32,
    pub hit_mask: u16,
    pub selected_list: Vec<u32>,
    pub blocked_list: Vec<u32>,
    pub best_check: usize,
    pub best_surv: usize,
    pub s76_active: bool,
    pub s76_top6: Vec<S76CandRec>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MidtreeReport {
    pub n: usize,
    pub csr_rows: Vec<Vec<u32>>,
    pub nodes_by_wt: Vec<u64>,
    pub branch_nodes_by_wt: Vec<u64>,
    pub surv_sum_by_wt: Vec<u64>,
    pub nodes_by_budget: Vec<u64>,
    pub branch_nodes_by_budget: Vec<u64>,
    pub surv_sum_by_budget: Vec<u64>,
    /// `[0..=3, 4..=7, 8..=11, 12..=15, 16..=23, 24+, no_d4]` on branching nodes
    pub d4_gap_hist: [u64; 7],
    /// `[0, 1..=64, 65..=128, 129..=255, 256..=511, >511]` across S18 rounds
    pub b2_hist: [u64; 6],
    pub s18_ran: u64,
    pub s18_skipped_gap: u64,
    pub s18_exit_prune: u64,
    pub s18_exit_cut0: u64,
    pub s18_exit_max_rounds: u64,
    pub s18_exit_stall: u64,
    pub s18_exit_overflow: u64,
    pub s18_exit_final_elim: u64,
    pub s76_active: u64,
    pub s76_inactive_low_b: u64,
    pub s76_inactive_other: u64,
    pub qualifying_midtree_seen: u64,
    pub snapshots: Vec<MidtreeSnap>,
}

struct Counters {
    nodes_by_wt: [AtomicU64; 48],
    branch_nodes_by_wt: [AtomicU64; 48],
    surv_sum_by_wt: [AtomicU64; 48],
    nodes_by_budget: [AtomicU64; 48],
    branch_nodes_by_budget: [AtomicU64; 48],
    surv_sum_by_budget: [AtomicU64; 48],
    d4_gap_hist: [AtomicU64; 7],
    b2_hist: [AtomicU64; 6],
    s18_ran: AtomicU64,
    s18_skipped_gap: AtomicU64,
    s18_exit_prune: AtomicU64,
    s18_exit_cut0: AtomicU64,
    s18_exit_max_rounds: AtomicU64,
    s18_exit_stall: AtomicU64,
    s18_exit_overflow: AtomicU64,
    s18_exit_final_elim: AtomicU64,
    s76_active: AtomicU64,
    s76_inactive_low_b: AtomicU64,
    s76_inactive_other: AtomicU64,
    snap_seen: AtomicU64,
    snap_saved: AtomicUsize,
    csr_meta: Mutex<Option<(usize, Vec<Vec<u32>>)>>,
    snaps: Mutex<Vec<MidtreeSnap>>,
}

impl Counters {
    fn new() -> Self {
        Self {
            nodes_by_wt: std::array::from_fn(|_| AtomicU64::new(0)),
            branch_nodes_by_wt: std::array::from_fn(|_| AtomicU64::new(0)),
            surv_sum_by_wt: std::array::from_fn(|_| AtomicU64::new(0)),
            nodes_by_budget: std::array::from_fn(|_| AtomicU64::new(0)),
            branch_nodes_by_budget: std::array::from_fn(|_| AtomicU64::new(0)),
            surv_sum_by_budget: std::array::from_fn(|_| AtomicU64::new(0)),
            d4_gap_hist: std::array::from_fn(|_| AtomicU64::new(0)),
            b2_hist: std::array::from_fn(|_| AtomicU64::new(0)),
            s18_ran: AtomicU64::new(0),
            s18_skipped_gap: AtomicU64::new(0),
            s18_exit_prune: AtomicU64::new(0),
            s18_exit_cut0: AtomicU64::new(0),
            s18_exit_max_rounds: AtomicU64::new(0),
            s18_exit_stall: AtomicU64::new(0),
            s18_exit_overflow: AtomicU64::new(0),
            s18_exit_final_elim: AtomicU64::new(0),
            s76_active: AtomicU64::new(0),
            s76_inactive_low_b: AtomicU64::new(0),
            s76_inactive_other: AtomicU64::new(0),
            snap_seen: AtomicU64::new(0),
            snap_saved: AtomicUsize::new(0),
            csr_meta: Mutex::new(None),
            snaps: Mutex::new(Vec::with_capacity(MAX_SNAPS)),
        }
    }
}

static STATE: OnceLock<Counters> = OnceLock::new();

#[inline(always)]
fn counters() -> &'static Counters {
    STATE.get_or_init(Counters::new)
}

pub fn reset() {
    let c = counters();
    for a in &c.nodes_by_wt {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.branch_nodes_by_wt {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.surv_sum_by_wt {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.nodes_by_budget {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.branch_nodes_by_budget {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.surv_sum_by_budget {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.d4_gap_hist {
        a.store(0, Ordering::Relaxed);
    }
    for a in &c.b2_hist {
        a.store(0, Ordering::Relaxed);
    }
    c.s18_ran.store(0, Ordering::Relaxed);
    c.s18_skipped_gap.store(0, Ordering::Relaxed);
    c.s18_exit_prune.store(0, Ordering::Relaxed);
    c.s18_exit_cut0.store(0, Ordering::Relaxed);
    c.s18_exit_max_rounds.store(0, Ordering::Relaxed);
    c.s18_exit_stall.store(0, Ordering::Relaxed);
    c.s18_exit_overflow.store(0, Ordering::Relaxed);
    c.s18_exit_final_elim.store(0, Ordering::Relaxed);
    c.s76_active.store(0, Ordering::Relaxed);
    c.s76_inactive_low_b.store(0, Ordering::Relaxed);
    c.s76_inactive_other.store(0, Ordering::Relaxed);
    c.snap_seen.store(0, Ordering::Relaxed);
    c.snap_saved.store(0, Ordering::Relaxed);
    if let Ok(mut m) = c.csr_meta.lock() {
        *m = None;
    }
    if let Ok(mut g) = c.snaps.lock() {
        g.clear();
    }
}

#[inline(always)]
pub fn record_node_enter(wt: usize, budget: usize) {
    let c = counters();
    c.nodes_by_wt[wt.min(47)].fetch_add(1, Ordering::Relaxed);
    c.nodes_by_budget[budget.min(47)].fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub fn record_s18_skip_gap() {
    counters().s18_skipped_gap.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub fn record_s18_ran() {
    counters().s18_ran.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub fn record_s18_b2(k: usize) {
    let b = if k == 0 {
        0
    } else if k <= 64 {
        1
    } else if k <= 128 {
        2
    } else if k <= 255 {
        3
    } else if k <= 511 {
        4
    } else {
        5
    };
    counters().b2_hist[b].fetch_add(1, Ordering::Relaxed);
}

/// `code`: 0=prune, 1=cut0, 2=max_rounds, 3=stall, 4=overflow, 5=final_elim
#[inline(always)]
pub fn record_s18_exit(code: u8) {
    let c = counters();
    match code {
        0 => c.s18_exit_prune.fetch_add(1, Ordering::Relaxed),
        1 => c.s18_exit_cut0.fetch_add(1, Ordering::Relaxed),
        2 => c.s18_exit_max_rounds.fetch_add(1, Ordering::Relaxed),
        3 => c.s18_exit_stall.fetch_add(1, Ordering::Relaxed),
        4 => c.s18_exit_overflow.fetch_add(1, Ordering::Relaxed),
        _ => c.s18_exit_final_elim.fetch_add(1, Ordering::Relaxed),
    };
}

/// `kind`: 0=active, 1=low_b (<10), 2=other_skip
#[inline(always)]
pub fn record_s76_state(kind: u8) {
    let c = counters();
    match kind {
        0 => c.s76_active.fetch_add(1, Ordering::Relaxed),
        1 => c.s76_inactive_low_b.fetch_add(1, Ordering::Relaxed),
        _ => c.s76_inactive_other.fetch_add(1, Ordering::Relaxed),
    };
}

#[inline(always)]
pub fn need_s76_top6_capture(wt: usize, budget: usize) -> bool {
    (5..=16).contains(&wt)
        && (8..=20).contains(&budget)
        && counters().snap_saved.load(Ordering::Relaxed) < MAX_SNAPS
}

pub fn record_branch_node(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    budget: usize,
    best_check: usize,
    live_opts: usize,
    d2_lb: i64,
) {
    let c = counters();
    let wi = wt.min(47);
    let bi = budget.min(47);
    c.branch_nodes_by_wt[wi].fetch_add(1, Ordering::Relaxed);
    c.surv_sum_by_wt[wi].fetch_add(live_opts as u64, Ordering::Relaxed);
    c.branch_nodes_by_budget[bi].fetch_add(1, Ordering::Relaxed);
    c.surv_sum_by_budget[bi].fetch_add(live_opts as u64, Ordering::Relaxed);

    let d4_gap = if state.d4_valid {
        4 * (budget as i64) - state.d4_scratch.total
    } else {
        -1
    };
    let gb = if !state.d4_valid {
        6
    } else if d4_gap <= 3 {
        0
    } else if d4_gap <= 7 {
        1
    } else if d4_gap <= 11 {
        2
    } else if d4_gap <= 15 {
        3
    } else if d4_gap <= 23 {
        4
    } else {
        5
    };
    c.d4_gap_hist[gb].fetch_add(1, Ordering::Relaxed);

    if (5..=16).contains(&wt) && (8..=20).contains(&budget) && live_opts > 0 {
        let seen = c.snap_seen.fetch_add(1, Ordering::Relaxed);
        if c.snap_saved.load(Ordering::Relaxed) < MAX_SNAPS && (seen % SNAP_STRIDE == 0) {
            if let Ok(mut g) = c.snaps.lock() {
                if g.len() < MAX_SNAPS {
                    if let Ok(mut meta) = c.csr_meta.lock() {
                        match meta.as_ref() {
                            None => {
                                let rows: Vec<Vec<u32>> =
                                    (0..code.m).map(|r| code.hr(r).to_vec()).collect();
                                *meta = Some((code.n, rows));
                            }
                            Some((saved_n, saved_rows))
                                if *saved_n != code.n || saved_rows.len() != code.m =>
                            {
                                return;
                            }
                            _ => {}
                        }
                    }
                    let nw = code.n_words;
                    let mut free_cnt = 0usize;
                    let mut b2_cnt = 0usize;
                    let has_d4 = state.d4_valid && state.d4_scratch.b2.len() >= nw;
                    for w in 0..nw {
                        let fm = state.free_mask[w];
                        free_cnt += fm.count_ones() as usize;
                        if has_d4 {
                            b2_cnt += (fm & state.d4_scratch.b2[w]).count_ones() as usize;
                        }
                    }
                    let blocked_list: Vec<u32> = (0..code.n)
                        .filter(|&q| state.is_forbidden(q))
                        .map(|q| q as u32)
                        .collect();
                    let mut hit_mask = 0u16;
                    if code.s87_active {
                        for &q in &state.selected_list {
                            let grp = code.s87_group_of[q as usize];
                            if grp < 16 {
                                hit_mask |= 1u16 << grp;
                            }
                        }
                    }
                    g.push(MidtreeSnap {
                        wt,
                        budget,
                        sw: state.sw as usize,
                        free_cnt,
                        d2_lb,
                        d4_valid: state.d4_valid,
                        d4_total: if state.d4_valid {
                            state.d4_scratch.total
                        } else {
                            0
                        },
                        d4_gap,
                        b2_cnt,
                        s87_syn: state.s87_syn,
                        hit_mask,
                        selected_list: state.selected_list.clone(),
                        blocked_list,
                        best_check,
                        best_surv: live_opts,
                        s76_active: state.mf_s76_active,
                        s76_top6: state.mf_s76_top6.clone(),
                    });
                    c.snap_saved.store(g.len(), Ordering::Relaxed);
                }
            }
        }
    }
}

pub fn snapshot_report() -> MidtreeReport {
    let c = counters();
    let (n, csr_rows) = c
        .csr_meta
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    let snaps = c.snaps.lock().map(|g| g.clone()).unwrap_or_default();
    MidtreeReport {
        n,
        csr_rows,
        nodes_by_wt: c
            .nodes_by_wt
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        branch_nodes_by_wt: c
            .branch_nodes_by_wt
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        surv_sum_by_wt: c
            .surv_sum_by_wt
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        nodes_by_budget: c
            .nodes_by_budget
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        branch_nodes_by_budget: c
            .branch_nodes_by_budget
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        surv_sum_by_budget: c
            .surv_sum_by_budget
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect(),
        d4_gap_hist: std::array::from_fn(|i| c.d4_gap_hist[i].load(Ordering::Relaxed)),
        b2_hist: std::array::from_fn(|i| c.b2_hist[i].load(Ordering::Relaxed)),
        s18_ran: c.s18_ran.load(Ordering::Relaxed),
        s18_skipped_gap: c.s18_skipped_gap.load(Ordering::Relaxed),
        s18_exit_prune: c.s18_exit_prune.load(Ordering::Relaxed),
        s18_exit_cut0: c.s18_exit_cut0.load(Ordering::Relaxed),
        s18_exit_max_rounds: c.s18_exit_max_rounds.load(Ordering::Relaxed),
        s18_exit_stall: c.s18_exit_stall.load(Ordering::Relaxed),
        s18_exit_overflow: c.s18_exit_overflow.load(Ordering::Relaxed),
        s18_exit_final_elim: c.s18_exit_final_elim.load(Ordering::Relaxed),
        s76_active: c.s76_active.load(Ordering::Relaxed),
        s76_inactive_low_b: c.s76_inactive_low_b.load(Ordering::Relaxed),
        s76_inactive_other: c.s76_inactive_other.load(Ordering::Relaxed),
        qualifying_midtree_seen: c.snap_seen.load(Ordering::Relaxed),
        snapshots: snaps,
    }
}
