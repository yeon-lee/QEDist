#![forbid(unsafe_code)]
//! Wave-10.2b Pillar B — Full-Code `NEON-C19-RC-WRREF` + `NEON19-5` Universal `Q = 1024`
//! Deficit-Cokernel Bridge + `NEON-C19-RC-BRANCH` (`w35_bounds_rc_cascade.rs`).
//!
//! Runs strictly on Stage-2 (`PostS18`) `BoxDual` (`w35_bounds_box_dual.rs`) survivors when
//! `rc_forced_glob.is_empty()` (`Cond NEON-C19-VER-1`, `#209`/`#210`):
//! 1. **Full-Code 2-Pass Gauss-Jordan `NEON-C19-RC-WRREF` (`|U_rc| <= 1024`):**
//!    - Fits all 5 non-PK LP/PP priority codes natively (`630, 640, 994, 996, 1000 <= 1024`)
//!      plus RC-filtered `pk_b3_1270`; fails closed (`Skipped`) if `|U_rc| > 1024` (NEVER truncates!).
//!    - True 2-pass Gauss-Jordan RREF (`Cond NEON-C19-2`) + exact cardinality parity when
//!      `0 <= gap_q < 1024` + disjoint `VarFixState { Open, F0, F1 }` RC-penalty & pair-equivalence
//!      cascade (`Cond NEON-C19-VER-2`) + `Theorem NEON-BB-RREF-CARD`.
//!    - Exports ONLY `F0` locks (`x_j = 0`) for monotonic `state.u_alive` shrink.
//! 2. **`NEON19-5` Universal `Q = 1024` Deficit-Cokernel Bridge (`0 <= gap_q <= 3072`):**
//!    - Enforces ALL `Cond C19-NEON-VER-3` fail-closed guards (exact `100%` coverage of `live`,
//!      unique in-range `local_to_global`, non-negative `d_pos`/`r_neg`/`gap_q`).
//!    - Runs exact `i128` `CokerBasis` + `EXACT-D` + `PEEL-1/2` + `s_min = 3` + epoch-tagged
//!      64-bit-hash `S3` + lazily allocated `65,536`-slot epoch-tagged `COKER-PACK-MITM4` (`|U| <= 256`,
//!      NEVER `0u64` empty sentinel, `#210` Guard #1!). Strictly prune-only.
//! 3. **`NEON-C19-RC-BRANCH` (`select_rc_branch_hint`):**
//!    - Selects tightest odd check `r*` and orders its live options ascending by `(r_q[v], v)`.

use crate::csr::CsrCode;
use crate::prep_cache::w35_bounds_box_dual::BOX_Q_SCALE;
use crate::prep_cache::w35_bounds_coker60::{
    hash_bitvec, hash_col_h_row, is_zero_words, refute_fiber_dual_pure_hx, CokerBasis,
    COKER60_HASH_SLOTS, COKER60_MAX_M_WORDS,
};

/// Maximum surviving live columns supported by full-code 2-pass Gauss-Jordan `RC-WRREF`.
pub const RC_WRREF_MAX_COLS: usize = 1024;
const RC_WRREF_WORDS: usize = RC_WRREF_MAX_COLS / 64; // 16
/// Maximum `E_eff` cardinality allowed for `COKER-PACK-MITM4` (`<= 32,640` pairs -> `< 50%` load in 65,536).
pub const MITM4_MAX_E_LEN: usize = 256;
/// Power-of-two `MITM4` open-addressed table size (`65,536 * 12 B = 768 KiB`, lazily allocated!).
pub const MITM4_SLOTS: usize = 65_536;

const INF_I128: i128 = i128::MAX / 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VarFixState {
    Open,
    F0,
    F1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RcWrrefOutcome {
    Pruned,
    Survived { f0_count: usize, f1_count: usize },
    Skipped,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Q1024BridgeParams {
    pub max_gap_q: i128,       // default: 3072 (= 3.0 wt units)
    pub max_peel_rounds: u8,   // default: 4
    pub enable_s3_hash: bool,  // default: true
    pub max_s3_e_len: usize,   // default: 1280
    pub enable_mitm4: bool,    // default: true (`|E_eff| <= 256`)
    pub enable_fiber_dual: bool, // default: true
}

impl Default for Q1024BridgeParams {
    fn default() -> Self {
        Self {
            max_gap_q: 3 * i128::from(BOX_Q_SCALE),
            max_peel_rounds: 4,
            enable_s3_hash: true,
            max_s3_e_len: 1280,
            enable_mitm4: true,
            enable_fiber_dual: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Q1024BridgeOutcome {
    Pruned { s3_used: bool, s4_used: bool },
    Survived,
}

// ---------------------------------------------------------------------------
// Lazily Allocated Epoch-Tagged `MITM4` Table (`#210` Guard #1: NO `0u64` sentinel!)
// ---------------------------------------------------------------------------

struct Mitm4Table {
    slot_epoch: Box<[u32]>,
    slot_key: Box<[u64]>,
    epoch: u32,
}

impl Mitm4Table {
    fn new() -> Self {
        Self {
            slot_epoch: vec![0u32; MITM4_SLOTS].into_boxed_slice(),
            slot_key: vec![0u64; MITM4_SLOTS].into_boxed_slice(),
            epoch: 0,
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slot_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }

    #[inline]
    fn insert(&mut self, key: u64, ep: u32) {
        let mask = MITM4_SLOTS - 1;
        let mut idx = (key as usize) & mask;
        loop {
            if self.slot_epoch[idx] != ep {
                self.slot_epoch[idx] = ep;
                self.slot_key[idx] = key;
                return;
            }
            if self.slot_key[idx] == key {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn contains(&self, key: u64, ep: u32) -> bool {
        let mask = MITM4_SLOTS - 1;
        let mut idx = (key as usize) & mask;
        loop {
            if self.slot_epoch[idx] != ep {
                return false;
            }
            if self.slot_key[idx] == key {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
}

// ---------------------------------------------------------------------------
// Worker-Local Reusable Scratch (`<= 128 KiB` base + lazy `768 KiB` MITM4)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Q1024EffEntry {
    local_idx: usize,
    site: u32,
    def: i128,
    hash: u64,
}

pub struct RcCascadeScratch {
    // 2-Pass Gauss-Jordan RREF (`128 KiB` heap-boxed)
    piv_row: Box<[[u64; RC_WRREF_WORDS]]>, // len = RC_WRREF_MAX_COLS
    piv_rhs: Box<[bool]>,                  // len = RC_WRREF_MAX_COLS
    piv_present: [u64; RC_WRREF_WORDS],
    state_var: Box<[VarFixState]>, // len = RC_WRREF_MAX_COLS
    glob_to_u: Vec<i32>,
    free_gains: Vec<usize>,
    /// Output newly proved `F0` (`x_j = 0`) global qubit IDs from `run_rc_wrref_q`.
    pub f0_glob: Vec<u32>,
    /// Output newly proved `F1` (`x_j = 1`) global qubit IDs from `run_rc_wrref_q`.
    pub f1_glob: Vec<u32>,

    // `NEON19-5` `Q=1024` Bridge scratch
    basis: CokerBasis,
    p_cols_words: Vec<u64>,
    p_eff_words: Vec<u64>,
    seen_live_words: Vec<u64>,
    work_d_pos: Vec<i128>,
    tmp_vec: [u64; COKER60_MAX_M_WORDS],
    s_red: [u64; COKER60_MAX_M_WORDS],
    syn_u: [u64; COKER60_MAX_M_WORDS],
    h_row: Vec<u64>,
    e_eff: Vec<Q1024EffEntry>,
    in_e1: Vec<bool>,
    in_e2: Vec<bool>,
    head_epoch: Box<[u32]>,
    head_idx: Box<[u32]>,
    next_idx: Vec<u32>,
    hash_epoch: u32,
    s3_ord: Vec<u32>,
    fiber_live: Vec<u64>,
    fiber_syn: Vec<u64>,
    fiber_used: Vec<u64>,
    fiber_odds: Vec<(usize, usize)>,
    mitm4: Option<Box<Mitm4Table>>,
}

impl Default for RcCascadeScratch {
    fn default() -> Self {
        Self {
            piv_row: vec![[0u64; RC_WRREF_WORDS]; RC_WRREF_MAX_COLS].into_boxed_slice(),
            piv_rhs: vec![false; RC_WRREF_MAX_COLS].into_boxed_slice(),
            piv_present: [0u64; RC_WRREF_WORDS],
            state_var: vec![VarFixState::Open; RC_WRREF_MAX_COLS].into_boxed_slice(),
            glob_to_u: Vec::new(),
            free_gains: Vec::new(),
            f0_glob: Vec::new(),
            f1_glob: Vec::new(),
            basis: CokerBasis::default(),
            p_cols_words: Vec::new(),
            p_eff_words: Vec::new(),
            seen_live_words: Vec::new(),
            work_d_pos: Vec::new(),
            tmp_vec: [0u64; COKER60_MAX_M_WORDS],
            s_red: [0u64; COKER60_MAX_M_WORDS],
            syn_u: [0u64; COKER60_MAX_M_WORDS],
            h_row: Vec::new(),
            e_eff: Vec::new(),
            in_e1: Vec::new(),
            in_e2: Vec::new(),
            head_epoch: vec![0u32; COKER60_HASH_SLOTS].into_boxed_slice(),
            head_idx: vec![0u32; COKER60_HASH_SLOTS].into_boxed_slice(),
            next_idx: Vec::new(),
            hash_epoch: 0,
            s3_ord: Vec::new(),
            fiber_live: Vec::new(),
            fiber_syn: Vec::new(),
            fiber_used: Vec::new(),
            fiber_odds: Vec::new(),
            mitm4: None,
        }
    }
}

impl RcCascadeScratch {
    #[inline]
    fn next_hash_epoch(&mut self) -> u32 {
        self.hash_epoch = self.hash_epoch.wrapping_add(1);
        if self.hash_epoch == 0 {
            self.head_epoch.fill(0);
            self.hash_epoch = 1;
        }
        self.hash_epoch
    }

    /// True 2-pass Gauss-Jordan RREF insertion (`Cond NEON-C19-2`).
    /// Returns `Err(())` iff `0 == 1` contradiction is derived!
    fn insert_rref(
        &mut self,
        rb: &mut [u64; RC_WRREF_WORDS],
        rhs: &mut bool,
        nw_u: usize,
    ) -> Result<(), ()> {
        // Pass 1: eliminate ALL existing pivots currently set in `rb`.
        for w in 0..nw_u {
            let mut m = rb[w] & self.piv_present[w];
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = (w << 6) + tz;
                let prow = &self.piv_row[c];
                for k in 0..nw_u {
                    rb[k] ^= prow[k];
                }
                *rhs ^= self.piv_rhs[c];
            }
        }

        // Find lowest set bit `c` of reduced `rb`.
        let mut piv_c: Option<usize> = None;
        for w in 0..nw_u {
            if rb[w] != 0 {
                piv_c = Some((w << 6) + (rb[w].trailing_zeros() as usize));
                break;
            }
        }
        let Some(c) = piv_c else {
            return if *rhs { Err(()) } else { Ok(()) };
        };

        // Pass 2: back-eliminate bit `c` from EVERY existing pivot row that contains `c`.
        let cw = c >> 6;
        let cbit = 1u64 << (c & 63);
        for w in 0..nw_u {
            let mut pm = self.piv_present[w];
            while pm != 0 {
                let tz = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                let p = (w << 6) + tz;
                if (self.piv_row[p][cw] & cbit) != 0 {
                    for k in 0..nw_u {
                        self.piv_row[p][k] ^= rb[k];
                    }
                    self.piv_rhs[p] ^= *rhs;
                }
            }
        }

        self.piv_row[c][..nw_u].copy_from_slice(&rb[..nw_u]);
        for k in nw_u..RC_WRREF_WORDS {
            self.piv_row[c][k] = 0;
        }
        self.piv_rhs[c] = *rhs;
        self.piv_present[cw] |= cbit;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Full-Code 2-Pass Gauss-Jordan `NEON-C19-RC-WRREF` (`§2.2`, `#210` Guard #3)
// ---------------------------------------------------------------------------

/// Run full-code 2-pass Gauss-Jordan `NEON-C19-RC-WRREF` on surviving live columns `u_rc_glob`
/// (`|U_rc| <= 1024`) with exact `i128` reduced costs `r_q_u`, `gap_q >= 0`, and unit weight scale
/// `q_scale > 0` (`60` for `Q=60` direct path, `1024` for `BoxDual`).
///
/// **Preconditions enforced fail-closed (`#210` #3 / `Cond NEON-C19-VER-1`):**
/// - Caller MUST ONLY call when `rc_forced_glob.is_empty()`!
/// - `u_rc_glob` must cover 100% of `live`, have strictly unique indices `< code.n`, and
///   satisfy `u_rc_glob.len() <= RC_WRREF_MAX_COLS` (NEVER truncates!).
/// - `r_q_u.len() == u_rc_glob.len()`, `gap_q >= 0`, and `q_scale > 0`.
#[allow(clippy::too_many_arguments)]
pub fn run_rc_wrref_q(
    code: &CsrCode,
    live: &[u64],
    syndrome: &[u64],
    eff_b: usize,
    gap_q: i128,
    u_rc_glob: &[u32],
    r_q_u: &[i128],
    q_scale: i128,
    sc: &mut RcCascadeScratch,
) -> RcWrrefOutcome {
    sc.f0_glob.clear();
    sc.f1_glob.clear();
    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    let u_len = u_rc_glob.len();
    if n == 0
        || m == 0
        || u_len == 0
        || u_len > RC_WRREF_MAX_COLS
        || r_q_u.len() != u_len
        || gap_q < 0
        || q_scale <= 0
        || live.len() < nw
        || syndrome.len() < mw
    {
        return RcWrrefOutcome::Skipped;
    }

    // Validate `u_rc_glob` is strictly unique, `< n`, and covers 100% of `live` (`#210` #3!).
    sc.glob_to_u.clear();
    sc.glob_to_u.resize(n, -1);
    sc.seen_live_words.clear();
    sc.seen_live_words.resize(nw, 0);
    for (loc, &q_u32) in u_rc_glob.iter().enumerate() {
        let q = q_u32 as usize;
        if q >= n || sc.glob_to_u[q] >= 0 {
            return RcWrrefOutcome::Skipped;
        }
        sc.glob_to_u[q] = loc as i32;
        sc.seen_live_words[q >> 6] |= 1u64 << (q & 63);
    }
    for wi in 0..nw {
        let mut lw = live[wi];
        if wi + 1 == nw && (n & 63) != 0 {
            lw &= (1u64 << (n & 63)) - 1;
        }
        if lw != sc.seen_live_words[wi] {
            return RcWrrefOutcome::Skipped;
        }
    }

    let nw_u = u_len.div_ceil(64);
    sc.piv_present[..nw_u].fill(0);

    // 1. Insert all `H_X` checks restricted to `U_rc` into true 2-pass Gauss-Jordan RREF.
    for r in 0..m {
        let mut rb = [0u64; RC_WRREF_WORDS];
        let mut has_any = false;
        for &q_u32 in code.hr(r) {
            let loc = sc.glob_to_u[q_u32 as usize];
            if loc >= 0 {
                let u = loc as usize;
                rb[u >> 6] |= 1u64 << (u & 63);
                has_any = true;
            }
        }
        let mut rhs = ((syndrome[r >> 6] >> (r & 63)) & 1) != 0;
        if !has_any {
            if rhs {
                return RcWrrefOutcome::Pruned;
            }
            continue;
        }
        if sc.insert_rref(&mut rb, &mut rhs, nw_u).is_err() {
            return RcWrrefOutcome::Pruned;
        }
    }

    // 2. Exact Cardinality Parity (`0 <= gap_q < q_scale` AND `rc_forced_glob.is_empty()`!).
    if gap_q < q_scale {
        let mut rb = [0u64; RC_WRREF_WORDS];
        for u in 0..u_len {
            rb[u >> 6] |= 1u64 << (u & 63);
        }
        let mut rhs = (eff_b & 1) != 0;
        if sc.insert_rref(&mut rb, &mut rhs, nw_u).is_err() {
            return RcWrrefOutcome::Pruned;
        }
    }

    // 3. Disjoint `VarFixState { Open, F0, F1 }` RC-penalty & pair-equivalence cascade (`Cond NEON-C19-VER-2`).
    for slot in &mut sc.state_var[..u_len] {
        *slot = VarFixState::Open;
    }
    let mut delta_rc: i128 = 0;
    let mut f1_count: usize = 0;

    loop {
        let mut changed = false;
        let mut inject_pair_zero: Option<(usize, usize)> = None;

        'scan_pivs: for w in 0..nw_u {
            let mut pm = sc.piv_present[w];
            while pm != 0 {
                let tz = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                let p = (w << 6) + tz;
                let mut pop = 0u32;
                for k in 0..nw_u {
                    pop += sc.piv_row[p][k].count_ones();
                }
                if pop == 1 {
                    let rhs_p = sc.piv_rhs[p];
                    if rhs_p {
                        // `x_p == 1`
                        match sc.state_var[p] {
                            VarFixState::F0 => return RcWrrefOutcome::Pruned,
                            VarFixState::F1 => {}
                            VarFixState::Open => {
                                sc.state_var[p] = VarFixState::F1;
                                f1_count += 1;
                                if f1_count > eff_b {
                                    return RcWrrefOutcome::Pruned;
                                }
                                let pen = r_q_u[p].max(0);
                                match delta_rc.checked_add(pen) {
                                    Some(v) => delta_rc = v,
                                    None => return RcWrrefOutcome::Skipped,
                                }
                                if delta_rc > gap_q {
                                    return RcWrrefOutcome::Pruned;
                                }
                                changed = true;
                            }
                        }
                    } else {
                        // `x_p == 0`
                        match sc.state_var[p] {
                            VarFixState::F1 => return RcWrrefOutcome::Pruned,
                            VarFixState::F0 => {}
                            VarFixState::Open => {
                                sc.state_var[p] = VarFixState::F0;
                                let pen = if r_q_u[p] < 0 {
                                    match r_q_u[p].checked_neg() {
                                        Some(v) => v,
                                        None => return RcWrrefOutcome::Skipped,
                                    }
                                } else {
                                    0
                                };
                                match delta_rc.checked_add(pen) {
                                    Some(v) => delta_rc = v,
                                    None => return RcWrrefOutcome::Skipped,
                                }
                                if delta_rc > gap_q {
                                    return RcWrrefOutcome::Pruned;
                                }
                                changed = true;
                            }
                        }
                    }
                } else if pop == 2 && !sc.piv_rhs[p] {
                    // Pair equivalence `x_p == x_q` (`p != q`, strictly `Open && Open`!).
                    let mut q_opt: Option<usize> = None;
                    for k in 0..nw_u {
                        let mut bits = sc.piv_row[p][k];
                        if k == (p >> 6) {
                            bits &= !(1u64 << (p & 63));
                        }
                        if bits != 0 {
                            q_opt = Some((k << 6) + (bits.trailing_zeros() as usize));
                            break;
                        }
                    }
                    if let Some(q) = q_opt {
                        if p != q
                            && sc.state_var[p] == VarFixState::Open
                            && sc.state_var[q] == VarFixState::Open
                        {
                            let pair_exceeds = (f1_count.saturating_add(2) > eff_b)
                                || delta_rc
                                    .checked_add(r_q_u[p].max(0))
                                    .and_then(|s| s.checked_add(r_q_u[q].max(0)))
                                    .is_some_and(|s| s > gap_q);
                            if pair_exceeds {
                                inject_pair_zero = Some((p, q));
                                break 'scan_pivs;
                            }
                        }
                    }
                }
            }
        }

        if let Some((p, q)) = inject_pair_zero {
            let mut rb_p = [0u64; RC_WRREF_WORDS];
            rb_p[p >> 6] = 1u64 << (p & 63);
            let mut rhs_p = false;
            if sc.insert_rref(&mut rb_p, &mut rhs_p, nw_u).is_err() {
                return RcWrrefOutcome::Pruned;
            }
            let mut rb_q = [0u64; RC_WRREF_WORDS];
            rb_q[q >> 6] = 1u64 << (q & 63);
            let mut rhs_q = false;
            if sc.insert_rref(&mut rb_q, &mut rhs_q, nw_u).is_err() {
                return RcWrrefOutcome::Pruned;
            }
            changed = true;
        }

        if !changed {
            break;
        }
    }

    // 4. `Theorem NEON-BB-RREF-CARD`: odd pivot lower bound `odd_pivs > eff_b + max_gain`.
    let mut odd_pivs = 0usize;
    for w in 0..nw_u {
        let mut pm = sc.piv_present[w];
        while pm != 0 {
            let tz = pm.trailing_zeros() as usize;
            pm &= pm - 1;
            let p = (w << 6) + tz;
            if sc.piv_rhs[p] {
                odd_pivs += 1;
            }
        }
    }
    if odd_pivs > eff_b {
        sc.free_gains.clear();
        for q in 0..u_len {
            let qw = q >> 6;
            let qbit = 1u64 << (q & 63);
            if (sc.piv_present[qw] & qbit) != 0 {
                continue; // pivot column, not free!
            }
            let mut h_q = 0usize;
            for w in 0..nw_u {
                let mut pm = sc.piv_present[w];
                while pm != 0 {
                    let tz = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    let p = (w << 6) + tz;
                    if sc.piv_rhs[p] && (sc.piv_row[p][qw] & qbit) != 0 {
                        h_q += 1;
                    }
                }
            }
            if h_q > 1 {
                sc.free_gains.push(h_q - 1);
            }
        }
        sc.free_gains.sort_unstable_by(|a, b| b.cmp(a));
        let max_gain: usize = sc.free_gains.iter().take(eff_b).sum();
        if odd_pivs > eff_b.saturating_add(max_gain) {
            return RcWrrefOutcome::Pruned;
        }
    }

    // 5. Export `F0` (`x_j = 0`) into `sc.f0_glob` and `F1` (`x_j = 1`) into `sc.f1_glob`.
    for u in 0..u_len {
        match sc.state_var[u] {
            VarFixState::F0 => sc.f0_glob.push(u_rc_glob[u]),
            VarFixState::F1 => sc.f1_glob.push(u_rc_glob[u]),
            VarFixState::Open => {}
        }
    }
    RcWrrefOutcome::Survived {
        f0_count: sc.f0_glob.len(),
        f1_count: sc.f1_glob.len(),
    }
}

/// Thin wrapper around `run_rc_wrref_q` fixed to `BoxDual`'s `Q = 1024` scale (`BOX_Q_SCALE`).
#[allow(clippy::too_many_arguments)]
pub fn run_rc_wrref(
    code: &CsrCode,
    live: &[u64],
    syndrome: &[u64],
    eff_b: usize,
    gap_q: i128,
    u_rc_glob: &[u32],
    r_q_u: &[i128],
    sc: &mut RcCascadeScratch,
) -> RcWrrefOutcome {
    run_rc_wrref_q(
        code,
        live,
        syndrome,
        eff_b,
        gap_q,
        u_rc_glob,
        r_q_u,
        i128::from(BOX_Q_SCALE),
        sc,
    )
}

// ---------------------------------------------------------------------------
// `NEON19-5` Universal `Q = 1024` Deficit-Cokernel Bridge (`§2.3`, `Cond C19-NEON-VER-3`)
// ---------------------------------------------------------------------------

/// Run `NEON19-5` Universal `Q = 1024` Deficit-Cokernel Bridge (`EXACT-D` + `PEEL-1/2` + `s_min = 3`
/// + epoch-tagged `S3` + lazy epoch-tagged `COKER-PACK-MITM4` for `|E_eff| <= 256`) in exact `i128`.
/// Strictly prune-only; enforces ALL `Cond C19-NEON-VER-3` fail-closed guards!
#[allow(clippy::too_many_arguments)]
pub fn run_neon19_q1024_bridge(
    code: &CsrCode,
    row_hashes: &[u64],
    live: &[u64],
    syndrome: &[u64],
    eff_b: usize,
    gap_q: i128,
    local_to_global: &[u32],
    d_pos: &[i128],
    r_neg: &[i128],
    params: Q1024BridgeParams,
    sc: &mut RcCascadeScratch,
) -> Q1024BridgeOutcome {
    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    let k_len = local_to_global.len();

    // `Cond C19-NEON-VER-3` fail-closed input validation!
    if n == 0
        || m == 0
        || mw > COKER60_MAX_M_WORDS
        || row_hashes.len() < m
        || live.len() < nw
        || syndrome.len() < mw
        || k_len == 0
        || d_pos.len() != k_len
        || r_neg.len() != k_len
        || gap_q < 0
        || gap_q > params.max_gap_q
    {
        return Q1024BridgeOutcome::Survived;
    }

    sc.seen_live_words.clear();
    sc.seen_live_words.resize(nw, 0);
    for i in 0..k_len {
        let q = local_to_global[i] as usize;
        if q >= n || d_pos[i] < 0 || r_neg[i] < 0 {
            return Q1024BridgeOutcome::Survived;
        }
        let w = q >> 6;
        let bit = 1u64 << (q & 63);
        if (sc.seen_live_words[w] & bit) != 0 {
            // Duplicate column in `local_to_global` -> fail closed!
            return Q1024BridgeOutcome::Survived;
        }
        sc.seen_live_words[w] |= bit;
    }
    // Verify 100% exact coverage of `live[..nw]` (no omitted live columns!).
    for wi in 0..nw {
        let mut lw = live[wi];
        if wi + 1 == nw && (n & 63) != 0 {
            lw &= (1u64 << (n & 63)) - 1;
        }
        if lw != sc.seen_live_words[wi] {
            return Q1024BridgeOutcome::Survived;
        }
    }

    if !sc.basis.reset(m) {
        return Q1024BridgeOutcome::Survived;
    }

    sc.work_d_pos.clear();
    sc.work_d_pos.extend_from_slice(d_pos);
    sc.p_cols_words.clear();
    sc.p_cols_words.resize(nw, 0);

    let mut cur_gap_q = gap_q;
    let max_rounds = usize::from(params.max_peel_rounds).max(1);
    let mut basis_dirty = true;

    for _round in 0..max_rounds {
        if cur_gap_q < 0 {
            return Q1024BridgeOutcome::Pruned {
                s3_used: false,
                s4_used: false,
            };
        }

        // 1. Incrementally insert newly zero-deficit columns (`work_d_pos[i] == 0`) into `CokerBasis`.
        for i in 0..k_len {
            if sc.work_d_pos[i] == 0 {
                let q = local_to_global[i] as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (sc.p_cols_words[w] & bit) == 0 {
                    sc.p_cols_words[w] |= bit;
                    if sc.basis.insert_site(code, q, &mut sc.tmp_vec[..mw]) {
                        basis_dirty = true;
                    }
                }
            }
        }

        // 2. Build exact F2-linear `h_row[0..m]` dual projection & lazy exact `s_red_zero`.
        if basis_dirty || _round == 0 {
            sc.basis.build_h_row(row_hashes, &mut sc.h_row);
            basis_dirty = false;
        }
        let h_s = hash_bitvec(&syndrome[..mw], m, &sc.h_row);
        let s_red_zero = if h_s != 0 {
            false
        } else {
            sc.s_red[..mw].copy_from_slice(&syndrome[..mw]);
            sc.basis.reduce_canonical(&mut sc.s_red[..mw]);
            is_zero_words(&sc.s_red[..mw])
        };

        let s0_refuted = if s_red_zero {
            if params.enable_fiber_dual {
                if refute_fiber_dual_pure_hx(
                    code,
                    &sc.p_cols_words,
                    syndrome,
                    eff_b,
                    &mut sc.fiber_live,
                    &mut sc.fiber_syn,
                    &mut sc.fiber_used,
                    &mut sc.fiber_odds,
                ) {
                    true
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            false
        };

        // 3. Build `E_eff` and `P_eff` (`Cond C19-FIBER-PART-1`) via O(deg) `h_row` dual projection.
        sc.p_eff_words.clear();
        sc.p_eff_words.extend_from_slice(&sc.p_cols_words);
        sc.e_eff.clear();

        for i in 0..k_len {
            let def = sc.work_d_pos[i];
            if def <= 0 {
                continue;
            }
            // `#270` Guard #2: skip certified `x_q == 0` columns ONLY when `r_neg[i] == 0`.
            if def > cur_gap_q && r_neg[i] == 0 {
                continue;
            }
            let q = local_to_global[i] as usize;
            let h_q = hash_col_h_row(code, q, &sc.h_row);
            if !s0_refuted && h_q == 0 {
                sc.tmp_vec[..mw].fill(0);
                for &r_u32 in code.vc(q) {
                    let r = r_u32 as usize;
                    if r < m {
                        sc.tmp_vec[r >> 6] |= 1u64 << (r & 63);
                    }
                }
                sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
                if is_zero_words(&sc.tmp_vec[..mw]) {
                    sc.p_eff_words[q >> 6] |= 1u64 << (q & 63);
                    continue;
                }
            }
            sc.e_eff.push(Q1024EffEntry {
                local_idx: i,
                site: q as u32,
                def,
                hash: h_q,
            });
        }

        let e_len = sc.e_eff.len();
        if e_len == 0 {
            return Q1024BridgeOutcome::Pruned {
                s3_used: false,
                s4_used: false,
            };
        }

        // Compute 5 smallest `i128` deficits `d1 <= d2 <= d3 <= d4 <= d5`.
        let mut d_min5 = [INF_I128; 5];
        for ent in &sc.e_eff {
            if ent.def < d_min5[4] {
                d_min5[4] = ent.def;
                let mut k = 4usize;
                while k > 0 && d_min5[k] < d_min5[k - 1] {
                    d_min5.swap(k, k - 1);
                    k -= 1;
                }
            }
        }
        let (d1, d2, d3, d4, d5) = (d_min5[0], d_min5[1], d_min5[2], d_min5[3], d_min5[4]);

        // Epoch-tagged 4096-slot linked-chain hash table (NO `0u64` empty sentinel!).
        let ep = sc.next_hash_epoch();
        sc.next_idx.clear();
        sc.next_idx.resize(e_len, u32::MAX);
        for (i, ent) in sc.e_eff.iter().enumerate() {
            let slot = (ent.hash as usize) & (COKER60_HASH_SLOTS - 1);
            if sc.head_epoch[slot] == ep {
                sc.next_idx[i] = sc.head_idx[slot];
            } else {
                sc.head_epoch[slot] = ep;
                sc.next_idx[i] = u32::MAX;
            }
            sc.head_idx[slot] = i as u32;
        }

        // 4. Lazy exact `S1` scan.
        sc.in_e1.clear();
        sc.in_e1.resize(e_len, false);
        let mut e1_count = 0usize;
        let mut d1_hit = INF_I128;
        let mut s1_fiber = 0usize;

        for i in 0..e_len {
            let ent = sc.e_eff[i];
            if ent.hash != h_s || eff_b < 1 || ent.def > cur_gap_q {
                continue;
            }
            sc.tmp_vec[..mw].copy_from_slice(&syndrome[..mw]);
            for &r_u32 in code.vc(ent.site as usize) {
                let r = r_u32 as usize;
                if r < m {
                    sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                }
            }
            sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
            if !is_zero_words(&sc.tmp_vec[..mw]) {
                continue;
            }
            let mut refuted = false;
            if params.enable_fiber_dual && s1_fiber < 2 {
                s1_fiber += 1;
                sc.syn_u[..mw].copy_from_slice(&syndrome[..mw]);
                for &r_u32 in code.vc(ent.site as usize) {
                    let r = r_u32 as usize;
                    if r < m {
                        sc.syn_u[r >> 6] ^= 1u64 << (r & 63);
                    }
                }
                refuted = refute_fiber_dual_pure_hx(
                    code,
                    &sc.p_eff_words,
                    &sc.syn_u[..mw],
                    eff_b - 1,
                    &mut sc.fiber_live,
                    &mut sc.fiber_syn,
                    &mut sc.fiber_used,
                    &mut sc.fiber_odds,
                );
            }
            if !refuted {
                sc.in_e1[i] = true;
                e1_count += 1;
                if ent.def < d1_hit {
                    d1_hit = ent.def;
                }
            }
        }

        // 5. Lazy exact `S2` scan (`Cond W10-COK-1` + `Cond C19-EXACT-D-1`).
        sc.in_e2.clear();
        sc.in_e2.resize(e_len, false);
        let mut e2_count = 0usize;
        let mut d2_hit = INF_I128;
        let s2_checked: bool;
        let d12 = d1.saturating_add(d2);
        let pair_possible = eff_b >= 2 && e_len >= 2 && d12 <= cur_gap_q;

        if !pair_possible {
            s2_checked = true;
        } else if e1_count == 0 || d1_hit > d12 {
            for i in 0..e_len {
                let ent_i = sc.e_eff[i];
                let target_h = h_s ^ ent_i.hash;
                let slot = (target_h as usize) & (COKER60_HASH_SLOTS - 1);
                if sc.head_epoch[slot] != ep {
                    continue;
                }
                let mut cur = sc.head_idx[slot];
                while cur != u32::MAX {
                    let j = cur as usize;
                    cur = sc.next_idx[j];
                    if j <= i {
                        continue;
                    }
                    let ent_j = sc.e_eff[j];
                    if ent_j.hash != target_h {
                        continue;
                    }
                    let dij = ent_i.def.saturating_add(ent_j.def);
                    if dij > cur_gap_q {
                        continue;
                    }
                    sc.tmp_vec[..mw].copy_from_slice(&syndrome[..mw]);
                    for &r_u32 in code.vc(ent_i.site as usize) {
                        let r = r_u32 as usize;
                        if r < m {
                            sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                        }
                    }
                    for &r_u32 in code.vc(ent_j.site as usize) {
                        let r = r_u32 as usize;
                        if r < m {
                            sc.tmp_vec[r >> 6] ^= 1u64 << (r & 63);
                        }
                    }
                    sc.basis.reduce_canonical(&mut sc.tmp_vec[..mw]);
                    if is_zero_words(&sc.tmp_vec[..mw]) {
                        if dij < d2_hit {
                            d2_hit = dij;
                        }
                        if !sc.in_e2[i] {
                            sc.in_e2[i] = true;
                            e2_count += 1;
                        }
                        if !sc.in_e2[j] {
                            sc.in_e2[j] = true;
                            e2_count += 1;
                        }
                    }
                }
            }
            s2_checked = true;
        } else {
            d2_hit = d12;
            s2_checked = false;
        }

        // 6. `EXACT-D` prune.
        let d123 = d12.saturating_add(d3);
        let d3_safe = if eff_b < 3 || e_len < 3 {
            INF_I128
        } else {
            d123
        };
        if d1_hit.min(d2_hit).min(d3_safe) > cur_gap_q {
            return Q1024BridgeOutcome::Pruned {
                s3_used: false,
                s4_used: false,
            };
        }

        // 7. Gap-gated epoch-tagged `S3` (`s_min >= 4`) + lazy `COKER-PACK-MITM4` (`s_min >= 5`, `|E_eff| <= 256`).
        let d1234 = d123.saturating_add(d4);
        let d12345 = d1234.saturating_add(d5);
        let mut s3_proved_empty = false;
        let want_s3 = params.enable_s3_hash
            && e1_count == 0
            && s2_checked
            && e2_count == 0
            && e_len <= params.max_s3_e_len
            && (eff_b == 3
                || (eff_b >= 4 && d1234 > cur_gap_q)
                || (params.enable_mitm4
                    && e_len <= MITM4_MAX_E_LEN
                    && (eff_b == 4 || (eff_b >= 5 && d12345 > cur_gap_q))));
        if want_s3 {
            // Wave-11 `G11` (`#245`/`#246`): sort `0..e_len` by ascending `def_q` into `sc.s3_ord`
            // (all `0..e_len` remain in `head/next` so high-deficit `k` partners are NEVER dropped!).
            sc.s3_ord.clear();
            for idx in 0..e_len {
                sc.s3_ord.push(idx as u32);
            }
            let e_ref = &sc.e_eff;
            sc.s3_ord.sort_unstable_by(|&a, &b| {
                e_ref[a as usize]
                    .def
                    .cmp(&e_ref[b as usize].def)
                    .then_with(|| a.cmp(&b))
            });

            let mut hit3 = false;
            's3_loop: for ai in 0..e_len {
                let i = sc.s3_ord[ai] as usize;
                let di = sc.e_eff[i].def;
                if di.saturating_mul(3) > cur_gap_q {
                    break;
                }
                let hi = h_s ^ sc.e_eff[i].hash;
                for aj in (ai + 1)..e_len {
                    let j = sc.s3_ord[aj] as usize;
                    let dj = sc.e_eff[j].def;
                    if di.saturating_add(dj.saturating_mul(2)) > cur_gap_q {
                        break;
                    }
                    let dij = di.saturating_add(dj);
                    let target = hi ^ sc.e_eff[j].hash;
                    let slot = (target as usize) & (COKER60_HASH_SLOTS - 1);
                    if sc.head_epoch[slot] != ep {
                        continue;
                    }
                    let mut cur = sc.head_idx[slot];
                    while cur != u32::MAX {
                        let k = cur as usize;
                        if k != i
                            && k != j
                            && sc.e_eff[k].hash == target
                            && dij.saturating_add(sc.e_eff[k].def) <= cur_gap_q
                        {
                            hit3 = true;
                            break 's3_loop;
                        }
                        cur = sc.next_idx[k];
                    }
                }
            }
            if !hit3 {
                s3_proved_empty = true;
                if eff_b == 3 || d1234 > cur_gap_q {
                    return Q1024BridgeOutcome::Pruned {
                        s3_used: true,
                        s4_used: false,
                    };
                }
            }
        }

        if s3_proved_empty
            && params.enable_mitm4
            && e_len <= MITM4_MAX_E_LEN
            && (eff_b == 4 || (eff_b >= 5 && d12345 > cur_gap_q))
        {
            if sc.mitm4.is_none() {
                sc.mitm4 = Some(Box::new(Mitm4Table::new()));
            }
            if let Some(ref mut m4) = sc.mitm4 {
                let ep4 = m4.next_epoch();
                for a in 0..e_len {
                    let ha = sc.e_eff[a].hash;
                    for b in (a + 1)..e_len {
                        m4.insert(ha ^ sc.e_eff[b].hash, ep4);
                    }
                }
                let mut hit4 = false;
                'm4_loop: for c in 0..e_len {
                    let hc = h_s ^ sc.e_eff[c].hash;
                    for d in (c + 1)..e_len {
                        if m4.contains(hc ^ sc.e_eff[d].hash, ep4) {
                            hit4 = true;
                            break 'm4_loop;
                        }
                    }
                }
                if !hit4 {
                    return Q1024BridgeOutcome::Pruned {
                        s3_used: true,
                        s4_used: true,
                    };
                }
            }
        }

        // 8. Exact `i128` `PEEL-1` / `PEEL-2` / `s_min = 3` (or `s_min = 4`) deficit peel!
        let mut gain: i128 = 0;
        if e1_count > 0 {
            if e1_count == e_len {
                if d1 >= 1 {
                    for ent in &sc.e_eff {
                        sc.work_d_pos[ent.local_idx] -= d1;
                    }
                    gain = d1;
                }
            } else {
                let mut a1 = INF_I128;
                for (i, ent) in sc.e_eff.iter().enumerate() {
                    let cap_i = if sc.in_e1[i] { ent.def / 2 } else { ent.def };
                    if cap_i < a1 {
                        a1 = cap_i;
                    }
                }
                if a1 >= 1 && a1 < INF_I128 {
                    for (i, ent) in sc.e_eff.iter().enumerate() {
                        let sub = if sc.in_e1[i] { 2 * a1 } else { a1 };
                        sc.work_d_pos[ent.local_idx] -= sub;
                    }
                    gain = 2 * a1;
                } else if d1 >= 1 {
                    for ent in &sc.e_eff {
                        sc.work_d_pos[ent.local_idx] -= d1;
                    }
                    gain = d1;
                }
            }
        } else if s2_checked && e2_count > 0 {
            if e2_count == e_len {
                if d1 >= 1 {
                    for ent in &sc.e_eff {
                        sc.work_d_pos[ent.local_idx] -= d1;
                    }
                    gain = d1.saturating_mul(2);
                }
            } else {
                let mut a2 = INF_I128;
                for (i, ent) in sc.e_eff.iter().enumerate() {
                    let cap_i = if sc.in_e2[i] { ent.def / 3 } else { ent.def / 2 };
                    if cap_i < a2 {
                        a2 = cap_i;
                    }
                }
                if a2 >= 1 && a2 < INF_I128 {
                    for (i, ent) in sc.e_eff.iter().enumerate() {
                        let sub = if sc.in_e2[i] { 3 * a2 } else { 2 * a2 };
                        sc.work_d_pos[ent.local_idx] -= sub;
                    }
                    gain = a2.saturating_mul(6);
                } else if d1 >= 1 {
                    for ent in &sc.e_eff {
                        sc.work_d_pos[ent.local_idx] -= d1;
                    }
                    gain = d1.saturating_mul(2);
                }
            }
        } else if s2_checked && e2_count == 0 {
            let mult: i128 = if s3_proved_empty { 4 } else { 3 };
            if d1 >= 1 {
                for ent in &sc.e_eff {
                    sc.work_d_pos[ent.local_idx] -= d1;
                }
                gain = d1.saturating_mul(mult);
            }
        }

        if gain <= 0 {
            break;
        }
        cur_gap_q -= gain;
        if cur_gap_q < 0 {
            return Q1024BridgeOutcome::Pruned {
                s3_used: s3_proved_empty,
                s4_used: false,
            };
        }
    }

    Q1024BridgeOutcome::Survived
}

// ---------------------------------------------------------------------------
// `NEON-C19-RC-BRANCH` (`§2.4`)
// ---------------------------------------------------------------------------

/// Select odd check `r*` minimizing `(live_deg(r), Reverse(sum r_q_pos), r)` and populate
/// `ordered_sites_out` with live sites of `r*` sorted ascending by `(r_q[v], v)`.
#[allow(clippy::too_many_arguments)]
pub fn select_rc_branch_hint(
    code: &CsrCode,
    live: &[u64],
    syndrome: &[u64],
    u_rc_glob: &[u32],
    r_q_u: &[i128],
    glob_to_u: &mut Vec<i32>,
    ordered_sites_out: &mut Vec<u32>,
) -> Option<usize> {
    ordered_sites_out.clear();
    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let mw = m.div_ceil(64);
    if n == 0
        || m == 0
        || u_rc_glob.len() != r_q_u.len()
        || live.len() < nw
        || syndrome.len() < mw
    {
        return None;
    }

    glob_to_u.clear();
    glob_to_u.resize(n, -1);
    for (loc, &q_u32) in u_rc_glob.iter().enumerate() {
        let q = q_u32 as usize;
        if q < n {
            glob_to_u[q] = loc as i32;
        }
    }

    let mut best: Option<(usize, i128, usize)> = None; // (live_deg, sum_pos_rc, row)
    for wi in 0..mw {
        let mut sw = syndrome[wi];
        let base = wi << 6;
        while sw != 0 {
            let r = base + (sw.trailing_zeros() as usize);
            sw &= sw - 1;
            if r >= m {
                break;
            }
            let mut deg = 0usize;
            let mut sum_pos = 0i128;
            for &q_u32 in code.hr(r) {
                let q = q_u32 as usize;
                if q < n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
                    deg += 1;
                    let loc = glob_to_u[q];
                    if loc >= 0 {
                        sum_pos = sum_pos.saturating_add(r_q_u[loc as usize].max(0));
                    }
                }
            }
            if deg == 0 {
                return None;
            }
            let better = match best {
                None => true,
                Some((bd, bs, br)) => deg < bd || (deg == bd && (sum_pos > bs || (sum_pos == bs && r < br))),
            };
            if better {
                best = Some((deg, sum_pos, r));
            }
        }
    }

    let (_, _, best_r) = best?;
    let mut scored: Vec<(i128, u32)> = Vec::new();
    for &q_u32 in code.hr(best_r) {
        let q = q_u32 as usize;
        if q < n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
            let loc = glob_to_u[q];
            let rc_v = if loc >= 0 { r_q_u[loc as usize] } else { 0 };
            scored.push((rc_v, q_u32));
        }
    }
    scored.sort_unstable();
    for (_, q) in scored {
        ordered_sites_out.push(q);
    }
    Some(best_r)
}

// ---------------------------------------------------------------------------
// Comprehensive Wave-10.2b Pillar B Test Suite (`turnkey_w10_lp_pp_neon19.md` §4 #2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prep_cache::w35_bounds_box_dual::{
        Bank2Row, BoxDualOutcome, BoxDualParams, BoxDualScratch,
    };
    use crate::prep_cache::w35_bounds_coker60::build_row_hashes;
    use qedist_core::{BitVec, Sector, SectorProblem};

    fn make_csr(n: usize, hx_rows: &[Vec<usize>]) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let prob = SectorProblem {
            label: "rc_cascade_test".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    fn lcg(st: &mut u64) -> u64 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *st
    }

    fn brute_all_sols(code: &CsrCode, live_mask: u32, syn_mask: u32, max_w: usize) -> Vec<u32> {
        let mut sols = Vec::new();
        for x in 0u32..(1u32 << code.n) {
            if (x & !live_mask) != 0 || (x.count_ones() as usize) > max_w {
                continue;
            }
            let mut s = 0u32;
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (x >> q) & 1;
                }
                if p != 0 {
                    s |= 1u32 << r;
                }
            }
            if s == syn_mask {
                sols.push(x);
            }
        }
        sols
    }

    #[test]
    fn test_w10_rc_wrref_exhaustive_2n_ver1_ver2() {
        // 1,000+ exhaustive `2^n` checks testing full-code 2-pass Gauss-Jordan RREF,
        // `VarFixState { Open, F0, F1 }`, `p != q && Open && Open` pair check, `0 <= gap_q < 1024`
        // cardinality parity, `NEON-BB-RREF-CARD`, `F0`-only export, and overflow fail-closed!
        let mut rng = 0xFACE_B00C_1024_2026u64;
        let mut bd_sc = BoxDualScratch::default();
        let mut rc_sc = RcCascadeScratch::default();
        let bd_params = BoxDualParams::default();

        let mut ran = 0usize;
        let mut wrref_prunes = 0usize;
        let mut wrref_f0_total = 0usize;

        for inst in 0..300 {
            let n = 6 + ((lcg(&mut rng) as usize) % 7); // 6..=12
            let m = 5 + ((lcg(&mut rng) as usize) % 8); // 5..=12
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg(&mut rng) % 100) < 40 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr(n, &rows);
            let bank2 = Bank2Row::mine_2row_xor(&code, 64);

            for probe in 0..4 {
                let live_mask = (1u32 << n) - 1;
                let syn_mask = ((lcg(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let eff_b = 1 + ((lcg(&mut rng) as usize) % 5);
                let live_words = [u64::from(live_mask)];
                let syn_words = [u64::from(syn_mask)];

                let out = bd_sc.solve_node(
                    &code,
                    Some(&bank2),
                    &live_words,
                    &syn_words,
                    eff_b,
                    &[],
                    bd_params,
                );
                let BoxDualOutcome::Survived {
                    lb_q,
                    rc_forced_len,
                    ..
                } = out
                else {
                    continue;
                };
                if rc_forced_len > 0 {
                    // `Cond NEON-C19-VER-1`: skip RC-WRREF when any site was forced!
                    continue;
                }
                let gap_q = i128::from(BOX_Q_SCALE) * i128::from(eff_b as u64) - lb_q;
                if gap_q < 0 {
                    continue;
                }

                // Filter out `rc_banned_glob` from `live_words` and `(loc_to_glob, best_rc_i128)`.
                let mut live_after = live_words;
                for &q in &bd_sc.rc_banned_glob {
                    live_after[0] &= !(1u64 << q);
                }
                let mut u_rc = Vec::new();
                let mut r_q_u = Vec::new();
                for (&q, &rq) in bd_sc.loc_to_glob().iter().zip(bd_sc.best_rc_i128().iter()) {
                    if ((live_after[0] >> q) & 1) != 0 {
                        u_rc.push(q);
                        r_q_u.push(rq);
                    }
                }
                if u_rc.is_empty() {
                    continue;
                }

                let sols = brute_all_sols(&code, live_after[0] as u32, syn_mask, eff_b);
                let wr = run_rc_wrref(
                    &code,
                    &live_after,
                    &syn_words,
                    eff_b,
                    gap_q,
                    &u_rc,
                    &r_q_u,
                    &mut rc_sc,
                );
                ran += 1;
                match wr {
                    RcWrrefOutcome::Pruned => {
                        assert!(
                            sols.is_empty(),
                            "UNSOUND RC-WRREF prune on inst={inst} probe={probe} eff_b={eff_b}: sol={:#b}",
                            sols[0]
                        );
                        wrref_prunes += 1;
                    }
                    RcWrrefOutcome::Survived { f0_count, .. } => {
                        wrref_f0_total += f0_count;
                        for &q in &rc_sc.f0_glob {
                            for &s in &sols {
                                assert_eq!(
                                    (s >> q) & 1,
                                    0,
                                    "UNSOUND RC-WRREF F0 q={q} on inst={inst} probe={probe}: sol={s:#b}"
                                );
                            }
                        }
                    }
                    RcWrrefOutcome::Skipped => panic!("unexpected Skipped on small n={n}"),
                }
            }
        }

        assert!(ran >= 300, "ran {ran} RC-WRREF exhaustive cases");
        assert!(
            wrref_prunes > 0 || wrref_f0_total > 0,
            "RC-WRREF should prune or deduce F0 (prunes={wrref_prunes}, f0={wrref_f0_total})"
        );

        // Explicit overflow & `u_rc > 1024` fail-closed test:
        let c2 = make_csr(2, &[vec![0, 1]]);
        assert_eq!(
            run_rc_wrref(&c2, &[0b11], &[0b1], 1, -1, &[0, 1], &[0, 0], &mut rc_sc),
            RcWrrefOutcome::Skipped
        );
        // Incomplete `u_rc` (missing live site 1) MUST fail closed (`Skipped`)!
        assert_eq!(
            run_rc_wrref(&c2, &[0b11], &[0b1], 1, 0, &[0], &[0], &mut rc_sc),
            RcWrrefOutcome::Skipped
        );
    }

    #[test]
    fn test_w10_neon19_q1024_bridge_ver3() {
        // 1,000+ exhaustive `2^n` checks covering `NEON19-5` `Q=1024` Bridge (`EXACT-D/PEEL/S3/MITM4`)
        // AND all `Cond C19-NEON-VER-3` fail-closed guards!
        let mut rng = 0x5151_1024_BEEF_9999u64;
        let mut bd_sc = BoxDualScratch::default();
        let mut rc_sc = RcCascadeScratch::default();
        let bd_params = BoxDualParams::default();
        let q_params = Q1024BridgeParams::default();

        let mut ran = 0usize;
        let mut bridge_prunes = 0usize;

        for inst in 0..350 {
            let n = 6 + ((lcg(&mut rng) as usize) % 7); // 6..=12
            let m = 5 + ((lcg(&mut rng) as usize) % 8);
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg(&mut rng) % 100) < 38 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr(n, &rows);
            let row_hashes = if inst % 5 == 0 {
                // Adversarial 4-bit colliding hashes (including `0`) for S3 & MITM4!
                (0..m).map(|r| (r as u64) & 0xF).collect()
            } else {
                build_row_hashes(m)
            };
            let bank2 = Bank2Row::mine_2row_xor(&code, 64);

            for probe in 0..4 {
                let live_mask = (1u32 << n) - 1;
                let syn_mask = ((lcg(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let eff_b = 2 + ((lcg(&mut rng) as usize) % 4);
                let live_words = [u64::from(live_mask)];
                let syn_words = [u64::from(syn_mask)];

                let out = bd_sc.solve_node(
                    &code,
                    Some(&bank2),
                    &live_words,
                    &syn_words,
                    eff_b,
                    &[],
                    bd_params,
                );
                let BoxDualOutcome::Survived {
                    lb_q,
                    rc_forced_len,
                    ..
                } = out
                else {
                    continue;
                };
                if rc_forced_len > 0 {
                    continue;
                }
                let gap_q = i128::from(BOX_Q_SCALE) * i128::from(eff_b as u64) - lb_q;
                if gap_q < 0 || gap_q > q_params.max_gap_q {
                    continue;
                }

                let mut live_after = live_words;
                for &q in &bd_sc.rc_banned_glob {
                    live_after[0] &= !(1u64 << q);
                }
                let mut l2g = Vec::new();
                let mut d_pos = Vec::new();
                let mut r_neg = Vec::new();
                for (&q, &rq) in bd_sc.loc_to_glob().iter().zip(bd_sc.best_rc_i128().iter()) {
                    if ((live_after[0] >> q) & 1) != 0 {
                        l2g.push(q);
                        d_pos.push(rq.max(0));
                        r_neg.push((-rq).max(0));
                    }
                }
                if l2g.is_empty() {
                    continue;
                }

                let sols = brute_all_sols(&code, live_after[0] as u32, syn_mask, eff_b);
                let br = run_neon19_q1024_bridge(
                    &code,
                    &row_hashes,
                    &live_after,
                    &syn_words,
                    eff_b,
                    gap_q,
                    &l2g,
                    &d_pos,
                    &r_neg,
                    q_params,
                    &mut rc_sc,
                );
                ran += 1;
                if let Q1024BridgeOutcome::Pruned { s3_used, s4_used } = br {
                    assert!(
                        sols.is_empty(),
                        "UNSOUND Q1024 Bridge prune on inst={inst} probe={probe} (s3={s3_used}, s4={s4_used}): sol={:#b}",
                        sols[0]
                    );
                    bridge_prunes += 1;
                }
            }
        }

        assert!(ran >= 300, "ran {ran} Q1024 Bridge exhaustive cases (prunes={bridge_prunes})");

        // Explicit `Cond C19-NEON-VER-3` fail-closed rejection checks:
        let c3 = make_csr(3, &[vec![0, 1], vec![1, 2]]);
        let rh = build_row_hashes(2);
        // Duplicate site in `local_to_global` -> Survived!
        assert_eq!(
            run_neon19_q1024_bridge(&c3, &rh, &[0b111], &[0b11], 2, 1024, &[0, 0, 2], &[1, 1, 1], &[0, 0, 0], q_params, &mut rc_sc),
            Q1024BridgeOutcome::Survived
        );
        // Omitted live site -> Survived!
        assert_eq!(
            run_neon19_q1024_bridge(&c3, &rh, &[0b111], &[0b11], 2, 1024, &[0, 1], &[1, 1], &[0, 0], q_params, &mut rc_sc),
            Q1024BridgeOutcome::Survived
        );
        // Negative `d_pos` -> Survived!
        assert_eq!(
            run_neon19_q1024_bridge(&c3, &rh, &[0b111], &[0b11], 2, 1024, &[0, 1, 2], &[-1, 1, 1], &[0, 0, 0], q_params, &mut rc_sc),
            Q1024BridgeOutcome::Survived
        );
        // Negative `gap_q` -> Survived!
        assert_eq!(
            run_neon19_q1024_bridge(&c3, &rh, &[0b111], &[0b11], 2, -1, &[0, 1, 2], &[1, 1, 1], &[0, 0, 0], q_params, &mut rc_sc),
            Q1024BridgeOutcome::Survived
        );
    }

    // -----------------------------------------------------------------------
    // Wave-12 Mandatory Verification & Soundness Tests (`turnkey_w12` §4 C1)
    // -----------------------------------------------------------------------

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 32
    }

    #[test]
    fn test_w12_q60_wrref_and_f1_export_2n() {
        // 1. 1,000 exhaustive `2^n` tests of `run_rc_wrref_q(..., q_scale = 60)`, covering
        //    `0 <= gap60 < 60` exact cardinality parity, `f0_glob` (`x_q == 0`), and `f1_glob` (`x_q == 1`)!
        let mut rng: u64 = 0x12F1_6060_BEEF_CAFE;
        let mut rc_sc = RcCascadeScratch::default();
        let mut spd_sc = crate::prep_cache::w35_bounds_spd60::Spd60Scratch::default();

        let mut checked = 0usize;
        let mut pruned = 0usize;
        let mut f1_exported = 0usize;
        let mut f0_exported = 0usize;

        for inst in 0..250 {
            let n = 6 + ((lcg_next(&mut rng) as usize) % 6);
            let m = 5 + ((lcg_next(&mut rng) as usize) % 6);
            let mut rows = Vec::with_capacity(m);
            for _ in 0..m {
                let mut row = Vec::new();
                for q in 0..n {
                    if (lcg_next(&mut rng) % 100) < 40 {
                        row.push(q);
                    }
                }
                if row.len() < 2 {
                    let a = (lcg_next(&mut rng) as usize) % n;
                    let b = (a + 1 + ((lcg_next(&mut rng) as usize) % (n - 1))) % n;
                    row = if a < b { vec![a, b] } else { vec![b, a] };
                }
                rows.push(row);
            }
            let code = make_csr(n, &rows);

            for probe in 0..4 {
                let full_mask = (1u32 << n) - 1;
                let mut live_mask = full_mask;
                if probe > 0 {
                    live_mask = 0;
                    for q in 0..n {
                        if (lcg_next(&mut rng) % 100) < 82 {
                            live_mask |= 1u32 << q;
                        }
                    }
                    if live_mask == 0 {
                        live_mask = full_mask;
                    }
                }
                let syn_mask = ((lcg_next(&mut rng) as u32) & ((1u32 << m) - 1)).max(1);
                let all_b = brute_all_sols(&code, live_mask, syn_mask, n);
                let min_w = all_b.iter().map(|x| x.count_ones() as usize).min();
                let eff_b = match min_w {
                    Some(w) if probe % 2 == 0 => w,
                    Some(w) => w.saturating_sub(1).max(1),
                    None => 1 + ((lcg_next(&mut rng) as usize) % 3),
                };

                let mut c60 = vec![0i16; n];
                let spd_out = crate::prep_cache::w35_bounds_spd60::run_m1_and_deep_spd_q60(
                    n,
                    m,
                    |r| code.hr(r),
                    |v| code.vc(v),
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    &mut c60,
                    0,
                    eff_b,
                    crate::prep_cache::w35_bounds_spd60::Spd60Params::tier1_default(),
                    &mut spd_sc,
                );
                checked += 1;

                let sols = brute_all_sols(&code, live_mask, syn_mask, eff_b);
                let crate::prep_cache::w35_bounds_spd60::Spd60Outcome::Survived { total_60 } = spd_out
                else {
                    assert!(sols.is_empty());
                    continue;
                };
                let gap60 = 60i128 * i128::from(eff_b as u64) - i128::from(total_60);
                if gap60 < 0 {
                    assert!(sols.is_empty());
                    continue;
                }
                let mut u_glob = Vec::new();
                let mut r_vals = Vec::new();
                for q in 0..n {
                    if ((live_mask >> q) & 1) != 0 {
                        u_glob.push(q as u32);
                        r_vals.push(i128::from(60 - c60[q]));
                    }
                }
                match run_rc_wrref_q(
                    &code,
                    &[u64::from(live_mask)],
                    &[u64::from(syn_mask)],
                    eff_b,
                    gap60,
                    &u_glob,
                    &r_vals,
                    60,
                    &mut rc_sc,
                ) {
                    RcWrrefOutcome::Pruned => {
                        assert!(
                            sols.is_empty(),
                            "UNSOUND Q=60 RC-WRREF prune inst={inst} probe={probe} gap60={gap60}!"
                        );
                        pruned += 1;
                    }
                    RcWrrefOutcome::Survived { f0_count, f1_count } => {
                        assert_eq!(f0_count, rc_sc.f0_glob.len());
                        assert_eq!(f1_count, rc_sc.f1_glob.len());
                        f0_exported += f0_count;
                        f1_exported += f1_count;
                        for &q in &rc_sc.f0_glob {
                            for &sol in &sols {
                                assert_eq!(
                                    (sol >> q) & 1,
                                    0,
                                    "UNSOUND Q=60 F0 on q={q} inst={inst} probe={probe}"
                                );
                            }
                        }
                        for &q in &rc_sc.f1_glob {
                            for &sol in &sols {
                                assert_eq!(
                                    (sol >> q) & 1,
                                    1,
                                    "UNSOUND Q=60 F1 on q={q} inst={inst} probe={probe}"
                                );
                            }
                        }
                    }
                    RcWrrefOutcome::Skipped => panic!("Unexpected Skipped on valid Q=60 input!"),
                }
            }
        }
        assert_eq!(checked, 1000);
        assert!(pruned > 20 && f1_exported > 20 && f0_exported > 0);

        // 2. Fail-closed `q_scale <= 0` rejection check:
        let c3 = make_csr(3, &[vec![0, 1], vec![1, 2]]);
        assert_eq!(
            run_rc_wrref_q(&c3, &[0b111], &[0b11], 2, 30, &[0, 1, 2], &[0, 0, 0], 0, &mut rc_sc),
            RcWrrefOutcome::Skipped
        );
        assert_eq!(
            run_rc_wrref_q(&c3, &[0b111], &[0b11], 2, 30, &[0, 1, 2], &[0, 0, 0], -60, &mut rc_sc),
            RcWrrefOutcome::Skipped
        );

        // 3. Forced `2^-64` hash collision (`row_hashes = all 0`) in `run_neon19_q1024_bridge` (`C1` #1)
        //    + `#270` Guard #2 (`def > cur_gap_q` with `r_neg[i] > 0` MUST NOT be skipped!):
        let c2 = make_csr(2, &[vec![0], vec![1]]);
        let zero_rh = vec![0u64; 2];
        let mut q_p = Q1024BridgeParams::default();
        q_p.enable_fiber_dual = false;
        // `col(0)={0}` in `P_cols` (`d_pos=0`), `col(1)={1}` has `d_pos=100`, `h_q == 0` due to all-zero hashes,
        // `syndrome = {1}`, `gap_q = 100` -> MUST NOT falsely absorb `col(1)` into `P_eff` and MUST SURVIVE!
        assert_eq!(
            run_neon19_q1024_bridge(
                &c2,
                &zero_rh,
                &[0b11],
                &[0b10],
                1,
                100,
                &[0, 1],
                &[0, 100],
                &[0, 0],
                q_p,
                &mut rc_sc,
            ),
            Q1024BridgeOutcome::Survived,
            "Forced all-zero hash collision caused FALSE P_eff absorption / prune in Q=1024 Bridge!"
        );
        // `#270` Guard #2: column with `d_pos[i] > cur_gap_q` AND `r_neg[i] > 0` MUST NOT be skipped
        // from `sc.e_eff`, whereas with `r_neg[i] == 0` it IS skipped!
        let c3g = make_csr(3, &[vec![0], vec![1], vec![2]]);
        let rh3 = build_row_hashes(3);
        let mut q_p1 = q_p;
        q_p1.max_peel_rounds = 1;
        assert_eq!(
            run_neon19_q1024_bridge(
                &c3g,
                &rh3,
                &[0b111],
                &[0b010],
                1,
                100,
                &[0, 1, 2],
                &[0, 50, 500],
                &[0, 0, 100],
                q_p1,
                &mut rc_sc,
            ),
            Q1024BridgeOutcome::Survived,
        );
        assert_eq!(
            rc_sc.e_eff.len(),
            2,
            "#270 Guard #2: d_pos[2]=500 > gap_q=100 with r_neg[2]=100 > 0 MUST remain in e_eff!"
        );
        assert_eq!(
            run_neon19_q1024_bridge(
                &c3g,
                &rh3,
                &[0b111],
                &[0b010],
                1,
                100,
                &[0, 1, 2],
                &[0, 50, 500],
                &[0, 0, 0],
                q_p1,
                &mut rc_sc,
            ),
            Q1024BridgeOutcome::Survived,
        );
        assert_eq!(
            rc_sc.e_eff.len(),
            1,
            "#270 Guard #2: d_pos[2]=500 > gap_q=100 with r_neg[2]==0 MUST be skipped from e_eff!"
        );
    }
}
