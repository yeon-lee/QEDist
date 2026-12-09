//! Wave 31 `W31-B1` (`--w31-mitm68` / `+w31mitm68`):
//! RC4-Shifted Balanced Split-Half, Slack-1 Dual-Mode & Small-Alive Subset-Sum Tail MITM (`B = 4..8`).
//!
//! Three unified, zero-alloc L1d/L2-resident (`~48 KiB`, NO 8 MiB `Col2Map`) exact engines
//! supporting all codes up to `n <= 65535` (including `bb_2880`):
//! 1. **Engine 1A (`slack == 0`, `p == B_eff`):** RC4-shifted (`rc4[q] = 4 - load4[q]`) optimal
//!    balanced-product split-half MITM (`O(2^p <= 128)` exact split).
//! 2. **Engine 1B (`slack == 1`, `p == B_eff - 1`, `B_eff in 5..=8`):**
//!    - Exact weight-`p` check (with Lemma B1.1 `-4` RC4 shift) +
//!    - Exact weight-`(p + 1)` dual-mode MITM (Mode I: `O(1)` `Col1Map` probe; Mode II: small-`E_elig`
//!      absorbed MITM), excluding `⋃_{i=1}^p C_i` from `e` (hitting an odd check twice is invalid!).
//! 3. **Engine 1C (Small-Alive Direct Subset-Sum MITM, `|A_elig| <= 36`, `B_eff in 4..=8`):**
//!    - Enumerates ALL `0..=min(|A_L|, B_eff)` and `0..=min(|A_R|, B_eff)` subsets (never missing
//!      unbalanced `(4, 2)` splits!) gated by exact DP counts (`cnt_L <= 2048 && cnt_R <= 4096`)
//!      with weight-adjusted Lemma B1.1 RC4 bound `rc_L + rc_R + 4*(B_eff - tot_len) <= g4`.
//!
//! Soundness contract:
//! - Never prunes on table overflow or credit exhaustion (`Continue` only).
//! - Never stops scanning hash / `Col1Map` buckets on trivial stabilizer hits (bumps `state.hom_dep_events`).
//! - Bit-exact restoration of `state.syndrome`, `state.syn_nonempty`, and `state.sw` on ALL exits.
//! - 100% pure portable Rust, scalar, deterministic (`nodes(T) == nodes(1)`, 5-ISA `gisa` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::a3::{flip_syndrome_only, try_nontrivial_witness, Col1Map};
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

const BUCKETS: usize = 4096;
const BUCKET_MASK: usize = BUCKETS - 1;
const LEFT_MAX: usize = 2048;
const RIGHT_CREDITS: usize = 4096;
const MAX_PACK: usize = 8;
const SMALL_ALIVE_MAX: usize = 36;
const NIL: u16 = u16::MAX;

#[derive(Clone, Copy, Default)]
struct LeftRec {
    hash: u64,
    next: u16,
    rc_tilde: u8,
    len: u8,
    sites: [u16; 4],
    mask: u32,
}

struct Mitm68Scratch {
    heads: Vec<u16>,
    head_epoch: Vec<u32>,
    table_epoch: u32,
    recs: Vec<LeftRec>,
    rc4: Vec<u8>,
    elig_mark: Vec<u32>,
    pack_mark: Vec<u32>,
    site_epoch: u32,
    alive_elig: Vec<u32>,
    unsat_rows: Vec<(usize, u16, u8)>,
    pack_rows: [Vec<(u16, u8)>; MAX_PACK],
    shifted_rows: [Vec<(u16, u8)>; MAX_PACK],
    e_elig: Vec<(u16, u8)>,
}

impl Default for Mitm68Scratch {
    fn default() -> Self {
        Self {
            heads: Vec::new(),
            head_epoch: Vec::new(),
            table_epoch: 0,
            recs: Vec::new(),
            rc4: Vec::new(),
            elig_mark: Vec::new(),
            pack_mark: Vec::new(),
            site_epoch: 0,
            alive_elig: Vec::new(),
            unsat_rows: Vec::new(),
            pack_rows: std::array::from_fn(|_| Vec::new()),
            shifted_rows: std::array::from_fn(|_| Vec::new()),
            e_elig: Vec::new(),
        }
    }
}

impl Mitm68Scratch {
    #[inline]
    fn ensure_n(&mut self, n: usize) {
        if self.rc4.len() < n {
            self.rc4.resize(n, 0);
            self.elig_mark.resize(n, 0);
            self.pack_mark.resize(n, 0);
        }
    }

    #[inline]
    fn ensure_table(&mut self) {
        if self.heads.is_empty() {
            self.heads = vec![NIL; BUCKETS];
            self.head_epoch = vec![0; BUCKETS];
            self.recs = Vec::with_capacity(LEFT_MAX);
        }
    }

    #[inline(always)]
    fn reset_table(&mut self) {
        self.ensure_table();
        self.recs.clear();
        self.table_epoch = self.table_epoch.wrapping_add(1);
        if self.table_epoch == 0 {
            self.head_epoch.fill(0);
            self.table_epoch = 1;
        }
    }

    #[inline(always)]
    fn next_site_epoch(&mut self, _n: usize) -> u32 {
        self.site_epoch = self.site_epoch.wrapping_add(1);
        if self.site_epoch == 0 {
            self.elig_mark.fill(0);
            self.pack_mark.fill(0);
            self.site_epoch = 1;
        }
        self.site_epoch
    }

    #[inline(always)]
    fn bucket_of(h: u64) -> usize {
        let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((z ^ (z >> 27)) as usize) & BUCKET_MASK
    }

    #[inline(always)]
    fn insert_rec(&mut self, mut rec: LeftRec) -> bool {
        if self.recs.len() >= LEFT_MAX {
            return false;
        }
        let b = Self::bucket_of(rec.hash);
        let idx = self.recs.len() as u16;
        let head = if self.head_epoch[b] == self.table_epoch {
            self.heads[b]
        } else {
            self.head_epoch[b] = self.table_epoch;
            NIL
        };
        rec.next = head;
        self.heads[b] = idx;
        self.recs.push(rec);
        true
    }

    #[inline(always)]
    fn bucket_head(&self, h: u64) -> u16 {
        let b = Self::bucket_of(h);
        if self.head_epoch[b] == self.table_epoch {
            self.heads[b]
        } else {
            NIL
        }
    }
}

thread_local! {
    static MITM68_SCRATCH: RefCell<Mitm68Scratch> = RefCell::new(Mitm68Scratch::default());
}

enum PackOutcome {
    Witness(Witness),
    Prune(PruneReason),
    Defer,
}

#[inline(always)]
fn verify_candidate(code: &CsrCode, state: &mut SearchState, sites: &[usize]) -> Option<Witness> {
    for &q in sites {
        flip_syndrome_only(code, state, q);
    }
    let mut wit = None;
    let mut trivial = false;
    if state.sw == 0 {
        wit = try_nontrivial_witness(code, state, sites);
        if wit.is_none() {
            trivial = true;
        }
    }
    for &q in sites {
        flip_syndrome_only(code, state, q);
    }
    if trivial {
        state.hom_dep_events = state.hom_dep_events.wrapping_add(1);
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    wit
}

/// Optimal balanced split of `p` rows (`2 <= p <= 8`) into `L` (`|L| = p / 2`) and `R` (`p - |L|`)
/// minimizing `(max(prod_L, prod_R), prod_L + prod_R)`.
#[inline]
fn optimal_balanced_split(lens: &[usize], p: usize) -> ([usize; 4], usize, [usize; 4], usize) {
    let k_l = p / 2;
    let mut best_mask = (1usize << k_l) - 1;
    let mut best_max = u64::MAX;
    let mut best_sum = u64::MAX;
    for mask in 0usize..(1usize << p) {
        if mask.count_ones() as usize != k_l {
            continue;
        }
        let mut prod_l = 1u64;
        let mut prod_r = 1u64;
        for i in 0..p {
            let l = lens[i] as u64;
            if (mask & (1usize << i)) != 0 {
                prod_l = prod_l.saturating_mul(l);
            } else {
                prod_r = prod_r.saturating_mul(l);
            }
        }
        let mx = prod_l.max(prod_r);
        let sm = prod_l.saturating_add(prod_r);
        if mx < best_max || (mx == best_max && sm < best_sum) {
            best_max = mx;
            best_sum = sm;
            best_mask = mask;
        }
    }
    let mut left = [0usize; 4];
    let mut right = [0usize; 4];
    let mut li = 0usize;
    let mut ri = 0usize;
    for i in 0..p {
        if (best_mask & (1usize << i)) != 0 {
            left[li] = i;
            li += 1;
        } else {
            right[ri] = i;
            ri += 1;
        }
    }
    (left, li, right, ri)
}

/// Count exact valid tuples in `rows[idxs[..k]]` with shifted RC sum `<= g_lim`, stopping above `cap`.
fn count_pack_tuples(
    rows: &[Vec<(u16, u8)>; MAX_PACK],
    idxs: &[usize],
    g_lim: u8,
    cap: usize,
) -> usize {
    fn dfs(
        rows: &[Vec<(u16, u8)>; MAX_PACK],
        idxs: &[usize],
        depth: usize,
        rc: u8,
        g_lim: u8,
        cap: usize,
        cnt: &mut usize,
    ) {
        if *cnt > cap {
            return;
        }
        if depth == idxs.len() {
            *cnt += 1;
            return;
        }
        for &(_, dr) in &rows[idxs[depth]] {
            let nr = rc + dr;
            if nr > g_lim {
                break; // `rows` sorted ascending by `dr`
            }
            dfs(rows, idxs, depth + 1, nr, g_lim, cap, cnt);
            if *cnt > cap {
                return;
            }
        }
    }
    let mut cnt = 0usize;
    dfs(rows, idxs, 0, 0, g_lim, cap, &mut cnt);
    cnt
}

/// Populate `sc.recs` (and optionally hash buckets) with all valid tuples from `shifted_rows[idxs[..k]]`.
/// Returns `false` if `LEFT_MAX` would be exceeded.
fn fill_left_pack(
    sc: &mut Mitm68Scratch,
    col_hash: &[u64],
    idxs: &[usize],
    g_lim: u8,
    into_hash: bool,
) -> bool {
    if into_hash {
        sc.reset_table();
    } else {
        sc.recs.clear();
    }
    let k = idxs.len();
    let mut cur_sites = [0u16; 4];

    fn dfs(
        sc: &mut Mitm68Scratch,
        col_hash: &[u64],
        idxs: &[usize],
        depth: usize,
        k: usize,
        cur_hash: u64,
        cur_rc: u8,
        g_lim: u8,
        into_hash: bool,
        cur_sites: &mut [u16; 4],
    ) -> bool {
        if depth == k {
            let rec = LeftRec {
                hash: cur_hash,
                next: NIL,
                rc_tilde: cur_rc,
                len: k as u8,
                sites: *cur_sites,
                mask: 0,
            };
            return if into_hash {
                sc.insert_rec(rec)
            } else if sc.recs.len() < LEFT_MAX {
                sc.recs.push(rec);
                true
            } else {
                false
            };
        }
        let row_idx = idxs[depth];
        let row_len = sc.shifted_rows[row_idx].len();
        for pos in 0..row_len {
            let (q_u16, dr) = sc.shifted_rows[row_idx][pos];
            let nr = cur_rc + dr;
            if nr > g_lim {
                break;
            }
            cur_sites[depth] = q_u16;
            let nh = cur_hash ^ col_hash[q_u16 as usize];
            if !dfs(
                sc,
                col_hash,
                idxs,
                depth + 1,
                k,
                nh,
                nr,
                g_lim,
                into_hash,
                cur_sites,
            ) {
                return false;
            }
        }
        true
    }

    dfs(
        sc,
        col_hash,
        idxs,
        0,
        k,
        0,
        0,
        g_lim,
        into_hash,
        &mut cur_sites,
    )
}

/// Engine 1A: RC4-shifted balanced split-pack MITM for exact weight `p` (`1 <= p <= 8`).
fn run_exact_pack(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut Mitm68Scratch,
    wt: usize,
    p: usize,
    g4_limit: u8,
    used_dual: bool,
) -> PackOutcome {
    if code.parity.even && ((wt + p) & 1) != 0 {
        return PackOutcome::Prune(PruneReason::Even);
    }

    let mut sum_min = 0i32;
    let mut row_mins = [0u8; MAX_PACK];
    for i in 0..p {
        if sc.pack_rows[i].is_empty() {
            return PackOutcome::Prune(PruneReason::Fractional);
        }
        let m = if used_dual {
            sc.pack_rows[i].iter().map(|&(_, r)| r).min().unwrap_or(0)
        } else {
            0
        };
        row_mins[i] = m;
        sum_min += i32::from(m);
    }
    let g_tilde_i32 = if used_dual {
        i32::from(g4_limit) - sum_min
    } else {
        0
    };
    if g_tilde_i32 < 0 {
        return PackOutcome::Prune(PruneReason::Fractional);
    }
    let g_tilde = g_tilde_i32 as u8;

    let mut lens = [0usize; MAX_PACK];
    for i in 0..p {
        sc.shifted_rows[i].clear();
        let m = row_mins[i];
        for &(q_u16, rc) in &sc.pack_rows[i] {
            let dr = if used_dual { rc - m } else { 0 };
            if dr <= g_tilde {
                sc.shifted_rows[i].push((q_u16, dr));
            }
        }
        if sc.shifted_rows[i].is_empty() {
            return PackOutcome::Prune(PruneReason::Fractional);
        }
        sc.shifted_rows[i].sort_unstable_by_key(|&(q, dr)| (dr, q));
        lens[i] = sc.shifted_rows[i].len();
    }

    let cur_hash = state.syn_hash;
    if p == 1 {
        for pos in 0..sc.shifted_rows[0].len() {
            let (q_u16, _) = sc.shifted_rows[0][pos];
            let q = q_u16 as usize;
            if code.col_syn_hash[q] == cur_hash {
                if let Some(wit) = verify_candidate(code, state, &[q]) {
                    return PackOutcome::Witness(wit);
                }
            }
        }
        return PackOutcome::Prune(PruneReason::Custom);
    }

    let (left, k_l, right, k_r) = optimal_balanced_split(&lens, p);
    if !fill_left_pack(sc, &code.col_syn_hash, &left[..k_l], g_tilde, true) {
        return PackOutcome::Defer;
    }

    let mut credits = RIGHT_CREDITS;
    let mut r_sites = [0u16; 4];

    fn probe_right(
        code: &CsrCode,
        state: &mut SearchState,
        sc: &Mitm68Scratch,
        right: &[usize],
        depth: usize,
        k_l: usize,
        k_r: usize,
        cur_hash: u64,
        h_r: u64,
        rc_r: u8,
        g_tilde: u8,
        r_sites: &mut [u16; 4],
        credits: &mut usize,
    ) -> PackOutcome {
        if depth == k_r {
            if *credits == 0 {
                return PackOutcome::Defer;
            }
            *credits -= 1;
            let target = cur_hash ^ h_r;
            let mut idx = sc.bucket_head(target);
            let mut cand = [0usize; MAX_PACK];
            let total = k_l + k_r;
            while idx != NIL {
                let rec = unsafe { *sc.recs.get_unchecked(idx as usize) };
                idx = rec.next;
                if rec.hash == target && rec.rc_tilde + rc_r <= g_tilde {
                    for i in 0..k_l {
                        cand[i] = rec.sites[i] as usize;
                    }
                    for j in 0..k_r {
                        cand[k_l + j] = r_sites[j] as usize;
                    }
                    if let Some(wit) = verify_candidate(code, state, &cand[..total]) {
                        return PackOutcome::Witness(wit);
                    }
                }
            }
            return PackOutcome::Prune(PruneReason::Custom);
        }
        let row = &sc.shifted_rows[right[depth]];
        for &(q_u16, dr) in row {
            let nr = rc_r + dr;
            if nr > g_tilde {
                break;
            }
            r_sites[depth] = q_u16;
            let nh = h_r ^ code.col_syn_hash[q_u16 as usize];
            match probe_right(
                code,
                state,
                sc,
                right,
                depth + 1,
                k_l,
                k_r,
                cur_hash,
                nh,
                nr,
                g_tilde,
                r_sites,
                credits,
            ) {
                PackOutcome::Prune(_) => {}
                other => return other,
            }
        }
        PackOutcome::Prune(PruneReason::Custom)
    }

    probe_right(
        code,
        state,
        sc,
        &right[..k_r],
        0,
        k_l,
        k_r,
        cur_hash,
        0,
        0,
        g_tilde,
        &mut r_sites,
        &mut credits,
    )
}

/// Engine 1B: Slack-1 (`p == b_eff - 1`, `b_eff in 5..=8`) Dual-Mode Exact MITM.
#[allow(clippy::too_many_arguments)]
fn run_slack1(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut Mitm68Scratch,
    col1: &Col1Map,
    wt: usize,
    b_eff: usize,
    p: usize,
    g4: u8,
    used_dual: bool,
    exact_wt_only: bool,
    elig_ep: u32,
    pack_ep: u32,
) -> PackOutcome {
    // 1. Check weight `p = b_eff - 1` (possible only if `!exact_wt_only`, parity allows, and `g4 >= 4` under dual).
    let wt_p_possible = !exact_wt_only
        && (!code.parity.even || ((wt + p) & 1) == 0)
        && (!used_dual || g4 >= 4);
    if wt_p_possible {
        let g4_p = if used_dual { g4 - 4 } else { 0 };
        match run_exact_pack(code, state, sc, wt, p, g4_p, used_dual) {
            PackOutcome::Witness(w) => return PackOutcome::Witness(w),
            PackOutcome::Defer => return PackOutcome::Defer,
            PackOutcome::Prune(_) => {}
        }
    }

    // 2. Check weight `p + 1 == b_eff`.
    if code.parity.even && ((wt + b_eff) & 1) != 0 {
        return PackOutcome::Prune(PruneReason::Even);
    }

    let mut sum_min = 0i32;
    let mut row_mins = [0u8; MAX_PACK];
    for i in 0..p {
        if sc.pack_rows[i].is_empty() {
            return PackOutcome::Prune(PruneReason::Fractional);
        }
        let m = if used_dual {
            sc.pack_rows[i].iter().map(|&(_, r)| r).min().unwrap_or(0)
        } else {
            0
        };
        row_mins[i] = m;
        sum_min += i32::from(m);
    }
    let g_tilde_i32 = if used_dual {
        i32::from(g4) - sum_min
    } else {
        0
    };
    if g_tilde_i32 < 0 {
        return PackOutcome::Prune(PruneReason::Fractional);
    }
    let g_tilde = g_tilde_i32 as u8;

    // Extra site `e` MUST lie strictly outside `⋃_{i=1}^p C_i` (`pack_mark[e] != pack_ep`).
    sc.e_elig.clear();
    for &q_u32 in &sc.alive_elig {
        let q = q_u32 as usize;
        if sc.pack_mark[q] == pack_ep {
            continue;
        }
        let r = if used_dual { sc.rc4[q] } else { 0 };
        if r <= g_tilde {
            sc.e_elig.push((q as u16, r));
        }
    }
    if sc.e_elig.is_empty() {
        return PackOutcome::Prune(PruneReason::Fractional);
    }
    sc.e_elig.sort_unstable_by_key(|&(q, r)| (r, q));
    let e_min = sc.e_elig[0].1;
    let g_pack_i32 = g_tilde_i32 - i32::from(e_min);
    if g_pack_i32 < 0 {
        return PackOutcome::Prune(PruneReason::Fractional);
    }
    let g_pack = g_pack_i32 as u8;

    let mut lens = [0usize; MAX_PACK];
    for i in 0..p {
        sc.shifted_rows[i].clear();
        let m = row_mins[i];
        for &(q_u16, rc) in &sc.pack_rows[i] {
            let dr = if used_dual { rc - m } else { 0 };
            if dr <= g_pack {
                sc.shifted_rows[i].push((q_u16, dr));
            }
        }
        if sc.shifted_rows[i].is_empty() {
            return PackOutcome::Prune(PruneReason::Fractional);
        }
        sc.shifted_rows[i].sort_unstable_by_key(|&(q, dr)| (dr, q));
        lens[i] = sc.shifted_rows[i].len();
    }

    let (left, k_l, right, k_r) = optimal_balanced_split(&lens, p);
    let cnt_l = count_pack_tuples(&sc.shifted_rows, &left[..k_l], g_pack, LEFT_MAX);
    let cnt_r = count_pack_tuples(&sc.shifted_rows, &right[..k_r], g_pack, LEFT_MAX);
    let cur_hash = state.syn_hash;

    // Mode I: Zero-n-dependence `Col1Map` O(1) probe when `cnt_l * cnt_r <= 2048`.
    if cnt_l <= LEFT_MAX && cnt_r <= LEFT_MAX && (cnt_l as u64) * (cnt_r as u64) <= 2048 {
        if !fill_left_pack(sc, &code.col_syn_hash, &left[..k_l], g_pack, false) {
            return PackOutcome::Defer;
        }
        let mut r_sites = [0u16; 4];

        fn mode1_dfs(
            code: &CsrCode,
            state: &mut SearchState,
            sc: &Mitm68Scratch,
            col1: &Col1Map,
            right: &[usize],
            depth: usize,
            k_l: usize,
            k_r: usize,
            cur_hash: u64,
            h_r: u64,
            rc_r: u8,
            g_pack: u8,
            g_tilde: u8,
            used_dual: bool,
            elig_ep: u32,
            pack_ep: u32,
            r_sites: &mut [u16; 4],
        ) -> PackOutcome {
            if depth == k_r {
                let mut cand = [0usize; MAX_PACK];
                let total = k_l + k_r + 1;
                for j in 0..k_r {
                    cand[k_l + j] = r_sites[j] as usize;
                }
                for rec in &sc.recs {
                    let pack_rc = rec.rc_tilde + rc_r;
                    if pack_rc > g_pack {
                        continue;
                    }
                    let rem_rc = g_tilde - pack_rc;
                    let target = cur_hash ^ rec.hash ^ h_r;
                    for &e_u32 in col1.lookup(target) {
                        let e = e_u32 as usize;
                        if sc.elig_mark[e] != elig_ep || sc.pack_mark[e] == pack_ep {
                            continue;
                        }
                        if used_dual && sc.rc4[e] > rem_rc {
                            continue;
                        }
                        for i in 0..k_l {
                            cand[i] = rec.sites[i] as usize;
                        }
                        cand[k_l + k_r] = e;
                        if let Some(wit) = verify_candidate(code, state, &cand[..total]) {
                            return PackOutcome::Witness(wit);
                        }
                    }
                }
                return PackOutcome::Prune(PruneReason::Custom);
            }
            let row = &sc.shifted_rows[right[depth]];
            for &(q_u16, dr) in row {
                let nr = rc_r + dr;
                if nr > g_pack {
                    break;
                }
                r_sites[depth] = q_u16;
                let nh = h_r ^ code.col_syn_hash[q_u16 as usize];
                match mode1_dfs(
                    code,
                    state,
                    sc,
                    col1,
                    right,
                    depth + 1,
                    k_l,
                    k_r,
                    cur_hash,
                    nh,
                    nr,
                    g_pack,
                    g_tilde,
                    used_dual,
                    elig_ep,
                    pack_ep,
                    r_sites,
                ) {
                    PackOutcome::Prune(_) => {}
                    other => return other,
                }
            }
            PackOutcome::Prune(PruneReason::Custom)
        }

        return mode1_dfs(
            code,
            state,
            sc,
            col1,
            &right[..k_r],
            0,
            k_l,
            k_r,
            cur_hash,
            0,
            0,
            g_pack,
            g_tilde,
            used_dual,
            elig_ep,
            pack_ep,
            &mut r_sites,
        );
    }

    // Mode II: Small-`E_elig` Absorbed MITM when `min(cnt_l, cnt_r) * |E_elig| <= 4096`.
    let (big_idxs, k_big, small_idxs, k_small, cnt_big, cnt_small) = if cnt_l >= cnt_r {
        (&left[..k_l], k_l, &right[..k_r], k_r, cnt_l, cnt_r)
    } else {
        (&right[..k_r], k_r, &left[..k_l], k_l, cnt_r, cnt_l)
    };
    if cnt_big <= LEFT_MAX && (cnt_small as u64) * (sc.e_elig.len() as u64) <= 4096 {
        if !fill_left_pack(sc, &code.col_syn_hash, big_idxs, g_pack, true) {
            return PackOutcome::Defer;
        }
        let mut s_sites = [0u16; 4];

        fn mode2_dfs(
            code: &CsrCode,
            state: &mut SearchState,
            sc: &Mitm68Scratch,
            small: &[usize],
            depth: usize,
            k_big: usize,
            k_small: usize,
            cur_hash: u64,
            h_s: u64,
            rc_s: u8,
            g_pack: u8,
            g_tilde: u8,
            s_sites: &mut [u16; 4],
        ) -> PackOutcome {
            if depth == k_small {
                let mut cand = [0usize; MAX_PACK];
                let total = k_big + k_small + 1;
                for j in 0..k_small {
                    cand[k_big + j] = s_sites[j] as usize;
                }
                for &(e_u16, e_rc) in &sc.e_elig {
                    let sr = rc_s + e_rc;
                    if sr > g_tilde {
                        break;
                    }
                    let e = e_u16 as usize;
                    let target = cur_hash ^ h_s ^ code.col_syn_hash[e];
                    let mut idx = sc.bucket_head(target);
                    while idx != NIL {
                        let rec = unsafe { *sc.recs.get_unchecked(idx as usize) };
                        idx = rec.next;
                        if rec.hash == target && rec.rc_tilde + sr <= g_tilde {
                            for i in 0..k_big {
                                cand[i] = rec.sites[i] as usize;
                            }
                            cand[k_big + k_small] = e;
                            if let Some(wit) = verify_candidate(code, state, &cand[..total]) {
                                return PackOutcome::Witness(wit);
                            }
                        }
                    }
                }
                return PackOutcome::Prune(PruneReason::Custom);
            }
            let row = &sc.shifted_rows[small[depth]];
            for &(q_u16, dr) in row {
                let nr = rc_s + dr;
                if nr > g_pack {
                    break;
                }
                s_sites[depth] = q_u16;
                let nh = h_s ^ code.col_syn_hash[q_u16 as usize];
                match mode2_dfs(
                    code,
                    state,
                    sc,
                    small,
                    depth + 1,
                    k_big,
                    k_small,
                    cur_hash,
                    nh,
                    nr,
                    g_pack,
                    g_tilde,
                    s_sites,
                ) {
                    PackOutcome::Prune(_) => {}
                    other => return other,
                }
            }
            PackOutcome::Prune(PruneReason::Custom)
        }

        return mode2_dfs(
            code,
            state,
            sc,
            small_idxs,
            0,
            k_big,
            k_small,
            cur_hash,
            0,
            0,
            g_pack,
            g_tilde,
            &mut s_sites,
        );
    }

    PackOutcome::Defer
}

/// Exact DP count of subsets `S ⊆ items` with `0 <= |S| <= max_k` and `sum rc <= g_lim`, capped at `cap + 1`.
fn count_subsets_dp(rcs: &[u8], max_k: usize, g_lim: usize, cap: usize) -> usize {
    let k_lim = max_k.min(rcs.len());
    // `dp[k][r]` for `k in 0..=8`, `r in 0..=32`.
    let mut dp = [[0u32; 33]; 9];
    dp[0][0] = 1;
    let cap32 = (cap + 1).min(u32::MAX as usize) as u32;
    for &rc_u8 in rcs {
        let rc = rc_u8 as usize;
        if rc > g_lim {
            continue;
        }
        for k in (0..k_lim).rev() {
            for r in (0..=(g_lim - rc)).rev() {
                let v = dp[k][r];
                if v != 0 {
                    dp[k + 1][r + rc] = dp[k + 1][r + rc].saturating_add(v).min(cap32);
                }
            }
        }
    }
    let mut total = 0usize;
    for k in 0..=k_lim {
        for r in 0..=g_lim {
            total = total.saturating_add(dp[k][r] as usize);
            if total > cap {
                return cap + 1;
            }
        }
    }
    total
}

/// Engine 1C: Direct Small-Alive Subset-Sum Split-Half MITM (`|A_elig| <= 36`, `B_eff in 4..=8`).
/// Enumerates ALL `0..=min(|A_L|, b_eff)` and `0..=min(|A_R|, b_eff)` subsets (Catch #7!).
#[allow(clippy::too_many_arguments)]
fn run_small_alive_mitm(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut Mitm68Scratch,
    wt: usize,
    b_eff: usize,
    g4: u8,
    used_dual: bool,
    exact_wt_only: bool,
) -> PackOutcome {
    let n_alive = sc.alive_elig.len();
    if n_alive == 0 || n_alive > SMALL_ALIVE_MAX {
        return PackOutcome::Defer;
    }

    // Sort alive eligible sites by ascending `(rc, q)` and interleave even/odd into `(A_L, A_R)`.
    let mut pairs: [(u16, u8); SMALL_ALIVE_MAX] = [(0, 0); SMALL_ALIVE_MAX];
    for (i, &q_u32) in sc.alive_elig.iter().enumerate() {
        let q = q_u32 as usize;
        pairs[i] = (q as u16, if used_dual { sc.rc4[q] } else { 0 });
    }
    pairs[..n_alive].sort_unstable_by_key(|&(q, r)| (r, q));

    let mut a_l = [0u16; 18];
    let mut rc_l = [0u8; 18];
    let mut len_l = 0usize;
    let mut a_r = [0u16; 18];
    let mut rc_r = [0u8; 18];
    let mut len_r = 0usize;
    for (i, &(q, r)) in pairs[..n_alive].iter().enumerate() {
        if (i & 1) == 0 {
            a_l[len_l] = q;
            rc_l[len_l] = r;
            len_l += 1;
        } else {
            a_r[len_r] = q;
            rc_r[len_r] = r;
            len_r += 1;
        }
    }

    let g_lim = if used_dual { (g4 as usize).min(32) } else { 0 };
    let cnt_l = count_subsets_dp(&rc_l[..len_l], b_eff, g_lim, RIGHT_CREDITS);
    let cnt_r = count_subsets_dp(&rc_r[..len_r], b_eff, g_lim, RIGHT_CREDITS);

    // Choose table side `<= LEFT_MAX` and probe side `<= RIGHT_CREDITS`.
    let (tbl_sites, tbl_rc, tbl_len, prb_sites, prb_rc, prb_len) =
        if cnt_l <= LEFT_MAX && cnt_r <= RIGHT_CREDITS {
            (&a_l, &rc_l, len_l, &a_r, &rc_r, len_r)
        } else if cnt_r <= LEFT_MAX && cnt_l <= RIGHT_CREDITS {
            (&a_r, &rc_r, len_r, &a_l, &rc_l, len_l)
        } else {
            return PackOutcome::Defer;
        };

    sc.reset_table();

    fn fill_subsets(
        sc: &mut Mitm68Scratch,
        col_hash: &[u64],
        sites: &[u16],
        rcs: &[u8],
        start: usize,
        chosen_len: usize,
        max_k: usize,
        cur_rc: usize,
        g_lim: usize,
        cur_hash: u64,
        cur_mask: u32,
    ) -> bool {
        let rec = LeftRec {
            hash: cur_hash,
            next: NIL,
            rc_tilde: cur_rc as u8,
            len: chosen_len as u8,
            sites: [0; 4],
            mask: cur_mask,
        };
        if !sc.insert_rec(rec) {
            return false;
        }
        if chosen_len == max_k {
            return true;
        }
        for i in start..sites.len() {
            let nr = cur_rc + (rcs[i] as usize);
            if nr > g_lim {
                break; // sorted ascending by `rc`
            }
            let nh = cur_hash ^ col_hash[sites[i] as usize];
            if !fill_subsets(
                sc,
                col_hash,
                sites,
                rcs,
                i + 1,
                chosen_len + 1,
                max_k,
                nr,
                g_lim,
                nh,
                cur_mask | (1u32 << i),
            ) {
                return false;
            }
        }
        true
    }

    if !fill_subsets(
        sc,
        &code.col_syn_hash,
        &tbl_sites[..tbl_len],
        &tbl_rc[..tbl_len],
        0,
        0,
        b_eff.min(tbl_len),
        0,
        g_lim,
        0,
        0,
    ) {
        return PackOutcome::Defer;
    }

    let cur_hash = state.syn_hash;

    #[allow(clippy::too_many_arguments)]
    fn probe_subsets(
        code: &CsrCode,
        state: &mut SearchState,
        sc: &Mitm68Scratch,
        tbl_sites: &[u16],
        prb_sites: &[u16],
        prb_rc: &[u8],
        start: usize,
        chosen_len: usize,
        b_eff: usize,
        wt: usize,
        cur_rc: usize,
        g_lim: usize,
        used_dual: bool,
        exact_wt_only: bool,
        cur_hash: u64,
        h_r: u64,
        mask_r: u32,
    ) -> PackOutcome {
        let target = cur_hash ^ h_r;
        let mut idx = sc.bucket_head(target);
        let mut cand = [0usize; MAX_PACK];
        while idx != NIL {
            let rec = unsafe { *sc.recs.get_unchecked(idx as usize) };
            idx = rec.next;
            if rec.hash != target {
                continue;
            }
            let tot_len = (rec.len as usize) + chosen_len;
            if tot_len == 0 || tot_len > b_eff {
                continue;
            }
            if exact_wt_only && tot_len != b_eff {
                continue;
            }
            if code.parity.even && ((wt + tot_len) & 1) != 0 {
                continue;
            }
            if used_dual && (rec.rc_tilde as usize) + cur_rc + 4 * (b_eff - tot_len) > g_lim {
                continue;
            }
            let mut pos = 0usize;
            let mut ml = rec.mask;
            while ml != 0 {
                let bi = ml.trailing_zeros() as usize;
                ml &= ml - 1;
                cand[pos] = tbl_sites[bi] as usize;
                pos += 1;
            }
            let mut mr = mask_r;
            while mr != 0 {
                let bi = mr.trailing_zeros() as usize;
                mr &= mr - 1;
                cand[pos] = prb_sites[bi] as usize;
                pos += 1;
            }
            if let Some(wit) = verify_candidate(code, state, &cand[..pos]) {
                return PackOutcome::Witness(wit);
            }
        }

        if chosen_len == b_eff {
            return PackOutcome::Prune(PruneReason::Custom);
        }
        for i in start..prb_sites.len() {
            let nr = cur_rc + (prb_rc[i] as usize);
            if nr > g_lim {
                break;
            }
            let nh = h_r ^ code.col_syn_hash[prb_sites[i] as usize];
            match probe_subsets(
                code,
                state,
                sc,
                tbl_sites,
                prb_sites,
                prb_rc,
                i + 1,
                chosen_len + 1,
                b_eff,
                wt,
                nr,
                g_lim,
                used_dual,
                exact_wt_only,
                cur_hash,
                nh,
                mask_r | (1u32 << i),
            ) {
                PackOutcome::Prune(_) => {}
                other => return other,
            }
        }
        PackOutcome::Prune(PruneReason::Custom)
    }

    probe_subsets(
        code,
        state,
        sc,
        &tbl_sites[..tbl_len],
        &prb_sites[..prb_len],
        &prb_rc[..prb_len],
        0,
        0,
        b_eff,
        wt,
        0,
        g_lim,
        used_dual,
        exact_wt_only,
        cur_hash,
        0,
        0,
    )
}

/// Entry point for `W31-B1` (`--w31-mitm68` / `+w31mitm68`) at `budget in 4..=8` in `post_bound_inner`.
pub(crate) fn solve_w31_mitm68(
    code: &CsrCode,
    state: &mut SearchState,
    col1: &Col1Map,
    wt: usize,
    budget: usize,
) -> PruneDecision {
    if state.sw == 0 || code.n == 0 || code.n > u16::MAX as usize {
        return PruneDecision::Continue;
    }
    let mismatch = code.parity.even && ((wt ^ budget) & 1) != 0;
    if mismatch && (budget == 0 || state.s12_exact_wt) {
        return PruneDecision::Prune(PruneReason::Even);
    }
    let b_eff = budget - usize::from(mismatch);
    if !(4..=8).contains(&b_eff) {
        return PruneDecision::Continue;
    }

    let nw = code.n_words;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;

    // Select certified dual `(rc4, g4, exact_wt_only)` strictly honoring `d4_pure_row_h || u_alive_valid`.
    let (used_dual, is_d4, g4_i64, exact_wt_only) = if state.d4_valid
        && state.d4_scratch.total >= 0
        && state.d4_scratch.b0.len() >= nw
        && state.d4_scratch.b1.len() >= nw
        && state.d4_scratch.b2.len() >= nw
        && (state.d4_pure_row_h || use_u_alive)
    {
        let g4 = 4 * (b_eff as i64) - state.d4_scratch.total;
        if g4 < 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        let exact = (!mismatch && state.s12_exact_wt) || g4 <= 3;
        (true, true, g4, exact)
    } else if state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0
        && state.load_ge1.len() >= nw
        && state.load_ge2.len() >= nw
    {
        let g4 = 4 * (b_eff as i64) - 2 * state.completion_total;
        if g4 < 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        let exact = g4 <= 3;
        (true, false, g4, exact)
    } else {
        (false, false, 0, false)
    };
    let g4 = g4_i64.min(32) as u8;

    MITM68_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure_n(code.n);
        let elig_ep = sc.next_site_epoch(code.n);
        let pack_ep = sc.next_site_epoch(code.n);
        sc.alive_elig.clear();

        // 1. Extract eligible alive domain `A_elig = { q in A : rc4[q] <= g4 }`.
        for w in 0..nw {
            let mut bits = if use_u_alive {
                state.free_mask[w] & state.u_alive[w]
            } else {
                state.free_mask[w]
            };
            if bits == 0 {
                continue;
            }
            let base = w << 6;
            if used_dual && is_d4 {
                let b0 = state.d4_scratch.b0[w];
                let b1 = state.d4_scratch.b1[w];
                let b2 = state.d4_scratch.b2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l4 = (((b2 >> bit) & 1) << 2)
                        | (((b1 >> bit) & 1) << 1)
                        | ((b0 >> bit) & 1);
                    let r = 4u8.saturating_sub(l4 as u8);
                    if r <= g4 {
                        sc.rc4[q] = r;
                        sc.elig_mark[q] = elig_ep;
                        sc.alive_elig.push(q as u32);
                    }
                }
            } else if used_dual {
                let g1 = state.load_ge1[w];
                let g2 = state.load_ge2[w];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    let l2 = ((g1 >> bit) & 1) + ((g2 >> bit) & 1);
                    let r = 4u8.saturating_sub((l2 * 2) as u8);
                    if r <= g4 {
                        sc.rc4[q] = r;
                        sc.elig_mark[q] = elig_ep;
                        sc.alive_elig.push(q as u32);
                    }
                }
            } else {
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base + bit;
                    if q >= code.n {
                        break;
                    }
                    sc.rc4[q] = 0;
                    sc.elig_mark[q] = elig_ep;
                    sc.alive_elig.push(q as u32);
                }
            }
        }

        if sc.alive_elig.is_empty() {
            return PruneDecision::Prune(PruneReason::Fractional);
        }

        // 2. Scan unsatisfied checks from ground-truth `state.syndrome`.
        sc.unsat_rows.clear();
        for wi in 0..code.m_words {
            let mut sb = state.syndrome[wi];
            let base = wi << 6;
            while sb != 0 {
                let bit = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let c = base + bit;
                if c >= code.m {
                    break;
                }
                let mut deg = 0u16;
                let mut min_rc = u8::MAX;
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.elig_mark[q] == elig_ep {
                        deg += 1;
                        let r = sc.rc4[q];
                        if r < min_rc {
                            min_rc = r;
                        }
                    }
                }
                if deg == 0 {
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                sc.unsat_rows.push((c, deg, min_rc));
            }
        }
        if sc.unsat_rows.is_empty() {
            return PruneDecision::Continue;
        }

        // 3. Greedy pairwise-disjoint unsatisfied check packing.
        sc.unsat_rows
            .sort_unstable_by_key(|&(c, deg, mrc)| (deg, mrc, c));
        let mut p = 0usize;
        for idx in 0..sc.unsat_rows.len() {
            let c = sc.unsat_rows[idx].0;
            let mut clash = false;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if sc.elig_mark[q] == elig_ep && sc.pack_mark[q] == pack_ep {
                    clash = true;
                    break;
                }
            }
            if clash {
                continue;
            }
            if p == b_eff {
                // Found `b_eff + 1` pairwise-disjoint unsatisfied checks -> Prune!
                return PruneDecision::Prune(PruneReason::Packing);
            }
            sc.pack_rows[p].clear();
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if sc.elig_mark[q] == elig_ep {
                    sc.pack_mark[q] = pack_ep;
                    sc.pack_rows[p].push((q as u16, sc.rc4[q]));
                }
            }
            p += 1;
        }

        // 4. Dispatch Engine 1A (`slack == 0`) or Engine 1B (`slack == 1`).
        if p == b_eff {
            match run_exact_pack(code, state, sc, wt, p, g4, used_dual) {
                PackOutcome::Witness(w) => return PruneDecision::Witness(w),
                PackOutcome::Prune(r) => return PruneDecision::Prune(r),
                PackOutcome::Defer => {}
            }
        } else if p + 1 == b_eff && (5..=8).contains(&b_eff) {
            match run_slack1(
                code,
                state,
                sc,
                col1,
                wt,
                b_eff,
                p,
                g4,
                used_dual,
                exact_wt_only,
                elig_ep,
                pack_ep,
            ) {
                PackOutcome::Witness(w) => return PruneDecision::Witness(w),
                PackOutcome::Prune(r) => return PruneDecision::Prune(r),
                PackOutcome::Defer => {}
            }
        }

        // 5. Fallback Engine 1C: Direct Small-Alive Subset-Sum Split-Half MITM (`|A_elig| <= 36`).
        if sc.alive_elig.len() <= SMALL_ALIVE_MAX {
            match run_small_alive_mitm(code, state, sc, wt, b_eff, g4, used_dual, exact_wt_only) {
                PackOutcome::Witness(w) => return PruneDecision::Witness(w),
                PackOutcome::Prune(r) => return PruneDecision::Prune(r),
                PackOutcome::Defer => {}
            }
        }

        PruneDecision::Continue
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn mk_code(n: usize, rows: &[&[usize]], stabs: &[&[usize]]) -> CsrCode {
        let prob = SectorProblem {
            label: "w31_mitm68_test".to_string(),
            sector: Sector::Z,
            n,
            checks: rows.iter().map(|r| BitVec::from_support(n, r).unwrap()).collect(),
            stabilizers: stabs
                .iter()
                .map(|r| BitVec::from_support(n, r).unwrap())
                .collect(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: Vec::new(),
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn mitm68_exact_pack_balanced_split_and_trivial_stab_skip() {
        // Real CSS-orthogonal code: Z-stabilizer `z = [0,2,4,6,8,9]` commutes with all 7 checks!
        // Select `{8, 9}` (wt = 2): syndrome is `{c0,c1,c2,c3}` (4 pairwise-disjoint checks
        // `[0,1], [2,3], [4,5], [6,7]` on alive sites); coupling checks `c4=[0,2,8,9]`,
        // `c5=[2,4,8,9]`, `c6=[4,6,8,9]` force `x_0 == x_2 == x_4 == x_6` so ONLY TWO completions
        // exist: trivial `[0,2,4,6]` (`^ {8,9} == z`) and nontrivial `[1,3,5,7]`!
        let code = mk_code(
            10,
            &[
                &[0, 1, 8],
                &[2, 3, 8],
                &[4, 5, 9],
                &[6, 7, 9],
                &[0, 2, 8, 9],
                &[2, 4, 8, 9],
                &[4, 6, 8, 9],
            ],
            &[&[0, 2, 4, 6, 8, 9]],
        );
        let col1 = Col1Map::build(&code.col_syn_hash);
        let mut st = SearchState::new(&code, 10);
        for q in [8usize, 9] {
            st.block_site(&code, q);
            st.flip_add(&code, q, false);
        }
        assert_eq!(st.sw, 4);

        let syn_before = st.syndrome.clone();
        let sw_before = st.sw;
        let dec = solve_w31_mitm68(&code, &mut st, &col1, 2, 4);
        assert_eq!(st.syndrome, syn_before, "syndrome must be bit-exact restored");
        assert_eq!(st.sw, sw_before);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.support, vec![1, 3, 5, 7, 8, 9]);
            }
            other => panic!("expected nontrivial witness [1,3,5,7,8,9], got {other:?}"),
        }

        // Now block site 1 -> ONLY trivial stabilizer `[0,2,4,6]` remains -> MUST skip it,
        // bump `hom_dep_events` + `prefix_dep_events`, and Prune!
        st.block_site(&code, 1);
        let h0 = st.hom_dep_events;
        let p0 = st.prefix_dep_events;
        let dec_p = solve_w31_mitm68(&code, &mut st, &col1, 2, 4);
        assert!(matches!(dec_p, PruneDecision::Prune(_)));
        assert!(st.hom_dep_events > h0);
        assert!(st.prefix_dep_events > p0);
    }

    #[test]
    fn mitm68_slack1_finds_weight_p_and_weight_p_plus_1_and_prunes_infeasible() {
        // Real selected prefix `{9}` (`wt = 1`, `budget = 5`): 4 disjoint unsatisfied checks
        // `c0=[0,1,9]`, `c1=[2,3,9]`, `c2=[4,5,9]`, `c3=[6,7,9]`, plus satisfied check
        // `c4=[0,1,2,3,4,5,8]` which is hit 3 times (ODD) by EVERY weight-4 choice across `c0..c3`!
        // Therefore ZERO weight-4 completions exist; every weight-5 completion MUST pick extra site `8`.
        let code2 = mk_code(
            10,
            &[
                &[0, 1, 9],
                &[2, 3, 9],
                &[4, 5, 9],
                &[6, 7, 9],
                &[0, 1, 2, 3, 4, 5, 8],
            ],
            &[],
        );
        let col1_2 = Col1Map::build(&code2.col_syn_hash);
        let mut st2 = SearchState::new(&code2, 10);
        st2.block_site(&code2, 9);
        st2.flip_add(&code2, 9, false);
        assert_eq!(st2.sw, 4);
        let dec = solve_w31_mitm68(&code2, &mut st2, &col1_2, 1, 5);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 6);
                assert!(w.support.contains(&8) && w.support.contains(&9));
                // Verify returned full support lies in `ker(H_X)`!
                for c in 0..code2.m {
                    let hits = code2
                        .hr(c)
                        .iter()
                        .filter(|&&q| w.support.contains(&(q as usize)))
                        .count();
                    assert_eq!(hits & 1, 0, "returned witness violates check {c}");
                }
            }
            other => panic!("expected slack-1 witness of weight 6, got {other:?}"),
        }

        // Now block site 8 -> ZERO weight <= 5 completions exist -> MUST Prune!
        st2.block_site(&code2, 8);
        let dec_prune = solve_w31_mitm68(&code2, &mut st2, &col1_2, 1, 5);
        assert!(matches!(dec_prune, PruneDecision::Prune(_)));
    }

    #[test]
    fn mitm68_engine1c_catches_unbalanced_4_2_split_at_b6() {
        // Real selected prefix `{12}` (`wt = 1`, `budget = 6`): 7-cycle `12-0-2-4-6-1-3-12` gives
        // `sw = 2` (only `c0=[0,12]` and `c6=[3,12]` unsatisfied -> `p = 2 < 3`, so Engine 1A/1B
        // defer and Engine 1C runs!). Unique completion is `{0, 2, 4, 6, 1, 3}` (4 sites in even
        // half `A_L` + 2 sites in odd half `A_R`, unbalanced `(4, 2)` split!), full witness weight 7.
        let code = mk_code(
            13,
            &[
                &[0, 12],
                &[0, 2],
                &[2, 4],
                &[4, 6],
                &[6, 1],
                &[1, 3],
                &[3, 12],
            ],
            &[],
        );
        let col1 = Col1Map::build(&code.col_syn_hash);
        let mut st = SearchState::new(&code, 13);
        st.block_site(&code, 12);
        st.flip_add(&code, 12, false);
        assert_eq!(st.sw, 2);
        let dec = solve_w31_mitm68(&code, &mut st, &col1, 1, 6);
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.support, vec![0, 1, 2, 3, 4, 6, 12]);
                assert_eq!(w.weight, 7);
            }
            other => panic!("Engine 1C missed unbalanced (4,2) witness: {other:?}"),
        }
    }

    #[test]
    fn mitm68_end_to_end_exact_parity_vs_p0_on_css_code() {
        // Small CSS code checked at cutoffs 4, 5, 6 against exact P0 baseline.
        let prob = SectorProblem {
            label: "mitm68_e2e".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[2, 3, 4, 5]).unwrap(),
                BitVec::from_support(12, &[4, 5, 6, 7]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
                BitVec::from_support(12, &[8, 9, 10, 11]).unwrap(),
                BitVec::from_support(12, &[0, 1, 4, 5, 8, 9]).unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(12, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(12, &[6, 7, 8, 9]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for cutoff in [4usize, 5, 6] {
            let mut cfg = crate::state::SolverConfig::default();
            cfg.cutoff = cutoff;
            cfg.threads = 1;
            let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
            let r_m = crate::protocols::run_sector_problem_by_name(
                "w28-base+w31mitm68",
                &prob,
                &cfg,
            )
            .unwrap();
            assert_eq!(r_p0.status, r_m.status, "cutoff={cutoff}");
            assert_eq!(
                r_p0.witness.as_ref().map(|w| w.weight),
                r_m.witness.as_ref().map(|w| w.weight),
                "cutoff={cutoff}"
            );
        }
    }
}
