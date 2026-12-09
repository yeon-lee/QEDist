//! Wave 33 Pillar 1 (`W33-B1b` `--w33-mitm8` / `+w33mitm8` & `W33-B1a` `--w33-mitm2` / `+w33mitm2`):
//! 1. **Unconditional Pre-Branch `B = 4..=8` 3-Plan Tail Closure (`+w33mitm8`):**
//!    - **Plan 1 (`PackAndSlack`, `slack in 0..=2`):** Packs `p = B_eff - slack` pairwise-disjoint
//!      unsatisfied checks `C_1..C_p`:
//!      - `slack == 0`: optimal balanced split-half MITM over `C_1..C_p`.
//!      - `slack == 1`: `PackTable` probed by `s = ∅` and `s = {e}` (`e in A_elig \ ⋃ C_i`).
//!      - `slack == 2`: `PackTable` probed by `s = ∅`, `s = {e}` (`e in O`), `s = {u, v}` (`u, v in O`),
//!        AND intra-check pairs `{u, v} ⊆ C_i` (`p_i < u < v` canonical ordering -> 100% complete
//!        for `|x ∩ C_i| = 3` triples with zero 3x duplicate work!).
//!    - **Plan 2 (`PrefixPairs`, Arbitrary Slack `B_eff in 4..=8`):** Canonical minimum-degree
//!      odd-check branching (`child i` picks `q_i` and locally blocks `q_0..q_{i-1}`) down to:
//!      - `rem == 1`: `Col1Map` exact lookup;
//!      - `rem == 2`: **`Col1Map`-only exact 2-site finish** (works up to `n = 65535`, including
//!        `bb_2880_w6` with ZERO 19.8 MiB `Col2Map`!), accepting **BOTH `u < v` AND `v < u`**
//!        across the chosen odd check `r` vs `A_local \ r`;
//!      - `sw == 0`: tests `try_nontrivial_witness` first, then safely continues (`z == 0`
//!        equal-column pairs at `rem == 2` or canonical site split at `rem >= 3`) on trivial hits!
//! 2. **Budget-Free Cokernel Defect MITM (`+w33mitm2`, `B = 4..=40, 1 <= g4 <= 7, |Z_0| <= 384`):**
//!    - Factors COMPLETE `Z_0 = {q in A : rc4[q] == 0}` in column-echelon form `R(.)` killing
//!      `im(H_X[:, Z_0])`, projects `s_tilde = R(s)` and `E = {q in A : 1 <= rc4[q] <= g4}`,
//!      and enumerates ALL cost splits `(c_L, c_R)` with `c_L + c_R <= g4` (including `(0, g4)`
//!      and `(g4, 0)`) with exact word-for-word verification!
//!    - Zero hits -> exact prune at ANY budget `B = 4..=40` (independent of `nu(Z_0)`!).
//!    - `1..=256` hits -> exact `Lock-0` on `E \ union_E`!
//! - 100% pure portable safe Rust (`0` `unsafe`), zero per-node `Vec::new()` (all scratch hoisted
//!   in `W33_MITM_SCRATCH`), deterministic (`gmt`, `gisa`, `gshd` exact).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::protocols::a3::{flip_syndrome_only, try_nontrivial_witness, Col1Map};
use crate::protocols::w30_g6rc::active_dual_g4;
use crate::protocols::{PruneDecision, PruneReason};
use crate::state::{SearchState, Witness};

const BUCKETS: usize = 8192;
const BUCKET_MASK: usize = BUCKETS - 1;
const PACK_MAX: usize = 4096;
const PROBE_CREDITS: usize = 8192;
const PREFIX_CREDITS: usize = 8192;
const MAX_PACK: usize = 8;
const NIL: u16 = u16::MAX;

const COKER_MAX_M_WORDS: usize = 32; // supports m <= 2048
const COKER_MAX_Z0: usize = 384;
const COKER_MAX_E: usize = 256;
const COKER_MAX_L: usize = 4096;
const COKER_MAX_R: usize = 8192;
const COKER_MAX_HITS: usize = 256;

#[derive(Clone, Copy, Default)]
struct PackRec {
    hash: u64,
    next: u16,
    rc4: u8,
    len: u8,
    sites: [u16; MAX_PACK],
}

#[derive(Clone, Copy, Default)]
struct CokerRec {
    hash: u64,
    next: u16,
    cost: u8,
    len: u8,
    e_idxs: [u8; 7],
}

struct W33MitmScratch {
    // Open-addressed hash table (shared epoch reset between PackAndSlack and CokerMITM).
    heads: Vec<u16>,
    head_epoch: Vec<u32>,
    table_epoch: u32,
    pack_recs: Vec<PackRec>,
    coker_recs: Vec<CokerRec>,
    // Per-site marks & rc4.
    rc4: Vec<u8>,
    elig_mark: Vec<u32>,
    pack_mark: Vec<u32>,
    local_ban: Vec<u32>,
    site_epoch: u32,
    ban_epoch: u32,
    // Reusable working lists (zero per-node Vec allocs!).
    alive_elig: Vec<u32>,
    unsat_rows: Vec<(usize, u16, u8)>, // (check_id, deg, min_rc4)
    pack_rows: [Vec<(u16, u8)>; MAX_PACK],
    outside_elig: Vec<(u16, u8)>,
    ban_stack: Vec<u32>,
    // CokerMITM scratch.
    z0_sites: Vec<u32>,
    e_sites: Vec<(u32, u8)>,
    piv_bit: Vec<u16>,
    piv_cols: Vec<u64>,
    e_proj: Vec<u64>,
    e_hash: Vec<u64>,
    e_left: Vec<u8>,
    e_right: Vec<u8>,
    coker_locked: Vec<u32>,
}

impl Default for W33MitmScratch {
    fn default() -> Self {
        Self {
            heads: Vec::new(),
            head_epoch: Vec::new(),
            table_epoch: 0,
            pack_recs: Vec::new(),
            coker_recs: Vec::new(),
            rc4: Vec::new(),
            elig_mark: Vec::new(),
            pack_mark: Vec::new(),
            local_ban: Vec::new(),
            site_epoch: 0,
            ban_epoch: 0,
            alive_elig: Vec::new(),
            unsat_rows: Vec::new(),
            pack_rows: std::array::from_fn(|_| Vec::new()),
            outside_elig: Vec::new(),
            ban_stack: Vec::new(),
            z0_sites: Vec::new(),
            e_sites: Vec::new(),
            piv_bit: Vec::new(),
            piv_cols: Vec::new(),
            e_proj: Vec::new(),
            e_hash: Vec::new(),
            e_left: Vec::new(),
            e_right: Vec::new(),
            coker_locked: Vec::new(),
        }
    }
}

impl W33MitmScratch {
    #[inline]
    fn ensure_n(&mut self, n: usize) {
        if self.rc4.len() < n {
            self.rc4.resize(n, 0);
            self.elig_mark.resize(n, 0);
            self.pack_mark.resize(n, 0);
            self.local_ban.resize(n, 0);
        }
    }

    #[inline]
    fn ensure_table(&mut self) {
        if self.heads.is_empty() {
            self.heads = vec![NIL; BUCKETS];
            self.head_epoch = vec![0; BUCKETS];
            self.pack_recs = Vec::with_capacity(PACK_MAX);
            self.coker_recs = Vec::with_capacity(COKER_MAX_L);
        }
    }

    #[inline(always)]
    fn reset_pack_table(&mut self) {
        self.ensure_table();
        self.pack_recs.clear();
        self.table_epoch = self.table_epoch.wrapping_add(1);
        if self.table_epoch == 0 {
            self.head_epoch.fill(0);
            self.table_epoch = 1;
        }
    }

    #[inline(always)]
    fn reset_coker_table(&mut self) {
        self.ensure_table();
        self.coker_recs.clear();
        self.table_epoch = self.table_epoch.wrapping_add(1);
        if self.table_epoch == 0 {
            self.head_epoch.fill(0);
            self.table_epoch = 1;
        }
    }

    #[inline(always)]
    fn next_site_epoch(&mut self) -> u32 {
        self.site_epoch = self.site_epoch.wrapping_add(1);
        if self.site_epoch == 0 {
            self.elig_mark.fill(0);
            self.pack_mark.fill(0);
            self.site_epoch = 1;
        }
        self.site_epoch
    }

    #[inline(always)]
    fn next_ban_epoch(&mut self) -> u32 {
        self.ban_epoch = self.ban_epoch.wrapping_add(1);
        if self.ban_epoch == 0 {
            self.local_ban.fill(0);
            self.ban_epoch = 1;
        }
        self.ban_epoch
    }

    #[inline(always)]
    fn bucket_of(h: u64) -> usize {
        let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((z ^ (z >> 27)) as usize) & BUCKET_MASK
    }

    #[inline(always)]
    fn insert_pack(&mut self, mut rec: PackRec) -> bool {
        if self.pack_recs.len() >= PACK_MAX {
            return false;
        }
        let b = Self::bucket_of(rec.hash);
        let idx = self.pack_recs.len() as u16;
        let head = if self.head_epoch[b] == self.table_epoch {
            self.heads[b]
        } else {
            self.head_epoch[b] = self.table_epoch;
            NIL
        };
        rec.next = head;
        self.heads[b] = idx;
        self.pack_recs.push(rec);
        true
    }

    #[inline(always)]
    fn insert_coker(&mut self, mut rec: CokerRec) -> bool {
        if self.coker_recs.len() >= COKER_MAX_L {
            return false;
        }
        let b = Self::bucket_of(rec.hash);
        let idx = self.coker_recs.len() as u16;
        let head = if self.head_epoch[b] == self.table_epoch {
            self.heads[b]
        } else {
            self.head_epoch[b] = self.table_epoch;
            NIL
        };
        rec.next = head;
        self.heads[b] = idx;
        self.coker_recs.push(rec);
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
    static W33_MITM_SCRATCH: RefCell<W33MitmScratch> = RefCell::new(W33MitmScratch::default());
}

enum CloseOutcome {
    Witness(Witness),
    Prune,
    Defer,
}

#[inline(always)]
fn verify_sites(code: &CsrCode, state: &mut SearchState, sites: &[usize]) -> Option<Witness> {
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
        state.hom_dep_events = state.hom_dep_events.saturating_add(1);
        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
    }
    wit
}

#[inline(always)]
fn parity_ok(code: &CsrCode, wt: usize, extra_len: usize) -> bool {
    !code.parity.even || ((wt + extra_len) & 1) == 0
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// GF(2)-linear 64-bit hash of a `mw`-word vector (`hash(a ^ b) == hash(a) ^ hash(b)`).
#[inline(always)]
fn linear_vec_hash(words: &[u64]) -> u64 {
    let mut h = 0u64;
    for (w, &val) in words.iter().enumerate() {
        if val != 0 {
            let k1 = splitmix64((w as u64).wrapping_mul(2).wrapping_add(1));
            let k2 = splitmix64((w as u64).wrapping_mul(2).wrapping_add(2));
            let rot = ((w * 13 + 7) & 63) as u32;
            h ^= val.rotate_left(rot) ^ (val & k1).rotate_left((rot + 19) & 63) ^ (val & k2);
        }
    }
    h
}

/// Optimal balanced split of `p` rows (`2 <= p <= 8`) into `L` (`p / 2`) and `R` (`p - p / 2`).
fn optimal_balanced_split(lens: &[usize], p: usize) -> ([usize; 4], usize, [usize; 4], usize) {
    let k_l = p / 2;
    let mut best_mask = (1usize << k_l) - 1;
    let mut best_max = u64::MAX;
    let mut best_sum = u64::MAX;
    for mask in 0usize..(1usize << p) {
        if mask.count_ones() as usize != k_l {
            continue;
        }
        let mut pl = 1u64;
        let mut pr = 1u64;
        for i in 0..p {
            let len = lens[i] as u64;
            if ((mask >> i) & 1) != 0 {
                pl = pl.saturating_mul(len);
            } else {
                pr = pr.saturating_mul(len);
            }
        }
        let mx = pl.max(pr);
        let sm = pl.saturating_add(pr);
        if mx < best_max || (mx == best_max && sm < best_sum) {
            best_max = mx;
            best_sum = sm;
            best_mask = mask;
        }
    }
    let mut l_idx = [0usize; 4];
    let mut r_idx = [0usize; 4];
    let mut nl = 0usize;
    let mut nr = 0usize;
    for i in 0..p {
        if ((best_mask >> i) & 1) != 0 {
            l_idx[nl] = i;
            nl += 1;
        } else {
            r_idx[nr] = i;
            nr += 1;
        }
    }
    (l_idx, nl, r_idx, nr)
}

/// Plan 1a: `slack == 0` (`p == eff_b`), balanced split-half MITM over `p` disjoint odd checks.
fn run_pack_slack0(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut W33MitmScratch,
    p: usize,
    wt: usize,
    g4: i64,
) -> CloseOutcome {
    if !parity_ok(code, wt, p) {
        return CloseOutcome::Prune;
    }
    let mut lens = [0usize; MAX_PACK];
    for i in 0..p {
        lens[i] = sc.pack_rows[i].len();
    }
    let (l_idx, nl, r_idx, nr) = optimal_balanced_split(&lens, p);

    sc.reset_pack_table();

    fn fill_left(
        code: &CsrCode,
        sc: &mut W33MitmScratch,
        l_idx: &[usize; 4],
        nl: usize,
        depth: usize,
        cur_h: u64,
        cur_rc: i64,
        g4: i64,
        chosen: &mut [u16; MAX_PACK],
    ) -> bool {
        if depth == nl {
            return sc.insert_pack(PackRec {
                hash: cur_h,
                next: NIL,
                rc4: cur_rc as u8,
                len: nl as u8,
                sites: *chosen,
            });
        }
        let r = l_idx[depth];
        let len = sc.pack_rows[r].len();
        for i in 0..len {
            let (q16, rc) = sc.pack_rows[r][i];
            let nrc = cur_rc + i64::from(rc);
            if nrc > g4 {
                continue;
            }
            chosen[depth] = q16;
            let nh = cur_h ^ code.col_syn_hash[q16 as usize];
            if !fill_left(code, sc, l_idx, nl, depth + 1, nh, nrc, g4, chosen) {
                return false;
            }
        }
        true
    }

    let mut l_chosen = [0u16; MAX_PACK];
    if !fill_left(code, sc, &l_idx, nl, 0, 0, 0, g4, &mut l_chosen) {
        return CloseOutcome::Defer;
    }
    if sc.pack_recs.is_empty() {
        return CloseOutcome::Prune;
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_right(
        code: &CsrCode,
        state: &mut SearchState,
        sc: &W33MitmScratch,
        r_idx: &[usize; 4],
        nr: usize,
        depth: usize,
        cur_h: u64,
        cur_rc: i64,
        g4: i64,
        r_chosen: &mut [usize; 4],
        credits: &mut usize,
    ) -> CloseOutcome {
        if *credits == 0 {
            return CloseOutcome::Defer;
        }
        if depth == nr {
            *credits -= 1;
            let target = state.syn_hash ^ cur_h;
            let mut idx = sc.bucket_head(target);
            let mut cand = [0usize; 8];
            while idx != NIL {
                let rec = sc.pack_recs[idx as usize];
                idx = rec.next;
                if rec.hash != target || i64::from(rec.rc4) + cur_rc > g4 {
                    continue;
                }
                let nl = rec.len as usize;
                for i in 0..nl {
                    cand[i] = rec.sites[i] as usize;
                }
                for i in 0..nr {
                    cand[nl + i] = r_chosen[i];
                }
                if let Some(wit) = verify_sites(code, state, &cand[..nl + nr]) {
                    return CloseOutcome::Witness(wit);
                }
            }
            return CloseOutcome::Prune;
        }
        let r = r_idx[depth];
        let len = sc.pack_rows[r].len();
        for i in 0..len {
            let (q16, rc) = sc.pack_rows[r][i];
            let nrc = cur_rc + i64::from(rc);
            if nrc > g4 {
                continue;
            }
            r_chosen[depth] = q16 as usize;
            let nh = cur_h ^ code.col_syn_hash[q16 as usize];
            match probe_right(
                code,
                state,
                sc,
                r_idx,
                nr,
                depth + 1,
                nh,
                nrc,
                g4,
                r_chosen,
                credits,
            ) {
                CloseOutcome::Prune => {}
                other => return other,
            }
        }
        CloseOutcome::Prune
    }

    let mut r_chosen = [0usize; 4];
    let mut credits = PROBE_CREDITS;
    probe_right(
        code,
        state,
        sc,
        &r_idx,
        nr,
        0,
        0,
        0,
        g4,
        &mut r_chosen,
        &mut credits,
    )
}

/// Plan 1b: `slack in 1..=2` (`p = eff_b - slack`, `1 <= p <= 6`), asymmetric `PackTable vs SlackProbe`.
/// 100% COMPLETE for `slack == 2` including `|x ∩ C_i| == 3` triples via canonical `p_i < u < v`!
fn run_pack_slack12(
    code: &CsrCode,
    state: &mut SearchState,
    sc: &mut W33MitmScratch,
    p: usize,
    slack: usize,
    wt: usize,
    eff_b: usize,
    g4: i64,
    elig_ep: u32,
    pack_ep: u32,
) -> CloseOutcome {
    debug_assert!((1..=2).contains(&slack) && (1..=7).contains(&p));

    // Estimate PackTable product; fast-defer before filling if wildly above `PACK_MAX`.
    let mut prod = 1u64;
    for i in 0..p {
        prod = prod.saturating_mul(sc.pack_rows[i].len() as u64);
        if prod > (PACK_MAX as u64) * 8 {
            return CloseOutcome::Defer;
        }
    }

    sc.reset_pack_table();
    let mut min_pack_rc = i64::MAX;

    fn fill_pack(
        code: &CsrCode,
        sc: &mut W33MitmScratch,
        p: usize,
        depth: usize,
        cur_h: u64,
        cur_rc: i64,
        g4: i64,
        chosen: &mut [u16; MAX_PACK],
        min_pack_rc: &mut i64,
    ) -> bool {
        if depth == p {
            if cur_rc < *min_pack_rc {
                *min_pack_rc = cur_rc;
            }
            return sc.insert_pack(PackRec {
                hash: cur_h,
                next: NIL,
                rc4: cur_rc as u8,
                len: p as u8,
                sites: *chosen,
            });
        }
        let len = sc.pack_rows[depth].len();
        for i in 0..len {
            let (q16, rc) = sc.pack_rows[depth][i];
            let nrc = cur_rc + i64::from(rc);
            if nrc > g4 {
                continue;
            }
            chosen[depth] = q16;
            let nh = cur_h ^ code.col_syn_hash[q16 as usize];
            if !fill_pack(code, sc, p, depth + 1, nh, nrc, g4, chosen, min_pack_rc) {
                return false;
            }
        }
        true
    }

    let mut chosen = [0u16; MAX_PACK];
    if !fill_pack(code, sc, p, 0, 0, 0, g4, &mut chosen, &mut min_pack_rc) {
        return CloseOutcome::Defer;
    }
    if sc.pack_recs.is_empty() {
        return CloseOutcome::Prune;
    }

    // Collect `O = A_elig \ ⋃_{i=0..p} C_i`, sorted by `(rc4, site)`.
    sc.outside_elig.clear();
    for i in 0..sc.alive_elig.len() {
        let q = sc.alive_elig[i] as usize;
        if sc.elig_mark[q] == elig_ep && sc.pack_mark[q] != pack_ep {
            sc.outside_elig.push((q as u16, sc.rc4[q]));
        }
    }
    sc.outside_elig.sort_unstable_by_key(|&(q, rc)| (rc, q));

    let mut cand = [0usize; 8];
    let mut credits = PROBE_CREDITS;

    // 1. Probe `s = ∅` (total weight `p`, weight shift `4 * slack`).
    let shift0 = 4 * (slack as i64);
    if parity_ok(code, wt, p) && min_pack_rc + shift0 <= g4 {
        let target = state.syn_hash;
        let mut idx = sc.bucket_head(target);
        while idx != NIL {
            let rec = sc.pack_recs[idx as usize];
            idx = rec.next;
            if rec.hash != target || i64::from(rec.rc4) + shift0 > g4 {
                continue;
            }
            for i in 0..p {
                cand[i] = rec.sites[i] as usize;
            }
            if let Some(wit) = verify_sites(code, state, &cand[..p]) {
                return CloseOutcome::Witness(wit);
            }
        }
    }

    // 2. Probe `s = {e}` for `e in O` (total weight `p + 1`, weight shift `4 * (eff_b - p - 1)`).
    let shift1 = 4 * ((eff_b - p - 1) as i64);
    if parity_ok(code, wt, p + 1) && min_pack_rc + shift1 <= g4 {
        for oi in 0..sc.outside_elig.len() {
            let (e16, rc_e) = sc.outside_elig[oi];
            if min_pack_rc + i64::from(rc_e) + shift1 > g4 {
                break; // sorted by ascending `rc_e`!
            }
            if credits == 0 {
                return CloseOutcome::Defer;
            }
            credits -= 1;
            let e = e16 as usize;
            let target = state.syn_hash ^ code.col_syn_hash[e];
            let mut idx = sc.bucket_head(target);
            while idx != NIL {
                let rec = sc.pack_recs[idx as usize];
                idx = rec.next;
                if rec.hash != target || i64::from(rec.rc4) + i64::from(rc_e) + shift1 > g4 {
                    continue;
                }
                for i in 0..p {
                    cand[i] = rec.sites[i] as usize;
                }
                cand[p] = e;
                if let Some(wit) = verify_sites(code, state, &cand[..p + 1]) {
                    return CloseOutcome::Witness(wit);
                }
            }
        }
    }

    if slack == 1 {
        return CloseOutcome::Prune;
    }

    // 3. `slack == 2`: Probe `s = {u, v}` (total weight `p + 2 == eff_b`, weight shift `0`).
    if parity_ok(code, wt, p + 2) && min_pack_rc <= g4 {
        // 3a. Both `u, v in O` (`u` before `v` in `outside_elig`).
        let n_out = sc.outside_elig.len();
        for i in 0..n_out {
            let (u16, rc_u) = sc.outside_elig[i];
            if min_pack_rc + i64::from(rc_u) > g4 {
                break;
            }
            let hu = state.syn_hash ^ code.col_syn_hash[u16 as usize];
            for j in (i + 1)..n_out {
                let (v16, rc_v) = sc.outside_elig[j];
                let ruv = i64::from(rc_u) + i64::from(rc_v);
                if min_pack_rc + ruv > g4 {
                    break;
                }
                if credits == 0 {
                    return CloseOutcome::Defer;
                }
                credits -= 1;
                let target = hu ^ code.col_syn_hash[v16 as usize];
                let mut idx = sc.bucket_head(target);
                while idx != NIL {
                    let rec = sc.pack_recs[idx as usize];
                    idx = rec.next;
                    if rec.hash != target || i64::from(rec.rc4) + ruv > g4 {
                        continue;
                    }
                    for k in 0..p {
                        cand[k] = rec.sites[k] as usize;
                    }
                    cand[p] = u16 as usize;
                    cand[p + 1] = v16 as usize;
                    if let Some(wit) = verify_sites(code, state, &cand[..p + 2]) {
                        return CloseOutcome::Witness(wit);
                    }
                }
            }
        }

        // 3b. Intra-check triples: `{p_ci, u, v} ⊆ C_ci` with canonical `p_ci < u < v`!
        // Ensures 100% completeness whenever a solution hits a packed odd check `C_ci` 3 times!
        for ci in 0..p {
            let row_len = sc.pack_rows[ci].len();
            if row_len < 3 {
                continue;
            }
            for a in 0..row_len {
                let (u16, rc_u) = sc.pack_rows[ci][a];
                for b in (a + 1)..row_len {
                    let (v16, rc_v) = sc.pack_rows[ci][b];
                    let (lo16, hi16) = if u16 < v16 { (u16, v16) } else { (v16, u16) };
                    let ruv = i64::from(rc_u) + i64::from(rc_v);
                    if min_pack_rc + ruv > g4 {
                        continue;
                    }
                    if credits == 0 {
                        return CloseOutcome::Defer;
                    }
                    credits -= 1;
                    let target = state.syn_hash
                        ^ code.col_syn_hash[lo16 as usize]
                        ^ code.col_syn_hash[hi16 as usize];
                    let mut idx = sc.bucket_head(target);
                    while idx != NIL {
                        let rec = sc.pack_recs[idx as usize];
                        idx = rec.next;
                        // Canonical check: `rec.sites[ci] < lo16 < hi16` guarantees disjointness & uniqueness!
                        if rec.hash != target
                            || rec.sites[ci] >= lo16
                            || i64::from(rec.rc4) + ruv > g4
                        {
                            continue;
                        }
                        for k in 0..p {
                            cand[k] = rec.sites[k] as usize;
                        }
                        cand[p] = lo16 as usize;
                        cand[p + 1] = hi16 as usize;
                        if let Some(wit) = verify_sites(code, state, &cand[..p + 2]) {
                            return CloseOutcome::Witness(wit);
                        }
                    }
                }
            }
        }
    }

    CloseOutcome::Prune
}

/// Plan 2 (`PrefixPairs`, Arbitrary Slack `B_eff in 4..=8`):
/// Canonical minimum-degree odd-check branching down to `rem <= 2`, finishing `rem == 2` with
/// ZERO-MEMORY `Col1Map`-only 2-site finish (accepting BOTH `u < v` AND `v < u`!).
#[allow(clippy::too_many_arguments)]
fn run_prefix_pairs(
    code: &CsrCode,
    state: &mut SearchState,
    col1: &Col1Map,
    sc: &mut W33MitmScratch,
    wt: usize,
    eff_b: usize,
    g4: i64,
    elig_ep: u32,
) -> CloseOutcome {
    let ban_ep = sc.next_ban_epoch();
    sc.ban_stack.clear();
    let mut picked = [0usize; 8];
    let mut credits = PREFIX_CREDITS;

    #[inline(always)]
    fn is_local_alive(sc: &W33MitmScratch, q: usize, elig_ep: u32, ban_ep: u32) -> bool {
        sc.elig_mark[q] == elig_ep && sc.local_ban[q] != ban_ep
    }

    /// Find the unsatisfied check with minimum alive degree in `A_local` (returns `(best_c, min_deg)`).
    #[inline]
    fn min_deg_unsat_check(
        code: &CsrCode,
        state: &SearchState,
        sc: &W33MitmScratch,
        elig_ep: u32,
        ban_ep: u32,
    ) -> (usize, usize) {
        let mut best_c = usize::MAX;
        let mut best_deg = usize::MAX;
        for w in 0..code.m_words {
            let mut sm = state.syndrome[w];
            let base = w << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let c = base + bit;
                if c >= code.m {
                    break;
                }
                let mut deg = 0usize;
                for &q_u32 in code.hr(c) {
                    if is_local_alive(sc, q_u32 as usize, elig_ep, ban_ep) {
                        deg += 1;
                        if deg >= best_deg {
                            break;
                        }
                    }
                }
                if deg < best_deg {
                    best_deg = deg;
                    best_c = c;
                    if deg == 0 {
                        return (c, 0);
                    }
                }
            }
        }
        (best_c, best_deg)
    }

    /// Exact 1-site finish via `Col1Map(cur_hash)` (`sw > 0`, adding 1 site from `A_local`).
    #[inline]
    fn finish_1(
        code: &CsrCode,
        state: &mut SearchState,
        col1: &Col1Map,
        sc: &W33MitmScratch,
        wt: usize,
        eff_b: usize,
        g4: i64,
        elig_ep: u32,
        ban_ep: u32,
        cur_hash: u64,
        cur_rc: i64,
        picked: &mut [usize; 8],
        cur_len: usize,
    ) -> Option<Witness> {
        if !parity_ok(code, wt, cur_len + 1) {
            return None;
        }
        let shift = 4 * ((eff_b - (cur_len + 1)) as i64);
        if cur_rc + shift > g4 {
            return None;
        }
        for &q_u32 in col1.lookup(cur_hash) {
            let q = q_u32 as usize;
            if !is_local_alive(sc, q, elig_ep, ban_ep) {
                continue;
            }
            if cur_rc + i64::from(sc.rc4[q]) + shift > g4 {
                continue;
            }
            flip_syndrome_only(code, state, q);
            let mut wit = None;
            let mut trivial = false;
            if state.sw == 0 {
                picked[cur_len] = q;
                wit = try_nontrivial_witness(code, state, &picked[..cur_len + 1]);
                if wit.is_none() {
                    trivial = true;
                }
            }
            flip_syndrome_only(code, state, q);
            if trivial {
                state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            if wit.is_some() {
                return wit;
            }
        }
        None
    }

    /// Exact `Col1Map`-only 2-site finish (`sw > 0`, adding 2 sites from `A_local`).
    /// Accepts BOTH `u < v` AND `v < u` across `u in r ∩ A_local` vs `v in A_local \ r`!
    #[inline]
    fn finish_2_nonzero(
        code: &CsrCode,
        state: &mut SearchState,
        col1: &Col1Map,
        sc: &W33MitmScratch,
        wt: usize,
        eff_b: usize,
        g4: i64,
        elig_ep: u32,
        ban_ep: u32,
        cur_hash: u64,
        cur_rc: i64,
        picked: &mut [usize; 8],
        cur_len: usize,
        best_c: usize,
    ) -> Option<Witness> {
        if !parity_ok(code, wt, cur_len + 2) {
            return None;
        }
        let shift = 4 * ((eff_b - (cur_len + 2)) as i64);
        if cur_rc + shift > g4 {
            return None;
        }
        let hr = code.hr(best_c);
        for &u_u32 in hr {
            let u = u_u32 as usize;
            if !is_local_alive(sc, u, elig_ep, ban_ep) {
                continue;
            }
            let rc_u = i64::from(sc.rc4[u]);
            if cur_rc + rc_u + shift > g4 {
                continue;
            }
            let need_h = cur_hash ^ code.col_syn_hash[u];
            let bucket = col1.lookup(need_h);
            if bucket.is_empty() {
                continue;
            }
            flip_syndrome_only(code, state, u);
            for &v_u32 in bucket {
                let v = v_u32 as usize;
                // Accept BOTH `u < v` AND `v < u`! Exclude only `v == u` or `v in hr(best_c)`
                // (hitting odd check `best_c` twice would leave `best_c` unsatisfied!).
                if v == u
                    || !is_local_alive(sc, v, elig_ep, ban_ep)
                    || cur_rc + rc_u + i64::from(sc.rc4[v]) + shift > g4
                    || hr.contains(&v_u32)
                {
                    continue;
                }
                flip_syndrome_only(code, state, v);
                let mut wit = None;
                let mut trivial = false;
                if state.sw == 0 {
                    picked[cur_len] = u;
                    picked[cur_len + 1] = v;
                    wit = try_nontrivial_witness(code, state, &picked[..cur_len + 2]);
                    if wit.is_none() {
                        trivial = true;
                    }
                }
                flip_syndrome_only(code, state, v);
                if trivial {
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
                if wit.is_some() {
                    flip_syndrome_only(code, state, u);
                    return wit;
                }
            }
            flip_syndrome_only(code, state, u);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        code: &CsrCode,
        state: &mut SearchState,
        col1: &Col1Map,
        sc: &mut W33MitmScratch,
        wt: usize,
        eff_b: usize,
        g4: i64,
        elig_ep: u32,
        ban_ep: u32,
        rem: usize,
        cur_hash: u64,
        cur_rc: i64,
        picked: &mut [usize; 8],
        cur_len: usize,
        credits: &mut usize,
    ) -> CloseOutcome {
        if *credits == 0 {
            return CloseOutcome::Defer;
        }
        *credits -= 1;

        if cur_rc > g4 {
            return CloseOutcome::Prune;
        }

        // Handle zero-syndrome intermediate prefix (`sw == 0`) with full completeness!
        if state.sw == 0 {
            if cur_len > 0 && parity_ok(code, wt, cur_len) {
                let shift = 4 * ((eff_b - cur_len) as i64);
                if cur_rc + shift <= g4 {
                    if let Some(wit) = try_nontrivial_witness(code, state, &picked[..cur_len]) {
                        return CloseOutcome::Witness(wit);
                    }
                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
            }
            if rem == 0 {
                return CloseOutcome::Prune;
            }
            // Check 1-site zero-column completion (`cur_hash == 0`).
            if let Some(wit) = finish_1(
                code, state, col1, sc, wt, eff_b, g4, elig_ep, ban_ep, 0, cur_rc, picked, cur_len,
            ) {
                return CloseOutcome::Witness(wit);
            }
            if rem == 1 {
                return CloseOutcome::Prune;
            }
            if rem == 2 {
                // Exact 2-site zero-syndrome completion: equal-column pairs `(u < v)` in `A_local`!
                if parity_ok(code, wt, cur_len + 2) {
                    let shift = 4 * ((eff_b - (cur_len + 2)) as i64);
                    if cur_rc + shift <= g4 {
                        let n_elig = sc.alive_elig.len();
                        for idx in 0..n_elig {
                            let u = sc.alive_elig[idx] as usize;
                            if !is_local_alive(sc, u, elig_ep, ban_ep) {
                                continue;
                            }
                            let rc_u = i64::from(sc.rc4[u]);
                            if cur_rc + rc_u + shift > g4 {
                                continue;
                            }
                            let bucket = col1.lookup(code.col_syn_hash[u]);
                            if bucket.len() < 2 {
                                continue;
                            }
                            flip_syndrome_only(code, state, u);
                            for &v_u32 in bucket {
                                let v = v_u32 as usize;
                                if v <= u
                                    || !is_local_alive(sc, v, elig_ep, ban_ep)
                                    || cur_rc + rc_u + i64::from(sc.rc4[v]) + shift > g4
                                {
                                    continue;
                                }
                                flip_syndrome_only(code, state, v);
                                let mut wit = None;
                                let mut trivial = false;
                                if state.sw == 0 {
                                    picked[cur_len] = u;
                                    picked[cur_len + 1] = v;
                                    wit =
                                        try_nontrivial_witness(code, state, &picked[..cur_len + 2]);
                                    if wit.is_none() {
                                        trivial = true;
                                    }
                                }
                                flip_syndrome_only(code, state, v);
                                if trivial {
                                    state.hom_dep_events = state.hom_dep_events.saturating_add(1);
                                    state.prefix_dep_events =
                                        state.prefix_dep_events.saturating_add(1);
                                }
                                if wit.is_some() {
                                    flip_syndrome_only(code, state, u);
                                    return CloseOutcome::Witness(wit.unwrap());
                                }
                            }
                            flip_syndrome_only(code, state, u);
                        }
                    }
                }
                return CloseOutcome::Prune;
            }
            // `sw == 0` with `rem >= 3`: safely defer (avoids exponential zero-syndrome branching).
            return CloseOutcome::Defer;
        }

        // `state.sw > 0`:
        if rem == 0 {
            return CloseOutcome::Prune;
        }
        if rem == 1 {
            if let Some(wit) = finish_1(
                code, state, col1, sc, wt, eff_b, g4, elig_ep, ban_ep, cur_hash, cur_rc, picked,
                cur_len,
            ) {
                return CloseOutcome::Witness(wit);
            }
            return CloseOutcome::Prune;
        }

        let (best_c, best_deg) = min_deg_unsat_check(code, state, sc, elig_ep, ban_ep);
        if best_deg == 0 || best_c == usize::MAX {
            return CloseOutcome::Prune;
        }

        if rem == 2 {
            // Check 1-site completion first, then `Col1Map`-only 2-site finish!
            if let Some(wit) = finish_1(
                code, state, col1, sc, wt, eff_b, g4, elig_ep, ban_ep, cur_hash, cur_rc, picked,
                cur_len,
            ) {
                return CloseOutcome::Witness(wit);
            }
            if let Some(wit) = finish_2_nonzero(
                code, state, col1, sc, wt, eff_b, g4, elig_ep, ban_ep, cur_hash, cur_rc, picked,
                cur_len, best_c,
            ) {
                return CloseOutcome::Witness(wit);
            }
            return CloseOutcome::Prune;
        }

        // `rem >= 3`: canonical check branching on `best_c` (copy up to 16 live sites onto stack).
        let mut opts = [0usize; 16];
        let mut n_opts = 0usize;
        for &q_u32 in code.hr(best_c) {
            let q = q_u32 as usize;
            if is_local_alive(sc, q, elig_ep, ban_ep) {
                if n_opts >= opts.len() {
                    return CloseOutcome::Defer;
                }
                opts[n_opts] = q;
                n_opts += 1;
            }
        }
        // Sort options by ascending `rc4` (deterministic tie-break by site ID).
        opts[..n_opts].sort_unstable_by_key(|&q| (sc.rc4[q], q));

        let ban_mark = sc.ban_stack.len();
        let mut deferred = false;
        for i in 0..n_opts {
            let q = opts[i];
            let nrc = cur_rc + i64::from(sc.rc4[q]);
            if nrc <= g4 {
                // Locally ban `q` so descendants cannot re-pick `q`.
                sc.local_ban[q] = ban_ep;
                sc.ban_stack.push(q as u32);
                picked[cur_len] = q;
                flip_syndrome_only(code, state, q);
                let out = dfs(
                    code,
                    state,
                    col1,
                    sc,
                    wt,
                    eff_b,
                    g4,
                    elig_ep,
                    ban_ep,
                    rem - 1,
                    cur_hash ^ code.col_syn_hash[q],
                    nrc,
                    picked,
                    cur_len + 1,
                    credits,
                );
                flip_syndrome_only(code, state, q);
                match out {
                    CloseOutcome::Witness(wit) => {
                        while sc.ban_stack.len() > ban_mark {
                            let bq = sc.ban_stack.pop().unwrap() as usize;
                            sc.local_ban[bq] = 0;
                        }
                        return CloseOutcome::Witness(wit);
                    }
                    CloseOutcome::Prune => {
                        // Keep `q` banned for all later siblings `j > i` (canonical first-hit partition)!
                    }
                    CloseOutcome::Defer => {
                        deferred = true;
                        break;
                    }
                }
            } else {
                // `nrc > g4`: `q` cannot be in any completion -> ban `q` for later siblings too!
                sc.local_ban[q] = ban_ep;
                sc.ban_stack.push(q as u32);
            }
        }

        while sc.ban_stack.len() > ban_mark {
            let bq = sc.ban_stack.pop().unwrap() as usize;
            sc.local_ban[bq] = 0;
        }
        if deferred {
            CloseOutcome::Defer
        } else {
            CloseOutcome::Prune
        }
    }

    let init_hash = state.syn_hash;
    dfs(
        code,
        state,
        col1,
        sc,
        wt,
        eff_b,
        g4,
        elig_ep,
        ban_ep,
        eff_b,
        init_hash,
        0,
        &mut picked,
        0,
        &mut credits,
    )
}

/// Wave 33 `W33-B1b` (`--w33-mitm8` / `+w33mitm8`):
/// Unconditional pre-branch `B = 4..=8` 3-Plan tail closure in `w6.rs::post_bound_inner`.
pub fn solve_w33_mitm8(
    code: &CsrCode,
    state: &mut SearchState,
    col1: &Col1Map,
    wt: usize,
    budget: usize,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw <= 0 || code.n == 0 || code.m == 0 || code.n > u16::MAX as usize {
        return PruneDecision::Continue;
    }
    let eff_b = budget.saturating_sub(usize::from(code.parity.even && ((wt ^ budget) & 1) != 0));
    if eff_b == 0 {
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if !(4..=8).contains(&eff_b) {
        return PruneDecision::Continue;
    }

    let nw = code.n_words;
    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw && exact_wt_ok;
    let can_d4 = state.d4_valid
        && (state.d4_pure_row_h || use_u_alive)
        && state.d4_scratch.total >= 0
        && exact_wt_ok;
    let can_d2 = !can_d4
        && exact_wt_ok
        && state.used_bitboard_d2
        && state.completion_denom == 2
        && state.completion_total >= 0;
    let dual_pdep = (can_d4 || use_u_alive) && state.d4_prefix_dep;

    let t4: i64 = if can_d4 {
        state.d4_scratch.total
    } else if can_d2 {
        2i64.saturating_mul(state.completion_total)
    } else {
        0
    };
    let g4 = 4i64 * (eff_b as i64) - t4;
    if g4 < 0 {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    let outcome = W33_MITM_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.ensure_n(code.n);
        let elig_ep = sc.next_site_epoch();
        sc.alive_elig.clear();

        // 1. Collect eligible alive sites `A_elig = {q in A : rc4[q] <= g4}`.
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            if use_u_alive {
                fm &= state.u_alive[w];
            }
            if fm == 0 {
                continue;
            }
            let base = w << 6;
            while fm != 0 {
                let bit = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                let rc = if can_d4 {
                    let l4 = (((state.d4_scratch.b2[w] >> bit) & 1) << 2)
                        | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
                        | ((state.d4_scratch.b0[w] >> bit) & 1);
                    4u8.saturating_sub(l4 as u8)
                } else if can_d2 {
                    let l2 = ((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1);
                    4u8.saturating_sub((l2 * 2) as u8)
                } else {
                    4u8
                };
                if i64::from(rc) <= g4 {
                    sc.rc4[q] = rc;
                    sc.elig_mark[q] = elig_ep;
                    sc.alive_elig.push(q as u32);
                }
            }
        }
        if sc.alive_elig.is_empty() {
            return CloseOutcome::Prune;
        }

        // 2. Scan unsatisfied checks via `state.syndrome` bitscan & greedily pack disjoint checks.
        sc.unsat_rows.clear();
        for w in 0..code.m_words {
            let mut sm = state.syndrome[w];
            let base = w << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let c = base + bit;
                if c >= code.m {
                    break;
                }
                let mut deg = 0u16;
                let mut min_rc = 4u8;
                for &q_u32 in code.hr(c) {
                    let q = q_u32 as usize;
                    if sc.elig_mark[q] == elig_ep {
                        deg += 1;
                        if sc.rc4[q] < min_rc {
                            min_rc = sc.rc4[q];
                        }
                    }
                }
                if deg == 0 {
                    return CloseOutcome::Prune;
                }
                sc.unsat_rows.push((c, deg, min_rc));
            }
        }
        sc.unsat_rows
            .sort_unstable_by_key(|&(c, deg, min_rc)| (deg, min_rc, c));

        let pack_ep = elig_ep;
        let mut p = 0usize;
        for i in 0..sc.unsat_rows.len() {
            let c = sc.unsat_rows[i].0;
            let mut disj = true;
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if sc.elig_mark[q] == elig_ep && sc.pack_mark[q] == pack_ep {
                    disj = false;
                    break;
                }
            }
            if !disj {
                continue;
            }
            if p >= eff_b {
                return CloseOutcome::Prune; // `p + 1 > eff_b` pairwise-disjoint odd checks!
            }
            sc.pack_rows[p].clear();
            for &q_u32 in code.hr(c) {
                let q = q_u32 as usize;
                if sc.elig_mark[q] == elig_ep {
                    sc.pack_mark[q] = pack_ep;
                    sc.pack_rows[p].push((q as u16, sc.rc4[q]));
                }
            }
            sc.pack_rows[p].sort_unstable_by_key(|&(q, rc)| (rc, q));
            p += 1;
        }

        let slack = eff_b - p;
        // 3. Plan 1 (`PackAndSlack`): exact closure for `slack == 0, 1, 2`!
        let p1 = if slack == 0 {
            run_pack_slack0(code, state, sc, p, wt, g4)
        } else if slack <= 2 && p >= 2 {
            run_pack_slack12(code, state, sc, p, slack, wt, eff_b, g4, elig_ep, pack_ep)
        } else {
            CloseOutcome::Defer
        };
        match p1 {
            CloseOutcome::Defer => {}
            other => return other,
        }

        // 4. Plan 2 (`PrefixPairs`): unconditional arbitrary-slack canonical check branching +
        //    `Col1Map`-only 2-site finish!
        run_prefix_pairs(code, state, col1, sc, wt, eff_b, g4, elig_ep)
    });

    match outcome {
        CloseOutcome::Witness(wit) => PruneDecision::Witness(wit),
        CloseOutcome::Prune => {
            if dual_pdep {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            state.set_trace_tag(trace_tag);
            PruneDecision::Prune(PruneReason::Fractional)
        }
        CloseOutcome::Defer => PruneDecision::Continue,
    }
}

/// Wave 33 `W33-B1a` (`--w33-mitm2` / `+w33mitm2`):
/// Budget-Free Cokernel Defect MITM (`M_2 x_E = s_tilde`, `B = 4..=40`, `1 <= g4 <= 7`, `|Z_0| <= 384`).
pub fn run_w33_cokermitm(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    budget: usize,
    allow_lock: bool,
    trace_tag: &'static str,
) -> PruneDecision {
    if state.sw <= 0
        || !(4..=40).contains(&budget)
        || code.n == 0
        || code.m == 0
        || code.m_words > COKER_MAX_M_WORDS
    {
        return PruneDecision::Continue;
    }
    let exact_wt_ok = !state.s12_exact_wt || code.parity.even;
    if !exact_wt_ok {
        return PruneDecision::Continue;
    }
    let Some((g4, is_d4)) = active_dual_g4(code, state, wt, budget) else {
        return PruneDecision::Continue;
    };
    let nw = code.n_words;
    let use_u_alive = state.u_alive_valid && state.u_alive.len() >= nw;
    let dual_pdep = (is_d4 || use_u_alive) && state.d4_prefix_dep;
    if is_d4 && state.d4_scratch.total < 0 {
        return PruneDecision::Continue;
    }
    if !is_d4 && state.completion_total < 0 {
        return PruneDecision::Continue;
    }
    if g4 < 0 {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }
    if !(1..=7).contains(&g4) {
        return PruneDecision::Continue;
    }
    let mw = code.m_words;

    let (pruned, locked_any) = W33_MITM_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.z0_sites.clear();
        sc.e_sites.clear();
        sc.coker_locked.clear();

        // 1. Extract COMPLETE `Z_0` (`rc4 == 0`) and `E` (`1 <= rc4 <= g4`) from `A`.
        for w in 0..nw {
            let mut fm = state.free_mask[w];
            if use_u_alive {
                fm &= state.u_alive[w];
            }
            if fm == 0 {
                continue;
            }
            let base = w << 6;
            while fm != 0 {
                let bit = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                let q = base + bit;
                if q >= code.n {
                    break;
                }
                let rc = if is_d4 {
                    let l4 = (((state.d4_scratch.b2[w] >> bit) & 1) << 2)
                        | (((state.d4_scratch.b1[w] >> bit) & 1) << 1)
                        | ((state.d4_scratch.b0[w] >> bit) & 1);
                    4u8.saturating_sub(l4 as u8)
                } else {
                    let l2 = ((state.load_ge1[w] >> bit) & 1) + ((state.load_ge2[w] >> bit) & 1);
                    4u8.saturating_sub((l2 * 2) as u8)
                };
                if rc == 0 {
                    if sc.z0_sites.len() >= COKER_MAX_Z0 {
                        return (false, false); // NEVER truncate `Z_0`!
                    }
                    sc.z0_sites.push(q as u32);
                } else if i64::from(rc) <= g4 {
                    if sc.e_sites.len() >= COKER_MAX_E {
                        return (false, false); // NEVER truncate `E`!
                    }
                    sc.e_sites.push((q as u32, rc));
                }
            }
        }

        // 2. Column-echelon basis of `H_X[:, Z_0]` -> linear cokernel projector `R(.)`.
        sc.piv_bit.clear();
        sc.piv_cols.clear();
        let mut tmp = [0u64; COKER_MAX_M_WORDS];
        for i in 0..sc.z0_sites.len() {
            let q = sc.z0_sites[i] as usize;
            tmp[..mw].fill(0);
            for &c_u32 in code.vc(q) {
                let c = c_u32 as usize;
                tmp[c >> 6] |= 1u64 << (c & 63);
            }
            let n_piv = sc.piv_bit.len();
            for pi in 0..n_piv {
                let pb = sc.piv_bit[pi] as usize;
                if ((tmp[pb >> 6] >> (pb & 63)) & 1) != 0 {
                    let off = pi * mw;
                    for w in 0..mw {
                        tmp[w] ^= sc.piv_cols[off + w];
                    }
                }
            }
            // Find lowest set bit in `tmp[..mw]`.
            let mut found_bit = None;
            for w in 0..mw {
                if tmp[w] != 0 {
                    found_bit = Some((w << 6) + (tmp[w].trailing_zeros() as usize));
                    break;
                }
            }
            if let Some(pb) = found_bit {
                sc.piv_bit.push(pb as u16);
                sc.piv_cols.extend_from_slice(&tmp[..mw]);
            }
        }

        // Project `s_tilde = R(state.syndrome)`.
        let mut s_tilde = [0u64; COKER_MAX_M_WORDS];
        s_tilde[..mw].copy_from_slice(&state.syndrome[..mw]);
        let n_piv = sc.piv_bit.len();
        for pi in 0..n_piv {
            let pb = sc.piv_bit[pi] as usize;
            if ((s_tilde[pb >> 6] >> (pb & 63)) & 1) != 0 {
                let off = pi * mw;
                for w in 0..mw {
                    s_tilde[w] ^= sc.piv_cols[off + w];
                }
            }
        }
        let s_nonzero = s_tilde[..mw].iter().any(|&w| w != 0);
        if sc.e_sites.is_empty() {
            return (s_nonzero, false);
        }
        let s_hash = linear_vec_hash(&s_tilde[..mw]);

        // Project every `q in E` -> `m_q = R(H_X[:, q])`.
        let ne = sc.e_sites.len();
        sc.e_proj.clear();
        sc.e_proj.reserve(ne * mw);
        sc.e_hash.clear();
        for i in 0..ne {
            let q = sc.e_sites[i].0 as usize;
            tmp[..mw].fill(0);
            for &c_u32 in code.vc(q) {
                let c = c_u32 as usize;
                tmp[c >> 6] |= 1u64 << (c & 63);
            }
            for pi in 0..n_piv {
                let pb = sc.piv_bit[pi] as usize;
                if ((tmp[pb >> 6] >> (pb & 63)) & 1) != 0 {
                    let off = pi * mw;
                    for w in 0..mw {
                        tmp[w] ^= sc.piv_cols[off + w];
                    }
                }
            }
            sc.e_hash.push(linear_vec_hash(&tmp[..mw]));
            sc.e_proj.extend_from_slice(&tmp[..mw]);
        }

        // Interleaved balanced split `E = E_L ⊔ E_R` sorted by `(rc4, site)`.
        sc.e_left.clear();
        sc.e_right.clear();
        let mut order: [u8; COKER_MAX_E] = [0; COKER_MAX_E];
        for i in 0..ne {
            order[i] = i as u8;
        }
        order[..ne].sort_unstable_by_key(|&idx| {
            let (q, rc) = sc.e_sites[idx as usize];
            (rc, q)
        });
        for pos in 0..ne {
            if (pos & 1) == 0 {
                sc.e_left.push(order[pos]);
            } else {
                sc.e_right.push(order[pos]);
            }
        }

        // Enumerate ALL subsets `L ⊆ E_L` with `cost(L) <= g4` (covers `(0, g4)` & `(g4, 0)`!).
        sc.reset_coker_table();
        let g4_u8 = g4 as u8;

        fn enum_left(
            sc: &mut W33MitmScratch,
            start: usize,
            cur_cost: u8,
            cur_hash: u64,
            g4: u8,
            chosen: &mut [u8; 7],
            len: usize,
        ) -> bool {
            if !sc.insert_coker(CokerRec {
                hash: cur_hash,
                next: NIL,
                cost: cur_cost,
                len: len as u8,
                e_idxs: *chosen,
            }) {
                return false;
            }
            if cur_cost >= g4 || len >= 7 {
                return true;
            }
            let nl = sc.e_left.len();
            for i in start..nl {
                let ei = sc.e_left[i] as usize;
                let nc = cur_cost + sc.e_sites[ei].1;
                if nc > g4 {
                    break; // sorted by ascending `rc`!
                }
                chosen[len] = ei as u8;
                let nh = cur_hash ^ sc.e_hash[ei];
                if !enum_left(sc, i + 1, nc, nh, g4, chosen, len + 1) {
                    return false;
                }
            }
            true
        }

        let mut l_chosen = [0u8; 7];
        if !enum_left(sc, 0, 0, 0, g4_u8, &mut l_chosen, 0) {
            return (false, false);
        }

        // Enumerate ALL subsets `R ⊆ E_R` with `cost(R) <= g4` and verify word-for-word!
        let mut r_chosen = [0u8; 7];
        let mut r_count = 0usize;
        let mut hit_count = 0usize;
        let mut union_e = [0u64; 4];
        let mut aborted = false;

        #[allow(clippy::too_many_arguments)]
        fn enum_right(
            sc: &W33MitmScratch,
            mw: usize,
            s_tilde: &[u64; COKER_MAX_M_WORDS],
            s_hash: u64,
            start: usize,
            cur_cost: u8,
            cur_hash: u64,
            g4: u8,
            r_chosen: &mut [u8; 7],
            r_len: usize,
            r_count: &mut usize,
            hit_count: &mut usize,
            union_e: &mut [u64; 4],
            aborted: &mut bool,
        ) {
            if *aborted {
                return;
            }
            *r_count += 1;
            if *r_count > COKER_MAX_R {
                *aborted = true;
                return;
            }

            let target = s_hash ^ cur_hash;
            let mut idx = sc.bucket_head(target);
            let mut acc = [0u64; COKER_MAX_M_WORDS];
            while idx != NIL {
                let rec = sc.coker_recs[idx as usize];
                idx = rec.next;
                if rec.hash != target || rec.cost + cur_cost > g4 {
                    continue;
                }
                // Exact word-for-word check: `m(L) ^ m(R) == s_tilde`!
                acc[..mw].copy_from_slice(&s_tilde[..mw]);
                for li in 0..(rec.len as usize) {
                    let off = (rec.e_idxs[li] as usize) * mw;
                    for w in 0..mw {
                        acc[w] ^= sc.e_proj[off + w];
                    }
                }
                for ri in 0..r_len {
                    let off = (r_chosen[ri] as usize) * mw;
                    for w in 0..mw {
                        acc[w] ^= sc.e_proj[off + w];
                    }
                }
                if acc[..mw].iter().all(|&x| x == 0) {
                    *hit_count += 1;
                    for li in 0..(rec.len as usize) {
                        let ei = rec.e_idxs[li] as usize;
                        union_e[ei >> 6] |= 1u64 << (ei & 63);
                    }
                    for ri in 0..r_len {
                        let ei = r_chosen[ri] as usize;
                        union_e[ei >> 6] |= 1u64 << (ei & 63);
                    }
                    if *hit_count > COKER_MAX_HITS {
                        *aborted = true;
                        return;
                    }
                }
            }

            if cur_cost >= g4 || r_len >= 7 {
                return;
            }
            let nr = sc.e_right.len();
            for i in start..nr {
                let ei = sc.e_right[i] as usize;
                let nc = cur_cost + sc.e_sites[ei].1;
                if nc > g4 {
                    break;
                }
                r_chosen[r_len] = ei as u8;
                enum_right(
                    sc,
                    mw,
                    s_tilde,
                    s_hash,
                    i + 1,
                    nc,
                    cur_hash ^ sc.e_hash[ei],
                    g4,
                    r_chosen,
                    r_len + 1,
                    r_count,
                    hit_count,
                    union_e,
                    aborted,
                );
                if *aborted {
                    return;
                }
            }
        }

        enum_right(
            sc,
            mw,
            &s_tilde,
            s_hash,
            0,
            0,
            0,
            g4_u8,
            &mut r_chosen,
            0,
            &mut r_count,
            &mut hit_count,
            &mut union_e,
            &mut aborted,
        );

        if aborted {
            return (false, false);
        }
        if hit_count == 0 {
            return (true, false);
        }
        // Exact `Lock-0`: any `q in E` absent from `union_E` cannot appear in ANY valid completion!
        if allow_lock {
            for ei in 0..ne {
                if ((union_e[ei >> 6] >> (ei & 63)) & 1) == 0 {
                    sc.coker_locked.push(sc.e_sites[ei].0);
                }
            }
        }
        (false, !sc.coker_locked.is_empty())
    });

    if pruned {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        state.set_trace_tag(trace_tag);
        return PruneDecision::Prune(PruneReason::Fractional);
    }

    if locked_any && allow_lock {
        if dual_pdep {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        let mut zero_avail = false;
        let mut blocked = 0usize;
        let mut mutated_d4 = false;
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        W33_MITM_SCRATCH.with(|cell| {
            let sc = cell.borrow();
            for &q_u32 in &sc.coker_locked {
                let q = q_u32 as usize;
                let w = q >> 6;
                let bit = 1u64 << (q & 63);
                if (state.free_mask[w] & bit) == 0 {
                    continue;
                }
                if !state.block_site_and_queue_unit(code, q) {
                    zero_avail = true;
                    break;
                }
                if use_u_alive && (state.u_alive[w] & bit) != 0 {
                    state.u_alive[w] &= !bit;
                    state.u_alive_count = state.u_alive_count.saturating_sub(1);
                }
                if state.d4_valid && w < state.d4_scratch.b0.len() {
                    state.d4_scratch.b0[w] &= !bit;
                    state.d4_scratch.b1[w] &= !bit;
                    state.d4_scratch.b2[w] &= !bit;
                    mutated_d4 = true;
                }
                if state.used_bitboard_d2 && w < state.load_ge1.len() {
                    state.load_ge1[w] &= !bit;
                    state.load_ge2[w] &= !bit;
                }
                blocked += 1;
            }
        });
        if dual_pdep && mutated_d4 {
            state.d4_pure_row_h = false;
            state.d4_prefix_dep = true;
        }
        let created_unit = !state.s1_unit_q.is_empty();
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        if created_unit {
            state.s1_need_full_scan = true;
        }
        if zero_avail || (use_u_alive && state.u_alive_count == 0) {
            state.set_trace_tag(trace_tag);
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if blocked > 0 && (created_unit || blocked >= 4) && state.g6rc_restarts < 2 {
            state.s1_need_full_scan = true;
            state.g6rc_restarts += 1;
            state.s18_rearm = true;
            state.prep_restart = true;
        }
    }

    PruneDecision::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn mitm8_slack2_captures_triple_inside_packed_check() {
        // 10-site code with 2 disjoint odd checks `c0=[0,1,2,3]`, `c1=[4,5]`, plus `c2=[0,1,6]`,
        // `c3=[2,6]`, `c4=[4,7]`, `c5=[7,8,9]`:
        // Select site 9? Even cleaner: build exact witness `{0, 1, 2, 4}` (weight 4, hits `c0` 3 times!)
        // at `eff_b = 4` (`p = 2, slack = 2`) where `p_0 = 0 < u = 1 < v = 2` inside `c0`!
        let prob = SectorProblem {
            label: "w33_mitm8_triple".to_string(),
            sector: Sector::Z,
            n: 10,
            checks: vec![
                BitVec::from_support(10, &[0, 1, 2, 3, 9]).unwrap(), // c0: unsat after selecting 9
                BitVec::from_support(10, &[4, 5, 9]).unwrap(),       // c1: unsat after selecting 9
                BitVec::from_support(10, &[0, 1, 2, 4]).unwrap(),    // c2: sat
                BitVec::from_support(10, &[3, 5, 6, 7]).unwrap(),    // c3: sat
                BitVec::from_support(10, &[0, 1, 6, 8]).unwrap(),    // c4: sat
                BitVec::from_support(10, &[2, 4, 7, 8]).unwrap(),    // c5: sat
                BitVec::from_support(10, &[0, 2, 3, 5]).unwrap(),    // c6: sat (kills {2,4}, {0,4})
                BitVec::from_support(10, &[3, 6, 8]).unwrap(),       // c7: sat (kills {3,5})
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let col1 = Col1Map::build(&code.col_syn_hash);
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 9);
        st.flip_add(&code, 9, false); // c0, c1 unsat; `{0, 1, 2, 4}` is a valid weight-4 completion hitting c0 3 times!
        // Block site 3 and site 5? Keep them free so `|c0|=4, |c1|=2`; verify `{0, 1, 2, 4}` is found!
        // Note: `{0, 4}` fails c4 (`{0}` odd!) and c5 (`{4}` odd!), `{3, 4}` fails c3 (`{3}` odd!),
        // `{0, 1, 2, 4}` is the UNIQUE completion of weight <= 4!
        let dec = solve_w33_mitm8(&code, &mut st, &col1, 1, 4, "test_triple");
        match dec {
            PruneDecision::Witness(w) => {
                assert_eq!(w.weight, 5, "9 + {{0,1,2,4}} = weight 5 witness");
            }
            other => panic!("expected Witness finding 3-hit triple inside c0, got {other:?}"),
        }
    }

    #[test]
    fn mitm8_col1_only_2site_finish_finds_u_gt_v_and_b8_p7_slack1_boundary() {
        // 1. Verify `finish_2_nonzero` accepts `u > v` when the chosen odd check `r` holds ONLY `u > v`!
        let prob2 = SectorProblem {
            label: "w33_mitm8_ugtv2".to_string(),
            sector: Sector::Z,
            n: 9,
            checks: vec![
                BitVec::from_support(9, &[6, 7, 8]).unwrap(),    // c0 unsat after selecting 8 (`{6, 7}`)
                BitVec::from_support(9, &[0, 1, 2, 8]).unwrap(), // c1 unsat after selecting 8 (`{0, 1, 2}`)
                BitVec::from_support(9, &[0, 6]).unwrap(),       // c2 sat -> x_0 == x_6!
                BitVec::from_support(9, &[7, 3, 4]).unwrap(),    // c3 sat -> blocks `{1, 7}` alone
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob2).unwrap();
        let col1 = Col1Map::build(&code.col_syn_hash);
        let mut st = SearchState::new(&code, 8);
        st.block_site(&code, 8);
        st.flip_add(&code, 8, false);
        let mut sc = W33MitmScratch::default();
        sc.ensure_n(code.n);
        let ep = sc.next_site_epoch();
        for q in 0..8 {
            sc.elig_mark[q] = ep;
            sc.rc4[q] = 4;
            sc.alive_elig.push(q as u32);
        }
        let out = run_prefix_pairs(&code, &mut st, &col1, &mut sc, 1, 2, 8, ep);
        match out {
            CloseOutcome::Witness(w) => {
                assert_eq!(w.support, vec![0, 6, 8]);
            }
            _ => panic!("must find weight-2 completion {{0, 6}} with u=6 > v=0 via Col1Map!"),
        }

        // 2. Regression boundary `(eff_b = 8, p = 7, slack = 1)`: 7 disjoint odd checks of size 2
        //    plus 1 outside site (`n = 16`, site 15 selected): must NOT panic and must find witness!
        let mut checks7 = Vec::new();
        for i in 0..7 {
            checks7.push(BitVec::from_support(16, &[2 * i, 2 * i + 1, 15]).unwrap());
        }
        let prob7 = SectorProblem {
            label: "w33_mitm8_p7_slack1".to_string(),
            sector: Sector::Z,
            n: 16,
            checks: checks7,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code7 = CsrCode::from_sector_problem(&prob7).unwrap();
        let col1_7 = Col1Map::build(&code7.col_syn_hash);
        let mut st7 = SearchState::new(&code7, 10);
        st7.block_site(&code7, 15);
        st7.flip_add(&code7, 15, false); // 7 disjoint odd checks unsat!
        let dec7 = solve_w33_mitm8(&code7, &mut st7, &col1_7, 1, 8, "test_p7_s1");
        assert!(
            matches!(dec7, PruneDecision::Witness(ref w) if w.weight == 8),
            "must close (eff_b=8, p=7, slack=1) cleanly without panic, got {dec7:?}"
        );
    }

    #[test]
    fn cokermitm_prunes_and_locks_with_all_cost_on_one_side() {
        // 100% realizable incoming D4 (`4*c0 + 4*c1 + 4*c2 + 1*c3` -> `T4 = 13`, `budget = 4` -> `g4 = 3`!):
        // Select site 11 (`free = {0..10}`):
        //   c0=[0,1,11], c1=[6,7,11], c2=[8,9,11], c3=[2,3,11], c4=[2,4,11] unsat; c5=[3,4,10] sat.
        //   `Z_0 = {0, 1, 6, 7, 8, 9}` (`load4 = 4`), `E = {2, 3}` (`load4 = 1` -> `rc4 = 3`),
        //   `{4, 10}` have `rc4 = 4 > 3`.
        //   Only `x_E = {2}` (cost 3, all on one side!) satisfies `R(H_X x_E) = s_tilde`:
        //   - Case 1 (site `2` free): `{2}` hits -> site `3` is absent from `union_E` -> LOCKED-0!
        //   - Case 2 (site `2` blocked): ZERO hits at `g4 = 3` -> PRUNES!
        let prob = SectorProblem {
            label: "w33_coker_test".to_string(),
            sector: Sector::Z,
            n: 12,
            checks: vec![
                BitVec::from_support(12, &[0, 1, 11]).unwrap(),
                BitVec::from_support(12, &[6, 7, 11]).unwrap(),
                BitVec::from_support(12, &[8, 9, 11]).unwrap(),
                BitVec::from_support(12, &[2, 3, 11]).unwrap(),
                BitVec::from_support(12, &[2, 4, 11]).unwrap(),
                BitVec::from_support(12, &[3, 4, 10]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut st = SearchState::new(&code, 10);
        st.block_site(&code, 11);
        st.flip_add(&code, 11, false);
        st.d4_valid = true;
        st.d4_pure_row_h = true;
        st.d4_scratch.ensure_words(code.n_words);
        st.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9);
        st.d4_scratch.b0[0] = (1 << 2) | (1 << 3);
        st.d4_scratch.total = 13;

        let dec = run_w33_cokermitm(&code, &mut st, 1, 4, true, "test_coker_lock");
        assert!(matches!(dec, PruneDecision::Continue));
        assert!(!st.is_forbidden(2), "site 2 is in the unique cost-3 solution");
        assert!(st.is_forbidden(3), "site 3 must be locked-0");

        let mut st2 = SearchState::new(&code, 10);
        st2.block_site(&code, 11);
        st2.flip_add(&code, 11, false);
        st2.block_site(&code, 2);
        st2.d4_valid = true;
        st2.d4_pure_row_h = true;
        st2.d4_scratch.ensure_words(code.n_words);
        st2.d4_scratch.b2[0] = (1 << 0) | (1 << 1) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9);
        st2.d4_scratch.b0[0] = 1 << 3;
        st2.d4_scratch.total = 13;
        let dec2 = run_w33_cokermitm(&code, &mut st2, 1, 4, true, "test_coker_prune");
        assert!(matches!(dec2, PruneDecision::Prune(PruneReason::Fractional)));
    }

    #[test]
    fn mitm8_and_mitm2_end_to_end_exact_parity_and_mt_determinism_vs_p0() {
        let prob = SectorProblem {
            label: "w33_mitm_e2e_ext16".to_string(),
            sector: Sector::Z,
            n: 16,
            checks: vec![
                BitVec::from_support(16, &[1, 3, 5, 7, 9, 11, 13, 15]).unwrap(),
                BitVec::from_support(16, &[2, 3, 6, 7, 10, 11, 14, 15]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(16, &[8, 9, 10, 11, 12, 13, 14, 15]).unwrap(),
                BitVec::from_support(
                    16,
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                )
                .unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(16, &[0, 1, 2, 3]).unwrap(),
                BitVec::from_support(16, &[4, 5, 6, 7]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        for tok in ["w28-base+w33mitm8", "w28-base+w33mitm2", "w28-base+w33mitm8+w33mitm2"] {
            for cutoff in [3usize, 4, 6] {
                let mut cfg1 = crate::state::SolverConfig::default();
                cfg1.cutoff = cutoff;
                cfg1.threads = 1;
                let r_p0 = crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg1).unwrap();
                let r_t1 = crate::protocols::run_sector_problem_by_name(tok, &prob, &cfg1).unwrap();
                let mut cfg4 = cfg1.clone();
                cfg4.threads = 4;
                let r_t4 = crate::protocols::run_sector_problem_by_name(tok, &prob, &cfg4).unwrap();
                assert_eq!(r_p0.status, r_t1.status, "{tok} cutoff={cutoff}");
                assert_eq!(r_t1.status, r_t4.status, "{tok} cutoff={cutoff}");
                if cutoff == 3 {
                    assert_eq!(r_t1.status, crate::state::SearchStatus::Excluded);
                    assert_eq!(r_t1.stats.nodes, r_t4.stats.nodes, "{tok} nodes(4)==nodes(1)");
                } else {
                    assert_eq!(r_t1.status, crate::state::SearchStatus::Witness);
                    assert!(r_t1.witness.as_ref().unwrap().weight <= cutoff);
                }
            }
        }
    }
}
