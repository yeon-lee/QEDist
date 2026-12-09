//! Wave 34 Pillar `W34-B1` (`--w34-primal-isd` / `+w34primal`):
//! Deterministic Primal Witness Hunter (TRUE Gauss-Jordan `H_X`-BFS & `H_Z`-BFS RREF +
//! 256-Site Orbit/BFS Prefix-Window RREF + `QDistRnd` + Fast 1-Opt / Overlapping 2-Opt / Tabu-2
//! `H_Z` Coset Descent).
//!
//! - Deterministic integer fuel bounds each attempt. A wall deadline may stop the optional hunt.
//! - On a miss, the witness hunt leaves the search state, statistics, frontier tasks,
//!   nogoods and dependency counters unchanged, so the exclusion search starts from the same state.
//! - **Supports BOTH whole-sector (`anchor_site == 0`) AND `AnchorStripe` (`anchor_site < n`) tasks:**
//!   enforces `support.iter().any(|&q| q >= code.anchor_site)` whenever `code.anchor_site > 0`.
//! - **Exact full-rank verification:** every returned witness is independently verified against
//!   `code.in_kernel_words` (`H_X c == 0`), `code.stab_basis.is_nontrivial_words` (`c ∉ row(H_Z)`),
//!   and `1 <= |c| <= effective_w` (never trusting truncated signatures, even for `k = 166` or `k > 256`!).
//! - **100% pure portable safe Rust (`0` `unsafe`, zero AVX-512 intrinsics).**

use std::time::Instant;

use qedist_core::lp::SectorProblem;

use crate::csr::CsrCode;
use crate::simd::resolve_isa_level;
use crate::state::{SearchResult, SearchStatus, SolverConfig, SolverStats, Witness};

const WIN_MAX_SITES: usize = 256;
const WIN_MAX_ROWS: usize = 512;
const FULL_MAX_N: usize = 2048;
const FULL_MAX_M: usize = 2048;
const QDISTRND_MAX_N: usize = 1536;
const QDISTRND_MAX_M: usize = 1536;

const FUEL_FULL_SEED: u32 = 4_000_000;
const FUEL_WIN_DESC: u32 = 120_000;
const FUEL_QDISTRND_SEED: u32 = 3_000_000;
const FUEL_INLINE_1OPT: u32 = 12_000;
const FUEL_DESCENT_TOTAL: u32 = 400_000;

const MAX_TOP_CANDS: usize = 32;
const MAX_LOCAL_FVS: usize = 64;

fn deadline_reached(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|end| Instant::now() >= end)
}

type Sig4 = [u64; 4];
type Tag256 = [u64; 4];
type WindowPivot = ([u64; 8], Tag256);

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn xor_sig(a: Sig4, b: Sig4) -> Sig4 {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline(always)]
fn sig_is_zero(a: Sig4) -> bool {
    (a[0] | a[1] | a[2] | a[3]) == 0
}

#[inline(always)]
fn tag_popcnt(t: Tag256) -> usize {
    (t[0].count_ones() + t[1].count_ones() + t[2].count_ones() + t[3].count_ones()) as usize
}

#[inline(always)]
fn charge(fuel: &mut u32, cost: u32) -> bool {
    if let Some(rem) = fuel.checked_sub(cost) {
        *fuel = rem;
        true
    } else {
        *fuel = 0;
        false
    }
}

struct SigInfo {
    has_d64: bool,
    has_d256: bool,
    has_fast_sig: bool,
}

impl SigInfo {
    fn from_code(code: &CsrCode) -> Self {
        let has_d64 =
            code.g > 0 && (1..=64).contains(&code.dual_k) && code.dual_col_u64.len() >= code.n;
        let has_d256 = code.g > 0
            && (65..=256).contains(&code.dual_k)
            && code.dual_k_words == code.dual_k.div_ceil(64)
            && code.dual_k_words <= 4
            && code.dual_col_words.len() >= code.n * code.dual_k_words;
        Self {
            has_d64,
            has_d256,
            has_fast_sig: has_d64 || has_d256,
        }
    }

    #[inline(always)]
    fn site_sig(&self, code: &CsrCode, q: usize) -> Sig4 {
        if self.has_d64 {
            [code.dual_col_u64[q], 0, 0, 0]
        } else if self.has_d256 {
            let kw = code.dual_k_words;
            let off = q * kw;
            let mut s = [0u64; 4];
            for j in 0..kw {
                s[j] = code.dual_col_words[off + j];
            }
            s
        } else {
            [0u64; 4]
        }
    }

    #[inline]
    fn words_nontrivial(&self, code: &CsrCode, words: &[u64], sig: Sig4) -> bool {
        if code.g == 0 {
            return words.iter().any(|&w| w != 0);
        }
        if self.has_fast_sig {
            !sig_is_zero(sig)
        } else {
            code.stab_basis.is_nontrivial_words(words)
        }
    }
}

#[inline]
fn popcnt_slice(words: &[u64]) -> usize {
    let mut s = 0usize;
    for &w in words {
        s += w.count_ones() as usize;
    }
    s
}

/// Independent zero-trust witness verifier: checks `1 <= |c| <= effective_w`, `H_X c == 0`,
/// `c ∉ row(H_Z)`, and `AnchorStripe` suffix-touch contract (`anchor_site > 0`).
fn verify_candidate_witness(code: &CsrCode, words: &[u64], effective_w: usize) -> Option<Witness> {
    let nw = code.n_words;
    if words.len() < nw || effective_w == 0 {
        return None;
    }
    let mut clean = vec![0u64; nw];
    clean.copy_from_slice(&words[..nw]);
    let rem_bits = code.n & 63;
    if rem_bits != 0 && nw > 0 {
        clean[nw - 1] &= (1u64 << rem_bits) - 1;
    }
    let wt = popcnt_slice(&clean);
    if wt == 0 || wt > effective_w {
        return None;
    }
    if code.parity.even && (wt & 1) != 0 {
        return None;
    }
    if !code.in_kernel_words(&clean) {
        return None;
    }
    if code.g > 0 && !code.stab_basis.is_nontrivial_words(&clean) {
        return None;
    }
    let mut support = Vec::with_capacity(wt);
    for (wi, &word) in clean.iter().enumerate() {
        let mut x = word;
        let base = wi << 6;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            let q = base + b;
            if q < code.n {
                support.push(q);
            }
        }
    }
    if support.len() != wt {
        return None;
    }
    if code.anchor_site > 0 && !support.iter().any(|&q| q >= code.anchor_site) {
        return None;
    }
    Some(Witness {
        weight: wt,
        support,
    })
}

#[derive(Clone)]
struct CandVec {
    weight: usize,
    words: Vec<u64>,
    sig: Sig4,
}

fn push_top_cand(pool: &mut Vec<CandVec>, words: Vec<u64>, weight: usize, sig: Sig4, max_wt: usize) {
    if weight == 0 || weight > max_wt {
        return;
    }
    if pool.len() >= MAX_TOP_CANDS {
        let worst_idx = pool
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| c.weight)
            .map(|(i, _)| i)
            .unwrap_or(0);
        if weight >= pool[worst_idx].weight {
            return;
        }
        if pool.iter().any(|c| c.weight == weight && c.words == words) {
            return;
        }
        pool[worst_idx] = CandVec { weight, words, sig };
    } else {
        if pool.iter().any(|c| c.weight == weight && c.words == words) {
            return;
        }
        pool.push(CandVec { weight, words, sig });
    }
}

/// Build a deterministic `H_X`-Tanner-BFS qubit ordering starting at `seed`, capped at `max_sites`.
fn build_hx_bfs_prefix(
    code: &CsrCode,
    seed: usize,
    max_sites: usize,
    reverse_neighbors: bool,
) -> Vec<usize> {
    let n = code.n;
    let limit = max_sites.min(n);
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(limit);
    let mut head = 0usize;

    if limit > 0 {
        let s = seed % n;
        visited[s] = true;
        order.push(s);
    }

    let mut next_scan = 0usize;
    while order.len() < limit {
        if head >= order.len() {
            while next_scan < n && visited[next_scan] {
                next_scan += 1;
            }
            if next_scan >= n {
                break;
            }
            visited[next_scan] = true;
            order.push(next_scan);
            if order.len() >= limit {
                break;
            }
        }
        let u = order[head];
        head += 1;
        let checks = code.vc(u);
        if !reverse_neighbors {
            'fwd: for &c_u32 in checks {
                for &v_u32 in code.hr(c_u32 as usize) {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        visited[v] = true;
                        order.push(v);
                        if order.len() >= limit {
                            break 'fwd;
                        }
                    }
                }
            }
        } else {
            'rev: for &c_u32 in checks.iter().rev() {
                for &v_u32 in code.hr(c_u32 as usize).iter().rev() {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        visited[v] = true;
                        order.push(v);
                        if order.len() >= limit {
                            break 'rev;
                        }
                    }
                }
            }
        }
    }
    order
}

/// Build a deterministic `H_Z`-stabilizer-BFS qubit ordering starting at `seed` (`#102` #3:
/// empirically hits `w = 40` on `902-42-38` seed 0 vs `79` on `H_X`-BFS!).
fn build_hz_bfs_order(code: &CsrCode, seed: usize, reverse_neighbors: bool) -> Vec<usize> {
    let n = code.n;
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut head = 0usize;

    if n > 0 {
        let s = seed % n;
        visited[s] = true;
        order.push(s);
    }

    let mut next_scan = 0usize;
    while order.len() < n {
        if head >= order.len() {
            while next_scan < n && visited[next_scan] {
                next_scan += 1;
            }
            if next_scan >= n {
                break;
            }
            visited[next_scan] = true;
            order.push(next_scan);
        }
        let u = order[head];
        head += 1;
        let stabs = code.vg(u);
        if !reverse_neighbors {
            for &g_u32 in stabs {
                for &v_u32 in code.gr(g_u32 as usize) {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        visited[v] = true;
                        order.push(v);
                    }
                }
            }
        } else {
            for &g_u32 in stabs.iter().rev() {
                for &v_u32 in code.gr(g_u32 as usize).iter().rev() {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        visited[v] = true;
                        order.push(v);
                    }
                }
            }
        }
    }
    order
}

/// Compute verified `G`-orbits of `code.generators` (empty if no valid generators).
fn compute_generator_orbits(code: &CsrCode) -> Vec<Vec<usize>> {
    let n = code.n;
    if code.generators.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut orbits: Vec<Vec<usize>> = Vec::new();
    let mut queue = Vec::new();
    for s in 0..n {
        if visited[s] {
            continue;
        }
        visited[s] = true;
        queue.clear();
        queue.push(s);
        let mut qi = 0usize;
        while qi < queue.len() {
            let u = queue[qi];
            qi += 1;
            for gperm in &code.generators {
                if u < gperm.len() {
                    let v = gperm[u];
                    if v < n && !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
        }
        orbits.push(queue.clone());
    }
    orbits
}

/// Core 256-site / 512-row exact prefix elimination (`Tag256 = [u64; 4]`, fits 3 full 81-site orbits!).
fn insert_window_column(
    pivots: &mut [Option<WindowPivot>; WIN_MAX_ROWS],
    mut syndrome: [u64; 8],
    bit: u32,
    fuel: &mut u32,
) -> Result<Option<Tag256>, ()> {
    debug_assert!((bit as usize) < WIN_MAX_SITES);
    let mut tag = [0u64; 4];
    tag[(bit >> 6) as usize] = 1u64 << (bit & 63);

    loop {
        if !charge(fuel, 8) {
            return Err(());
        }
        let pivot = syndrome.iter().enumerate().find(|&(_, &w)| w != 0);
        let Some((word, &value)) = pivot else {
            return Ok(Some(tag));
        };
        let row = (word << 6) + (value.trailing_zeros() as usize);
        match &pivots[row] {
            Some((old_syn, old_tag)) => {
                if !charge(fuel, 12) {
                    return Err(());
                }
                for (dst, src) in syndrome.iter_mut().zip(old_syn.iter()) {
                    *dst ^= *src;
                }
                for k in 0..4 {
                    tag[k] ^= old_tag[k];
                }
            }
            None => {
                pivots[row] = Some((syndrome, tag));
                return Ok(None);
            }
        }
    }
}

/// Run a single 256-site prefix-window RREF on `candidates[..]` (stopping cleanly before any
/// site whose incident check rows would overflow `WIN_MAX_ROWS = 512`).
/// Keeps `sig == 0` stabilizer singles in the window list before testing pairs `g_f ^ g_h`!
#[allow(clippy::too_many_arguments)]
fn run_prefix_window(
    code: &CsrCode,
    sig_info: &SigInfo,
    candidates: &[usize],
    effective_w: usize,
    max_cand_wt: usize,
    row_to_local: &mut [u16],
    touched_rows: &mut Vec<usize>,
    top_cands: &mut Vec<CandVec>,
    mut fuel: u32,
    deadline: Option<Instant>,
) -> Option<Witness> {
    touched_rows.clear();
    let mut site_of_bit = [0usize; WIN_MAX_SITES];
    let mut site_sig = [[0u64; 4]; WIN_MAX_SITES];
    let mut pivots: [Option<WindowPivot>; WIN_MAX_ROWS] = [None; WIN_MAX_ROWS];
    let mut fvs: Vec<(Tag256, Sig4)> = Vec::new();
    let mut n_bits = 0usize;

    for &q in candidates {
        if deadline_reached(deadline) {
            return None;
        }
        if n_bits >= WIN_MAX_SITES || fuel == 0 {
            break;
        }
        let checks = code.vc(q);
        let mut new_rows = 0usize;
        for &c_u32 in checks {
            if row_to_local[c_u32 as usize] == u16::MAX {
                new_rows += 1;
            }
        }
        if touched_rows.len() + new_rows > WIN_MAX_ROWS {
            break;
        }
        let mut syn = [0u64; 8];
        for &c_u32 in checks {
            let c = c_u32 as usize;
            let mut lr = row_to_local[c];
            if lr == u16::MAX {
                lr = touched_rows.len() as u16;
                row_to_local[c] = lr;
                touched_rows.push(c);
            }
            let r = lr as usize;
            syn[r >> 6] |= 1u64 << (r & 63);
        }
        site_of_bit[n_bits] = q;
        site_sig[n_bits] = sig_info.site_sig(code, q);
        let bit = n_bits as u32;
        n_bits += 1;

        match insert_window_column(&mut pivots, syn, bit, &mut fuel) {
            Ok(Some(tag)) => {
                let mut sg = [0u64; 4];
                if sig_info.has_fast_sig {
                    for tw in 0..4 {
                        let mut tmp = tag[tw];
                        let base = tw << 6;
                        while tmp != 0 {
                            let b = base + (tmp.trailing_zeros() as usize);
                            tmp &= tmp - 1;
                            sg = xor_sig(sg, site_sig[b]);
                        }
                    }
                }
                let wt = tag_popcnt(tag);
                if fvs.len() < MAX_LOCAL_FVS {
                    fvs.push((tag, sg));
                }
                if wt <= max_cand_wt {
                    let mut words = vec![0u64; code.n_words];
                    for tw in 0..4 {
                        let mut tmp = tag[tw];
                        let base = tw << 6;
                        while tmp != 0 {
                            let b = base + (tmp.trailing_zeros() as usize);
                            tmp &= tmp - 1;
                            let site = site_of_bit[b];
                            words[site >> 6] |= 1u64 << (site & 63);
                        }
                    }
                    if sig_info.words_nontrivial(code, &words, sg) {
                        if wt <= effective_w {
                            if let Some(wit) = verify_candidate_witness(code, &words, effective_w) {
                                for &c in touched_rows.iter() {
                                    row_to_local[c] = u16::MAX;
                                }
                                return Some(wit);
                            }
                        }
                        push_top_cand(top_cands, words, wt, sg, max_cand_wt);
                    }
                }
            }
            Ok(None) => {}
            Err(()) => break,
        }
    }

    for &c in touched_rows.iter() {
        row_to_local[c] = u16::MAX;
    }

    // Test ALL pairs `g_f ^ g_h` (KEEPING `sig == 0` stabilizer singles in `fvs`!).
    let nf = fvs.len();
    for i in 0..nf {
        if deadline_reached(deadline) {
            return None;
        }
        let (ti, si) = fvs[i];
        for j in (i + 1)..nf {
            if !charge(&mut fuel, 4) {
                return None;
            }
            let (tj, sj) = fvs[j];
            let comb = [ti[0] ^ tj[0], ti[1] ^ tj[1], ti[2] ^ tj[2], ti[3] ^ tj[3]];
            let wt = tag_popcnt(comb);
            if wt == 0 || wt > max_cand_wt {
                continue;
            }
            let sg = xor_sig(si, sj);
            if sig_info.has_fast_sig && sig_is_zero(sg) {
                continue;
            }
            let mut words = vec![0u64; code.n_words];
            for tw in 0..4 {
                let mut tmp = comb[tw];
                let base = tw << 6;
                while tmp != 0 {
                    let b = base + (tmp.trailing_zeros() as usize);
                    tmp &= tmp - 1;
                    let site = site_of_bit[b];
                    words[site >> 6] |= 1u64 << (site & 63);
                }
            }
            if sig_info.words_nontrivial(code, &words, sg) {
                if wt <= effective_w {
                    if let Some(wit) = verify_candidate_witness(code, &words, effective_w) {
                        return Some(wit);
                    }
                }
                push_top_cand(top_cands, words, wt, sg, max_cand_wt);
            }
        }
    }
    None
}

/// Fast inline 1-opt greedy `H_Z` stabilizer reducer (used immediately on short Gauss-Jordan
/// fundamental vectors so `pk_b3_1270_W44` hits `w <= 44` on seed 0 and `top_cands` collects
/// 1-opt-reduced local minima like `w = 40` on `902-42-38`!).
fn fast_1opt_reduce(
    code: &CsrCode,
    words: &mut [u64],
    effective_w: usize,
    mut fuel: u32,
) -> (usize, Option<Witness>) {
    let nw = code.n_words;
    let mut wt = popcnt_slice(&words[..nw]);
    if wt <= effective_w {
        if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
            return (wt, Some(wit));
        }
    }
    let g_cnt = code.g;
    if g_cnt == 0 || fuel == 0 {
        return (wt, None);
    }

    let mut ov = vec![0u16; g_cnt];
    let mut active_stabs: Vec<u32> = Vec::new();
    let mut in_active = vec![false; g_cnt];
    for wi in 0..nw {
        let mut x = words[wi];
        let base = wi << 6;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            let q = base + b;
            if q >= code.n {
                break;
            }
            for &g_u32 in code.vg(q) {
                let g = g_u32 as usize;
                if ov[g] == 0 && !in_active[g] {
                    in_active[g] = true;
                    active_stabs.push(g_u32);
                }
                ov[g] += 1;
            }
        }
    }

    loop {
        if fuel == 0 {
            break;
        }
        let mut best_g: Option<usize> = None;
        let mut best_delta = 0i32;
        let mut write_idx = 0usize;
        for read_idx in 0..active_stabs.len() {
            let g_u32 = active_stabs[read_idx];
            let g = g_u32 as usize;
            let o = ov[g];
            if o == 0 {
                in_active[g] = false;
                continue;
            }
            active_stabs[write_idx] = g_u32;
            write_idx += 1;
            let d = (code.gr(g).len() as i32) - 2 * (o as i32);
            if d < best_delta || (d == best_delta && best_g.is_some_and(|bg| g < bg)) {
                best_delta = d;
                best_g = Some(g);
            }
        }
        active_stabs.truncate(write_idx);
        if !charge(&mut fuel, (write_idx as u32).max(1)) {
            break;
        }
        let Some(bg) = best_g else {
            break;
        };
        let supp = code.gr(bg);
        if !charge(&mut fuel, (supp.len() as u32).saturating_mul(2)) {
            break;
        }
        for &q_u32 in supp {
            let q = q_u32 as usize;
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            let was_set = (words[w] & bit) != 0;
            words[w] ^= bit;
            if was_set {
                wt -= 1;
                for &g2_u32 in code.vg(q) {
                    ov[g2_u32 as usize] -= 1;
                }
            } else {
                wt += 1;
                for &g2_u32 in code.vg(q) {
                    let g2 = g2_u32 as usize;
                    if ov[g2] == 0 && !in_active[g2] {
                        in_active[g2] = true;
                        active_stabs.push(g2_u32);
                    }
                    ov[g2] += 1;
                }
            }
        }
        if wt <= effective_w {
            if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
                return (wt, Some(wit));
            }
        }
    }
    (wt, None)
}

/// TRUE Gauss-Jordan Row-Space RREF under column ordering `col_order[0..n]` (`#102` #3):
/// Performs full forward+backward elimination on `H_X` so every free column `f` directly yields
/// its exact reduced fundamental kernel vector `g_f`, runs immediate fast 1-opt `H_Z` descent on
/// nontrivial `g_f`s, and tests shortest-pool pairs `g_f ^ g_h` (keeping `sig == 0` singles!).
#[allow(clippy::too_many_arguments)]
fn run_full_gj_rref(
    code: &CsrCode,
    sig_info: &SigInfo,
    col_order: &[usize],
    effective_w: usize,
    max_cand_wt: usize,
    top_cands: &mut Vec<CandVec>,
    mut fuel: u32,
    deadline: Option<Instant>,
) -> Option<Witness> {
    let n = code.n;
    let m = code.m;
    let nw = code.n_words;
    if col_order.len() != n {
        return None;
    }

    let mut pos_of_site = vec![0usize; n];
    for (j, &q) in col_order.iter().enumerate() {
        pos_of_site[q] = j;
    }

    // Build `m x nw` row matrix in permuted column order `0..n`!
    let mut rows = vec![0u64; m * nw];
    for r in 0..m {
        let roff = r * nw;
        for &q_u32 in code.hr(r) {
            let j = pos_of_site[q_u32 as usize];
            rows[roff + (j >> 6)] |= 1u64 << (j & 63);
        }
    }

    // Full forward + backward Gauss-Jordan RREF!
    let mut piv_col = vec![0usize; m];
    let mut is_piv = vec![false; n];
    let mut rank = 0usize;
    let mut completed_rref = true;

    for j in 0..n {
        if deadline_reached(deadline) {
            return None;
        }
        if rank >= m {
            break;
        }
        let jw = j >> 6;
        let jbit = 1u64 << (j & 63);
        let mut found = None;
        for r in rank..m {
            if (rows[r * nw + jw] & jbit) != 0 {
                found = Some(r);
                break;
            }
        }
        let Some(pr) = found else {
            continue;
        };
        if pr != rank {
            let off_a = rank * nw;
            let off_b = pr * nw;
            for wi in 0..nw {
                rows.swap(off_a + wi, off_b + wi);
            }
        }
        // Eliminate bit `j` from EVERY other row `i != rank` (both above and below)!
        let piv_off = rank * nw;
        for i in 0..m {
            if i == rank {
                continue;
            }
            let ioff = i * nw;
            if (rows[ioff + jw] & jbit) != 0 {
                if !charge(&mut fuel, nw as u32) {
                    completed_rref = false;
                    break;
                }
                for wi in 0..nw {
                    let pv = rows[piv_off + wi];
                    rows[ioff + wi] ^= pv;
                }
            }
        }
        if !completed_rref {
            break;
        }
        piv_col[rank] = j;
        is_piv[j] = true;
        rank += 1;
    }

    if !completed_rref {
        return None;
    }

    // Precompute `site_sig` for `col_order[piv_col[r]]` so extracting `g_f` is `O(rank)`!
    let mut piv_site = Vec::with_capacity(rank);
    let mut piv_sig = Vec::with_capacity(rank);
    for r in 0..rank {
        let q = col_order[piv_col[r]];
        piv_site.push(q);
        piv_sig.push(sig_info.site_sig(code, q));
    }

    let mut cur_sup = vec![0u64; nw];
    let mut local_fvs: Vec<CandVec> = Vec::with_capacity(MAX_LOCAL_FVS);
    let mut inline_1opt_budget = 48usize;

    for f in 0..n {
        if deadline_reached(deadline) {
            return None;
        }
        if is_piv[f] {
            continue;
        }
        let fw = f >> 6;
        let fbit = 1u64 << (f & 63);
        let fq = col_order[f];
        cur_sup.fill(0);
        cur_sup[fq >> 6] |= 1u64 << (fq & 63);
        let mut cur_sig = sig_info.site_sig(code, fq);
        let mut wt = 1usize;

        for r in 0..rank {
            if (rows[r * nw + fw] & fbit) != 0 {
                let pq = piv_site[r];
                cur_sup[pq >> 6] |= 1u64 << (pq & 63);
                if sig_info.has_fast_sig {
                    cur_sig = xor_sig(cur_sig, piv_sig[r]);
                }
                wt += 1;
            }
        }

        // Keep up to `MAX_LOCAL_FVS` shortest raw `g_f` (INCLUDING `sig == 0` singles!) for pairs!
        if local_fvs.len() < MAX_LOCAL_FVS {
            local_fvs.push(CandVec {
                weight: wt,
                words: cur_sup.clone(),
                sig: cur_sig,
            });
        } else {
            let worst = local_fvs
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| v.weight)
                .map(|(i, _)| i)
                .unwrap_or(0);
            if wt < local_fvs[worst].weight {
                local_fvs[worst] = CandVec {
                    weight: wt,
                    words: cur_sup.clone(),
                    sig: cur_sig,
                };
            }
        }

        let nontriv = sig_info.words_nontrivial(code, &cur_sup, cur_sig);
        if !nontriv {
            continue;
        }
        if wt <= effective_w {
            if let Some(wit) = verify_candidate_witness(code, &cur_sup, effective_w) {
                return Some(wit);
            }
        }
        if wt <= max_cand_wt {
            if code.g > 0 && inline_1opt_budget > 0 {
                inline_1opt_budget -= 1;
                let mut red = cur_sup.clone();
                let (red_wt, wit_opt) = fast_1opt_reduce(code, &mut red, effective_w, FUEL_INLINE_1OPT);
                if let Some(wit) = wit_opt {
                    return Some(wit);
                }
                push_top_cand(top_cands, red, red_wt, cur_sig, max_cand_wt);
            } else {
                push_top_cand(top_cands, cur_sup.clone(), wt, cur_sig, max_cand_wt);
            }
        }
    }

    // Pairwise XOR over `local_fvs` (including zero-signature singles)!
    let nf = local_fvs.len();
    let mut tmp = vec![0u64; nw];
    for i in 0..nf {
        if deadline_reached(deadline) {
            return None;
        }
        for j in (i + 1)..nf {
            if !charge(&mut fuel, nw as u32) {
                return None;
            }
            let sg = xor_sig(local_fvs[i].sig, local_fvs[j].sig);
            if sig_info.has_fast_sig && sig_is_zero(sg) {
                continue;
            }
            let mut wt = 0usize;
            for wi in 0..nw {
                let w = local_fvs[i].words[wi] ^ local_fvs[j].words[wi];
                tmp[wi] = w;
                wt += w.count_ones() as usize;
            }
            if wt == 0 || wt > max_cand_wt {
                continue;
            }
            if sig_info.words_nontrivial(code, &tmp, sg) {
                if wt <= effective_w {
                    if let Some(wit) = verify_candidate_witness(code, &tmp, effective_w) {
                        return Some(wit);
                    }
                }
                push_top_cand(top_cands, tmp.clone(), wt, sg, max_cand_wt);
            }
        }
    }
    None
}

/// Incremental `H_Z` stabilizer coset reducer:
/// 1. Exact 1-Opt greedy descent (`Delta_g = |h_g| - 2 * |c ∩ h_g| < 0`)
/// 2. Exact Overlapping 2-Opt descent (`h_i ^ h_j` sharing a qubit in `h_i \ c`, including `ov[g2] == 0`!)
/// 3. Deterministic Tabu-2 walk (escaping 1-opt/2-opt local minima like `w = 40 -> 38` on `902-42-38`!)
fn coset_reduce_candidate(
    code: &CsrCode,
    words: &mut [u64],
    effective_w: usize,
    do_tabu: bool,
    fuel: &mut u32,
    deadline: Option<Instant>,
) -> Option<Witness> {
    let g_cnt = code.g;
    if g_cnt == 0 || *fuel == 0 {
        return verify_candidate_witness(code, words, effective_w);
    }
    let nw = code.n_words;
    let mut wt = popcnt_slice(&words[..nw]);
    if wt <= effective_w {
        if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
            return Some(wit);
        }
    }

    let mut ov = vec![0u16; g_cnt];
    let mut active_stabs: Vec<u32> = Vec::new();
    let mut in_active = vec![false; g_cnt];
    for wi in 0..nw {
        let mut x = words[wi];
        let base = wi << 6;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            let q = base + b;
            if q >= code.n {
                break;
            }
            for &g_u32 in code.vg(q) {
                let g = g_u32 as usize;
                if ov[g] == 0 && !in_active[g] {
                    in_active[g] = true;
                    active_stabs.push(g_u32);
                }
                ov[g] += 1;
            }
        }
    }

    let flip_stab = |g: usize,
                     words: &mut [u64],
                     wt: &mut usize,
                     ov: &mut [u16],
                     active_stabs: &mut Vec<u32>,
                     in_active: &mut [bool],
                     fuel: &mut u32|
     -> bool {
        let supp = code.gr(g);
        if !charge(fuel, (supp.len() as u32).saturating_mul(2)) {
            return false;
        }
        for &q_u32 in supp {
            let q = q_u32 as usize;
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            let was_set = (words[w] & bit) != 0;
            words[w] ^= bit;
            if was_set {
                *wt -= 1;
                for &g2_u32 in code.vg(q) {
                    ov[g2_u32 as usize] -= 1;
                }
            } else {
                *wt += 1;
                for &g2_u32 in code.vg(q) {
                    let g2 = g2_u32 as usize;
                    if ov[g2] == 0 && !in_active[g2] {
                        in_active[g2] = true;
                        active_stabs.push(g2_u32);
                    }
                    ov[g2] += 1;
                }
            }
        }
        true
    };

    let mut seen_pair_mark = vec![0u32; g_cnt];
    let mut pair_ep = 0u32;

    let run_local_opt = |words: &mut [u64],
                         wt: &mut usize,
                         ov: &mut [u16],
                         active_stabs: &mut Vec<u32>,
                         in_active: &mut [bool],
                         seen_pair_mark: &mut [u32],
                         pair_ep: &mut u32,
                         fuel: &mut u32|
     -> Option<Witness> {
        loop {
            if deadline_reached(deadline) {
                return None;
            }
            if *fuel == 0 {
                return None;
            }
            let mut best_g: Option<usize> = None;
            let mut best_delta = 0i32;
            let mut write_idx = 0usize;
            for read_idx in 0..active_stabs.len() {
                let g_u32 = active_stabs[read_idx];
                let g = g_u32 as usize;
                let o = ov[g];
                if o == 0 {
                    in_active[g] = false;
                    continue;
                }
                active_stabs[write_idx] = g_u32;
                write_idx += 1;
                let d = (code.gr(g).len() as i32) - 2 * (o as i32);
                if d < best_delta || (d == best_delta && best_g.is_some_and(|bg| g < bg)) {
                    best_delta = d;
                    best_g = Some(g);
                }
            }
            active_stabs.truncate(write_idx);
            if !charge(fuel, (write_idx as u32).max(1)) {
                return None;
            }

            if let Some(bg) = best_g {
                if !flip_stab(bg, words, wt, ov, active_stabs, in_active, fuel) {
                    return None;
                }
                if *wt <= effective_w {
                    if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
                        return Some(wit);
                    }
                }
                continue;
            }

            // Overlapping two-move improvement (including `ov[g2] == 0`):
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_pair_delta = 0i32;
            let mut g1_list: Vec<usize> = active_stabs
                .iter()
                .map(|&x| x as usize)
                .filter(|&g| (code.gr(g).len() as i32) - 2 * (ov[g] as i32) <= 4)
                .collect();
            g1_list.sort_unstable();

            for &g1 in &g1_list {
                if *fuel == 0 {
                    break;
                }
                let s1 = code.gr(g1);
                let d1 = (s1.len() as i32) - 2 * (ov[g1] as i32);
                *pair_ep = pair_ep.wrapping_add(1);
                if *pair_ep == 0 {
                    seen_pair_mark.fill(0);
                    *pair_ep = 1;
                }
                let ep = *pair_ep;
                for &q_u32 in s1 {
                    let q = q_u32 as usize;
                    if ((words[q >> 6] >> (q & 63)) & 1) != 0 {
                        continue;
                    }
                    for &g2_u32 in code.vg(q) {
                        let g2 = g2_u32 as usize;
                        if g2 == g1
                            || (ov[g2] > 0 && g2 < g1)
                            || seen_pair_mark[g2] == ep
                        {
                            continue;
                        }
                        seen_pair_mark[g2] = ep;
                        let s2 = code.gr(g2);
                        let d2 = (s2.len() as i32) - 2 * (ov[g2] as i32);
                        if d1 + d2 >= 12 {
                            continue;
                        }
                        if !charge(fuel, (s1.len() + s2.len()) as u32) {
                            break;
                        }
                        let mut i1 = 0usize;
                        let mut i2 = 0usize;
                        let mut out_c = 0i32;
                        let mut in_c = 0i32;
                        while i1 < s1.len() && i2 < s2.len() {
                            let a = s1[i1];
                            let b = s2[i2];
                            if a == b {
                                let qq = a as usize;
                                if ((words[qq >> 6] >> (qq & 63)) & 1) != 0 {
                                    in_c += 1;
                                } else {
                                    out_c += 1;
                                }
                                i1 += 1;
                                i2 += 1;
                            } else if a < b {
                                i1 += 1;
                            } else {
                                i2 += 1;
                            }
                        }
                        let dp = d1 + d2 - 2 * (out_c - in_c);
                        if dp < best_pair_delta {
                            best_pair_delta = dp;
                            best_pair = Some((g1, g2));
                        }
                    }
                }
            }

            if let Some((g1, g2)) = best_pair {
                if !flip_stab(g1, words, wt, ov, active_stabs, in_active, fuel) {
                    return None;
                }
                if !flip_stab(g2, words, wt, ov, active_stabs, in_active, fuel) {
                    return None;
                }
                if *wt <= effective_w {
                    if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
                        return Some(wit);
                    }
                }
                continue;
            }
            break;
        }
        None
    };

    if let Some(wit) = run_local_opt(
        words,
        &mut wt,
        &mut ov,
        &mut active_stabs,
        &mut in_active,
        &mut seen_pair_mark,
        &mut pair_ep,
        fuel,
    ) {
        return Some(wit);
    }

    // Deterministic Tabu-2 `H_Z` walk (24 steps; escapes `w = 40 -> 38` local minima on `902-42-38`!).
    if do_tabu && wt <= effective_w + 20 && *fuel > 0 {
        let mut tabu_until = vec![0u16; g_cnt];
        for step in 1u16..=24u16 {
            if deadline_reached(deadline) {
                return None;
            }
            if *fuel == 0 {
                break;
            }
            let mut best_g: Option<usize> = None;
            let mut best_delta = i32::MAX;
            for &g_u32 in &active_stabs {
                let g = g_u32 as usize;
                if ov[g] == 0 || tabu_until[g] >= step {
                    continue;
                }
                let d = (code.gr(g).len() as i32) - 2 * (ov[g] as i32);
                if d <= 4 && (d < best_delta || (d == best_delta && best_g.is_some_and(|bg| g < bg))) {
                    best_delta = d;
                    best_g = Some(g);
                }
            }
            let Some(bg) = best_g else {
                break;
            };
            tabu_until[bg] = step + 4;
            if !flip_stab(bg, words, &mut wt, &mut ov, &mut active_stabs, &mut in_active, fuel) {
                break;
            }
            if wt <= effective_w {
                if let Some(wit) = verify_candidate_witness(code, words, effective_w) {
                    return Some(wit);
                }
            }
            if let Some(wit) = run_local_opt(
                words,
                &mut wt,
                &mut ov,
                &mut active_stabs,
                &mut in_active,
                &mut seen_pair_mark,
                &mut pair_ep,
                fuel,
            ) {
                return Some(wit);
            }
        }
    }
    None
}

/// Wave 34 Pillar `W34-B1` (`--w34-primal-isd` / `+w34primal`) entry point.
/// Runs BEFORE frontier construction and shard filtering; returns `Ok(Some(SearchResult))` ONLY
/// upon an independently verified nontrivial witness with `weight <= effective_w`, or `Ok(None)`
/// with ZERO side effects on UNSAT/miss!
pub fn try_w34_primal_isd(
    prob: &SectorProblem,
    cfg: &SolverConfig,
) -> Result<Option<SearchResult>, String> {
    if cfg.node_cap != u64::MAX || cfg.time_limit_secs <= 0.0 || prob.n == 0 || prob.anchor_site >= prob.n || cfg.cutoff == 0 {
        return Ok(None);
    }
    let start = Instant::now();
    let deadline = std::time::Duration::try_from_secs_f64(cfg.time_limit_secs)
        .ok()
        .and_then(|budget| start.checked_add(budget));
    let isa_level = resolve_isa_level(cfg.force_isa)?;
    let code = CsrCode::from_sector_problem(prob)?;
    let effective_w = if cfg.use_parity_cutoff && code.parity.even && (cfg.cutoff & 1) != 0 {
        cfg.cutoff.saturating_sub(1)
    } else {
        cfg.cutoff
    };
    if effective_w == 0 {
        return Ok(None);
    }
    let sig_info = SigInfo::from_code(&code);
    let max_cand_wt = effective_w.saturating_mul(4).saturating_add(64);
    let mut top_cands: Vec<CandVec> = Vec::with_capacity(MAX_TOP_CANDS);

    let finish_witness = |wit: Witness| -> SearchResult {
        SearchResult {
            status: SearchStatus::Witness,
            cutoff: cfg.cutoff,
            effective_cutoff: effective_w,
            kernel_even: code.parity.even,
            witness: Some(wit),
            stats: SolverStats {
                nodes: 1,
                ..Default::default()
            },
            wall_s: start.elapsed().as_secs_f64(),
            tasks_spawned: 1,
            tasks_completed: 1,
            isa_level,
            completed_frontier_tasks: 1,
            total_frontier_tasks: 1,
            checkpoint_remaining_tasks: None,
            stop_reason: None,
            progress_pct: 100.0,
            shard_index: cfg.shard_index,
            shard_total: cfg.shard_total,
        }
    };

    if deadline_reached(deadline) {
        return Ok(None);
    }
    let orbits = compute_generator_orbits(&code);

    // Stage 1: TRUE Gauss-Jordan RREF under `H_X`-BFS, `H_Z`-BFS, and Orbit-contiguous orderings!
    if code.n <= FULL_MAX_N && code.m <= FULL_MAX_M {
        let mut hx_seeds = Vec::with_capacity(3);
        if code.anchor_site > 0 {
            hx_seeds.push(code.anchor_site);
        }
        for s in [0usize, code.n / 2] {
            if !hx_seeds.contains(&s) {
                hx_seeds.push(s);
            }
        }
        // 1a. `H_X`-BFS Gauss-Jordan RREF (hits `pk_b3_1270` `w <= 44` on seed 0!)
        for &seed in &hx_seeds {
            if deadline_reached(deadline) {
                return Ok(None);
            }
            let order = build_hx_bfs_prefix(&code, seed, code.n, false);
            if let Some(wit) = run_full_gj_rref(
                &code,
                &sig_info,
                &order,
                effective_w,
                max_cand_wt,
                &mut top_cands,
                FUEL_FULL_SEED,
                deadline,
            ) {
                return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
            }
        }
        // 1b. `H_Z`-BFS Gauss-Jordan RREF (hits `902-42-38` `w = 40` on seed 0 -> 2-opt/Tabu `38`!)
        if code.g > 0 {
            for &seed in &hx_seeds {
                if deadline_reached(deadline) {
                    return Ok(None);
                }
                let order = build_hz_bfs_order(&code, seed, false);
                if let Some(wit) = run_full_gj_rref(
                    &code,
                    &sig_info,
                    &order,
                    effective_w,
                    max_cand_wt,
                    &mut top_cands,
                    FUEL_FULL_SEED,
                    deadline,
                ) {
                    return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
                }
            }
        }
        // 1c. Orbit-contiguous Gauss-Jordan RREF (targets `972-166-34` 12x81 multi-orbit PP/LP!)
        if (2..=32).contains(&orbits.len()) {
            let n_orb = orbits.len();
            for start_o in [0usize, n_orb / 2] {
                if deadline_reached(deadline) {
                    return Ok(None);
                }
                let mut orb_order = Vec::with_capacity(code.n);
                for off in 0..n_orb {
                    orb_order.extend_from_slice(&orbits[(start_o + off) % n_orb]);
                }
                if orb_order.len() == code.n {
                    if let Some(wit) = run_full_gj_rref(
                        &code,
                        &sig_info,
                        &orb_order,
                        effective_w,
                        max_cand_wt,
                        &mut top_cands,
                        FUEL_FULL_SEED,
                        deadline,
                    ) {
                        return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
                    }
                }
            }
        }
    }

    // Stage 2: 24 Stratified 256-Site Window Prefix-RREFs (BFS + 3-Orbit / Cyclic windows).
    let mut row_to_local = vec![u16::MAX; code.m];
    let mut touched_rows: Vec<usize> = Vec::with_capacity(WIN_MAX_ROWS);

    for wi in 0..12usize {
        if deadline_reached(deadline) {
            return Ok(None);
        }
        let seed = (wi * code.n) / 12;
        let order = build_hx_bfs_prefix(&code, seed, WIN_MAX_SITES, (wi & 1) != 0);
        if let Some(wit) = run_prefix_window(
            &code,
            &sig_info,
            &order,
            effective_w,
            max_cand_wt,
            &mut row_to_local,
            &mut touched_rows,
            &mut top_cands,
            FUEL_WIN_DESC,
            deadline,
        ) {
            return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
        }
    }

    if (2..=32).contains(&orbits.len()) {
        let n_orb = orbits.len();
        for wi in 0..12usize {
            if deadline_reached(deadline) {
                return Ok(None);
            }
            let mut win_order = Vec::with_capacity(WIN_MAX_SITES);
            if wi < 8 {
                let o0 = (wi * n_orb) / 8;
                for off in 0..n_orb.min(3) {
                    let orb = &orbits[(o0 + off) % n_orb];
                    for &q in orb {
                        win_order.push(q);
                        if win_order.len() >= WIN_MAX_SITES {
                            break;
                        }
                    }
                    if win_order.len() >= WIN_MAX_SITES {
                        break;
                    }
                }
            } else {
                let stride = [3usize, 9, 2, 5][wi - 8];
                let o0 = (wi - 8) % n_orb;
                for off in 0..n_orb {
                    let orb = &orbits[(o0 + off) % n_orb];
                    let mut idx = 0usize;
                    while idx < orb.len() && win_order.len() < WIN_MAX_SITES {
                        win_order.push(orb[idx]);
                        idx += stride;
                    }
                    if win_order.len() >= WIN_MAX_SITES {
                        break;
                    }
                }
            }
            if let Some(wit) = run_prefix_window(
                &code,
                &sig_info,
                &win_order,
                effective_w,
                max_cand_wt,
                &mut row_to_local,
                &mut touched_rows,
                &mut top_cands,
                FUEL_WIN_DESC,
                deadline,
            ) {
                return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
            }
        }
    } else {
        for wi in 0..12usize {
            if deadline_reached(deadline) {
                return Ok(None);
            }
            let seed = ((wi * 2 + 1) * code.n) / 24;
            let order = build_hx_bfs_prefix(&code, seed, WIN_MAX_SITES, (wi & 1) == 0);
            if let Some(wit) = run_prefix_window(
                &code,
                &sig_info,
                &order,
                effective_w,
                max_cand_wt,
                &mut row_to_local,
                &mut touched_rows,
                &mut top_cands,
                FUEL_WIN_DESC,
                deadline,
            ) {
                return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
            }
        }
    }

    // Stage 3: 6 Deterministic `QDistRnd` SplitMix64 TRUE Gauss-Jordan RREFs!
    if code.n <= QDISTRND_MAX_N && code.m <= QDISTRND_MAX_M {
        let mut perm: Vec<(u64, usize)> = Vec::with_capacity(code.n);
        let mut col_order = Vec::with_capacity(code.n);
        for s in 0..6u64 {
            if deadline_reached(deadline) {
                return Ok(None);
            }
            perm.clear();
            let base = 0x517C_C1B7_2722_0A95u64.wrapping_mul(s + 1);
            for q in 0..code.n {
                perm.push((splitmix64(base ^ (q as u64)), q));
            }
            perm.sort_unstable();
            col_order.clear();
            col_order.extend(perm.iter().map(|&(_, q)| q));
            if let Some(wit) = run_full_gj_rref(
                &code,
                &sig_info,
                &col_order,
                effective_w,
                max_cand_wt,
                &mut top_cands,
                FUEL_QDISTRND_SEED,
                deadline,
            ) {
                return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
            }
        }
    }

    // Stage 4: Deep Coset Reduction (Pairwise Candidate XOR + 1-Opt + Overlapping 2-Opt + Tabu-2!).
    if top_cands.is_empty() {
        return Ok(None);
    }
    top_cands.sort_unstable_by(|a, b| a.weight.cmp(&b.weight).then_with(|| a.words.cmp(&b.words)));

    let np = top_cands.len().min(24);
    let nw = code.n_words;
    let mut extra_pairs: Vec<CandVec> = Vec::new();
    let mut tmp = vec![0u64; nw];
    for i in 0..np {
        if deadline_reached(deadline) {
            return Ok(None);
        }
        for j in (i + 1)..np {
            let sg = xor_sig(top_cands[i].sig, top_cands[j].sig);
            if sig_info.has_fast_sig && sig_is_zero(sg) {
                continue;
            }
            let mut wt = 0usize;
            for wi in 0..nw {
                let w = top_cands[i].words[wi] ^ top_cands[j].words[wi];
                tmp[wi] = w;
                wt += w.count_ones() as usize;
            }
            if wt == 0 || wt > max_cand_wt {
                continue;
            }
            if sig_info.words_nontrivial(&code, &tmp, sg) {
                if wt <= effective_w {
                    if let Some(wit) = verify_candidate_witness(&code, &tmp, effective_w) {
                        return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
                    }
                }
                extra_pairs.push(CandVec {
                    weight: wt,
                    words: tmp.clone(),
                    sig: sg,
                });
            }
        }
    }
    for ep in extra_pairs {
        push_top_cand(&mut top_cands, ep.words, ep.weight, ep.sig, max_cand_wt);
    }
    top_cands.sort_unstable_by(|a, b| a.weight.cmp(&b.weight).then_with(|| a.words.cmp(&b.words)));

    let mut descent_fuel = FUEL_DESCENT_TOTAL;
    let n_desc = top_cands.len().min(16);
    for ci in 0..n_desc {
        if deadline_reached(deadline) {
            return Ok(None);
        }
        if descent_fuel == 0 {
            break;
        }
        let mut w_cur = top_cands[ci].words.clone();
        if let Some(wit) = coset_reduce_candidate(
            &code,
            &mut w_cur,
            effective_w,
            ci < 12,
            &mut descent_fuel,
            deadline,
        ) {
            return Ok((!deadline_reached(deadline)).then(|| finish_witness(wit)));
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;

    #[test]
    fn primal_overlapping_2opt_escapes_1opt_local_minimum() {
        // Exact oracle for the two-move coset improvement:
        // `H = 0`, stabilizers `{0, 2, 3}` and `{1, 2, 3}`, codeword `c = {0, 1, 4}` (wt = 3).
        let prob = SectorProblem {
            label: "w34_primal_2opt".to_string(),
            sector: Sector::Z,
            n: 5,
            checks: Vec::new(),
            stabilizers: vec![
                BitVec::from_support(5, &[0, 2, 3]).unwrap(),
                BitVec::from_support(5, &[1, 2, 3]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let mut words = vec![(1u64 << 0) | (1u64 << 1) | (1u64 << 4)];
        let mut fuel = 10_000u32;
        let wit = coset_reduce_candidate(&code, &mut words, 1, false, &mut fuel, None)
            .expect("overlapping 2-opt must reduce {0,1,4} -> {4} (wt=1)!");
        assert_eq!(wit.weight, 1);
        assert_eq!(wit.support, vec![4]);
    }

    #[test]
    fn primal_zero_sig_single_participates_in_nontrivial_pair() {
        let prob = SectorProblem {
            label: "w34_primal_zerosig_pair".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[1, 2]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(4, &[0, 1, 2]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let mut cfg = SolverConfig::default();
        cfg.cutoff = 1;
        let res = try_w34_primal_isd(&prob, &cfg)
            .unwrap()
            .expect("must find wt-1 nontrivial witness {3}");
        assert_eq!(res.status, SearchStatus::Witness);
        assert_eq!(res.witness.as_ref().unwrap().support, vec![3]);
    }

    #[test]
    fn primal_high_k_above_128_and_unsat_exact_invariance() {
        let prob_hi = SectorProblem {
            label: "w34_primal_k132".to_string(),
            sector: Sector::Z,
            n: 136,
            checks: vec![
                BitVec::from_support(136, &[0, 1]).unwrap(),
                BitVec::from_support(136, &[2, 3]).unwrap(),
            ],
            stabilizers: vec![
                BitVec::from_support(136, &[0, 1]).unwrap(),
                BitVec::from_support(136, &[2, 3]).unwrap(),
            ],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let mut cfg_hi = SolverConfig::default();
        cfg_hi.cutoff = 1;
        let res_hi = try_w34_primal_isd(&prob_hi, &cfg_hi)
            .unwrap()
            .expect("must find wt-1 logical on k=132 code");
        assert_eq!(res_hi.witness.as_ref().unwrap().weight, 1);

        let prob_unsat = SectorProblem {
            label: "w34_primal_unsat_ext16".to_string(),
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
        let mut cfg1 = SolverConfig::default();
        cfg1.cutoff = 3;
        cfg1.threads = 1;
        let r_off =
            crate::protocols::run_sector_problem_by_name("w28-base", &prob_unsat, &cfg1).unwrap();
        let r_on1 =
            crate::protocols::run_sector_problem_by_name("w28-base+w34primal", &prob_unsat, &cfg1)
                .unwrap();
        let mut cfg4 = cfg1.clone();
        cfg4.threads = 4;
        let r_on4 =
            crate::protocols::run_sector_problem_by_name("w28-base+w34primal", &prob_unsat, &cfg4)
                .unwrap();
        assert_eq!(r_off.status, SearchStatus::Excluded);
        assert_eq!(r_on1.status, SearchStatus::Excluded);
        assert_eq!(r_on4.status, SearchStatus::Excluded);
        assert_eq!(r_off.stats.nodes, r_on1.stats.nodes, "UNSAT 100% invariant");
        assert_eq!(r_on1.stats.nodes, r_on4.stats.nodes, "nodes(4) == nodes(1)");

        cfg1.cutoff = 4;
        let r_sat =
            crate::protocols::run_sector_problem_by_name("w28-base+w34primal", &prob_unsat, &cfg1)
                .unwrap();
        assert_eq!(r_sat.status, SearchStatus::Witness);
        assert_eq!(r_sat.witness.as_ref().unwrap().weight, 4);
        assert_eq!(r_sat.stats.nodes, 1);

        // `AnchorStripe` (`anchor_site > 0`) contract (`#98` #1):
        let prob_anc = SectorProblem {
            label: "w34_primal_anchor".to_string(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1]).unwrap(),
                BitVec::from_support(6, &[2, 3]).unwrap(),
                BitVec::from_support(6, &[4, 5]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 4,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: Vec::new(),
        };
        let mut cfg_anc = SolverConfig::default();
        cfg_anc.cutoff = 2;
        let res_anc = try_w34_primal_isd(&prob_anc, &cfg_anc)
            .unwrap()
            .expect("must find witness touching >= anchor_site");
        let sup = &res_anc.witness.as_ref().unwrap().support;
        assert!(sup.iter().any(|&q| q >= 4), "witness must hit [anchor_site..n): {sup:?}");
    }
}
