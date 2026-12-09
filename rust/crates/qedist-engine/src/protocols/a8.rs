//! Protocol `A8`: Universal Cayley / Automorphism-Prefix Exclusion (Theorem `A8.3`).
//!
//! Strictly implements `docs/proposals/algebra_protocols.md §10.2` and `verify/soundness_audit.md`
//! (`Cond A8-1`, `Cond A8-2`, `Cond A8-3`, `Cond A8-4`):
//! - Breaks intra-orbit translation symmetry even on FREE groups (`|Stab_G(r_k)| == 1`) using the
//!   EXACT same global target `v* = argmin_{wt, <_pi} M` as `S2`, `A1a`, `S6b`, and `S11+S10+S9`!
//! - `Cond A8-1`: In LP/anchor mode (`anchor_site > 0`), restricts to `G_block` preserving `[anchor, n)`.
//! - `Cond A8-2`: `apply_a8_orbit_order` performs unified orbit-contiguous ordering (`A1a`) +
//!   optional intra-orbit `c0`-first BFS BEFORE `build_s2` computes `s2_rank`!
//! - `Cond A8-3`: Mutually exclusive with `A1b` on the same root (`A8 + S2` runs universally).
//! - `Cond A8-4`: Prunes immediately if forbidden `b` is already in `S`; otherwise trail-blocks `b`.
//! - Stateless `m_lb` computation (1–2 cycles via `is_forbidden`/`selected`, 100% work-stealing safe!).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet, VecDeque};

use qedist_core::algebra::BitVec;
use qedist_core::lp::SectorProblem;
use qedist_core::symmetry::SymmetryOrbits;

use crate::csr::CsrCode;
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::state::SearchState;

const Q_MAX: usize = 64;
const Q_WIN_R1: usize = 64;
const Q_WIN_W181: usize = 44;
const MIN_ORBIT_LEN: usize = 16;

/// Filter generators to those preserving `[anchor_site, n)` setwise (`Cond A8-1`).
fn filter_anchor_preserving(gens: &[Vec<usize>], anchor_site: usize) -> Vec<Vec<usize>> {
    if anchor_site == 0 {
        return gens.to_vec();
    }
    gens.iter()
        .filter(|g| (anchor_site..g.len()).all(|q| g[q] >= anchor_site))
        .cloned()
        .collect()
}

/// Generate up to `(4 * len).min(512)` distinct verified inverse actions of `G` restricted
/// to contiguous orbit `O_k = [lo, lo + len)` (`Theorem A8.4`: `Vec<u16>` of length `len`,
/// `< 0.2ms` startup, 100% mathematically equivalent to full-`n` `G_sub`!).
fn generate_orbit_inv_subset(lo: usize, len: usize, gens: &[Vec<usize>]) -> Vec<Vec<u16>> {
    if gens.is_empty() || len <= 1 || len > u16::MAX as usize {
        return Vec::new();
    }
    let hi = lo + len;
    let cap = (2 * len).max(512).min(4096);

    // Restrict each generator and its inverse to `O_k = [lo, hi)`.
    let mut step_gens: Vec<Vec<u16>> = Vec::with_capacity(gens.len() * 2);
    for g in gens {
        let mut r = vec![0u16; len];
        let mut valid = true;
        for i in 0..len {
            let img = g[lo + i];
            if img < lo || img >= hi {
                valid = false;
                break;
            }
            r[i] = (img - lo) as u16;
        }
        if !valid {
            continue;
        }
        let mut inv = vec![0u16; len];
        for (i, &v) in r.iter().enumerate() {
            inv[v as usize] = i as u16;
        }
        if !r.iter().enumerate().all(|(i, &v)| v as usize == i) {
            let differs = inv != r;
            step_gens.push(r);
            if differs {
                step_gens.push(inv);
            }
        }
    }
    if step_gens.is_empty() {
        return Vec::new();
    }

    let id: Vec<u16> = (0..len as u16).collect();
    let mut elems: Vec<Vec<u16>> = Vec::with_capacity(cap.min(64));
    let mut seen: HashSet<Vec<u16>> = HashSet::with_capacity(cap.min(64));
    let mut q: VecDeque<usize> = VecDeque::new();

    seen.insert(id.clone());
    elems.push(id);
    q.push_back(0);

    while let Some(idx) = q.pop_front() {
        if elems.len() >= cap {
            break;
        }
        let cur = elems[idx].clone();
        for g in &step_gens {
            let next: Vec<u16> = cur.iter().map(|&x| g[x as usize]).collect();
            if seen.insert(next.clone()) {
                let new_idx = elems.len();
                elems.push(next);
                q.push_back(new_idx);
                if elems.len() >= cap {
                    break;
                }
            }
        }
    }

    // Return exact inverse maps `inv_g` on `0..len` (sound for any subset `G_sub <= G`).
    elems
        .into_iter()
        .map(|g| {
            let mut inv = vec![0u16; len];
            for (i, &v) in g.iter().enumerate() {
                inv[v as usize] = i as u16;
            }
            inv
        })
        .collect()
}

/// Unified `A1a` + `A8` Preprocessing (`Cond A8-1`, `Cond A8-2`, `Cond C1 / Cond S2-3`):
/// - Reorders `[anchor, n)` into contiguous whole `G_block`-orbits (preserving original orbit order!).
/// - Inside any orbit `O_k` with `|O_k| >= 16`, places `A8-Ball` neighbors immediately at `lo_k + 1..`.
/// - MUST run BEFORE `build_s2`!
pub fn apply_a8_orbit_order(prob: &SectorProblem) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_orbit_order_impl(prob, false, false, false)
}

/// Wave 6 (`W6-G`, Theorem `A1.4`, `Cond A1a-Deg-1..3`): descending-degree whole-orbit ordering!
pub fn apply_a8_orbit_order_deg(prob: &SectorProblem) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_orbit_order_impl(prob, true, false, false)
}

/// Wave 8 (`W8-A1`, Theorem `A1.5`, `Cond W8-A1-1..6`): deterministic integer check-contraction +
/// `S2`-cluster whole-orbit ordering (falls back to `deg_desc` when `s6b_applied` or `orbits <= 24`).
pub fn apply_a8_orbit_order_cluster(
    prob: &SectorProblem,
    s6b_applied: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_orbit_order_impl(prob, true, !s6b_applied, false)
}

/// Wave 9 (`W9-A1b`, Theorem `A8.4`, `Cond W9-A1-5`): adds `A8-Ball` Tier-1 root-repair alignment
/// inside `|O_k| >= 16` orbits (keeping `rep` fixed at `lo` and `[0, anchor)` untouched!).
pub fn apply_a8_orbit_order_w9(
    prob: &SectorProblem,
    cluster_order: bool,
    frontier_ball: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_orbit_order_impl(prob, true, cluster_order, frontier_ball)
}

fn apply_a8_orbit_order_impl(
    prob: &SectorProblem,
    sort_by_deg_desc: bool,
    cluster_order: bool,
    frontier_ball: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    let n = prob.n;
    let anchor = prob.anchor_site;
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let cyc: Vec<usize> = (0..n).map(|q| (q / p) * p + (q + 1) % p).collect();
        gens.push(cyc);
    }
    let act_gens = filter_anchor_preserving(&gens, anchor);
    if act_gens.is_empty() && !sort_by_deg_desc {
        return (prob.clone(), None);
    }

    // Group [anchor, n) by orbit representative (or singleton orbits when `act_gens.is_empty()`
    // and `sort_by_deg_desc == true` — Wave 6 `#193` #1: 1.3x–2.93x free speedup on `|G|=1` open tiles!).
    let mut orbit_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    if act_gens.is_empty() {
        for q in anchor..n {
            orbit_map.insert(q, vec![q]);
        }
    } else {
        let orbits_info = match SymmetryOrbits::compute(n, &act_gens, 1) {
            Ok(o) => o,
            Err(_) => return (prob.clone(), None),
        };
        for q in anchor..n {
            orbit_map.entry(orbits_info.site_rep[q]).or_default().push(q);
        }
    }

    // Build check & stabilizer incidence for `A8-Ball` intra-orbit placement (#122 §12.2 + #150):
    // 1) ALL 1-ball X-check neighbors (checks sorted by ascending degree, preferring Z-stab co-neighbors)
    // 2) 1-ball Z-stabilizer neighbors
    // 3) 2-ball X-check neighbors up to `Q_MAX = 64`!
    let mut checks_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut check_deg: Vec<usize> = Vec::with_capacity(prob.checks.len());
    for (ci, row) in prob.checks.iter().enumerate() {
        let sup = row.support();
        check_deg.push(sup.len());
        for q in sup {
            checks_of[q].push(ci);
        }
    }
    let mut stabs_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (gi, row) in prob.stabilizers.iter().enumerate() {
        for q in row.support() {
            stabs_of[q].push(gi);
        }
    }

    let mut inv_perm = Vec::with_capacity(n);
    for q in 0..anchor {
        inv_perm.push(q);
    }
    let mut orbits_ordered: Vec<(usize, Vec<usize>)> = orbit_map.into_iter().collect();
    if sort_by_deg_desc && orbits_ordered.len() > 1 {
        // Cond A1a-Deg-1..3: sort whole orbits in `[anchor, n)` by descending average check degree!
        orbits_ordered.sort_by(|(rep_a, sites_a), (rep_b, sites_b)| {
            let sum_a: usize = sites_a.iter().map(|&q| checks_of[q].len()).sum();
            let sum_b: usize = sites_b.iter().map(|&q| checks_of[q].len()).sum();
            let lhs = sum_b * sites_a.len();
            let rhs = sum_a * sites_b.len();
            lhs.cmp(&rhs).then_with(|| rep_a.cmp(rep_b))
        });

        // Wave 8 `W8-A1` (`A1a-ClusterOrder`, Theorem `A1.5`, `Cond W8-A1-1..6`):
        // Within each equal-degree tier, order whole orbits by deterministic pure-integer (`u64`,
        // `SCALE = 65_536`) greedy reciprocal check-contraction + `S2` stabilizer-minimum clustering!
        if cluster_order && orbits_ordered.len() > 24 {
            const SCALE: u64 = 65_536;
            let num_o = orbits_ordered.len();
            let m_chk = prob.checks.len();
            let g_stb = prob.stabilizers.len();

            let mut deg_sums = Vec::with_capacity(num_o);
            let mut orb_lens = Vec::with_capacity(num_o);
            let mut reps = Vec::with_capacity(num_o);
            let mut avg_cwt_scaled = Vec::with_capacity(num_o);
            let mut orb_chk_mult: Vec<Vec<(u32, u32)>> = Vec::with_capacity(num_o);
            let mut orb_stb_list: Vec<Vec<u32>> = Vec::with_capacity(num_o);
            let mut chk_to_orbs: Vec<Vec<usize>> = vec![Vec::new(); m_chk];
            let mut stb_to_orbs: Vec<Vec<usize>> = vec![Vec::new(); g_stb];

            let mut tmp_chks: Vec<u32> = Vec::new();
            let mut tmp_stbs: Vec<u32> = Vec::new();
            for (oi, (rep, sites)) in orbits_ordered.iter().enumerate() {
                reps.push(*rep);
                orb_lens.push(sites.len());
                tmp_chks.clear();
                tmp_stbs.clear();
                let mut dsum = 0usize;
                let mut cwt_sum = 0u64;
                for &q in sites {
                    dsum += checks_of[q].len();
                    for &ci in &checks_of[q] {
                        tmp_chks.push(ci as u32);
                        cwt_sum += check_deg[ci] as u64;
                    }
                    for &gi in &stabs_of[q] {
                        tmp_stbs.push(gi as u32);
                    }
                }
                deg_sums.push(dsum);
                avg_cwt_scaled.push((cwt_sum * 1024) / (dsum.max(1) as u64));

                tmp_chks.sort_unstable();
                let mut cm: Vec<(u32, u32)> = Vec::new();
                for &ci in &tmp_chks {
                    if let Some(last) = cm.last_mut() {
                        if last.0 == ci {
                            last.1 += 1;
                            continue;
                        }
                    }
                    cm.push((ci, 1));
                    chk_to_orbs[ci as usize].push(oi);
                }
                orb_chk_mult.push(cm);

                tmp_stbs.sort_unstable();
                tmp_stbs.dedup();
                for &gi in &tmp_stbs {
                    stb_to_orbs[gi as usize].push(oi);
                }
                orb_stb_list.push(tmp_stbs.clone());
            }

            let mut placed_chk = vec![0usize; m_chk];
            let mut placed_stb = vec![0usize; g_stb];
            let mut placed_orb = vec![false; num_o];
            let mut cur_sc = vec![0u64; num_o];
            let mut dirty_mark = vec![0u32; num_o];
            let mut dirty_stamp = 0u32;
            let mut dirty_nbs: Vec<usize> = Vec::new();

            let compute_sc = |oi: usize, p_chk: &[usize], p_stb: &[usize]| -> u64 {
                let ln = orb_lens[oi] as u64;
                let mut sc = 0u64;
                for &(ci_u32, mu_u32) in &orb_chk_mult[oi] {
                    let ci = ci_u32 as usize;
                    let bc = p_chk[ci] as u64;
                    if bc > 0 {
                        let wc = check_deg[ci] as u64;
                        // Cond W8-A1-6: saturating_sub prevents any underflow!
                        let rem = wc.saturating_sub(bc).max(1);
                        sc += (SCALE * (mu_u32 as u64) * bc) / (rem * ln);
                    }
                }
                let mut stb_hits = 0u64;
                for &gi_u32 in &orb_stb_list[oi] {
                    if p_stb[gi_u32 as usize] > 0 {
                        stb_hits += 1;
                    }
                }
                sc += (stb_hits * (SCALE / ln)) / 4;
                sc
            };

            let mut new_order_idx: Vec<usize> = Vec::with_capacity(num_o);
            let mut tier_start = 0usize;
            let mut heap: BinaryHeap<(u64, Reverse<u64>, Reverse<usize>, usize)> =
                BinaryHeap::new();

            while tier_start < num_o {
                let mut tier_end = tier_start + 1;
                while tier_end < num_o
                    && deg_sums[tier_start] * orb_lens[tier_end]
                        == deg_sums[tier_end] * orb_lens[tier_start]
                {
                    tier_end += 1;
                }

                heap.clear();
                for oi in tier_start..tier_end {
                    let sc = compute_sc(oi, &placed_chk, &placed_stb);
                    cur_sc[oi] = sc;
                    heap.push((sc, Reverse(avg_cwt_scaled[oi]), Reverse(reps[oi]), oi));
                }

                while let Some((popped_sc, _, _, ch)) = heap.pop() {
                    if placed_orb[ch] || popped_sc != cur_sc[ch] {
                        continue;
                    }
                    placed_orb[ch] = true;
                    new_order_idx.push(ch);

                    dirty_stamp = dirty_stamp.wrapping_add(1);
                    if dirty_stamp == 0 {
                        dirty_mark.fill(0);
                        dirty_stamp = 1;
                    }
                    dirty_nbs.clear();

                    for &(ci_u32, mu_u32) in &orb_chk_mult[ch] {
                        let ci = ci_u32 as usize;
                        placed_chk[ci] += mu_u32 as usize;
                        for &nb in &chk_to_orbs[ci] {
                            if nb >= tier_start
                                && nb < tier_end
                                && !placed_orb[nb]
                                && dirty_mark[nb] != dirty_stamp
                            {
                                dirty_mark[nb] = dirty_stamp;
                                dirty_nbs.push(nb);
                            }
                        }
                    }
                    for &gi_u32 in &orb_stb_list[ch] {
                        let gi = gi_u32 as usize;
                        let was_zero = placed_stb[gi] == 0;
                        placed_stb[gi] += 1;
                        if was_zero {
                            for &nb in &stb_to_orbs[gi] {
                                if nb >= tier_start
                                    && nb < tier_end
                                    && !placed_orb[nb]
                                    && dirty_mark[nb] != dirty_stamp
                                {
                                    dirty_mark[nb] = dirty_stamp;
                                    dirty_nbs.push(nb);
                                }
                            }
                        }
                    }

                    for &nb in &dirty_nbs {
                        let sc = compute_sc(nb, &placed_chk, &placed_stb);
                        if sc != cur_sc[nb] {
                            cur_sc[nb] = sc;
                            heap.push((sc, Reverse(avg_cwt_scaled[nb]), Reverse(reps[nb]), nb));
                        }
                    }
                }

                tier_start = tier_end;
            }

            debug_assert_eq!(new_order_idx.len(), num_o);
            let mut old_slots: Vec<Option<(usize, Vec<usize>)>> =
                orbits_ordered.into_iter().map(Some).collect();
            orbits_ordered = new_order_idx
                .into_iter()
                .map(|idx| old_slots[idx].take().unwrap())
                .collect();
        }
    }
    for (rep, sites) in orbits_ordered {
        if sites.len() >= MIN_ORBIT_LEN && !checks_of[rep].is_empty() {
            let in_orbit: HashSet<usize> = sites.iter().copied().collect();
            let mut stab_neighbors: HashSet<usize> = HashSet::new();
            for &gi in &stabs_of[rep] {
                for q in prob.stabilizers[gi].support() {
                    if q != rep && in_orbit.contains(&q) {
                        stab_neighbors.insert(q);
                    }
                }
            }

            let mut ordered = Vec::with_capacity(sites.len());
            let mut placed = HashSet::with_capacity(sites.len());
            ordered.push(rep);
            placed.insert(rep);

            // Tier 1: 1-ball X-check neighbors (checks sorted by ascending degree; Wave 9 `W9-A1b`
            // aligns Tier-1 with depth-0 `repair_check` overlap score `repair_sc`!).
            let mut inc_checks = checks_of[rep].clone();
            if frontier_ball {
                let inc_set: HashSet<usize> = inc_checks.iter().copied().collect();
                let mut repair_sc: Vec<(usize, usize)> = Vec::with_capacity(inc_checks.len());
                for &ci in &inc_checks {
                    let mut sc = 0usize;
                    for q in prob.checks[ci].support() {
                        if q != rep {
                            for &c2 in &checks_of[q] {
                                if inc_set.contains(&c2) {
                                    sc += 1;
                                }
                            }
                        }
                    }
                    repair_sc.push((ci, sc));
                }
                repair_sc.sort_unstable_by_key(|&(ci, sc)| (check_deg[ci], Reverse(sc), ci));
                inc_checks = repair_sc.into_iter().map(|(ci, _)| ci).collect();
            } else {
                inc_checks.sort_unstable_by_key(|&ci| (check_deg[ci], ci));
            }
            let mut one_ball_x = Vec::new();
            for &ci in &inc_checks {
                let mut cands: Vec<usize> = prob.checks[ci]
                    .support()
                    .into_iter()
                    .filter(|&q| q != rep && in_orbit.contains(&q) && !placed.contains(&q))
                    .collect();
                cands.sort_unstable_by_key(|&q| (!stab_neighbors.contains(&q), q));
                for q in cands {
                    if ordered.len() <= Q_MAX && placed.insert(q) {
                        ordered.push(q);
                        one_ball_x.push(q);
                    }
                }
            }

            // Tier 2: 1-ball Z-stabilizer neighbors in `O_k`.
            if ordered.len() <= Q_MAX && !stab_neighbors.is_empty() {
                let mut stab_list: Vec<usize> = stab_neighbors
                    .into_iter()
                    .filter(|q| !placed.contains(q))
                    .collect();
                stab_list.sort_unstable();
                for q in stab_list {
                    if ordered.len() <= Q_MAX && placed.insert(q) {
                        ordered.push(q);
                    }
                }
            }

            // Tier 3: 2-ball X-check neighbors from `one_ball_x` up to `Q_MAX`.
            if ordered.len() <= Q_MAX {
                'ball2: for &u in &one_ball_x {
                    for &ci in &checks_of[u] {
                        for q in prob.checks[ci].support() {
                            if in_orbit.contains(&q) && placed.insert(q) {
                                ordered.push(q);
                                if ordered.len() > Q_MAX {
                                    break 'ball2;
                                }
                            }
                        }
                    }
                }
            }

            for &q in &sites {
                if placed.insert(q) {
                    ordered.push(q);
                }
            }
            inv_perm.extend_from_slice(&ordered);
        } else {
            inv_perm.extend_from_slice(&sites);
        }
    }

    debug_assert_eq!(inv_perm.len(), n);
    if inv_perm.iter().enumerate().all(|(i, &v)| i == v) {
        // Fix #122 §12.2: materialize `period > 1` into `generators` even when `inv_perm` is identity!
        if prob.period > 1 && !act_gens.is_empty() {
            let mut transformed = prob.clone();
            transformed.generators = act_gens;
            transformed.period = 1;
            return (transformed, None);
        }
        return (prob.clone(), None);
    }

    let mut perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        perm[old_q] = new_q;
    }

    let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
    let new_stabs: Vec<BitVec> = prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
    let new_gens: Vec<Vec<usize>> = act_gens
        .iter()
        .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
        .collect();

    let mut transformed = prob.clone();
    transformed.checks = new_checks;
    transformed.stabilizers = new_stabs;
    transformed.generators = new_gens;
    transformed.period = 1;
    (transformed, Some(inv_perm))
}

/// Wave 18.1 `W18-R1` + Wave 19 `Cond W19-A1a` (`#841`):
/// Generate up to `4096` verified full-code inverse automorphisms `inv_g: Vec<u16>` on `[0..n)`
/// (tracking & deduplicating on ALL `0..n` so two elements of `G_block` agreeing on `[anchor, n)`
/// but differing on `[0, anchor)` are preserved faithfully!).
fn generate_block_inv_group(n: usize, anchor: usize, gens: &[Vec<usize>]) -> Vec<Vec<u16>> {
    if gens.is_empty() || anchor >= n || n > u16::MAX as usize {
        return Vec::new();
    }
    let cap = 4096usize;
    let mut step_gens: Vec<Vec<u16>> = Vec::with_capacity(gens.len() * 2);
    for g in gens {
        if g.len() != n {
            continue;
        }
        let mut r = vec![0u16; n];
        let mut valid = true;
        for i in 0..n {
            let img = g[i];
            if img >= n || (i >= anchor && img < anchor) || (i < anchor && img >= anchor) {
                valid = false;
                break;
            }
            r[i] = img as u16;
        }
        if !valid {
            continue;
        }
        let mut inv = vec![0u16; n];
        for (i, &v) in r.iter().enumerate() {
            inv[v as usize] = i as u16;
        }
        if !r[anchor..].iter().enumerate().all(|(i, &v)| v as usize == i + anchor) {
            let differs = inv[anchor..] != r[anchor..];
            step_gens.push(r);
            if differs {
                step_gens.push(inv);
            }
        }
    }
    if step_gens.is_empty() {
        return Vec::new();
    }
    let id: Vec<u16> = (0..n as u16).collect();
    let mut elems: Vec<Vec<u16>> = Vec::with_capacity(64);
    let mut seen: HashSet<Vec<u16>> = HashSet::with_capacity(64);
    let mut q: VecDeque<usize> = VecDeque::new();
    seen.insert(id[anchor..].to_vec());
    elems.push(id);
    q.push_back(0);
    while let Some(idx) = q.pop_front() {
        if elems.len() >= cap {
            break;
        }
        let cur = elems[idx].clone();
        for g in &step_gens {
            let next: Vec<u16> = cur.iter().map(|&x| g[x as usize]).collect();
            if seen.insert(next[anchor..].to_vec()) {
                let new_idx = elems.len();
                elems.push(next);
                q.push_back(new_idx);
                if elems.len() >= cap {
                    break;
                }
            }
        }
    }
    elems
        .into_iter()
        .map(|g| {
            let mut full_inv = vec![0u16; n];
            for (i, &v) in g.iter().enumerate() {
                full_inv[v as usize] = i as u16;
            }
            full_inv
        })
        .collect()
}

/// Wave 18.1 `W18-R1` (`Cond W18-R1-1..7`): backwards-compatible 2-arg wrapper (`w19_r1_b2 = false`,
/// `100%` W18.1/W18.2 parity!).
pub fn apply_a8_transverse_bfs(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w19(prob, preserve_orbit_order, false)
}

/// Wave 19 `W19-R1` + `Theorem W19-A1` (`#838`/`#840`/`#841`/`#850`):
/// - When `w19_r1_b2 == true`:
///   - `Theorem W19-A1`: on single-anchor-orbit (`anchor > 0 && num_orbits == 1 && max_row >= 8 && max_stab_size < 4`),
///     promotes `anchor_site` to `0` (`protocols/mod.rs` sets `is_anchor_subproblem = true; root_reps = vec![0]`)
///     and places ALL `w - 1` neighbors of `c_0` across BOTH `V_2` and `V_1` at `1..=w-1` (`Q_WIN_R1 = 64`)!
///   - `B <= 2` unlock: lowers `min_orbs: 4 -> 2` (retaining `anchor == 0 && max_stab_size >= 4` `A1b` guard!).
/// Wave 22 `W22-C2` (`Cond W22-C2-1..8`, `Cond W22-C2-ASTRA-1..7`):
/// Shared pure-`H_X` GF(2) Gauss-Jordan RREF over `active_cols` with optional RHS column `rhs_col`
/// (strictly using `H_X` check rows, NEVER `stabilizers`!). Returns `(inconsistent, forced_zeros)`.
fn rref_bitset_elim_rows<I, R>(
    n: usize,
    m: usize,
    rows_iter: I,
    active_cols: &[usize],
    rhs_col: Option<usize>,
) -> (bool, Vec<usize>)
where
    I: Iterator<Item = R>,
    R: Iterator<Item = usize>,
{
    let nc = active_cols.len();
    let nw = (nc + 63) / 64;
    let mut col_to_pos = vec![usize::MAX; n];
    for (j, &q) in active_cols.iter().enumerate() {
        col_to_pos[q] = j;
    }
    // Flat contiguous bitset matrix (`1` allocation instead of `m` heap `Vec<u64>`s!).
    let mut rows: Vec<u64> = Vec::with_capacity(m.saturating_mul(nw));
    let mut rhs: Vec<bool> = Vec::with_capacity(m);
    let mut scratch = vec![0u64; nw];
    for cols in rows_iter {
        scratch.fill(0);
        let mut any_nz = false;
        let mut r_bit = false;
        for q in cols {
            if let Some(rc) = rhs_col {
                if q == rc {
                    r_bit = true;
                }
            }
            let pos = col_to_pos[q];
            if pos != usize::MAX {
                scratch[pos >> 6] |= 1u64 << (pos & 63);
                any_nz = true;
            }
        }
        if any_nz || r_bit {
            rows.extend_from_slice(&scratch);
            rhs.push(r_bit);
        }
    }
    let nrows = rhs.len();
    let mut rank = 0usize;
    if nw > 0 {
        for col in 0..nc {
            let cw = col >> 6;
            let cbit = 1u64 << (col & 63);
            let mut piv = None;
            for r in rank..nrows {
                if (rows[r * nw + cw] & cbit) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let Some(p) = piv else {
                continue;
            };
            if p != rank {
                let (lo, hi) = rows.split_at_mut(p * nw);
                lo[rank * nw..(rank + 1) * nw].swap_with_slice(&mut hi[..nw]);
                rhs.swap(p, rank);
            }
            let piv_rhs = rhs[rank];
            let rank_off = rank * nw;
            for r in 0..nrows {
                if r != rank && (rows[r * nw + cw] & cbit) != 0 {
                    let r_off = r * nw;
                    if r < rank {
                        let (lo, hi) = rows.split_at_mut(rank_off);
                        let dst = &mut lo[r_off..r_off + nw];
                        let src = &hi[..nw];
                        // `src[0..cw]` is identically `0` because all columns `< col` are cleared.
                        for w in cw..nw {
                            dst[w] ^= src[w];
                        }
                    } else {
                        let (lo, hi) = rows.split_at_mut(r_off);
                        let dst = &mut hi[..nw];
                        let src = &lo[rank_off..rank_off + nw];
                        for w in cw..nw {
                            dst[w] ^= src[w];
                        }
                    }
                    rhs[r] ^= piv_rhs;
                }
            }
            rank += 1;
            if rank == nrows {
                break;
            }
        }
    }
    let mut forced_zeros = Vec::new();
    for r in 0..nrows {
        let base = r * nw;
        let mut wt = 0u32;
        let mut first_w = 0usize;
        for w in 0..nw {
            let v = rows[base + w];
            if v != 0 {
                if wt == 0 {
                    first_w = w;
                }
                wt += v.count_ones();
            }
        }
        if wt == 0 && rhs[r] {
            return (true, Vec::new());
        }
        if wt == 1 && !rhs[r] {
            let j = first_w * 64 + rows[base + first_w].trailing_zeros() as usize;
            forced_zeros.push(active_cols[j]);
        }
    }
    (false, forced_zeros)
}

pub fn apply_a8_transverse_bfs_w19(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w20(prob, preserve_orbit_order, w19_r1_b2, 0, false)
}

/// Wave 20 `W20-A2` (`#917`/`#919`/`#925`):
/// When `w20_a2_s6b && s6b_rem_orbits > 0 && s6b_rem_orbits < num_orbits`, runs two-tier greedy
/// orbit ordering (`(Reverse(single_hits), Reverse(two_hits), !on_c0, min_rem, Reverse(deg), oid)`)
/// independently within `[0..s6b_rem_orbits)` and `[s6b_rem_orbits..num_orbits)` — preserving
/// `max(supp(rem)) < r_{s6b_rem_orbits}` identically while unlocking `W18-R1` pair-closure on
/// `994-142-40` at odd cutoffs!
pub fn apply_a8_transverse_bfs_w20(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
    s6b_rem_orbits: usize,
    w20_a2_s6b: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w22(
        prob,
        preserve_orbit_order,
        w19_r1_b2,
        s6b_rem_orbits,
        w20_a2_s6b,
        false,
    )
}

/// Wave 22 `W22-A1b` (`A1b_BFS_HardLast`) + `W22-C2` (`OrbOrder` + `WindowClean`):
/// 100% legacy-identical when `w22_a8_sym == false`.
pub fn apply_a8_transverse_bfs_w22(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
    s6b_rem_orbits: usize,
    w20_a2_s6b: bool,
    w22_a8_sym: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w27(
        prob,
        preserve_orbit_order,
        w19_r1_b2,
        s6b_rem_orbits,
        w20_a2_s6b,
        w22_a8_sym,
        false,
    )
}

/// Wave 27 `W27-Z` (`out_w27z §1`): widens `W22-C2-WindowClean` RREF limit `4096 -> 5632` strictly
/// when `w27_p1_wide == true` (`100.000%` W22/W25 bit-exact when `false`).
pub fn apply_a8_transverse_bfs_w27(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
    s6b_rem_orbits: usize,
    w20_a2_s6b: bool,
    w22_a8_sym: bool,
    w27_p1_wide: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w29(
        prob,
        preserve_orbit_order,
        w19_r1_b2,
        s6b_rem_orbits,
        w20_a2_s6b,
        w22_a8_sym,
        w27_p1_wide,
        false,
    )
}

/// Wave 29 BB-Track #9 (`+bb620a8`): pure structural eligibility for full-horizon
/// (`q_max = n - 1 - r_k`) `TransverseRootTable` canonicality (`620` BB + `514`/`682` LP).
#[inline]
fn bb9_full_horizon_ok(
    w29_bb_full_trans_a8: bool,
    r1_w8: bool,
    num_orbits: usize,
    max_stab_size: usize,
    inv_group_len: usize,
    n: usize,
) -> bool {
    w29_bb_full_trans_a8
        && r1_w8
        && (1..=2).contains(&num_orbits)
        && max_stab_size == 1
        && inv_group_len > 1
        && n > 1
        && n <= u16::MAX as usize
        && inv_group_len.saturating_mul(n) <= 262_144
}

/// Addendum 18h `Wave BB-1` (`+bbc`, `Theorem BB-Canon.1`):
/// Regular-block `V_2`-only `bbc_bfs` preserving `anchor_site = M` and `V_1 = [0, M)`
/// (`100.000%` W27 bit-exact when `w29_bb_canon == false`).
#[allow(clippy::too_many_arguments)]
pub fn apply_a8_transverse_bfs_w29(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
    s6b_rem_orbits: usize,
    w20_a2_s6b: bool,
    w22_a8_sym: bool,
    w27_p1_wide: bool,
    w29_bb_canon: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    apply_a8_transverse_bfs_w29_bb9(
        prob,
        preserve_orbit_order,
        w19_r1_b2,
        s6b_rem_orbits,
        w20_a2_s6b,
        w22_a8_sym,
        w27_p1_wide,
        w29_bb_canon,
        false,
    )
}

/// Wave 29 BB-Track #9 (`+bb620a8`): cross-family `c0_nbrs` `bfs_q` fix (`W19-A1`, `W22-C2`, `W19-R1`)
/// + full-horizon `bfs_q_win = n` under `bb9_full_horizon_ok` (`100.000%` W29-BB1 exact when `false`).
#[allow(clippy::too_many_arguments)]
pub fn apply_a8_transverse_bfs_w29_bb9(
    prob: &SectorProblem,
    preserve_orbit_order: bool,
    w19_r1_b2: bool,
    s6b_rem_orbits: usize,
    w20_a2_s6b: bool,
    w22_a8_sym: bool,
    w27_p1_wide: bool,
    w29_bb_canon: bool,
    w29_bb_full_trans_a8: bool,
) -> (SectorProblem, Option<Vec<usize>>) {
    let n = prob.n;
    let anchor = prob.anchor_site;
    let max_row_pre = prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0);
    let q_win = if w19_r1_b2 && max_row_pre >= 8 {
        Q_WIN_R1
    } else {
        Q_WIN_W181
    };
    if anchor >= n || n > u16::MAX as usize {
        return (prob.clone(), None);
    }
    let mut gens = prob.generators.clone();
    if prob.period > 1 && n % prob.period == 0 {
        let p = prob.period;
        let cyc: Vec<usize> = (0..n).map(|q| (q / p) * p + (q + 1) % p).collect();
        gens.push(cyc);
    }
    let act_gens = filter_anchor_preserving(&gens, anchor);
    if act_gens.is_empty() {
        return (prob.clone(), None);
    }
    let orbits_info = match SymmetryOrbits::compute(n, &act_gens, 1) {
        Ok(o) => o,
        Err(_) => return (prob.clone(), None),
    };

    let mut orbit_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for q in anchor..n {
        orbit_map.entry(orbits_info.site_rep[q]).or_default().push(q);
    }
    let raw_orbits: Vec<Vec<usize>> = orbit_map.into_values().collect();
    let num_orbits = raw_orbits.len();
    if num_orbits == 0 {
        return (prob.clone(), None);
    }
    let mut orb_of = vec![usize::MAX; n];
    for (oid, sites) in raw_orbits.iter().enumerate() {
        for &q in sites {
            orb_of[q] = oid;
        }
    }

    // Build incident checks on `[anchor, n)`.
    let m = prob.checks.len();
    let mut hr: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut vc: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, row) in prob.checks.iter().enumerate() {
        let mut cols = Vec::new();
        for q in row.support() {
            if q >= anchor {
                cols.push(q);
                vc[q].push(ci);
            }
        }
        hr.push(cols);
    }

    let mut all_orbits_have_intra = true;
    for (oid, sites) in raw_orbits.iter().enumerate() {
        if sites.len() < MIN_ORBIT_LEN {
            continue;
        }
        let r0 = sites[0];
        let has_intra = vc[r0]
            .iter()
            .any(|&ci| hr[ci].iter().any(|&s| s != r0 && orb_of[s] == oid));
        if !has_intra {
            all_orbits_have_intra = false;
            break;
        }
    }

    // Addendum 18h `Wave BB-1` (`+bbc`, `Theorem BB-Canon.1`):
    // Attempt regular-block `V_2`-preserving `bbc_bfs` BEFORE `generate_block_inv_group` so
    // startup skips `inv_group` enumeration and preserves `anchor_site = M` and `V_1 = [0, M)`!
    if w29_bb_canon
        && !(w19_r1_b2 && max_row_pre >= 8)
        && anchor > 0
        && num_orbits == 1
        && raw_orbits[0].len() == n - anchor
        && raw_orbits[0].len() >= MIN_ORBIT_LEN
        && !preserve_orbit_order
    {
        let m_v2 = n - anchor;
        if let Some(steps_v2) = bbc_restrict(n, anchor, m_v2, &act_gens) {
            if RegularBlockCanon::build(m_v2, &steps_v2).is_some() {
                let r0 = raw_orbits[0][0];
                let mut placed = vec![false; m_v2];
                let mut order_v2 = Vec::with_capacity(m_v2);
                let mut bfs_q: VecDeque<usize> = VecDeque::new();
                placed[r0 - anchor] = true;
                order_v2.push(r0);
                bfs_q.push_back(r0);
                if let Some(c0) = vc[r0]
                    .iter()
                    .copied()
                    .filter(|&ci| hr[ci].len() >= 2)
                    .min_by_key(|&ci| (hr[ci].len(), prob.checks[ci].weight(), ci))
                {
                    let mut c0_nbrs: Vec<usize> = hr[c0]
                        .iter()
                        .copied()
                        .filter(|&q| !placed[q - anchor])
                        .collect();
                    c0_nbrs.sort_unstable_by_key(|&q| (Reverse(vc[q].len()), q));
                    for q in c0_nbrs {
                        if !placed[q - anchor] {
                            placed[q - anchor] = true;
                            order_v2.push(q);
                            bfs_q.push_back(q);
                        }
                    }
                }
                while order_v2.len() < m_v2 {
                    let Some(u) = bfs_q.pop_front() else {
                        break;
                    };
                    let mut nbrs: Vec<usize> = Vec::new();
                    for &ci in &vc[u] {
                        for &v in &hr[ci] {
                            if !placed[v - anchor] {
                                nbrs.push(v);
                            }
                        }
                    }
                    nbrs.sort_unstable_by_key(|&q| (Reverse(vc[q].len()), q));
                    nbrs.dedup();
                    for v in nbrs {
                        if !placed[v - anchor] {
                            placed[v - anchor] = true;
                            order_v2.push(v);
                            bfs_q.push_back(v);
                        }
                    }
                }
                for q in anchor..n {
                    if !placed[q - anchor] {
                        placed[q - anchor] = true;
                        order_v2.push(q);
                    }
                }
                debug_assert_eq!(order_v2.len(), m_v2);
                let mut inv_perm = Vec::with_capacity(n);
                inv_perm.extend(0..anchor);
                inv_perm.extend(order_v2);
                debug_assert_eq!(inv_perm.len(), n);
                let mut perm = vec![0usize; n];
                for (new_q, &old_q) in inv_perm.iter().enumerate() {
                    perm[old_q] = new_q;
                }
                let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
                let new_stabs: Vec<BitVec> =
                    prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
                let new_gens: Vec<Vec<usize>> = act_gens
                    .iter()
                    .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
                    .collect();
                let mut transformed = prob.clone();
                transformed.checks = new_checks;
                transformed.stabilizers = new_stabs;
                transformed.generators = new_gens;
                transformed.anchor_site = anchor;
                transformed.period = 1;
                return (transformed, Some(inv_perm));
            }
        }
    }

    let inv_group = generate_block_inv_group(n, anchor, &act_gens);
    let mut max_stab_size = 1usize;
    if !inv_group.is_empty() {
        for sites in &raw_orbits {
            let r0 = sites[0];
            let stab = inv_group.iter().filter(|g| g[r0] as usize == r0).count();
            if stab > max_stab_size {
                max_stab_size = stab;
            }
        }
    }

    // `#785` Catch #2 (`A1b` `|Stab| >= 4` non-contiguous orbit collision guard):
    // When `anchor == 0 && max_stab_size >= 4`, `W6Protocol` activates `use_a1b_sector` which
    // relies on contiguous orbits; leave `A1b` codes (`toric3d_7`, `tanner_1054`) contiguous!
    if anchor == 0 && max_stab_size >= 4 {
        return (prob.clone(), None);
    }

    // Wave 19 `Theorem W19-A1` (`#838`/`#840`/`#841`/`#850`):
    // On single-anchor-orbit (`anchor > 0 && num_orbits == 1 && max_row >= 8 && max_stab_size < 4`),
    // perform full-code diagonal Transverse-BFS placing `r_0 in V_2` at `0` and ALL `w - 1`
    // neighbors of `c_0` across BOTH `V_2` and `V_1` at `1..=w-1`, setting `transformed.anchor_site = 0`!
    // (Keeps `+a5` `S2` plaquette drops untouched on `w <= 6` `bb_1440/1512/2880_w6`!)
    let max_row = prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0);
    if w19_r1_b2
        && anchor > 0
        && num_orbits == 1
        && raw_orbits[0].len() >= MIN_ORBIT_LEN
        && !preserve_orbit_order
        && max_row >= 8
        && max_stab_size < 4
        && inv_group.len() > 1
    {
        let mut full_hr: Vec<Vec<usize>> = Vec::with_capacity(m);
        let mut full_vc: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (ci, row) in prob.checks.iter().enumerate() {
            let mut cols = Vec::new();
            for q in row.support() {
                cols.push(q);
                full_vc[q].push(ci);
            }
            full_hr.push(cols);
        }
        let r0 = raw_orbits[0][0];
        let mut placed = vec![false; n];
        let mut inv_perm = Vec::with_capacity(n);
        placed[r0] = true;
        inv_perm.push(r0);
        let full_horizon_bfs = bb9_full_horizon_ok(
            w29_bb_full_trans_a8,
            w19_r1_b2 && max_row >= 8,
            num_orbits,
            max_stab_size,
            inv_group.len(),
            n,
        );
        let bfs_q_win = if full_horizon_bfs { n } else { q_win };
        let mut added = 0usize;
        let mut bfs_q: VecDeque<usize> = VecDeque::new();
        bfs_q.push_back(r0);
        if let Some(c0) = full_vc[r0]
            .iter()
            .copied()
            .filter(|&ci| full_hr[ci].len() >= 2)
            .min_by_key(|&ci| (full_hr[ci].len(), ci))
        {
            let mut c0_nbrs: Vec<usize> = full_hr[c0]
                .iter()
                .copied()
                .filter(|&q| !placed[q])
                .collect();
            // Prefer `V_2` (`q >= anchor`) then `V_1` (or `V_1` then `V_2` under `W22-A1b`), descending degree, ascending `q`.
            c0_nbrs.sort_unstable_by_key(|&q| {
                (
                    if w22_a8_sym { q >= anchor } else { q < anchor },
                    Reverse(full_vc[q].len()),
                    q,
                )
            });
            for q in c0_nbrs {
                if !placed[q] {
                    placed[q] = true;
                    inv_perm.push(q);
                    if w29_bb_full_trans_a8 {
                        bfs_q.push_back(q);
                    }
                    added += 1;
                }
            }
        }
        while added < bfs_q_win {
            let Some(u) = bfs_q.pop_front() else {
                break;
            };
            let mut nbrs: Vec<usize> = Vec::new();
            for &ci in &full_vc[u] {
                for &v in &full_hr[ci] {
                    if !placed[v] {
                        nbrs.push(v);
                    }
                }
            }
            nbrs.sort_unstable_by_key(|&q| {
                (
                    if w22_a8_sym { q >= anchor } else { q < anchor },
                    Reverse(full_vc[q].len()),
                    q,
                )
            });
            nbrs.dedup();
            for v in nbrs {
                if added >= bfs_q_win {
                    break;
                }
                if !placed[v] {
                    placed[v] = true;
                    inv_perm.push(v);
                    bfs_q.push_back(v);
                    added += 1;
                }
            }
        }
        for q in anchor..n {
            if !placed[q] {
                placed[q] = true;
                inv_perm.push(q);
            }
        }
        for q in 0..anchor {
            if !placed[q] {
                placed[q] = true;
                inv_perm.push(q);
            }
        }
        debug_assert_eq!(inv_perm.len(), n);
        let mut perm = vec![0usize; n];
        for (new_q, &old_q) in inv_perm.iter().enumerate() {
            perm[old_q] = new_q;
        }
        let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
        let new_stabs: Vec<BitVec> = prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
        let new_gens: Vec<Vec<usize>> = act_gens
            .iter()
            .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
            .collect();
        let mut transformed = prob.clone();
        transformed.checks = new_checks;
        transformed.stabilizers = new_stabs;
        transformed.generators = new_gens;
        transformed.anchor_site = 0;
        transformed.period = 1;
        return (transformed, Some(inv_perm));
    }

    // `#774` + `#776` + Wave 19 `W19-R1` (`min_orbs = 2` on `w >= 8` when `w19_r1_b2`!):
    let min_orbs = if w19_r1_b2 && max_row >= 8 { 2usize } else { 4usize };
    if !(num_orbits >= min_orbs || max_stab_size >= 3 || !all_orbits_have_intra) {
        return (prob.clone(), None);
    }

    // Wave 22 `W22-C2` (`Cond W22-C2-1..8`, strictly below `anchor == 0 && max_stab_size >= 4` guard!):
    let use_w22_c2 = w22_a8_sym && anchor == 0 && num_orbits >= 4;
    let use_a1b_hardlast = w22_a8_sym && num_orbits == 2 && max_row >= 8;

    // Greedy `orb_rank` (`#764` Detail 1; Wave 20 `W20-A2` two-tier greedy; Wave 22 `W22-C2-OrbOrder`).
    let orb_order: Vec<usize> = if preserve_orbit_order
        && !(w20_a2_s6b && s6b_rem_orbits > 0 && s6b_rem_orbits < num_orbits)
    {
        (0..num_orbits).collect()
    } else if use_w22_c2 {
        // Wave 22 `W22-C2-OrbOrder` (`Cond W22-C2-6`): degree-primary + `cnt_at_min` orbit ordering.
        let mut chosen = vec![false; num_orbits];
        let mut order = Vec::with_capacity(num_orbits);
        let mut forb_sim = vec![false; n];
        let mut seen_stamp = vec![usize::MAX; num_orbits];
        let tiers: Vec<(usize, usize)> = if preserve_orbit_order
            && w20_a2_s6b
            && s6b_rem_orbits > 0
            && s6b_rem_orbits < num_orbits
        {
            vec![(0, s6b_rem_orbits), (s6b_rem_orbits, num_orbits)]
        } else {
            vec![(0, num_orbits)]
        };
        for (t_lo, t_hi) in tiers {
            if t_lo >= t_hi {
                continue;
            }
            if order.is_empty() {
                let first_orb = (t_lo..t_hi)
                    .min_by_key(|&oid| (Reverse(vc[raw_orbits[oid][0]].len()), raw_orbits[oid][0]))
                    .unwrap_or(t_lo);
                chosen[first_orb] = true;
                order.push(first_orb);
                for &q in &raw_orbits[first_orb] {
                    forb_sim[q] = true;
                }
            }
            while order.len() < t_hi {
                let mut single_hits = vec![0usize; num_orbits];
                let mut min_rem = vec![usize::MAX; num_orbits];
                let mut cnt_at_min = vec![0usize; num_orbits];
                seen_stamp.fill(usize::MAX);
                for (ci, cols) in hr.iter().enumerate() {
                    let mut rem_cnt = 0usize;
                    let mut last_q = 0usize;
                    for &q in cols {
                        if !forb_sim[q] {
                            rem_cnt += 1;
                            last_q = q;
                        }
                    }
                    if rem_cnt == 1 {
                        let oid = orb_of[last_q];
                        if oid >= t_lo && oid < t_hi && !chosen[oid] {
                            single_hits[oid] += 1;
                        }
                    }
                    if rem_cnt > 0 {
                        for &q in cols {
                            if !forb_sim[q] {
                                let oid = orb_of[q];
                                if oid >= t_lo
                                    && oid < t_hi
                                    && !chosen[oid]
                                    && seen_stamp[oid] != ci
                                {
                                    seen_stamp[oid] = ci;
                                    if rem_cnt < min_rem[oid] {
                                        min_rem[oid] = rem_cnt;
                                        cnt_at_min[oid] = 1;
                                    } else if rem_cnt == min_rem[oid] {
                                        cnt_at_min[oid] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let next_orb = (t_lo..t_hi)
                    .filter(|&oid| !chosen[oid])
                    .min_by_key(|&oid| {
                        (
                            Reverse(single_hits[oid]),
                            Reverse(vc[raw_orbits[oid][0]].len()),
                            min_rem[oid],
                            Reverse(cnt_at_min[oid]),
                            oid,
                        )
                    })
                    .unwrap();
                chosen[next_orb] = true;
                order.push(next_orb);
                for &q in &raw_orbits[next_orb] {
                    forb_sim[q] = true;
                }
            }
        }
        order
    } else if w20_a2_s6b && preserve_orbit_order && s6b_rem_orbits > 0 && s6b_rem_orbits < num_orbits
    {
        // Wave 20 `W20-A2` (`Cond W20-A2a..d`): independently order tier 1 `[0..s6b_rem_orbits)`
        // and tier 2 `[s6b_rem_orbits..num_orbits)` with `single_hits` + `two_hits` pair-closure!
        let mut chosen = vec![false; num_orbits];
        let mut order = Vec::with_capacity(num_orbits);
        let mut forb_sim = vec![false; n];
        let tiers = [(0usize, s6b_rem_orbits), (s6b_rem_orbits, num_orbits)];
        for (t_lo, t_hi) in tiers {
            if t_lo >= t_hi {
                continue;
            }
            // Identify `c_0` of the tier's seed orbit for tie-breaking.
            let mut on_c0 = vec![false; num_orbits];
            if order.is_empty() {
                let first_orb = (t_lo..t_hi)
                    .min_by_key(|&oid| (Reverse(vc[raw_orbits[oid][0]].len()), raw_orbits[oid][0]))
                    .unwrap_or(t_lo);
                chosen[first_orb] = true;
                order.push(first_orb);
                let r0 = raw_orbits[first_orb][0];
                if let Some(c0) = vc[r0]
                    .iter()
                    .copied()
                    .filter(|&ci| hr[ci].len() >= 2)
                    .min_by_key(|&ci| (hr[ci].len(), ci))
                {
                    for &q in &hr[c0] {
                        if orb_of[q] < num_orbits {
                            on_c0[orb_of[q]] = true;
                        }
                    }
                }
                for &q in &raw_orbits[first_orb] {
                    forb_sim[q] = true;
                }
            }
            while order.len() < t_hi {
                let mut single_hits = vec![0usize; num_orbits];
                let mut two_hits = vec![0usize; num_orbits];
                let mut min_rem = vec![usize::MAX; num_orbits];
                for cols in &hr {
                    let mut rem_cnt = 0usize;
                    let mut last_q = 0usize;
                    let mut prev_q = 0usize;
                    for &q in cols {
                        if !forb_sim[q] {
                            rem_cnt += 1;
                            prev_q = last_q;
                            last_q = q;
                        }
                    }
                    if rem_cnt == 1 {
                        let oid = orb_of[last_q];
                        if oid >= t_lo && oid < t_hi && !chosen[oid] {
                            single_hits[oid] += 1;
                        }
                    } else if rem_cnt == 2 {
                        let o1 = orb_of[prev_q];
                        let o2 = orb_of[last_q];
                        if o1 >= t_lo && o1 < t_hi && !chosen[o1] {
                            two_hits[o1] += 1;
                        }
                        if o2 != o1 && o2 >= t_lo && o2 < t_hi && !chosen[o2] {
                            two_hits[o2] += 1;
                        }
                    }
                    if rem_cnt > 0 {
                        for &q in cols {
                            if !forb_sim[q] {
                                let oid = orb_of[q];
                                if oid >= t_lo && oid < t_hi && !chosen[oid] && rem_cnt < min_rem[oid]
                                {
                                    min_rem[oid] = rem_cnt;
                                }
                            }
                        }
                    }
                }
                let next_orb = (t_lo..t_hi)
                    .filter(|&oid| !chosen[oid])
                    .min_by_key(|&oid| {
                        (
                            Reverse(single_hits[oid]),
                            Reverse(two_hits[oid]),
                            !on_c0[oid],
                            min_rem[oid],
                            Reverse(vc[raw_orbits[oid][0]].len()),
                            oid,
                        )
                    })
                    .unwrap();
                chosen[next_orb] = true;
                order.push(next_orb);
                for &q in &raw_orbits[next_orb] {
                    forb_sim[q] = true;
                }
            }
        }
        order
    } else {
        let mut chosen = vec![false; num_orbits];
        let mut order = Vec::with_capacity(num_orbits);
        // Seed first orbit: highest degree at its rep (tie-break smallest rep).
        let first_orb = (0..num_orbits)
            .min_by_key(|&oid| (Reverse(vc[raw_orbits[oid][0]].len()), raw_orbits[oid][0]))
            .unwrap_or(0);
        chosen[first_orb] = true;
        order.push(first_orb);

        // Identify shortest check `c_0` of `r_0`.
        let r0 = raw_orbits[first_orb][0];
        let c0_opt = vc[r0]
            .iter()
            .copied()
            .filter(|&ci| hr[ci].len() >= 2)
            .min_by_key(|&ci| (hr[ci].len(), ci));
        let mut on_c0 = vec![false; num_orbits];
        if let Some(c0) = c0_opt {
            for &q in &hr[c0] {
                if orb_of[q] < num_orbits {
                    on_c0[orb_of[q]] = true;
                }
            }
        }

        let mut forb_sim = vec![false; n];
        for &q in &raw_orbits[first_orb] {
            forb_sim[q] = true;
        }
        while order.len() < num_orbits {
            // Count checks where only 1 site remains outside `forb_sim`, bucketed by orbit.
            let mut single_hits = vec![0usize; num_orbits];
            let mut min_rem = vec![usize::MAX; num_orbits];
            for cols in &hr {
                let mut rem_cnt = 0usize;
                let mut last_q = 0usize;
                for &q in cols {
                    if !forb_sim[q] {
                        rem_cnt += 1;
                        last_q = q;
                    }
                }
                if rem_cnt == 1 {
                    let oid = orb_of[last_q];
                    if oid < num_orbits && !chosen[oid] {
                        single_hits[oid] += 1;
                    }
                }
                if rem_cnt > 0 {
                    for &q in cols {
                        if !forb_sim[q] {
                            let oid = orb_of[q];
                            if oid < num_orbits && !chosen[oid] && rem_cnt < min_rem[oid] {
                                min_rem[oid] = rem_cnt;
                            }
                        }
                    }
                }
            }
            let next_orb = (0..num_orbits)
                .filter(|&oid| !chosen[oid])
                .min_by_key(|&oid| {
                    (
                        Reverse(single_hits[oid]),
                        !on_c0[oid],
                        min_rem[oid],
                        Reverse(vc[raw_orbits[oid][0]].len()),
                        oid,
                    )
                })
                .unwrap();
            chosen[next_orb] = true;
            order.push(next_orb);
            for &q in &raw_orbits[next_orb] {
                forb_sim[q] = true;
            }
        }
        order
    };

    let mut orb_rank = vec![num_orbits; num_orbits];
    for (rk, &oid) in orb_order.iter().enumerate() {
        orb_rank[oid] = rk;
    }

    // Root-by-Root Check-First Transverse-BFS on `[anchor, n)` (`[0, anchor)` fixed!).
    let mut placed = vec![false; n];
    let mut inv_perm = Vec::with_capacity(n);
    for q in 0..anchor {
        inv_perm.push(q);
        placed[q] = true;
    }

    if use_w22_c2 {
        // Wave 22 `W22-C2-WindowClean` (`Cond W22-C2-4`, `Cond W22-C2-ASTRA-3`):
        // exclude cumulative cascade-dead orbits (singleton peeling + homogeneous RREF matching
        // `build_with_r1_w22`!) from each root's `c_0` & BFS window, flushing dead orbits
        // immediately without growing a BFS window.
        let mut in_fk_accum = vec![false; n];
        let max_nm = if w27_p1_wide { 5632 } else { 4096 };
        let run_rref_win = n <= max_nm && m <= max_nm;
        for &oid in &orb_order {
            loop {
                let mut changed = false;
                for cols in &hr {
                    let mut rem_cnt = 0usize;
                    let mut last_q = 0usize;
                    for &q in cols {
                        if !in_fk_accum[q] {
                            rem_cnt += 1;
                            last_q = q;
                            if rem_cnt > 1 {
                                break;
                            }
                        }
                    }
                    if rem_cnt == 1 {
                        let c_oid = orb_of[last_q];
                        if c_oid < num_orbits {
                            for &oq in &raw_orbits[c_oid] {
                                if !in_fk_accum[oq] {
                                    in_fk_accum[oq] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            if run_rref_win {
                loop {
                    let active_cols: Vec<usize> = (0..n).filter(|&q| !in_fk_accum[q]).collect();
                    if active_cols.is_empty() {
                        break;
                    }
                    let (_inc, forced_zeros) = rref_bitset_elim_rows(
                        n,
                        m,
                        hr.iter().map(|cols| cols.iter().copied()),
                        &active_cols,
                        None,
                    );
                    let mut changed = false;
                    for u in forced_zeros {
                        let c_oid = orb_of[u];
                        if c_oid < num_orbits {
                            for &oq in &raw_orbits[c_oid] {
                                if !in_fk_accum[oq] {
                                    in_fk_accum[oq] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }

            let Some(&rk_site) = raw_orbits[oid].iter().find(|&&q| !placed[q]) else {
                for &q in &raw_orbits[oid] {
                    in_fk_accum[q] = true;
                }
                continue;
            };
            // If `oid` is already cascade-dead in `in_fk_accum`, flush it without growing a BFS window.
            if in_fk_accum[rk_site] {
                for &q in &raw_orbits[oid] {
                    if !placed[q] {
                        placed[q] = true;
                        inv_perm.push(q);
                    }
                    in_fk_accum[q] = true;
                }
                continue;
            }
            placed[rk_site] = true;
            inv_perm.push(rk_site);
            let mut added = 0usize;
            let mut bfs_q: VecDeque<usize> = VecDeque::new();
            bfs_q.push_back(rk_site);

            if let Some(c0) = vc[rk_site]
                .iter()
                .copied()
                .filter(|&ci| hr[ci].iter().filter(|&&q| !in_fk_accum[q]).count() >= 2)
                .min_by_key(|&ci| {
                    let live_len = hr[ci].iter().filter(|&&q| !in_fk_accum[q]).count();
                    let intra_orb_cnt = hr[ci]
                        .iter()
                        .filter(|&&q| !in_fk_accum[q] && q != rk_site && orb_of[q] == oid)
                        .count();
                    (live_len, usize::MAX - intra_orb_cnt, ci)
                })
            {
                let mut c0_nbrs: Vec<usize> = hr[c0]
                    .iter()
                    .copied()
                    .filter(|&q| !placed[q] && !in_fk_accum[q])
                    .collect();
                c0_nbrs.sort_unstable_by_key(|&q| (Reverse(vc[q].len()), orb_rank[orb_of[q]], q));
                for q in c0_nbrs {
                    if !placed[q] {
                        placed[q] = true;
                        inv_perm.push(q);
                        if w29_bb_full_trans_a8 {
                            bfs_q.push_back(q);
                        }
                        added += 1;
                    }
                }
            }

            while added < q_win {
                let Some(u) = bfs_q.pop_front() else {
                    break;
                };
                let mut nbrs: Vec<usize> = Vec::new();
                for &ci in &vc[u] {
                    for &v in &hr[ci] {
                        if !placed[v] && !in_fk_accum[v] {
                            nbrs.push(v);
                        }
                    }
                }
                nbrs.sort_unstable_by_key(|&q| (orb_rank[orb_of[q]], Reverse(vc[q].len()), q));
                nbrs.dedup();
                for v in nbrs {
                    if added >= q_win {
                        break;
                    }
                    if !placed[v] {
                        placed[v] = true;
                        inv_perm.push(v);
                        bfs_q.push_back(v);
                        added += 1;
                    }
                }
            }

            for &q in &raw_orbits[oid] {
                if !placed[q] {
                    placed[q] = true;
                    inv_perm.push(q);
                }
                in_fk_accum[q] = true;
            }
        }
    } else {
        let full_horizon_bfs = bb9_full_horizon_ok(
            w29_bb_full_trans_a8,
            w19_r1_b2 && max_row >= 8,
            num_orbits,
            max_stab_size,
            inv_group.len(),
            n,
        );
        let bfs_q_win = if full_horizon_bfs { n } else { q_win };
        for &oid in &orb_order {
            let Some(&rk_site) = raw_orbits[oid].iter().find(|&&q| !placed[q]) else {
                continue;
            };
            placed[rk_site] = true;
            inv_perm.push(rk_site);
            let mut added = 0usize;
            let mut bfs_q: VecDeque<usize> = VecDeque::new();
            bfs_q.push_back(rk_site);

            // Place `c_0 \ {rk_site}` sorted by `(-vc[q].len(), orb_rank[orb_of[q]], q)` (`#764` Detail 1),
            // or same-orbit hard-last under `W22-A1b` (`B == 2 && max_row >= 8`).
            if let Some(c0) = vc[rk_site]
                .iter()
                .copied()
                .filter(|&ci| hr[ci].len() >= 2)
                .min_by_key(|&ci| (hr[ci].len(), ci))
            {
                let mut c0_nbrs: Vec<usize> = hr[c0]
                    .iter()
                    .copied()
                    .filter(|&q| !placed[q])
                    .collect();
                if use_a1b_hardlast {
                    c0_nbrs.sort_unstable_by_key(|&q| {
                        (orb_of[q] == oid, Reverse(vc[q].len()), orb_rank[orb_of[q]], q)
                    });
                } else {
                    c0_nbrs.sort_unstable_by_key(|&q| (Reverse(vc[q].len()), orb_rank[orb_of[q]], q));
                }
                for q in c0_nbrs {
                    if !placed[q] {
                        placed[q] = true;
                        inv_perm.push(q);
                        if w29_bb_full_trans_a8 {
                            bfs_q.push_back(q);
                        }
                        added += 1;
                    }
                }
            }

            // Remaining 1-hop / BFS check neighbors up to `bfs_q_win` (`44` W18.1/W18.2, `64` W19, `n` BB9).
            while added < bfs_q_win {
                let Some(u) = bfs_q.pop_front() else {
                    break;
                };
                let mut nbrs: Vec<usize> = Vec::new();
                for &ci in &vc[u] {
                    for &v in &hr[ci] {
                        if !placed[v] {
                            nbrs.push(v);
                        }
                    }
                }
                if use_a1b_hardlast {
                    nbrs.sort_unstable_by_key(|&q| {
                        (orb_of[q] == oid, orb_rank[orb_of[q]], Reverse(vc[q].len()), q)
                    });
                } else {
                    nbrs.sort_unstable_by_key(|&q| (orb_rank[orb_of[q]], Reverse(vc[q].len()), q));
                }
                nbrs.dedup();
                for v in nbrs {
                    if added >= bfs_q_win {
                        break;
                    }
                    if !placed[v] {
                        placed[v] = true;
                        inv_perm.push(v);
                        bfs_q.push_back(v);
                        added += 1;
                    }
                }
            }
        }
    }

    // Append any remaining unplaced sites in `orb_order`.
    for &oid in &orb_order {
        for &q in &raw_orbits[oid] {
            if !placed[q] {
                placed[q] = true;
                inv_perm.push(q);
            }
        }
    }
    assert_eq!(inv_perm.len(), n);

    let mut perm = vec![0usize; n];
    for (new_q, &old_q) in inv_perm.iter().enumerate() {
        perm[old_q] = new_q;
    }

    let new_checks: Vec<BitVec> = prob.checks.iter().map(|r| r.permute(&perm)).collect();
    let new_stabs: Vec<BitVec> = prob.stabilizers.iter().map(|r| r.permute(&perm)).collect();
    let new_gens: Vec<Vec<usize>> = act_gens
        .iter()
        .map(|g| (0..n).map(|new_q| perm[g[inv_perm[new_q]]]).collect())
        .collect();

    let mut transformed = prob.clone();
    transformed.checks = new_checks;
    transformed.stabilizers = new_stabs;
    transformed.generators = new_gens;
    transformed.period = 1;
    (transformed, Some(inv_perm))
}

/// Compact flat CSR table for one active contiguous orbit `O_k = [lo, hi)`.
#[derive(Clone, Debug)]
struct OrbitA8Table {
    lo: usize,
    hi: usize,
    q_max: usize,
    /// Wave 25B `G01a/b` (`PureHx` on `OrbitA8Table` roots, e.g. `B = 2` `w = 6` BB).
    cascade_dead: bool,
    root_min_wt: u16,
    cascade_blocks: Vec<u32>,
    /// Flat CSR: entry `(a_off * q_max + (q_off - 1))` -> slice of forbidden sites `b` in `forb_sites`.
    off: Vec<u32>,
    forb_sites: Vec<u32>,
}

impl OrbitA8Table {
    #[inline(always)]
    fn forbidden_for(&self, a_off: usize, q_off: usize) -> &[u32] {
        let idx = a_off * self.q_max + (q_off - 1);
        let s = unsafe { *self.off.get_unchecked(idx) } as usize;
        let e = unsafe { *self.off.get_unchecked(idx + 1) } as usize;
        &self.forb_sites[s..e]
    }
}

/// Wave 25 `#05` (`out05_cpm_coset_a8.md §4`): affine representation `x_u = one ^ <linear, t>`
/// over free RREF parameters `t` for depth-2 sibling-conditioned `W22-C2` cascades.
#[derive(Clone)]
struct AffineSite {
    linear: Vec<u64>,
    one: bool,
}

enum PairEffect {
    Dead,
    Zeroes(Vec<u16>),
}

fn condition_zero(forms: &mut [AffineSite], q: u16) -> bool {
    let eq = forms[usize::from(q)].clone();
    let Some(word) = eq.linear.iter().position(|&w| w != 0) else {
        return !eq.one;
    };
    let mask = 1u64 << eq.linear[word].trailing_zeros();
    for site in forms {
        if (site.linear[word] & mask) != 0 {
            for (dst, &src) in site.linear.iter_mut().zip(&eq.linear) {
                *dst ^= src;
            }
            site.one ^= eq.one;
        }
    }
    true
}

fn pair_effect(forms: &[AffineSite], q: u16) -> PairEffect {
    let chosen = &forms[usize::from(q)];
    if !chosen.one && chosen.linear.iter().all(|&w| w == 0) {
        return PairEffect::Dead;
    }
    let mut zeroes = Vec::new();
    for (u, site) in forms.iter().enumerate() {
        let fixed_zero = !site.one && site.linear.iter().all(|&w| w == 0);
        let opposite = site.one != chosen.one && site.linear == chosen.linear;
        if fixed_zero || opposite {
            if let Ok(u16_v) = u16::try_from(u) {
                zeroes.push(u16_v);
            }
        }
    }
    PairEffect::Zeroes(zeroes)
}

/// Pure-`H_X` GF(2) RREF returning full affine site forms `x_u = one ^ <linear, t>` for `x_{rhs_col} = 1`
/// and `x_q = 0` for all `q not in active_cols \ {rhs_col}` (`None` if inconsistent).
fn build_affine_forms_from_hx(
    code: &CsrCode,
    active_cols: &[usize],
    rhs_col: usize,
) -> Option<Vec<AffineSite>> {
    let n = code.n;
    let m = code.m;
    let nc = active_cols.len();
    let nw = (nc + 63) / 64;
    let mut col_to_pos = vec![usize::MAX; n];
    for (j, &q) in active_cols.iter().enumerate() {
        col_to_pos[q] = j;
    }
    let mut rows: Vec<Vec<u64>> = Vec::with_capacity(m);
    let mut rhs: Vec<bool> = Vec::with_capacity(m);
    for ci in 0..m {
        let mut row = vec![0u64; nw];
        let mut any_nz = false;
        let mut r_bit = false;
        for &q_u32 in code.hr(ci) {
            let q = q_u32 as usize;
            if q == rhs_col {
                r_bit = true;
            }
            let pos = col_to_pos[q];
            if pos != usize::MAX {
                row[pos >> 6] |= 1u64 << (pos & 63);
                any_nz = true;
            }
        }
        if any_nz || r_bit {
            rows.push(row);
            rhs.push(r_bit);
        }
    }
    let nrows = rows.len();
    let mut piv_row_for_col = vec![usize::MAX; nc];
    let mut rank = 0usize;
    for col in 0..nc {
        let cw = col >> 6;
        let cbit = 1u64 << (col & 63);
        let mut piv = None;
        for r in rank..nrows {
            if (rows[r][cw] & cbit) != 0 {
                piv = Some(r);
                break;
            }
        }
        let Some(p) = piv else {
            continue;
        };
        if p != rank {
            rows.swap(p, rank);
            rhs.swap(p, rank);
        }
        let piv_rhs = rhs[rank];
        for r in 0..nrows {
            if r != rank && (rows[r][cw] & cbit) != 0 {
                if r < rank {
                    let (lo, hi) = rows.split_at_mut(rank);
                    let dst = &mut lo[r];
                    let src = &hi[0];
                    for w in 0..nw {
                        dst[w] ^= src[w];
                    }
                } else {
                    let (lo, hi) = rows.split_at_mut(r);
                    let dst = &mut hi[0];
                    let src = &lo[rank];
                    for w in 0..nw {
                        dst[w] ^= src[w];
                    }
                }
                rhs[r] ^= piv_rhs;
            }
        }
        piv_row_for_col[col] = rank;
        rank += 1;
        if rank == nrows {
            break;
        }
    }
    for r in rank..nrows {
        if rhs[r] && rows[r].iter().all(|&w| w == 0) {
            return None;
        }
    }
    // Map free (non-pivot) active columns to parameter indices `0..n_free`.
    let mut free_id = vec![usize::MAX; nc];
    let mut n_free = 0usize;
    for col in 0..nc {
        if piv_row_for_col[col] == usize::MAX {
            free_id[col] = n_free;
            n_free += 1;
        }
    }
    let fw = (n_free + 63) / 64;
    let mut forms = vec![
        AffineSite {
            linear: vec![0u64; fw],
            one: false,
        };
        n
    ];
    forms[rhs_col].one = true;
    for col in 0..nc {
        let q = active_cols[col];
        let pr = piv_row_for_col[col];
        if pr == usize::MAX {
            let fi = free_id[col];
            forms[q].linear[fi >> 6] |= 1u64 << (fi & 63);
            forms[q].one = false;
        } else {
            forms[q].one = rhs[pr];
            for w in 0..nw {
                let mut bits = rows[pr][w];
                let base = w << 6;
                while bits != 0 {
                    let c2 = base + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if c2 != col {
                        let fi = free_id[c2];
                        if fi != usize::MAX {
                            forms[q].linear[fi >> 6] |= 1u64 << (fi & 63);
                        }
                    }
                }
            }
        }
    }
    Some(forms)
}

/// Wave 25B `G01a/b` (`out_g01 §G01a/b`): Pure-`H_X` affine parameterization `x_i = b_i ^ <a_i, t>`
/// over `K_F = { x : H_X x = 0, x_F = 0 }` (`n <= 4096`), giving BOTH forced zeros AND forced ones
/// lower bounds at root (`x_{r_k} = 1`) and across ordered depth-2 `root_c0` siblings!
#[derive(Clone)]
struct PureHx {
    n: usize,
    d: usize,
    a: Vec<u64>,
    b: Vec<u8>,
}

impl PureHx {
    fn build<I, R>(zero: &[bool], rows: I) -> Self
    where
        I: IntoIterator<Item = R>,
        R: IntoIterator<Item = usize>,
    {
        let n = zero.len();
        debug_assert!((1..=5632).contains(&n));
        let d = (n + 63) / 64;
        let mut a = vec![0u64; n * d];
        let mut row = vec![0u64; d];

        for cols in rows {
            row.fill(0);
            for i in cols {
                if !zero[i] {
                    row[i >> 6] ^= 1u64 << (i & 63);
                }
            }
            'insert: for h in 0..d {
                while row[h] != 0 {
                    let bit = row[h].trailing_zeros() as usize;
                    let p = (h << 6) + bit;
                    let base = p * d;
                    if (a[base + h] & (1u64 << bit)) == 0 {
                        a[base + h..base + d].copy_from_slice(&row[h..]);
                        break 'insert;
                    }
                    for j in h..d {
                        row[j] ^= a[base + j];
                    }
                }
            }
        }

        for p in (0..n).rev() {
            let h = p >> 6;
            let mask = 1u64 << (p & 63);
            if (a[p * d + h] & mask) == 0 {
                continue;
            }
            for i in 0..p {
                if (a[i * d + h] & mask) != 0 {
                    for j in h..d {
                        let v = a[p * d + j];
                        a[i * d + j] ^= v;
                    }
                }
            }
        }

        for i in 0..n {
            if !zero[i] {
                a[i * d + (i >> 6)] ^= 1u64 << (i & 63);
            }
        }

        Self {
            n,
            d,
            a,
            b: vec![0u8; n],
        }
    }

    #[inline(always)]
    fn key(&self, i: usize) -> &[u64] {
        &self.a[i * self.d..(i + 1) * self.d]
    }

    fn fix(&mut self, q: usize, value: u8) -> bool {
        let delta = self.b[q] ^ value;
        let Some(h) = self.key(q).iter().position(|&v| v != 0) else {
            return delta == 0;
        };
        let d = self.d;
        let pivot = 1u64 << self.a[q * d + h].trailing_zeros();
        for i in 0..self.n {
            if i == q || (self.a[i * d + h] & pivot) == 0 {
                continue;
            }
            for j in h..d {
                let v = self.a[q * d + j];
                self.a[i * d + j] ^= v;
            }
            self.b[i] ^= delta;
        }
        self.a[q * d..(q + 1) * d].fill(0);
        self.b[q] = value;
        true
    }

    #[inline(always)]
    fn value_if_one(&self, q: usize, i: usize) -> u8 {
        let key = self.key(i);
        if key.iter().all(|&v| v == 0) {
            self.b[i]
        } else if key == self.key(q) {
            self.b[i] ^ self.b[q] ^ 1
        } else {
            2
        }
    }

    fn one_facts(&self, q: usize, zero_bits: &mut [u64]) -> Option<u16> {
        zero_bits.fill(0);
        if self.b[q] == 0 && self.key(q).iter().all(|&v| v == 0) {
            return None;
        }
        let mut ones = 0u16;
        for i in 0..self.n {
            match self.value_if_one(q, i) {
                0 => zero_bits[i >> 6] |= 1u64 << (i & 63),
                1 => ones = ones.saturating_add(1),
                _ => {}
            }
        }
        Some(ones)
    }

    fn siblings(&mut self, candidates: &[usize]) -> (Vec<u64>, Vec<u16>) {
        let mut zeros = vec![0u64; candidates.len() * self.d];
        let mut lower = vec![u16::MAX; candidates.len()];
        for (j, &q) in candidates.iter().enumerate() {
            let mask = &mut zeros[j * self.d..(j + 1) * self.d];
            if let Some(count) = self.one_facts(q, mask) {
                lower[j] = count;
            }
            if !self.fix(q, 0) {
                break;
            }
        }
        (zeros, lower)
    }
}

/// Wave 18.1 `W18-R1` + Wave 19 `W19-CPU-R1` (`#759`, `#764`, `#842`, `Cond W19-CPU-R1a`):
/// Compact L1d/L2 per-root table for Transverse-BFS Cayley-SBP + Zero-Node Orbit Cascade +
/// dynamic-stride Phase C (`1==1` / `0==0`) stabilizer/orbit walk with 2-cycle fast-skip!
#[derive(Clone, Debug)]
struct TransverseRootTable {
    root: usize,
    q_max: usize,
    /// Precomputed shortest check `c_0` incident to `root` (`usize::MAX` if none; `Cond W19-R1a`).
    root_c0: usize,
    cascade_dead: bool,
    /// Wave 25B `G01a/b`: pure-`H_X` forced-ones lower bound at `x_{root} = 1` (`0` = unused).
    root_min_wt: u16,
    cascade_blocks: Vec<u32>,
    /// Wave 25 `#05` + Wave 25B `G01b`: ordered `(q_j, min_wt_lb, fresh_zeroes)` for `root_c0`
    /// siblings at `wt == 2` (`min_wt_lb == u16::MAX` means dead; `> root_cutoff` prunes!).
    depth2_c0_effects: Vec<(u16, u16, Vec<u16>)>,
    /// Unified `u32`-packed symmetric CSR (`(d << 16) | target`, deduplicated to min `d`, sorted by `(d, target)`).
    forb_off: Vec<u32>,
    forb_entries: Vec<u32>,
    /// Dynamic-stride flat Phase C rows (`phase_c_stride <= q_max`, capped at `32` when `|G| > 512`).
    phase_c_stride: usize,
    has_any_fixed_point_in_win: bool,
    phase_c_off: Vec<u32>,
    phase_c_flat: Vec<u16>,
}

/// Addendum 18h `Wave BB-1` (`+bbc`, `Theorem BB-Canon.1`, `Astra Max #125`):
/// Zero-trust regular block restriction & exact L1d-resident canonicalizer.
fn bbc_restrict(
    n: usize,
    lo: usize,
    m: usize,
    gens: &[Vec<usize>],
) -> Option<Vec<Vec<u16>>> {
    let hi = lo.checked_add(m)?;
    if hi > n || !(2..=4096).contains(&m) {
        return None;
    }
    let mut steps = Vec::new();
    for g in gens {
        if g.len() != n {
            return None;
        }
        let mut s = Vec::with_capacity(m);
        for &q in &g[lo..hi] {
            if !(lo..hi).contains(&q) {
                return None;
            }
            s.push((q - lo) as u16);
        }
        if s.iter().enumerate().any(|(i, &v)| i != v as usize)
            && !steps.contains(&s)
        {
            steps.push(s);
        }
    }
    Some(steps)
}

#[derive(Clone, Debug)]
struct Radix {
    stride: u16,
    size: u16,
    carry: u16,
}

#[derive(Clone, Debug)]
enum CoordinateIndex {
    Direct(Box<[u16]>),
    // Each nibble identifies one of sixteen consecutive coordinate ranges.
    Page(Box<[u8]>),
}

#[derive(Clone, Debug)]
struct AbelianBlock {
    site: Box<[u16]>,
    index: CoordinateIndex,
    levels: Box<[Radix]>,
}

#[inline(always)]
fn bbc_digit(a: usize, b: usize, radix: usize, sub: bool) -> usize {
    let b = if sub && b != 0 { radix - b } else { b };
    let t = a + b;
    t - radix * ((t >= radix) as usize)
}

#[inline(always)]
fn bbc_sum(levels: &[Radix], a: usize, b: usize, sub: bool) -> usize {
    // Common direct cyclic and two-generator torus cases.
    if levels.len() == 1 {
        return bbc_digit(a, b, levels[0].size as usize, sub);
    }
    if levels.len() == 2 && levels[1].carry == 0 {
        let n0 = levels[0].size as usize;
        let n1 = levels[1].size as usize;
        return bbc_digit(a % n0, b % n0, n0, sub)
            + n0 * bbc_digit(a / n0, b / n0, n1, sub);
    }

    // Reduce the triangular relations, highest generator first.
    let mut extra = [0i64; 12];
    let mut result = 0usize;
    for i in (0..levels.len()).rev() {
        let h = &levels[i];
        let stride = h.stride as usize;
        let size = h.size as usize;
        let x = ((a / stride) % size) as i64;
        let y = ((b / stride) % size) as i64;
        let t = extra[i] + x + if sub { -y } else { y };
        result += stride * t.rem_euclid(size as i64) as usize;
        let k = t.div_euclid(size as i64);
        if k != 0 && h.carry != 0 {
            for j in 0..i {
                let lower = &levels[j];
                let digit = (h.carry as usize / lower.stride as usize)
                    % lower.size as usize;
                extra[j] += k * digit as i64;
            }
        }
    }
    result
}

impl AbelianBlock {
    fn build(m: usize, steps: &[Vec<u16>]) -> Option<Self> {
        let mut site = vec![0u16];
        let mut id = vec![u16::MAX; m];
        let mut levels = Vec::new();
        id[0] = 0;

        for s in steps {
            let old = site.len();
            let mut y = s[0] as usize;
            if id[y] != u16::MAX {
                continue;
            }
            let mut size = 1;
            while id[y] == u16::MAX {
                if size >= m / old {
                    return None;
                }
                y = s[y] as usize;
                size += 1;
            }
            let carry = id[y];
            for power in 1..size {
                for j in 0..old {
                    let prev = site[(power - 1) * old + j] as usize;
                    let q = s[prev] as usize;
                    if id[q] != u16::MAX {
                        return None;
                    }
                    id[q] = site.len() as u16;
                    site.push(q as u16);
                }
            }
            levels.push(Radix {
                stride: old as u16,
                size: size as u16,
                carry,
            });
        }
        if site.len() != m || levels.is_empty() || levels.len() > 12 {
            return None;
        }

        // Certify the arithmetic against every supplied generator at every site.
        for g in steps {
            let shift = id[g[0] as usize] as usize;
            for x in 0..m {
                if bbc_sum(&levels, id[x] as usize, shift, false)
                    != id[g[x] as usize] as usize
                {
                    return None;
                }
            }
        }

        let index = if m <= 2048 {
            CoordinateIndex::Direct(id.into_boxed_slice())
        } else {
            let width = (m + 15) / 16;
            let mut pages = vec![0u8; (m + 1) / 2];
            for (q, &c) in id.iter().enumerate() {
                pages[q / 2] |= ((c as usize / width) as u8) << (4 * (q % 2));
            }
            CoordinateIndex::Page(pages.into_boxed_slice())
        };
        Some(Self {
            site: site.into_boxed_slice(),
            index,
            levels: levels.into_boxed_slice(),
        })
    }

    #[inline(always)]
    fn coord(&self, q: usize) -> usize {
        match &self.index {
            CoordinateIndex::Direct(t) => t[q] as usize,
            CoordinateIndex::Page(pages) => {
                let page = (pages[q / 2] >> (4 * (q % 2))) & 15;
                let width = (self.site.len() + 15) / 16;
                let start = page as usize * width;
                let end = (start + width).min(self.site.len());
                for i in start..end {
                    if self.site[i] as usize == q {
                        return i;
                    }
                }
                unreachable!("inconsistent verified coordinate index")
            }
        }
    }
}

#[derive(Clone, Debug)]
enum BlockAction {
    Abelian(AbelianBlock),
    Flat { mul: Box<[u16]>, inv: Box<[u16]> },
    Window { plus: Box<[u16]>, minus: Box<[u16]> },
}

#[derive(Clone, Debug)]
struct RegularBlockCanon {
    m: usize,
    q_max: usize,
    action: BlockAction,
}

// Each tree entry is (child, parent, forward generator).
fn bbc_right_column(
    tree: &[(usize, usize, usize)],
    steps: &[Vec<u16>],
    d: usize,
    col: &mut [u16],
) {
    col[0] = d as u16;
    for &(x, parent, gi) in tree {
        col[x] = steps[gi][col[parent] as usize];
    }
}

impl RegularBlockCanon {
    fn build(m: usize, steps: &[Vec<u16>]) -> Option<Self> {
        if !(2..=4096).contains(&m) || steps.is_empty() {
            return None;
        }
        for g in steps {
            if g.len() != m {
                return None;
            }
            let mut seen = vec![false; m];
            for &v in g {
                let x = v as usize;
                if x >= m || seen[x] {
                    return None;
                }
                seen[x] = true;
            }
        }

        let mut commutes = true;
        'pairs: for (i, g) in steps.iter().enumerate() {
            for h in &steps[..i] {
                for x in 0..m {
                    if g[h[x] as usize] != h[g[x] as usize] {
                        commutes = false;
                        break 'pairs;
                    }
                }
            }
        }
        if commutes {
            return Some(Self {
                m,
                q_max: m - 1,
                action: BlockAction::Abelian(AbelianBlock::build(m, steps)?),
            });
        }

        let mut seen = vec![false; m];
        let mut queue = vec![0usize];
        let mut tree = Vec::with_capacity(m - 1);
        seen[0] = true;
        let mut head = 0;
        while head < queue.len() {
            let x = queue[head];
            head += 1;
            for (gi, g) in steps.iter().enumerate() {
                let y = g[x] as usize;
                if !seen[y] {
                    seen[y] = true;
                    tree.push((y, x, gi));
                    queue.push(y);
                }
            }
        }
        if queue.len() != m {
            return None;
        }

        // Certify right multiplication by each generator at the root.
        let mut col = vec![0u16; m];
        for h in steps {
            bbc_right_column(&tree, steps, h[0] as usize, &mut col);
            for g in steps {
                for x in 0..m {
                    if col[g[x] as usize] != g[col[x] as usize] {
                        return None;
                    }
                }
            }
        }

        if m <= 1024 {
            let mut mul = vec![0u16; m * m];
            let mut inv = vec![0u16; m];
            for d in 0..m {
                bbc_right_column(&tree, steps, d, &mut col);
                for (a, &b) in col.iter().enumerate() {
                    mul[a * m + d] = b;
                    if b == 0 {
                        inv[d] = a as u16;
                    }
                }
            }
            Some(Self {
                m,
                q_max: m - 1,
                action: BlockAction::Flat {
                    mul: mul.into_boxed_slice(),
                    inv: inv.into_boxed_slice(),
                },
            })
        } else {
            let q_max = 512;
            let mut plus = vec![0u16; m * q_max];
            let mut minus = vec![0u16; m * q_max];
            for d in 1..=q_max {
                bbc_right_column(&tree, steps, d, &mut col);
                let base = (d - 1) * m;
                for (a, &b) in col.iter().enumerate() {
                    plus[base + a] = b;
                    minus[base + b as usize] = a as u16;
                }
            }
            Some(Self {
                m,
                q_max,
                action: BlockAction::Window {
                    plus: plus.into_boxed_slice(),
                    minus: minus.into_boxed_slice(),
                },
            })
        }
    }

    #[inline(always)]
    fn pair(&self, a: usize, d: usize) -> [usize; 2] {
        match &self.action {
            BlockAction::Abelian(g) => {
                let x = g.coord(a);
                let y = g.coord(d);
                let p = bbc_sum(&g.levels, x, y, false);
                let q = bbc_sum(&g.levels, x, y, true);
                [g.site[p] as usize, g.site[q] as usize]
            }
            BlockAction::Flat { mul, inv } => [
                mul[a * self.m + d] as usize,
                mul[a * self.m + inv[d] as usize] as usize,
            ],
            BlockAction::Window { plus, minus } => {
                let i = (d - 1) * self.m + a;
                [plus[i] as usize, minus[i] as usize]
            }
        }
    }
}

trait BbcNode {
    fn len(&self) -> usize;
    fn site(&self, i: usize) -> usize;
    fn one(&self, q: usize) -> bool;
    fn is_forbidden(&self, q: usize) -> bool;
    fn block_zero(&mut self, q: usize);
    fn next(&self, root: usize, from: usize, top: usize) -> usize;
}

struct BbcLive<'a> {
    code: &'a CsrCode,
    state: &'a mut SearchState,
}

impl BbcNode for BbcLive<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.state.selected_list.len()
    }

    #[inline(always)]
    fn site(&self, i: usize) -> usize {
        self.state.selected_list[i] as usize
    }

    #[inline(always)]
    fn one(&self, q: usize) -> bool {
        self.state.selected.get(q)
    }

    #[inline(always)]
    fn is_forbidden(&self, q: usize) -> bool {
        self.state.is_forbidden(q)
    }

    #[inline(always)]
    fn block_zero(&mut self, q: usize) {
        if !self.state.is_forbidden(q) {
            self.state.block_site(self.code, q);
        }
    }

    #[inline(always)]
    fn next(&self, root: usize, from: usize, top: usize) -> usize {
        a8_next_off(
            &self.state.free_mask,
            self.state.selected.words(),
            root,
            from,
            top,
        )
    }
}

impl RegularBlockCanon {
    #[inline(always)]
    fn band<N: BbcNode>(
        &self,
        node: &mut N,
        root: usize,
        first_selected: usize,
        end_selected: usize,
        first_d: usize,
        end_d: usize,
    ) -> bool {
        for i in first_selected..end_selected {
            let site = node.site(i);
            if site < root || site - root >= self.m {
                continue;
            }
            for d in first_d..end_d {
                let [p, q] = self.pair(site - root, d);
                if node.one(root + p) || node.one(root + q) {
                    return false;
                }
                node.block_zero(root + p);
                if p != q {
                    node.block_zero(root + q);
                }
            }
        }
        true
    }

    #[inline(always)]
    fn close<N: BbcNode>(
        &self,
        node: &mut N,
        root: usize,
        previous: (u16, u16),
    ) -> Option<(u16, u16)> {
        let count = node.len();
        let mut done = usize::from(previous.0).max(1);
        let old_count = usize::from(previous.1);
        assert!(done <= self.q_max + 1 && old_count <= count);
        assert!(count <= u16::MAX as usize);

        if !self.band(node, root, old_count, count, 1, done) {
            return None;
        }
        loop {
            let next = node.next(root, done, self.q_max);
            if next == done {
                break;
            }
            if !self.band(node, root, 0, count, done, next) {
                return None;
            }
            done = next;
        }

        // Zero-allocation Phase C tie-break (regular action has zero fixed points for `a != 0`).
        if done <= self.q_max && node.one(root + done) {
            for i in 0..count {
                let site = node.site(i);
                if site <= root || site - root >= self.m {
                    continue;
                }
                let a = site - root;
                let u0 = root + self.pair(a, done)[0];
                if !node.one(u0) {
                    continue;
                }
                for d in (done + 1)..=self.q_max {
                    let p = root + d;
                    if !node.is_forbidden(p) {
                        break;
                    }
                    let u = root + self.pair(a, d)[0];
                    if node.one(p) {
                        if node.one(u) {
                            continue;
                        } else {
                            break;
                        }
                    } else {
                        if node.one(u) {
                            return None;
                        }
                        node.block_zero(u);
                    }
                }
            }
        }

        Some((done as u16, count as u16))
    }
}

#[derive(Clone, Debug)]
struct RegCanonRoot {
    root: usize,
    root_c0: usize,
    cascade_dead: bool,
    root_min_wt: u16,
    cascade_blocks: Vec<u32>,
    canon: RegularBlockCanon,
}

#[derive(Clone, Debug)]
pub struct A8Protocol {
    /// Active contiguous orbit tables, indexed by `root_to_table[root_v]`.
    tables: Vec<OrbitA8Table>,
    root_to_table: Vec<u16>,
    /// Wave 18.1/19 `W18-R1`/`W19-R1` transverse root tables, indexed by `root_to_trans[root_v]`.
    trans_tables: Vec<TransverseRootTable>,
    root_to_trans: Vec<u16>,
    /// Addendum 18h `Wave BB-1` (`+bbc`): zero-trust regular-block full-`V_2` canonicalizer.
    reg_canon: Option<RegCanonRoot>,
    /// Wave 19 `W19-R1` (`#838`/`#840`/`#842`): enable `active_frontier()` on `root_to_trans` roots.
    r1_frontier_active: bool,
    /// Wave 29 BB-Track #9 (`+bb620a8`): cap `active_frontier()` at `Q_WIN_R1` and lift `a8_prev_m_off` cap to `u16::MAX`.
    bb9_cap_frontier: bool,
    active: bool,
}

impl A8Protocol {
    pub fn disabled() -> Self {
        Self {
            tables: Vec::new(),
            root_to_table: Vec::new(),
            trans_tables: Vec::new(),
            root_to_trans: Vec::new(),
            reg_canon: None,
            r1_frontier_active: false,
            bb9_cap_frontier: false,
            active: false,
        }
    }

    #[inline(always)]
    pub fn has_reg_canon_root(&self, root_v: usize) -> bool {
        self.reg_canon
            .as_ref()
            .map_or(false, |rc| rc.root == root_v)
    }

    #[inline(always)]
    pub fn is_active_for_root(&self, root_v: usize) -> bool {
        if !self.active {
            return false;
        }
        if let Some(ref rc) = self.reg_canon {
            if rc.root == root_v {
                return true;
            }
        }
        (root_v < self.root_to_table.len() && self.root_to_table[root_v] != u16::MAX)
            || (root_v < self.root_to_trans.len() && self.root_to_trans[root_v] != u16::MAX)
    }

    /// Wave 19 `W19-R1` (`Cond W19-R1a`, `#840`/`#841`): precomputed shortest check `c_0` incident to `root_v`.
    #[inline(always)]
    pub fn root_c0_check(&self, root_v: usize) -> Option<usize> {
        if !self.active || !self.r1_frontier_active {
            return None;
        }
        if let Some(ref rc) = self.reg_canon {
            if rc.root == root_v {
                return (rc.root_c0 != usize::MAX).then_some(rc.root_c0);
            }
        }
        if root_v >= self.root_to_trans.len() {
            return None;
        }
        let tid = self.root_to_trans[root_v];
        if tid == u16::MAX {
            return None;
        }
        let c0 = self.trans_tables[tid as usize].root_c0;
        if c0 != usize::MAX {
            Some(c0)
        } else {
            None
        }
    }

    /// Wave 18.1 `W18-R1` (`Cond W18-R1-2/6`, `#759`) + Wave 25B `G01a/b` (`OrbitA8Table` support):
    /// Zero-Node Orbit Cascade root check + pure `H_X` blocking BEFORE `s2.on_root_start` and `s6.on_root_start`.
    /// Returns `false` iff `r_k` is dead in `0` nodes!
    #[inline(always)]
    pub fn on_root_start(&self, code: &CsrCode, state: &mut SearchState, root_v: usize) -> bool {
        if !self.active {
            return true;
        }
        if let Some(ref rc) = self.reg_canon {
            if rc.root == root_v {
                if rc.cascade_dead {
                    return false;
                }
                for &q_u32 in &rc.cascade_blocks {
                    let q = q_u32 as usize;
                    if !state.is_forbidden(q) {
                        state.block_site(code, q);
                    }
                }
                state.a8_prev_m_off = 1;
                state.a8_prev_sel_len = 0;
                return true;
            }
        }
        if root_v < self.root_to_trans.len() {
            let tid = self.root_to_trans[root_v];
            if tid != u16::MAX {
                let tbl = &self.trans_tables[tid as usize];
                if tbl.cascade_dead {
                    return false;
                }
                for &q_u32 in &tbl.cascade_blocks {
                    let q = q_u32 as usize;
                    if !state.is_forbidden(q) {
                        state.block_site(code, q);
                    }
                }
                return true;
            }
        }
        if root_v < self.root_to_table.len() {
            let tid = self.root_to_table[root_v];
            if tid != u16::MAX {
                let tbl = &self.tables[tid as usize];
                if tbl.cascade_dead {
                    return false;
                }
                for &q_u32 in &tbl.cascade_blocks {
                    let q = q_u32 as usize;
                    if !state.is_forbidden(q) {
                        state.block_site(code, q);
                    }
                }
            }
        }
        true
    }

    /// Wave 25 `#05` (`out05 §4`) + Wave 25B `G01b` (`PureHx` forced-ones bound):
    /// Depth-2 sibling-conditioned pure-`H_X` affine cascade at `wt == 2`. Verifies every earlier
    /// `c_0` sibling is already forbidden before firing so soundness holds unconditionally!
    #[inline(always)]
    pub fn on_push_depth2(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        root_v: usize,
        v: usize,
        root_cutoff: usize,
    ) -> bool {
        if !self.active || root_v >= self.root_to_trans.len() {
            return true;
        }
        let tid = self.root_to_trans[root_v];
        if tid == u16::MAX {
            return true;
        }
        let tbl = &self.trans_tables[tid as usize];
        if tbl.depth2_c0_effects.is_empty() {
            return true;
        }
        let v16 = v as u16;
        let Some(idx) = tbl.depth2_c0_effects.iter().position(|&(q, _, _)| q == v16) else {
            return true;
        };
        // Unconditional runtime precondition guard: all earlier siblings MUST already be forbidden!
        for &(prev_q, _, _) in &tbl.depth2_c0_effects[..idx] {
            if !state.is_forbidden(prev_q as usize) {
                return true;
            }
        }
        let (_, min_wt_lb, ref zeroes) = tbl.depth2_c0_effects[idx];
        if (min_wt_lb as usize) > root_cutoff {
            return false;
        }
        for &u16_v in zeroes {
            let u = u16_v as usize;
            if !state.is_forbidden(u) {
                state.block_site(code, u);
                if code.single_word_checks {
                    for &packed in code.vc_packed(u) {
                        let row = (packed >> 6) as usize;
                        if state.unsatisfied(row) && state.avail_word(code, row) == 0 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Wave 9 `W9-A1` (`Cond W9-A1-2`) + Wave 19 `W19-R1` (`#838`/`#842`):
    /// Returns `Some((lo, q_max, front_q))` iff `state.a8_root_active` and the current `A8` prefix
    /// frontier `front_q = lo + m_off` (`1 <= m_off <= q_max`) is currently free.
    /// Extended to `TransverseRootTable` roots strictly when `self.r1_frontier_active` (`w19_r1_b2`)!
    #[inline(always)]
    pub fn active_frontier(&self, state: &SearchState) -> Option<(usize, usize, usize)> {
        if !self.active || !state.a8_root_active {
            return None;
        }
        let &root_u32 = state.selected_list.first()?;
        let r = root_u32 as usize;
        if let Some(ref rc) = self.reg_canon {
            if rc.root == r {
                let lo = rc.root;
                let q_max = rc.canon.q_max;
                let next = a8_next_off(
                    &state.free_mask,
                    state.selected.words(),
                    lo,
                    (state.a8_prev_m_off as usize).max(1),
                    q_max,
                );
                if next <= q_max && !state.selected.get(lo + next) {
                    return Some((lo, q_max, lo + next));
                }
                return None;
            }
        }
        if self.r1_frontier_active && r < self.root_to_trans.len() {
            let ttid = unsafe { *self.root_to_trans.get_unchecked(r) };
            if ttid != u16::MAX {
                let tbl = unsafe { self.trans_tables.get_unchecked(ttid as usize) };
                let lo = tbl.root;
                let q_max = if self.bb9_cap_frontier {
                    tbl.q_max.min(Q_WIN_R1)
                } else {
                    tbl.q_max
                };
                let mut m_off = (state.a8_prev_m_off as usize).max(1);
                while m_off <= q_max {
                    let q = lo + m_off;
                    if !state.is_forbidden(q) {
                        return Some((lo, q_max, q));
                    }
                    if state.selected.get(q) {
                        return None;
                    }
                    m_off += 1;
                }
                return None;
            }
        }
        if r >= self.root_to_table.len() {
            return None;
        }
        let tid = unsafe { *self.root_to_table.get_unchecked(r) };
        if tid == u16::MAX {
            return None;
        }
        let tbl = unsafe { self.tables.get_unchecked(tid as usize) };
        let lo = tbl.lo;
        let q_max = tbl.q_max;
        let mut m_off = (state.a8_prev_m_off as usize).max(1);
        while m_off <= q_max {
            let q = lo + m_off;
            if !state.is_forbidden(q) {
                return Some((lo, q_max, q));
            }
            if state.selected.get(q) {
                return None;
            }
            m_off += 1;
        }
        None
    }

    pub fn build(code: &CsrCode) -> Self {
        Self::build_with_r1_w19(code, false, false)
    }

    pub fn build_with_r1(code: &CsrCode, enable_r1: bool) -> Self {
        Self::build_with_r1_w19(code, enable_r1, false)
    }

    /// Wave 22 `W22-C2` (`Cond W22-C2-1..8`, `Cond W22-C2-ASTRA-1..7`):
    /// Pure-`H_X` GF(2) Gauss-Jordan RREF over `active_cols` with optional RHS column `rhs_col`
    /// (strictly using `code.hr(ci)`, NEVER `code.stabilizers`!).
    /// Retained as test reference against incremental `PureHx::fix`.
    #[cfg(test)]
    fn rref_bitset_elim(
        code: &CsrCode,
        active_cols: &[usize],
        rhs_col: Option<usize>,
    ) -> (bool, Vec<usize>) {
        rref_bitset_elim_rows(
            code.n,
            code.m,
            (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
            active_cols,
            rhs_col,
        )
    }

    /// Wave 18.1 `W18-R1` + Wave 19 `W19-R1`/`W19-A1`/`W19-CPU-R1`:
    /// Builds `TransverseRootTable` when `enable_r1 == true` (`100%` W8..W18.2 parity when `w19_r1_b2 == false`).
    pub fn build_with_r1_w19(code: &CsrCode, enable_r1: bool, w19_r1_b2: bool) -> Self {
        Self::build_with_r1_w22(code, enable_r1, w19_r1_b2, false)
    }

    /// Wave 22 `W22-C2` (`SymSchur` `W22-C2a/b` + `RootC0`):
    /// 100% legacy-identical when `w22_a8_sym == false`.
    pub fn build_with_r1_w22(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25(code, enable_r1, w19_r1_b2, w22_a8_sym, false)
    }

    /// Wave 25 `#05` (`out05 §4`): adds depth-2 sibling-conditioned pure-`H_X` affine cascades
    /// on `root_c0` when `enable_w25_d2_affine == true` (`100%` W22 parity when `false`).
    pub fn build_with_r1_w22_w25(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25_w25b(
            code,
            enable_r1,
            w19_r1_b2,
            w22_a8_sym,
            enable_w25_d2_affine,
            false,
        )
    }

    /// Wave 25B `G01a/b`: adds `PureHx` forced-ones & dead-`O_1` collapse for `B = 1..3` +
    /// `OrbitA8Table` roots + `|Stab| >= 2` 1-orbit (`100%` W25 parity when `w25b_a8_b2 == false`).
    pub fn build_with_r1_w22_w25_w25b(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
        w25b_a8_b2: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25_w25b_w27(
            code,
            enable_r1,
            w19_r1_b2,
            w22_a8_sym,
            enable_w25_d2_affine,
            w25b_a8_b2,
            false,
        )
    }

    /// Wave 27 `W27-Z` (`out_w27z §1`): unifies `W22-C2` & `PureHx` `n, m` limit `4096 -> 5632`
    /// strictly when `w27_p1_wide == true` (`100.000%` W25 bit-exact when `false`).
    pub fn build_with_r1_w22_w25_w25b_w27(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
        w25b_a8_b2: bool,
        w27_p1_wide: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25_w25b_w27_w29(
            code,
            enable_r1,
            w19_r1_b2,
            w22_a8_sym,
            enable_w25_d2_affine,
            w25b_a8_b2,
            w27_p1_wide,
            false,
        )
    }

    /// Addendum 18h `Wave BB-1` (`+bbc`, `Theorem BB-Canon.1`):
    /// Builds zero-trust `RegularBlockCanon` on regular single-`V_2`-orbit codes (`anchor > 0`)
    /// strictly when `w29_bb_canon == true` (`100.000%` W27 bit-exact when `false`).
    pub fn build_with_r1_w22_w25_w25b_w27_w29(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
        w25b_a8_b2: bool,
        w27_p1_wide: bool,
        w29_bb_canon: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25_w25b_w27_w29_anchor(
            code,
            enable_r1,
            w19_r1_b2,
            w22_a8_sym,
            enable_w25_d2_affine,
            w25b_a8_b2,
            w27_p1_wide,
            w29_bb_canon,
            false,
        )
    }

    /// Addendum 18h `Wave BB-2` (`+bbc2`, `Theorem BB-AnchorCoset.1`):
    /// Unlocks `PureHx` on certified anchor subproblems when `anchor_ok == true`
    /// (`100.000%` W29-BB1 bit-exact when `false`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_r1_w22_w25_w25b_w27_w29_anchor(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
        w25b_a8_b2: bool,
        w27_p1_wide: bool,
        w29_bb_canon: bool,
        anchor_ok: bool,
    ) -> Self {
        Self::build_with_r1_w22_w25_w25b_w27_w29_anchor_bb9(
            code,
            enable_r1,
            w19_r1_b2,
            w22_a8_sym,
            enable_w25_d2_affine,
            w25b_a8_b2,
            w27_p1_wide,
            w29_bb_canon,
            anchor_ok,
            false,
        )
    }

    /// Wave 29 BB-Track #9 (`+bb620a8`): lifts `TransverseRootTable` `q_max = n - 1 - r_k`
    /// under `bb9_full_horizon_ok` (`100.000%` W29-BB2 bit-exact when `w29_bb_full_trans_a8 == false`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_r1_w22_w25_w25b_w27_w29_anchor_bb9(
        code: &CsrCode,
        enable_r1: bool,
        w19_r1_b2: bool,
        w22_a8_sym: bool,
        enable_w25_d2_affine: bool,
        w25b_a8_b2: bool,
        w27_p1_wide: bool,
        w29_bb_canon: bool,
        anchor_ok: bool,
        w29_bb_full_trans_a8: bool,
    ) -> Self {
        let max_nm = if w27_p1_wide { 5632 } else { 4096 };
        let n = code.n;
        let anchor = code.anchor_site;
        let act_gens = filter_anchor_preserving(&code.generators, anchor);
        if act_gens.is_empty() || anchor >= n {
            return Self::disabled();
        }

        let orbits_info = match SymmetryOrbits::compute(n, &act_gens, 1) {
            Ok(o) => o,
            Err(_) => return Self::disabled(),
        };

        let mut orbit_sites: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for q in anchor..n {
            orbit_sites.entry(orbits_info.site_rep[q]).or_default().push(q);
        }

        if enable_r1
            && w29_bb_canon
            && !(w19_r1_b2 && code.max_row >= 8)
            && anchor > 0
            && n <= u16::MAX as usize
            && orbit_sites.len() == 1
        {
            let m_v2 = n - anchor;
            let only_orb = orbit_sites.values().next().unwrap();
            if only_orb.len() == m_v2
                && only_orb[0] == anchor
                && m_v2 >= MIN_ORBIT_LEN
                && m_v2 <= 4096
            {
                if let Some(steps_v2) = bbc_restrict(n, anchor, m_v2, &act_gens) {
                    if let Some(canon) = RegularBlockCanon::build(m_v2, &steps_v2) {
                        let root = anchor;
                        let root_c0 = code
                            .vc(root)
                            .iter()
                            .map(|&c_u32| c_u32 as usize)
                            .filter(|&ci| {
                                code.hr(ci)
                                    .iter()
                                    .filter(|&&q| (q as usize) >= anchor)
                                    .count()
                                    >= 2
                            })
                            .min_by_key(|&ci| {
                                let anch_cnt = code
                                    .hr(ci)
                                    .iter()
                                    .filter(|&&q| (q as usize) >= anchor)
                                    .count();
                                (anch_cnt, code.hr(ci).len(), ci)
                            })
                            .unwrap_or(usize::MAX);
                        let mut cascade_dead = false;
                        let mut root_min_wt = 0u16;
                        let mut cascade_blocks = Vec::new();
                        if w25b_a8_b2
                            && (!code.is_anchor_subproblem || anchor_ok)
                            && n <= max_nm
                            && code.m <= max_nm
                        {
                            let in_fk = vec![false; n];
                            let phx = PureHx::build(
                                &in_fk,
                                (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
                            );
                            let mut zbits = vec![0u64; phx.d];
                            match phx.one_facts(root, &mut zbits) {
                                None => {
                                    cascade_dead = true;
                                    root_min_wt = u16::MAX;
                                }
                                Some(ones) => {
                                    root_min_wt = ones;
                                    for q in 0..n {
                                        if q != root
                                            && ((zbits[q >> 6] >> (q & 63)) & 1) != 0
                                        {
                                            cascade_blocks.push(q as u32);
                                        }
                                    }
                                }
                            }
                        }
                        return Self {
                            tables: Vec::new(),
                            root_to_table: Vec::new(),
                            trans_tables: Vec::new(),
                            root_to_trans: Vec::new(),
                            reg_canon: Some(RegCanonRoot {
                                root,
                                root_c0,
                                cascade_dead,
                                root_min_wt,
                                cascade_blocks,
                                canon,
                            }),
                            r1_frontier_active: true,
                            bb9_cap_frontier: false,
                            active: true,
                        };
                    }
                }
            }
        }

        if enable_r1 && n <= u16::MAX as usize {
            let orbits: Vec<Vec<usize>> = orbit_sites.values().cloned().collect();
            let num_orbits = orbits.len();
            let mut orb_of = vec![usize::MAX; n];
            let mut any_non_contiguous = false;
            let mut all_orbits_have_intra = true;
            for (oid, sites) in orbits.iter().enumerate() {
                let lo = sites[0];
                let hi = lo + sites.len();
                if !(sites.len() == hi - lo
                    && sites.iter().enumerate().all(|(i, &q)| q == lo + i))
                {
                    any_non_contiguous = true;
                }
                for &q in sites {
                    orb_of[q] = oid;
                }
            }
            for (oid, sites) in orbits.iter().enumerate() {
                if sites.len() < MIN_ORBIT_LEN {
                    continue;
                }
                let r0 = sites[0];
                let has_intra = code.vc(r0).iter().any(|&c_u32| {
                    code.hr(c_u32 as usize)
                        .iter()
                        .any(|&s_u32| {
                            let s = s_u32 as usize;
                            s != r0 && s >= anchor && orb_of[s] == oid
                        })
                });
                if !has_intra {
                    all_orbits_have_intra = false;
                    break;
                }
            }
            let inv_group = generate_block_inv_group(n, anchor, &act_gens);
            let mut max_stab_size = 1usize;
            if !inv_group.is_empty() {
                for sites in &orbits {
                    let r0 = sites[0];
                    let stab = inv_group.iter().filter(|g| g[r0] as usize == r0).count();
                    if stab > max_stab_size {
                        max_stab_size = stab;
                    }
                }
            }
            let r1_w8 = w19_r1_b2 && code.max_row >= 8;
            let full_horizon = bb9_full_horizon_ok(
                w29_bb_full_trans_a8,
                r1_w8,
                num_orbits,
                max_stab_size,
                inv_group.len(),
                n,
            );
            let min_orbs = if r1_w8 { 2usize } else { 4usize };
            let q_win = if r1_w8 { Q_WIN_R1 } else { Q_WIN_W181 };
            let use_w22_c2 = w22_a8_sym
                && anchor == 0
                && !code.is_anchor_subproblem
                && num_orbits >= 4
                && code.n <= max_nm
                && code.m <= max_nm;
            let use_pure_hx = w25b_a8_b2
                && (!code.is_anchor_subproblem || anchor_ok)
                && code.n <= max_nm
                && code.m <= max_nm;
            let min_stab_for_trans = if w25b_a8_b2 && num_orbits == 1 && anchor == 0 {
                2usize
            } else {
                3usize
            };
            if inv_group.len() > 1
                && (any_non_contiguous
                    || code.is_anchor_subproblem
                    || num_orbits >= min_orbs
                    || max_stab_size >= min_stab_for_trans
                    || !all_orbits_have_intra
                    || full_horizon)
            {
                let mut trans_tables = Vec::with_capacity(num_orbits);
                let mut root_to_trans = vec![u16::MAX; n];
                let num_build_orbits = if code.is_anchor_subproblem { 1 } else { num_orbits };
                // `#825/#828` zero-drift incremental `PureHx` + reusable bucket scratch:
                // Since `in_fk` grows monotonically across `k = 0..num_build_orbits`, a single
                // `PureHx::build` + incremental `fix(q, 0)` replaces up to `3 * num_build_orbits`
                // full `m x n` RREFs (collapsing `960-8-23` `A8` startup `4.4s -> ~12 ms`!).
                let mut in_fk = vec![false; n];
                let mut inc_phx = (use_w22_c2 || use_pure_hx).then(|| {
                    PureHx::build(
                        &in_fk,
                        (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
                    )
                });
                let mut zbits = vec![0u64; inc_phx.as_ref().map_or(0, |p| p.d)];
                let mut raw_forb: Vec<Vec<(u16, u16)>> = vec![Vec::new(); n];
                let mut pc_buckets: Vec<Vec<Vec<u16>>> = vec![Vec::new(); n];
                let mut dedup_buf: Vec<(u16, u16)> = Vec::new();
                let mut pc_row_buf: Vec<u16> = Vec::new();
                for k in 0..num_build_orbits {
                    let r_k = orbits[k][0];
                    // Cond W18-R1-2 / W18-R1-6: Seed Zero-Node Orbit Cascade STRICTLY with
                    // pure G-invariant `F_k = union_{b < k, O_b ⊆ [anchor, n)} O_b`!
                    let mut fk_grew = k == 0;
                    if k > 0 {
                        for &q in &orbits[k - 1] {
                            if !in_fk[q] {
                                in_fk[q] = true;
                                fk_grew = true;
                                if let Some(ref mut phx) = inc_phx {
                                    let _ = phx.fix(q, 0);
                                }
                            }
                        }
                    }
                    if fk_grew {
                        loop {
                            let mut changed = false;
                            for ci in 0..code.m {
                                let mut rem_cnt = 0usize;
                                let mut last_q = 0usize;
                                for &q_u32 in code.hr(ci) {
                                    let q = q_u32 as usize;
                                    if !in_fk[q] {
                                        rem_cnt += 1;
                                        last_q = q;
                                        if rem_cnt > 1 {
                                            break;
                                        }
                                    }
                                }
                                if rem_cnt == 1 && last_q >= anchor {
                                    let oid = orb_of[last_q];
                                    if oid < num_orbits {
                                        for &oq in &orbits[oid] {
                                            if !in_fk[oq] {
                                                in_fk[oq] = true;
                                                changed = true;
                                                if let Some(ref mut phx) = inc_phx {
                                                    let _ = phx.fix(oq, 0);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !changed {
                                break;
                            }
                        }

                        // Wave 22 `W22-C2a` (`Cond W22-C2-2`, `Cond W22-C2-ASTRA-4`):
                        // homogeneous pure-`H_X` GF(2) RREF fixpoint lifting forced zeros to full orbits
                        // while keeping `in_fk` strictly `G`-invariant (via incremental `inc_phx`).
                        if use_w22_c2 {
                            let phx = inc_phx.as_mut().expect("inc_phx active for W22-C2a");
                            loop {
                                let mut changed = false;
                                for u in 0..n {
                                    if !in_fk[u] && phx.key(u).iter().all(|&v| v == 0) {
                                        let oid = orb_of[u];
                                        if oid < num_orbits {
                                            for &oq in &orbits[oid] {
                                                if !in_fk[oq] {
                                                    in_fk[oq] = true;
                                                    let _ = phx.fix(oq, 0);
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !changed {
                                    break;
                                }
                            }
                        }
                    }

                    let q_max = if full_horizon {
                        n - 1 - r_k
                    } else {
                        (n - 1 - r_k).min(q_win)
                    };
                    let root_c0 = if use_w22_c2 {
                        code.vc(r_k)
                            .iter()
                            .map(|&c_u32| c_u32 as usize)
                            .filter(|&ci| {
                                code.hr(ci)
                                    .iter()
                                    .filter(|&&q| !in_fk[q as usize])
                                    .count()
                                    >= 2
                            })
                            .min_by_key(|&ci| {
                                let live_len = code
                                    .hr(ci)
                                    .iter()
                                    .filter(|&&q| !in_fk[q as usize])
                                    .count();
                                let intra_orb_cnt = code
                                    .hr(ci)
                                    .iter()
                                    .filter(|&&q| {
                                        let qu = q as usize;
                                        !in_fk[qu] && qu != r_k && orb_of[qu] == k
                                    })
                                    .count();
                                (live_len, usize::MAX - intra_orb_cnt, ci)
                            })
                            .unwrap_or(usize::MAX)
                    } else {
                        code.vc(r_k)
                            .iter()
                            .map(|&c_u32| c_u32 as usize)
                            .filter(|&ci| {
                                code.hr(ci)
                                    .iter()
                                    .filter(|&&q| (q as usize) >= anchor)
                                    .count()
                                    >= 2
                            })
                            .min_by_key(|&ci| {
                                let anch_cnt = code
                                    .hr(ci)
                                    .iter()
                                    .filter(|&&q| (q as usize) >= anchor)
                                    .count();
                                (anch_cnt, code.hr(ci).len(), ci)
                            })
                            .unwrap_or(usize::MAX)
                    };
                    if in_fk[r_k] {
                        let tid = trans_tables.len() as u16;
                        root_to_trans[r_k] = tid;
                        trans_tables.push(TransverseRootTable {
                            root: r_k,
                            q_max,
                            root_c0,
                            cascade_dead: true,
                            root_min_wt: u16::MAX,
                            cascade_blocks: Vec::new(),
                            depth2_c0_effects: Vec::new(),
                            forb_off: Vec::new(),
                            forb_entries: Vec::new(),
                            phase_c_stride: 0,
                            has_any_fixed_point_in_win: false,
                            phase_c_off: Vec::new(),
                            phase_c_flat: Vec::new(),
                        });
                        continue;
                    }

                    // Exact inhomogeneous `x_{r_k} = 1` consistency + forced zeros/ones via `inc_phx`
                    // (runs BEFORE `raw_forb`/`pc_buckets` so dead roots exit in `O(n*d)`!).
                    let phx_ones = if let Some(ref phx) = inc_phx {
                        match phx.one_facts(r_k, &mut zbits) {
                            None => {
                                let tid = trans_tables.len() as u16;
                                root_to_trans[r_k] = tid;
                                trans_tables.push(TransverseRootTable {
                                    root: r_k,
                                    q_max,
                                    root_c0,
                                    cascade_dead: true,
                                    root_min_wt: u16::MAX,
                                    cascade_blocks: Vec::new(),
                                    depth2_c0_effects: Vec::new(),
                                    forb_off: Vec::new(),
                                    forb_entries: Vec::new(),
                                    phase_c_stride: 0,
                                    has_any_fixed_point_in_win: false,
                                    phase_c_off: Vec::new(),
                                    phase_c_flat: Vec::new(),
                                });
                                continue;
                            }
                            Some(ones) => Some(ones),
                        }
                    } else {
                        None
                    };

                    let mut cascade_blocks: Vec<u32> = ((r_k + 1)..n)
                        .filter(|&q| in_fk[q])
                        .map(|q| q as u32)
                        .collect();

                    let phase_c_stride = if r1_w8 && inv_group.len() > 512 {
                        q_max.min(32)
                    } else {
                        q_max
                    };
                    pc_row_buf.resize(phase_c_stride, 0);
                    for inv_g in &inv_group {
                        let w = inv_g[r_k] as usize;
                        if w < anchor || in_fk[w] || (full_horizon && w == r_k) {
                            continue;
                        }
                        let mut is_id_win = w == r_k;
                        for d in 1..=q_max {
                            let p = r_k + d;
                            let u = inv_g[p] as usize;
                            if d <= phase_c_stride {
                                pc_row_buf[d - 1] = u as u16;
                                if u != p {
                                    is_id_win = false;
                                }
                            }
                            if u >= anchor && u != w && !in_fk[u] {
                                raw_forb[w].push((u as u16, d as u16));
                                raw_forb[u].push((w as u16, d as u16));
                            }
                        }
                        if !is_id_win && phase_c_stride > 0 {
                            pc_buckets[w].push(pc_row_buf.clone());
                        }
                    }

                    let mut forb_off = Vec::with_capacity(n + 1);
                    let mut forb_entries = Vec::new();
                    for bkt in &mut raw_forb {
                        forb_off.push(forb_entries.len() as u32);
                        if bkt.len() == 1 {
                            let (tgt, d) = bkt[0];
                            forb_entries.push(((d as u32) << 16) | (tgt as u32));
                            bkt.clear();
                        } else if bkt.len() > 1 {
                            bkt.sort_unstable();
                            dedup_buf.clear();
                            for &(tgt, d) in bkt.iter() {
                                if let Some(last) = dedup_buf.last() {
                                    if last.1 == tgt {
                                        continue;
                                    }
                                }
                                dedup_buf.push((d, tgt));
                            }
                            dedup_buf.sort_unstable();
                            for &(d, tgt) in &dedup_buf {
                                forb_entries.push(((d as u32) << 16) | (tgt as u32));
                            }
                            bkt.clear();
                        }
                    }
                    forb_off.push(forb_entries.len() as u32);

                    let mut phase_c_off = Vec::with_capacity(n + 1);
                    let mut phase_c_flat = Vec::new();
                    let mut has_any_fixed_point_in_win = false;
                    for rows in &mut pc_buckets {
                        phase_c_off.push((phase_c_flat.len() / phase_c_stride.max(1)) as u32);
                        if rows.len() > 1 {
                            rows.sort_unstable();
                            rows.dedup();
                        }
                        for row in rows.drain(..) {
                            if !has_any_fixed_point_in_win {
                                for (d_idx, &u16_v) in row.iter().enumerate() {
                                    if (u16_v as usize) == r_k + 1 + d_idx {
                                        has_any_fixed_point_in_win = true;
                                        break;
                                    }
                                }
                            }
                            phase_c_flat.extend_from_slice(&row);
                        }
                    }
                    phase_c_off.push((phase_c_flat.len() / phase_c_stride.max(1)) as u32);

                    // Wave 22 `W22-C2b` (`Cond W22-C2-3, 7`, `Cond W22-C2-ASTRA-5`) +
                    // Wave 25B `G01a/b` (`PureHx` root forced-ones + dead-`O_1` + depth-2 `siblings`!):
                    let mut root_min_wt: u16 = 0;
                    let mut depth2_c0_effects: Vec<(u16, u16, Vec<u16>)> = Vec::new();
                    if use_w22_c2 && !use_pure_hx {
                        let mut added_f0 = false;
                        for q in (r_k + 1)..n {
                            if !in_fk[q] && ((zbits[q >> 6] >> (q & 63)) & 1) != 0 {
                                cascade_blocks.push(q as u32);
                                added_f0 = true;
                            }
                        }
                        if added_f0 {
                            cascade_blocks.sort_unstable();
                            cascade_blocks.dedup();
                        }
                        // Wave 25 `#05` (`out05 §4`): depth-2 sibling-conditioned affine cascade on `root_c0`!
                        if enable_w25_d2_affine
                            && root_c0 != usize::MAX
                            && code.anchor_site == 0
                            && code.max_row >= 8
                            && n <= (u16::MAX as usize)
                        {
                            let active_cols: Vec<usize> =
                                (0..n).filter(|&q| !in_fk[q] && q != r_k).collect();
                            if let Some(mut forms) =
                                build_affine_forms_from_hx(code, &active_cols, r_k)
                            {
                                let mut c0_live: Vec<usize> = code
                                    .hr(root_c0)
                                    .iter()
                                    .map(|&q| q as usize)
                                    .filter(|&q| {
                                        q > r_k
                                            && !in_fk[q]
                                            && cascade_blocks
                                                .binary_search(&(q as u32))
                                                .is_err()
                                    })
                                    .collect();
                                c0_live.sort_unstable_by_key(|&q| q.wrapping_sub(r_k));
                                let mut prefix_dead = false;
                                let mut any_effect = false;
                                for &q in &c0_live {
                                    if prefix_dead {
                                        depth2_c0_effects.push((q as u16, u16::MAX, Vec::new()));
                                        any_effect = true;
                                        continue;
                                    }
                                    match pair_effect(&forms, q as u16) {
                                        PairEffect::Dead => {
                                            depth2_c0_effects.push((
                                                q as u16,
                                                u16::MAX,
                                                Vec::new(),
                                            ));
                                            any_effect = true;
                                        }
                                        PairEffect::Zeroes(zs) => {
                                            let filtered: Vec<u16> = zs
                                                .into_iter()
                                                .filter(|&u16_v| {
                                                    let u = u16_v as usize;
                                                    u > r_k
                                                        && u != q
                                                        && !in_fk[u]
                                                        && cascade_blocks
                                                            .binary_search(&(u as u32))
                                                            .is_err()
                                                })
                                                .collect();
                                            if !filtered.is_empty() {
                                                any_effect = true;
                                            }
                                            depth2_c0_effects.push((q as u16, 0, filtered));
                                        }
                                    }
                                    if !condition_zero(&mut forms, q as u16) {
                                        prefix_dead = true;
                                    }
                                }
                                if !any_effect {
                                    depth2_c0_effects.clear();
                                }
                            }
                        }
                    }

                    // Wave 25B `G01a/b` (`PureHx`): root forced-ones + forced-zeros + depth-2 `siblings`
                    // across ALL `num_orbits >= 1` (including `B = 1..3` AND `anchor > 0`!)
                    if use_pure_hx {
                        root_min_wt = phx_ones.unwrap_or(0);
                        let mut added_f0 = false;
                        for q in 0..n {
                            if q != r_k
                                && !in_fk[q]
                                && ((zbits[q >> 6] >> (q & 63)) & 1) != 0
                            {
                                cascade_blocks.push(q as u32);
                                added_f0 = true;
                            }
                        }
                        if added_f0 {
                            cascade_blocks.sort_unstable();
                            cascade_blocks.dedup();
                        }
                        if root_c0 != usize::MAX
                            && code.anchor_site == 0
                            && code.max_row >= 8
                            && n <= (u16::MAX as usize)
                        {
                            let mut phx = inc_phx.as_ref().expect("inc_phx active for PureHx").clone();
                            if phx.fix(r_k, 1) {
                                let mut c0_live: Vec<usize> = code
                                    .hr(root_c0)
                                    .iter()
                                    .map(|&q| q as usize)
                                    .filter(|&q| {
                                        q > r_k
                                            && !in_fk[q]
                                            && cascade_blocks.binary_search(&(q as u32)).is_err()
                                    })
                                    .collect();
                                c0_live.sort_unstable_by_key(|&q| q.wrapping_sub(r_k));
                                let (sib_z, sib_lb) = phx.siblings(&c0_live);
                                let mut any_effect = false;
                                for (j, &q) in c0_live.iter().enumerate() {
                                    let lb = sib_lb[j];
                                    if lb == u16::MAX {
                                        depth2_c0_effects.push((q as u16, u16::MAX, Vec::new()));
                                        any_effect = true;
                                        continue;
                                    }
                                    let mask = &sib_z[j * phx.d..(j + 1) * phx.d];
                                    let mut filtered = Vec::new();
                                    for u in (r_k + 1)..n {
                                        if u != q
                                            && !in_fk[u]
                                            && ((mask[u >> 6] >> (u & 63)) & 1) != 0
                                            && cascade_blocks.binary_search(&(u as u32)).is_err()
                                        {
                                            filtered.push(u as u16);
                                        }
                                    }
                                    if lb > root_min_wt || !filtered.is_empty() {
                                        any_effect = true;
                                    }
                                    depth2_c0_effects.push((q as u16, lb, filtered));
                                }
                                if !any_effect {
                                    depth2_c0_effects.clear();
                                }
                            }
                        }
                    }

                    let tid = trans_tables.len() as u16;
                    root_to_trans[r_k] = tid;
                    trans_tables.push(TransverseRootTable {
                        root: r_k,
                        q_max,
                        root_c0,
                        cascade_dead: false,
                        root_min_wt,
                        cascade_blocks,
                        depth2_c0_effects,
                        forb_off,
                        forb_entries,
                        phase_c_stride,
                        has_any_fixed_point_in_win,
                        phase_c_off,
                        phase_c_flat,
                    });
                }
                if !trans_tables.is_empty() {
                    return Self {
                        tables: Vec::new(),
                        root_to_table: Vec::new(),
                        trans_tables,
                        root_to_trans,
                        reg_canon: None,
                        r1_frontier_active: r1_w8,
                        bb9_cap_frontier: full_horizon,
                        active: true,
                    };
                }
            }
        }

        // Identify active contiguous orbits with `|O_k| >= MIN_ORBIT_LEN`.
        let mut active_orbits: Vec<(usize, usize)> = Vec::new();
        for (rep, sites) in &orbit_sites {
            let len = sites.len();
            if len < MIN_ORBIT_LEN {
                continue;
            }
            let lo = *rep;
            let hi = lo + len;
            // Strict contiguity check: O_k MUST equal `[lo, hi)` (Cond A8-2)!
            let contiguous = sites.len() == hi - lo
                && sites.iter().enumerate().all(|(i, &q)| q == lo + i);
            if !contiguous {
                continue;
            }
            // Check that at least one check incident to `lo` has another site in `[lo, hi)`.
            let has_intra_neighbor = code.vc(lo).iter().any(|&c_u32| {
                code.hr(c_u32 as usize)
                    .iter()
                    .any(|&s| (s as usize) > lo && (s as usize) < hi)
            });
            if has_intra_neighbor {
                active_orbits.push((lo, hi));
            }
        }

        if active_orbits.is_empty() {
            return Self::disabled();
        }

        let mut tables = Vec::with_capacity(active_orbits.len());
        let mut root_to_table = vec![u16::MAX; n];

        for (lo, hi) in active_orbits {
            let len = hi - lo;
            let inv_group = generate_orbit_inv_subset(lo, len, &act_gens);
            if inv_group.len() <= 1 {
                continue;
            }
            let q_max = (len - 1).min(Q_MAX);
            let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); len * q_max];

            for inv_g in &inv_group {
                let a1_off = inv_g[0] as usize;
                let a1 = (lo + a1_off) as u32;
                for q_off in 1..=q_max {
                    let b1_off = inv_g[q_off] as usize;
                    if b1_off == a1_off {
                        continue;
                    }
                    let b1 = (lo + b1_off) as u32;
                    buckets[a1_off * q_max + (q_off - 1)].push(b1);
                    buckets[b1_off * q_max + (q_off - 1)].push(a1);
                }
            }

            let mut off = Vec::with_capacity(len * q_max + 1);
            let mut forb_sites = Vec::new();
            for mut bkt in buckets {
                off.push(forb_sites.len() as u32);
                bkt.sort_unstable();
                bkt.dedup();
                forb_sites.extend_from_slice(&bkt);
            }
            off.push(forb_sites.len() as u32);

            let mut orb_cascade_dead = false;
            let mut orb_root_min_wt = 0u16;
            let mut orb_cascade_blocks = Vec::new();
            if w25b_a8_b2
                && (!code.is_anchor_subproblem || anchor_ok)
                && (lo > anchor || (anchor_ok && lo == anchor))
                && n <= max_nm
                && code.m <= max_nm
            {
                let mut in_fk = vec![false; n];
                for q in anchor..lo {
                    in_fk[q] = true;
                }
                let phx = PureHx::build(
                    &in_fk,
                    (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
                );
                let mut zbits = vec![0u64; phx.d];
                match phx.one_facts(lo, &mut zbits) {
                    None => {
                        orb_cascade_dead = true;
                        orb_root_min_wt = u16::MAX;
                    }
                    Some(ones) => {
                        orb_root_min_wt = ones;
                        for q in 0..n {
                            if q != lo && !in_fk[q] && ((zbits[q >> 6] >> (q & 63)) & 1) != 0 {
                                orb_cascade_blocks.push(q as u32);
                            }
                        }
                    }
                }
            }

            let tid = tables.len() as u16;
            root_to_table[lo] = tid;
            tables.push(OrbitA8Table {
                lo,
                hi,
                q_max,
                cascade_dead: orb_cascade_dead,
                root_min_wt: orb_root_min_wt,
                cascade_blocks: orb_cascade_blocks,
                off,
                forb_sites,
            });
        }

        if tables.is_empty() {
            return Self::disabled();
        }

        Self {
            tables,
            root_to_table,
            trans_tables: Vec::new(),
            root_to_trans: Vec::new(),
            reg_canon: None,
            r1_frontier_active: false,
            bb9_cap_frontier: false,
            active: true,
        }
    }
}

/// Wave 25B `G09-2`: 64-bit word-at-a-time scan for first site `q in [r+off, r+top]` that is
/// free or selected (`!is_forbidden(q) || selected(q)`). Returns `top + 1` if all blocked-to-0.
#[inline(always)]
fn a8_next_off(free: &[u64], selected: &[u64], r: usize, off: usize, top: usize) -> usize {
    if off > top {
        return off;
    }
    let lo = r + off;
    let last = (r + top) >> 6;
    let mut wi = lo >> 6;
    let mut mask = u64::MAX << (lo & 63);
    loop {
        let x =
            (unsafe { *free.get_unchecked(wi) } | unsafe { *selected.get_unchecked(wi) }) & mask;
        if x != 0 {
            let q = (wi << 6) + (x.trailing_zeros() as usize);
            return (q - r).min(top + 1);
        }
        if wi == last {
            return top + 1;
        }
        wi += 1;
        mask = u64::MAX;
    }
}

impl SearchProtocol for A8Protocol {
    const HOOK_PRE_BOUND: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "A8"
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        if !self.active {
            return PruneDecision::Continue;
        }
        let Some(&root_u32) = state.selected_list.first() else {
            return PruneDecision::Continue;
        };
        let r = root_u32 as usize;

        // Addendum 18h `Wave BB-1` (`+bbc`, `Theorem BB-Canon.1`): zero-trust regular-block
        // full-`V_2` canonicalizer (`Phase A + B + C`, full `u16` cursor without `255` clamping).
        if let Some(ref rc) = self.reg_canon {
            if rc.root == r {
                if rc.cascade_dead || (rc.root_min_wt as usize) > (*wt + *budget) {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                let previous = (state.a8_prev_m_off, state.a8_prev_sel_len);
                let progress = rc.canon.close(&mut BbcLive { code, state }, r, previous);
                let Some((prefix, count)) = progress else {
                    return PruneDecision::Prune(PruneReason::Custom);
                };
                state.a8_prev_m_off = prefix;
                state.a8_prev_sel_len = count;
                return PruneDecision::Continue;
            }
        }

        // Wave 18.1 `W18-R1` (`Cond W18-R1-3/4` + `#764` Detail 2 Phase C):
        if r < self.root_to_trans.len() {
            let ttid = unsafe { *self.root_to_trans.get_unchecked(r) };
            if ttid != u16::MAX {
                let tbl = unsafe { self.trans_tables.get_unchecked(ttid as usize) };
                if tbl.cascade_dead || (tbl.root_min_wt as usize) > (*wt + *budget) {
                    return PruneDecision::Prune(PruneReason::Custom);
                }
                let r_k = tbl.root;
                let q_max = tbl.q_max;
                if q_max == 0 {
                    return PruneDecision::Continue;
                }
                let sel_len = state.selected_list.len();
                let prev_m_off = (state.a8_prev_m_off as usize).max(1).min(q_max + 1);
                let prev_sel_len = (state.a8_prev_sel_len as usize).min(sel_len);

                // Strict settled-zero prefix `m_off` (`Cond W18-R1-3` + Wave 25B `G09-2` 64-bit scan).
                let mut m_off = a8_next_off(
                    &state.free_mask,
                    state.selected.words(),
                    r_k,
                    prev_m_off,
                    q_max,
                );

                // Phase A/B (`M_1 + M_2` unified `u32`-packed CSR, sorted by ascending `d`).
                if m_off > 1 && (m_off != prev_m_off || sel_len != prev_sel_len) {
                    if prev_m_off > 1 && prev_sel_len < sel_len {
                        let lim = (prev_m_off - 1) as u32;
                        for i in prev_sel_len..sel_len {
                            let a = unsafe { *state.selected_list.get_unchecked(i) } as usize;
                            let s = unsafe { *tbl.forb_off.get_unchecked(a) } as usize;
                            let e = unsafe { *tbl.forb_off.get_unchecked(a + 1) } as usize;
                            for idx in s..e {
                                let ent = unsafe { *tbl.forb_entries.get_unchecked(idx) };
                                if (ent >> 16) > lim {
                                    break;
                                }
                                let b = (ent & 0xFFFF) as usize;
                                if state.selected.get(b) {
                                    return PruneDecision::Prune(PruneReason::Custom);
                                }
                                if !state.is_forbidden(b) {
                                    state.block_site(code, b);
                                }
                            }
                        }
                        m_off = a8_next_off(
                            &state.free_mask,
                            state.selected.words(),
                            r_k,
                            m_off,
                            q_max,
                        );
                    }

                    let mut done_off = prev_m_off;
                    if done_off < m_off {
                        if sel_len <= 10 {
                            // Wave 25B `G09-2`: local `cursor[10]` avoids re-scanning `d < lo_d` across bands!
                            let mut cursor = [0usize; 10];
                            for i in 0..sel_len {
                                let a = unsafe { *state.selected_list.get_unchecked(i) } as usize;
                                cursor[i] = unsafe { *tbl.forb_off.get_unchecked(a) } as usize;
                            }
                            while done_off < m_off {
                                let lim = (m_off - 1) as u32;
                                let lo_d = done_off as u32;
                                for i in 0..sel_len {
                                    let a =
                                        unsafe { *state.selected_list.get_unchecked(i) } as usize;
                                    let e =
                                        unsafe { *tbl.forb_off.get_unchecked(a + 1) } as usize;
                                    let mut p = cursor[i];
                                    while p < e {
                                        let ent = unsafe { *tbl.forb_entries.get_unchecked(p) };
                                        let d = ent >> 16;
                                        if d > lim {
                                            break;
                                        }
                                        p += 1;
                                        if d < lo_d {
                                            continue;
                                        }
                                        let b = (ent & 0xFFFF) as usize;
                                        if state.selected.get(b) {
                                            return PruneDecision::Prune(PruneReason::Custom);
                                        }
                                        if !state.is_forbidden(b) {
                                            state.block_site(code, b);
                                        }
                                    }
                                    cursor[i] = p;
                                }
                                done_off = m_off;
                                m_off = a8_next_off(
                                    &state.free_mask,
                                    state.selected.words(),
                                    r_k,
                                    m_off,
                                    q_max,
                                );
                            }
                        } else {
                            while done_off < m_off {
                                let lim = (m_off - 1) as u32;
                                let lo_d = done_off as u32;
                                for i in 0..sel_len {
                                    let a =
                                        unsafe { *state.selected_list.get_unchecked(i) } as usize;
                                    let s = unsafe { *tbl.forb_off.get_unchecked(a) } as usize;
                                    let e =
                                        unsafe { *tbl.forb_off.get_unchecked(a + 1) } as usize;
                                    for idx in s..e {
                                        let ent = unsafe { *tbl.forb_entries.get_unchecked(idx) };
                                        let d = ent >> 16;
                                        if d > lim {
                                            break;
                                        }
                                        if d < lo_d {
                                            continue;
                                        }
                                        let b = (ent & 0xFFFF) as usize;
                                        if state.selected.get(b) {
                                            return PruneDecision::Prune(PruneReason::Custom);
                                        }
                                        if !state.is_forbidden(b) {
                                            state.block_site(code, b);
                                        }
                                    }
                                }
                                done_off = m_off;
                                m_off = a8_next_off(
                                    &state.free_mask,
                                    state.selected.words(),
                                    r_k,
                                    m_off,
                                    q_max,
                                );
                            }
                        }
                    }
                }

                // Phase C (`#764` Detail 2, `#842` 2-cycle fast-skip + `Cond W19-CPU-R1a` OOB guard):
                let pc_stride = tbl.phase_c_stride;
                if pc_stride > 0 && !tbl.phase_c_flat.is_empty() {
                    let skip_pc = !tbl.has_any_fixed_point_in_win
                        && (m_off > pc_stride || !state.selected.get(r_k + m_off));
                    if !skip_pc {
                        let start_d_idx = if !tbl.has_any_fixed_point_in_win {
                            m_off - 1
                        } else {
                            0usize
                        };
                        for i in 0..sel_len {
                            let w = unsafe { *state.selected_list.get_unchecked(i) } as usize;
                            let ps = unsafe { *tbl.phase_c_off.get_unchecked(w) } as usize;
                            let pe = unsafe { *tbl.phase_c_off.get_unchecked(w + 1) } as usize;
                            for ri in ps..pe {
                                let rbase = ri * pc_stride;
                                if !tbl.has_any_fixed_point_in_win {
                                    let u0 = unsafe {
                                        *tbl.phase_c_flat.get_unchecked(rbase + start_d_idx)
                                    } as usize;
                                    if !state.selected.get(u0) {
                                        continue;
                                    }
                                }
                                for d_idx in start_d_idx..pc_stride {
                                    let p = r_k + 1 + d_idx;
                                    let u = unsafe {
                                        *tbl.phase_c_flat.get_unchecked(rbase + d_idx)
                                    } as usize;
                                    if u == p {
                                        continue;
                                    }
                                    if !state.is_forbidden(p) {
                                        break;
                                    }
                                    if state.selected.get(p) {
                                        if state.selected.get(u) {
                                            continue;
                                        } else {
                                            break;
                                        }
                                    } else {
                                        if state.selected.get(u) {
                                            return PruneDecision::Prune(PruneReason::Custom);
                                        }
                                        if !state.is_forbidden(u) {
                                            state.block_site(code, u);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let cursor_cap = if self.bb9_cap_frontier {
                    u16::MAX as usize
                } else {
                    u8::MAX as usize
                };
                state.a8_prev_m_off = m_off.min(cursor_cap) as u16;
                state.a8_prev_sel_len = sel_len.min(cursor_cap) as u16;
                return PruneDecision::Continue;
            }
        }

        if r >= self.root_to_table.len() {
            return PruneDecision::Continue;
        }
        let tid = unsafe { *self.root_to_table.get_unchecked(r) };
        if tid == u16::MAX {
            return PruneDecision::Continue;
        }
        let tbl = unsafe { self.tables.get_unchecked(tid as usize) };
        if tbl.cascade_dead || (tbl.root_min_wt as usize) > (*wt + *budget) {
            return PruneDecision::Prune(PruneReason::Custom);
        }
        let lo = tbl.lo;
        let hi = tbl.hi;
        let q_max = tbl.q_max;

        let sel_len = state.selected_list.len();
        let prev_m_off = (state.a8_prev_m_off as usize).max(1).min(q_max + 1);
        let prev_sel_len = (state.a8_prev_sel_len as usize).min(sel_len);

        // Incremental m_lb computation (Cond A8-2 + Cond A8-5: 100% work-stealing safe!).
        let mut m_off = prev_m_off;
        while m_off <= q_max {
            let q = lo + m_off;
            if !state.is_forbidden(q) || state.selected.get(q) {
                break;
            }
            m_off += 1;
        }
        if m_off == 1 {
            return PruneDecision::Continue;
        }
        if m_off == prev_m_off && sel_len == prev_sel_len {
            return PruneDecision::Continue;
        }

        // Phase A: check newly selected sites `prev_sel_len..sel_len` against old prefix `1..prev_m_off`.
        if prev_m_off > 1 && prev_sel_len < sel_len {
            for i in prev_sel_len..sel_len {
                let a = unsafe { *state.selected_list.get_unchecked(i) } as usize;
                if a < lo || a >= hi {
                    continue;
                }
                let a_off = a - lo;
                for q_off in 1..prev_m_off {
                    for &b_u32 in tbl.forbidden_for(a_off, q_off) {
                        let b = b_u32 as usize;
                        // Cond A8-4: prune immediately if b is already selected!
                        if state.selected.get(b) {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if !state.is_forbidden(b) {
                            state.block_site(code, b);
                        }
                    }
                }
            }
            while m_off <= q_max {
                let q = lo + m_off;
                if !state.is_forbidden(q) || state.selected.get(q) {
                    break;
                }
                m_off += 1;
            }
        }

        // Phase B: enforce Theorem A8.3 pairs for newly blocked `done_off..m_off` to fixpoint.
        let mut done_off = prev_m_off;
        while done_off < m_off {
            for i in 0..sel_len {
                let a = unsafe { *state.selected_list.get_unchecked(i) } as usize;
                if a < lo || a >= hi {
                    continue;
                }
                let a_off = a - lo;
                for q_off in done_off..m_off {
                    for &b_u32 in tbl.forbidden_for(a_off, q_off) {
                        let b = b_u32 as usize;
                        // Cond A8-4: prune immediately if b is already selected!
                        if state.selected.get(b) {
                            return PruneDecision::Prune(PruneReason::Custom);
                        }
                        if !state.is_forbidden(b) {
                            state.block_site(code, b);
                        }
                    }
                }
            }
            done_off = m_off;
            while m_off <= q_max {
                let q = lo + m_off;
                if !state.is_forbidden(q) || state.selected.get(q) {
                    break;
                }
                m_off += 1;
            }
        }

        // Cond A8-5: update incremental delta before returning or restarting 'prep_loop!
        state.a8_prev_m_off = m_off.min(u8::MAX as usize) as u16;
        state.a8_prev_sel_len = sel_len.min(u8::MAX as usize) as u16;
        PruneDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;

    #[test]
    fn incremental_pure_hx_matches_scratch_rref_across_orbits() {
        // 32 qubits = 16 Z_2 reflection orbits (mirrors `960-8-23`'s `|G| = 2` regime).
        let n = 32usize;
        let gen: Vec<usize> = (0..n).map(|q| q ^ 1).collect();
        let mut checks: Vec<BitVec> = Vec::new();
        for o in 0..16 {
            let a = 2 * o;
            let b = 2 * o + 1;
            let c = 2 * ((o + 1) % 16);
            let d = 2 * ((o + 3) % 16) + 1;
            checks.push(BitVec::from_support(n, &[a, b, c, d]).unwrap());
            if o % 2 == 0 {
                let e = 2 * ((o + 2) % 16);
                let f = 2 * ((o + 5) % 16) + 1;
                checks.push(BitVec::from_support(n, &[a, c, e, f]).unwrap());
            }
        }
        let prob = SectorProblem {
            label: "a8_inc_phx_test".to_string(),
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

        let mut in_fk = vec![false; n];
        let mut inc_phx = PureHx::build(
            &in_fk,
            (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
        );
        let mut z_inc = vec![0u64; inc_phx.d];
        let mut z_ref = vec![0u64; inc_phx.d];

        for k in 0..16 {
            if k > 0 {
                for q in [2 * (k - 1), 2 * (k - 1) + 1] {
                    if !in_fk[q] {
                        in_fk[q] = true;
                        assert!(inc_phx.fix(q, 0));
                    }
                }
            }
            // Homogeneous forced zeros from `inc_phx` MUST match `rref_bitset_elim(..., None)`!
            let active_cols: Vec<usize> = (0..n).filter(|&q| !in_fk[q]).collect();
            let (_inc_h, mut ref_f0) = A8Protocol::rref_bitset_elim(&code, &active_cols, None);
            ref_f0.sort_unstable();
            let mut got_f0: Vec<usize> = (0..n)
                .filter(|&u| !in_fk[u] && inc_phx.key(u).iter().all(|&v| v == 0))
                .collect();
            got_f0.sort_unstable();
            assert_eq!(got_f0, ref_f0, "W22-C2a mismatch at orbit {k}");

            // Inhomogeneous `x_{r_k} = 1` facts MUST match from-scratch `PureHx::build` AND `rref_bitset_elim`!
            let r_k = 2 * k;
            let ref_phx = PureHx::build(
                &in_fk,
                (0..code.m).map(|ci| code.hr(ci).iter().map(|&q| q as usize)),
            );
            let o_inc = inc_phx.one_facts(r_k, &mut z_inc);
            let o_ref = ref_phx.one_facts(r_k, &mut z_ref);
            assert_eq!(o_inc, o_ref, "PureHx ones mismatch at orbit {k}");
            if o_inc.is_some() {
                assert_eq!(z_inc, z_ref, "PureHx zbits mismatch at orbit {k}");
            }
            let active_no_rk: Vec<usize> = (0..n).filter(|&q| !in_fk[q] && q != r_k).collect();
            let (ref_dead, mut ref_inhom_f0) =
                A8Protocol::rref_bitset_elim(&code, &active_no_rk, Some(r_k));
            assert_eq!(o_inc.is_none(), ref_dead, "W22-C2b dead mismatch at orbit {k}");
            if !ref_dead {
                ref_inhom_f0.sort_unstable();
                let mut got_inhom_f0: Vec<usize> = (0..n)
                    .filter(|&q| q != r_k && !in_fk[q] && ((z_inc[q >> 6] >> (q & 63)) & 1) != 0)
                    .collect();
                got_inhom_f0.sort_unstable();
                assert_eq!(got_inhom_f0, ref_inhom_f0, "W22-C2b f0 mismatch at orbit {k}");
            }
        }

        // Verify `build_with_r1_w22_w25_w25b_w27` succeeds cleanly in both `use_pure_hx` modes.
        let a8_pure = A8Protocol::build_with_r1_w22_w25_w25b_w27(
            &code, true, true, true, true, true, false,
        );
        let a8_c2 = A8Protocol::build_with_r1_w22_w25_w25b_w27(
            &code, true, true, true, true, false, false,
        );
        assert!(a8_pure.active && a8_c2.active);
        assert_eq!(a8_pure.trans_tables.len(), 16);
        assert_eq!(a8_c2.trans_tables.len(), 16);
    }
}

#[cfg(test)]
mod bbc_tests {
    use super::*;

    #[derive(Clone)]
    struct Node {
        // 0 = settled zero, 1 = selected, 2 = free.
        cells: Vec<u8>,
        selected: Vec<usize>,
    }

    impl BbcNode for Node {
        fn len(&self) -> usize {
            self.selected.len()
        }
        fn site(&self, i: usize) -> usize {
            self.selected[i]
        }
        fn one(&self, q: usize) -> bool {
            self.cells[q] == 1
        }
        fn is_forbidden(&self, q: usize) -> bool {
            self.cells[q] != 2
        }

        fn block_zero(&mut self, q: usize) {
            assert_ne!(self.cells[q], 1);
            self.cells[q] = 0;
        }

        fn next(&self, r: usize, from: usize, top: usize) -> usize {
            for d in from..=top {
                if self.cells[r + d] != 0 {
                    return d;
                }
            }
            top + 1
        }
    }

    fn shift(n: usize, k: usize) -> Vec<u16> {
        (0..n).map(|x| ((x + k) % n) as u16).collect()
    }

    #[test]
    fn regularity_and_sheared_coordinates() {
        let g = RegularBlockCanon::build(4, &[shift(4, 2), shift(4, 1)]).unwrap();
        for a in 0..4 {
            for d in 1..4 {
                assert_eq!(g.pair(a, d), [(a + d) % 4, (a + 4 - d) % 4]);
            }
        }

        // Natural S3 action on three points is transitive with stabilizer 2.
        assert!(RegularBlockCanon::build(3, &[shift(3, 1), vec![1, 0, 2]]).is_none());
        assert!(RegularBlockCanon::build(4, &[shift(4, 2)]).is_none());
        assert!(RegularBlockCanon::build(3, &[vec![0, 0, 2]]).is_none());

        // Elementary abelian rank five exceeds the proposed four-factor cap.
        let steps: Vec<Vec<u16>> = (0..5)
            .map(|i| (0..32).map(|x| (x ^ (1 << i)) as u16).collect())
            .collect();
        let g = RegularBlockCanon::build(32, &steps).unwrap();
        for a in 0..32 {
            for d in 1..32 {
                assert_eq!(g.pair(a, d), [a ^ d, a ^ d]);
            }
        }
    }

    #[test]
    fn root_inverse_selected_frontier_and_wide_replay() {
        let g = RegularBlockCanon::build(7, &[shift(7, 1)]).unwrap();
        let mut n = Node {
            cells: vec![2; 7],
            selected: vec![0],
        };
        n.cells[0] = 1;
        n.cells[1] = 0;
        assert_eq!(g.close(&mut n, 0, (1, 0)), Some((2, 1)));
        assert_eq!(n.cells[6], 0);

        let mut bad = Node {
            cells: vec![2; 7],
            selected: vec![0, 6],
        };
        bad.cells[0] = 1;
        bad.cells[1] = 0;
        bad.cells[6] = 1;
        assert_eq!(g.close(&mut bad, 0, (1, 0)), None);

        // A selected offset 1 ends the zero prefix. The zero at 2 alone
        // gives no license to block its inverse 5.
        let mut stop = Node {
            cells: vec![2; 7],
            selected: vec![0, 1],
        };
        stop.cells[0] = 1;
        stop.cells[1] = 1;
        stop.cells[2] = 0;
        assert_eq!(g.close(&mut stop, 0, (1, 0)), Some((1, 2)));
        assert_eq!(stop.cells[5], 2);

        let m = 300;
        let g = RegularBlockCanon::build(m, &[shift(m, 1)]).unwrap();
        let mut big = Node {
            cells: vec![2; 2 * m],
            selected: vec![m],
        };
        big.cells[m] = 1;
        for q in 0..260 {
            big.selected.push(q);
            big.cells[q] = 1;
        }
        big.cells[m + 1..m + 260].fill(0);
        let mut replay = big.clone();
        let cursor = g.close(&mut big, m, (1, 0)).unwrap();
        assert_eq!(cursor, (300, 261));
        assert_eq!(g.close(&mut big, m, cursor), Some(cursor));
        assert_eq!(g.close(&mut replay, m, (1, 0)), Some(cursor));
        assert_eq!(big.cells, replay.cells);
    }

    type Tap = (usize, usize);

    fn bb(l: usize, h: usize, a: &[Tap], b: &[Tap]) -> (Vec<u64>, Vec<u64>, Vec<Vec<u16>>) {
        let m = l * h;
        let mut hx = vec![0u64; m];
        let mut hz = vec![0u64; m];
        let at = |x: usize, y: usize| (x % l) * h + y % h;
        let mut tx = Vec::new();
        let mut ty = Vec::new();
        for x in 0..l {
            for y in 0..h {
                let r = at(x, y);
                tx.push(at(x + 1, y) as u16);
                ty.push(at(x, y + 1) as u16);
                for &(i, j) in a {
                    hx[r] ^= 1u64 << at(x + i, y + j);
                    hz[r] ^= 1u64 << (m + at(x + l - i, y + h - j));
                }
                for &(i, j) in b {
                    hx[r] ^= 1u64 << (m + at(x + i, y + j));
                    hz[r] ^= 1u64 << at(x + l - i, y + h - j);
                }
            }
        }
        (hx, hz, vec![tx, ty])
    }

    fn remainder(mut x: u64, piv: &[u64; 64]) -> u64 {
        for i in (0..64).rev() {
            if x & (1u64 << i) != 0 && piv[i] != 0 {
                x ^= piv[i];
            }
        }
        x
    }

    fn basis(rows: &[u64]) -> [u64; 64] {
        let mut piv = [0u64; 64];
        for &row in rows {
            let r = remainder(row, &piv);
            if r != 0 {
                piv[63 - r.leading_zeros() as usize] = r;
            }
        }
        piv
    }

    fn at_weight<F: FnMut(u64) -> bool>(
        n: usize,
        first: usize,
        left: usize,
        mask: u64,
        f: &mut F,
    ) -> bool {
        if left == 0 {
            return f(mask);
        }
        if left > n - first {
            return false;
        }
        for q in first..=n - left {
            if at_weight(n, q + 1, left - 1, mask | (1u64 << q), f) {
                return true;
            }
        }
        false
    }

    fn s2_ok(x: u64, rows: &[u64], m: usize) -> bool {
        for &s in rows {
            let w = s.count_ones();
            if w == 0 {
                continue;
            }
            if w % 2 == 1 {
                if (x & s).count_ones() > w / 2 {
                    return false;
                }
            } else {
                let high = s >> m;
                let first = if high != 0 {
                    m + high.trailing_zeros() as usize
                } else {
                    s.trailing_zeros() as usize
                };
                if (x & (s ^ (1u64 << first))).count_ones() >= w / 2 {
                    return false;
                }
            }
        }
        true
    }

    fn anchored_or_stripe(x: u64, m: usize, stabs: &[u64], g: &RegularBlockCanon) -> bool {
        if x >> m == 0 {
            return true; // The caller checks global logical membership.
        }
        if x & (1u64 << m) == 0 || !s2_ok(x, stabs, m) {
            return false;
        }
        let mut node = Node {
            cells: vec![0; 2 * m],
            selected: vec![m],
        };
        for q in 0..2 * m {
            if x & (1u64 << q) != 0 {
                node.cells[q] = 1;
                if q != m {
                    node.selected.push(q);
                }
            }
        }
        g.close(&mut node, m, (1, 0)).is_some()
    }

    fn check_sector(checks: &[u64], stabs: &[u64], steps: &[Vec<u16>], m: usize) {
        let piv = basis(stabs);
        let g = RegularBlockCanon::build(m, steps).unwrap();
        assert_eq!(g.q_max, m - 1);
        let logical = |x: u64| {
            checks.iter().all(|&r| (r & x).count_ones() % 2 == 0) && remainder(x, &piv) != 0
        };
        for w in 1..=2 * m {
            let oracle = at_weight(2 * m, 0, w, 0, &mut |x| logical(x));
            let reduced = at_weight(2 * m, 0, w, 0, &mut |x| {
                logical(x) && anchored_or_stripe(x, m, stabs, &g)
            });
            assert_eq!(oracle, reduced, "m={m}, weight={w}");
            if oracle {
                return;
            }
        }
        panic!("fixture has no logical");
    }

    #[test]
    fn four_bb_fixtures_both_sectors_all_cutoffs_through_distance() {
        let fixtures: &[(usize, usize, &[Tap], &[Tap])] = &[
            (6, 3, &[(0, 0), (1, 0), (2, 0)], &[(0, 0), (0, 1), (3, 2)]),
            (
                4,
                4,
                &[(0, 0), (1, 0)],
                &[(0, 0), (1, 0), (0, 1), (1, 1)],
            ),
            (
                6,
                3,
                &[(0, 0), (1, 0), (3, 0), (4, 0)],
                &[(0, 0), (3, 0), (0, 1), (3, 1)],
            ),
            (
                4,
                4,
                &[(0, 0), (1, 0), (2, 0), (3, 0)],
                &[(0, 0), (2, 0), (0, 1), (2, 1)],
            ),
        ];
        for &(l, h, a, b) in fixtures {
            let (hx, hz, steps) = bb(l, h, a, b);
            let m = l * h;
            for &r in &hx {
                assert_eq!(r.count_ones() as usize, a.len() + b.len());
                for &s in &hz {
                    assert_eq!((r & s).count_ones() % 2, 0);
                }
            }
            let rank_x = basis(&hx).iter().filter(|&&r| r != 0).count();
            let rank_z = basis(&hz).iter().filter(|&&r| r != 0).count();
            assert!(2 * m - rank_x - rank_z >= 8);
            check_sector(&hx, &hz, &steps, m);
            check_sector(&hz, &hx, &steps, m);
        }
    }
}

#[cfg(test)]
mod bb9_full_horizon_tests {
    use super::*;
    use qedist_core::lp::SectorProblem;

    #[test]
    fn bb9_full_horizon_gate_boundaries() {
        assert!(!bb9_full_horizon_ok(false, true, 1, 1, 310, 620));
        assert!(!bb9_full_horizon_ok(true, false, 1, 1, 310, 620));
        assert!(bb9_full_horizon_ok(true, true, 1, 1, 310, 620)); // 620-14-43
        assert!(bb9_full_horizon_ok(true, true, 2, 1, 257, 514)); // 514-32-38
        assert!(bb9_full_horizon_ok(true, true, 2, 1, 341, 682)); // 682-40-56
        assert!(!bb9_full_horizon_ok(true, true, 4, 1, 122, 994)); // multi-orbit PP stays 64
        assert!(!bb9_full_horizon_ok(true, true, 1, 2, 310, 620)); // non-free action excluded
        assert!(!bb9_full_horizon_ok(true, true, 2, 1, 1000, 300)); // > 262_144 budget
    }

    #[test]
    fn bb9_full_horizon_prunes_past_offset_64_and_caps_frontier() {
        // 80-site 2-block cyclic code (L = 40, w = 8, num_orbits = 2, |G| = 40, |Stab| = 1).
        let l = 40usize;
        let n = 2 * l;
        let taps = [0usize, 1, 2, 3, 7, 11, 19];
        let mut checks = Vec::with_capacity(l);
        for i in 0..l {
            let mut bv = BitVec::zeros(n);
            bv.set(i);
            for &t in &taps {
                bv.set(l + (i + t) % l);
            }
            checks.push(bv);
        }
        let gen: Vec<usize> = (0..n).map(|q| (q / l) * l + (q + 1) % l).collect();
        let prob = SectorProblem {
            label: "bb9_cyc80".into(),
            sector: qedist_core::code::Sector::X,
            n,
            checks,
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 0,
            period: 1,
            generators: vec![gen],
        };

        // Legacy flags-off parity check vs BB9 BFS.
        let (p_old, inv_old) = apply_a8_transverse_bfs_w29(
            &prob, false, true, 0, false, false, false, false,
        );
        let (p_off, inv_off) = apply_a8_transverse_bfs_w29_bb9(
            &prob, false, true, 0, false, false, false, false, false,
        );
        assert_eq!(inv_old, inv_off);
        assert_eq!(p_old.generators, p_off.generators);

        let (p_bb9, inv_bb9) = apply_a8_transverse_bfs_w29_bb9(
            &prob, false, true, 0, false, false, false, false, true,
        );
        assert!(inv_bb9.is_some());

        let code = CsrCode::from_sector_problem(&p_bb9).unwrap();
        let a8_old = A8Protocol::build_with_r1_w22_w25_w25b_w27_w29_anchor_bb9(
            &code, true, true, false, false, false, false, false, false, false,
        );
        let a8_bb9 = A8Protocol::build_with_r1_w22_w25_w25b_w27_w29_anchor_bb9(
            &code, true, true, false, false, false, false, false, false, true,
        );
        assert!(a8_old.active && a8_bb9.active);
        assert!(!a8_old.bb9_cap_frontier && a8_bb9.bb9_cap_frontier);
        assert_eq!(a8_old.trans_tables[0].q_max, Q_WIN_R1);
        assert_eq!(a8_bb9.trans_tables[0].q_max, n - 1);

        // Verify active_frontier stays capped at Q_WIN_R1 (64) even with full-horizon q_max = 79.
        let mut st = SearchState::new(&code, 16);
        st.flip_add(&code, 0, false);
        st.a8_root_active = true;
        let front = a8_bb9.active_frontier(&st).expect("frontier active");
        assert_eq!(front.1, Q_WIN_R1);

        // Construct a state where all positions 1..=64 are blocked-to-0 and offset 65 is free;
        // find a non-identity group element mapping 0 -> w with g[65] = u, select w and block 1..=64
        // so BB9 blocks u (or prunes if u is selected) while old q_max = 64 cannot see offset 65!
        let inv_g = &code.generators[0];
        let mut w_site = 0usize;
        for q in 1..n {
            if inv_g[q] == 0 {
                w_site = q;
                break;
            }
        }
        assert!(w_site > 0);
        // Find an offset d > 64 whose image under the inverse of `inv_g` (Wait: `g(0) = w_site` -> `inv_g[w_site] = 0`)
        // gives `p = d` mapped by `g` to `u = g(d)` where `inv_g[u] = d`.
        let mut u_at_65 = 0usize;
        for q in 0..n {
            if inv_g[q] == 65 {
                u_at_65 = q;
                break;
            }
        }
        if u_at_65 != 0 && u_at_65 != w_site && u_at_65 > 65 {
            let mut s_old = SearchState::new(&code, 16);
            let mut s_bb9 = SearchState::new(&code, 16);
            for s in [&mut s_old, &mut s_bb9] {
                s.flip_add(&code, 0, false);
                s.a8_root_active = true;
                for d in 1..=64 {
                    if d != w_site && d != u_at_65 && !s.is_forbidden(d) {
                        s.block_site(&code, d);
                    }
                }
                if !s.is_forbidden(w_site) && !s.selected.get(w_site) {
                    s.flip_add(&code, w_site, false);
                }
                if !s.is_forbidden(u_at_65) && !s.selected.get(u_at_65) {
                    s.flip_add(&code, u_at_65, false);
                }
                if !s.is_forbidden(65) && !s.selected.get(65) {
                    s.block_site(&code, 65);
                }
            }
            let (mut wt1, mut b1) = (3usize, 10usize);
            let (mut wt2, mut b2) = (3usize, 10usize);
            let d_old = a8_old.pre_bound(&code, &mut s_old, &mut wt1, &mut b1);
            let d_bb9 = a8_bb9.pre_bound(&code, &mut s_bb9, &mut wt2, &mut b2);
            assert!(matches!(d_old, PruneDecision::Continue));
            assert!(matches!(d_bb9, PruneDecision::Prune(_)));
        }
    }
}
