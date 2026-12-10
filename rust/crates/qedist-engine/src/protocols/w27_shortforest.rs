//! Child-conditioned parent-B2 hyperedge projection and short odd-cycle dual packing (`W27-P2c` + `W27-BS.1`).

use crate::csr::CsrCode;
use crate::state::SearchState;
use super::w25_lift4::{stage_call, stage_tiers, Prefix};

#[cfg(target_arch = "x86_64")]
use super::w25_lift4::{read8, sum8};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const NIL: u16 = u16::MAX;
const MAX_VERTS_SF: usize = 512;
const MAX_EDGES_SF: usize = 512;
const MAX_TAIL_SF: usize = 10;
const MAX_CYCLE_SF: usize = 6;
const MAX_SUPPORT: usize = MAX_CYCLE_SF * MAX_TAIL_SF;
const V_SLOTS: usize = MAX_VERTS_SF + 1;
pub(super) const SF_PROBE_LIMIT: usize = 24;

type SfCycle = ([u16; MAX_CYCLE_SF], u8);

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone, Copy)]
struct SfEdge {
    check: usize,
    ends: [u16; 4],
    end_len: u8,
    // Rebuilt for each child. NIL/NIL means the hyperedge was skipped (`>= 3` live endpoints).
    pair: [u16; 2],
    link: [u16; 2],
    tail: [u16; MAX_TAIL_SF],
    tail_len: u8,
    satisfied: bool,
}

impl SfEdge {
    #[inline]
    fn key(&self) -> (bool, bool, bool, u8, usize) {
        (
            self.satisfied,
            self.end_len > 2,
            self.end_len == 1,
            self.tail_len,
            self.check,
        )
    }
}

#[derive(Clone, Copy)]
enum SfDual {
    D2,
    ProjectedD4,
}

#[inline(always)]
fn sf_bit(words: &[u64], site: usize) -> u8 {
    ((words[site >> 6] >> (site & 63)) & 1) as u8
}

#[inline]
fn visit_checks(code: &CsrCode, site: usize, mut visit: impl FnMut(usize)) {
    if code.single_word_checks {
        for &packed in code.vc_packed(site) {
            visit((packed >> 6) as usize);
        }
    } else {
        for &check in code.vc(site) {
            visit(check as usize);
        }
    }
}

fn make_edge(
    code: &CsrCode,
    state: &SearchState,
    site_to_vert: &[u16],
    check: usize,
) -> Option<SfEdge> {
    let mut edge = SfEdge {
        check,
        ends: [NIL; 4],
        end_len: 0,
        pair: [NIL; 2],
        link: [NIL; 2],
        tail: [0; MAX_TAIL_SF],
        tail_len: 0,
        satisfied: !state.unsatisfied(check),
    };

    let mut add = |site: usize| {
        if state.is_forbidden(site) {
            return true;
        }

        let vertex = site_to_vert[site];
        if vertex != NIL {
            let i = usize::from(edge.end_len);
            if i == edge.ends.len() {
                return false;
            }
            edge.ends[i] = vertex;
            edge.end_len += 1;
        } else {
            let i = usize::from(edge.tail_len);
            if i == edge.tail.len() {
                return false;
            }
            edge.tail[i] = site as u16;
            edge.tail_len += 1;
        }
        true
    };

    let fits = if code.has_u16_hr {
        code.hr_u16(check).iter().all(|&q| add(q as usize))
    } else {
        code.hr(check).iter().all(|&q| add(q as usize))
    };
    (fits && edge.end_len != 0).then_some(edge)
}

fn retain_best(edges: &mut Vec<SfEdge>) {
    if edges.len() > MAX_EDGES_SF {
        edges.select_nth_unstable_by_key(MAX_EDGES_SF, SfEdge::key);
        edges.truncate(MAX_EDGES_SF);
    }
}

#[inline]
fn phi(rb: usize, counts: &[i64; 5]) -> i64 {
    crate::protocols::s18_tightker::top_k_sum_d4(
        rb as i64,
        counts[4],
        counts[3],
        counts[2],
        counts[1],
    )
}

type Counts = ([i64; 5], [i64; 5]);

#[inline(always)]
fn counts_tail(state: &SearchState, free: &[u64], ran_d2: bool, start: usize) -> Counts {
    let mut d4 = [0i64; 5];
    let mut d2 = [0i64; 5];
    for w in start..free.len() {
        let f = free[w];
        let b0 = state.d4_scratch.b0[w];
        let b1 = state.d4_scratch.b1[w];
        let b2 = state.d4_scratch.b2[w];
        d4[0] += i64::from((f & !(b0 | b1 | b2)).count_ones());
        d4[1] += i64::from((f & b0 & !b1).count_ones());
        d4[2] += i64::from((f & b1 & !b0).count_ones());
        d4[3] += i64::from((f & b1 & b0).count_ones());
        d4[4] += i64::from((f & b2).count_ones());
        if ran_d2 {
            let a = state.load_ge1[w];
            let b = state.load_ge2[w];
            d2[0] += i64::from((f & !(a | b)).count_ones());
            d2[2] += i64::from((f & (a ^ b)).count_ones());
            d2[4] += i64::from((f & a & b).count_ones());
        }
    }
    (d4, d2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[allow(unused_unsafe)]
unsafe fn counts512(state: &SearchState, free: &[u64], ran_d2: bool) -> Counts {
    let end = free.len() & !7usize;
    let z = _mm512_setzero_si512();
    let mut c4 = [z; 5];
    let mut c2 = [z; 3];
    let sc = &state.d4_scratch;

    for w in (0..end).step_by(8) {
        let (f, a, b, c) = unsafe {
            (
                read8(free, w),
                read8(&sc.b0, w),
                read8(&sc.b1, w),
                read8(&sc.b2, w),
            )
        };
        let fa = _mm512_and_si512(f, a);
        let fb = _mm512_and_si512(f, b);
        let any = _mm512_or_si512(_mm512_or_si512(a, b), c);
        let bins = [
            _mm512_andnot_si512(any, f),
            _mm512_andnot_si512(b, fa),
            _mm512_andnot_si512(a, fb),
            _mm512_and_si512(fa, b),
            _mm512_and_si512(f, c),
        ];
        for i in 0..5 {
            c4[i] = _mm512_add_epi64(c4[i], _mm512_popcnt_epi64(bins[i]));
        }

        if ran_d2 {
            let (g1, g2) = unsafe { (read8(&state.load_ge1, w), read8(&state.load_ge2, w)) };
            let bins = [
                _mm512_andnot_si512(_mm512_or_si512(g1, g2), f),
                _mm512_and_si512(f, _mm512_xor_si512(g1, g2)),
                _mm512_and_si512(_mm512_and_si512(f, g1), g2),
            ];
            for i in 0..3 {
                c2[i] = _mm512_add_epi64(c2[i], _mm512_popcnt_epi64(bins[i]));
            }
        }
    }

    let (mut d4, mut d2) = counts_tail(state, free, ran_d2, end);
    for i in 0..5 {
        d4[i] += unsafe { sum8(c4[i]) } as i64;
    }
    if ran_d2 {
        for i in 0..3 {
            d2[2 * i] += unsafe { sum8(c2[i]) } as i64;
        }
    }
    (d4, d2)
}

macro_rules! count_kernel {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[inline]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn counts(state: &SearchState, free: &[u64], ran_d2: bool) -> Counts {
            #[cfg(target_arch = "x86_64")]
            if $tier == 4 {
                return unsafe { counts512(state, free, ran_d2) };
            }
            counts_tail(state, free, ran_d2, 0)
        }
    };
}

#[cfg(test)]
fn initial_counts(state: &SearchState, free: &[u64], ran_d2: bool) -> Counts {
    counts_tail(state, free, ran_d2, 0)
}

#[inline]
fn stored_cycle(ids: &[u16]) -> SfCycle {
    debug_assert!(ids.len() <= MAX_CYCLE_SF);
    let record = core::array::from_fn(|i| ids.get(i).copied().unwrap_or(0));
    (record, ids.len() as u8)
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct ShortForestScratch {
    vertices: usize,
    vert_site: [u16; MAX_VERTS_SF],
    head: Box<[u16; V_SLOTS]>,
    next: Box<[u16; V_SLOTS]>,
    parent: Box<[u16; V_SLOTS]>,
    via: Box<[u16; V_SLOTS]>,
    depth: Box<[u16; V_SLOTS]>,
    queue: Box<[u16; V_SLOTS]>,
    edges: Vec<SfEdge>,
    cycles: Vec<SfCycle>,
    supports: Vec<[u16; MAX_SUPPORT]>,
    odd: Vec<(u8, u16)>,
    site_to_vert: Vec<u16>,
    chk_stamp: Vec<u32>,
    chk_epoch: u32,
    slack: Vec<u8>,
    slack_stamp: Vec<u32>,
    slack_epoch: u32,
}

impl ShortForestScratch {
    pub fn new() -> Box<Self> {
        Box::new(Self {
            vertices: 0,
            vert_site: [0; MAX_VERTS_SF],
            head: Box::new([NIL; V_SLOTS]),
            next: Box::new([NIL; V_SLOTS]),
            parent: Box::new([NIL; V_SLOTS]),
            via: Box::new([NIL; V_SLOTS]),
            depth: Box::new([0; V_SLOTS]),
            queue: Box::new([0; V_SLOTS]),
            edges: Vec::with_capacity(2 * MAX_EDGES_SF),
            cycles: Vec::with_capacity(MAX_EDGES_SF),
            supports: vec![[0; MAX_SUPPORT]; MAX_EDGES_SF],
            odd: Vec::with_capacity(MAX_EDGES_SF),
            site_to_vert: Vec::new(),
            chk_stamp: Vec::new(),
            chk_epoch: 0,
            slack: Vec::new(),
            slack_stamp: Vec::new(),
            slack_epoch: 0,
        })
    }

    pub(super) fn reserve_for(&mut self, code: &CsrCode) {
        if self.site_to_vert.len() < code.n {
            self.site_to_vert.resize(code.n, NIL);
            self.slack.resize(code.n, 0);
            self.slack_stamp.resize(code.n, 0);
        }
        if self.chk_stamp.len() < code.m {
            self.chk_stamp.resize(code.m, 0);
        }
    }

    #[cold]
    #[inline(never)]
    pub fn prepare(&mut self, code: &CsrCode, state: &SearchState, nw: usize) -> bool {
        if code.max_row <= MAX_TAIL_SF && code.n <= usize::from(u16::MAX) {
            self.reserve_for(code);
        }
        self.prepare_reserved(code, state, nw)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn prepare_reserved(
        &mut self,
        code: &CsrCode,
        state: &SearchState,
        nw: usize,
    ) -> bool {
        unsafe { stage_call!(state.host_isa(), prepare_reserved(self, code, state, nw)) }
    }

    fn find_cycles(&mut self, free: &[u64]) {
        self.cycles.clear();
        let n = self.vertices;
        let ground = n as u16;
        self.head[..=n].fill(NIL);
        self.next[..=n].fill(NIL);
        self.parent[..=n].fill(NIL);

        for (i, edge) in self.edges.iter_mut().enumerate() {
            let mut pair = [ground; 2];
            let mut live = 0usize;

            for &v in &edge.ends[..usize::from(edge.end_len)] {
                let site = usize::from(self.vert_site[usize::from(v)]);
                if sf_bit(free, site) != 0 {
                    if live == 2 {
                        live = 3;
                        break;
                    }
                    pair[live] = v;
                    live += 1;
                }
            }
            if live == 3 {
                edge.pair = [NIL; 2];
                continue;
            }

            edge.pair = pair;
            let [a, b] = pair.map(usize::from);
            let id = i as u16;
            if a == b {
                let mut ids = Prefix::<u16, MAX_CYCLE_SF>::new();
                ids.push(id);
                self.cycles.push(stored_cycle(&ids));
            } else {
                edge.link = [self.head[a], self.next[b]];
                self.head[a] = id;
                self.next[b] = id;
            }
        }

        for root in core::iter::once(n).chain(0..n) {
            if self.parent[root] != NIL {
                continue;
            }
            self.parent[root] = root as u16;
            self.via[root] = NIL;
            self.depth[root] = 0;
            self.queue[0] = root as u16;
            let mut read = 0usize;
            let mut write = 1usize;

            while read < write {
                let u = usize::from(self.queue[read]);
                read += 1;
                for (side, first) in [self.head[u], self.next[u]].into_iter().enumerate() {
                    let mut id = first;
                    while id != NIL {
                        let edge = &self.edges[usize::from(id)];
                        let v = usize::from(edge.pair[1 - side]);
                        if self.parent[v] == NIL {
                            self.parent[v] = u as u16;
                            self.via[v] = id;
                            self.depth[v] = self.depth[u] + 1;
                            self.queue[write] = v as u16;
                            write += 1;
                        }
                        id = edge.link[side];
                    }
                }
            }
        }

        for (i, edge) in self.edges.iter().enumerate() {
            let [a, b] = edge.pair;
            if a == NIL || a == b {
                continue;
            }
            let mut a = usize::from(a);
            let mut b = usize::from(b);
            let id = i as u16;
            if self.via[a] == id || self.via[b] == id {
                continue;
            }

            let mut ids = Prefix::<u16, MAX_CYCLE_SF>::new();
            ids.push(id);
            while a != b && ids.len() < MAX_CYCLE_SF {
                if self.depth[a] < self.depth[b] {
                    core::mem::swap(&mut a, &mut b);
                }
                ids.push(self.via[a]);
                a = usize::from(self.parent[a]);
            }
            if a == b {
                self.cycles.push(stored_cycle(&ids));
            }
        }
    }

    fn extract_odd(&mut self, state: &SearchState, free: &[u64]) -> Option<()> {
        self.odd.clear();
        for (ci, &(ids, len)) in self.cycles.iter().enumerate() {
            let ids = &ids[..usize::from(len)];
            let odd_rhs = ids.iter().fold(false, |rhs, &id| {
                rhs ^ state.unsatisfied(self.edges[usize::from(id)].check)
            });
            if !odd_rhs {
                continue;
            }

            let mut raw = Prefix::<u16, MAX_SUPPORT>::new();
            for &id in ids {
                let edge = &self.edges[usize::from(id)];
                for &site in &edge.tail[..usize::from(edge.tail_len)] {
                    if sf_bit(free, usize::from(site)) != 0 {
                        raw.push(site);
                    }
                }
            }
            let used = raw.len();

            for i in 1..used {
                let site = raw[i];
                let mut j = i;
                while j > 0 && raw[j - 1] > site {
                    raw[j] = raw[j - 1];
                    j -= 1;
                }
                raw[j] = site;
            }

            let support = &mut self.supports[ci];
            let mut slen = 0usize;
            let mut i = 0usize;
            while i < used {
                let site = raw[i];
                let start = i;
                i += 1;
                while i < used && raw[i] == site {
                    i += 1;
                }
                if (i - start) & 1 != 0 {
                    support[slen] = site;
                    slen += 1;
                }
            }
            if slen == 0 {
                return None;
            }
            self.odd.push((slen as u8, ci as u16));
        }
        self.odd.sort_unstable();
        Some(())
    }

    fn charge(
        &mut self,
        state: &SearchState,
        dual: SfDual,
        base: i64,
        counts: &mut [i64; 5],
    ) -> i64 {
        self.slack_epoch = self.slack_epoch.wrapping_add(1);
        if self.slack_epoch == 0 {
            self.slack_stamp.fill(0);
            self.slack_epoch = 1;
        }
        let epoch = self.slack_epoch;
        let mut total = base;

        for &(len, ci) in &self.odd {
            let support = &self.supports[usize::from(ci)][..usize::from(len)];
            let mut delta = 4u8;
            for &site in support {
                let q = usize::from(site);
                if self.slack_stamp[q] != epoch {
                    let load = match dual {
                        SfDual::ProjectedD4 => {
                            sf_bit(&state.d4_scratch.b0, q)
                                + 2 * sf_bit(&state.d4_scratch.b1, q)
                                + 4 * sf_bit(&state.d4_scratch.b2, q)
                        }
                        SfDual::D2 => {
                            2 * (sf_bit(&state.load_ge1, q) + sf_bit(&state.load_ge2, q))
                        }
                    };
                    self.slack[q] = 4 - load;
                    self.slack_stamp[q] = epoch;
                }
                delta = delta.min(self.slack[q]);
                if delta == 0 {
                    break;
                }
            }
            if delta == 0 {
                continue;
            }

            total += i64::from(delta);
            for &site in support {
                let slack = &mut self.slack[usize::from(site)];
                let old = 4 - *slack;
                *slack -= delta;
                counts[usize::from(old)] -= 1;
                counts[usize::from(old + delta)] += 1;
            }
        }
        total
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn assess(
        &mut self,
        probe_ordinal: usize,
        code: &CsrCode,
        state: &SearchState,
        p_sel: usize,
        p_wt: usize,
        p_b: usize,
        nw: usize,
        probe_ran_d2: bool,
    ) -> Option<i64> {
        unsafe {
            stage_call!(state.host_isa(), assess(
                self,
                probe_ordinal,
                code,
                state,
                p_sel,
                p_wt,
                p_b,
                nw,
                probe_ran_d2
            ))
        }
    }
}

macro_rules! forest_kernels {
    ($tier:literal, $($tf:tt)*) => {
        $($tf)*
        #[cold]
        #[inline(never)]
        #[allow(unused_unsafe)]
        pub(super) unsafe fn prepare_reserved(
            sf: &mut ShortForestScratch,
            code: &CsrCode,
            state: &SearchState,
            nw: usize,
        ) -> bool {
            sf.vertices = 0;
            sf.edges.clear();
            sf.cycles.clear();
            sf.odd.clear();

            let d4 = &state.d4_scratch;
            if !state.d4_valid
                || code.max_row > MAX_TAIL_SF
                || code.n > usize::from(u16::MAX)
                || sf.site_to_vert.len() < code.n
                || sf.chk_stamp.len() < code.m
                || nw == 0
                || nw < code.n.div_ceil(64)
                || state.free_mask.len() < nw
                || d4.b0.len() < nw
                || d4.b1.len() < nw
                || d4.b2.len() < nw
            {
                return false;
            }

            let mut n = 0;
            for w in 0..nw {
                let mut bits = state.free_mask[w] & d4.b2[w];
                if bits & (d4.b0[w] | d4.b1[w]) != 0 {
                    return false;
                }
                while bits != 0 {
                    let site = (w << 6) + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if site >= code.n {
                        continue;
                    }
                    if n == MAX_VERTS_SF {
                        return false;
                    }
                    sf.vert_site[n] = site as u16;
                    n += 1;
                }
            }
            if n == 0 {
                return false;
            }

            sf.vertices = n;
            for (v, &site) in sf.vert_site[..n].iter().enumerate() {
                sf.site_to_vert[usize::from(site)] = v as u16;
            }
            sf.chk_epoch = sf.chk_epoch.wrapping_add(1);
            if sf.chk_epoch == 0 {
                sf.chk_stamp.fill(0);
                sf.chk_epoch = 1;
            }
            let epoch = sf.chk_epoch;
            for v in 0..n {
                let site = usize::from(sf.vert_site[v]);
                visit_checks(code, site, |check| {
                    if check >= code.m || sf.chk_stamp[check] == epoch {
                        return;
                    }
                    sf.chk_stamp[check] = epoch;
                    if let Some(edge) = make_edge(code, state, &sf.site_to_vert, check) {
                        sf.edges.push(edge);
                        if sf.edges.len() == 2 * MAX_EDGES_SF {
                            retain_best(&mut sf.edges);
                        }
                    }
                });
            }
            for &site in &sf.vert_site[..n] {
                sf.site_to_vert[usize::from(site)] = NIL;
            }
            retain_best(&mut sf.edges);
            sf.edges.sort_unstable_by_key(SfEdge::key);
            !sf.edges.is_empty()
        }

        $($tf)*
        #[cold]
        #[inline(never)]
        #[allow(clippy::too_many_arguments, unused_unsafe)]
        pub(super) unsafe fn assess(
            sf: &mut ShortForestScratch,
            probe_ordinal: usize,
            code: &CsrCode,
            state: &SearchState,
            p_sel: usize,
            p_wt: usize,
            p_b: usize,
            nw: usize,
            probe_ran_d2: bool,
        ) -> Option<i64> {
            if probe_ordinal >= SF_PROBE_LIMIT {
                return Some(0);
            }
            let rb = crate::protocols::w27_tjoin::rank2_budget(code.parity.even, p_wt, p_b)?;
            let sc = &state.d4_scratch;
            if sf.edges.is_empty()
                || sf.vertices == 0
                || nw == 0
                || nw < code.n.div_ceil(64)
                || state.free_mask.len() < nw
                || sc.b0.len() < nw
                || sc.b1.len() < nw
                || sc.b2.len() < nw
                || (probe_ran_d2 && (state.load_ge1.len() < nw || state.load_ge2.len() < nw))
            {
                return Some(0);
            }

            let limit = 4 * rb as i64;
            let d2 = if probe_ran_d2 {
                2 * state.completion_total
            } else {
                0
            };
            if d2 > limit {
                return None;
            }

            let mut d4 = sc.total;
            for &site in &state.selected_list[p_sel..] {
                let q = site as usize;
                let load = sf_bit(&sc.b0, q) + 2 * sf_bit(&sc.b1, q) + 4 * sf_bit(&sc.b2, q);
                d4 -= i64::from(load);
            }
            if d4 > limit {
                return None;
            }

            let free = &state.free_mask[..nw];
            sf.find_cycles(free);
            sf.extract_odd(state, free)?;
            let (mut c4, mut c2) = unsafe { counts(state, free, probe_ran_d2) };

            let q4 = sf.charge(state, SfDual::ProjectedD4, d4, &mut c4);
            if q4 > phi(rb, &c4) {
                return None;
            }
            let mut augmented = (q4 > d4).then_some(q4);
            if probe_ran_d2 {
                let q2 = sf.charge(state, SfDual::D2, d2, &mut c2);
                if q2 > phi(rb, &c2) {
                    return None;
                }
                if q2 > d2 {
                    augmented = Some(augmented.map_or(q2, |q| q.max(q2)));
                }
            }
            Some(augmented.unwrap_or(0))
        }
    };
}
stage_tiers!(count_kernel, forest_kernels);

#[cfg(test)]
pub(super) fn make_x_code(n: usize, hx: &[Vec<usize>], hz: &[Vec<usize>]) -> CsrCode {
    use qedist_core::code::{CSSCode, Sector};
    use qedist_core::lp::SectorProblem;

    let css = CSSCode::from_sparse(
        Some("w27_bs_test".into()),
        n,
        hx,
        hz,
        1,
        vec![],
        None,
        &[],
        &[],
        None,
    )
    .unwrap();
    let prob = SectorProblem::whole(&css, Sector::X, false);
    CsrCode::from_sector_problem(&prob).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(code: &CsrCode, state: &mut SearchState, site: usize) {
        state.block_site(code, site);
        state.flip_add(code, site, false);
    }

    fn set_d4(
        code: &CsrCode,
        state: &mut SearchState,
        total: i64,
        b0: u64,
        b1: u64,
        b2: u64,
    ) {
        assert_eq!(code.n_words, 1);
        state.d4_scratch.ensure_words(code.n_words);
        state.d4_scratch.b0[0] = b0;
        state.d4_scratch.b1[0] = b1;
        state.d4_scratch.b2[0] = b2;
        state.d4_scratch.total = total;
        state.d4_valid = true;
    }

    fn assert_single_odd(
        sf: &mut ShortForestScratch,
        state: &SearchState,
        cycle_len: u8,
        expected: &[u16],
    ) {
        sf.find_cycles(&state.free_mask[..1]);
        assert_eq!(sf.extract_odd(state, &state.free_mask[..1]), Some(()));
        assert_eq!(sf.odd.len(), 1);
        let (len, ci) = sf.odd[0];
        let ci = usize::from(ci);
        assert_eq!(sf.cycles[ci].1, cycle_len);
        assert_eq!(&sf.supports[ci][..usize::from(len)], expected);
    }

    #[test]
    fn hyperedges_skip_then_project_to_bridge_leaf_and_loop() {
        for k in [3usize, 4] {
            let mut first: Vec<usize> = (0..k).collect();
            first.push(4);
            let code = make_x_code(18, &[], &[first, vec![0, 1, 5]]);
            let mut state = SearchState::new(&code, 18);
            set_d4(&code, &mut state, 0, 0, 0, (1u64 << k) - 1);
            let mut sf = ShortForestScratch::new();
            assert!(sf.prepare(&code, &state, 1));
            assert!(sf.edges.iter().any(|e| usize::from(e.end_len) == k));

            sf.find_cycles(&state.free_mask[..1]);
            assert!(sf.cycles.is_empty());

            select(&code, &mut state, k - 1);
            if k == 4 {
                sf.find_cycles(&state.free_mask[..1]);
                assert!(sf.cycles.is_empty());
                state.block_site(&code, 2);
            }
            assert_single_odd(&mut sf, &state, 2, &[4, 5]);
            state.block_site(&code, 1);
            assert_single_odd(&mut sf, &state, 2, &[4, 5]);
            state.block_site(&code, 0);
            assert_single_odd(&mut sf, &state, 1, &[4]);

            state.block_site(&code, 4);
            sf.find_cycles(&state.free_mask[..1]);
            assert_eq!(sf.extract_odd(&state, &state.free_mask[..1]), None);
        }
    }

    #[test]
    fn rings_accept_five_and_six_and_discard_the_incomplete_seven_edge_path() {
        for len in [5usize, 6, 7] {
            let rows: Vec<Vec<usize>> = (0..len)
                .map(|i| {
                    let mut row = vec![i, (i + 1) % len, len + i];
                    row.sort_unstable();
                    row
                })
                .collect();
            let code = make_x_code(24, &[], &rows);
            let mut state = SearchState::new(&code, 24);
            set_d4(&code, &mut state, 0, 0, 0, (1u64 << len) - 1);
            let mut sf = ShortForestScratch::new();
            assert!(sf.prepare(&code, &state, 1));

            let mark = state.select_mark();
            select(&code, &mut state, len);
            let score = sf.assess(23, &code, &state, mark, 1, 3, 1, false);
            if len <= 6 {
                assert_eq!(score, Some(4));
                assert_eq!(sf.cycles.len(), 1);
                assert_eq!(usize::from(sf.cycles[0].1), len);
            } else {
                assert_eq!(score, Some(0));
                assert!(sf.cycles.is_empty());
            }
            assert_eq!(sf.assess(24, &code, &state, mark, 1, 3, 1, false), Some(0));
        }
    }

    #[test]
    fn positive_base_with_even_cycle_returns_zero() {
        let code = make_x_code(16, &[], &[vec![0, 1, 2], vec![0, 1, 3]]);
        let mut state = SearchState::new(&code, 16);
        select(&code, &mut state, 2);
        select(&code, &mut state, 3);
        set_d4(&code, &mut state, 4, 0, 0, 0b11);
        let mut sf = ShortForestScratch::new();
        assert!(sf.prepare(&code, &state, 1));
        let mark = state.select_mark();
        state.block_site(&code, 4);
        assert_eq!(sf.assess(0, &code, &state, mark, 2, 2, 1, false), Some(0));
        assert_eq!(sf.cycles.len(), 1);
        assert!(sf.odd.is_empty());
    }

    #[test]
    fn capacity_applies_without_a_cycle() {
        let rows = [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let code = make_x_code(18, &[], &rows);
        let mut state = SearchState::new(&code, 18);
        for site in [2, 5, 8, 9] {
            select(&code, &mut state, site);
        }
        let twos = (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7);
        set_d4(&code, &mut state, 8, 0, twos, 0b11);
        let mut sf = ShortForestScratch::new();
        assert!(sf.prepare(&code, &state, 1));
        let mark = state.select_mark();
        assert_eq!(sf.assess(0, &code, &state, mark, 4, 2, 1, false), Some(0));
        state.block_site(&code, 1);
        assert_eq!(sf.assess(1, &code, &state, mark, 4, 2, 1, false), None);
        assert!(sf.cycles.is_empty());
    }

    #[test]
    fn post_charge_capacity_is_independent_for_d4_and_d2() {
        let rows = [
            vec![0, 2],
            vec![0, 1, 3],
            vec![4, 5, 6],
            vec![7, 8],
            vec![9, 10],
        ];
        let code = make_x_code(20, &[], &rows);
        let mids = (1u64 << 4) | (1 << 5) | (1 << 7);

        for strong_d4 in [false, true] {
            for h in [0i64, 1] {
                let mut state = SearchState::new(&code, 20);
                for site in [3, 6, 8, 10] {
                    select(&code, &mut state, site);
                }
                let extra = (h as u64) << 9;
                if strong_d4 {
                    set_d4(&code, &mut state, 10 + h, mids | extra, mids, 0b11);
                } else {
                    set_d4(&code, &mut state, 4, 0, 0, 0b11);
                }
                let mut sf = ShortForestScratch::new();
                assert!(sf.prepare(&code, &state, 1));
                let mark = state.select_mark();
                select(&code, &mut state, 0);
                state.block_site(&code, 1);

                if strong_d4 {
                    let result = sf.assess(0, &code, &state, mark, 5, 3, 1, false);
                    assert_eq!(result, if h == 0 { Some(10) } else { None });
                } else {
                    assert_eq!(sf.assess(0, &code, &state, mark, 5, 3, 1, false), Some(4));
                    state.load_ge1 = vec![mids | extra].into();
                    state.load_ge2 = vec![0u64].into();
                    state.completion_total = 2 + h;
                    let result = sf.assess(1, &code, &state, mark, 5, 3, 1, true);
                    assert_eq!(result, if h == 0 { Some(8) } else { None });

                    // D2 has RHS 6 and zero augmentation; unaugmented parent D4 (`10`) must NOT leak!
                    set_d4(&code, &mut state, 10, mids, mids, 0b11);
                    state.load_ge1[0] = (1 << 4) | (1 << 5) | (1 << 7);
                    state.load_ge2[0] = 0;
                    state.completion_total = 2;
                    // Force D4 slack on `2` to 0 so D4 gets 0 augmentation (`q4 == 10`), while D2 gets `+4` (`q2 = 8 > 4`).
                    state.d4_scratch.b2[0] |= 1 << 2;
                    assert_eq!(sf.assess(2, &code, &state, mark, 5, 3, 1, true), Some(8));
                }
            }
        }
    }

    #[test]
    fn shortest_support_first_charges_two_singletons_and_moves_the_bins() {
        let code = make_x_code(16, &[], &[vec![0, 1]]);
        let mut state = SearchState::new(&code, 16);
        set_d4(&code, &mut state, 0, 0, 0, 0);
        let mut sf = ShortForestScratch::new();
        sf.reserve_for(&code);
        sf.supports[0][..2].copy_from_slice(&[0, 1]);
        sf.supports[1][0] = 0;
        sf.supports[2][0] = 1;
        sf.odd.extend([(2, 0), (1, 1), (1, 2)]);
        sf.odd.sort_unstable();

        let (mut counts, _) = initial_counts(&state, &state.free_mask[..1], false);
        let before = counts;
        assert_eq!(sf.charge(&state, SfDual::ProjectedD4, 0, &mut counts), 8);
        assert_eq!(counts, [before[0] - 2, 0, 0, 0, 2]);
    }

    #[test]
    fn priority_retains_an_unsatisfied_bridge_past_512_satisfied_leaves() {
        let leaf = SfEdge {
            check: 0,
            ends: [0, NIL, NIL, NIL],
            end_len: 1,
            pair: [NIL; 2],
            link: [NIL; 2],
            tail: [0; MAX_TAIL_SF],
            tail_len: 1,
            satisfied: true,
        };
        let mut edges: Vec<_> = (0..600).map(|check| SfEdge { check, ..leaf }).collect();
        edges.push(SfEdge {
            check: 600,
            ends: [0, 1, NIL, NIL],
            end_len: 2,
            satisfied: false,
            ..leaf
        });
        retain_best(&mut edges);
        assert_eq!(edges.len(), MAX_EDGES_SF);
        assert!(edges.iter().any(|edge| edge.check == 600));
    }

    #[test]
    fn counts_match_with_overlapping_planes_and_every_vector_tail() {
        use crate::protocols::w25_lift4::checked_tiers;

        let code = make_x_code(16, &[], &[vec![0, 1]]);
        let mut s = SearchState::new(&code, 16);
        const N: usize = 18;
        s.d4_scratch.ensure_words(N);
        s.load_ge1 = vec![0; N].into();
        s.load_ge2 = vec![0; N].into();
        let mut free = [0u64; N];

        for w in 0..N {
            free[w] = 0xfedc_ba98_7654_3211u64.rotate_left(w as u32);
            s.d4_scratch.b0[w] = 0xdead_beef_0123_ffffu64.rotate_left(w as u32);
            s.d4_scratch.b1[w] = 0x5555_3333_aaaa_ccccu64.rotate_right(w as u32);
            s.d4_scratch.b2[w] = 0xf0f0_ffff_1234_ffffu64.rotate_left((3 * w) as u32);
            s.load_ge1[w] = s.d4_scratch.b1[w];
            s.load_ge2[w] = s.d4_scratch.b2[w];
        }

        for isa in checked_tiers() {
            for len in 0..=N {
                for ran in [false, true] {
                    let expected = initial_counts(&s, &free[..len], ran);
                    let got = unsafe { stage_call!(isa, counts(&s, &free[..len], ran)) };
                    assert_eq!(got, expected);
                }
            }
        }
    }

    #[test]
    fn prepare_and_repeated_assess_match_full_scalar_scratch() {
        use crate::protocols::w25_lift4::checked_tiers;
        use crate::simd::IsaLevel;

        let rows: Vec<Vec<usize>> = (0..6)
            .map(|i| {
                let mut row = vec![i, (i + 1) % 6, 6 + i];
                row.sort_unstable();
                row
            })
            .collect();
        let code = make_x_code(24, &[], &rows);

        for isa in checked_tiers() {
            let mut s = SearchState::new(&code, 24);
            set_d4(&code, &mut s, 0, 0, 0, 0x3f);
            s.load_ge1 = vec![0u64].into();
            s.load_ge2 = vec![0u64].into();
            s.completion_total = 0;

            let mut a = ShortForestScratch::new();
            let mut b = ShortForestScratch::new();
            a.chk_epoch = u32::MAX;
            b.chk_epoch = u32::MAX;
            a.slack_epoch = u32::MAX;
            b.slack_epoch = u32::MAX;

            s.isa_level = IsaLevel::Scalar;
            let pa = a.prepare(&code, &s, 1);
            s.isa_level = isa;
            let pb = b.prepare(&code, &s, 1);
            assert!(pa);
            assert_eq!(pa, pb);
            assert_eq!(a, b);

            let mark = s.select_mark();
            select(&code, &mut s, 6);
            for ordinal in 0..=SF_PROBE_LIMIT {
                if ordinal == 8 {
                    s.block_site(&code, 1);
                }
                let ran = ordinal % 2 == 1;
                s.isa_level = IsaLevel::Scalar;
                let ra = a.assess(ordinal, &code, &s, mark, 1, 3, 1, ran);
                s.isa_level = isa;
                let rb = b.assess(ordinal, &code, &s, mark, 1, 3, 1, ran);
                assert_eq!(ra, rb);
                assert_eq!(a, b);
                for (ids, len) in &b.cycles {
                    assert!(ids[usize::from(*len)..].iter().all(|&id| id == 0));
                }
            }

            // A failing prepare clears the same fields on both previously used objects.
            s.d4_valid = false;
            s.isa_level = IsaLevel::Scalar;
            let ra = a.prepare_reserved(&code, &s, 1);
            s.isa_level = isa;
            let rb = b.prepare_reserved(&code, &s, 1);
            assert!(!ra);
            assert_eq!(ra, rb);
            assert_eq!(a, b);
        }
    }
}
