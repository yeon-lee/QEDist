//! Cache-resident flat CSR incidence representation of a single-sector search problem.

use qedist_core::algebra::{BitVec, F2Basis, KernelParity};
use qedist_core::lp::SectorProblem;

/// Compact AoS sparse check-row chunk (`10/16 B`, L1-resident for packed high-weight large-`n` codes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RowChunk {
    pub mask: u64,
    pub word: u16,
}

/// Flat CSR incidence representation optimized for L1/L2 cache locality.
#[derive(Clone, Debug)]
pub struct CsrCode {
    pub label: String,
    pub n: usize,
    pub m: usize,
    pub g: usize,
    pub n_words: usize,
    pub m_words: usize,
    pub max_row: usize,
    pub max_deg: usize,
    /// True iff every check row has weight <= 64 (enables zero-indirection single-word fast path).
    pub single_word_checks: bool,
    /// Dense bitboard stride in u64 words (`4`, `8`, `12`, `16`, `24`, `32`, or AVX-512 `40`; `0` for sparse).
    pub dense_w: usize,
    /// Padded word count for worker bitboards (`n_words.max(dense_w).max(((n + 1) + 63) / 64)`),
    /// always including sentinel bit index `n` (permanently `0` in `free_mask`, `Cond W7-HW-1`).
    pub bitboard_words: usize,

    /// Check -> qubits CSR (`hr[row]` is `hr_cols[hr_off[row]..hr_off[row+1]]`, sorted ascending).
    pub hr_off: Vec<u32>,
    pub hr_cols: Vec<u32>,
    /// Compact `u16` check -> qubits CSR (halves L1d footprint when `n <= 65535`, `#121` Pillar 5).
    pub hr_cols_u16: Vec<u16>,
    pub has_u16_hr: bool,
    /// Wave 7/8 `W7-C1`/`W8-C3` (`Cond W7-HW-1`, `Cond W8-HW-3b`): L1d-resident fixed-stride sentinel-padded `u16`
    /// check tables (`8` = `16 B/row` for `<=8`, `10` = `20 B/row` for `9..=10`, `12` = `24 B/row` for `11..=12`, `0` else).
    /// Always built even when `dense_w == 40` so AVX2/scalar fallback stays zero-STLF fast!
    pub hr_fixed_slot: u8,
    pub hr_fixed8: Vec<[u16; 8]>,
    pub hr_fixed10: Vec<[u16; 10]>,
    pub hr_fixed12: Vec<[u16; 12]>,
    /// Wave PP-4 (`+s18fdeg`, `handoff_astra_pp4 §1.1`): L1d-hot fixed-degree qubit -> checks
    /// tables (`m <= 1792`, sentinel = `m as u16`; empty when `m > 1792 || max_deg > 5`).
    pub vc_fixed4: Vec<[u16; 4]>,
    pub vc_fixed5: Vec<[u16; 5]>,

    /// Dense padded row bitmasks (`m * dense_w` u64s) when `dense_w > 0`.
    pub dense_row_bits: Vec<u64>,

    /// Sparse word-chunked check bitmasks (`row_chunk_off[row]..row_chunk_off[row+1]`).
    pub row_chunk_off: Vec<u32>,
    pub row_chunk_word: Vec<u32>,
    /// Tight 2-byte SoA word index (`#177` §3.2: 10 B/chunk instead of 16 B padded AoS!).
    pub row_chunk_word_u16: Vec<u16>,
    pub row_chunk_mask: Vec<u64>,
    /// Legacy AoS `RowChunk` array (kept empty to save L1/L2; use tight SoA `row_chunk_words_u16`/`masks`).
    pub row_chunks: Vec<RowChunk>,
    pub use_chunks: bool,
    /// Wave 31 `W31-K2`: `true` iff compact `10 B/chunk` `RowWords` SoA (`row_chunk_word_u16` + `row_chunk_mask`)
    /// is populated and `8 <= n_words <= 64` (ready for sparse masked row fill/xor & dirty-word emission).
    pub has_sparse_rw: bool,

    /// Unified 4-byte packed variable->check CSR for `single_word_checks`:
    /// each entry is `(check_row << 6) | bit_pos_in_check`.
    /// Replaces separate `vc` + `edges` in L1d (4 B/edge instead of 16 B/edge!).
    pub vc_off: Vec<u32>,
    pub var_checks_packed: Vec<u32>,
    /// Qubit -> checks CSR (also kept for general/protocol callers and multi-word checks).
    pub vc_rows: Vec<u32>,

    /// Stabilizer -> qubits CSR (`gr[row]`).
    pub gr_off: Vec<u32>,
    pub gr_cols: Vec<u32>,
    pub max_stab_wt: usize,
    /// Precomputed initial signed slack `floor(weight(g_r) / 2)` for zero-chase `flip()`.
    /// Coset violation iff `stab_slack[row] < 0`; saturated iff `stab_slack[row] == 0`.
    pub stab_init_slack: Vec<i16>,
    /// Wave 11 default (`W9-INT3` dynamic gate, `+4.5%` GM on `n > 1,024` giants):
    /// compact `i8` initial slack when `g >= 512 && max_stab_wt <= 250`.
    pub stab_init_slack_i8: Vec<i8>,
    pub has_slack_i8: bool,

    /// Qubit -> stabilizers CSR (`vg[site]`).
    pub vg_off: Vec<u32>,
    pub vg_rows: Vec<u32>,

    /// Multi-word availability word offsets per check (`avail_off[row]..avail_off[row+1]`).
    pub avail_off: Vec<u32>,
    /// Initial availability bitmasks (all bits set for each check's support positions).
    pub initial_available: Vec<u64>,
    /// Wave 10 default (`W9-INT2` winner, `+2.1%` GM / `+7.2%` PK-B3): compact `u8` availability masks (`max_row <= 8`).
    pub has_avail_u8: bool,
    pub initial_available_u8: Vec<u8>,
    /// `W25-CPU-Deep-Final` Module `M5` (`G08`): compact `u16` availability masks (`9 <= max_row <= 16`, `-6m` B/worker!).
    pub has_avail_u16: bool,
    pub initial_available_u16: Vec<u16>,
    /// Initial `free_mask` (`bitboard_words` u64s with bits `0..n` set to 1, trailing bits 0).
    pub initial_free_mask: Vec<u64>,
    /// Number of sites already blocked in `initial_free_mask` (enables O(1) `S6a` skip guard).
    pub initial_blocked: usize,

    /// Flat edge list per qubit for multi-word `block`/`unblock` (`!single_word_checks`).
    pub edge_off: Vec<u32>,
    pub edge_word: Vec<u32>,
    pub edge_mask: Vec<u64>,

    /// Raw bit-packed check rows (for independent witness kernel verification).
    pub check_rows: Vec<BitVec>,
    /// Echelon basis of stabilizer row space (for exact nontriviality check on `sw == 0`).
    pub stab_basis: F2Basis,
    /// Even-kernel parity certificate.
    pub parity: KernelParity,
    /// Symmetry root representatives (already filtered by `>= anchor_site`).
    pub root_reps: Vec<usize>,
    /// Verified symmetry generators (including block-cyclic shift if `period > 1`, for `A1a/b`).
    pub generators: Vec<Vec<usize>>,
    /// Joint orbit representative for every qubit `0..n` (for `A1a` full earlier-orbit blocking).
    pub site_orbit_rep: Vec<usize>,
    /// LP anchor site (0 for standard CSS profile).
    pub anchor_site: usize,
    /// Wave 19 `Theorem W19-A1` (`Cond W19-A1b`): true iff this `anchor_site == 0` problem
    /// was promoted from a single-anchor-orbit `A5` anchor subproblem (`root_reps = vec![0]`).
    pub is_anchor_subproblem: bool,

    /// Deterministic SplitMix64 Zobrist hash per check row (`0..m`) and XOR column hash per qubit
    /// (`col_syn_hash[q] = XOR_{r in vc[q]} check_hash[r]`) for O(1) incremental `state.syn_hash` (`A3`).
    pub check_hash: Vec<u64>,
    pub col_syn_hash: Vec<u64>,

    /// Transposed dual-logical columns `{L_1..L_k}` of `ker(H_stab) / row(H_chk)` (`#121` Pillar 3,
    /// `Cond W5-HW-3`): enables `~10 ns` exact nontriviality check at `sw == 0` when `1 <= k <= 256`.
    pub dual_k: usize,
    pub dual_k_words: usize,
    pub dual_col_u64: Vec<u64>,
    pub dual_col_words: Vec<u64>,
    /// Wave 13 `W13-A1` (`Cond W13-A1-1/2/9d`): row-major dense dual-logical bitboards
    /// (`dual_k * n_words`, strictly guarded on `g > 0 && 1 <= dual_k <= 256` with exact full rank),
    /// 100% exact transpose of `dual_col_u64` (built from deterministic sparse BFS-ribbon `dual_logicals`).
    pub dual_rows_dense: Vec<u64>,

    /// Protocol `S11d` (`#123` §20.3): top-8 overlapping checks `j != r` with `|H_r ∩ H_j| >= 2`.
    pub overlap_off: Vec<u32>,
    pub overlap_checks: Vec<u32>,
    pub has_check_overlaps: bool,

    /// Wave 6 (`#177` §3.4 #5, `Cond W6-HW-3`): conservative minimum stabilizer slack accounting for `S2`
    /// even-stabilizer threshold (`min_g floor(wt(g)/2) - 1`). At `wt < min_stab_slack`, stabilizer
    /// saturation is impossible (`S1a` skips `vg(v)` checks!).
    pub min_stab_slack: usize,

    /// Wave 6 `W6-G` (`A9a`, `#177` §4.2): disjoint `C_P`-quotient mod-2 block parity state (`<= 64` blocks).
    pub a9_active: bool,
    pub a9_num_blocks: u8,
    pub a9_block_of: Vec<u8>,

    /// Wave 9 `W9-A2` (`A11-Span`) & Wave 11 `W11-A2` (`A11-v2`, `Cond W11-A2-1..7c`):
    /// immutable pre-`S2` stabilizer tables (`16 B` cache-aligned `a11_gr8`, `0 B` when gated off).
    pub a11_active: bool,
    pub a11_v2_mode: bool,
    pub a11_gr8: Vec<[u16; 8]>,
    pub a11_wt: Vec<u8>,
    pub a11_vg_off: Vec<u32>,
    pub a11_vg_rows: Vec<u16>,

    /// Wave 20 `W20-A11-Tri` (`#924`/`#925`, `Thm W20-A4.1`): `w <= 6` 3-plaquette weight-`7..12`
    /// sums (`0 B` when gated off on `w >= 7`), pure strict weight-drop (`2*ov > w`) check.
    pub a11_tri_active: bool,
    /// Wave 25B `G03a` (`HalfBank` `2*ov == w` saturation blocking on `w <= 6` full-search coset).
    pub a11_tri_sat_active: bool,
    pub a11_tri_first_half: u8,
    pub a11_tri_rows: Vec<[u16; 12]>,
    pub a11_tri_wt: Vec<u8>,
    pub a11_tri_vg_off: Vec<u32>,
    pub a11_tri_vg_rows: Vec<u16>,

    /// Wave 20 `W20-C1f` (`#924`/`#925`/`#932`): irregular column-degree ceiling (`deg == max_deg` mask,
    /// unlocks `sw > budget * second_max_deg` on `996/994/972` suffix orbits in `~2` cycles!).
    pub has_irregular_deg: bool,
    pub second_max_deg: usize,
    pub deg_max_mask: Vec<u64>,

    /// Wave 20 `W20-A1` + `W20-S87` (`#914`/`#916`/`#917`/`#919`/`#925`):
    /// Post-A8 exact orbit-parity quotient tables (`2 <= num_orbits <= 64`, `2 <= K <= 16`,
    /// `row_basis`-verified, `s87_covers_all_n` complete partition `Cond W20-S87-6`).
    pub s87_active: bool,
    pub s87_covers_all_n: bool,
    pub s87_k_groups: u8,
    pub s87_is_coupled_pairs: bool,
    pub s87_group_of: Vec<u8>,
    pub s87_group_mask: Vec<u64>,
    pub s87_ker_len: u16,
    pub s87_ker_masks: Box<[u32]>,
    /// Wave 29 `BB-Quotient32` (`+bbc2`): certified equations in `row(H_X) \cap span(Fibers)`.
    pub s87_parity_rows: [u32; 16],
    pub s87_parity_len: u8,
    pub s87_wide_active: bool,
    /// Wave 29 `BB-AnchorCoset.1` (`+bbc2`): startup-certified complement logical absence `<= cutoff`.
    pub anchor_coset_certified: bool,
    pub anchor_coset_cutoff: usize,
    /// Wave 29 `BB-FibQuot64.1` (`+bbc3`/`+bbbr`): startup-verified `K <= 64` fiber-quotient table.
    pub(crate) w29_fib64: Option<std::sync::Arc<crate::protocols::w29_bb_fib64::Fib>>,
    /// Wave 29 `BB-FibSchur.1` (`+bbschur`): startup-verified `48`-row `FibQuot64 + Pure-Half` Schur bank.
    pub(crate) w29_bb_bank: Option<std::sync::Arc<crate::protocols::w29_bb_fib64::BbBank>>,
    /// Disjoint post-A8 qubit orbits `0..cpm_num_orbits` (`2..=16`, else `0`) for `#[cold]` `Astra-CPM`.
    pub cpm_orbit_of: Vec<u8>,
    pub cpm_num_orbits: u8,
    /// Wave 25 `#02` (`out02_s76_cliff_branch.md`): auto-detected 4-cycle exact local repair-distance `D_q`
    /// (`0 B` on girth-6 codes like `994`, guarded `n <= 1024 && max_row < 9 && max_col_deg <= 6`).
    pub w25_nbhd: W25Neighborhood,
    /// Wave 25 `#04` (`w25_lift4.rs`): eagerly built 4-check `F_2^4` motif index (`n <= 4096 && m <= 1500`).
    pub w25_lift4_idx: crate::protocols::w25_lift4::Index,
    /// Wave 25 `#05` (`out05_cpm_coset_a8.md`, `Cond W25-INT-07/08`): full-search `A8`-safe 2-row
    /// stabilizer strict-drop & saturation-blocking index (`0 B` when inactive).
    pub w25_strict: W25StrictStabPairs,
    /// Wave 25B `G03b`: true iff every qubit has `col_deg == 3` and every check has `row_len == 6` (`m <= 65535`).
    pub is_uniform_deg3_w6: bool,
    /// Wave 25B `G02a`: static top-`K` short pair-XORs for `max_row in 9..=10` (`0 B` when inactive).
    pub w25b_hx_pairs: crate::protocols::w25b_w10_lp::W25DerivedHxPairs,
    /// Wave 25B `G05b`: `B = 2` subgroup-coset `QuotientCut` post-pack catalogue (`0 B` when inactive).
    pub w25b_quotient: crate::protocols::w25b_w10_lp::W25bQuotientCuts,
    /// Wave 28 `W28-5c` (`w28_r3b_coset`): floor-half composite 2/3-row stabilizer bank (`0 B` when inactive).
    pub w28_comp: W28CompStabBank,
    /// Addendum 18o (`+g6rc` / `+g6sc`): per-qubit greedy maximal subset of incident checks intersecting
    /// pairwise ONLY at `q` (`(c1 \ {q}) ∩ (c2 \ {q}) == ∅`; 100% of `vc(q)` on girth-6 codes!).
    pub g6rc_off: Vec<u32>,
    pub g6rc_checks: Vec<u32>,
    pub g6rc_min_disj_deg: u8,
}

/// Wave 25 `#02` (`out02_s76_cliff_branch.md` lines 88–186): auto-detected 4-cycle exact local repair distance.
#[derive(Clone, Debug, Default)]
pub struct W25Neighborhood {
    pub has_four_cycle: bool,
    pub local_repair_cost: Vec<[u8; 64]>,
}

impl W25Neighborhood {
    pub fn build<I>(ncols: usize, max_row: usize, rows: impl Fn(usize) -> I) -> Self
    where
        I: Iterator<Item = usize>,
    {
        let mut by_row: Vec<Vec<usize>> = Vec::new();
        // Wave 27 `W27-P3f` (`out_w27j §3`): widen to `ncols <= 5632 && max_row <= 10` (`<= 352 KiB`),
        // retaining per-column `bit < 6` degree guard (A/B tie-break remains separately gated in `s14.rs`).
        let mut can_cache = ncols <= 5632 && max_row <= 10;

        for q in 0..ncols {
            for (bit, r) in rows(q).enumerate() {
                can_cache &= bit < 6;
                if r >= by_row.len() {
                    by_row.resize_with(r + 1, Vec::new);
                }
                by_row[r].push(q);
            }
        }

        let mut seen_from = vec![usize::MAX; ncols];
        let has_four_cycle = 'detect: {
            for q in 0..ncols {
                for r in rows(q) {
                    for &p in &by_row[r] {
                        if p <= q {
                            continue;
                        }
                        if seen_from[p] == q {
                            break 'detect true;
                        }
                        seen_from[p] = q;
                    }
                }
            }
            false
        };

        if !has_four_cycle || !can_cache {
            return Self {
                has_four_cycle,
                local_repair_cost: Vec::new(),
            };
        }

        let mut local_repair_cost = Vec::with_capacity(ncols);
        let mut projection = vec![0u8; ncols];
        let mut touched = Vec::new();

        for q in 0..ncols {
            let mut degree = 0;
            for (bit, r) in rows(q).enumerate() {
                degree = bit + 1;
                for &p in &by_row[r] {
                    if p == q {
                        continue;
                    }
                    if projection[p] == 0 {
                        touched.push(p);
                    }
                    projection[p] |= 1u8 << bit;
                }
            }

            let mut generators = 0u64;
            for p in touched.drain(..) {
                generators |= 1u64 << projection[p];
                projection[p] = 0;
            }

            let size = 1usize << degree;
            let mut dist = [u8::MAX; 64];
            dist[0] = 0;
            while generators != 0 {
                let mask = generators.trailing_zeros() as usize;
                generators &= generators - 1;
                let previous = dist;
                for x in 0..size {
                    dist[x] = previous[x].min(previous[x ^ mask].saturating_add(1));
                }
            }
            local_repair_cost.push(dist);
        }

        Self {
            has_four_cycle,
            local_repair_cost,
        }
    }
}

/// Wave 25 `#05` (`out05_cpm_coset_a8.md` + `w25_alg_synthesis_carbon.md §2.2`):
/// `O(1)` slack-filtered 2-row stabilizer strict-drop & saturation-blocking index.
#[derive(Clone, Debug, Default)]
pub struct W25StrictStabPairs {
    pub active: bool,
    pub raw_half: Vec<u8>,
    pub raw_odd: Vec<u8>,
    pub raw_rows: Vec<Vec<u16>>,
    pub raw_vg_off: Vec<u32>,
    pub raw_vg_rows: Vec<u16>,
    pub pair_adj_off: Vec<u32>,
    /// `(g2, p = |g1 ∩ g2|, cap = |g1 ^ g2| / 2)`
    pub pair_adj: Vec<(u16, u8, u8)>,
}

impl W25StrictStabPairs {
    #[inline(always)]
    pub fn vg(&self, site: usize) -> &[u16] {
        if !self.active || site + 1 >= self.raw_vg_off.len() {
            return &[];
        }
        let s = unsafe { *self.raw_vg_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.raw_vg_off.get_unchecked(site + 1) } as usize;
        unsafe { self.raw_vg_rows.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn pair_adj(&self, g1: usize) -> &[(u16, u8, u8)] {
        if !self.active || g1 + 1 >= self.pair_adj_off.len() {
            return &[];
        }
        let s = unsafe { *self.pair_adj_off.get_unchecked(g1) } as usize;
        let e = unsafe { *self.pair_adj_off.get_unchecked(g1 + 1) } as usize;
        unsafe { self.pair_adj.get_unchecked(s..e) }
    }
}

/// Wave 28 `W28-5c` (`w28_r3b_coset`): single mined 2/3-row composite stabilizer with floor-half cap
/// (`|e ∩ z| <= floor(|z|/2)` for both even and odd `|z|`, zero coordinate-order tie-break).
#[derive(Clone, Copy, Debug)]
pub struct W28CompRow {
    pub sites: [u16; 16],
    pub len: u8,
    pub cap: u8,
}

/// Wave 28 `W28-5c` (`w28_r3b_coset`): pre-`S2` mined composite stabilizer bank (`0 B` when inactive).
#[derive(Clone, Debug, Default)]
pub struct W28CompStabBank {
    pub active: bool,
    pub min_cap: u8,
    pub rows: Vec<W28CompRow>,
    pub init_caps: Vec<i8>,
    pub vg_off: Vec<u32>,
    pub vg_rows: Vec<u16>,
}

impl W28CompStabBank {
    #[inline(always)]
    pub fn vg(&self, site: usize) -> &[u16] {
        if !self.active || site + 1 >= self.vg_off.len() {
            return &[];
        }
        let s = unsafe { *self.vg_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.vg_off.get_unchecked(site + 1) } as usize;
        unsafe { self.vg_rows.get_unchecked(s..e) }
    }
}

impl CsrCode {
    pub fn from_sector_problem(prob: &SectorProblem) -> Result<Self, String> {
        Self::from_sector_problem_w29(prob, false)
    }

    /// Wave 29 BB-Track #1 (`+bbc`): lifts `DENSE_W = 32` check cap `900 -> 1024` (unlocking
    /// `4`-ZMM `DENSE_W = 32` on `bb_2016_w6`) strictly when `w29_bb_canon == true`.
    pub fn from_sector_problem_w29(prob: &SectorProblem, w29_bb_canon: bool) -> Result<Self, String> {
        let n = prob.n;
        let m = prob.checks.len();
        let g = prob.stabilizers.len();
        let n_words = (n + 63) / 64;
        let m_words = (m + 63) / 64;

        // Wave 7/8/12 `W7-C3` + `W8-C3` + `W12-CPU-1`:
        // DENSE_W = 4..16 (all protocols), W6+ 24/32, AVX-512 hybrid 40 & 48 (`n < 48 * 64` for sentinel bit 0!).
        let m32_cap = if w29_bb_canon { 1024 } else { 900 };
        let m40_cap = if w29_bb_canon { 1280 } else { 1024 };
        let dense_w = if n_words <= 4 {
            4
        } else if n_words <= 8 {
            8
        } else if n_words <= 12 && m <= 512 {
            12
        } else if n_words <= 16 && m <= 512 {
            16
        } else if n_words <= 24 && m <= 768 {
            24
        } else if n_words <= 32 && m <= m32_cap {
            32
        } else if n_words <= 40 && m <= m40_cap {
            40
        } else if n_words <= 48 && m <= 1536 && n < 48 * 64 {
            48
        } else {
            0
        };
        // `Cond W7-HW-1`: pad `bitboard_words` to ALWAYS cover sentinel bit index `n` (permanently `0`)!
        let sentinel_words = ((n + 1) + 63) / 64;
        let bitboard_words = n_words.max(dense_w).max(sentinel_words);

        let mut hr_off = Vec::with_capacity(m + 1);
        let mut hr_cols = Vec::new();
        let mut dense_row_bits = if dense_w > 0 {
            vec![0u64; m * dense_w]
        } else {
            Vec::new()
        };
        let mut row_chunk_off = Vec::with_capacity(m + 1);
        let mut row_chunk_word = Vec::new();
        let mut row_chunk_mask = Vec::new();
        let mut vc_deg = vec![0u32; n];
        // Wave 25B `G11-4`: compute `max_row` & `single_word_checks` upfront -> build avail arrays ONCE!
        let max_row = prob.checks.iter().map(|r| r.weight()).max().unwrap_or(0);
        let single_word_checks = max_row <= 64 && m < (1 << 26);

        let mut avail_off = Vec::with_capacity(m + 1);
        let mut initial_available = Vec::with_capacity(if single_word_checks { m } else { m * 2 });
        let mut per_site_edges: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n];

        for (row_idx, row) in prob.checks.iter().enumerate() {
            let sup = row.support();
            let deg = sup.len();
            hr_off.push(hr_cols.len() as u32);
            row_chunk_off.push(row_chunk_word.len() as u32);
            if dense_w > 0 {
                let dst = &mut dense_row_bits[row_idx * dense_w..row_idx * dense_w + n_words];
                dst.copy_from_slice(row.words());
            }
            for (wi, &w_mask) in row.words().iter().enumerate() {
                if w_mask != 0 {
                    row_chunk_word.push(wi as u32);
                    row_chunk_mask.push(w_mask);
                }
            }
            if single_word_checks {
                avail_off.push(row_idx as u32);
                let mask = if deg == 64 {
                    !0u64
                } else if deg == 0 {
                    0u64
                } else {
                    (1u64 << deg) - 1
                };
                initial_available.push(mask);
                for (pos, &site) in sup.iter().enumerate() {
                    hr_cols.push(site as u32);
                    vc_deg[site] += 1;
                    per_site_edges[site].push((row_idx as u32, 1u64 << pos));
                }
            } else {
                let base_word = initial_available.len() as u32;
                avail_off.push(base_word);
                let mut first = 0;
                while first < deg {
                    let count = (deg - first).min(64);
                    let mask = if count == 64 {
                        !0u64
                    } else {
                        (1u64 << count) - 1
                    };
                    initial_available.push(mask);
                    first += 64;
                }
                for (pos, &site) in sup.iter().enumerate() {
                    hr_cols.push(site as u32);
                    vc_deg[site] += 1;
                    let w = base_word + (pos >> 6) as u32;
                    let mask = 1u64 << (pos & 63);
                    per_site_edges[site].push((w, mask));
                }
            }
        }
        hr_off.push(hr_cols.len() as u32);
        row_chunk_off.push(row_chunk_word.len() as u32);
        avail_off.push(if single_word_checks {
            m as u32
        } else {
            initial_available.len() as u32
        });

        // Build initial_free_mask (`bitboard_words` u64s; bits `0..n` = 1, trailing = 0).
        let mut initial_free_mask = vec![0u64; bitboard_words];
        for wi in 0..n_words {
            initial_free_mask[wi] = !0u64;
        }
        let rem = n % 64;
        if rem != 0 && n_words > 0 {
            initial_free_mask[n_words - 1] = (1u64 << rem) - 1;
        }

        // Build vc CSR and unified 4-byte `var_checks_packed`.
        let mut vc_off = Vec::with_capacity(n + 1);
        let mut max_deg = 0usize;
        let mut total_vc = 0u32;
        for &d in &vc_deg {
            vc_off.push(total_vc);
            total_vc += d;
            if (d as usize) > max_deg {
                max_deg = d as usize;
            }
        }
        vc_off.push(total_vc);
        let mut vc_rows = vec![0u32; total_vc as usize];
        let mut var_checks_packed = if single_word_checks {
            vec![0u32; total_vc as usize]
        } else {
            Vec::new()
        };
        let mut vc_cur = vc_off[..n].to_vec();
        for row_idx in 0..m {
            let start = hr_off[row_idx] as usize;
            let end = hr_off[row_idx + 1] as usize;
            for (pos, &site) in hr_cols[start..end].iter().enumerate() {
                let s = site as usize;
                let dst = vc_cur[s] as usize;
                vc_rows[dst] = row_idx as u32;
                if single_word_checks {
                    var_checks_packed[dst] = ((row_idx as u32) << 6) | (pos as u32);
                }
                vc_cur[s] += 1;
            }
        }
        const VC_FIXED_MAX_M: usize = 1792;
        fn build_vc_fixed<const D: usize>(
            n: usize,
            m: usize,
            single_word_checks: bool,
            vc_off: &[u32],
            vc_rows: &[u32],
            var_checks_packed: &[u32],
        ) -> Vec<[u16; D]> {
            let dummy = u16::try_from(m).expect("m <= 1792 fits u16");
            let mut table = Vec::with_capacity(n);
            for q in 0..n {
                let s = vc_off[q] as usize;
                let e = vc_off[q + 1] as usize;
                let mut row = [dummy; D];
                if single_word_checks {
                    for (j, &v) in var_checks_packed[s..e].iter().enumerate() {
                        let c = (v >> 6) as u16;
                        debug_assert!(c < dummy);
                        row[j] = c;
                    }
                } else {
                    for (j, &v) in vc_rows[s..e].iter().enumerate() {
                        let c = v as u16;
                        debug_assert!(c < dummy);
                        row[j] = c;
                    }
                }
                table.push(row);
            }
            table
        }
        let (vc_fixed4, vc_fixed5) = if m <= VC_FIXED_MAX_M && max_deg <= 4 {
            (
                build_vc_fixed::<4>(n, m, single_word_checks, &vc_off, &vc_rows, &var_checks_packed),
                Vec::new(),
            )
        } else if m <= VC_FIXED_MAX_M && max_deg == 5 {
            (
                Vec::new(),
                build_vc_fixed::<5>(n, m, single_word_checks, &vc_off, &vc_rows, &var_checks_packed),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // Flatten edges CSR (used for `!single_word_checks`).
        let mut edge_off = Vec::with_capacity(n + 1);
        let mut edge_word = Vec::with_capacity(total_vc as usize);
        let mut edge_mask = Vec::with_capacity(total_vc as usize);
        for site in 0..n {
            edge_off.push(edge_word.len() as u32);
            for &(w, mask) in &per_site_edges[site] {
                edge_word.push(w);
                edge_mask.push(mask);
            }
        }
        edge_off.push(edge_word.len() as u32);

        // Build gr & vg CSR + stabilizer basis + signed slack.
        let mut gr_off = Vec::with_capacity(g + 1);
        let mut gr_cols = Vec::new();
        let mut stab_init_slack = Vec::with_capacity(g);
        let mut vg_deg = vec![0u32; n];
        let mut stab_basis = F2Basis::new(n);
        let mut max_stab_wt = 0usize;

        for row in &prob.stabilizers {
            stab_basis.add(row.clone());
            let sup = row.support();
            if sup.len() > max_stab_wt {
                max_stab_wt = sup.len();
            }
            gr_off.push(gr_cols.len() as u32);
            stab_init_slack.push((sup.len() / 2) as i16);
            for &site in &sup {
                gr_cols.push(site as u32);
                vg_deg[site] += 1;
            }
        }
        gr_off.push(gr_cols.len() as u32);

        let has_slack_i8 = g >= 512 && max_stab_wt <= 250;
        let stab_init_slack_i8: Vec<i8> = if has_slack_i8 {
            stab_init_slack.iter().map(|&s| s as i8).collect()
        } else {
            Vec::new()
        };
        let has_avail_u8 = single_word_checks && max_row <= 8;
        let initial_available_u8: Vec<u8> = if has_avail_u8 {
            initial_available.iter().map(|&x| x as u8).collect()
        } else {
            Vec::new()
        };
        let has_avail_u16 = single_word_checks && max_row > 8 && max_row <= 16;
        let initial_available_u16: Vec<u16> = if has_avail_u16 {
            initial_available.iter().map(|&x| x as u16).collect()
        } else {
            Vec::new()
        };

        let mut vg_off = Vec::with_capacity(n + 1);
        let mut total_vg = 0u32;
        for &d in &vg_deg {
            vg_off.push(total_vg);
            total_vg += d;
        }
        vg_off.push(total_vg);
        let mut vg_rows = vec![0u32; total_vg as usize];
        let mut vg_cur = vg_off[..n].to_vec();
        for row_idx in 0..g {
            let start = gr_off[row_idx] as usize;
            let end = gr_off[row_idx + 1] as usize;
            for &site in &gr_cols[start..end] {
                let s = site as usize;
                let dst = vg_cur[s] as usize;
                vg_rows[dst] = row_idx as u32;
                vg_cur[s] += 1;
            }
        }
        let parity = KernelParity::compute(n, &prob.checks);
        let orbits =
            qedist_core::symmetry::SymmetryOrbits::compute(n, &prob.generators, prob.period)?;
        let root_reps = orbits.representatives_from(prob.anchor_site);
        let site_orbit_rep = orbits.site_rep;

        let mut generators = Vec::with_capacity(prob.generators.len() + 1);
        if prob.period > 1 {
            let p = prob.period;
            generators.push((0..n).map(|j| (j / p) * p + (j + 1) % p).collect());
        }
        generators.extend(prob.generators.iter().cloned());

        // Precompute deterministic SplitMix64 Zobrist hashes for incremental `state.syn_hash`.
        #[inline]
        fn splitmix64(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        }
        let mut check_hash = Vec::with_capacity(m);
        for row_idx in 0..m {
            check_hash.push(splitmix64((row_idx as u64).wrapping_add(1)));
        }
        let mut col_syn_hash = vec![0u64; n];
        for site in 0..n {
            let mut h = 0u64;
            let s = vc_off[site] as usize;
            let e = vc_off[site + 1] as usize;
            for &row_u32 in &vc_rows[s..e] {
                h ^= check_hash[row_u32 as usize];
            }
            col_syn_hash[site] = h;
        }

        let initial_free_cnt: usize = initial_free_mask
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        let initial_blocked = n.saturating_sub(initial_free_cnt);

        // Compact `u16` check->qubit CSR (`#121` Pillar 5, `Cond W5-HW-5`: guarded on `n <= 65535`).
        let has_u16_hr = n <= 65535;
        let hr_cols_u16: Vec<u16> = if has_u16_hr {
            hr_cols.iter().map(|&q| q as u16).collect()
        } else {
            Vec::new()
        };

        // Tight 10-byte SoA `row_chunk_word_u16` + `row_chunk_mask` (`#177` §3.2: -38% L1/L2 vs 16 B padded AoS!).
        let row_chunk_word_u16: Vec<u16> = if n_words <= 65535 {
            row_chunk_word.iter().map(|&w| w as u16).collect()
        } else {
            Vec::new()
        };
        let row_chunks: Vec<RowChunk> = Vec::new();
        let use_chunks = dense_w == 0
            && single_word_checks
            && !row_chunk_word_u16.is_empty()
            && !hr_cols.is_empty()
            && (row_chunk_word_u16.len() * 2 < hr_cols.len()
                || (max_row >= 12 && row_chunk_word_u16.len() * 3 < hr_cols.len() * 2));
        let has_sparse_rw = !row_chunk_word_u16.is_empty() && (8..=64).contains(&n_words);

        // Wave 7/8 `W7-C1` + `W8-C3` (`Cond W7-HW-1`, `Cond W8-HW-3b`): flat fixed-stride sentinel-padded `u16` check arrays.
        // Sentinel `n as u16` always reads `0` from `free_mask`-subset bitboards (`initial_free_mask[n] == 0`).
        // Built even when `dense_w == 40` so AVX2/scalar fallback uses zero-STLF `hr_fixed8`/`hr_fixed10`/`hr_fixed12`!
        let (hr_fixed_slot, hr_fixed8, hr_fixed10, hr_fixed12) = if single_word_checks
            && !use_chunks
            && n < u16::MAX as usize
            && max_row > 0
            && max_row <= 8
        {
            let sent = n as u16;
            let mut tbl = vec![[sent; 8]; m];
            for r in 0..m {
                let s = hr_off[r] as usize;
                let e = hr_off[r + 1] as usize;
                for (i, &q) in hr_cols[s..e].iter().enumerate() {
                    tbl[r][i] = q as u16;
                }
            }
            (8u8, tbl, Vec::new(), Vec::new())
        } else if single_word_checks
            && !use_chunks
            && n < u16::MAX as usize
            && max_row > 8
            && max_row <= 10
        {
            let sent = n as u16;
            let mut tbl = vec![[sent; 10]; m];
            for r in 0..m {
                let s = hr_off[r] as usize;
                let e = hr_off[r + 1] as usize;
                for (i, &q) in hr_cols[s..e].iter().enumerate() {
                    tbl[r][i] = q as u16;
                }
            }
            (10u8, Vec::new(), tbl, Vec::new())
        } else if single_word_checks
            && !use_chunks
            && n < u16::MAX as usize
            && max_row > 10
            && max_row <= 12
        {
            let sent = n as u16;
            let mut tbl = vec![[sent; 12]; m];
            for r in 0..m {
                let s = hr_off[r] as usize;
                let e = hr_off[r + 1] as usize;
                for (i, &q) in hr_cols[s..e].iter().enumerate() {
                    tbl[r][i] = q as u16;
                }
            }
            (12u8, Vec::new(), Vec::new(), tbl)
        } else {
            (0u8, Vec::new(), Vec::new(), Vec::new())
        };
        debug_assert_eq!(initial_free_mask[n >> 6] & (1u64 << (n & 63)), 0);

        // Transposed dual-logical columns `{L_1..L_k}` of `ker(H_stab) / row(H_chk)` (`#121` Pillar 3,
        // `Cond W5-HW-3`) + Wave 13 `W13-A1` deterministic sparse BFS-ribbon basis & `dual_rows_dense`
        // (`Cond W13-A1-1/2/9d`, `#517`). Exact IFF certificate: `ext.rank() == n - r_g && dual_logicals.len() == k`.
        let check_basis = F2Basis::from_rows(n, &prob.checks);
        let r_h = check_basis.rank();
        let r_g = stab_basis.rank();
        let k_dim = n.saturating_sub(r_h);
        let expected_k = k_dim.saturating_sub(r_g);
        let mut dual_k = 0usize;
        let mut dual_k_words = 0usize;
        let mut dual_col_u64 = Vec::new();
        let mut dual_col_words = Vec::new();
        let mut dual_rows_dense = Vec::new();
        if expected_k >= 1 && expected_k <= 512 && k_dim >= r_g {
            // Wave 18 `W18-CPU-4` + `W18-A3` (`Cond W18-CPU-4a` / `Cond W18-R2-1`):
            // Full-rank BFS-ribbon + `GL_k(F_2)` pairwise XOR shortening for `1 <= expected_k <= 256`;
            // NEVER truncate `k > 256` (exact `ext_rank == n - r_g && dual_logicals.len() == expected_k`!).
            let (ext_rank, dual_logicals) = if g > 0 && expected_k <= 256 && n <= 4096 {
                build_sparse_dual_logicals(
                    n,
                    g,
                    m,
                    expected_k,
                    &prob.stabilizers,
                    &gr_off,
                    &gr_cols,
                    &hr_off,
                    &hr_cols,
                    &stab_basis,
                    check_basis,
                )
            } else {
                let mut ext = check_basis;
                let mut dls: Vec<BitVec> = Vec::with_capacity(expected_k);
                for cand in stab_basis.kernel_basis() {
                    if ext.add(cand.clone()) {
                        dls.push(cand);
                    }
                }
                (ext.rank(), dls)
            };
            if ext_rank == n - r_g && dual_logicals.len() == expected_k {
                dual_k = expected_k;
                dual_k_words = (dual_k + 63) / 64;
                if dual_k <= 64 {
                    dual_col_u64 = vec![0u64; n];
                    for (li, row) in dual_logicals.iter().enumerate() {
                        let bit = 1u64 << li;
                        for q in row.support() {
                            dual_col_u64[q] |= bit;
                        }
                    }
                    if g > 0 && !dual_col_u64.is_empty() {
                        dual_rows_dense = vec![0u64; dual_k * n_words];
                        for (li, row) in dual_logicals.iter().enumerate() {
                            let dst = &mut dual_rows_dense[li * n_words..(li + 1) * n_words];
                            dst.copy_from_slice(row.words());
                        }
                    }
                } else {
                    dual_col_words = vec![0u64; n * dual_k_words];
                    for (li, row) in dual_logicals.iter().enumerate() {
                        let lw = li >> 6;
                        let bit = 1u64 << (li & 63);
                        for q in row.support() {
                            dual_col_words[q * dual_k_words + lw] |= bit;
                        }
                    }
                    if g > 0 && dual_k <= 256 && !dual_col_words.is_empty() {
                        dual_rows_dense = vec![0u64; dual_k * n_words];
                        for (li, row) in dual_logicals.iter().enumerate() {
                            let dst = &mut dual_rows_dense[li * n_words..(li + 1) * n_words];
                            dst.copy_from_slice(row.words());
                        }
                    }
                }
            }
        }

        // Protocol `S11d` (`#123` §20.3): precompute top-8 checks `j != r` with `|H_r ∩ H_j| >= 2`.
        // Wave 7 `W7-C4`: skip overlap table build on giant `n > 1024, max_row <= 10` codes (`W6/W7` skip S11d for `w<=10`).
        let mut overlap_off = Vec::with_capacity(m + 1);
        let mut overlap_checks = Vec::new();
        if m <= 8192 && !(max_row <= 10 && n > 1024) {
            let mut ov_counts = vec![0u16; m];
            let mut ov_touched: Vec<u32> = Vec::with_capacity(64);
            let mut ov_cands: Vec<(u16, u32)> = Vec::with_capacity(16);
            for r in 0..m {
                overlap_off.push(overlap_checks.len() as u32);
                ov_touched.clear();
                let rs = hr_off[r] as usize;
                let re = hr_off[r + 1] as usize;
                for &site_u32 in &hr_cols[rs..re] {
                    let s = site_u32 as usize;
                    let vs = vc_off[s] as usize;
                    let ve = vc_off[s + 1] as usize;
                    for &j_u32 in &vc_rows[vs..ve] {
                        let j = j_u32 as usize;
                        if j != r {
                            if ov_counts[j] == 0 {
                                ov_touched.push(j_u32);
                            }
                            ov_counts[j] = ov_counts[j].saturating_add(1);
                        }
                    }
                }
                ov_cands.clear();
                for &j_u32 in &ov_touched {
                    let cnt = ov_counts[j_u32 as usize];
                    ov_counts[j_u32 as usize] = 0;
                    if cnt >= 2 {
                        ov_cands.push((cnt, j_u32));
                    }
                }
                if !ov_cands.is_empty() {
                    ov_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, j_u32) in ov_cands.iter().take(8) {
                        overlap_checks.push(j_u32);
                    }
                }
            }
            overlap_off.push(overlap_checks.len() as u32);
        } else {
            overlap_off.resize(m + 1, 0);
        }
        let has_check_overlaps = !overlap_checks.is_empty();
        // `Cond W6-HW-3`: subtract 1 to strictly cover `S2`'s even-stabilizer `wt(g)/2 - 1` saturation threshold!
        let min_stab_slack = stab_init_slack
            .iter()
            .copied()
            .min()
            .map(|s| s.max(0) as usize)
            .unwrap_or(usize::MAX)
            .saturating_sub(1);

        // `W6-G` (`A9a`, `docs/proposals/algebra_protocols.md §13.1`, `Cond A9a-1`):
        // Zero-trust disjoint check-orbit folded mod-2 parity cuts (`<= 64` blocks).
        let (a9_active, a9_num_blocks, a9_block_of) =
            compute_a9_blocks(n, m, n_words, &prob.checks, &hr_off, &hr_cols, &generators);

        // Wave 20 `W20-C1f` (`#924`/`#925`/`#932`): irregular column-degree ceiling mask + exact `second_max_deg`.
        let second_max_deg = vc_deg
            .iter()
            .copied()
            .filter(|&d| (d as usize) < max_deg)
            .max()
            .unwrap_or(0) as usize;
        let has_irregular_deg = n > 0 && second_max_deg > 0 && second_max_deg < max_deg;
        let mut deg_max_mask = if has_irregular_deg {
            vec![0u64; n_words]
        } else {
            Vec::new()
        };
        if has_irregular_deg {
            for (q, &d) in vc_deg.iter().enumerate() {
                if d as usize == max_deg {
                    deg_max_mask[q >> 6] |= 1u64 << (q & 63);
                }
            }
        }

        // Wave 20 `W20-A1` + `W20-S87` (`#914`/`#916`/`#917`/`#919`/`#925`):
        // Zero-trust post-A8 exact orbit-parity quotient tables (`num_orbits <= 64`, `2 <= K <= 16`).
        let (
            s87_active,
            s87_covers_all_n,
            s87_k_groups,
            s87_is_coupled_pairs,
            s87_group_of,
            s87_group_mask,
            s87_ker_len,
            s87_ker_masks_u16,
            cpm_orbit_of,
            cpm_num_orbits,
        ) = compute_s87_quotient(n, m, n_words, &prob.checks, &hr_off, &hr_cols, &generators);
        let s87_ker_masks: Box<[u32]> = s87_ker_masks_u16[..usize::from(s87_ker_len)]
            .iter()
            .map(|&v| u32::from(v))
            .collect::<Vec<u32>>()
            .into_boxed_slice();

        let is_uniform_deg3_w6 = max_row <= 6
            && max_deg == 3
            && n > 0
            && m > 0
            && m <= (u16::MAX as usize)
            && vc_deg.iter().all(|&d| d == 3);

        let mut code = Self {
            label: prob.label.clone(),
            n,
            m,
            g,
            n_words,
            m_words,
            max_row,
            max_deg,
            single_word_checks,
            dense_w,
            bitboard_words,
            hr_off,
            hr_cols,
            hr_cols_u16,
            has_u16_hr,
            hr_fixed_slot,
            hr_fixed8,
            hr_fixed10,
            hr_fixed12,
            vc_fixed4,
            vc_fixed5,
            dense_row_bits,
            row_chunk_off,
            row_chunk_word,
            row_chunk_word_u16,
            row_chunk_mask,
            row_chunks,
            use_chunks,
            has_sparse_rw,
            vc_off,
            var_checks_packed,
            vc_rows,
            gr_off,
            gr_cols,
            max_stab_wt,
            stab_init_slack,
            stab_init_slack_i8,
            has_slack_i8,
            vg_off,
            vg_rows,
            avail_off,
            initial_available,
            has_avail_u8,
            initial_available_u8,
            has_avail_u16,
            initial_available_u16,
            initial_free_mask,
            initial_blocked,
            edge_off,
            edge_word,
            edge_mask,
            check_rows: prob.checks.clone(),
            stab_basis,
            parity,
            root_reps,
            generators,
            site_orbit_rep,
            anchor_site: prob.anchor_site,
            is_anchor_subproblem: false,
            check_hash,
            col_syn_hash,
            dual_k,
            dual_k_words,
            dual_col_u64,
            dual_col_words,
            dual_rows_dense,
            overlap_off,
            overlap_checks,
            has_check_overlaps,
            min_stab_slack,
            a9_active,
            a9_num_blocks,
            a9_block_of,
            a11_active: false,
            a11_v2_mode: false,
            a11_gr8: Vec::new(),
            a11_wt: Vec::new(),
            a11_vg_off: Vec::new(),
            a11_vg_rows: Vec::new(),
            a11_tri_active: false,
            a11_tri_sat_active: false,
            a11_tri_first_half: u8::MAX,
            a11_tri_rows: Vec::new(),
            a11_tri_wt: Vec::new(),
            a11_tri_vg_off: Vec::new(),
            a11_tri_vg_rows: Vec::new(),
            has_irregular_deg,
            second_max_deg,
            deg_max_mask,
            s87_active,
            s87_covers_all_n,
            s87_k_groups,
            s87_is_coupled_pairs,
            s87_group_of,
            s87_group_mask,
            s87_ker_len,
            s87_ker_masks,
            s87_parity_rows: [0u32; 16],
            s87_parity_len: 0,
            s87_wide_active: false,
            anchor_coset_certified: false,
            anchor_coset_cutoff: 0,
            w29_fib64: None,
            w29_bb_bank: None,
            cpm_orbit_of,
            cpm_num_orbits,
            w25_nbhd: W25Neighborhood::default(),
            w25_lift4_idx: crate::protocols::w25_lift4::Index::default(),
            w25_strict: W25StrictStabPairs::default(),
            is_uniform_deg3_w6,
            w25b_hx_pairs: crate::protocols::w25b_w10_lp::W25DerivedHxPairs::empty(),
            w25b_quotient: crate::protocols::w25b_w10_lp::W25bQuotientCuts::empty(),
            w28_comp: W28CompStabBank::default(),
            g6rc_off: Vec::new(),
            g6rc_checks: Vec::new(),
            g6rc_min_disj_deg: 0,
        };
        {
            let mut g6rc_off = Vec::with_capacity(n + 1);
            let mut g6rc_checks = Vec::with_capacity(code.vc_rows.len());
            let mut mark = vec![0u32; n];
            let mut stamp = 0u32;
            let mut min_deg = u8::MAX;
            g6rc_off.push(0);
            for q in 0..n {
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    mark.fill(0);
                    stamp = 1;
                }
                let start = g6rc_checks.len();
                for &c_u32 in code.vc(q) {
                    let c = c_u32 as usize;
                    let row = code.hr(c);
                    let mut disjoint = true;
                    for &u_u32 in row {
                        let u = u_u32 as usize;
                        if u != q && mark[u] == stamp {
                            disjoint = false;
                            break;
                        }
                    }
                    if disjoint {
                        g6rc_checks.push(c_u32);
                        for &u_u32 in row {
                            let u = u_u32 as usize;
                            if u != q {
                                mark[u] = stamp;
                            }
                        }
                    }
                }
                let deg = (g6rc_checks.len() - start).min(u8::MAX as usize) as u8;
                min_deg = min_deg.min(deg);
                g6rc_off.push(g6rc_checks.len() as u32);
            }
            code.g6rc_off = g6rc_off;
            code.g6rc_checks = g6rc_checks;
            code.g6rc_min_disj_deg = if n == 0 { 0 } else { min_deg };
        }
        if single_word_checks && !code.var_checks_packed.is_empty() {
            code.w25_nbhd = W25Neighborhood::build(n, max_row, |q| {
                code.vc_packed(q)
                    .iter()
                    .map(|&packed| (packed >> 6) as usize)
            });
            if has_u16_hr && n <= 4096 && m <= 1500 {
                code.w25_lift4_idx = crate::protocols::w25_lift4::Index::build(
                    n,
                    m,
                    |r| code.hr_u16(r),
                    |v| code.vc_packed(v),
                );
            }
        }
        Ok(code)
    }

    /// Addendum 18o (`+g6rc` / `+g6sc`): precomputed greedy maximal subset of checks incident to `q`
    /// whose supports outside `q` are pairwise disjoint (`(c1 \ {q}) ∩ (c2 \ {q}) == ∅`).
    #[inline(always)]
    pub fn g6rc_disjoint_checks(&self, q: usize) -> &[u32] {
        let s = self.g6rc_off[q] as usize;
        let e = self.g6rc_off[q + 1] as usize;
        &self.g6rc_checks[s..e]
    }

    /// Wave 10/11 (`Cond W10-INT-1`): Refresh all stabilizer-derived compact arrays and bounds after
    /// any post-construction stabilizer transform (`S2` reduction or `S3` composite augmentation).
    /// Recomputes `max_stab_wt`, dynamic `has_slack_i8` (`g >= 512 && max_stab_wt <= 250`),
    /// `stab_init_slack_i8`, and conservative `min_stab_slack`.
    pub fn sync_stabilizer_derived(&mut self) {
        let mut max_stab_wt = 0usize;
        for row in 0..self.g {
            let w = (self.gr_off[row + 1] - self.gr_off[row]) as usize;
            if w > max_stab_wt {
                max_stab_wt = w;
            }
        }
        self.max_stab_wt = max_stab_wt;
        self.has_slack_i8 = self.g >= 512 && max_stab_wt <= 250;
        self.stab_init_slack_i8 = if self.has_slack_i8 {
            self.stab_init_slack.iter().map(|&s| s as i8).collect()
        } else {
            Vec::new()
        };
        self.min_stab_slack = self
            .stab_init_slack
            .iter()
            .copied()
            .min()
            .map(|s| s.max(0) as usize)
            .unwrap_or(usize::MAX)
            .saturating_sub(1);
    }

    /// Wave 11 `W11-A1` (`Theorem A12.0`, `Cond W11-A1-1/5/7a`): Exact Homology Tail-Root Cutoff.
    /// Sweeps columns `q = n - 1 ..= 0` maintaining an F2 column echelon basis of `(H_X[:, q], psi(q))`.
    /// Returns `Some(k_max)` = largest `q` reducing to `H_X[:, q] == 0` with nonzero reduced homology;
    /// every nontrivial logical has `min(supp(v)) <= k_max`!
    pub fn compute_a12_tail_k_max(&self) -> Option<usize> {
        let has_u64 = !self.dual_col_u64.is_empty();
        let has_words =
            !self.dual_col_words.is_empty() && self.dual_k_words >= 1 && self.dual_k_words <= 8;
        if self.anchor_site != 0
            || self.is_anchor_subproblem
            || self.g == 0
            || self.n == 0
            || self.m == 0
            || self.dual_k == 0
            || (!has_u64 && !has_words)
        {
            return None;
        }
        let kw = if has_u64 { 1 } else { self.dual_k_words };
        let mw = self.m_words;
        let mut piv_owner = vec![u32::MAX; self.m];
        let mut basis_h: Vec<Vec<u64>> = Vec::with_capacity(self.m.min(self.n));
        let mut basis_psi: Vec<[u64; 8]> = Vec::with_capacity(self.m.min(self.n));
        let mut col_h = vec![0u64; mw];

        for q in (0..self.n).rev() {
            col_h.fill(0);
            for &r_u32 in self.vc(q) {
                let r = r_u32 as usize;
                col_h[r >> 6] |= 1u64 << (r & 63);
            }
            let mut col_psi = [0u64; 8];
            if has_u64 {
                col_psi[0] = self.dual_col_u64[q];
            } else {
                let off = q * kw;
                col_psi[..kw].copy_from_slice(&self.dual_col_words[off..off + kw]);
            }

            let mut reduced_zero = true;
            for wi in 0..mw {
                while col_h[wi] != 0 {
                    let p = (wi << 6) + (col_h[wi].trailing_zeros() as usize);
                    let owner = piv_owner[p];
                    if owner != u32::MAX {
                        let bh = &basis_h[owner as usize];
                        for w in wi..mw {
                            col_h[w] ^= bh[w];
                        }
                        let bp = &basis_psi[owner as usize];
                        for w in 0..kw {
                            col_psi[w] ^= bp[w];
                        }
                    } else {
                        let idx = basis_h.len() as u32;
                        piv_owner[p] = idx;
                        basis_h.push(col_h.clone());
                        basis_psi.push(col_psi);
                        reduced_zero = false;
                        break;
                    }
                }
                if !reduced_zero {
                    break;
                }
            }

            if reduced_zero && col_psi[..kw].iter().any(|&w| w != 0) {
                return Some(q);
            }
        }
        None
    }

    /// Wave 11 `W11-A1` (`Theorem A12.0`, `Cond W11-A1-1/5/7a`): Filter `self.root_reps` to `<= k_max`
    /// after `A1a`/`W8-A1` orbit ordering (strictly guarded on `anchor_site == 0 && g > 0`).
    pub fn apply_a12_tail_root_cutoff(&mut self) {
        if self.anchor_site != 0
            || self.is_anchor_subproblem
            || self.g == 0
            || self.root_reps.is_empty()
        {
            return;
        }
        if let Some(k_max) = self.compute_a12_tail_k_max() {
            self.root_reps.retain(|&r| r <= k_max);
        }
    }

    /// Wave 9 `W9-A2` (`A11-Span`) backwards-compatible wrapper.
    pub fn init_a11_from_pre_s2(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        use_a1b_sector: bool,
        enabled: bool,
    ) {
        self.init_a11_v2_from_pre_s2(pre_s2, cutoff, use_coset, use_a1b_sector, enabled, false);
    }

    /// Wave 9 `W9-A2` (`A11-Span`) + Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan`, `Cond W11-A2-1..7a`):
    /// Populate immutable pre-`S2` stabilizer tables (`a11_gr8`, `16 B` aligned) strictly from `pre_s2`.
    /// Strict zero-tax gate: allocates `0 B` and keeps `a11_active = false` on uniform `w >= 8` BB/GB/CPM,
    /// `w = 7` LP, low `cutoff`, or `A1b` sectors!
    pub fn init_a11_v2_from_pre_s2(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        use_a1b_sector: bool,
        enabled_v1: bool,
        enabled_v2: bool,
    ) {
        self.a11_active = false;
        self.a11_v2_mode = false;
        self.a11_gr8.clear();
        self.a11_wt.clear();
        self.a11_vg_off.clear();
        self.a11_vg_rows.clear();

        if (!enabled_v1 && !enabled_v2)
            || !use_coset
            || use_a1b_sector
            || pre_s2.g == 0
            || pre_s2.g > (u16::MAX as usize)
            || pre_s2.n != self.n
            || pre_s2.n > (u16::MAX as usize)
        {
            return;
        }

        // `Cond W11-A2-7a`: compute `w_min` & `w_max` strictly over NON-EMPTY rows (`w > 0`)!
        let mut w_min = usize::MAX;
        let mut w_max = 0usize;
        for g in 0..pre_s2.g {
            let w = pre_s2.gr(g).len();
            if w > 0 {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
        }
        if w_max == 0 {
            return;
        }

        let v2_ok = enabled_v2
            && cutoff >= 14
            && (w_max <= 6 || (w_max <= 8 && w_min <= 6));
        let v1_ok = enabled_v1 && cutoff >= 20 && w_max <= 6;
        if !v2_ok && !v1_ok {
            return;
        }

        let min_keep = if v2_ok { 1usize } else { 2usize };
        let max_keep = if v2_ok { 8usize } else { 6usize };

        let n = self.n;
        let mut gr8: Vec<[u16; 8]> = Vec::with_capacity(pre_s2.g);
        let mut wt_vec: Vec<u8> = Vec::with_capacity(pre_s2.g);
        let mut col_deg = vec![0u32; n];

        for g in 0..pre_s2.g {
            let cols = pre_s2.gr(g);
            let w = cols.len();
            if w < min_keep || w > max_keep {
                continue;
            }
            let mut row = [0u16; 8];
            for (i, &q) in cols.iter().enumerate() {
                row[i] = q as u16;
            }
            // `Cond W9-A2-8b`: strictly ascending sorted coordinates for 2-pointer XOR.
            row[..w].sort_unstable();
            for &q in &row[..w] {
                col_deg[q as usize] += 1;
            }
            gr8.push(row);
            wt_vec.push(w as u8);
        }

        if gr8.is_empty() || gr8.len() > (u16::MAX as usize) {
            return;
        }
        // `Cond W9-A2-8a`: guard `a11_sat0_site_cnt: Vec<u8>` against overflow!
        if col_deg.iter().any(|&d| d > 255) {
            return;
        }

        let mut vg_off = Vec::with_capacity(n + 1);
        let mut total = 0u32;
        for &d in &col_deg {
            vg_off.push(total);
            total += d;
        }
        vg_off.push(total);
        let mut vg_rows = vec![0u16; total as usize];
        let mut cur = vg_off[..n].to_vec();
        for (gi, row) in gr8.iter().enumerate() {
            let w = wt_vec[gi] as usize;
            for &q in &row[..w] {
                let s = q as usize;
                let dst = cur[s] as usize;
                vg_rows[dst] = gi as u16;
                cur[s] += 1;
            }
        }

        self.a11_active = true;
        self.a11_v2_mode = v2_ok;
        self.a11_gr8 = gr8;
        self.a11_wt = wt_vec;
        self.a11_vg_off = vg_off;
        self.a11_vg_rows = vg_rows;
    }

    /// Wave 20 `W20-A11-Tri` (`#924`/`#925`, `Thm W20-A4.1`) + Wave 25B `G03a` (`HalfBank` saturation):
    /// Precompute unique 3-plaquette triangle sums `g1 ^ g2 ^ g3` of weight `7..=12` (or `6..=12`
    /// under `enable_sat`) strictly on `max_row <= 6` full-search coset codes!
    pub fn init_a11_tri_from_pre_s2(
        &mut self,
        pre_s2: &CsrCode,
        use_coset: bool,
        use_a1b_sector: bool,
        enabled: bool,
        enable_sat: bool,
    ) {
        self.init_a11_tri_from_pre_s2_w29(
            pre_s2,
            use_coset,
            use_a1b_sector,
            enabled,
            enable_sat,
            false,
        );
    }

    pub fn init_a11_tri_from_pre_s2_w29(
        &mut self,
        pre_s2: &CsrCode,
        use_coset: bool,
        use_a1b_sector: bool,
        enabled: bool,
        enable_sat: bool,
        anchor_ok: bool,
    ) {
        self.a11_tri_active = false;
        self.a11_tri_sat_active = false;
        self.a11_tri_first_half = u8::MAX;
        self.a11_tri_rows.clear();
        self.a11_tri_wt.clear();
        self.a11_tri_vg_off.clear();
        self.a11_tri_vg_rows.clear();
        let full = self.anchor_site == 0 && !self.is_anchor_subproblem;
        let sat_ok = enable_sat
            && use_coset
            && !use_a1b_sector
            && (full || anchor_ok)
            && self.max_row <= 6;
        if !(enabled || sat_ok)
            || !use_coset
            || use_a1b_sector
            || self.max_row > 6
            || pre_s2.g < 3
            || pre_s2.n != self.n
            || self.n > (u16::MAX as usize)
        {
            return;
        }
        let n = self.n;
        let mut g6: Vec<[u16; 6]> = Vec::new();
        let mut g6_wt: Vec<u8> = Vec::new();
        let mut site_g6: Vec<Vec<u16>> = vec![Vec::new(); n];
        for g in 0..pre_s2.g {
            let cols = pre_s2.gr(g);
            let w = cols.len();
            if !(2..=6).contains(&w) {
                continue;
            }
            if g6.len() >= (u16::MAX as usize) {
                break;
            }
            let gid = g6.len() as u16;
            let mut row = [0u16; 6];
            for (i, &q) in cols.iter().enumerate() {
                row[i] = q as u16;
            }
            row[..w].sort_unstable();
            for &q in &row[..w] {
                site_g6[q as usize].push(gid);
            }
            g6.push(row);
            g6_wt.push(w as u8);
        }
        let ng = g6.len();
        if ng < 3 {
            return;
        }
        // Build sorted neighbor lists (`g1 < g2` sharing >= 1 qubit).
        let mut nbrs: Vec<Vec<u16>> = vec![Vec::new(); ng];
        for list in &site_g6 {
            for i in 0..list.len() {
                let a = list[i] as usize;
                for j in (i + 1)..list.len() {
                    let b = list[j] as usize;
                    if a < b {
                        nbrs[a].push(b as u16);
                    } else if b < a {
                        nbrs[b].push(a as u16);
                    }
                }
            }
        }
        for nb in &mut nbrs {
            nb.sort_unstable();
            nb.dedup();
        }
        const MAX_TRIS: usize = 8192;
        let mut seen: std::collections::HashSet<(u8, [u16; 12])> =
            std::collections::HashSet::with_capacity(2048);
        let mut tri_rows: Vec<[u16; 12]> = Vec::new();
        let mut tri_wt: Vec<u8> = Vec::new();
        let mut col_deg = vec![0u32; n];
        let mut tmp12 = [0u16; 12];
        let mut out12 = [0u16; 12];

        #[inline(always)]
        fn xor_sorted_u16(a: &[u16], b: &[u16], out: &mut [u16; 12]) -> Option<usize> {
            let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
            while i < a.len() && j < b.len() {
                if a[i] < b[j] {
                    if k >= 12 {
                        return None;
                    }
                    out[k] = a[i];
                    k += 1;
                    i += 1;
                } else if b[j] < a[i] {
                    if k >= 12 {
                        return None;
                    }
                    out[k] = b[j];
                    k += 1;
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
            while i < a.len() {
                if k >= 12 {
                    return None;
                }
                out[k] = a[i];
                k += 1;
                i += 1;
            }
            while j < b.len() {
                if k >= 12 {
                    return None;
                }
                out[k] = b[j];
                k += 1;
                j += 1;
            }
            Some(k)
        }

        'outer: for g1 in 0..ng {
            let nb1 = &nbrs[g1];
            if nb1.len() < 2 {
                continue;
            }
            let r1 = &g6[g1][..(g6_wt[g1] as usize)];
            for ii in 0..nb1.len() {
                let g2 = nb1[ii] as usize;
                let r2 = &g6[g2][..(g6_wt[g2] as usize)];
                let Some(l12) = xor_sorted_u16(r1, r2, &mut tmp12) else {
                    continue;
                };
                if l12 == 0 {
                    continue;
                }
                let nb2 = &nbrs[g2];
                for jj in (ii + 1)..nb1.len() {
                    let g3_u16 = nb1[jj];
                    if nb2.binary_search(&g3_u16).is_err() {
                        continue;
                    }
                    let g3 = g3_u16 as usize;
                    let r3 = &g6[g3][..(g6_wt[g3] as usize)];
                    out12 = [0u16; 12];
                    let Some(l123) = xor_sorted_u16(&tmp12[..l12], r3, &mut out12) else {
                        continue;
                    };
                    let min_tri_w = if sat_ok { 6usize } else { 7usize };
                    if !(min_tri_w..=12).contains(&l123) {
                        continue;
                    }
                    if seen.insert((l123 as u8, out12)) {
                        for &q in &out12[..l123] {
                            col_deg[q as usize] += 1;
                        }
                        tri_rows.push(out12);
                        tri_wt.push(l123 as u8);
                        if tri_rows.len() >= MAX_TRIS {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if tri_rows.is_empty() || tri_rows.len() > (u16::MAX as usize) {
            return;
        }
        let mut vg_off = Vec::with_capacity(n + 1);
        let mut total = 0u32;
        for &d in &col_deg {
            vg_off.push(total);
            total += d;
        }
        vg_off.push(total);
        let mut vg_rows = vec![0u16; total as usize];
        let mut cur = vg_off[..n].to_vec();
        for (ti, row) in tri_rows.iter().enumerate() {
            let w = tri_wt[ti] as usize;
            for &q in &row[..w] {
                let s = q as usize;
                let dst = cur[s] as usize;
                vg_rows[dst] = ti as u16;
                cur[s] += 1;
            }
        }
        let first_half = tri_wt.iter().map(|&w| w >> 1).min().unwrap_or(u8::MAX);
        self.a11_tri_active = true;
        self.a11_tri_sat_active = sat_ok;
        self.a11_tri_first_half = first_half;
        self.a11_tri_rows = tri_rows;
        self.a11_tri_wt = tri_wt;
        self.a11_tri_vg_off = vg_off;
        self.a11_tri_vg_rows = vg_rows;
    }

    /// Wave 28 `W28-5c` (`w28_r3b_coset`, `#563` #5): pre-`S2` mined 2/3-row floor-half composite
    /// stabilizer bank (`|e ∩ z| <= floor(|z|/2)`, zero coordinate-order tie-break).
    /// Strictly gated off when `!enabled || !use_coset || is_trace_witness || is_anchor_subproblem`.
    pub fn init_w28_comp_from_pre_s2(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        is_trace_witness: bool,
        enabled: bool,
    ) {
        self.init_w28_comp_from_pre_s2_w29(
            pre_s2,
            cutoff,
            use_coset,
            is_trace_witness,
            enabled,
            false,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_w28_comp_from_pre_s2_w29(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        is_trace_witness: bool,
        enabled: bool,
        bbc2: bool,
        anchor_ok: bool,
    ) {
        self.w28_comp = W28CompStabBank::default();
        let full = self.anchor_site == 0 && !self.is_anchor_subproblem;
        let dom_ok = if bbc2 {
            full || anchor_ok
        } else {
            !self.is_anchor_subproblem
        };
        if !enabled
            || !use_coset
            || is_trace_witness
            || !dom_ok
            || self.max_row > 10
            || self.n > (u16::MAX as usize)
            || pre_s2.n != self.n
            || pre_s2.g < 2
        {
            return;
        }
        let n = self.n;
        let mut base_rows: Vec<Vec<u16>> = Vec::new();
        let mut col_deg = vec![0u32; n];
        let mut seen_keys: Vec<([u16; 16], u8)> = Vec::new();
        let mut seen_buckets: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();

        #[inline]
        fn hash_sorted_u16(xs: &[u16]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in xs {
                h ^= x as u64;
                h = h.wrapping_mul(0x0100_0000_01b3u64);
            }
            h ^ (xs.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15u64)
        }

        let insert_seen = |xs: &[u16],
                           keys: &mut Vec<([u16; 16], u8)>,
                           buckets: &mut std::collections::HashMap<u64, Vec<usize>>|
         -> bool {
            if xs.is_empty() || xs.len() > 16 {
                return false;
            }
            let h = hash_sorted_u16(xs);
            let b = buckets.entry(h).or_default();
            for &idx in b.iter() {
                let (ref arr, l) = keys[idx];
                if (l as usize) == xs.len() && &arr[..xs.len()] == xs {
                    return false;
                }
            }
            let mut arr = [0u16; 16];
            arr[..xs.len()].copy_from_slice(xs);
            let idx = keys.len();
            keys.push((arr, xs.len() as u8));
            b.push(idx);
            true
        };

        for g in 0..pre_s2.g {
            let s = pre_s2.gr_off[g] as usize;
            let e = pre_s2.gr_off[g + 1] as usize;
            let mut row: Vec<u16> = pre_s2.gr_cols[s..e].iter().map(|&q| q as u16).collect();
            row.sort_unstable();
            row.dedup();
            if row.len() >= 2 && row.len() <= 24 {
                if row.len() <= 16 {
                    let _ = insert_seen(&row, &mut seen_keys, &mut seen_buckets);
                }
                for &q in &row {
                    col_deg[q as usize] += 1;
                }
                base_rows.push(row);
            }
        }
        if base_rows.len() < 2 {
            return;
        }
        let mut base_vg_off = Vec::with_capacity(n + 1);
        let mut total_e = 0u32;
        for &d in &col_deg {
            base_vg_off.push(total_e);
            total_e += d;
        }
        base_vg_off.push(total_e);
        let mut base_vg_rows = vec![0u32; total_e as usize];
        let mut cur = base_vg_off[..n].to_vec();
        for (gi, row) in base_rows.iter().enumerate() {
            for &q in row {
                let s = q as usize;
                let dst = cur[s] as usize;
                base_vg_rows[dst] = gi as u32;
                cur[s] += 1;
            }
        }

        const MAX_VISITS: usize = 32_768;
        const MAX_CANDS: usize = 8_192;
        const MAX_ROWS: usize = 8_192;

        #[inline]
        fn xor_sorted_into(a: &[u16], b: &[u16], out: &mut [u16; 16]) -> Option<usize> {
            let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
            while i < a.len() && j < b.len() {
                let x = a[i];
                let y = b[j];
                if x == y {
                    i += 1;
                    j += 1;
                } else if x < y {
                    if k >= 16 {
                        return None;
                    }
                    out[k] = x;
                    k += 1;
                    i += 1;
                } else {
                    if k >= 16 {
                        return None;
                    }
                    out[k] = y;
                    k += 1;
                    j += 1;
                }
            }
            while i < a.len() {
                if k >= 16 {
                    return None;
                }
                out[k] = a[i];
                k += 1;
                i += 1;
            }
            while j < b.len() {
                if k >= 16 {
                    return None;
                }
                out[k] = b[j];
                k += 1;
                j += 1;
            }
            Some(k)
        }

        let mut rows: Vec<W28CompRow> = Vec::new();
        let mut mark = vec![0u32; base_rows.len()];
        let mut epoch = 0u32;
        let mut touched: Vec<u32> = Vec::new();
        let mut tmp = [0u16; 16];

        // Pass 1: overlapping 2-row XORs (`4 <= |g1 ^ g2| <= 16`, `cap = len / 2`).
        let mut visits = 0usize;
        let mut cands = 0usize;
        'pass1: for g1 in 0..base_rows.len() {
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                mark.fill(0);
                epoch = 1;
            }
            touched.clear();
            for &q in &base_rows[g1] {
                let s = base_vg_off[q as usize] as usize;
                let e = base_vg_off[q as usize + 1] as usize;
                for &g2_u32 in &base_vg_rows[s..e] {
                    visits += 1;
                    if visits > MAX_VISITS {
                        break 'pass1;
                    }
                    let g2 = g2_u32 as usize;
                    if g2 <= g1 || mark[g2] == epoch {
                        continue;
                    }
                    mark[g2] = epoch;
                    touched.push(g2_u32);
                }
            }
            touched.sort_unstable();
            for &g2_u32 in &touched {
                if cands >= MAX_CANDS || rows.len() >= MAX_ROWS {
                    break 'pass1;
                }
                cands += 1;
                let g2 = g2_u32 as usize;
                if let Some(len) = xor_sorted_into(&base_rows[g1], &base_rows[g2], &mut tmp) {
                    if (4..=16).contains(&len) {
                        let cap = len >> 1;
                        if (cutoff == 0 || cap < cutoff)
                            && insert_seen(&tmp[..len], &mut seen_keys, &mut seen_buckets)
                        {
                            let mut sites = [0u16; 16];
                            sites[..len].copy_from_slice(&tmp[..len]);
                            rows.push(W28CompRow {
                                sites,
                                len: len as u8,
                                cap: cap as u8,
                            });
                        }
                    }
                }
            }
        }

        // Pass 2: overlapping 3-row XORs (`comp2 ^ base[g3]`, `4 <= len <= 16`, `cap = len / 2`).
        let pass1_end = rows.len();
        let mut visits2 = 0usize;
        let mut cands2 = 0usize;
        'pass2: for ci in 0..pass1_end {
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                mark.fill(0);
                epoch = 1;
            }
            touched.clear();
            let c_row = rows[ci];
            let c_slice = &c_row.sites[..(c_row.len as usize)];
            for &q in c_slice {
                let s = base_vg_off[q as usize] as usize;
                let e = base_vg_off[q as usize + 1] as usize;
                for &g3_u32 in &base_vg_rows[s..e] {
                    visits2 += 1;
                    if visits2 > MAX_VISITS {
                        break 'pass2;
                    }
                    let g3 = g3_u32 as usize;
                    if mark[g3] == epoch {
                        continue;
                    }
                    mark[g3] = epoch;
                    touched.push(g3_u32);
                }
            }
            touched.sort_unstable();
            for &g3_u32 in &touched {
                if cands2 >= MAX_CANDS || rows.len() >= MAX_ROWS {
                    break 'pass2;
                }
                cands2 += 1;
                let g3 = g3_u32 as usize;
                if let Some(len) = xor_sorted_into(c_slice, &base_rows[g3], &mut tmp) {
                    if (4..=16).contains(&len) {
                        let cap = len >> 1;
                        if (cutoff == 0 || cap < cutoff)
                            && insert_seen(&tmp[..len], &mut seen_keys, &mut seen_buckets)
                        {
                            let mut sites = [0u16; 16];
                            sites[..len].copy_from_slice(&tmp[..len]);
                            rows.push(W28CompRow {
                                sites,
                                len: len as u8,
                                cap: cap as u8,
                            });
                        }
                    }
                }
            }
        }

        if rows.is_empty() || rows.len() > (u16::MAX as usize) {
            return;
        }
        let mut b_deg = vec![0u32; n];
        let mut min_cap = u8::MAX;
        for row in &rows {
            if row.cap < min_cap {
                min_cap = row.cap;
            }
            for &q in &row.sites[..(row.len as usize)] {
                b_deg[q as usize] += 1;
            }
        }
        let mut vg_off = Vec::with_capacity(n + 1);
        let mut tot = 0u32;
        for &d in &b_deg {
            vg_off.push(tot);
            tot += d;
        }
        vg_off.push(tot);
        let mut vg_rows = vec![0u16; tot as usize];
        let mut b_cur = vg_off[..n].to_vec();
        for (ri, row) in rows.iter().enumerate() {
            for &q in &row.sites[..(row.len as usize)] {
                let s = q as usize;
                let dst = b_cur[s] as usize;
                vg_rows[dst] = ri as u16;
                b_cur[s] += 1;
            }
        }
        let init_caps: Vec<i8> = rows
            .iter()
            .map(|r| {
                debug_assert!((1..=127).contains(&r.cap));
                r.cap as i8
            })
            .collect();
        self.w28_comp = W28CompStabBank {
            active: true,
            min_cap,
            rows,
            init_caps,
            vg_off,
            vg_rows,
        };
    }

    /// Wave 25 `#05` (`out05_cpm_coset_a8.md` + `Cond W25-INT-07/08`):
    /// Build `O(1)` slack-filtered 2-row stabilizer strict-drop & saturation-blocking index
    /// from pre-`S2` `s3_code` STRICTLY under full-search coverage (`!use_a1b_sector &&
    /// anchor_site == 0 && !is_anchor_subproblem && n <= 4096 && g <= 4096`).
    pub fn init_w25_strict_from_pre_s2(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        use_a1b_sector: bool,
        enable_w25_strict: bool,
    ) {
        self.init_w25_strict_from_pre_s2_wide(
            pre_s2,
            cutoff,
            use_coset,
            use_a1b_sector,
            enable_w25_strict,
            false,
        );
    }

    /// Wave 27 `W27-AN` (`out_w27an`, `#410`): widens `n, g <= 4096 -> 5632` strictly when `wide == true`
    /// (`100.000%` `w25d-final` bit-exact when `false`!).
    pub fn init_w25_strict_from_pre_s2_wide(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        use_a1b_sector: bool,
        enable_w25_strict: bool,
        wide: bool,
    ) {
        self.init_w25_strict_from_pre_s2_w29(
            pre_s2,
            cutoff,
            use_coset,
            use_a1b_sector,
            enable_w25_strict,
            wide,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_w25_strict_from_pre_s2_w29(
        &mut self,
        pre_s2: &CsrCode,
        cutoff: usize,
        use_coset: bool,
        use_a1b_sector: bool,
        enable_w25_strict: bool,
        wide: bool,
        anchor_ok: bool,
    ) {
        self.w25_strict = W25StrictStabPairs::default();
        let max_ng = if wide { 5632 } else { 4096 };
        let full = self.anchor_site == 0 && !self.is_anchor_subproblem;
        if !enable_w25_strict
            || !use_coset
            || use_a1b_sector
            || !(full || anchor_ok)
            || pre_s2.g < 2
            || self.n > max_ng
            || pre_s2.g > max_ng
            || (wide && self.m > max_ng)
            || cutoff == 0
        {
            return;
        }
        let n = self.n;
        let ng = pre_s2.g;
        let mut raw_half = Vec::with_capacity(ng);
        let mut raw_odd = Vec::with_capacity(ng);
        let mut raw_rows: Vec<Vec<u16>> = Vec::with_capacity(ng);
        let mut col_deg = vec![0u32; n];
        for g in 0..ng {
            let s = pre_s2.gr_off[g] as usize;
            let e = pre_s2.gr_off[g + 1] as usize;
            let mut row: Vec<u16> = pre_s2.gr_cols[s..e].iter().map(|&q| q as u16).collect();
            row.sort_unstable();
            row.dedup();
            let w = row.len();
            if w == 0 || w > 250 {
                return;
            }
            for &q in &row {
                col_deg[q as usize] += 1;
            }
            raw_half.push((w >> 1) as u8);
            raw_odd.push((w & 1) as u8);
            raw_rows.push(row);
        }
        let mut raw_vg_off = Vec::with_capacity(n + 1);
        let mut total_e = 0u32;
        for &d in &col_deg {
            raw_vg_off.push(total_e);
            total_e += d;
        }
        raw_vg_off.push(total_e);
        let mut raw_vg_rows = vec![0u16; total_e as usize];
        let mut cur = raw_vg_off[..n].to_vec();
        for (g, row) in raw_rows.iter().enumerate() {
            for &q in row {
                let s = q as usize;
                let dst = cur[s] as usize;
                raw_vg_rows[dst] = g as u16;
                cur[s] += 1;
            }
        }
        // Build intersecting pair adjacency CSR (`p = |g1 ∩ g2| >= 1`, `|g1 ^ g2| > 0`, `cap < cutoff`).
        let mut pair_adj_off = Vec::with_capacity(ng + 1);
        let mut pair_adj: Vec<(u16, u8, u8)> = Vec::new();
        let mut ov_cnt = vec![0u8; ng];
        let mut touched: Vec<u16> = Vec::new();
        for g1 in 0..ng {
            pair_adj_off.push(pair_adj.len() as u32);
            let w1 = raw_rows[g1].len();
            for &q in &raw_rows[g1] {
                let s = raw_vg_off[q as usize] as usize;
                let e = raw_vg_off[q as usize + 1] as usize;
                for &g2_u16 in &raw_vg_rows[s..e] {
                    let g2 = g2_u16 as usize;
                    if g2 == g1 {
                        continue;
                    }
                    if ov_cnt[g2] == 0 {
                        touched.push(g2_u16);
                    }
                    ov_cnt[g2] = ov_cnt[g2].saturating_add(1);
                }
            }
            touched.sort_unstable();
            for &g2_u16 in &touched {
                let g2 = g2_u16 as usize;
                let p = ov_cnt[g2] as usize;
                ov_cnt[g2] = 0;
                let w2 = raw_rows[g2].len();
                let xor_len = w1 + w2 - 2 * p;
                if xor_len > 0 {
                    let cap = xor_len >> 1;
                    if cap < cutoff && cap <= (u8::MAX as usize) && p <= (u8::MAX as usize) {
                        pair_adj.push((g2_u16, p as u8, cap as u8));
                    }
                }
            }
            touched.clear();
        }
        pair_adj_off.push(pair_adj.len() as u32);

        self.w25_strict = W25StrictStabPairs {
            active: true,
            raw_half,
            raw_odd,
            raw_rows,
            raw_vg_off,
            raw_vg_rows,
            pair_adj_off,
            pair_adj,
        };
    }

    /// Wave 25B `G02a`: lazily mine short pair-XORs strictly on `max_row in 9..=10` when enabled.
    pub fn init_w25b_hx_pairs(&mut self, enabled: bool) {
        self.init_w25b_hx_pairs_wide(enabled, false);
    }

    /// Wave 27 `W27-Z` (`out_w27z §1`): widens `m <= 4096 -> 5632` strictly when `wide == true`.
    pub fn init_w25b_hx_pairs_wide(&mut self, enabled: bool, wide: bool) {
        self.w25b_hx_pairs = if enabled {
            crate::protocols::w25b_w10_lp::W25DerivedHxPairs::mine_with_limit(
                self,
                if wide { 5632 } else { 4096 },
            )
        } else {
            crate::protocols::w25b_w10_lp::W25DerivedHxPairs::empty()
        };
    }

    /// Wave 27 `W27-BQ.1` (`out_w27bq §2`): opt-in 2-row/3-row derived check expansion strictly under `w27_tjoin`.
    pub fn init_w25b_hx_pairs_w27(&mut self, enabled: bool, wide: bool, w27_tjoin: bool) {
        if !enabled || !w27_tjoin {
            self.init_w25b_hx_pairs_wide(enabled, wide);
            return;
        }
        let max_m = if wide { 5632 } else { 4096 };
        self.w25b_hx_pairs =
            crate::protocols::w25b_w10_lp::W25DerivedHxPairs::mine_w27(self, max_m);
    }

    /// Wave 25B `G05b`: lazily build `B = 2` subgroup-coset `QuotientCut` catalogue when enabled.
    pub fn init_w25b_quotient(&mut self, enabled: bool) {
        self.w25b_quotient = if enabled {
            crate::protocols::w25b_w10_lp::W25bQuotientCuts::build(self)
        } else {
            crate::protocols::w25b_w10_lp::W25bQuotientCuts::empty()
        };
    }

    /// Wave 27 `W27-BH.1/2` (`out_w27bh:68-130` + raw-seed reflection/inversion guard `out_w27bh:25, 35`):
    /// Deterministically enumerate raw `{i}` / `{i, j}` seeds and their orbit-stabilizer closures
    /// `Stab_valid(Orbits(<seed>))` for `0 <= i < j < valid.len().min(12)` (`0` wall-clock cutoffs).
    pub(crate) fn w26_seed_selections(
        n: usize,
        valid: &[&[usize]],
        equal_size_at_least_four: bool,
        mut offer: impl FnMut(Vec<usize>),
    ) {
        let limit = valid.len().min(12);
        let mut orbit = vec![usize::MAX; n];
        let mut sites = Vec::with_capacity(n);

        let mut seed = |i: usize, j: Option<usize>| {
            orbit.fill(usize::MAX);
            let mut nb = 0usize;
            let mut first_size = 0usize;

            for root in 0..n {
                if orbit[root] != usize::MAX {
                    continue;
                }
                if nb == 64 {
                    return;
                }
                sites.clear();
                sites.push(root);
                orbit[root] = nb;
                let mut head = 0usize;
                while head < sites.len() {
                    let q = sites[head];
                    head += 1;
                    for k in std::iter::once(i).chain(j) {
                        let v = valid[k][q];
                        if orbit[v] == usize::MAX {
                            orbit[v] = nb;
                            sites.push(v);
                        }
                    }
                }
                if nb == 0 {
                    first_size = sites.len();
                }
                if equal_size_at_least_four && (sites.len() < 4 || sites.len() != first_size) {
                    return;
                }
                nb += 1;
            }

            if nb >= 2 {
                let raw_sel = match j {
                    Some(j2) => vec![i, j2],
                    None => vec![i],
                };
                offer(raw_sel);
                let closure_sel: Vec<usize> = (0..valid.len())
                    .filter(|&k| (0..n).all(|q| orbit[valid[k][q]] == orbit[q]))
                    .collect();
                offer(closure_sel);
            }
        };

        for i in 0..limit {
            seed(i, None);
        }
        for i in 0..limit {
            for j in (i + 1)..limit {
                seed(i, Some(j));
            }
        }
    }

    /// Wave 27 `W27-BH.1` + `W27-BL` + Wave 28 Stage-2 (`#82` Astra Max):
    /// Upgrade `S87` via generator subsets AND `O(n)` cycle-walk subgroup-divisor powers `p^d`
    /// (`d | ord(p)`, `max_nullity = 8`, `ker_len <= 256`), strictly improving on any incumbent
    /// `(rank, covers_all_n, k_groups)` while keeping `self.cpm_*` and `self.generators` untouched.
    pub fn upgrade_s87_from_subsets_w26(&mut self) {
        self.w28_upgrade_tables(true, false, false);
    }

    /// Wave 27 `W27-BI.2` + `W27-BL` + Wave 28 Stage-2 (`#82` Astra Max):
    /// Divisor-power (`d in 1..=64`, `d | ord(p)`) zero-trust `A9a` fine-block upgrade
    /// (`<= 64` disjoint `row_basis`-verified check-orbit parity blocks, plus conservative handoff
    /// from redundant `1_n`-only `K=2` `S87` iff `>= 4` disjoint `A9a` blocks strictly improve).
    pub fn upgrade_a9_blocks_w26(&mut self) {
        self.w28_upgrade_tables(false, true, false);
    }

    /// Wave 28 Stage-2 (`#82` Astra Max): Combined `S87` + `A9a` upgrade sharing one `W28RowMap`
    /// and cached per-permutation `row_actions` with zero `F2Basis` builds on clean check matrices
    /// (100.000% mathematically equivalent to sequential `upgrade_s87_from_subsets_w26` +
    /// `upgrade_a9_blocks_w26`).
    pub(crate) fn upgrade_s87_and_a9_w26(&mut self) {
        self.w28_upgrade_tables(true, true, false);
    }

    pub(crate) fn upgrade_s87_and_a9_w29(&mut self, bbc2: bool) {
        self.w28_upgrade_tables(true, true, bbc2);
    }

    fn w28_upgrade_tables(&mut self, do_s87: bool, do_a9: bool, bbc2: bool) {
        let mut cache = W28UpgradeCache::default();
        let rows = W28Rows {
            n: self.n,
            m: self.m,
            nw: self.n_words,
            checks: &self.check_rows,
            off: &self.hr_off,
            cols: &self.hr_cols,
        };

        if do_s87 {
            let incumbent = if self.s87_active && self.s87_ker_len.is_power_of_two() {
                let nullity = self.s87_ker_len.trailing_zeros() as usize;
                (
                    usize::from(self.s87_k_groups).saturating_sub(nullity),
                    self.s87_covers_all_n,
                    self.s87_k_groups,
                )
            } else {
                (0, false, 0)
            };

            if let Some((active, full, k, coupled, groups, masks, len, kernel, _, _)) =
                rows.best_s87(&self.generators, incumbent, &mut cache)
            {
                self.s87_active = active;
                self.s87_covers_all_n = full;
                self.s87_k_groups = k;
                self.s87_is_coupled_pairs = coupled;
                self.s87_group_of = groups;
                self.s87_group_mask = masks;
                self.s87_ker_len = len;
                self.s87_ker_masks = kernel[..usize::from(len)]
                    .iter()
                    .map(|&v| u32::from(v))
                    .collect::<Vec<u32>>()
                    .into_boxed_slice();
                self.s87_parity_rows = [0u32; 16];
                self.s87_parity_len = 0;
                self.s87_wide_active = false;
            }

            if bbc2 && !self.generators.is_empty() && self.n > 0 && self.m > 0 {
                let nw_full = self.n.div_ceil(64);
                let mut packed_checks: Vec<Vec<u64>> = Vec::with_capacity(self.m);
                for ci in 0..self.m {
                    let mut row = vec![0u64; nw_full];
                    for &q_u32 in self.hr(ci) {
                        let q = q_u32 as usize;
                        row[q >> 6] |= 1u64 << (q & 63);
                    }
                    packed_checks.push(row);
                }
                let hx = PivotRows::prefix(&packed_checks, self.n);
                let mut verified_gens: Vec<Vec<usize>> = Vec::new();
                let mut tmp_row = vec![0u64; nw_full];
                for g in &self.generators {
                    if g.len() != self.n {
                        continue;
                    }
                    let mut seen = vec![false; self.n];
                    let mut bij = true;
                    for &v in g {
                        if v >= self.n || seen[v] {
                            bij = false;
                            break;
                        }
                        seen[v] = true;
                    }
                    if !bij {
                        continue;
                    }
                    let mut pres = true;
                    for ci in 0..self.m {
                        tmp_row.fill(0);
                        for &q_u32 in self.hr(ci) {
                            let img = g[q_u32 as usize];
                            tmp_row[img >> 6] |= 1u64 << (img & 63);
                        }
                        hx.reduce(&mut tmp_row);
                        if tmp_row.iter().any(|&w| w != 0) {
                            pres = false;
                            break;
                        }
                    }
                    if pres {
                        verified_gens.push(g.clone());
                    }
                }
                if !verified_gens.is_empty() {
                    let inc_rank = if self.s87_active && self.s87_ker_len.is_power_of_two() {
                        usize::from(self.s87_k_groups)
                            .saturating_sub(self.s87_ker_len.trailing_zeros() as usize)
                    } else if self.s87_active {
                        usize::from(self.s87_parity_len)
                    } else {
                        0
                    };
                    let mut best_score = (
                        self.s87_active && self.s87_ker_len > 0,
                        inc_rank,
                        self.s87_active && self.s87_covers_all_n,
                        if self.s87_active {
                            usize::from(self.s87_k_groups)
                        } else {
                            0
                        },
                    );
                    let mut best_wide: Option<(usize, Vec<u8>, Quotient32)> = None;
                    offer_bbc2_candidates(&verified_gens, |k, labels| {
                        if let Some(table) = quotient_from_fibers32(&hx, labels, k) {
                            let score = (!table.kernel.is_empty(), table.rank, true, k);
                            if score > best_score {
                                best_score = score;
                                best_wide = Some((k, labels.to_vec(), table));
                            }
                        }
                    });
                    if let Some((k, labels, table)) = best_wide {
                        let mut group_mask = vec![0u64; k * self.n_words];
                        for (q, &g_u8) in labels.iter().enumerate() {
                            let g = usize::from(g_u8);
                            group_mask[g * self.n_words + (q >> 6)] |= 1u64 << (q & 63);
                        }
                        let coupled = k == 2 && table.kernel.as_ref() == [0u32, 3u32];
                        self.s87_active = true;
                        self.s87_covers_all_n = true;
                        self.s87_k_groups = k as u8;
                        self.s87_is_coupled_pairs = coupled;
                        self.s87_group_of = labels;
                        self.s87_group_mask = group_mask;
                        self.s87_ker_len = table.kernel.len() as u16;
                        self.s87_ker_masks = table.kernel;
                        self.s87_parity_rows = table.parity_rows;
                        self.s87_parity_len = table.parity_len as u8;
                        self.s87_wide_active = true;
                    }
                }
            }
        }

        if !do_a9 {
            return;
        }

        let handoff = self.s87_active
            && self.parity.even
            && self.s87_covers_all_n
            && self.s87_k_groups == 2
            && self.s87_ker_len == 2
            && self.s87_is_coupled_pairs
            && self.s87_ker_masks.get(..2) == Some(&[0u32, 3u32]);

        if self.s87_active && !handoff {
            return;
        }

        let min_blocks = if handoff { 4 } else { 2 };
        let incumbent = if self.a9_active {
            (
                self.a9_num_blocks,
                self.a9_block_of.iter().filter(|&&b| b < 64).count(),
            )
        } else {
            (0, 0)
        };

        let Some(rounded) = self.n.checked_add(63) else {
            return;
        };
        let a9_rows = W28Rows {
            m: self.check_rows.len(),
            nw: rounded / 64,
            ..rows
        };
        let Some((count, block_of)) =
            a9_rows.best_a9(&self.generators, min_blocks, incumbent, &cache)
        else {
            return;
        };

        self.a9_active = true;
        self.a9_num_blocks = count;
        self.a9_block_of = block_of;

        if handoff {
            self.s87_active = false;
            self.s87_covers_all_n = false;
            self.s87_k_groups = 0;
            self.s87_is_coupled_pairs = false;
            self.s87_group_of.clear();
            self.s87_group_mask.clear();
            self.s87_ker_len = 0;
            self.s87_ker_masks = Box::new([]);
            self.s87_parity_rows = [0u32; 16];
            self.s87_parity_len = 0;
            self.s87_wide_active = false;
        }
    }

    fn w26_best_s87(
        n: usize,
        generators: &[Vec<usize>],
        best_score: (usize, bool, u8),
        mut quotient: impl FnMut(&[Vec<usize>]) -> S87Quotient,
    ) -> Option<S87Quotient> {
        let mut perms = w26_power_pool(n, generators, 32, 48, true);
        Self::w26_best_s87_indexed(n, &mut perms, best_score, |_, gens| quotient(gens))
    }

    fn w26_best_s87_indexed(
        n: usize,
        perms: &mut [Vec<usize>],
        mut best_score: (usize, bool, u8),
        mut quotient: impl FnMut(&[usize], &[Vec<usize>]) -> S87Quotient,
    ) -> Option<S87Quotient> {
        if perms.is_empty() {
            return None;
        }

        let selections = {
            let valid: Vec<&[usize]> = perms.iter().map(Vec::as_slice).collect();
            let mut selections = Vec::<Vec<usize>>::new();
            let mut offer = |s: Vec<usize>| {
                if !s.is_empty() && !selections.contains(&s) {
                    selections.push(s);
                }
            };

            for i in 0..valid.len() {
                offer(vec![i]);
            }
            for nb in 2..=16usize {
                if n % nb != 0 || n / nb < 4 {
                    continue;
                }
                let width = n / nb;
                offer(
                    (0..valid.len())
                        .filter(|&i| (0..n).all(|q| q / width == valid[i][q] / width))
                        .collect(),
                );
            }
            Self::w26_seed_selections(n, &valid, false, offer);
            selections
        };

        let mut best = None;
        let mut selected = Vec::with_capacity(perms.len());
        for ids in selections {
            for &id in &ids {
                selected.push(std::mem::take(&mut perms[id]));
            }
            let table = quotient(&ids, &selected);
            for (&id, p) in ids.iter().zip(selected.drain(..)) {
                perms[id] = p;
            }

            if table.0 && table.6.is_power_of_two() {
                let rank = usize::from(table.2).saturating_sub(table.6.trailing_zeros() as usize);
                let score = (rank, table.1, table.2);
                if score > best_score {
                    best_score = score;
                    best = Some(table);
                }
            }
        }
        best
    }

    /// Wave 26 `W26-R1`: generalized regular-action + `short_pairs26` + `offer26` top-128 `QuotientCut` catalogue.
    pub fn init_w26_quotient(&mut self, enabled: bool) {
        self.w25b_quotient = if enabled {
            crate::protocols::w25b_w10_lp::W25bQuotientCuts::build_w26(self)
        } else {
            crate::protocols::w25b_w10_lp::W25bQuotientCuts::empty()
        };
    }

    /// Wave 27 `W27-BM.2a` (`out_w27bm:500-575`): Opt-in sparse BFS-ribbon dual-logical upgrade
    /// for wide `n in 4097..=5632` codes (`100.000%` `w25d-final` bit-exact!).
    pub fn upgrade_sparse_dual_logicals_w27(&mut self) {
        let n = self.n;
        let k = self.dual_k;
        if !(4097..=5632).contains(&n)
            || self.g == 0
            || !(1..=256).contains(&k)
            || self.gr_off.len() != self.g + 1
            || self.hr_off.len() != self.m + 1
            || self.check_rows.len() != self.m
        {
            return;
        }

        let stabs: Vec<BitVec> = self
            .gr_off
            .windows(2)
            .map(|range| {
                let mut v = BitVec::zeros(n);
                for &q in &self.gr_cols[range[0] as usize..range[1] as usize] {
                    if (q as usize) < n {
                        v.toggle(q as usize);
                    }
                }
                v
            })
            .collect();

        let cb = F2Basis::from_rows(n, &self.check_rows);
        let full = n.saturating_sub(self.stab_basis.rank());
        if cb.rank() + k != full {
            return;
        }

        let (rank, logicals) = build_sparse_dual_logicals(
            n,
            self.g,
            self.m,
            k,
            &stabs,
            &self.gr_off,
            &self.gr_cols,
            &self.hr_off,
            &self.hr_cols,
            &self.stab_basis,
            cb,
        );
        if rank != full || logicals.len() != k {
            return;
        }

        let nw = self.n_words;
        let kw = (k + 63) / 64;
        if logicals.iter().any(|r| r.words().len() != nw) {
            return;
        }
        let mut dense = vec![0u64; k * nw];
        let mut small = if k <= 64 { vec![0u64; n] } else { Vec::new() };
        let mut wide = if k > 64 { vec![0u64; n * kw] } else { Vec::new() };

        for (t, row) in logicals.iter().enumerate() {
            dense[t * nw..(t + 1) * nw].copy_from_slice(row.words());
            let bit = 1u64 << (t & 63);
            for q in row.support() {
                if k <= 64 {
                    small[q] |= bit;
                } else {
                    wide[q * kw + (t >> 6)] |= bit;
                }
            }
        }

        self.dual_k_words = kw;
        self.dual_rows_dense = dense;
        self.dual_col_u64 = small;
        self.dual_col_words = wide;
    }

    #[inline(always)]
    pub fn a11_tri_vg(&self, site: usize) -> &[u16] {
        let s = unsafe { *self.a11_tri_vg_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.a11_tri_vg_off.get_unchecked(site + 1) } as usize;
        unsafe { self.a11_tri_vg_rows.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn s87_group_words(&self, g: usize) -> &[u64] {
        let off = g * self.n_words;
        unsafe { self.s87_group_mask.get_unchecked(off..off + self.n_words) }
    }

    #[inline(always)]
    pub fn hr(&self, row: usize) -> &[u32] {
        let s = unsafe { *self.hr_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.hr_off.get_unchecked(row + 1) } as usize;
        unsafe { self.hr_cols.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn hr_u16(&self, row: usize) -> &[u16] {
        let s = unsafe { *self.hr_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.hr_off.get_unchecked(row + 1) } as usize;
        unsafe { self.hr_cols_u16.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn hr_len(&self, row: usize) -> usize {
        let s = unsafe { *self.hr_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.hr_off.get_unchecked(row + 1) } as usize;
        e - s
    }

    #[inline(always)]
    pub fn hr_fixed8(&self, row: usize) -> &[u16; 8] {
        unsafe { self.hr_fixed8.get_unchecked(row) }
    }

    #[inline(always)]
    pub fn hr_fixed10(&self, row: usize) -> &[u16; 10] {
        unsafe { self.hr_fixed10.get_unchecked(row) }
    }

    #[inline(always)]
    pub fn hr_fixed12(&self, row: usize) -> &[u16; 12] {
        unsafe { self.hr_fixed12.get_unchecked(row) }
    }

    #[inline(always)]
    pub fn row_chunks(&self, row: usize) -> &[RowChunk] {
        let s = unsafe { *self.row_chunk_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.row_chunk_off.get_unchecked(row + 1) } as usize;
        unsafe { self.row_chunks.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn row_chunk_words_u16(&self, row: usize) -> &[u16] {
        let s = unsafe { *self.row_chunk_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.row_chunk_off.get_unchecked(row + 1) } as usize;
        unsafe { self.row_chunk_word_u16.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn row_chunk_masks(&self, row: usize) -> &[u64] {
        let s = unsafe { *self.row_chunk_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.row_chunk_off.get_unchecked(row + 1) } as usize;
        unsafe { self.row_chunk_mask.get_unchecked(s..e) }
    }

    /// Wave 31 `W31-K2`: compact `10 B/chunk` `RowWords` SoA slice pair `(word_idx_u16, mask_u64)`.
    #[inline(always)]
    pub fn row_words_u16(&self, row: usize) -> (&[u16], &[u64]) {
        let s = self.row_chunk_off[row] as usize;
        let e = self.row_chunk_off[row + 1] as usize;
        (&self.row_chunk_word_u16[s..e], &self.row_chunk_mask[s..e])
    }

    #[inline(always)]
    pub fn overlap_checks(&self, row: usize) -> &[u32] {
        let s = unsafe { *self.overlap_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.overlap_off.get_unchecked(row + 1) } as usize;
        unsafe { self.overlap_checks.get_unchecked(s..e) }
    }

    /// `~10 ns` exact nontriviality check at `sw == 0` via transposed dual-logical columns
    /// (`#121` Pillar 3, `Cond W5-HW-3`). Call ONLY when `v in ker(H_chk)` (`sw == 0`)!
    #[inline(always)]
    pub fn is_nontrivial_fast(&self, selected_words: &[u64], selected_list: &[u32]) -> bool {
        // `Cond W7-HW-4`: classical stripe (`g == 0`) -> empty stabilizer space -> every nonzero kernel vector is nontrivial!
        if self.g == 0 {
            return !selected_list.is_empty();
        }
        if self.dual_k == 0 {
            return self.stab_basis.is_nontrivial_words(selected_words);
        }
        if self.dual_k <= 64 {
            let mut sig = 0u64;
            for &s in selected_list {
                sig ^= unsafe { *self.dual_col_u64.get_unchecked(s as usize) };
            }
            sig != 0
        } else {
            let kw = self.dual_k_words;
            debug_assert!(kw <= 8);
            let mut acc = [0u64; 8];
            for &s in selected_list {
                let base = (s as usize) * kw;
                for i in 0..kw {
                    acc[i] ^= unsafe { *self.dual_col_words.get_unchecked(base + i) };
                }
            }
            let mut any = 0u64;
            for i in 0..kw {
                any |= acc[i];
            }
            any != 0
        }
    }

    #[inline(always)]
    pub fn dense_row(&self, row: usize) -> &[u64] {
        let s = row * self.dense_w;
        unsafe { self.dense_row_bits.get_unchecked(s..s + self.dense_w) }
    }

    /// Wave 13 `W13-A1` (`Cond W13-A1-1/2/9d`): row `li` (`0..dual_k`) of the precomputed
    /// sparse dual-logical basis (`n_words` u64s), exact transpose of bit `li` of `dual_col_u64`.
    #[inline(always)]
    pub fn dual_row(&self, li: usize) -> &[u64] {
        let s = li * self.n_words;
        unsafe { self.dual_rows_dense.get_unchecked(s..s + self.n_words) }
    }

    #[inline(always)]
    pub fn row_chunk_range(&self, row: usize) -> std::ops::Range<usize> {
        let s = unsafe { *self.row_chunk_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.row_chunk_off.get_unchecked(row + 1) } as usize;
        s..e
    }

    #[inline(always)]
    pub fn vc(&self, site: usize) -> &[u32] {
        let s = unsafe { *self.vc_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.vc_off.get_unchecked(site + 1) } as usize;
        unsafe { self.vc_rows.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn vc_packed(&self, site: usize) -> &[u32] {
        let s = unsafe { *self.vc_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.vc_off.get_unchecked(site + 1) } as usize;
        unsafe { self.var_checks_packed.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn gr(&self, row: usize) -> &[u32] {
        let s = unsafe { *self.gr_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.gr_off.get_unchecked(row + 1) } as usize;
        unsafe { self.gr_cols.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn vg(&self, site: usize) -> &[u32] {
        let s = unsafe { *self.vg_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.vg_off.get_unchecked(site + 1) } as usize;
        unsafe { self.vg_rows.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn a11_vg(&self, site: usize) -> &[u16] {
        let s = unsafe { *self.a11_vg_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.a11_vg_off.get_unchecked(site + 1) } as usize;
        unsafe { self.a11_vg_rows.get_unchecked(s..e) }
    }

    #[inline(always)]
    pub fn edge_range(&self, site: usize) -> std::ops::Range<usize> {
        let s = unsafe { *self.edge_off.get_unchecked(site) } as usize;
        let e = unsafe { *self.edge_off.get_unchecked(site + 1) } as usize;
        s..e
    }

    #[inline(always)]
    pub fn avail_range(&self, row: usize) -> std::ops::Range<usize> {
        let s = unsafe { *self.avail_off.get_unchecked(row) } as usize;
        let e = unsafe { *self.avail_off.get_unchecked(row + 1) } as usize;
        s..e
    }

    /// Independent verification that a selected bit-vector lies in `ker(H)`.
    pub fn in_kernel_words(&self, selected_words: &[u64]) -> bool {
        for row in &self.check_rows {
            if crate::simd::dot_parity_words(row.words(), selected_words) {
                return false;
            }
        }
        true
    }
}

/// Wave BB-12 (`+bb12`): zero-metadata `O(1)` predicate identifying anchored `(4, 8)`-regular
/// girth-6 BB subproblems (`2m == n`, `max_row == 8`, `max_deg == 4`, regular, no check overlaps).
#[inline]
pub(crate) fn bb12_shape(
    n: usize,
    m: usize,
    max_row: usize,
    max_deg: usize,
    anchor: bool,
    irregular: bool,
    overlaps: bool,
) -> bool {
    anchor
        && m != 0
        && m.checked_mul(2) == Some(n)
        && max_row == 8
        && max_deg == 4
        && !irregular
        && !overlaps
}

#[inline]
pub(crate) fn is_reg_girth6_bb_w8(code: &CsrCode) -> bool {
    bb12_shape(
        code.n,
        code.m,
        code.max_row,
        code.max_deg,
        code.is_anchor_subproblem,
        code.has_irregular_deg,
        code.has_check_overlaps,
    )
}

/// Wave PP-6 (`+pppd2`): zero-metadata `O(1)` predicate identifying girth-6 non-2m=n PP codes
/// (`7 <= max_row <= 10`, `max_deg <= 4`, no check overlaps, `2m != n`).
#[inline]
pub(crate) fn is_girth6_pp_code(code: &CsrCode) -> bool {
    (7..=10).contains(&code.max_row)
        && code.max_deg <= 4
        && !code.has_check_overlaps
        && code.m != 0
        && code.m.checked_mul(2) != Some(code.n)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn perm_order(perm: &[usize]) -> usize {
    let n = perm.len();
    let mut seen = vec![false; n];
    let mut order = 1usize;
    for i in 0..n {
        if seen[i] {
            continue;
        }
        let mut cur = i;
        let mut len = 0usize;
        while !seen[cur] {
            seen[cur] = true;
            cur = perm[cur];
            len += 1;
        }
        if len > 1 {
            let g = gcd_usize(order, len);
            order = order.saturating_mul(len / g);
            if order > 4096 {
                return order;
            }
        }
    }
    order
}

/// Zero-trust `A9a` disjoint check-orbit folded mod-2 parity cuts (`§13.1`, `Cond A9a-1`).
fn compute_a9_blocks(
    n: usize,
    m: usize,
    n_words: usize,
    checks: &[BitVec],
    hr_off: &[u32],
    hr_cols: &[u32],
    generators: &[Vec<usize>],
) -> (bool, u8, Vec<u8>) {
    if n == 0 || m < 4 || n_words == 0 || generators.is_empty() {
        return (false, 0, Vec::new());
    }
    let mut row_map: Option<std::collections::HashMap<&[u64], usize>> = None;
    let mut img = vec![0u64; n_words];

    for gen in generators {
        if gen.len() != n {
            continue;
        }
        let p = perm_order(gen);
        if p < 4 || p > 4096 {
            continue;
        }
        let rmap = row_map.get_or_insert_with(|| {
            let mut map = std::collections::HashMap::with_capacity(m * 2);
            for (i, row) in checks.iter().enumerate() {
                map.insert(row.words(), i);
            }
            map
        });
        if rmap.len() != m {
            return (false, 0, Vec::new());
        }

        let mut row_perm = vec![0usize; m];
        let mut seen_img = vec![false; m];
        let mut valid = true;
        for i in 0..m {
            img.fill(0);
            let s = hr_off[i] as usize;
            let e = hr_off[i + 1] as usize;
            for &q_u32 in &hr_cols[s..e] {
                let q2 = gen[q_u32 as usize];
                img[q2 >> 6] |= 1u64 << (q2 & 63);
            }
            if let Some(&dst) = rmap.get(img.as_slice()) {
                if seen_img[dst] {
                    valid = false;
                    break;
                }
                seen_img[dst] = true;
                row_perm[i] = dst;
            } else {
                valid = false;
                break;
            }
        }
        if !valid {
            continue;
        }

        let mut vis = vec![false; m];
        let mut cands: Vec<(usize, usize, Vec<u64>)> = Vec::new();
        for start in 0..m {
            if vis[start] {
                continue;
            }
            let mut h_bar = vec![0u64; n_words];
            let mut raw_w_sum = 0usize;
            let mut cur = start;
            while !vis[cur] {
                vis[cur] = true;
                let w_row = checks[cur].words();
                for wi in 0..n_words {
                    h_bar[wi] ^= w_row[wi];
                }
                raw_w_sum += (hr_off[cur + 1] - hr_off[cur]) as usize;
                cur = row_perm[cur];
            }
            let mut wt = 0usize;
            let mut first_bit = usize::MAX;
            for (wi, &word) in h_bar.iter().enumerate() {
                if word != 0 {
                    if first_bit == usize::MAX {
                        first_bit = (wi << 6) + (word.trailing_zeros() as usize);
                    }
                    wt += word.count_ones() as usize;
                }
            }
            if wt > 0 && wt <= 2 * p && wt * 3 <= raw_w_sum {
                cands.push((wt, first_bit, h_bar));
            }
        }

        if cands.len() < 2 {
            continue;
        }
        cands.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut used = vec![0u64; n_words];
        let mut selected: Vec<Vec<u64>> = Vec::new();
        for (_, _, h_bar) in cands {
            if (0..n_words).all(|wi| (used[wi] & h_bar[wi]) == 0) {
                for wi in 0..n_words {
                    used[wi] |= h_bar[wi];
                }
                selected.push(h_bar);
                if selected.len() == 64 {
                    break;
                }
            }
        }

        if selected.len() >= 2 {
            let mut block_of = vec![0xFFu8; n];
            for (j, h_bar) in selected.iter().enumerate() {
                for (wi, &word) in h_bar.iter().enumerate() {
                    let mut m_bits = word;
                    let base = wi << 6;
                    while m_bits != 0 {
                        let b = m_bits.trailing_zeros() as usize;
                        m_bits &= m_bits - 1;
                        block_of[base + b] = j as u8;
                    }
                }
            }
            return (true, selected.len() as u8, block_of);
        }
    }

    (false, 0, Vec::new())
}

fn eligible_order(p: &[usize]) -> Option<usize> {
    let mut visited = vec![false; p.len()];
    let mut order = 1usize;
    for start in 0..p.len() {
        if visited[start] {
            continue;
        }
        let mut at = start;
        let mut len = 0usize;
        while !visited[at] {
            visited[at] = true;
            len += 1;
            at = p[at];
        }
        order = order.checked_mul(len / gcd_usize(order, len))?;
        if order > 5632 {
            return None;
        }
    }
    (order >= 4).then_some(order)
}

fn perm_pow_cycle(p: &[usize], exp: usize) -> Vec<usize> {
    let mut out = vec![usize::MAX; p.len()];
    let mut cycle = Vec::new();
    for start in 0..p.len() {
        if out[start] != usize::MAX {
            continue;
        }
        cycle.clear();
        let mut at = start;
        loop {
            cycle.push(at);
            at = p[at];
            if at == start {
                break;
            }
        }
        let len = cycle.len();
        let shift = exp % len;
        for (i, &q) in cycle.iter().enumerate() {
            out[q] = cycle[(i + shift) % len];
        }
    }
    out
}

fn w26_power_pool(
    n: usize,
    generators: &[Vec<usize>],
    max_divisor: usize,
    cap: usize,
    keep_ineligible_raw: bool,
) -> Vec<Vec<usize>> {
    let mut hit = vec![false; n];
    let bases: Vec<_> = generators
        .iter()
        .filter_map(|p| {
            if p.len() != n {
                return None;
            }
            hit.fill(false);
            if p.iter().any(|&q| q >= n || std::mem::replace(&mut hit[q], true)) {
                return None;
            }
            Some((p.as_slice(), eligible_order(p)))
        })
        .take(16)
        .collect();

    let mut perms = Vec::<Vec<usize>>::new();
    for &(p, order) in &bases {
        if order.is_none() && !keep_ineligible_raw {
            continue;
        }
        if !perms.iter().any(|v| v.as_slice() == p) {
            perms.push(p.to_vec());
            if perms.len() == cap {
                return perms;
            }
        }
    }

    for d in 2..=max_divisor {
        for &(p, order) in &bases {
            let Some(order) = order else {
                continue;
            };
            if order % d != 0 || order / d < 4 {
                continue;
            }
            let power = perm_pow_cycle(p, d);
            if !perms.contains(&power) {
                perms.push(power);
                if perms.len() == cap {
                    return perms;
                }
            }
        }
    }
    perms
}

fn s87_group_kernel(
    k: usize,
    rows: impl Iterator<Item = u16>,
    max_nullity: usize,
) -> Option<(u16, [u16; 256])> {
    if !(2..=16).contains(&k) {
        return None;
    }
    let mut rref = Vec::<u16>::new();
    let mut pivots = Vec::<usize>::new();
    for mut row in rows {
        if (u32::from(row) >> k) != 0 {
            return None;
        }
        for (i, &p) in pivots.iter().enumerate() {
            if ((row >> p) & 1) != 0 {
                row ^= rref[i];
            }
        }
        if row == 0 {
            continue;
        }
        let p = row.trailing_zeros() as usize;
        for previous in &mut rref {
            if ((*previous >> p) & 1) != 0 {
                *previous ^= row;
            }
        }
        rref.push(row);
        pivots.push(p);
    }

    let nullity = k - pivots.len();
    if pivots.is_empty() || nullity > max_nullity.min(8) {
        return None;
    }

    let mut is_pivot = [false; 16];
    for &p in &pivots {
        is_pivot[p] = true;
    }
    let mut basis = [0u16; 8];
    let mut next = 0usize;
    for free in 0..k {
        if is_pivot[free] {
            continue;
        }
        let mut v = 1u16 << free;
        for (&p, &row) in pivots.iter().zip(&rref) {
            if ((row >> free) & 1) != 0 {
                v |= 1u16 << p;
            }
        }
        basis[next] = v;
        next += 1;
    }

    let len = 1usize << nullity;
    let mut masks = [0u16; 256];
    for (index, slot) in masks[..len].iter_mut().enumerate() {
        let mut v = 0u16;
        for (bit, &generator) in basis[..nullity].iter().enumerate() {
            if (index & (1usize << bit)) != 0 {
                v ^= generator;
            }
        }
        if rref.iter().any(|&row| ((row & v).count_ones() & 1) != 0) {
            return None;
        }
        *slot = v;
    }
    Some((len as u16, masks))
}

type S87Quotient = (
    bool,
    bool,
    u8,
    bool,
    Vec<u8>,
    Vec<u64>,
    u16,
    [u16; 256],
    Vec<u8>,
    u8,
);

/// Wave 20 `W20-A1` + `W20-S87` (`#914`/`#916`/`#917`/`#919`/`#925`) + `W27-BL`:
/// Zero-trust post-A8 exact orbit-parity quotient synthesis (`2 <= num_orbits <= 64`, `2 <= K <= 16`,
/// `1 <= |ker| <= 2^max_nullity`, `row_basis`-verified, complete partition `s87_covers_all_n` `Cond W20-S87-6`).
fn compute_s87_quotient(
    n: usize,
    m: usize,
    n_words: usize,
    checks: &[BitVec],
    hr_off: &[u32],
    hr_cols: &[u32],
    generators: &[Vec<usize>],
) -> S87Quotient {
    compute_s87_quotient_with_nullity(n, m, n_words, checks, hr_off, hr_cols, generators, 4)
}

#[allow(clippy::too_many_arguments)]
fn compute_s87_quotient_with_nullity(
    n: usize,
    m: usize,
    n_words: usize,
    checks: &[BitVec],
    hr_off: &[u32],
    hr_cols: &[u32],
    generators: &[Vec<usize>],
    max_nullity: usize,
) -> S87Quotient {
    compute_s87_quotient_with_nullity_cached(
        n,
        m,
        n_words,
        checks,
        hr_off,
        hr_cols,
        generators,
        max_nullity,
        None,
        None,
    )
}

type W28BuildHasher =
    std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>;

type W28RowMap<'a> = std::collections::HashMap<&'a [u64], usize, W28BuildHasher>;

#[derive(Default)]
struct W28UpgradeCache<'a> {
    row_map: std::cell::OnceCell<W28RowMap<'a>>,
    s87_perms: Vec<Vec<usize>>,
    row_actions: Vec<std::cell::OnceCell<Option<Vec<usize>>>>,
}

#[derive(Clone, Copy)]
struct W28Rows<'a> {
    n: usize,
    m: usize,
    nw: usize,
    checks: &'a [BitVec],
    off: &'a [u32],
    cols: &'a [u32],
}

fn w28_inactive_s87(cpm: Vec<u8>, cpm_count: u8) -> S87Quotient {
    (
        false,
        false,
        0,
        false,
        Vec::new(),
        Vec::new(),
        0,
        [0; 256],
        cpm,
        cpm_count,
    )
}

fn w28_uf_find(uf: &mut [usize], mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

fn w28_union_action(uf: &mut [usize], action: &[usize]) {
    for (i, &dst) in action.iter().enumerate() {
        let ri = w28_uf_find(uf, i);
        let rd = w28_uf_find(uf, dst);
        if ri != rd {
            uf[ri] = rd;
        }
    }
}

impl<'a> W28Rows<'a> {
    fn clean_words(&self) -> bool {
        let tail = self.n % 64;
        self.checks.len() == self.m
            && self.n.checked_add(63).map(|v| v / 64) == Some(self.nw)
            && self.checks.iter().all(|r| {
                r.len() == self.n
                    && r.words().len() == self.nw
                    && (tail == 0 || r.words()[self.nw - 1] >> tail == 0)
            })
    }

    fn row_map(&self) -> W28RowMap<'a> {
        let mut map = W28RowMap::with_capacity_and_hasher(
            self.checks.len(),
            W28BuildHasher::default(),
        );
        for (i, r) in self.checks.iter().enumerate() {
            map.insert(r.words(), i);
        }
        map
    }

    // Called after clean_words(). Duplicate column entries are harmless
    // because the original sparse image builder uses bitwise OR.
    fn sparse_matches_checks(&self) -> bool {
        if self.off.len().checked_sub(1) != Some(self.m) {
            return false;
        }

        let mut words = vec![0u64; self.nw];
        for (offsets, row) in self.off.windows(2).zip(self.checks) {
            let range = offsets[0] as usize..offsets[1] as usize;
            let Some(cols) = self.cols.get(range) else {
                return false;
            };

            words.fill(0);
            for &col in cols {
                let q = col as usize;
                if q >= self.n {
                    return false;
                }
                words[q >> 6] |= 1u64 << (q & 63);
            }
            if words.as_slice() != row.words() {
                return false;
            }
        }
        true
    }

    fn row_action<S: std::hash::BuildHasher>(
        &self,
        p: &[usize],
        map: &std::collections::HashMap<&[u64], usize, S>,
        image: &mut [u64],
    ) -> Option<Vec<usize>> {
        if p.len() != self.n {
            return None;
        }

        let mut action = Vec::with_capacity(self.m);
        let mut seen = vec![false; self.m];
        for i in 0..self.m {
            image.fill(0);
            let begin = self.off[i] as usize;
            let end = self.off[i + 1] as usize;
            for &q in &self.cols[begin..end] {
                let v = p[q as usize];
                image[v >> 6] |= 1u64 << (v & 63);
            }

            let &dst = map.get(&*image)?;
            if std::mem::replace(&mut seen[dst], true) {
                return None;
            }
            action.push(dst);
        }
        Some(action)
    }

    fn union_with_map<S: std::hash::BuildHasher>(
        &self,
        gens: &[Vec<usize>],
        map: &std::collections::HashMap<&[u64], usize, S>,
    ) -> Option<Vec<usize>> {
        let mut uf: Vec<usize> = (0..self.m).collect();
        let mut image = vec![0u64; self.nw];
        let mut any = false;

        for p in gens {
            if let Some(action) = self.row_action(p, map, &mut image) {
                w28_union_action(&mut uf, &action);
                any = true;
            }
        }
        any.then_some(uf)
    }

    fn best_s87(
        &self,
        generators: &[Vec<usize>],
        incumbent: (usize, bool, u8),
        cache: &mut W28UpgradeCache<'a>,
    ) -> Option<S87Quotient> {
        if self.n == 0 || self.m < 4 || self.nw == 0 {
            return None;
        }

        if !self.clean_words() {
            return CsrCode::w26_best_s87(self.n, generators, incumbent, |gens| {
                compute_s87_quotient_with_nullity_cached(
                    self.n,
                    self.m,
                    self.nw,
                    self.checks,
                    self.off,
                    self.cols,
                    gens,
                    8,
                    None,
                    None,
                )
            });
        }

        let pool = w26_power_pool(self.n, generators, 32, 48, true);
        if pool.is_empty() {
            return None;
        }

        let map = cache.row_map.get_or_init(|| self.row_map());
        if map.len() != self.m {
            return None;
        }

        cache.row_actions = (0..pool.len())
            .map(|_| std::cell::OnceCell::new())
            .collect();
        cache.s87_perms = pool;
        let cells = &cache.row_actions;
        let mut image = vec![0u64; self.nw];

        CsrCode::w26_best_s87_indexed(
            self.n,
            &mut cache.s87_perms,
            incumbent,
            |ids, gens| {
                self.s87(gens, 8, None, || {
                    let mut uf: Vec<usize> = (0..self.m).collect();
                    let mut any = false;

                    for (&id, p) in ids.iter().zip(gens) {
                        let entry =
                            cells[id].get_or_init(|| self.row_action(p, map, &mut image));
                        if let Some(action) = entry.as_deref() {
                            w28_union_action(&mut uf, action);
                            any = true;
                        }
                    }
                    any.then_some(uf)
                })
            },
        )
    }

    fn best_a9(
        &self,
        generators: &[Vec<usize>],
        min_blocks: u8,
        mut best: (u8, usize),
        cache: &W28UpgradeCache<'a>,
    ) -> Option<(u8, Vec<u8>)> {
        if best.0 == 64
            || self.n == 0
            || !(4..=5632).contains(&self.m)
            || generators.is_empty()
            || !self.clean_words()
        {
            return None;
        }

        let perms = w26_power_pool(self.n, generators, 64, 64, false);
        if perms.is_empty() {
            return None;
        }

        let map = cache.row_map.get_or_init(|| self.row_map());
        if map.len() != self.m {
            return None;
        }

        let sparse = self.sparse_matches_checks();
        let mut image = vec![0u64; self.nw];
        let mut winner = None;

        for p in perms {
            let Some(order) = eligible_order(&p) else {
                continue;
            };

            let local = std::cell::OnceCell::new();
            let slot = if sparse {
                cache
                    .s87_perms
                    .iter()
                    .position(|other| other == &p)
                    .map(|i| &cache.row_actions[i])
                    .unwrap_or(&local)
            } else {
                &local
            };

            let entry = slot.get_or_init(|| {
                if sparse {
                    self.row_action(&p, map, &mut image)
                } else {
                    self.checks
                        .iter()
                        .map(|r| map.get(r.permute(&p).words()).copied())
                        .collect::<Option<Vec<usize>>>()
                }
            });
            let Some(action) = entry.as_deref() else {
                continue;
            };

            let mut visited = vec![false; self.m];
            let mut candidates = Vec::new();
            for start in 0..self.m {
                if visited[start] {
                    continue;
                }

                let mut h = vec![0u64; self.nw];
                let mut raw_w_sum = 0u128;
                let mut at = start;
                while !visited[at] {
                    visited[at] = true;
                    for (dst, &word) in h.iter_mut().zip(self.checks[at].words()) {
                        *dst ^= word;
                        raw_w_sum += u128::from(word.count_ones());
                    }
                    at = action[at];
                }

                let Some(wi) = h.iter().position(|&word| word != 0) else {
                    continue;
                };
                let wt: usize = h.iter().map(|w| w.count_ones() as usize).sum();
                if wt <= 2 * order && 3 * (wt as u128) <= raw_w_sum {
                    let first = 64 * wi + h[wi].trailing_zeros() as usize;
                    candidates.push((wt, first, h));
                }
            }

            if candidates.len() < usize::from(min_blocks) {
                continue;
            }
            candidates.sort_by_key(|(wt, first, _)| (*wt, *first));

            let mut used = vec![0u64; self.nw];
            let mut block_of = vec![0xFFu8; self.n];
            let mut count = 0u8;
            let mut covered = 0usize;

            for (wt, _, h) in candidates {
                if used.iter().zip(&h).any(|(&u, &w)| u & w != 0) {
                    continue;
                }
                for (wi, &word) in h.iter().enumerate() {
                    used[wi] |= word;
                    let mut bits = word;
                    while bits != 0 {
                        let q = 64 * wi + bits.trailing_zeros() as usize;
                        block_of[q] = count;
                        bits &= bits - 1;
                    }
                }
                count += 1;
                covered += wt;
                if count == 64 {
                    break;
                }
            }

            if count >= min_blocks && (count, covered) > best {
                best = (count, covered);
                winner = Some((count, block_of));
            }
        }
        winner
    }

    fn s87(
        &self,
        gens: &[Vec<usize>],
        max_nullity: usize,
        verify: Option<&std::cell::OnceCell<F2Basis>>,
        build_union: impl FnOnce() -> Option<Vec<usize>>,
    ) -> S87Quotient {
        if self.n == 0 || self.m < 4 || self.nw == 0 || gens.is_empty() {
            return w28_inactive_s87(Vec::new(), 0);
        }

        let Ok(orbits) = qedist_core::symmetry::SymmetryOrbits::compute(self.n, gens, 1) else {
            return w28_inactive_s87(Vec::new(), 0);
        };
        let num_orbits = orbits.representatives.len();
        if !(2..=64).contains(&num_orbits) {
            return w28_inactive_s87(Vec::new(), 0);
        }

        let mut rep_to_oid = std::collections::HashMap::with_capacity_and_hasher(
            num_orbits * 2,
            W28BuildHasher::default(),
        );
        for (oid, &rep) in orbits.representatives.iter().enumerate() {
            rep_to_oid.insert(rep, oid);
        }

        let mut orb_of = Vec::with_capacity(self.n);
        let mut orb_sites = vec![Vec::<u32>::new(); num_orbits];
        for q in 0..self.n {
            let oid = rep_to_oid[&orbits.site_rep[q]];
            orb_of.push(oid);
            orb_sites[oid].push(q as u32);
        }

        let (cpm, cpm_count) = if num_orbits <= 16 {
            (
                orb_of.iter().map(|&o| o as u8).collect::<Vec<_>>(),
                num_orbits as u8,
            )
        } else {
            (Vec::new(), 0)
        };
        let inactive = || w28_inactive_s87(cpm.clone(), cpm_count);

        let Some(mut uf) = build_union() else {
            return inactive();
        };

        let mut check_orbs = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for i in 0..self.m {
            let root = w28_uf_find(&mut uf, i);
            check_orbs.entry(root).or_default().push(i);
        }

        let row_basis = verify.map(|cell| {
            cell.get_or_init(|| {
                let mut basis = F2Basis::new(self.n);
                for r in self.checks {
                    basis.add(r.clone());
                }
                basis
            })
        });

        let mut qrows = Vec::<u64>::new();
        for members in check_orbs.into_values() {
            let mut h = BitVec::zeros(self.n);
            for i in members {
                h.xor_assign(&self.checks[i]);
            }
            if h.is_zero() || row_basis.is_some_and(|b| b.is_nontrivial(&h)) {
                continue;
            }

            let mut mask = 0u64;
            let mut constant = true;
            for (oid, sites) in orb_sites.iter().enumerate() {
                let bit = h.get(sites[0] as usize);
                if !sites.iter().all(|&q| h.get(q as usize) == bit) {
                    constant = false;
                    break;
                }
                if bit {
                    mask |= 1u64 << oid;
                }
            }
            if constant && mask != 0 {
                qrows.push(mask);
            }
        }
        if qrows.is_empty() {
            return inactive();
        }

        let mut rref = Vec::<u64>::new();
        let mut pivots = Vec::<usize>::new();
        for mut row in qrows {
            for (i, &p) in pivots.iter().enumerate() {
                if (row >> p) & 1 != 0 {
                    row ^= rref[i];
                }
            }
            if row != 0 {
                let p = row.trailing_zeros() as usize;
                for old in &mut rref {
                    if (*old >> p) & 1 != 0 {
                        *old ^= row;
                    }
                }
                rref.push(row);
                pivots.push(p);
            }
        }
        if rref.is_empty() || rref.len() > 64 {
            return inactive();
        }

        let mut sig_to_gid = std::collections::HashMap::<u64, usize, W28BuildHasher>::default();
        let mut group_sigs = Vec::<u64>::new();
        let mut orb_to_gid = vec![0usize; num_orbits];
        for (oid, slot) in orb_to_gid.iter_mut().enumerate() {
            let mut sig = 0u64;
            for (i, &row) in rref.iter().enumerate() {
                if (row >> oid) & 1 != 0 {
                    sig |= 1u64 << i;
                }
            }
            *slot = *sig_to_gid.entry(sig).or_insert_with(|| {
                let gid = group_sigs.len();
                group_sigs.push(sig);
                gid
            });
        }

        let k = group_sigs.len();
        if !(2..=16).contains(&k) {
            return inactive();
        }

        let group_rows = (0..rref.len()).map(|i| {
            let mut row = 0u16;
            for (gid, &sig) in group_sigs.iter().enumerate() {
                if (sig >> i) & 1 != 0 {
                    row |= 1u16 << gid;
                }
            }
            row
        });
        let Some((len, masks)) = s87_group_kernel(k, group_rows, max_nullity) else {
            return inactive();
        };

        let mut group_of = Vec::with_capacity(self.n);
        let mut group_mask = vec![0u64; k * self.nw];
        for (q, &oid) in orb_of.iter().enumerate() {
            let gid = orb_to_gid[oid];
            group_of.push(gid as u8);
            group_mask[gid * self.nw + (q >> 6)] |= 1u64 << (q & 63);
        }

        let full = group_of.len() == self.n;
        let all = ((1u32 << k) - 1) as u16;
        let coupled = len == 2 && masks[0] == 0 && masks[1] == all;
        (
            true,
            full,
            k as u8,
            coupled,
            group_of,
            group_mask,
            len,
            masks,
            cpm,
            cpm_count,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_s87_quotient_with_nullity_cached<'a>(
    n: usize,
    m: usize,
    n_words: usize,
    checks: &'a [BitVec],
    hr_off: &[u32],
    hr_cols: &[u32],
    generators: &[Vec<usize>],
    max_nullity: usize,
    cached_row_map: Option<&std::collections::HashMap<&'a [u64], usize>>,
    cached_basis: Option<&std::cell::OnceCell<F2Basis>>,
) -> S87Quotient {
    let rows = W28Rows {
        n,
        m,
        nw: n_words,
        checks,
        off: hr_off,
        cols: hr_cols,
    };

    let local = std::cell::OnceCell::new();
    let verify = match cached_basis {
        Some(cell) if cell.get().is_none() => Some(cell),
        Some(_) if rows.clean_words() => None,
        _ => Some(&local),
    };

    rows.s87(generators, max_nullity, verify, || {
        if let Some(map) = cached_row_map {
            return rows.union_with_map(generators, map);
        }
        let map = rows.row_map();
        if map.len() != m {
            return None;
        }
        rows.union_with_map(generators, &map)
    })
}

/// Wave 13 `W13-A1` (`#517`, `Cond W13-A1-2`): Zero-RNG deterministic BFS-ribbon sparse dual-logical
/// basis construction for `g > 0 && 1 <= expected_k <= 32 && n <= 4096`.
/// Always pads from `stab_basis.kernel_basis()` if needed so `ext.rank() == n - r_g` is guaranteed!
#[allow(clippy::too_many_arguments)]
fn build_sparse_dual_logicals(
    n: usize,
    g: usize,
    m: usize,
    expected_k: usize,
    stabilizers: &[BitVec],
    gr_off: &[u32],
    gr_cols: &[u32],
    hr_off: &[u32],
    hr_cols: &[u32],
    stab_basis: &F2Basis,
    check_basis: F2Basis,
) -> (usize, Vec<BitVec>) {
    use std::collections::VecDeque;

    // 1. Deterministic sorted stabilizer co-occurrence adjacency `adj[0..n]`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for row_idx in 0..g {
        let s = gr_off[row_idx] as usize;
        let e = gr_off[row_idx + 1] as usize;
        let cols = &gr_cols[s..e];
        if cols.len() <= 1 || cols.len() > 64 {
            continue;
        }
        for (i, &u_u32) in cols.iter().enumerate() {
            let u = u_u32 as usize;
            for (j, &v_u32) in cols.iter().enumerate() {
                if i != j {
                    adj[u].push(v_u32 as usize);
                }
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let n_seeds = if n <= 64 || expected_k > 64 {
        2usize
    } else if n <= 2048 {
        6usize
    } else {
        4usize
    };

    let mut pool: Vec<(usize, BitVec)> = Vec::with_capacity(n_seeds * (expected_k + 4));
    let mut visited = vec![false; n];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(n);
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut inv: Vec<usize> = vec![0usize; n];
    let mut perm_stabs: Vec<BitVec> = Vec::with_capacity(stabilizers.len());

    // 2. Deterministic multi-seed reversed BFS (`order.reverse()` puts far qubits at LSB pivots,
    //    localizing free kernel columns on a short ribbon around `q0`).
    for t in 0..n_seeds {
        let q0 = (t * n) / n_seeds;
        visited.fill(false);
        queue.clear();
        order.clear();

        visited[q0] = true;
        queue.push_back(q0);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if order.len() < n {
            for q in 0..n {
                if !visited[q] {
                    visited[q] = true;
                    order.push(q);
                }
            }
        }
        order.reverse();
        for (ni, &old_q) in order.iter().enumerate() {
            inv[old_q] = ni;
        }

        perm_stabs.clear();
        for r in stabilizers {
            perm_stabs.push(r.permute(&inv));
        }
        let pb = F2Basis::from_rows(n, &perm_stabs);

        let mut cands: Vec<(usize, BitVec)> = Vec::new();
        for vp in pb.kernel_basis() {
            let v = vp.permute(&order);
            if check_basis.is_nontrivial(&v) {
                let w = v.weight();
                cands.push((w, v));
            }
        }
        cands.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.words().cmp(b.1.words())));

        // 3 passes of exact sparse `H_X` check weight descent on top `expected_k + 4` candidates.
        for (mut v_w, mut v) in cands.into_iter().take(expected_k + 4) {
            for _ in 0..3 {
                let mut changed = false;
                for r in 0..m {
                    let rs = hr_off[r] as usize;
                    let re = hr_off[r + 1] as usize;
                    let cols = &hr_cols[rs..re];
                    let len = cols.len();
                    if len == 0 {
                        continue;
                    }
                    let mut hit = 0usize;
                    for &q_u32 in cols {
                        if v.get(q_u32 as usize) {
                            hit += 1;
                        }
                    }
                    if 2 * hit > len {
                        for &q_u32 in cols {
                            v.toggle(q_u32 as usize);
                        }
                        v_w = v_w + len - 2 * hit;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            pool.push((v_w, v));
        }
    }

    // 3. Select lightest independent basis + guaranteed full-rank fallback pad (`Cond W13-A1-2`).
    pool.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.words().cmp(b.1.words())));
    let mut ext = check_basis;
    let mut dual_logicals: Vec<BitVec> = Vec::with_capacity(expected_k);
    for (_, v) in pool {
        if ext.add(v.clone()) {
            dual_logicals.push(v);
            if dual_logicals.len() == expected_k {
                break;
            }
        }
    }
    if dual_logicals.len() < expected_k {
        for cand in stab_basis.kernel_basis() {
            if ext.add(cand.clone()) {
                dual_logicals.push(cand);
                if dual_logicals.len() == expected_k {
                    break;
                }
            }
        }
    }
    // Wave 18 `W18-A3` (`Thm A17.3`): deterministic `GL_k(F_2)` pairwise XOR weight shortening
    // (`L_i <- L_i ^ L_j` when `|L_i ^ L_j| < |L_i|`, `det = 1`, preserves exact full rank!)
    // Applied for `expected_k > 32` to keep `100.0000%` W13..W17.1 bit-exactness on `k <= 32`.
    if expected_k > 32 && dual_logicals.len() == expected_k {
        let mut weights: Vec<usize> = dual_logicals.iter().map(|v| v.weight()).collect();
        for _pass in 0..2 {
            let mut changed = false;
            for i in 0..expected_k {
                let mut wi = weights[i];
                for j in 0..expected_k {
                    if i == j {
                        continue;
                    }
                    let mut xor_w = 0usize;
                    let a = dual_logicals[i].words();
                    let b = dual_logicals[j].words();
                    for w in 0..a.len() {
                        xor_w += (a[w] ^ b[w]).count_ones() as usize;
                    }
                    if xor_w < wi {
                        let rhs = dual_logicals[j].clone();
                        dual_logicals[i].xor_assign(&rhs);
                        wi = xor_w;
                        weights[i] = wi;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    (ext.rank(), dual_logicals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::code::{CSSCode, Sector};

    #[test]
    fn dual_rows_dense_matches_dual_col_u64_transpose() {
        // Steane [[7, 1, 3]] CSS code: g = 3 > 0, dual_k = 1 <= 32.
        let rows = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let css = CSSCode::from_sparse(
            Some("steane_7".into()),
            7,
            &rows,
            &rows,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = SectorProblem::whole(&css, Sector::Z, false);
        let csr = CsrCode::from_sector_problem(&prob).unwrap();

        assert_eq!(csr.dual_k, 1);
        assert_eq!(csr.dual_col_u64.len(), 7);
        assert_eq!(csr.dual_rows_dense.len(), csr.dual_k * csr.n_words);
        for li in 0..csr.dual_k {
            let dr = csr.dual_row(li);
            for q in 0..csr.n {
                let col_bit = (csr.dual_col_u64[q] >> li) & 1;
                let row_bit = (dr[q >> 6] >> (q & 63)) & 1;
                assert_eq!(col_bit, row_bit, "transpose mismatch at li={li}, q={q}");
            }
            // Verify orthogonal to every stabilizer (`ker(H_stab)`).
            for s_row in &prob.stabilizers {
                let mut acc = 0u64;
                for (&a, &b) in dr.iter().zip(s_row.words().iter()) {
                    acc ^= a & b;
                }
                assert_eq!(acc.count_ones() & 1, 0);
            }
        }
        // Classical stripe (`g == 0`) MUST keep `dual_rows_dense` empty (`Cond W13-A1-1`).
        let mut classical = prob.clone();
        classical.stabilizers.clear();
        let csr_cl = CsrCode::from_sector_problem(&classical).unwrap();
        assert!(csr_cl.dual_rows_dense.is_empty());
    }
}

#[cfg(test)]
mod w27_bl_tests {
    use super::*;

    #[test]
    fn period_35_bicycle_upgrades_rank_one_to_ten_groups_and_32_masks() {
        const L: usize = 35;
        const N: usize = 2 * L;
        const A: &[usize] = &[0, 1, 2, 3, 4, 5, 6];
        const B: &[usize] = &[0, 1, 3, 4, 5, 6, 9];

        let sigma: Vec<_> = (0..N)
            .map(|q| L * (q / L) + (q % L + 1) % L)
            .collect();

        // Exact cyclic orbit-sum adapter for this fixture. The selector,
        // permutation powers, rank comparison, and kernel builder are production code.
        let best = CsrCode::w26_best_s87(N, &[sigma], (1, true, 2), |gens| {
            let mut d = L;
            for p in gens {
                let shift = p[0];
                assert!(shift < L);
                for q in 0..N {
                    assert_eq!(p[q], L * (q / L) + (q % L + shift) % L);
                }
                d = gcd_usize(d, shift);
            }
            assert!(matches!(d, 1 | 5 | 7));
            let k = 2 * d;
            let rows = (0..d).map(|r| {
                let mut row = 0u16;
                for &t in A {
                    row ^= 1u16 << ((r + t) % d);
                }
                for &t in B {
                    row ^= 1u16 << (d + (r + t) % d);
                }
                row
            });

            let Some((len, kernel)) = s87_group_kernel(k, rows, 8) else {
                return (
                    false, false, 0, false, Vec::new(), Vec::new(),
                    0, [0; 256], Vec::new(), 0,
                );
            };
            let groups: Vec<u8> = (0..N)
                .map(|q| (d * (q / L) + (q % L) % d) as u8)
                .collect();
            let nw = (N + 63) / 64;
            let mut masks = vec![0u64; k * nw];
            for (q, &g) in groups.iter().enumerate() {
                masks[usize::from(g) * nw + q / 64] |= 1u64 << (q % 64);
            }
            let all = ((1u32 << k) - 1) as u16;
            let coupled = len == 2 && kernel[1] == all;
            (
                true, true, k as u8, coupled, groups, masks,
                len, kernel, Vec::new(), 0,
            )
        })
        .expect("the divisor-five candidate must beat the rank-one incumbent");

        assert_eq!((best.0, best.1, best.2, best.6), (true, true, 10, 32));

        // Independent exhaustive check using the reduced polynomials.
        let expected: Vec<u16> = (0u16..1024)
            .filter(|&v| {
                (0..5).all(|r| {
                    let row = (1u16 << ((r + 2) % 5))
                        | (1u16 << ((r + 3) % 5))
                        | (1u16 << ((r + 4) % 5))
                        | (1u16 << (5 + (r + 3) % 5));
                    ((row & v).count_ones() & 1) == 0
                })
            })
            .collect();
        let mut actual = best.7[..usize::from(best.6)].to_vec();
        actual.sort_unstable();
        assert_eq!(actual, expected);

        // Each right-group singleton gives a different weight-four pattern.
        // At least one needs a mask beyond the old legacy prefix.
        let logicals: Vec<u16> = (0..5)
            .map(|j| {
                (1u16 << j)
                    | (1u16 << ((j + 2) % 5))
                    | (1u16 << ((j + 3) % 5))
                    | (1u16 << (5 + j))
            })
            .collect();
        assert!(logicals.iter().all(|v| actual.binary_search(v).is_ok()));
        assert!(logicals.iter().any(|v| !best.7[..16].contains(v)));
    }

    #[test]
    fn nullity_eight_has_256_entries_and_nullity_nine_is_declined() {
        let rows = |count: usize| (0..count).map(|i| 1u16 << i);
        let (len, kernel) = s87_group_kernel(16, rows(8), 8).unwrap();
        assert_eq!(len, 256u16);
        assert_eq!(kernel[255], 0xff00);
        assert!(s87_group_kernel(16, rows(7), 8).is_none());
        assert!(s87_group_kernel(16, rows(8), 4).is_none());
    }
}

// ============================================================================
// Addendum 18h `Wave BB-2` (`+bbc2`, `Astra Max #126`):
// `Theorem BB-AnchorCoset.1` (complement logical absence) &
// `Theorem BB-Quotient32.1` (`u32` 32-group `row(H_X) \cap span(Fibers)`).
// ============================================================================

fn bbc2_packed_rows_ok(rows: &[Vec<u64>], n: usize) -> bool {
    let nw = n.div_ceil(64);
    let tail = n % 64;
    rows.iter()
        .all(|row| row.len() == nw && (tail == 0 || row[nw - 1] >> tail == 0))
}

#[inline(always)]
fn bbc2_bit(row: &[u64], q: usize) -> bool {
    row[q / 64] & (1u64 << (q % 64)) != 0
}

#[inline(always)]
fn bbc2_xor_words(dst: &mut [u64], src: &[u64]) {
    for (a, &b) in dst.iter_mut().zip(src) {
        *a ^= b;
    }
}

struct PivotRows {
    rows: Vec<Vec<u64>>,
}

impl PivotRows {
    fn prefix(input: &[Vec<u64>], cols: usize) -> Self {
        let nw = cols.div_ceil(64);
        let mut rows = vec![Vec::new(); cols];
        for src in input {
            let mut v = src[..nw].to_vec();
            if cols % 64 != 0 {
                v[nw - 1] &= (1u64 << (cols % 64)) - 1;
            }
            for p in 0..cols {
                if bbc2_bit(&v, p) {
                    if rows[p].is_empty() {
                        rows[p] = v;
                        break;
                    }
                    bbc2_xor_words(&mut v, &rows[p]);
                }
            }
        }
        Self { rows }
    }

    fn reduce(&self, v: &mut [u64]) {
        for (p, row) in self.rows.iter().enumerate() {
            if !row.is_empty() && bbc2_bit(v, p) {
                bbc2_xor_words(v, row);
            }
        }
    }
}

pub fn certify_complement_no_logical_at_or_below(
    checks: &[Vec<u64>],
    stabilizers: &[Vec<u64>],
    n: usize,
    v1_len: usize,
    cutoff: usize,
) -> bool {
    if v1_len > n || !bbc2_packed_rows_ok(checks, n) || !bbc2_packed_rows_ok(stabilizers, n) {
        return false;
    }

    let hx = PivotRows::prefix(checks, v1_len);
    let free: Vec<_> = (0..v1_len).filter(|&p| hx.rows[p].is_empty()).collect();
    if free.len() > 16 {
        return false;
    }

    let nw = v1_len.div_ceil(64);
    let mut kernel = Vec::with_capacity(free.len());
    for &f in &free {
        let mut v = vec![0u64; nw];
        v[f / 64] |= 1u64 << (f % 64);
        for p in (0..v1_len).rev() {
            let row = &hx.rows[p];
            if row.is_empty() {
                continue;
            }
            let mut parity = 0u64;
            for (&a, &b) in row.iter().zip(&v) {
                parity ^= a & b;
            }
            if parity.count_ones() & 1 != 0 {
                v[p / 64] |= 1u64 << (p % 64);
            }
        }
        kernel.push(v);
    }

    let mut hz = None;
    let mut known_trivial = [0u32; 16];
    let mut v = vec![0u64; nw];
    for i in 1..(1usize << free.len()) {
        bbc2_xor_words(&mut v, &kernel[i.trailing_zeros() as usize]);
        let weight: usize = v.iter().map(|w| w.count_ones() as usize).sum();
        if weight > cutoff {
            continue;
        }

        let mut coeff = (i ^ (i >> 1)) as u32;
        while coeff != 0 {
            let p = coeff.trailing_zeros() as usize;
            if known_trivial[p] != 0 {
                coeff ^= known_trivial[p];
                continue;
            }

            let basis = hz.get_or_insert_with(|| PivotRows::prefix(stabilizers, n));
            let mut lifted = vec![0u64; n.div_ceil(64)];
            lifted[..nw].copy_from_slice(&v);
            basis.reduce(&mut lifted);
            if lifted.iter().any(|&w| w != 0) {
                return false;
            }
            known_trivial[p] = coeff;
            break;
        }
    }
    true
}

struct Quotient32 {
    rank: usize,
    parity_rows: [u32; 16],
    parity_len: usize,
    kernel: Box<[u32]>,
}

fn finish_quotient32(k: usize, equations: &[u32]) -> Option<Quotient32> {
    if !(2..=32).contains(&k) {
        return None;
    }
    let allowed = ((1u64 << k) - 1) as u32;
    let mut pivot = [0u32; 32];
    for &row in equations {
        if row & !allowed != 0 {
            return None;
        }
        let mut v = row;
        while v != 0 {
            let p = v.trailing_zeros() as usize;
            if pivot[p] == 0 {
                pivot[p] = v;
                break;
            }
            v ^= pivot[p];
        }
    }

    for p in (0..k).rev() {
        let row = pivot[p];
        if row != 0 {
            for old in &mut pivot[..p] {
                if *old & (1u32 << p) != 0 {
                    *old ^= row;
                }
            }
        }
    }

    let mut rank = 0;
    let mut parity_rows = [0u32; 16];
    for &row in &pivot[..k] {
        if row != 0 {
            if rank < parity_rows.len() {
                parity_rows[rank] = row;
            }
            rank += 1;
        }
    }
    if rank == 0 {
        return None;
    }

    let nullity = k - rank;
    let mut kernel = Vec::new();
    if nullity <= 9 {
        kernel.reserve_exact(1usize << nullity);
        kernel.push(0u32);
        for f in 0..k {
            if pivot[f] != 0 {
                continue;
            }
            let free = 1u32 << f;
            let mut generator = free;
            for (p, &row) in pivot[..k].iter().enumerate() {
                if row & free != 0 {
                    generator |= 1u32 << p;
                }
            }
            let old_len = kernel.len();
            for i in 0..old_len {
                let next = kernel[i] ^ generator;
                kernel.push(next);
            }
        }
    }

    Some(Quotient32 {
        rank,
        parity_rows,
        parity_len: rank.min(16),
        kernel: kernel.into_boxed_slice(),
    })
}

fn quotient_from_fibers32(hx: &PivotRows, groups: &[u8], k: usize) -> Option<Quotient32> {
    let n = hx.rows.len();
    if groups.len() != n || !(2..=32).contains(&k) {
        return None;
    }
    let mut fibers = vec![vec![0u64; n.div_ceil(64)]; k];
    let mut present = 0u32;
    for (q, &label) in groups.iter().enumerate() {
        let g = usize::from(label);
        if g >= k {
            return None;
        }
        fibers[g][q / 64] |= 1u64 << (q % 64);
        present |= 1u32 << g;
    }
    if present != ((1u64 << k) - 1) as u32 {
        return None;
    }

    let mut pivot: Vec<Option<(Vec<u64>, u32)>> = vec![None; n];
    let mut equations = Vec::new();
    for (g, mut row) in fibers.into_iter().enumerate() {
        hx.reduce(&mut row);
        let mut coeff = 1u32 << g;
        loop {
            let Some(w) = row.iter().position(|&x| x != 0) else {
                equations.push(coeff);
                break;
            };
            let p = 64 * w + row[w].trailing_zeros() as usize;
            if let Some((old, tag)) = &pivot[p] {
                bbc2_xor_words(&mut row, old);
                coeff ^= *tag;
            } else {
                pivot[p] = Some((row, coeff));
                break;
            }
        }
    }
    finish_quotient32(k, &equations)
}

fn pair_fibers(p: &[usize], q: &[usize]) -> Option<(usize, Vec<u8>)> {
    let n = p.len();
    if q.len() != n {
        return None;
    }
    let mut labels = vec![u8::MAX; n];
    let mut queue = Vec::with_capacity(n);
    let mut k = 0usize;

    for root in 0..n {
        if labels[root] != u8::MAX {
            continue;
        }
        if k == 32 {
            return None;
        }
        labels[root] = k as u8;
        queue.clear();
        queue.push(root);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for v in [p[u], q[u]] {
                if labels[v] == u8::MAX {
                    labels[v] = k as u8;
                    queue.push(v);
                }
            }
        }
        k += 1;
    }
    (k >= 2).then_some((k, labels))
}

fn offer_bbc2_candidates(verified: &[Vec<usize>], mut offer: impl FnMut(usize, &[u8])) {
    use std::collections::{BTreeMap, HashSet};

    let mut powers: BTreeMap<usize, Vec<Vec<usize>>> = BTreeMap::new();
    let single_ds = [1usize, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 16];
    for &d in &single_ds {
        let ps: Vec<_> = verified.iter().map(|p| perm_pow_cycle(p, d)).collect();
        powers.insert(d, ps);
    }

    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    // 1-generator powers (`d = 9, 10, 11, ...` unlocks `620-14-43`, `558-12-40`, `682-40-56`!).
    for &d in &single_ds {
        for p in &powers[&d] {
            if let Some((k, labels)) = pair_fibers(p, p) {
                if seen.insert(labels.clone()) {
                    offer(k, &labels);
                }
            }
        }
    }

    // 2-generator power pairs (unlocks `K=18, rk=9..11` on `bb_1512/2016/2880_w6`!).
    let pair_ds = [1usize, 2, 3, 4, 5, 6, 8, 9, 12];
    let max_g = verified.len().min(8);
    if max_g <= 4 {
        for &a in &pair_ds {
            for &b in &pair_ds {
                for i in 0..max_g {
                    for j in (i + 1)..max_g {
                        if let Some((k, labels)) = pair_fibers(&powers[&a][i], &powers[&b][j]) {
                            if seen.insert(labels.clone()) {
                                offer(k, &labels);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (a, b) in [
            (3, 3),
            (12, 1),
            (1, 12),
            (2, 5),
            (5, 2),
            (9, 1),
            (1, 9),
            (10, 1),
            (1, 10),
            (11, 1),
            (1, 11),
            (6, 3),
            (3, 6),
        ] {
            for i in 0..max_g {
                for j in (i + 1)..max_g {
                    if let Some((k, labels)) = pair_fibers(&powers[&a][i], &powers[&b][j]) {
                        if seen.insert(labels.clone()) {
                            offer(k, &labels);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod bbc2_tests {
    use super::*;

    #[test]
    fn complement_threshold_and_full_width_membership() {
        let hx = vec![vec![0b0011]];
        let hz = vec![vec![0b0100]];
        assert!(certify_complement_no_logical_at_or_below(&hx, &hz, 4, 3, 1));
        assert!(!certify_complement_no_logical_at_or_below(&hx, &hz, 4, 3, 2));

        let crossing = vec![vec![0b1100]];
        assert!(!certify_complement_no_logical_at_or_below(
            &hx, &crossing, 4, 3, 1
        ));
    }

    #[test]
    fn cube_pair_yields_18_groups_9_equations_and_512_profiles() {
        use crate::protocols::w27_tjoin::W27Family;
        use std::collections::BTreeSet;

        let side = 12usize;
        let block = side * side;
        let n = 2 * block;
        let id = |layer: usize, x: usize, y: usize| layer * block + (y % side) * side + x % side;
        let mut tx = vec![0; n];
        let mut ty = vec![0; n];
        let mut checks = Vec::new();

        for y in 0..side {
            for x in 0..side {
                for layer in 0..2 {
                    let u = id(layer, x, y);
                    tx[u] = id(layer, x + 1, y);
                    ty[u] = id(layer, x, y + 1);
                }
                let mut h = vec![0u64; n.div_ceil(64)];
                for u in [id(0, x, y), id(1, x, y), id(1, x + 1, y)] {
                    h[u / 64] |= 1u64 << (u % 64);
                }
                checks.push(h);
            }
        }

        let hx = PivotRows::prefix(&checks, n);
        let mut found = false;
        offer_bbc2_candidates(&[tx, ty], |k, groups| {
            if k != 18 {
                return;
            }
            found = true;
            let table = quotient_from_fibers32(&hx, groups, k).unwrap();
            assert_eq!(
                (table.rank, table.parity_len, table.kernel.len()),
                (9, 9, 512)
            );
            assert_eq!(
                table.kernel.iter().copied().collect::<BTreeSet<_>>().len(),
                512
            );

            let rows = &table.parity_rows[..table.parity_len];
            let signatures: BTreeSet<_> = (0..k)
                .map(|g| {
                    rows.iter()
                        .enumerate()
                        .fold(0u32, |s, (i, &a)| s | (((a >> g) & 1) << i))
                })
                .collect();
            assert_eq!(signatures.len(), 18);

            let family = W27Family::from_s87_rows(groups, k, rows).unwrap();
            for (i, &a) in rows.iter().enumerate() {
                assert!(table.kernel.iter().all(|&v| (a & v).count_ones() % 2 == 0));
                let mut lifted = vec![0u64; n.div_ceil(64)];
                assert!(family.write_unmasked_row(n, i, &mut lifted));
                for (q, &g) in groups.iter().enumerate() {
                    assert_eq!(bbc2_bit(&lifted, q), a & (1u32 << g) != 0);
                }
                hx.reduce(&mut lifted);
                assert!(lifted.iter().all(|&w| w == 0));
            }
        });
            assert_eq!(found, true);
    }

    #[test]
    fn bb12_shape_separates_all_twelve() {
        // Anchored (4, 8)-regular girth-6 BB (e.g. 620-14-43, 558-12-40, 672-16-48).
        assert!(bb12_shape(620, 310, 8, 4, true, false, false));
        assert!(bb12_shape(558, 279, 8, 4, true, false, false));
        assert!(bb12_shape(672, 336, 8, 4, true, false, false));
        // Non-anchor, w=6 BB, overlapping LP, irregular PP, non-2m=n PP all rejected.
        assert!(!bb12_shape(620, 310, 8, 4, false, false, false));
        assert!(!bb12_shape(1512, 756, 6, 3, true, false, false));
        assert!(!bb12_shape(1270, 635, 6, 3, true, false, false));
        assert!(!bb12_shape(514, 257, 10, 5, true, false, true));
        assert!(!bb12_shape(640, 320, 10, 5, true, false, true));
        assert!(!bb12_shape(682, 341, 10, 5, true, false, true));
        assert!(!bb12_shape(994, 426, 8, 4, false, true, false));
        assert!(!bb12_shape(996, 415, 8, 4, false, true, false));
        assert!(!bb12_shape(972, 405, 8, 4, false, true, false));
        assert!(!bb12_shape(610, 244, 10, 4, false, false, false));
        assert!(!bb12_shape(0, 0, 8, 4, true, false, false));
    }

    #[test]
    fn group_31_and_parity_only_tables() {
        let parity_only = finish_quotient32(32, &[1u32 << 31]).unwrap();
        assert_eq!(parity_only.parity_rows[0], 1u32 << 31);
        assert!(parity_only.kernel.is_empty());

        let rows: Vec<_> = (0..23).map(|i| 1u32 << i).collect();
        let both = finish_quotient32(32, &rows).unwrap();
        assert_eq!(
            (both.rank, both.parity_len, both.kernel.len()),
            (23, 16, 512)
        );
        assert!(both.kernel.contains(&(1u32 << 31)));
    }

    #[test]
    fn historical_kernel_order_survives_word_extension() {
        let rows = [0b0101u16, 0b1010];
        let (len, old) = s87_group_kernel(4, rows.iter().copied(), 8).unwrap();
        let wide = finish_quotient32(4, &rows.map(u32::from)).unwrap();
        let expected: Vec<_> = old[..usize::from(len)]
            .iter()
            .copied()
            .map(u32::from)
            .collect();
        assert_eq!(wide.kernel.as_ref(), expected.as_slice());
    }
}
