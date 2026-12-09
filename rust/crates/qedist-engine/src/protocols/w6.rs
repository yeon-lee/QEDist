//! Single Monomorphized Wave 6 Tournament Protocol (`W6Protocol`, `ENABLE_W6 = true`).
//!
//! Covers ALL tournament contenders (`W6-A..G`, `P_best_w6..w15`) via ONE single monomorphization.
//! Wave 14.3 (`W14.3-CPU-2`, `#599` #3 + `#602`): outlines `post_dual_w6`, `pre_branch_w6`, and
//! 5-tier OSG-safe `pre_bound`/`post_bound`/`select_check` dispatchers so `dfs_entry_*` shrinks
//! from `168 KiB -> < 30 KiB` with `0` baseline SSE2 drops and strictly OSG-safe ISA attrs!

use crate::csr::CsrCode;
use crate::protocols::{
    a1, a11, a3, a4, a8, s12, s12_d4, s14, s18_tightker, s1a, s2, s3, s4a_s5a, s6, s7,
};
use crate::protocols::{PruneDecision, PruneReason, SearchProtocol};
use crate::simd::IsaLevel;
use crate::state::{BranchOption, SearchState, SolverConfig};
use crate::w6_flags::W6Flags;

#[derive(Clone)]
pub struct W6Protocol {
    pub w6: W6Flags,
    isa_level: IsaLevel,
    a3_pre: a3::A3Protocol<2, true>,
    s2: s2::S2Protocol,
    s6: s6::S6aProtocol,
    a8: a8::A8Protocol,
    a1b: Option<a1::A1bProtocol>,
    use_a1b_sector: bool,
    s1a: s1a::S1aProtocol,
    s45: s4a_s5a::S4aProtocol<true, true>,
    a3_post: a3::A3Protocol<3, false>,
    s7: s7::S7aProtocol,
    w27_lift4: Option<std::sync::Arc<super::w25_lift4::WideIndex>>,
    pp_moat: Option<std::sync::Arc<super::w29_pp_moat::PpDisjointFams>>,
    // W31-BOUNDS
    w31_stab: Option<std::sync::Arc<super::w31_bounds_stab::W31DeepStab>>,
    w31_qbfs: Option<std::sync::Arc<super::w31_bounds_qbfs::W31QbfsTable>>,
    w32_sectors: Option<std::sync::Arc<super::w32_bounds_sectors::W32SectorTable>>,
    // === W33-BOUNDS ===
    w33_lexorb: Option<std::sync::Arc<super::w33_bounds_lexorb::W33LexOrb>>,
    // === W34-BOUNDS ===
    w34_lowk: Option<std::sync::Arc<super::w34_bounds_lowk::W34LowKData>>,
}

impl W6Protocol {
    /// Build `W6Protocol` and the transformed `CsrCode` (applying `S3` + `S2` unless `A1b` hybrid
    /// activates on this sector per `Cond C2 / Cond A1b-Hybrid-1..6`!).
    pub fn build(code: &CsrCode, config: &SolverConfig) -> (CsrCode, Self) {
        let w6 = config.w6;
        let isa_level =
            crate::simd::resolve_isa_level(config.force_isa).unwrap_or(IsaLevel::Scalar);
        // Cond A1b-Hybrid-1..6 + Cond W19-A1b: check if `W6-G` adaptive `A1b` should take over this sector
        // (only when `anchor_site == 0 && !is_anchor_subproblem` and large point-stabilizer orbits exist!).
        let (a1b_opt, use_a1b_sector) =
            if w6.a9_a1b_hybrid && code.anchor_site == 0 && !code.is_anchor_subproblem {
            let a1b = a1::A1bProtocol::build(code);
            let active = a1b.has_large_stabilizer(4);
            if active {
                (Some(a1b), true)
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };

        let anchor_ok = w6.w29_bb_quot_coset
            && !use_a1b_sector
            && code.anchor_coset_certified
            && config.cutoff <= code.anchor_coset_cutoff;
        let (mut work_code, s2_proto) = if use_a1b_sector {
            // Cond C2: skip S2/S3 when A1b orbital branching owns this sector!
            let mut wc = code.clone();
            wc.init_w28_comp_from_pre_s2_w29(
                code,
                config.cutoff,
                config.use_coset_pruning,
                false,
                w6.w28_r3b_coset,
                w6.w29_bb_quot_coset,
                false,
            );
            (wc, s2::S2Protocol::disabled())
        } else {
            let s3_code = s3::augment_s3_tier1(code, config.use_coset_pruning);
            let (mut wc, s2_p) = s2::build_s2(&s3_code, config.use_coset_pruning);
            // Wave 9 `W9-A2` (`A11-Span`) & Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan`):
            // build from `s3_code` BEFORE `S2` drops `q_min` (`Cond W9-A2-2/4/8a/8b`, `Cond W11-A2-1..7a`)!
            wc.init_a11_v2_from_pre_s2(
                &s3_code,
                config.cutoff,
                config.use_coset_pruning,
                false,
                w6.w9_a11_2g,
                w6.w11_a2_span,
            );
            wc.init_a11_tri_from_pre_s2_w29(
                &s3_code,
                config.use_coset_pruning,
                false,
                w6.w20_a11_tri,
                w6.w25b_tri_sat,
                anchor_ok,
            );
            wc.init_w25_strict_from_pre_s2_w29(
                &s3_code,
                config.cutoff,
                config.use_coset_pruning,
                false,
                w6.w25_strict_coset,
                w6.w27_p1_wide,
                anchor_ok,
            );
            wc.init_w28_comp_from_pre_s2_w29(
                &s3_code,
                config.cutoff,
                config.use_coset_pruning,
                false,
                w6.w28_r3b_coset,
                w6.w29_bb_quot_coset,
                anchor_ok,
            );
            (wc, s2_p)
        };
        if w6.w11_a1_hom {
            work_code.apply_a12_tail_root_cutoff();
        }
        if w6.w27_p1_wide
            && (4097..=5632).contains(&work_code.n)
            && work_code.g > 0
            && (1..=256).contains(&work_code.dual_k)
        {
            work_code.upgrade_sparse_dual_logicals_w27();
        }
        if w6.w25b_family_cuts {
            work_code.init_w25b_hx_pairs_w27(true, w6.w27_p1_wide, w6.w27_p1_tjoin);
        }
        if (w6.w26_sym_canon || w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin || w6.w29_bb_quot_coset)
            && !work_code.generators.is_empty()
        {
            work_code.upgrade_s87_and_a9_w29(w6.w29_bb_quot_coset);
        }
        if w6.w26_r1_quotient {
            work_code.init_w26_quotient(true);
        } else if w6.w25b_s18_ceil && !use_a1b_sector {
            work_code.init_w25b_quotient(true);
        }

        let a3_pre = a3::A3Protocol::<2, true>::build(&work_code);
        let s6_proto =
            s6::S6aProtocol::build(&work_code, config.use_parity_cutoff, config.use_coset_pruning);
        let use_coset = config.use_coset_pruning && work_code.g > 0;
        let a8_proto = if use_a1b_sector {
            a8::A8Protocol::disabled()
        } else {
            a8::A8Protocol::build_with_r1_w22_w25_w25b_w27_w29_anchor_bb9(
                &work_code,
                w6.w18_r1_sbp && (config.use_coset_pruning || work_code.g == 0),
                w6.w19_r1_b2 && (config.use_coset_pruning || work_code.g == 0),
                w6.w22_a8_sym,
                w6.w25_strict_coset,
                w6.w25b_a8_b2,
                w6.w27_p1_wide,
                w6.w29_bb_canon,
                anchor_ok,
                w6.w29_bb_full_trans_a8,
            )
        };
        let s1a_proto = s1a::S1aProtocol::new(use_coset);
        let s45_proto = s4a_s5a::S4aProtocol::<true, true>::with_wave9(
            use_coset,
            w6.w7_s4_persist,
            w6.w9_ea_comp,
        );
        let a3_post = a3::A3Protocol::<3, false>::build_with_bb(&work_code, w6.w29_bb_a3_d2);
        let w27_lift4 = if w6.w27_lift4
            && work_code.single_word_checks
            && !work_code.var_checks_packed.is_empty()
            && work_code.has_u16_hr
            && work_code.n <= 5632
            && work_code.m <= 5632
            && (work_code.max_row > 8 || work_code.n > 4096 || work_code.m > 1500)
        {
            Some(std::sync::Arc::new(
                super::w25_lift4::WideIndex::build_with_caps(
                    10,
                    10,
                    5632,
                    5632,
                    work_code.n,
                    work_code.m,
                    |r| work_code.hr_u16(r),
                    |v| work_code.vc_packed(v),
                ),
            ))
        } else {
            None
        };
        let mut pp_moat_raw = if w6.w29_pp_moat {
            super::w29_pp_moat::build_pp_disjoint_fams_from_csr(
                &work_code,
                super::w29_pp_moat::MAX_PAIRS,
            )
        } else {
            None
        };
        let mut hx_u16_cached: Option<Vec<Vec<u16>>> = None;
        let mut fib64_for_bank: Option<super::w29_bb_fib64::Fib> = None;
        if (w6.w29_bb_fib64_moat || w6.w29_bb_branch || w6.w29_bb_fib_schur)
            && !work_code.generators.is_empty()
            && code.n == work_code.n
            && work_code.n > 0
            && work_code.n < u16::MAX as usize
            && work_code.m > 0
            && work_code.m <= 2048
            && work_code.max_row <= 10
            && code.g > 0
            && code.max_stab_wt <= 10
        {
            let mut hx_u16: Vec<Vec<u16>> = Vec::with_capacity(work_code.m);
            let mut ok_rows = true;
            for r in 0..work_code.m {
                let s = work_code.hr_off[r] as usize;
                let e = work_code.hr_off[r + 1] as usize;
                if s == e || e - s > 10 {
                    ok_rows = false;
                    break;
                }
                hx_u16.push(work_code.hr_cols[s..e].iter().map(|&q| q as u16).collect());
            }
            let mut hz_u16: Vec<Vec<u16>> = Vec::with_capacity(code.g);
            if ok_rows {
                for r in 0..code.g {
                    let s = code.gr_off[r] as usize;
                    let e = code.gr_off[r + 1] as usize;
                    if s == e || e - s > 10 {
                        ok_rows = false;
                        break;
                    }
                    hz_u16.push(code.gr_cols[s..e].iter().map(|&q| q as u16).collect());
                }
            }
            if ok_rows {
                if let Some(geo) = super::w29_bb_fib64::geometry(
                    work_code.n,
                    &hx_u16,
                    &hz_u16,
                    &work_code.generators,
                ) {
                    let lo = if work_code.s87_active && work_code.s87_k_groups >= 18 {
                        33
                    } else {
                        17
                    };
                    let built_fib = super::w29_bb_fib64::build_fib_quot64(
                        &hx_u16,
                        &hz_u16,
                        &geo,
                        lo,
                        64,
                    );
                    if w6.w29_bb_fib64_moat || w6.w29_bb_branch {
                        if let Some(ref f) = built_fib {
                            work_code.w29_fib64 = Some(std::sync::Arc::new(f.clone()));
                        }
                    }
                    fib64_for_bank = built_fib;
                    if w6.w29_bb_fib64_moat {
                        let mut adj = vec![[0u64; 32]; hx_u16.len()];
                        pp_moat_raw = super::w29_pp_moat::build_pp_disjoint_fams_w29(
                            work_code.n,
                            &hx_u16,
                            &geo,
                            super::w29_pp_moat::MAX_PAIRS,
                            &mut adj,
                            pp_moat_raw,
                        );
                        if let Some(ref mut f) = pp_moat_raw {
                            f.s87 = super::w29_pp_moat::PpMoatS87::build_best(
                                &work_code,
                                f,
                                &hx_u16,
                            );
                        }
                    }
                }
                hx_u16_cached = Some(hx_u16);
            }
        }
        if w6.w29_bb_fib_schur
            && work_code.n > 0
            && work_code.n <= 3072
            && work_code.m > 0
            && work_code.m <= usize::from(u16::MAX) + 1
        {
            let hx_owned: Vec<Vec<u16>>;
            let hx_ref: &[Vec<u16>] = if let Some(ref cached) = hx_u16_cached {
                cached.as_slice()
            } else {
                let mut rows = Vec::with_capacity(work_code.m);
                for r in 0..work_code.m {
                    let s = work_code.hr_off[r] as usize;
                    let e = work_code.hr_off[r + 1] as usize;
                    rows.push(work_code.hr_cols[s..e].iter().map(|&q| q as u16).collect());
                }
                hx_owned = rows;
                hx_owned.as_slice()
            };
            let fib_arg = fib64_for_bank
                .as_ref()
                .filter(|f| f.rank <= 32)
                .map(|f| (&f.of[..], &f.coeff[..f.rank]));
            if let Some(bank) =
                super::w29_bb_fib64::build_bb_bank(work_code.n, hx_ref, fib_arg)
            {
                if !bank.cuts.is_empty() {
                    work_code.w29_bb_bank = Some(std::sync::Arc::new(bank));
                }
            }
        }
        let pp_moat = pp_moat_raw.map(std::sync::Arc::new);

        let use_deep_stab = w6.w31_deep_stab && (work_code.max_row <= 7 || work_code.n >= 1000);
        let w31_stab = if (use_deep_stab || (w6.w31_coset_canon && use_coset)) && !use_a1b_sector
        {
            super::w31_bounds_stab::W31DeepStab::build_full(
                &work_code,
                Some(code),
                use_deep_stab,
                w6.w31_coset_canon && use_coset,
            )
            .map(std::sync::Arc::new)
        } else {
            None
        };
        let w31_qbfs = if w6.w31_quot_bfs {
            super::w31_bounds_qbfs::W31QbfsTable::build(&work_code).map(std::sync::Arc::new)
        } else {
            None
        };
        let w32_sectors = if w6.w32_bb_sectors || w6.w32_fold_pairs {
            super::w32_bounds_sectors::W32SectorTable::build(
                &work_code,
                w6.w32_bb_sectors,
                w6.w32_fold_pairs,
            )
            .map(std::sync::Arc::new)
        } else {
            None
        };
        let w33_lexorb = if (w6.w33_lex_orb || (w6.w33_lex_stab && use_coset)) && !use_a1b_sector {
            super::w33_bounds_lexorb::W33LexOrb::build_full(
                &work_code,
                Some(code),
                w6.w33_lex_orb,
                w6.w33_lex_stab && use_coset,
            )
            .map(std::sync::Arc::new)
        } else {
            None
        };
        let w34_lowk = if w6.w34_lowk {
            super::w34_bounds_lowk::W34LowKData::build(&work_code).map(std::sync::Arc::new)
        } else {
            None
        };
        let proto = Self {
            w6,
            isa_level,
            a3_pre,
            s2: s2_proto,
            s6: s6_proto,
            a8: a8_proto,
            a1b: a1b_opt,
            use_a1b_sector,
            s1a: s1a_proto,
            s45: s45_proto,
            a3_post,
            s7: s7::S7aProtocol,
            w27_lift4,
            pp_moat,
            w31_stab,
            w31_qbfs,
            w32_sectors,
            w33_lexorb,
            w34_lowk,
        };
        (work_code, proto)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_pp_moat_hook(
        &self,
        code: &CsrCode,
        w6: &W6Flags,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
        use_d4: bool,
        run_fib: bool,
        tag_prefix: &'static str,
    ) -> (PruneDecision, Option<(i64, i64, i64)>) {
        use super::w29_pp_moat::{
            fib_d4_can_fast, radar_extra_a, run_pp_multimoat_d2_with_s87,
            run_pp_multimoat_d4_with_s87, Decision, Grid, PpMoatScratch, PpS87Query, View,
        };

        let Some(fams) = self.pp_moat.as_deref() else {
            return (PruneDecision::Continue, None);
        };
        if state.sw < 2 {
            return (PruneDecision::Continue, None);
        }
        let nw = fams.nw;
        if state.free_mask.len() < nw || state.syndrome.len() < code.m_words {
            return (PruneDecision::Continue, None);
        }

        // Exact parity-adjusted remaining budget (identical to `w6.rs:1442-1448`!).
        let mismatch = code.parity.even && ((wt ^ budget) & 1) != 0;
        if mismatch && (budget == 0 || state.s12_exact_wt) {
            state.set_trace_tag("w6:pp_moat_even");
            return (PruneDecision::Prune(PruneReason::Even), None);
        }
        let eff_b = budget - usize::from(mismatch);

        // Extract total & check cheap gap gate before touching scratch.
        let total_i64 = if use_d4 {
            if !state.d4_valid
                || state.d4_scratch.total < 0
                || state.d4_scratch.b0.len() < nw
                || state.d4_scratch.b1.len() < nw
                || state.d4_scratch.b2.len() < nw
            {
                return (PruneDecision::Continue, None);
            }
            let t = state.d4_scratch.total;
            let gap4 = 4 * (eff_b as i64) - t;
            if gap4 < 0 {
                state.set_trace_tag(tag_prefix);
                return (PruneDecision::Prune(PruneReason::Fractional), None);
            }
            if gap4 > 48 {
                return (PruneDecision::Continue, None);
            }
            t
        } else {
            if !state.used_bitboard_d2
                || state.completion_denom != 2
                || state.completion_total < 0
                || state.load_ge1.len() < nw
                || state.load_ge2.len() < nw
            {
                return (PruneDecision::Continue, None);
            }
            let t = state.completion_total;
            let gap2 = 2 * (eff_b as i64) - t;
            if gap2 < 0 {
                state.set_trace_tag(tag_prefix);
                return (PruneDecision::Prune(PruneReason::Fractional), None);
            }
            let legacy_a = gap2 <= 28;
            let allow_a = legacy_a
                || (w6.w29_pp2_radar && radar_extra_a(code.max_row, wt, eff_b as i64, gap2));
            if !allow_a {
                return (PruneDecision::Continue, None);
            }
            t
        };

        let allow_lock = !w6.w29_pp_moat_nolock
            && !self.use_a1b_sector
            && !(state.defer_work_stealing && wt <= a1::MAX_ORBITAL_DEPTH);

        let s87_cfg = if w6.w29_pp2_s87 {
            Some(PpS87Query {
                s87_syn: (state.s87_syn & 0xFFFF) as u16,
                exact: !mismatch && state.s12_exact_wt,
                parity: if code.parity.even {
                    Some((wt & 1) as u32)
                } else {
                    None
                },
                compute_locks: allow_lock,
            })
        } else {
            None
        };

        // Ensure lazy worker-local scratch (`0 B` when inactive).
        let scratch = state
            .w29_pp_moat
            .get_or_insert_with(|| Box::new(PpMoatScratch::new(fams)));
        scratch.fill_terminals_from_syndrome(&state.syndrome, code.m);

        let alive_slice = if state.u_alive_valid && state.u_alive.len() >= nw {
            Some(&state.u_alive[..nw])
        } else {
            None
        };

        let terms = std::mem::take(&mut scratch.terminals);
        let decision = {
            let view = if use_d4 {
                View {
                    free: &state.free_mask[..nw],
                    alive: alive_slice,
                    terminals: &terms,
                    lo: &state.d4_scratch.b0[..nw],
                    hi: &state.d4_scratch.b1[..nw],
                    top: &state.d4_scratch.b2[..nw],
                    total: total_i64 as u32,
                    eff_b: eff_b as u32,
                }
            } else {
                View {
                    free: &state.free_mask[..nw],
                    alive: alive_slice,
                    terminals: &terms,
                    lo: &state.load_ge1[..nw],
                    hi: &state.load_ge2[..nw],
                    top: &[],
                    total: total_i64 as u32,
                    eff_b: eff_b as u32,
                }
            };
            let dec = if use_d4 {
                run_pp_multimoat_d4_with_s87(
                    fams,
                    &view,
                    scratch,
                    Grid::EvenWorkingCapacity,
                    fams.num_pairs(),
                    s87_cfg,
                )
            } else {
                run_pp_multimoat_d2_with_s87(
                    fams,
                    &view,
                    scratch,
                    Grid::EvenWorkingCapacity,
                    fams.num_pairs(),
                    s87_cfg,
                )
            };
            if matches!(dec, Decision::Keep)
                && use_d4
                && run_fib
                && (4 * (eff_b as i64) - total_i64) <= 12
            {
                let exact = if !mismatch && state.s12_exact_wt {
                    Some(eff_b)
                } else {
                    None
                };
                let parity = if code.parity.even {
                    Some(wt & 1)
                } else {
                    None
                };
                let mut fib_pruned = false;
                for fam in 0..fams.groups.len() {
                    if !fib_d4_can_fast(fams, code, &state.syndrome, fam, &view, exact, parity) {
                        fib_pruned = true;
                        break;
                    }
                }
                if fib_pruned {
                    Decision::PackedPrune
                } else {
                    dec
                }
            } else {
                dec
            }
        };
        scratch.terminals = terms;
        let radar_cert = if !use_d4 && matches!(decision, Decision::Keep) {
            let c = i64::from(scratch.scale) * 2i64;
            let total_ticks = i64::from(scratch.scale) * total_i64 + (scratch.dual as i64);
            Some((eff_b as i64, c, total_ticks))
        } else {
            None
        };

        match decision {
            Decision::BasePrune | Decision::OddConflict | Decision::PackedPrune => {
                // NEVER call `w28_replay::emit_cert_on_s12_d4_prune` here (PP-MultiMoat is not a D4 plane cert!).
                state.set_trace_tag(tag_prefix);
                return (PruneDecision::Prune(PruneReason::Fractional), None);
            }
            Decision::Keep => {}
        }

        // Theorem PP-MM.2: Exact Lock-0 trail mutation (strictly guarded on A1b orbital depth!).
        if !allow_lock {
            return (PruneDecision::Continue, radar_cert);
        }
        let dead = std::mem::take(&mut state.w29_pp_moat.as_mut().unwrap().dead);
        if dead.is_empty() {
            state.w29_pp_moat.as_mut().unwrap().dead = dead;
            return (PruneDecision::Continue, radar_cert);
        }

        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        let mut blocked = 0usize;
        let mut zero_avail = false;
        for &q_u16 in &dead {
            let q = q_u16 as usize;
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            if (state.free_mask[w] & bit) == 0 {
                continue;
            }
            if !state.block_site_and_queue_unit(code, q) {
                zero_avail = true;
                break;
            }
            // Keep `u_alive`, `d4_scratch`, and `load_ge1/2` strictly `⊆ free_mask`!
            if state.u_alive_valid && w < state.u_alive.len() && (state.u_alive[w] & bit) != 0 {
                state.u_alive[w] &= !bit;
                state.u_alive_count -= 1;
            }
            if state.d4_valid && w < state.d4_scratch.b0.len() {
                state.d4_scratch.b0[w] &= !bit;
                state.d4_scratch.b1[w] &= !bit;
                state.d4_scratch.b2[w] &= !bit;
            }
            if state.used_bitboard_d2 && w < state.load_ge1.len() {
                state.load_ge1[w] &= !bit;
                state.load_ge2[w] &= !bit;
            }
            blocked += 1;
        }
        let had_unit = !state.s1_unit_q.is_empty();
        state.s1_unit_q.clear();
        state.s1_sat_q.clear();
        state.w29_pp_moat.as_mut().unwrap().dead = dead;

        if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
            state.set_trace_tag("w6:pp_moat_lock_zero");
            return (PruneDecision::Prune(PruneReason::Fractional), None);
        }
        if blocked > 0 {
            state.s1_need_full_scan = true;
            if state.w29_pp_moat_restarts < 2 && (had_unit || blocked >= 4) {
                state.w29_pp_moat_restarts += 1;
                if tag_prefix != "w6:pp_moat_c" || had_unit {
                    state.s18_rearm = true;
                }
                state.prep_restart = true;
            }
        }
        (
            PruneDecision::Continue,
            if state.prep_restart { None } else { radar_cert },
        )
    }

    #[inline(always)]
    fn pre_bound_inner(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        // Wave 33 Pillar 4A (`--w33-dag-nogood` / `+w33dagnogood`) or Wave 31 `W31-B4` (`+w31nogood`):
        // capture true frame-entry metadata BEFORE `A3`/`S87`/`S6a`/`A8`/`S1a` and check nogood table!
        if self.w6.w33_dag_nogood
            && super::w33_bounds_dagnogood::on_enter_and_lookup(
                code,
                state,
                *wt,
                *budget,
                self.s1a.use_coset,
            )
        {
            state.set_trace_tag("w6:w33_dagnogood");
            return PruneDecision::Prune(PruneReason::Custom);
        } else if self.w6.w31_nogood
            && !self.w6.w33_dag_nogood
            && super::w31_bounds_nogood::on_node_enter_and_lookup(code, state, *wt, *budget)
        {
            state.set_trace_tag("w6:w31_nogood");
            return PruneDecision::Prune(PruneReason::Custom);
        }
        // 1. Leaf-First A3-2 (budget <= 2) — Thm 20.2!
        match self.a3_pre.pre_bound(code, state, wt, budget) {
            PruneDecision::Continue => {}
            other => {
                state.set_trace_tag("w6:a3_pre");
                return other;
            }
        }
        // 2. W6-G: 1-cycle A9a C_P-quotient mod-2 parity cut!
        if self.w6.a9_a1b_hybrid
            && code.a9_active
            && (state.blk_syn.count_ones() as usize) > *budget
        {
            state.set_trace_tag("w6:a9a");
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        if (self.w6.w26_r3a_s87_5bin || self.w6.w27_p1_tjoin)
            && !code.s87_active
            && code.a9_active
            && self.w6.a9_a1b_hybrid
        {
            match s18_tightker::a9_eval_node_w27(code, state, *wt, budget, false, true) {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:a9_pre");
                    return other;
                }
            }
        }
        // 2a. Wave 20 `W20-A1`/`W20-S87` + Wave 21 `W21-A4a`:
        if self.w6.w20_s87_parity
            && code.s87_active
            && (self.w6.w21_clean_cpu || code.s87_ker_len > 1)
        {
            match s18_tightker::s87_eval_node_or_probe(
                code,
                state,
                *wt,
                budget,
                false,
                true,
                self.w6.w26_r3a_s87_5bin || self.w6.w27_p1_tjoin,
            ) {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:s87_pre");
                    return other;
                }
            }
        }
        // 2b. W6-F: Sound L2 A4-CDCL pure-syndrome nogood lookup (`Cond A4-1..5`)!
        if self.w6.a4_nogood
            && !self.w6.w31_nogood
            && !self.w6.w33_dag_nogood
            && a4::lookup(code, state, *wt, *budget)
        {
            state.set_trace_tag("w6:a4_nogood");
            return PruneDecision::Prune(PruneReason::Custom);
        }
        // 3. S2 (when not A1b sector)
        if !self.use_a1b_sector {
            match self.s2.pre_bound(code, state, wt, budget) {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:s2");
                    return other;
                }
            }
        }
        // 4. S6a (per-root tail guard)
        let s6_wt0 = *wt;
        let s6_b0 = *budget;
        let s6_blk0 = state.trail_mark();
        match self.s6.pre_bound(code, state, wt, budget) {
            PruneDecision::Continue => {
                if *wt != s6_wt0 || *budget != s6_b0 || state.trail_mark() > s6_blk0 {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                }
            }
            other => {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag("w6:s6a");
                return other;
            }
        }
        // 5. A8 (when not A1b sector) + Wave 9 `W9-A1` (`A8-Frontier` active frontier window).
        if !self.use_a1b_sector {
            let a8_blk0 = state.trail_mark();
            match self.a8.pre_bound(code, state, wt, budget) {
                PruneDecision::Continue => {
                    if state.trail_mark() > a8_blk0 {
                        state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    }
                }
                other => {
                    state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                    state.set_trace_tag("w6:a8");
                    return other;
                }
            }
            if self.w6.w9_a8_frontier && state.a8_root_active {
                if let Some((lo, q_max, front_q)) = self.a8.active_frontier(state) {
                    state.a8_front_q = front_q as u32;
                    state.a8_boost_hi = (lo + q_max).min(front_q + 3) as u32;
                } else {
                    state.a8_front_q = u32::MAX;
                    state.a8_boost_hi = 0;
                }
            } else {
                state.a8_front_q = u32::MAX;
                state.a8_boost_hi = 0;
            }
            // Wave 31 `W31-B2` (`--w31-deep-stab` / `+w31deepstab`): multi-tie `(1, 1)`-crossing lex canonicalizer!
            if let Some(ref stab) = self.w31_stab {
                match stab.pre_bound(code, state, wt, budget, self.s1a.use_coset) {
                    PruneDecision::Continue => {
                        if state.prep_restart {
                            return PruneDecision::Continue;
                        }
                    }
                    other => {
                        state.set_trace_tag("w6:w31_deep_stab");
                        return other;
                    }
                }
            }
            // Wave 33 Pillar 3 (`--w33-lex-orbit` / `+w33lexorb`): runs BEFORE `S1a` so `(0, ?)`-blocked
            // sites immediately cascade through `S1a` unit/zero-avail propagation!
            if let Some(ref lex) = self.w33_lexorb {
                match lex.pre_bound(code, state, wt, budget, self.s1a.use_coset, "w6:w33_lexorb") {
                    PruneDecision::Continue => {
                        if state.prep_restart {
                            return PruneDecision::Continue;
                        }
                    }
                    other => return other,
                }
            }
        }
        // 6. S1a (incremental + min_stab_slack fast-skip)
        match self.s1a.pre_bound(code, state, wt, budget) {
            PruneDecision::Continue => {}
            other => {
                state.set_trace_tag("w6:s1a");
                return other;
            }
        }
        // 6b. Wave 31b `W31b-CosetCanon` (`--w31-coset-canon` / `+w31ccanon`): runs right after
        // `S1a` so saturated even stabilizers have `(z \ S) ⊆ F_zero` materialized!
        if !self.use_a1b_sector && self.w6.w31_coset_canon {
            if let Some(ref stab) = self.w31_stab {
                match stab.pre_bound_coset_canon(code, state, wt, budget, self.s1a.use_coset) {
                    PruneDecision::Continue => {
                        if state.prep_restart {
                            return PruneDecision::Continue;
                        }
                    }
                    other => {
                        state.set_trace_tag("w6:w31_ccanon");
                        return other;
                    }
                }
            }
        }
        // 6b2. Wave 33 Pillar 3 (`--w33-lex-stab` / `+w33lexstab`): runs right after `S1a` so
        // saturated even stabilizers have `(z \ S) ⊆ F_zero` materialized!
        if !self.use_a1b_sector && self.w6.w33_lex_stab {
            if let Some(ref lex) = self.w33_lexorb {
                match lex.pre_bound_lex_stab(state, *wt, self.s1a.use_coset, "w6:w33_lexstab") {
                    PruneDecision::Continue => {}
                    other => return other,
                }
            }
        }
        // 6c. Wave 31b `W31b-AffCore` (`--w31-affcore` / `+w31affcore`): exact `1-Peel + 2-Contract`
        // parity union-find root collapse at `wt <= 3` for ALL `max_row` (including `w = 6`!).
        if self.w6.w31_affcore && !self.use_a1b_sector && *wt <= 3 {
            let dec = super::w31_bounds_affcore::run_w31_affcore(code, state, *wt, *budget);
            if !matches!(dec, PruneDecision::Continue) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag("w6:w31_affcore");
                return dec;
            }
        }
        // 6d. Wave 34 `W34-B2a` (`--w34-anc-d4` / `+w34ancd4` / `+w34pres18`): strictly read-only
        // `K = 4` multi-ancestor `D4` `Top-B` + `RC-0` pre-`D2` pruner (zero `d4_scratch` mutation!).
        if self.w6.w34_anc_d4 && state.w34_pres18.is_some() && state.sw > 0 {
            let allow_anc_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_anc = super::w34_bounds_pres18::eval_anc_d4_pre_d2(
                code,
                state,
                *wt,
                *budget,
                allow_anc_lock,
                "w6:w34_ancd4",
            );
            if !matches!(dec_anc, PruneDecision::Continue) {
                return dec_anc;
            }
            if state.prep_restart {
                // `#102` #2: `p0.rs` does not check `prep_restart` right after `pre_bound`, so
                // cascade newly created `RC-0` unit checks in `S1a` immediately BEFORE `D2`/`S18`!
                state.prep_restart = false;
                match self.s1a.pre_bound(code, state, wt, budget) {
                    PruneDecision::Continue => {}
                    other => return other,
                }
            }
        }
        // 7. Wave 19 `Theorem W19-R1.2` (`Confined-Kernel Exact Root Collapse`, `nu <= 18`, `Cond W19-R1b`):
        // Fires ONLY at `wt <= 3` on `root_v > anchor_site` with `0.2 us` `free_cnt > active_m + 18` pre-gate!
        if self.w6.w19_r1_b2
            && code.max_row >= 8
            && !self.use_a1b_sector
            && *wt <= 3
            && state.selected_list.first().copied().unwrap_or(0) > code.anchor_site as u32
        {
            let enable_cpm = self.w6.w20_s87_parity && code.cpm_num_orbits >= 2;
            let dec = run_confined_kernel_collapse(
                code,
                state,
                *wt,
                *budget,
                enable_cpm,
                self.isa_level,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag("w6:confined_ker");
            }
            return dec;
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn post_bound_inner(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        let wt_before = *wt;
        match self.s45.post_bound(code, state, wt, budget, unsat_count) {
            PruneDecision::Continue => {}
            other => {
                state.set_trace_tag("w6:s45");
                return other;
            }
        }
        // Soundness fix (`#1028`/`#1030`): if `s45` forced site(s) (`*wt != wt_before`) or requested
        // a `'prep_loop` restart, return `Continue` IMMEDIATELY so `p0.rs` re-buckets `state.best_check`
        // and clears `state.u_alive_valid` before `S40a` / `A3-3` / `A3-4` can run on stale state!
        if *wt != wt_before || state.prep_restart {
            return PruneDecision::Continue;
        }
        // Wave 14/14.3 `S40a` (`Cond S40-7c`, `Cond W14.3-1..2`): lock `S4a`-sourced `u_alive` when `*wt == wt_before`!
        if self.w6.w14_s40 && state.u_alive_valid {
            let w4_ortho = (self.w6.w4_n2_fixortho || self.w6.w4_n2_fixdeep) && code.max_row >= 7;
            let pp5_b2av = self.w6.pp5_b2av_active() && code.max_row >= 7;
            let pp5_min_rb = if w4_ortho {
                4
            } else if self.w6.w29_pp5_ortho && code.max_row >= 7 {
                8
            } else {
                10
            };
            let fast_gate = if w4_ortho {
                false
            } else {
                self.w6.w15_s40_fast
            };
            if !state.lock_u_alive_into_trail_ortho(
                code,
                true,
                *wt,
                *budget,
                fast_gate,
                pp5_b2av,
                pp5_min_rb,
            ) {
                state.set_trace_tag("w6:s40a_post");
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 31 `W31-B3b` (`--w31-d4-inherit` / `+w31d4inh`): snapshot certified parent `D4` after `S40a`!
        if self.w6.w31_d4_inherit && state.d4_valid {
            super::w31_bounds_d4inh::snapshot_parent_d4(code, state, *wt);
        }
        // Wave 32 `W32-B2` (`--w32-cut-bank` / `+w32bank`): snapshot full-ambient ancestor `CutBank`!
        if self.w6.w32_cut_bank && state.d4_valid {
            super::w32_bounds_cutbank::snapshot_parent_cutbank(code, state, *wt);
        }
        // Wave 34 `W34-B2` (`+w34ancd4` / `+w34cutreplay` / `+w34pres18`): snapshot read-only
        // parent `D4` dual and/or disjoint `row(H_X)` cut-union mask!
        if (self.w6.w34_anc_d4 || self.w6.w34_cut_replay) && state.d4_valid {
            super::w34_bounds_pres18::snapshot_parent_pres18(
                code,
                state,
                *wt,
                self.w6.w34_anc_d4,
                self.w6.w34_cut_replay,
            );
        }
        // Wave 33 Pillar 1 (`--w33-mitm8` / `+w33mitm8`): unconditional pre-branch `B_eff = 4..=8`
        // (`budget in 4..=9` so even-parity `budget = 9 -> eff_b = 8` is covered too!).
        if self.w6.w33_mitm8 && (4..=9).contains(&*budget) {
            let dec = super::w33_bounds_mitm8::solve_w33_mitm8(
                code,
                state,
                self.a3_post.col1(),
                *wt,
                *budget,
                "w6:w33_mitm8",
            );
            if !matches!(dec, PruneDecision::Continue) {
                return dec;
            }
        }
        // Wave 31 `W31-B1` (`--w31-mitm68` / `+w31mitm68`): RC4-shifted balanced split-pack,
        // dual-mode slack-1 & small-alive subset-sum tail MITM (`B = 4..=8`).
        if self.w6.w31_mitm68 && (4..=8).contains(&*budget) {
            let dec = super::w31_bounds_mitm68::solve_w31_mitm68(
                code,
                state,
                self.a3_post.col1(),
                *wt,
                *budget,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag("w6:w31_mitm68");
                return dec;
            }
        }
        // Wave 31b `W31b-B2` (`--w31-aff-tail` / `+w31afftail`): complete-core affine-cokernel
        // defect tail (`B = 5..=12`, `g4 <= 8`) across all 4 families!
        if self.w6.w31_aff_tail && (5..=12).contains(&*budget) {
            let dec = super::w31_bounds_afftail::solve_w31_aff_tail(code, state, *wt, *budget);
            if !matches!(dec, PruneDecision::Continue) {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                state.set_trace_tag("w6:w31_afftail");
                return dec;
            }
        }
        // Wave 32 `W32-B4b` (`--w32-comp-sep` / `+w32compsep`): full-Tanner connected-component
        // decomposition & exact `Best2` signature-aware lower bound (`B = 4..=20`).
        if self.w6.w32_comp_sep && (4..=20).contains(&*budget) {
            let dec = super::w32_bounds_compsep::run_w32_compsep(
                code,
                state,
                *wt,
                *budget,
                "w6:w32_compsep",
            );
            if !matches!(dec, PruneDecision::Continue) {
                return dec;
            }
        }
        if *budget == 3 {
            match self.a3_post.post_bound(code, state, wt, budget, unsat_count) {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:a3_b3");
                    return other;
                }
            }
        } else if *budget == 4
            && (self.w6.a4_nogood || self.w6.w25b_leaf_mitm >= 1 || self.w6.w28_r3a_col2)
        {
            // `#248` / `#255`: run `A3-4` `solve_b4` (`d1 <= 3` `col2` 2-sum MITM) FIRST when enabled,
            // then Wave 28 `W28-3` (`w28_r3a_col2`) on `Continue`, then legacy `solve_b4_b5_mitm`.
            if self.w6.a4_nogood {
                let dec = self
                    .a3_post
                    .solve_b4(code, state, *wt, state.u_alive_valid);
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:a3_b4");
                    return dec;
                }
            }
            if self.w6.w28_r3a_col2 {
                let dec = self.a3_post.solve_w28_bicheck_col2_mitm_bb(
                    code,
                    state,
                    *wt,
                    *budget,
                    true,
                    self.w6.w29_fast_a3,
                    self.w6.w29_a3_pack_mitm,
                    self.w6.w29_bb_a3_d2,
                );
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:w28_col2");
                    return dec;
                }
            }
            if self.w6.w25b_leaf_mitm >= 1 {
                let dec = self.a3_post.solve_b4_b5_mitm(
                    code,
                    state,
                    *wt,
                    *budget,
                    state.u_alive_valid,
                    self.w6.w25b_leaf_mitm,
                );
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:a3_b4b5");
                }
                return dec;
            }
        } else if *budget == 5 && (self.w6.w28_r3a_col2 || self.w6.w25b_leaf_mitm >= 2) {
            if self.w6.w28_r3a_col2 {
                let dec = self.a3_post.solve_w28_bicheck_col2_mitm_bb(
                    code,
                    state,
                    *wt,
                    *budget,
                    true,
                    self.w6.w29_fast_a3,
                    self.w6.w29_a3_pack_mitm,
                    self.w6.w29_bb_a3_d2,
                );
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:w28_col2");
                    return dec;
                }
            }
            if self.w6.w25b_leaf_mitm >= 2 {
                // Wave 25B `G04a`: decoupled zero-alloc parity-exact `B5` MITM (`dual_k > 64` safe!).
                let dec = self.a3_post.solve_b4_b5_mitm(
                    code,
                    state,
                    *wt,
                    *budget,
                    state.u_alive_valid,
                    self.w6.w25b_leaf_mitm,
                );
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:a3_b4b5");
                }
                return dec;
            }
        } else if self.w6.w28_r3a_col2 && (6..=9).contains(&*budget) {
            let dec = self.a3_post.solve_w28_bicheck_col2_mitm_bb(
                code,
                state,
                *wt,
                *budget,
                true,
                self.w6.w29_fast_a3,
                self.w6.w29_a3_pack_mitm,
                self.w6.w29_bb_a3_d2,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:w28_col2");
                return dec;
            }
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn select_check_inner(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        // Wave 19 `W19-R1` (`Cond W19-R1a`, `#840`/`#841`) + Wave 29 BB-Track #1 (`+bbc`):
        // at `wt == 1`, pin branching check to `c_0` iff `c_0` is still unsatisfied!
        if wt == 1 && state.a8_root_active {
            if let Some(&r_u32) = state.selected_list.first() {
                let r = r_u32 as usize;
                let pin_c0 = (self.w6.w19_r1_b2 && code.anchor_site == 0 && code.max_row >= 8)
                    || (self.w6.w29_bb_canon && self.a8.has_reg_canon_root(r));
                if pin_c0 {
                    if let Some(c0) = self.a8.root_c0_check(r) {
                        if state.unsatisfied(c0) {
                            return c0;
                        }
                    }
                }
            }
        }
        let best = self
            .s7
            .select_check(code, state, wt, budget, default_best, minavail);
        // Wave 9 `W9-A1c` (`Cond W9-A1-3`, `#422`) + Wave 19 `r1_fq` (`wt <= 3 && d == minavail`, `#840`):
        let is_r1_trans = (self.w6.w19_r1_b2
            && code.max_row >= 8
            && state
                .selected_list
                .first()
                .and_then(|&r| self.a8.root_c0_check(r as usize))
                .is_some())
            || (self.w6.w29_bb_canon
                && state
                    .selected_list
                    .first()
                    .is_some_and(|&r| self.a8.has_reg_canon_root(r as usize)));
        let max_fq_wt = if is_r1_trans { 3usize } else { 6usize };
        if self.w6.w9_a8_frontier
            && state.a8_root_active
            && wt <= max_fq_wt
            && !state.u_alive_valid
            && state.a8_front_q != u32::MAX
            && minavail > 2
            && code.single_word_checks
        {
            let front_q = state.a8_front_q as usize;
            let mut winner = usize::MAX;
            let mut best_rep = -1i32;
            for &packed in code.vc_packed(front_q) {
                let row = (packed >> 6) as usize;
                if !state.unsatisfied(row) {
                    continue;
                }
                let mut av = state.avail_word(code, row);
                if (av.count_ones() as usize) != minavail {
                    continue;
                }
                if row == best {
                    return best;
                }
                let mut rep = 0i32;
                if code.has_u16_hr {
                    let hr = code.hr_u16(row);
                    while av != 0 {
                        let bi = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let q = unsafe { *hr.get_unchecked(bi) } as usize;
                        for &p2 in code.vc_packed(q) {
                            rep += i32::from(state.unsatisfied((p2 >> 6) as usize));
                        }
                    }
                } else {
                    let hr = code.hr(row);
                    while av != 0 {
                        let bi = av.trailing_zeros() as usize;
                        av &= av - 1;
                        let q = unsafe { *hr.get_unchecked(bi) } as usize;
                        for &p2 in code.vc_packed(q) {
                            rep += i32::from(state.unsatisfied((p2 >> 6) as usize));
                        }
                    }
                }
                if rep > best_rep || (rep == best_rep && row < winner) {
                    best_rep = rep;
                    winner = row;
                }
            }
            if winner != usize::MAX {
                return winner;
            }
        }
        // Wave 34 `W34-B3a` (`--w34-rc-branch` / `+w34rcbranch`): 100% stateless `gmt`-safe
        // exponential-`rc4` expected-subtree-size check selector!
        if self.w6.w34_rc_branch {
            if let Some(rc_row) = super::w34_bounds_branch::select_check_w34_rcbranch(
                code, state, wt, budget, minavail,
            ) {
                return rc_row;
            }
        }
        if self.w6.w20_s85_wdeg
            && wt >= state.wdeg_min_depth as usize
            && minavail <= code.max_row
            && !state.wdeg.is_empty()
        {
            let mut winner = best;
            let mut best_w = unsafe { *state.wdeg.get_unchecked(best) };
            let mut k = unsafe { *state.head.get_unchecked(minavail) };
            while k >= 0 {
                let row = unsafe { *state.ids.get_unchecked(k as usize) } as usize;
                k = unsafe { *state.next.get_unchecked(k as usize) };
                let w = unsafe { *state.wdeg.get_unchecked(row) };
                if w > best_w {
                    best_w = w;
                    winner = row;
                }
            }
            return winner;
        }
        best
    }

    // 5-tier OSG-safe `#[inline(never)]` outlined wrappers (`W14.3-CPU-2`, `#599` #3 + `#602`)!
    #[inline(never)]
    fn pre_bound_scalar(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        self.pre_bound_inner(code, state, wt, budget)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt")]
    #[inline(never)]
    unsafe fn pre_bound_popcnt(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        self.pre_bound_inner(code, state, wt, budget)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn pre_bound_bmi2(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        self.pre_bound_inner(code, state, wt, budget)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn pre_bound_avx2(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        self.pre_bound_inner(code, state, wt, budget)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn pre_bound_avx512(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        self.pre_bound_inner(code, state, wt, budget)
    }

    #[inline(never)]
    fn post_bound_scalar(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        self.post_bound_inner(code, state, wt, budget, unsat_count)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt")]
    #[inline(never)]
    unsafe fn post_bound_popcnt(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        self.post_bound_inner(code, state, wt, budget, unsat_count)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn post_bound_bmi2(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        self.post_bound_inner(code, state, wt, budget, unsat_count)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn post_bound_avx2(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        self.post_bound_inner(code, state, wt, budget, unsat_count)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn post_bound_avx512(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        self.post_bound_inner(code, state, wt, budget, unsat_count)
    }

    #[inline(never)]
    fn select_check_scalar(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        self.select_check_inner(code, state, wt, budget, default_best, minavail)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt")]
    #[inline(never)]
    unsafe fn select_check_popcnt(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        self.select_check_inner(code, state, wt, budget, default_best, minavail)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn select_check_bmi2(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        self.select_check_inner(code, state, wt, budget, default_best, minavail)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn select_check_avx2(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        self.select_check_inner(code, state, wt, budget, default_best, minavail)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
    #[inline(never)]
    unsafe fn select_check_avx512(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        self.select_check_inner(code, state, wt, budget, default_best, minavail)
    }
}

/// Wave PP-5 (`+ppstall`): bounded tight-stall orthogonal `B_2`-avoiding restart (`<= 1`/node,
/// guarded by `W25-INT-09` shallow work-stealing check).
#[cold]
#[inline(never)]
fn pp5_try_stall(
    code: &CsrCode,
    state: &mut SearchState,
    wt: usize,
    wt_before: usize,
    budget: usize,
) -> bool {
    if (state.defer_work_stealing && wt <= crate::protocols::a1::MAX_ORBITAL_DEPTH)
        || state.prep_restart
        || wt != wt_before
        || state.s18_stall_used
        || !state.d4_valid
        || code.max_row < 7
        || budget < 8
        || !(1..3).contains(&state.s18_cut_runs)
        || state.d4_scratch.b2.len() < code.n_words
        || !(0..=4).contains(&(4 * budget as i64 - state.d4_scratch.total))
    {
        return false;
    }
    let mut pop = 0u32;
    for w in 0..code.n_words {
        pop += (state.free_mask[w] & state.d4_scratch.b2[w]).count_ones();
    }
    if pop < 180 {
        return false;
    }
    state.s18_stall_used = true;
    state.s18_stall_pending = true;
    state.s18_avoid_b2 = true;
    state.s18_rearm = true;
    state.prep_restart = true;
    true
}

impl SearchProtocol for W6Protocol {
    const USES_FORCED_SELECT: bool = true;
    const RECORD_DUAL_CERT: bool = true;
    const ENABLE_S11_W5: bool = true;
    const ENABLE_W6: bool = true;
    const HOOK_PRE_BOUND: bool = true;
    const HOOK_PRE_DUAL: bool = true;
    const HOOK_POST_BOUND: bool = true;
    const HOOK_SELECT_CHECK: bool = true;
    const HOOK_FILTER_OPTIONS: bool = true;
    const HOOK_ON_PUSH_SITE: bool = true;
    const HOOK_ON_SIBLING_ADVANCE: bool = true;

    #[inline(always)]
    fn name(&self) -> &'static str {
        "W6"
    }

    #[inline(always)]
    fn on_root_start(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        root_idx: usize,
        v: usize,
        effective_w: usize,
    ) -> Option<usize> {
        state.defer_work_stealing = self.use_a1b_sector;
        state.a1b_root_has_nontrivial_stab = self.use_a1b_sector
            && self
                .a1b
                .as_ref()
                .map_or(false, |a| a.root_has_nontrivial_stab(v));
        state.a8_root_active = !self.use_a1b_sector && self.a8.is_active_for_root(v);
        state.a8_front_q = u32::MAX;
        state.a8_boost_hi = 0;
        if code.a11_tri_sat_active {
            let _ = a11::enforce_a11_tri_sat_on_seed(code, state);
        }
        // Wave 18.1 `W18-R1` (`Cond W18-R1-2/6`, `#759`/`#776`): Zero-Node Orbit Cascade +
        // pure `G`-invariant `F_k` blocking BEFORE `s2.on_root_start` and `s6.on_root_start`!
        if !self.use_a1b_sector && !self.a8.on_root_start(code, state, v) {
            return None;
        }
        let w = if !self.use_a1b_sector {
            self.s2.on_root_start(code, state, root_idx, v, effective_w)?
        } else {
            effective_w
        };
        let res = self.s6.on_root_start(code, state, root_idx, v, w)?;
        if self.w6.w33_dag_nogood {
            super::w33_bounds_dagnogood::reset_epoch(state);
        } else if self.w6.w31_nogood {
            super::w31_bounds_nogood::reset_epoch(state);
        } else if self.w6.a4_nogood {
            let s6_parity_safe = code.parity.even || !self.s6.active || state.root_parity_fixed;
            a4::on_root_start(
                code,
                state,
                self.a8.is_active_for_root(v),
                self.use_a1b_sector,
                s6_parity_safe,
            );
        }
        if self.w6.w31_d4_inherit {
            super::w31_bounds_d4inh::clear_stack(state);
        }
        if self.w6.w32_cut_bank {
            super::w32_bounds_cutbank::clear_stack(state);
        }
        if self.w6.w34_anc_d4 || self.w6.w34_cut_replay {
            super::w34_bounds_pres18::clear_stack(state);
        }
        Some(res)
    }

    #[inline(always)]
    fn on_task_start(&self, code: &CsrCode, state: &mut SearchState, root_v: usize) {
        if self.w6.w31_d4_inherit {
            super::w31_bounds_d4inh::clear_stack(state);
        }
        if self.w6.w32_cut_bank {
            super::w32_bounds_cutbank::clear_stack(state);
        }
        if self.w6.w34_anc_d4 || self.w6.w34_cut_replay {
            super::w34_bounds_pres18::clear_stack(state);
        }
        state.defer_work_stealing = self.use_a1b_sector;
        state.a1b_root_has_nontrivial_stab = self.use_a1b_sector
            && self
                .a1b
                .as_ref()
                .map_or(false, |a| a.root_has_nontrivial_stab(root_v));
        state.a8_root_active = !self.use_a1b_sector && self.a8.is_active_for_root(root_v);
        state.a8_front_q = u32::MAX;
        state.a8_boost_hi = 0;
        if code.a11_tri_sat_active {
            let _ = a11::enforce_a11_tri_sat_on_seed(code, state);
        }
        if self.w6.w33_dag_nogood {
            super::w33_bounds_dagnogood::reset_epoch(state);
        } else if self.w6.w31_nogood {
            super::w31_bounds_nogood::reset_epoch(state);
        } else if self.w6.a4_nogood {
            let s6_parity_safe = code.parity.even || !self.s6.active;
            a4::on_root_start(
                code,
                state,
                self.a8.is_active_for_root(root_v),
                self.use_a1b_sector,
                s6_parity_safe,
            );
        }
    }

    #[inline(always)]
    fn pre_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match self.isa_level {
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    self.pre_bound_avx512(code, state, wt, budget)
                },
                IsaLevel::Avx2 => unsafe { self.pre_bound_avx2(code, state, wt, budget) },
                IsaLevel::PopcntBmi2 => unsafe { self.pre_bound_bmi2(code, state, wt, budget) },
                IsaLevel::Popcnt => unsafe { self.pre_bound_popcnt(code, state, wt, budget) },
                IsaLevel::Scalar => self.pre_bound_scalar(code, state, wt, budget),
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.pre_bound_scalar(code, state, wt, budget)
        }
    }

    #[inline(always)]
    fn pre_dual(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
    ) -> PruneDecision {
        let dec = self.a3_post.pre_dual(code, state, wt, budget);
        if !matches!(dec, PruneDecision::Continue) {
            return dec;
        }
        // Wave 31 `W31-B3b` (`--w31-d4-inherit` / `+w31d4inh`): `< 20 ns` pre-`D2` child `Top-b` fast-prune!
        if self.w6.w31_d4_inherit && state.w31_d4_inh.is_some() {
            let dec_inh = super::w31_bounds_d4inh::pre_d2_top_b_prune(code, state, *wt, *budget);
            if !matches!(dec_inh, PruneDecision::Continue) {
                state.set_trace_tag("w6:w31_d4inh_pre");
                return dec_inh;
            }
        }
        // Wave 31b `W31b-B4.2` (`--w31-quot-bfs` / `+w31qbfs`): `O(r)` 8-bank `SuffixBank` DP pre-`D2` bound!
        if let Some(ref qbfs) = self.w31_qbfs {
            let dec_qb = qbfs.pre_dual_check(code, state, *budget);
            if !matches!(dec_qb, PruneDecision::Continue) {
                state.set_trace_tag("w6:w31_qbfs");
                return dec_qb;
            }
        }
        if self.w6.w28_r3a_col2 && (4..=9).contains(&*budget) {
            let dec2 = self.a3_post.solve_w28_bicheck_col2_mitm(
                code,
                state,
                *wt,
                *budget,
                false,
                self.w6.w29_fast_a3,
                self.w6.w29_a3_pack_mitm,
            );
            if !matches!(dec2, PruneDecision::Continue) {
                state.set_trace_tag("w6:w28_col2_pre");
                return dec2;
            }
        }
        PruneDecision::Continue
    }

    #[inline(never)]
    fn post_dual_w6(
        &self,
        code: &CsrCode,
        config: &SolverConfig,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        _unsat_count: usize,
        isa_level: IsaLevel,
        w35_bounds: Option<(
            &crate::prep_cache::w35_bounds_bridge::W35BoundsContext,
            Option<&crate::prep_cache::w35_bounds_qmitm::QuotientSector<'_>>,
            usize,
        )>,
    ) -> PruneDecision {
        let w6 = &config.w6;
        let wt_before = *wt;
        state.d4_prefix_dep = false;
        // Wave PP-5 (`+ppb2av`/`+pportho`/`+ppstall`): consume one-use stall ticket BEFORE any early return!
        let w4_ortho = (w6.w4_n2_fixortho || w6.w4_n2_fixdeep) && code.max_row >= 7;
        let w4_deep = w6.w4_n2_fixdeep && code.max_row >= 7;
        let pp5_stall_ticket = core::mem::take(&mut state.s18_stall_pending);
        let pp5_b2av_here = w6.pp5_b2av_active() && code.max_row >= 7;
        let pp5_ortho_here = w6.w29_pp5_ortho && code.max_row >= 7;
        // Wave LP-1B (`+lpprice` / `+lpschur`) Hook A: BEFORE `S12-D4` & `S18-Cut`!
        if w6.w29_lp_price
            && state.sw > 0
            && state.w29_lp_price.as_ref().is_some_and(|lp| lp.active)
        {
            let mut lp = state.w29_lp_price.take().unwrap();
            if !lp.sync_from_trails(code, &state.selected_list, &state.block_trail) {
                state.w29_lp_price = Some(lp);
                state.set_trace_tag("w6:lp_price_sync");
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            if !state.lp_price_repaired {
                lp.dirty_slots = 0;
                if let Some(&q) = state.selected_list.last() {
                    lp.mark_site_dirty(code, q as usize);
                }
                lp.repair_edges(code, 12);
                state.lp_price_repaired = true;
            }
            let cert = if w6.w29_lp_compose {
                lp.compose_and_rc_block(code, state, *wt, *budget)
            } else {
                lp.certify_and_rc_block(code, state, *wt, *budget)
            };
            match cert {
                super::w29_lp_price::LpCertOutcome::Prune => {
                    state.w29_lp_price = Some(lp);
                    state.set_trace_tag("w6:lp_price_prune");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                super::w29_lp_price::LpCertOutcome::Blocked => {
                    state.w29_lp_price = Some(lp);
                    if state.lp_price_restarts < 2 {
                        state.lp_price_restarts += 1;
                        state.prep_restart = true;
                        return PruneDecision::Continue;
                    }
                }
                super::w29_lp_price::LpCertOutcome::Continue { eff_b, .. } => {
                    if w6.w29_lp_schur && lp.run_residual_schur_2flip(code, state, eff_b) {
                        state.w29_lp_price = Some(lp);
                        state.set_trace_tag("w6:lp_schur_prune");
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    state.w29_lp_price = Some(lp);
                }
            }
        }
        let adaptive_row_min = w6.s12_adaptive_row_min(code);
        let adaptive_fire = w6.adaptive_s12 && (code.a9_active || code.max_row >= adaptive_row_min);
        if (w6.any_s12() || adaptive_fire) && *budget >= w6.s12_min_budget {
            let b = *budget as i64;
            let gap = if state.used_bitboard_d2 && state.completion_denom == 2 {
                2 * b - state.completion_total
            } else {
                i64::MAX
            };
            let use_s12b = w6.s12b_chains || adaptive_fire;
            let max_hops = if adaptive_fire { 5 } else { w6.s12_max_hops };
            let max_rounds = if adaptive_fire { 8 } else { w6.s12_max_rounds };
            let max_gap = if adaptive_fire { 4 } else { w6.s12_max_gap };
            let eff_max_gap = (if *budget <= 9 {
                1
            } else if *budget >= 16 && use_s12b {
                4
            } else {
                3
            })
            .min(max_gap);
            if gap <= eff_max_gap {
                match s12::run_s12ab(
                    code,
                    state,
                    *budget,
                    max_hops,
                    max_rounds,
                    w6.a9_a1b_hybrid && code.a9_active,
                    state.blk_syn,
                    &code.a9_block_of,
                    isa_level,
                ) {
                    PruneDecision::Continue => {}
                    other => {
                        state.set_trace_tag("w6:s12ab");
                        return other;
                    }
                }
            }
        } else if (w6.w7_d4_warm || w6.w7_d4_fresh) && *budget >= w6.s12_min_budget {
            let b = *budget as i64;
            let max_d4_gap: i64 = if w6.w8_turbo_d4 {
                if *budget <= 11 {
                    0
                } else if *budget <= 15 {
                    1
                } else if w6.w8_d4_hi_gap3 {
                    3
                } else {
                    1
                }
            } else {
                1
            };
            if state.used_bitboard_d2
                && state.completion_denom == 2
                && (2 * b - state.completion_total) <= max_d4_gap
            {
                match s12_d4::run_s12_d4_w25d(
                    code,
                    state,
                    *wt,
                    *budget,
                    w6.w7_d4_fresh,
                    w6.a9_a1b_hybrid && code.a9_active,
                    state.blk_syn,
                    &code.a9_block_of,
                    w6.d4_cpu_flags(),
                    isa_level,
                ) {
                    PruneDecision::Continue => {}
                    other => {
                        if matches!(other, PruneDecision::Prune(_))
                            && w6.w28_r2b_replay
                            && w6.w29_replay_128
                            && *wt >= state.wdeg_min_depth as usize
                        {
                            super::w28_replay::emit_cert_on_s12_d4_prune(
                                code,
                                state,
                                *wt,
                                *budget,
                                true,
                            );
                        }
                        state.set_trace_tag("w6:s12_d4");
                        return other;
                    }
                }
            } else if w6.w29_d4_prescreen
                && *budget >= 12
                && (*wt).saturating_add(*budget) >= 26
                && state.used_bitboard_d2
                && state.completion_denom == 2
                && ((max_d4_gap + 1)..=6).contains(&(2 * b - state.completion_total))
            {
                match s12_d4::run_w29_d4_prescreen(
                    code,
                    state,
                    *wt,
                    *budget,
                    w6.w7_d4_fresh,
                    w6.a9_a1b_hybrid && code.a9_active,
                    w6.w20_s87_parity && (w6.w21_clean_cpu || code.s87_ker_len > 1),
                    w6.d4_cpu_flags(),
                    isa_level,
                ) {
                    PruneDecision::Continue => {}
                    other => {
                        state.set_trace_tag("w6:d4p");
                        return other;
                    }
                }
            }
        }
        // Wave 29 PP-Track #1 (`+ppmoat`) + PP-Track #2 (`+pp2radar`, `+pp2s87`) + BB-Track #3 (`+bbc3`):
        // Hook B (post-`S12-D4`) or Hook A (post-`D2`, before `S18-Cut`)!
        let mut hook_a_cert: Option<(i64, i64, i64)> = None;
        if (w6.w29_pp_moat || w6.w29_bb_fib64_moat) && self.pp_moat.is_some() && state.sw >= 2 {
            let (dec, cert) = if state.d4_valid {
                self.eval_pp_moat_hook(
                    code,
                    w6,
                    state,
                    *wt,
                    *budget,
                    true,
                    w6.w29_pp_moat_fib,
                    "w6:pp_moat_b",
                )
            } else if !w6.w29_pp_moat_d4only
                && state.used_bitboard_d2
                && state.completion_denom == 2
            {
                self.eval_pp_moat_hook(
                    code,
                    w6,
                    state,
                    *wt,
                    *budget,
                    false,
                    false,
                    "w6:pp_moat_a",
                )
            } else {
                (PruneDecision::Continue, None)
            };
            match dec {
                PruneDecision::Continue => {
                    if state.prep_restart {
                        return PruneDecision::Continue;
                    }
                    hook_a_cert = cert;
                }
                other => return other,
            }
        }
        // Wave 29 BB-Track #3 (`+bbc3`): parent `BB-FibQuot64` coupled deficit & singleton-fiber locks
        // on certified `D4` (`S12-D4`) or `D2` (`used_bitboard_d2`) packing!
        if w6.w29_bb_fib64_moat {
            if let Some(fib) = code.w29_fib64.as_deref() {
                let nw = code.n_words;
                let alive_slice = if state.u_alive_valid && state.u_alive.len() >= nw {
                    Some(&state.u_alive[..nw])
                } else {
                    None
                };
                let fib_eval = if state.d4_valid
                    && state.d4_scratch.total >= 0
                    && state.free_mask.len() >= nw
                    && state.d4_scratch.b0.len() >= nw
                    && state.d4_scratch.b1.len() >= nw
                    && state.d4_scratch.b2.len() >= nw
                {
                    let view = super::w29_pp_moat::View {
                        free: &state.free_mask[..nw],
                        alive: alive_slice,
                        terminals: &[],
                        lo: &state.d4_scratch.b0[..nw],
                        hi: &state.d4_scratch.b1[..nw],
                        top: &state.d4_scratch.b2[..nw],
                        total: state.d4_scratch.total as u32,
                        eff_b: *budget as u32,
                    };
                    Some(super::w29_bb_fib64::eval_fib_quot64(
                        fib,
                        state.fib64_syn,
                        &view,
                        4,
                        code.parity.even.then_some((*wt & 1) != 0),
                    ))
                } else if state.used_bitboard_d2
                    && state.completion_denom == 2
                    && state.completion_total >= 0
                    && state.free_mask.len() >= nw
                    && state.load_ge1.len() >= nw
                    && state.load_ge2.len() >= nw
                {
                    let view = super::w29_pp_moat::View {
                        free: &state.free_mask[..nw],
                        alive: alive_slice,
                        terminals: &[],
                        lo: &state.load_ge1[..nw],
                        hi: &state.load_ge2[..nw],
                        top: &[],
                        total: state.completion_total as u32,
                        eff_b: *budget as u32,
                    };
                    Some(super::w29_bb_fib64::eval_fib_quot64(
                        fib,
                        state.fib64_syn,
                        &view,
                        2,
                        code.parity.even.then_some((*wt & 1) != 0),
                    ))
                } else {
                    None
                };
                if let Some(res) = fib_eval {
                    match res {
                        None => {
                            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                            state.set_trace_tag("w6:fib64");
                            return PruneDecision::Prune(PruneReason::Fractional);
                        }
                        Some(locks) => {
                            if (locks.required_fibers.count_ones() as usize) > *budget {
                                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                                state.set_trace_tag("w6:fib64_req");
                                return PruneDecision::Prune(PruneReason::Fractional);
                            }
                            let allow_fib_lock = locks.len > 0
                                && !self.use_a1b_sector
                                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                                && !state.a1b_root_has_nontrivial_stab
                                && state.w29_pp_moat_restarts < 2;
                            if allow_fib_lock {
                                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
                                state.s1_unit_q.clear();
                                state.s1_sat_q.clear();
                                let mut blocked = 0usize;
                                let mut zero_avail = false;
                                for &q_u16 in &locks.sites[..locks.len] {
                                    let q = q_u16 as usize;
                                    let w = q >> 6;
                                    let bit = 1u64 << (q & 63);
                                    if (state.free_mask[w] & bit) == 0 {
                                        continue;
                                    }
                                    if !state.block_site_and_queue_unit(code, q) {
                                        zero_avail = true;
                                        break;
                                    }
                                    if state.u_alive_valid
                                        && w < state.u_alive.len()
                                        && (state.u_alive[w] & bit) != 0
                                    {
                                        state.u_alive[w] &= !bit;
                                        state.u_alive_count -= 1;
                                    }
                                    if state.d4_valid && w < state.d4_scratch.b0.len() {
                                        state.d4_scratch.b0[w] &= !bit;
                                        state.d4_scratch.b1[w] &= !bit;
                                        state.d4_scratch.b2[w] &= !bit;
                                    }
                                    if state.used_bitboard_d2 && w < state.load_ge1.len() {
                                        state.load_ge1[w] &= !bit;
                                        state.load_ge2[w] &= !bit;
                                    }
                                    blocked += 1;
                                }
                                state.s1_unit_q.clear();
                                state.s1_sat_q.clear();
                                if zero_avail || (state.u_alive_valid && state.u_alive_count == 0) {
                                    state.set_trace_tag("w6:fib64_lock_zero");
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                                if blocked > 0 {
                                    state.s1_need_full_scan = true;
                                    state.w29_pp_moat_restarts += 1;
                                    state.s18_rearm = true;
                                    state.prep_restart = true;
                                    return PruneDecision::Continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Addendum 18o (`+g6rc` / `+g6sc`) + Wave 31 `W31-RC-4C` (`+w31rc4c` / `+w31capcover` / `+w31rccasc`)
        // + Wave 32 `W32-B1` (`+w32fastrc`) + Wave 34 `W34-B5a` (`+w34fastrc2`, gated to low-row/low-avg-row codes!).
        let use_w31_rc4c = w6.w31_rc4c || w6.w31_cap_cover || w6.w31_rc_cascade;
        let use_w32_fastrc = (w6.w32_fast_rc || w6.w34_fastrc2)
            && (code.max_row <= 7 || (code.m > 0 && code.hr_cols.len() <= 7 * code.m));
        let g6rc_pre_g4 = if use_w31_rc4c || use_w32_fastrc || w6.w30_g6rc || w6.w30_g6sc {
            let allow_g6_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let (dec_g6, g4_now) = if use_w31_rc4c {
                super::w31_bounds_rc4c::run_rc4c_ext(
                    code,
                    state,
                    *wt,
                    *budget,
                    allow_g6_lock,
                    w6.w30_g6sc,
                    self.s1a.use_coset,
                    w6.w31_cap_cover,
                    w6.w31_rc_cascade,
                    "w6:w31_rc4c_pre",
                )
            } else if use_w32_fastrc {
                super::w32_bounds_fastrc::run_w32_fastrc_ext(
                    code,
                    state,
                    *wt,
                    *budget,
                    allow_g6_lock,
                    4,
                    self.s1a.use_coset,
                    w6.w34_fastrc2,
                    "w6:w32_fastrc_pre",
                )
            } else {
                super::w30_g6rc::run_g6rc(
                    code,
                    state,
                    *wt,
                    *budget,
                    allow_g6_lock,
                    w6.w30_g6sc,
                    "w6:g6rc_pre",
                )
            };
            if !matches!(dec_g6, PruneDecision::Continue) {
                return dec_g6;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
            g4_now
        } else {
            None
        };
        let s20_cfg = s18_tightker::S20Config {
            f0: w6.w10_s20_f0,
            f1: w6.w10_s20_f1,
            gray: w6.w10_s20_gray,
            hom_ker: w6.w11_a1_hom,
            use_coset: config.use_coset_pruning && code.g > 0,
            w13_hcut0: w6.w13_a1_hcut0,
            w13_homdisj: w6.w13_a1_homdisj,
            w13_s18_512: w6.w13_s18_512,
            w14_s40c: w6.w14_s40c,
            w17_coker_mitm: w6.w17_coker_mitm
                && (!w6.w19_coker_n512 || code.max_row <= 6 || code.n > 512),
            w17_defcasc: w6.w17_defcasc,
            w17_bz_coset: w6.w17_bz_coset,
            w17_1_s68_s1cap: w6.w17_1_s68_s1cap,
            w18_dual_k256: w6.w18_dual_k256,
            w18_a1_kermitm: w6.w18_a1_kermitm,
            w18_a2_reentry: w6.w18_a2_wide512 || w4_deep,
            w18_r2_projbz: w6.w18_r2_projbz,
            w18_2_lean_coker: if w4_deep { false } else { w6.w18_2_lean_coker },
            w19_cpu_opt: w6.w19_cpu_opt,
            w19_homdisj_k32: w6.w19_homdisj_k32,
            w19_r2_handoff: w6.w19_r2_transfer || w6.w27_p1_tjoin || w6.w29_rank4_hyperplane,
            w20_cpu_opt: w6.w20_cpu_opt,
            w20_s81_wf: w6.w20_s81_wf,
            w20_a3_parrow: w6.w20_a3_parrow,
            w20_s87_parity: w6.w20_s87_parity,
            w21_clean_cpu: w6.w21_clean_cpu,
            w21_inc_b2: w6.w21_inc_b2,
            w21_s81_r8: if w4_deep { false } else { w6.w21_s81_r8 },
            w22b_cpu: w6.w22b_cpu,
            w23_cpu: w6.w23_cpu,
            w24b_s18_pace: if w4_deep { false } else { w6.w24b_s18_pace },
            w25_cpu: w6.w25_cpu,
            w25_pace_v2: if w4_deep { false } else { w6.w25_pace_v2 },
            w25b_s18_ceil: w6.w25b_s18_ceil,
            w26_r1_quotient: w6.w26_r1_quotient,
            w26_r2_s512_s40c: w6.w26_r2_s512_s40c
                || w6.w29_s18_fixpoint
                || w6.w29_s18_fixpoint_lean
                || w6.w29_s18_high_budget
                || w6.w29_s512_s40c_3r
                || pp5_ortho_here
                || w4_deep,
            w26_r3b_free_par: w6.w26_r3b_free_par,
            w27_p1_tjoin: w6.w27_p1_tjoin,
            w27_p1_wide: w6.w27_p1_wide,
            w27_p3d_midceil: w6.w27_p3d_midceil,
            w29_s18_inherit: w6.w29_s18_inherit,
            w29_rank4_hyperplane: w6.w29_rank4_hyperplane,
            w29_s18_fixpoint: w6.w29_s18_fixpoint,
            w29_s512_r3: w6.w29_s512_s40c_3r && !w6.w26_r2_s512_s40c,
            w29_s18_fixpoint3: w6.w29_s18_fixpoint3,
            w29_s18_fixpoint_lean: w6.w29_s18_fixpoint_lean,
            w29_s18_high_budget: w6.w29_s18_high_budget,
            w29_s81_wf_w6: w6.w29_s81_wf_w6,
            w29_lp_s18_deep: w6.w29_lp_s18_deep,
            w29_bb_canon: w6.w29_bb_canon,
            w29_pp_radar_wake: false,
            w29_bb_wide_s18: w6.w29_bb_wide_s18,
            w29_bb_s18_deep: s18_tightker::bb_s18_job(
                w6.w29_bb_s18_deep,
                code.max_row,
                config.cutoff,
            ),
            w29_bb_fib64_moat: w6.w29_bb_fib64_moat,
            w29_bb_coker_fast: w6.w29_bb_coker_fast,
            w29_lp_compose: w6.w29_lp_compose,
            w29_lp_coker_fast: w6.w29_lp_coker_fast,
            w29_bb_a3_d2: w6.w29_bb_a3_d2,
            w29_s18_cuts24: w6.w29_s18_cuts24 || w4_ortho,
            w29_pp_deep_call: false,
            w29_s18_fast_cpu: w6.w29_s18_fast_cpu,
            w29_bb_s18_vec: w6.w29_bb_s18_vec,
            w29_s18_pw2_k2: w6.w29_s18_pw2_k2,
            w29_pp4_zca2: w6.w29_pp4_zca2,
            w29_pp4_fdeg: w6.w29_pp4_fdeg,
            w29_pp4_emit: w6.w29_pp4_emit,
            w29_pp4_dscat: w6.w29_pp4_dscat,
            w29_pp4_d8: w6.w29_pp4_d8,
            w29_w6_wf_pace: false,
            w29_bb11_cpu_pack: w6.w29_bb11_cpu_pack,
            w29_pp5_ortho_rerun: false,
            w29_pp5_s18cpu: w6.w29_pp5_s18cpu,
            w29_lp_coker_k2: w6.w29_lp_coker_k2,
            w29_lp_coker_512: w6.w29_lp_coker_512
                && crate::w6_flags::W6Flags::is_lp_w10_4cyc(code)
                && code.n > 512
                && (*wt + *budget) >= 24,
            w29_pp6_tr512: w6.w29_pp6_tr512,
            w29_pp6_pw4k4: w6.w29_pp6_pw4k4,
            bb_first_cuts24: false,
            w29_bb13_cpu: w6.w29_bb13_cpu,
            w30_s18_peel: w6.w30_s18_peel,
            w4_n2_b0: w4_ortho,
            w4_ortho_pace: w4_ortho && !w4_deep,
            w29_coker_512: w6.w29_coker_512
                && (7..=10).contains(&code.max_row)
                && code.n > 512
                && (*wt + *budget) >= 26,
        };
        // Wave 25B `G02a` (`w = 9..10` short `H_X` pair-XOR propagation + native `D2` augmentation):
        if w6.w25b_family_cuts && code.w25b_hx_pairs.active && state.sw > 0 {
            match crate::protocols::w25b_w10_lp::run_derived_hx_pairs_with_tjoin(
                code,
                state,
                wt,
                budget,
                s20_cfg.use_coset,
                w6.w27_p1_tjoin,
            ) {
                PruneDecision::Continue => {
                    if *wt != wt_before || state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => {
                    state.set_trace_tag("w6:w25b_hx_pairs");
                    return other;
                }
            }
        }
        // Wave 25B `G03b` (`w = 6` uniform `col_deg == 3` `delta in {0, 2}` exact prefilter before wide `S18`):
        if w6.w25b_family_cuts
            && code.is_uniform_deg3_w6
            && state.sw > 0
            && crate::protocols::w25b_w10_lp::tight_degree3_cut(code, state, *budget)
        {
            state.set_trace_tag("w6:w25b_deg3");
            return PruneDecision::Prune(PruneReason::Fractional);
        }
        // Wave 14/14.3 (`Cond W14.3-3`) + Addendum 18g `#948` Lever #2 (`+s18fp`):
        // base cap `if b >= 10 { 2 } else { 1 }` on `w15_s40_fast`; under `+s18fp`, allow up to
        // `4/3/2` runs strictly when `block_trail.len() >= s18_last_blk_len + 16` (`>= 16` newly blocked sites!).
        let max_s18_runs: u8 = if w6.w15_s40_fast {
            if *budget >= 10 { 2 } else { 1 }
        } else if w6.w14_s40 {
            3
        } else {
            1
        };
        let legacy_runs_ok = if state.s18_cut_runs < max_s18_runs {
            true
        } else if w6.w29_s18_fixpoint {
            let fp_cap: u8 = if *budget >= 12 {
                4
            } else if *budget >= 8 {
                3
            } else {
                2
            };
            state.s18_cut_runs < fp_cap
                && state.block_trail.len() >= state.s18_last_blk_len.saturating_add(16)
        } else if w6.w29_s18_fixpoint3 {
            *budget >= 12
                && state.s18_cut_runs < 3
                && state.block_trail.len() >= state.s18_last_blk_len.saturating_add(48)
        } else if w6.w29_s18_fixpoint_lean {
            let fpl_cap: u8 = if *budget >= 12 { 3 } else { 2 };
            *budget >= 8
                && state.s18_cut_runs < fpl_cap
                && state.block_trail.len() >= state.s18_last_blk_len.saturating_add(24)
        } else if w6.w29_s18_high_budget {
            (*wt).saturating_add(*budget) >= 24
                && *budget >= 12
                && if code.max_row <= 6 {
                    state.s18_cut_runs < 3
                        && state.block_trail.len() >= state.s18_last_blk_len.saturating_add(24)
                } else {
                    *budget > 2 * (*wt)
                        && state.s18_cut_runs < 4
                        && state.block_trail.len() >= state.s18_last_blk_len.saturating_add(16)
                }
        } else {
            false
        };
        let s18_runs_ok = if w4_ortho {
            let run_cap = if w4_deep { 8 } else { 6 };
            state.s18_cut_runs < run_cap
                && (state.s18_cut_runs < 2
                    || state.block_trail.len() > state.s18_last_blk_len
                    || state.s18_avoid_b2)
        } else if pp5_ortho_here {
            let grew24 = state.block_trail.len() >= state.s18_last_blk_len.saturating_add(24);
            state.s18_cut_runs < 3
                && (legacy_runs_ok || (*budget >= 8 && (grew24 || pp5_stall_ticket)))
        } else {
            legacy_runs_ok
        };
        // Astra Max `#116` (`+s18inh`): stateless pre-`S18` inherited-dual refutation (`0` mutation
        // of `d4_scratch` on `Continue`, `0` `s18_cut_runs` charge on `Prune`, `100%` `nodes(T) == nodes(1)`!).
        if w6.w29_s18_inherit
            && state.w29_inh.is_some()
            && *wt >= state.wdeg_min_depth as usize
            && *budget >= 4
            && state.sw > 0
        {
            match s18_tightker::eval_inherited_d4_pre_s18(code, state, *wt, *budget) {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:s18_inh_pre");
                    return other;
                }
            }
        }
        // Wave 32 `W32-B2` (`--w32-cut-bank` / `+w32bank`): `< 15 ns` ancestor `CutBank` water-fill
        // & 1-flip odd repair BEFORE `S18-Cut`!
        if w6.w32_cut_bank && state.w32_cutbank.is_some() && state.sw > 0 {
            let dec_cb =
                super::w32_bounds_cutbank::eval_child_cutbank_pre_s18(code, state, *wt, *budget);
            if !matches!(dec_cb, PruneDecision::Continue) {
                state.set_trace_tag("w6:w32_cutbank");
                return dec_cb;
            }
        }
        // Wave 34 `W34-B2b` (`--w34-cut-replay` / `+w34cutreplay` / `+w34pres18`):
        // `15 ns` single-mask disjoint `row(H_X)` cut-union replay BEFORE `S18-Cut`!
        if w6.w34_cut_replay && state.w34_pres18.is_some() && state.sw > 0 {
            let dec_cr = super::w34_bounds_pres18::eval_cut_replay_pre_s18(
                code,
                state,
                *wt,
                *budget,
                "w6:w34_cutreplay",
            );
            if !matches!(dec_cr, PruneDecision::Continue) {
                return dec_cr;
            }
        }
        // Wave 31 `W31-B3b` (`--w31-d4-inherit` / `+w31d4inh`): warm-start child `D4` before `S18-Cut`!
        if w6.w31_d4_inherit && state.w31_d4_inh.is_some() && state.sw > 0 {
            let dec_ws = super::w31_bounds_d4inh::try_warm_start_d4(code, state, *wt, *budget);
            if !matches!(dec_ws, PruneDecision::Continue) {
                state.set_trace_tag("w6:w31_d4inh_ws");
                return dec_ws;
            }
        }
        // === WAVE-8 TRUE POST-`s12_d4` / PRE-`s18` BOUNDS BRIDGE (`#128`/`#130`/`#131`) ===
        // Runs RIGHT AFTER `s12_d4` (`state.d4_valid == true`!) AND BEFORE `S18-Cut`/`S18-Fast`/`Coker`,
        // so `F2-HyperMoat` seeds from real `D4`, feeds tightened `D4` + `u_alive` `rc4` locks directly
        // into `S18` at the SAME node, and `Local-Tile`/`QMITM`/`Pack-k`/`Aut-Ply` skip `S18` on prune!
        // Strictly `None` on Tier 0 / `--tier off` -> zero overhead!
        if let Some((bctx, qsec, root_effective_w)) = w35_bounds {
            match super::p0::run_w35_bounds_bridge_hook(
                code,
                config,
                bctx,
                qsec,
                state,
                *wt,
                *budget,
                root_effective_w,
                super::p0::W35BridgeStage::PreS18,
            ) {
                PruneDecision::Continue => {}
                other => return other,
            }
        }
        let s18_max_row_cap = if w6.w5_n1_hiw { 24 } else { 10 };
        let s18_cut_active = (w6.w9_s18_cut || w6.w9_s18_lite)
            && state.s18_rearm
            && s18_runs_ok
            && code.max_row <= s18_max_row_cap
            && code.n_words <= 48
            && *budget >= 4
            && (state.d4_valid
                || state.used_bitboard_d2
                || (w6.w9_s18_cut && 3 * (state.sw as usize) > *budget));
        let mut s18_ran_here = false;
        if s18_cut_active {
            s18_ran_here = true;
            state.s18_last_blk_len = state.block_trail.len();
            state.s18_cut_runs = state.s18_cut_runs.saturating_add(1);
            let bb_first_cuts24 = w6.w29_bb_s18_g24
                && w6.w9_s18_cut
                && s20_cfg.w20_s81_wf
                && state.s18_cut_runs == 1
                && *budget >= 12
                && (*wt).saturating_add(*budget) >= 28
                && crate::csr::is_reg_girth6_bb_w8(code);
            let lp_first_g20 = w6.w29_lp_s18_g20
                && w6.w9_s18_cut
                && crate::w6_flags::W6Flags::is_lp_w10_4cyc(code)
                && state.s18_cut_runs == 1
                && *budget >= 15
                && (*wt).saturating_add(*budget) >= 24;
            state.s18_rearm = false;
            let mut regular_w6_pace = false;
            let (max_rounds, max_s18_gap) = if w6.w9_s18_cut {
                let pace_m180 = w6.w29_stage2_pace
                    && code.max_row >= 7
                    && code.m <= 180;
                let unclamp_m180 = w6.w28_unclamp_m180 && !pace_m180;
                let g = if w6.w24a_s18_gap > 0
                    && (unclamp_m180
                        || !(w6.w25b_a8_b2 || w6.w25b_family_cuts || w6.w25b_s18_ceil)
                        || code.m > 180)
                {
                    // Wave 24A Cliff #3 (`#115/#116`) + Wave 25B (`#204`): widen `S18-Cut` gap gate
                    // on `w >= 7` (`24/32/40`) for `code.m > 180` (`372..bb_2880`), keeping `w24a-g24`
                    // & `w25b-cpu` 100% bit-exact!
                    if code.max_row <= 6 {
                        (w6.w24a_s18_gap as i64).max(32)
                    } else {
                        w6.w24a_s18_gap as i64
                    }
                } else if w6.w18_2_s76_fast {
                    // Wave 18.2 (`#807`/`#808`/`#810`): `32` on `w <= 6`, `20/16` (`mid_gap`) or `16` (`lean`) on `w >= 7`!
                    if code.max_row <= 6 {
                        32i64
                    } else if w6.w18_2_mid_gap {
                        if code.max_row >= 9 {
                            16i64
                        } else {
                            20i64
                        }
                    } else {
                        16i64
                    }
                } else if w6.w18_adaptive {
                    // Wave 18 Route 3 (`p_best_w18`, `#757`): Arch-4 (`w <= 6`) keeps `32`, Arch-1/2/3 (`w >= 8`) uses `24`!
                    if code.max_row <= 6 {
                        32i64
                    } else {
                        24i64
                    }
                } else if w6.w17_1_s69_widegap {
                    if w6.w12_s23_turbo || w6.w11_s23 {
                        32i64
                    } else {
                        24i64
                    }
                } else if code.max_row >= 9 {
                    12i64
                } else if code.max_row == 8 {
                    16i64
                } else {
                    24i64
                };
                // Wave 25 `#01` (`w25_alg_synthesis_carbon.md §1.1`, `#161`):
                // reserve wide `max_s18_gap > 16` strictly for first attempt `s18_cut_runs == 1`,
                // cap `max_row >= 9 || m < 180` at `16`, and `*budget < 10` on `w=7..8` at `20`.
                let mut g_eff = if w6.w25_pace_v2 {
                    if state.s18_cut_runs > 1 {
                        if code.max_row <= 6 { 32i64 } else { 16i64 }
                    } else if code.max_row <= 6 {
                        g.max(32)
                    } else if (!w6.w28_unclamp_w9 && code.max_row >= 9)
                        || (!unclamp_m180 && code.m < 180)
                        || pace_m180
                    {
                        16i64
                    } else if *budget < 10 {
                        g.clamp(16, 20)
                    } else {
                        g
                    }
                } else {
                    g
                };
                let s81_wf_row = code.max_row >= 7
                    || w6.w29_s81_wf_w6
                    || (w6.w29_w6_wf_pace && code.max_row <= 6);
                let mut r_max = if w6.w29_lp_s18_deep && code.max_row >= 9 {
                    12usize
                } else if w6.w21_s81_r8 && s81_wf_row {
                    8usize
                } else if w6.w20_s81_wf && s81_wf_row {
                    10usize
                } else {
                    6usize
                };
                if w6.w29_s18_fixpoint_lean && state.s18_cut_runs >= 3 {
                    if code.max_row >= 7 {
                        g_eff = g_eff.min(10);
                    }
                    r_max = r_max.min(4);
                }
                regular_w6_pace =
                    w6.w29_w6_wf_pace && code.max_row <= 6 && state.s18_cut_runs != 0;
                if bb_first_cuts24 || lp_first_g20 {
                    g_eff = g_eff.max(20);
                }
                (r_max, g_eff)
            } else {
                (4usize, 16i64)
            };
            let mut max_rounds = max_rounds;
            let mut max_s18_gap = max_s18_gap;
            let mut s20_call = s20_cfg;
            s20_call.bb_first_cuts24 = bb_first_cuts24;
            if lp_first_g20 {
                s20_call.w29_s18_cuts24 = true;
            }
            if w6.w29_pp2_radar {
                if let Some((ra_b, ra_c, ra_d)) = hook_a_cert {
                    if !state.d4_valid && state.used_bitboard_d2 && state.completion_denom == 2 {
                        let raw_gap4 = 4 * (*budget as i64) - 2 * state.completion_total;
                        if super::w29_pp_moat::radar_wake(
                            code.max_row,
                            ra_b,
                            ra_c,
                            ra_d,
                            raw_gap4,
                            max_s18_gap,
                        ) {
                            s20_call.w29_pp_radar_wake = true;
                            max_s18_gap = max_s18_gap.max(raw_gap4);
                            let radar_rounds = if code.max_row <= 6 || *budget >= 27 {
                                16usize
                            } else {
                                12usize
                            };
                            max_rounds = max_rounds.max(radar_rounds);
                        }
                    }
                }
            }
            let pp_struct = (8..=10).contains(&code.max_row)
                && code.max_deg <= 4
                && !code.w25_nbhd.has_four_cycle;
            if w6.w29_pp_smart_pace
                && w6.w9_s18_cut
                && !s20_call.w29_pp_radar_wake
                && state.s18_cut_runs == 1
                && *budget >= 10
                && pp_struct
            {
                s20_call.w29_pp_deep_call = true;
                max_rounds = max_rounds.max(12);
                max_s18_gap = max_s18_gap.max(if w6.w29_pp_wide28 { 28 } else { 24 });
            }
            s20_call.w29_w6_wf_pace = regular_w6_pace && !s20_call.w29_pp_radar_wake;
            if s20_call.w29_w6_wf_pace && s20_call.w20_s81_wf {
                max_s18_gap = if state.s18_cut_runs > 1 { 16 } else { 32 };
                max_rounds = if w6.w29_s18_fixpoint_lean && state.s18_cut_runs >= 3 {
                    4
                } else {
                    8
                };
            }
            if pp5_ortho_here && state.s18_cut_runs > 1 {
                s20_call.w29_pp5_ortho_rerun = true;
                max_s18_gap = max_s18_gap.max(24);
                max_rounds = max_rounds.max(8);
            }
            if w4_deep {
                s20_call.w29_pp_deep_call = true;
                if state.s18_cut_runs == 1 {
                    max_s18_gap = max_s18_gap.max(32);
                    max_rounds = max_rounds.max(16);
                } else if state.s18_cut_runs == 2 {
                    max_s18_gap = max_s18_gap.max(28);
                    max_rounds = max_rounds.max(12).min(12);
                } else {
                    max_s18_gap = max_s18_gap.max(28);
                    max_rounds = max_rounds.max(10).min(10);
                }
            } else if w4_ortho {
                // Stage-B Phase B2b (`P3`): preserve Contract #1 (`max_s18_gap >= 24` on `run == 1`)
                // while pacing rerun rounds (`10 / 5 / 4`) + gain-velocity stall exit (`w4_ortho_pace`).
                max_s18_gap = max_s18_gap.max(24);
                max_rounds = if state.s18_cut_runs == 1 {
                    max_rounds.max(10).min(10)
                } else if state.s18_cut_runs == 2 {
                    5
                } else {
                    4
                };
            }
            match s18_tightker::run_s18_cut(
                code,
                state,
                wt,
                budget,
                max_rounds,
                max_s18_gap,
                w6.a9_a1b_hybrid && code.a9_active,
                state.blk_syn,
                &code.a9_block_of,
                s20_call,
                isa_level,
            ) {
                PruneDecision::Continue => {
                    if *wt != wt_before || state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => {
                    if matches!(other, PruneDecision::Prune(_)) {
                        #[cfg(feature = "midtree_forensics")]
                        crate::midtree_forensics::record_s18_exit(0);
                        if w6.w28_r2b_replay && *wt >= state.wdeg_min_depth as usize {
                            super::w28_replay::emit_cert_on_s12_d4_prune(
                                code,
                                state,
                                *wt,
                                *budget,
                                w6.w29_replay_128,
                            );
                        }
                    }
                    state.set_trace_tag("w6:s18_cut");
                    return other;
                }
            }
        } else if w6.w27_p1_wide
            && (w6.w9_s18_cut || w6.w9_s18_lite)
            && state.s18_rearm
            && s18_runs_ok
            && code.max_row <= s18_max_row_cap
            && (49..=88).contains(&code.n_words)
            && *budget >= 4
            && (state.d4_valid
                || state.used_bitboard_d2
                || (w6.w9_s18_cut && 3 * (state.sw as usize) > *budget))
        {
            s18_ran_here = true;
            state.s18_last_blk_len = state.block_trail.len();
            state.s18_cut_runs = state.s18_cut_runs.saturating_add(1);
            state.s18_rearm = false;
            let mut w88_rounds = 6usize;
            let mut w88_gap = 24i64;
            let mut s20_call = s20_cfg;
            if w6.w29_pp2_radar {
                if let Some((ra_b, ra_c, ra_d)) = hook_a_cert {
                    if !state.d4_valid && state.used_bitboard_d2 && state.completion_denom == 2 {
                        let raw_gap4 = 4 * (*budget as i64) - 2 * state.completion_total;
                        if super::w29_pp_moat::radar_wake(
                            code.max_row,
                            ra_b,
                            ra_c,
                            ra_d,
                            raw_gap4,
                            w88_gap,
                        ) {
                            s20_call.w29_pp_radar_wake = true;
                            w88_gap = w88_gap.max(raw_gap4);
                            w88_rounds = w88_rounds.max(if code.max_row <= 6 || *budget >= 27 {
                                16
                            } else {
                                12
                            });
                        }
                    }
                }
            }
            match s18_tightker::run_s18_cut_wide88_cold(
                code, state, wt, budget, w88_rounds, w88_gap, s20_call,
            ) {
                PruneDecision::Continue => {
                    if *wt != wt_before || state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => {
                    if matches!(other, PruneDecision::Prune(_))
                        && w6.w28_r2b_replay
                        && *wt >= state.wdeg_min_depth as usize
                    {
                        super::w28_replay::emit_cert_on_s12_d4_prune(
                            code,
                            state,
                            *wt,
                            *budget,
                            w6.w29_replay_128,
                        );
                    }
                    state.set_trace_tag("w6:s18_cut_wide88");
                    return other;
                }
            }
        }
        if !code.parity.even && state.s12_exact_wt {
            state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
        }
        // Wave 29 PP-Track #1 (`+ppmoat`) + BB-Track #3 (`+bbc3`): Hook C (post-`S18-Cut`, before `W27-Lift4`/`S87`/`S40a`/`S20`)!
        if (w6.w29_pp_moat || w6.w29_bb_fib64_moat)
            && self.pp_moat.is_some()
            && s18_ran_here
            && state.d4_valid
            && state.sw >= 2
        {
            match self
                .eval_pp_moat_hook(
                    code,
                    w6,
                    state,
                    *wt,
                    *budget,
                    true,
                    w6.w29_pp_moat_fib,
                    "w6:pp_moat_c",
                )
                .0
            {
                PruneDecision::Continue => {
                    if state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => return other,
            }
        }
        // Wave 31b `W31b-CosetDual` (`--w31-coset-dual` / `+w31cdual`): signed stabilizer-clique
        // `D4` lifting (`+C_1+...+C_k - g`) breaking through `B_2`-saturated walls (placed right
        // before post-`S18` `rc4c`/`capcover`/`rccasc` so tightened `g4` cascades automatically!).
        if w6.w31_coset_dual && self.s1a.use_coset && code.g > 0 && state.d4_valid && state.sw >= 2 {
            let dec_cd = super::w31_bounds_cdual::run_coset_dual_lift(
                code,
                state,
                *wt,
                *budget,
                "w6:w31_cdual",
            );
            if !matches!(dec_cd, PruneDecision::Continue) {
                return dec_cd;
            }
        }
        // Wave 32 `W32-B4a` (`--w32-eq-flow` / `+w32eqflow`): monotone pure-`H_X` satisfied-pair
        // `EqFlow` `D4` augmentation + zero-double-count unused-capacity prune!
        if w6.w32_eq_flow && state.sw > 0 {
            let dec_eq = super::w32_bounds_eqflow::run_w32_eqflow(
                code,
                state,
                *wt,
                *budget,
                "w6:w32_eqflow",
            );
            if !matches!(dec_eq, PruneDecision::Continue) {
                return dec_eq;
            }
        }
        // Addendum 18o (`+g6rc` / `+g6sc`) + Wave 31/31b `W31-RC-4C` (`+w31rc4c` / `+w31capcover` / `+w31rccasc`)
        // + Wave 32 `W32-B1` (`+w32fastrc`): Post-`S18` / post-`CosetDual` rerun ONLY if `g4` dropped!
        if (use_w31_rc4c || use_w32_fastrc || w6.w30_g6rc || w6.w30_g6sc)
            && (s18_ran_here || state.d4_prefix_dep)
            && state.d4_valid
        {
            let post_g4 = super::w30_g6rc::active_dual_g4(code, state, *wt, *budget).map(|(g, _)| g);
            let improved = match (post_g4, g6rc_pre_g4) {
                (Some(pg), Some(pre)) => pg < pre || (!use_w31_rc4c && use_w32_fastrc && pre > 4),
                (Some(_), None) => true,
                _ => false,
            };
            if improved {
                let allow_g6_lock = !self.use_a1b_sector
                    && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                    && !state.a1b_root_has_nontrivial_stab;
                let (dec_g6, _) = if use_w31_rc4c {
                    super::w31_bounds_rc4c::run_rc4c_ext(
                        code,
                        state,
                        *wt,
                        *budget,
                        allow_g6_lock,
                        w6.w30_g6sc,
                        self.s1a.use_coset,
                        w6.w31_cap_cover,
                        w6.w31_rc_cascade,
                        "w6:w31_rc4c_post",
                    )
                } else if use_w32_fastrc {
                    super::w32_bounds_fastrc::run_w32_fastrc_ext(
                        code,
                        state,
                        *wt,
                        *budget,
                        allow_g6_lock,
                        12,
                        self.s1a.use_coset,
                        w6.w34_fastrc2,
                        "w6:w32_fastrc_post",
                    )
                } else {
                    super::w30_g6rc::run_g6rc(
                        code,
                        state,
                        *wt,
                        *budget,
                        allow_g6_lock,
                        w6.w30_g6sc,
                        "w6:g6rc_post",
                    )
                };
                if !matches!(dec_g6, PruneDecision::Continue) {
                    return dec_g6;
                }
                if state.prep_restart {
                    return PruneDecision::Continue;
                }
            }
        }
        // Wave 32 `W32-B3` (`+w32bbsect` / `+w32qpair`): two-block parity/capacity `SectorProbe` &
        // column-verified divisor-quotient `(w_0, w_1)` `PairTable` post-`S18`/`D2`!
        if let Some(ref sec) = self.w32_sectors {
            let allow_sec_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_sec =
                sec.post_dual_probe(code, state, *wt, *budget, allow_sec_lock, "w6:w32_sectors");
            if !matches!(dec_sec, PruneDecision::Continue) {
                return dec_sec;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 34 `W34-B4b` (`--w34-lowk-cut` / `+w34lowk`): priced disjoint dual-coset packing
        // for `1 <= dual_k <= 18` (`684-4-63` `k=4`, `open_684`, `406/558/620`, `640`, `bb_2880`)!
        if let Some(ref lk) = self.w34_lowk {
            let dec_lk = lk.post_dual_probe(code, state, *wt, *budget, "w6:w34_lowk");
            if !matches!(dec_lk, PruneDecision::Continue) {
                return dec_lk;
            }
        }
        // Wave 33 Pillar 2 (`--w33-bz-rref` / `+w33bzrref`): full-`A_elig` GF(2) RREF signed-class
        // propagation + priced disjoint-basis BZ ISD (`nu <= 300`) + 5-bin quota-load exchange!
        if w6.w33_bz_rref && state.sw > 0 {
            let allow_bz_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_bz = super::w33_bounds_bzrref::run_w33_bzrref(
                code,
                state,
                wt,
                budget,
                allow_bz_lock,
                self.s1a.use_coset,
                "w6:w33_bzrref",
            );
            if !matches!(dec_bz, PruneDecision::Continue) {
                return dec_bz;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 33 Pillar 1 (`--w33-mitm2` / `+w33mitm2`): budget-free cokernel defect MITM
        // (`B = 4..=40`, `1 <= g4 <= 7`, `|Z_0| <= 384`) + `Lock-0`!
        if w6.w33_mitm2
            && (4..=40).contains(&*budget)
            && state.sw > 0
            && (state.d4_valid || (state.used_bitboard_d2 && state.completion_denom == 2))
        {
            let allow_ck_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_ck = super::w33_bounds_mitm8::run_w33_cokermitm(
                code,
                state,
                *wt,
                *budget,
                allow_ck_lock,
                "w6:w33_mitm2",
            );
            if !matches!(dec_ck, PruneDecision::Continue) {
                return dec_ck;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 33 Pillar 4B (`--w33-cclique` / `+w33cclique`): signed conflict-clique, odd-cycle &
        // ceiling site-rounded cuts with independent zero-trust dual verifier!
        if w6.w33_cclique
            && state.sw >= 2
            && (state.d4_valid || (state.used_bitboard_d2 && state.completion_denom == 2))
        {
            let dec_cc = super::w33_bounds_cclique::run_w33_cclique(
                code,
                state,
                *wt,
                *budget,
                self.s1a.use_coset,
                "w6:w33_cclique",
            );
            if !matches!(dec_cc, PruneDecision::Continue) {
                return dec_cc;
            }
        }
        // Wave 34 `W34-B3b` (`--w34-d4pair` / `+w34d4pair`): 100% stateless pure-`H_X` two-site
        // `D4` failed-literal blocker (`r_q + r_p + 2 * a_{qp} > gap4`)!
        if w6.w34_d4pair
            && code.max_row >= 8
            && state.sw > 0
            && *wt >= state.wdeg_min_depth as usize
        {
            let allow_d4p_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_dp = super::w34_bounds_branch::run_w34_d4pair(
                code,
                state,
                *wt,
                *budget,
                allow_d4p_lock,
                "w6:w34_d4pair",
            );
            if !matches!(dec_dp, PruneDecision::Continue) {
                return dec_dp;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 31 `W31-B3a` (`--w31-blossom` / `+w31blossom`): Sequential dynamic degree-<=2
        // residual Edmonds Blossom odd-moat + `slack == 1` stabilizer-clique lock (post-`S18` / post-`D2`).
        if w6.w31_blossom && state.sw >= 2 && (state.d4_valid || (state.used_bitboard_d2 && state.completion_denom == 2)) {
            let allow_bl_lock = !self.use_a1b_sector
                && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
                && !state.a1b_root_has_nontrivial_stab;
            let dec_bl = super::w31_bounds_blossom::run_blossom_moat(
                code,
                state,
                *wt,
                *budget,
                self.s1a.use_coset,
                allow_bl_lock,
                "w6:w31_blossom",
            );
            if !matches!(dec_bl, PruneDecision::Continue) {
                return dec_bl;
            }
            if state.prep_restart {
                return PruneDecision::Continue;
            }
        }
        // Wave 27 `W27-S` (`out_w27s`) + Astra Max `#104`: generalized `w <= 10, n/m <= 5632` `WideIndex`,
        // `O(m_words + popcount)` `WordBitIter` syndrome bitscan, `Prefix` live mask, and 5-tier SIMD lift.
        #[inline]
        fn lift4_probe<const N: usize>(
            code: &crate::csr::CsrCode,
            state: &crate::state::SearchState,
            wide: Option<&super::w25_lift4::WideIndex>,
            budget: usize,
            score: usize,
            exact: bool,
        ) -> bool {
            use super::w25_lift4::{Loads, Prefix, WordBitIter};

            let nw = code.n_words;
            let free = &state.free_mask[..nw];
            let mut intersection = Prefix::<u64, N>::new();
            let live: &[u64] = if state.u_alive_valid && state.u_alive.len() >= nw {
                for (&f, &a) in free.iter().zip(&state.u_alive[..nw]) {
                    intersection.push(f & a);
                }
                &intersection
            } else {
                free
            };
            let ids = WordBitIter::new(&state.syndrome[..code.m_words])
                .filter(|&r| r < code.m);
            let loads = Loads::Binary([
                &state.d4_scratch.b0[..nw],
                &state.d4_scratch.b1[..nw],
                &state.d4_scratch.b2[..nw],
            ]);
            let isa = state.isa_level;
            unsafe {
                match wide {
                    Some(idx) => idx.prunes_with_cardinality_at(
                        isa,
                        true,
                        budget,
                        score,
                        live,
                        loads,
                        ids,
                        |r| state.unsatisfied(r),
                        exact,
                    ),
                    None => code.w25_lift4_idx.prunes_with_cardinality_at(
                        isa,
                        true,
                        budget,
                        score,
                        live,
                        loads,
                        ids,
                        |r| state.unsatisfied(r),
                        exact,
                    ),
                }
            }
        }

        if w6.w27_lift4 {
            let original = *budget;
            let mismatch = code.parity.even && ((*wt ^ original) & 1) != 0;
            if mismatch && (original == 0 || state.s12_exact_wt) {
                state.set_trace_tag("w6:w27_lift4_even");
                return PruneDecision::Prune(PruneReason::Even);
            }
            let b = original - usize::from(mismatch);
            let nw = code.n_words;
            let wide_idx = self.w27_lift4.as_deref();
            let word_limit = if wide_idx.is_some() { 88 } else { 64 };
            if state.d4_valid
                && state.d4_scratch.total >= 0
                && nw <= word_limit
                && state.free_mask.len() >= nw
                && state.d4_scratch.b0.len() >= nw
                && state.d4_scratch.b1.len() >= nw
                && state.d4_scratch.b2.len() >= nw
                && state.syndrome.len() >= code.m_words
            {
                let score = state.d4_scratch.total as usize;
                let min_sites = score / 4 + usize::from(score % 4 != 0);
                if min_sites > b {
                    state.set_trace_tag("w6:w27_lift4");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if super::w25_lift4::enabled(true, b, score) {
                    let step = if code.parity.even { 2 } else { 1 };
                    let exact = (!mismatch && state.s12_exact_wt)
                        || b.checked_sub(step).map_or(true, |smaller| min_sites > smaller);
                    let pruned = if nw <= 64 {
                        lift4_probe::<64>(code, state, wide_idx, b, score, exact)
                    } else {
                        lift4_probe::<88>(code, state, wide_idx, b, score, exact)
                    };
                    if pruned {
                        state.set_trace_tag("w6:w27_lift4");
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                }
            }
        } else if w6.w25_lift4
            && state.d4_valid
            && state.d4_scratch.total >= 0
            && code.n_words <= 64
            && super::w25_lift4::enabled(true, *budget, state.d4_scratch.total as usize)
        {
            if lift4_probe::<64>(
                code,
                state,
                None,
                *budget,
                state.d4_scratch.total as usize,
                false,
            ) {
                state.set_trace_tag("w6:w25_lift4");
                return PruneDecision::Prune(PruneReason::Fractional);
            }
        }
        if (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
            && !code.s87_active
            && code.a9_active
            && w6.a9_a1b_hybrid
            && state.d4_valid
        {
            match s18_tightker::a9_eval_node_w27(code, state, *wt, budget, true, true) {
                PruneDecision::Continue => {
                    if state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => {
                    state.set_trace_tag("w6:a9_d4");
                    return other;
                }
            }
        }
        // Wave 20 `W20-A1`/`W20-S87` + Wave 21 `W21-A4a` + Wave 26 `W26-R3a`: D4-aware parity packing & lock!
        if w6.w20_s87_parity
            && code.s87_active
            && (w6.w21_clean_cpu || code.s87_ker_len > 1)
            && state.d4_valid
        {
            match s18_tightker::s87_eval_node_or_probe(
                code,
                state,
                *wt,
                budget,
                true,
                true,
                w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin,
            ) {
                PruneDecision::Continue => {
                    if state.prep_restart {
                        return PruneDecision::Continue;
                    }
                }
                other => {
                    state.set_trace_tag("w6:s87_d4");
                    return other;
                }
            }
        }
        let trail_before_s40 = state.trail_mark();
        // Wave 14.3 `W14.3-S40-FAST` (`Cond W14.3-3`): run `S40a` BEFORE `S20` and skip `S20` if restarting!
        let pp5_min_rb = if w4_ortho {
            4
        } else if pp5_ortho_here {
            8
        } else {
            10
        };
        if w6.w15_s40_fast {
            if w6.w14_s40 && !state.prep_restart && *wt == wt_before && state.u_alive_valid {
                let fast_gate = !w4_ortho;
                if !state.lock_u_alive_into_trail_ortho(
                    code,
                    true,
                    *wt,
                    *budget,
                    fast_gate,
                    pp5_b2av_here,
                    pp5_min_rb,
                ) {
                    state.set_trace_tag("w6:s40a_lock");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if state.prep_restart {
                    return PruneDecision::Continue;
                }
            }
            if w6.w29_pp5_stall && pp5_try_stall(code, state, *wt, wt_before, *budget) {
                return PruneDecision::Continue;
            }
            let min_k = if s20_cfg.any() { 1usize } else { 65usize };
            if (w6.w9_s18_fast || s20_cfg.any()) && state.u_alive_valid {
                let dec = if (min_k..=255).contains(&state.u_alive_count) {
                    s18_tightker::run_s18_fast(code, state, wt, budget, s20_cfg, isa_level)
                } else if w6.w13_s18_512 && (256..=511).contains(&state.u_alive_count) {
                    s18_tightker::run_s18_fast_512(code, state, wt, budget, s20_cfg, isa_level)
                } else if w6.w27_p1_wide
                    && code.n_words <= 88
                    && (512..=1023).contains(&state.u_alive_count)
                {
                    s18_tightker::run_s18_fast_1024_cold(code, state, wt, budget, s20_cfg)
                } else {
                    PruneDecision::Continue
                };
                match dec {
                    PruneDecision::Continue => {}
                    other => {
                        state.set_trace_tag("w6:s20_fast");
                        return other;
                    }
                }
            }
        } else {
            // Exact W8..W14.2 parity path: `S20` first, then `S40a`!
            let min_k = if s20_cfg.any() { 1usize } else { 65usize };
            if (w6.w9_s18_fast || s20_cfg.any()) && state.u_alive_valid {
                let dec = if (min_k..=255).contains(&state.u_alive_count) {
                    s18_tightker::run_s18_fast(code, state, wt, budget, s20_cfg, isa_level)
                } else if w6.w13_s18_512 && (256..=511).contains(&state.u_alive_count) {
                    s18_tightker::run_s18_fast_512(code, state, wt, budget, s20_cfg, isa_level)
                } else if w6.w27_p1_wide
                    && code.n_words <= 88
                    && (512..=1023).contains(&state.u_alive_count)
                {
                    s18_tightker::run_s18_fast_1024_cold(code, state, wt, budget, s20_cfg)
                } else {
                    PruneDecision::Continue
                };
                match dec {
                    PruneDecision::Continue => {}
                    other => {
                        state.set_trace_tag("w6:s20_fast");
                        return other;
                    }
                }
            }
            if w6.w14_s40 && !state.prep_restart && *wt == wt_before && state.u_alive_valid {
                if !state.lock_u_alive_into_trail_ortho(
                    code,
                    true,
                    *wt,
                    *budget,
                    false,
                    pp5_b2av_here,
                    pp5_min_rb,
                ) {
                    state.set_trace_tag("w6:s40a_lock");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                if state.prep_restart {
                    return PruneDecision::Continue;
                }
            }
            if w6.w29_pp5_stall && pp5_try_stall(code, state, *wt, wt_before, *budget) {
                return PruneDecision::Continue;
            }
        }
        // Wave 27 `W27-BB` (`Theorem W27-BB.1`, `out_w27bb:36-41, 508-545`):
        // Re-sweep `A9a × D4` / `S87 × D4` when `S40a` + `S20-F0` shrank `free_mask` without restarting!
        if (w6.w26_r3a_s87_5bin || w6.w27_p1_tjoin)
            && !state.prep_restart
            && *wt == wt_before
            && state.d4_valid
            && state.trail_mark() > trail_before_s40
        {
            let (decision, tag) = if !code.s87_active && code.a9_active && w6.a9_a1b_hybrid {
                (
                    s18_tightker::a9_eval_node_w27(code, state, *wt, budget, true, true),
                    "w6:a9_d4",
                )
            } else if code.s87_active
                && w6.w20_s87_parity
                && (w6.w21_clean_cpu || code.s87_ker_len > 1)
            {
                (
                    s18_tightker::s87_eval_node_or_probe(
                        code, state, *wt, budget, true, true, true,
                    ),
                    "w6:s87_d4",
                )
            } else {
                return PruneDecision::Continue;
            };

            match decision {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag(tag);
                    return other;
                }
            }
        }
        // Wave 28 Route 1 (`w28_r1_pp1`, `#581/#583/#584/#585/#607`): 2-hop pure-`i64` fixed-point `Q12`
        // `O(w)` PDHG (`LP_PP1`) + scale-invariant exact `Top-b` prune & `PP1-Fixpoint` RC blocking.
        if w6.w28_r1_pp1 {
            // `#607` Catch 1B: invalidate current `frame_depth` slot BEFORE the `d2_gap` gate so a
            // cousin's warm slot never leaks when this node skips `PP1`!
            if let Some(ref mut pp1) = state.w28_pp1 {
                pp1.invalidate_depth(state.frames.len());
            }
        }
        if w6.w28_r1_pp1
            && !state.prep_restart
            && *wt == wt_before
            && state.w28_pp1_runs < 2
            && state.sw >= 4
            && (5..=36).contains(&*budget)
        {
            let d2_gap = if state.used_bitboard_d2 && state.completion_denom == 2 {
                2 * (*budget as i64) - state.completion_total
            } else {
                2 * (*budget as i64)
            };
            // `#620/#621`: run opt-in `+r1` `PP1-PDHG` strictly on `!state.d4_valid` nodes in
            // `d2_gap in 9..=11` (zero duplicate CPU on `S18`-exhausted `d4_valid` nodes or wide `gap >= 12`).
            if !state.d4_valid && (9..=11).contains(&d2_gap) {
                state.w28_pp1_runs = state.w28_pp1_runs.saturating_add(1);
                match super::w28_pp1_pdhg::check_pp1_pdhg(
                    code,
                    state,
                    *wt,
                    *budget,
                    w6.w28_r1_rc_block,
                ) {
                    super::w28_pp1_pdhg::W28Pp1Outcome::Prune => {
                        state.set_trace_tag("w6:w28_pp1");
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    super::w28_pp1_pdhg::W28Pp1Outcome::Blocked => {
                        state.prep_restart = true;
                        return PruneDecision::Continue;
                    }
                    super::w28_pp1_pdhg::W28Pp1Outcome::Continue => {}
                }
            }
        }
        // Wave 29 Route 1 (`w29_r1_pp1`, `#646/#655/#656`) & Addendum 18g Priority (a) (`+ulp`):
        // Exact 2-hop Sparse Markowitz LU + BFRT Dual Simplex `LP_PP1` + `Q20` exact `i64` `Top-b`
        // prune & `RCblk` (`100% nodes(T)==nodes(1)`!).
        let lp_br_only = w6.w29_lp_branch_only_active(code);
        if w6.w29_pp1_active_for(code)
            || w6.w29_upper_lp
            || w6.w29_bb_upper_sb
            || w6.w29_mid_lp
            || w6.w29_lp_price
            || lp_br_only
        {
            if let Some(ref mut pp1) = state.w29_pp1 {
                pp1.invalidate_depth(state.frames.len());
            }
        }
        let lp_price_seed_here = super::w29_lp_price::supported(code)
            && ((w6.w29_lp_price
                && (w6.w29_upper_lp_at(code, *wt, *budget)
                    || (w6.w29_lp_seed6
                        && code.max_row >= 7
                        && (1..=6).contains(&*wt)
                        && *budget >= 12
                        && (*wt + *budget) >= 24)
                    || (!w6.w29_upper_lp
                        && (1..=4).contains(&*wt)
                        && *budget >= 12
                        && (*wt + *budget) >= 24)))
                || (lp_br_only
                    && (1..=4).contains(&*wt)
                    && *budget >= 12
                    && (*wt + *budget) >= 24));
        let w29_min_b = if w6.w29_r1_min_b10 { 10 } else { 5 };
        if w6.w29_pp1_active_for(code)
            && !state.prep_restart
            && *wt == wt_before
            && *wt >= (state.wdeg_min_depth as usize)
            && state.w29_pp1_runs < 2
            && state.sw >= 4
            && (w29_min_b..=36).contains(&*budget)
        {
            let run_pp1 = if state.d4_valid {
                w6.w29_pp1_tight_d4
                    && state.d4_scratch.total >= 0
                    && {
                        let parity_step = code.parity.even && ((*wt ^ *budget) & 1) != 0;
                        let eff_b = (*budget as i64) - (parity_step as i64);
                        let d4_gap = 4 * eff_b - state.d4_scratch.total;
                        (1..=8).contains(&d4_gap)
                    }
            } else {
                let d2_gap = if state.used_bitboard_d2 && state.completion_denom == 2 {
                    2 * (*budget as i64) - state.completion_total
                } else {
                    2 * (*budget as i64)
                };
                (3..=18).contains(&d2_gap)
            };
            if run_pp1 {
                state.w29_pp1_runs = state.w29_pp1_runs.saturating_add(1);
                match super::w29_pp1_simplex::check_pp1_simplex(
                    code,
                    state,
                    *wt,
                    *budget,
                    w6.w29_r1_rc_block,
                    w6.w29_r1_hop1,
                ) {
                    super::w29_pp1_simplex::W29Pp1Outcome::Prune => {
                        state.set_trace_tag("w6:w29_pp1");
                        return PruneDecision::Prune(PruneReason::Fractional);
                    }
                    super::w29_pp1_simplex::W29Pp1Outcome::Blocked => {
                        state.prep_restart = true;
                        return PruneDecision::Continue;
                    }
                    super::w29_pp1_simplex::W29Pp1Outcome::Continue => {}
                }
            }
        } else if !w6.w29_pp1_active_for(code)
            && (w6.upper_lp_node(code, state, *wt, *budget, config.even_repair_cap > 0)
                || lp_price_seed_here)
            && !state.prep_restart
            && *wt == wt_before
            && state.w29_pp1_runs < 2
            && state.sw >= 4
        {
            // `#905` §2.2-2.3 + `#107 v2` + Wave LP-1B (`+lpprice`): stateless cold parent `LP_PP1`
            // with optional signed-price certificate export into `state.w29_lp_price`.
            let max_piv = if *wt <= 2 { 200usize } else { 120usize };
            state.w29_pp1_runs = state.w29_pp1_runs.saturating_add(1);
            let (outcome, seed_out) = if lp_price_seed_here {
                let (o, _lb, so) = super::w29_pp1_simplex::check_pp1_simplex_upper_export(
                    code,
                    state,
                    *wt,
                    *budget,
                    true,
                    w6.w29_r1_hop1,
                    false,
                    max_piv,
                );
                (o, so)
            } else {
                let (o, _lb) = super::w29_pp1_simplex::check_pp1_simplex_upper(
                    code,
                    state,
                    *wt,
                    *budget,
                    true,
                    w6.w29_r1_hop1,
                    false,
                    max_piv,
                );
                (o, super::w29_lp_price::SeedOutcome::Kept)
            };
            if outcome != super::w29_pp1_simplex::W29Pp1Outcome::Continue {
                if let Some(ref mut pp1) = state.w29_pp1 {
                    pp1.invalidate_depth(state.frames.len());
                }
            }
            match outcome {
                super::w29_pp1_simplex::W29Pp1Outcome::Prune => {
                    state.set_trace_tag("w6:w29_ulp");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                super::w29_pp1_simplex::W29Pp1Outcome::Blocked => {
                    state.prep_restart = true;
                    return PruneDecision::Continue;
                }
                super::w29_pp1_simplex::W29Pp1Outcome::Continue => {
                    if !lp_br_only && seed_out == super::w29_lp_price::SeedOutcome::Adopted {
                        if let Some(mut lp) = state.w29_lp_price.take() {
                            let cert = if w6.w29_lp_compose {
                lp.compose_and_rc_block(code, state, *wt, *budget)
            } else {
                lp.certify_and_rc_block(code, state, *wt, *budget)
            };
                            match cert {
                                super::w29_lp_price::LpCertOutcome::Prune => {
                                    state.w29_lp_price = Some(lp);
                                    state.set_trace_tag("w6:lp_price_seed_prune");
                                    return PruneDecision::Prune(PruneReason::Fractional);
                                }
                                super::w29_lp_price::LpCertOutcome::Blocked => {
                                    state.w29_lp_price = Some(lp);
                                    if state.lp_price_restarts < 2 {
                                        state.lp_price_restarts += 1;
                                        state.prep_restart = true;
                                        return PruneDecision::Continue;
                                    }
                                }
                                super::w29_lp_price::LpCertOutcome::Continue { eff_b, .. } => {
                                    if w6.w29_lp_schur
                                        && lp.run_residual_schur_2flip(code, state, eff_b)
                                    {
                                        state.w29_lp_price = Some(lp);
                                        state.set_trace_tag("w6:lp_schur_seed_prune");
                                        return PruneDecision::Prune(PruneReason::Fractional);
                                    }
                                    state.w29_lp_price = Some(lp);
                                }
                            }
                        }
                    }
                }
            }
        } else if w6.w29_mid_lp_in_band(code, state, *wt, *budget)
            && !state.prep_restart
            && *wt == wt_before
            && state.w29_pp1_runs == 0
            && state.sw >= 4
        {
            // Addendum 18g `#108` (`+mlp`): tight-band mid-tree `#106c` `LP_PP1` (`d2_gap in 1..=8`,
            // `!d4_valid`, `96` cold pivots; 2-hop on `w<=6`, 1-hop on `w>=7`). Disjoint depth band
            // from `+ulp+usb`; slot invalidated by `p0.rs` on `'prep_loop` restart, `rollback_pre`,
            // and before `frames.push`.
            state.w29_pp1_runs = 1;
            let hop1 = code.max_row > 6;
            let (outcome, _lb_q20) = super::w29_pp1_simplex::check_pp1_simplex_upper(
                code,
                state,
                *wt,
                *budget,
                true,
                hop1,
                false,
                96,
            );
            if outcome != super::w29_pp1_simplex::W29Pp1Outcome::Continue {
                if let Some(ref mut pp1) = state.w29_pp1 {
                    pp1.invalidate_depth(state.frames.len());
                }
            }
            match outcome {
                super::w29_pp1_simplex::W29Pp1Outcome::Prune => {
                    state.set_trace_tag("w6:w29_mlp");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                super::w29_pp1_simplex::W29Pp1Outcome::Blocked => {
                    state.prep_restart = true;
                    return PruneDecision::Continue;
                }
                super::w29_pp1_simplex::W29Pp1Outcome::Continue => {}
            }
        }
        PruneDecision::Continue
    }

    #[inline(always)]
    fn post_bound(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        unsat_count: usize,
    ) -> PruneDecision {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match self.isa_level {
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    self.post_bound_avx512(code, state, wt, budget, unsat_count)
                },
                IsaLevel::Avx2 => unsafe {
                    self.post_bound_avx2(code, state, wt, budget, unsat_count)
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    self.post_bound_bmi2(code, state, wt, budget, unsat_count)
                },
                IsaLevel::Popcnt => unsafe {
                    self.post_bound_popcnt(code, state, wt, budget, unsat_count)
                },
                IsaLevel::Scalar => self.post_bound_scalar(code, state, wt, budget, unsat_count),
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.post_bound_scalar(code, state, wt, budget, unsat_count)
        }
    }

    #[inline(always)]
    fn owns_a8_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        minavail: usize,
    ) -> bool {
        // 1. Exact `wt == 1` `c0` pin ownership (`select_check_inner` L1169-1182).
        if wt == 1 && state.a8_root_active {
            if let Some(&r_u32) = state.selected_list.first() {
                let r = r_u32 as usize;
                let pin_c0 = (self.w6.w19_r1_b2 && code.anchor_site == 0 && code.max_row >= 8)
                    || (self.w6.w29_bb_canon && self.a8.has_reg_canon_root(r));
                if pin_c0 {
                    if let Some(c0) = self.a8.root_c0_check(r) {
                        if state.unsatisfied(c0) {
                            return true;
                        }
                    }
                }
            }
        }
        // 2. Exact `w9_a8_frontier` ownership: true ONLY when at least one unsatisfied
        //    min-arity row actually touches `state.a8_front_q` (so A8 actually claims the pivot!).
        let is_r1_trans = (self.w6.w19_r1_b2
            && code.max_row >= 8
            && state
                .selected_list
                .first()
                .and_then(|&r| self.a8.root_c0_check(r as usize))
                .is_some())
            || (self.w6.w29_bb_canon
                && state
                    .selected_list
                    .first()
                    .is_some_and(|&r| self.a8.has_reg_canon_root(r as usize)));
        let max_fq_wt = if is_r1_trans { 3usize } else { 6usize };
        if self.w6.w9_a8_frontier
            && state.a8_root_active
            && wt <= max_fq_wt
            && !state.u_alive_valid
            && state.a8_front_q != u32::MAX
            && minavail > 2
            && code.single_word_checks
        {
            let front_q = state.a8_front_q as usize;
            return code.vc_packed(front_q).iter().any(|&packed| {
                let row = (packed >> 6) as usize;
                state.unsatisfied(row)
                    && (state.avail_word(code, row).count_ones() as usize) == minavail
            });
        }
        false
    }

    #[inline(always)]
    fn select_check(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        default_best: usize,
        minavail: usize,
    ) -> usize {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match self.isa_level {
                IsaLevel::Avx512Vpopcntdq => unsafe {
                    self.select_check_avx512(code, state, wt, budget, default_best, minavail)
                },
                IsaLevel::Avx2 => unsafe {
                    self.select_check_avx2(code, state, wt, budget, default_best, minavail)
                },
                IsaLevel::PopcntBmi2 => unsafe {
                    self.select_check_bmi2(code, state, wt, budget, default_best, minavail)
                },
                IsaLevel::Popcnt => unsafe {
                    self.select_check_popcnt(code, state, wt, budget, default_best, minavail)
                },
                IsaLevel::Scalar => {
                    self.select_check_scalar(code, state, wt, budget, default_best, minavail)
                }
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.select_check_scalar(code, state, wt, budget, default_best, minavail)
        }
    }

    #[inline(never)]
    fn pre_branch_w6(
        &self,
        code: &CsrCode,
        config: &SolverConfig,
        state: &mut SearchState,
        wt: &mut usize,
        budget: &mut usize,
        best: &mut usize,
        minavail: usize,
        isa_level: IsaLevel,
    ) -> PruneDecision {
        // Wave 9 `W9-B1` (`S18-Fast`, `#377`/`#417` #1): only run here if `post_dual_w6` did not
        // already check this node via `S18-Cut`/`S18-Fast` (i.e. `S4a` newly created `u_alive`).
        let w6 = &config.w6;
        let wt_before_pb = *wt;
        let dec = 'pb: {
        if w6.w9_s18_fast && !state.d4_valid && state.u_alive_valid && w6.w27_p1_tjoin {
            // `W27-BG.3` (`out_w27bg:51` + `!state.d4_valid` completeness proof): keep `f1: false`
            // (`S4a` `u_alive` does not carry `D4`'s `phi_{b-1} < total_d4` `remaining_b == 0` invariant
            // assumed by `s18_tightker.rs:2485, 16847`), while unlocking `f0`, `gray`, `MITM`, `ProjBZ`,
            // `a3_parrow`, `S87`, & `w27_nonempty_budget` across `1..=1023`!
            let s20_pb_w27 = s18_tightker::S20Config {
                f0: w6.w10_s20_f0,
                f1: false,
                gray: w6.w10_s20_gray,
                use_coset: config.use_coset_pruning && code.g > 0,
                hom_ker: w6.w11_a1_hom,
                w17_bz_coset: w6.w17_bz_coset,
                w18_dual_k256: w6.w18_dual_k256,
                w18_a1_kermitm: w6.w18_a1_kermitm,
                w18_r2_projbz: w6.w18_r2_projbz,
                w19_cpu_opt: w6.w19_cpu_opt,
                w20_a3_parrow: w6.w20_a3_parrow,
                w20_s87_parity: w6.w20_s87_parity,
                w27_p1_tjoin: true,
                w27_p1_wide: w6.w27_p1_wide,
                ..s18_tightker::S20Config::default()
            };
            let mut wt_tmp = *wt;
            let mut b_tmp = *budget;
            let trail_before_pb = state.trail_mark();
            let min_k = if s20_pb_w27.any() { 1 } else { 65 };
            let k = state.u_alive_count;
            let dec = if (min_k..=255).contains(&k) {
                s18_tightker::run_s18_fast(
                    code,
                    state,
                    &mut wt_tmp,
                    &mut b_tmp,
                    s20_pb_w27,
                    isa_level,
                )
            } else if w6.w13_s18_512 && (256..=511).contains(&k) {
                s18_tightker::run_s18_fast_512(
                    code,
                    state,
                    &mut wt_tmp,
                    &mut b_tmp,
                    s20_pb_w27,
                    isa_level,
                )
            } else if w6.w27_p1_wide && code.n_words <= 88 && (512..=1023).contains(&k) {
                s18_tightker::run_s18_fast_1024_cold(code, state, &mut wt_tmp, &mut b_tmp, s20_pb_w27)
            } else {
                PruneDecision::Continue
            };
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:pre_branch_s18_fast");
                break 'pb dec;
            }
            if state.trail_mark() > trail_before_pb {
                state.prep_restart = true;
                break 'pb PruneDecision::Continue;
            }
        } else if config.w6.w9_s18_fast && !state.d4_valid && state.u_alive_valid {
            let mut wt_tmp = *wt;
            let mut b_tmp = *budget;
            let s20_pb = s18_tightker::S20Config {
                hom_ker: config.w6.w11_a1_hom,
                ..s18_tightker::S20Config::default()
            };
            let dec = if (65..=255).contains(&state.u_alive_count) {
                s18_tightker::run_s18_fast(code, state, &mut wt_tmp, &mut b_tmp, s20_pb, isa_level)
            } else if config.w6.w27_p1_wide
                && config.w6.w13_s18_512
                && (256..=511).contains(&state.u_alive_count)
            {
                s18_tightker::run_s18_fast_512(
                    code,
                    state,
                    &mut wt_tmp,
                    &mut b_tmp,
                    s20_pb,
                    isa_level,
                )
            } else if config.w6.w27_p1_wide
                && code.n_words <= 88
                && (512..=1023).contains(&state.u_alive_count)
            {
                s18_tightker::run_s18_fast_1024_cold(code, state, &mut wt_tmp, &mut b_tmp, s20_pb)
            } else {
                PruneDecision::Continue
            };
            match dec {
                PruneDecision::Continue => {}
                other => {
                    state.set_trace_tag("w6:pre_branch_s18_fast");
                    break 'pb other;
                }
            }
        }
        // Wave 18 Route 3 (`p_best_w18`, `#757`) + Addendum 18g Priority (b) (`+usb`, `#845/#852`):
        // - Arch-4 (`code.max_row <= 6` Giant BB): keeps `S23` (`S46/S47b/S50`) + `S70` fallback (`p_best_w171`).
        // - Arch-1/2/3 (`code.max_row >= 8` Pareto/CPM/CLP): skips `S23` and runs `S76` (`M3_D2Conj + B3_S76_DefMRV`)!
        // - When `upper_sb_here` (`+usb` at `wt <= 8, budget >= 16, wt+budget >= 28/34`), bypass `S23` and `w28_r2a`
        //   so Continuous-Q20 LP Strong Branching owns the top-of-tree branch decision on ALL families (`w <= 10`).
        if !config.w6.bb12_owns_upper(code)
            && config.w6.w29_upper_sb_at(code, *wt, *budget)
            && !config.w6.w29_pp1_active_for(code)
            && config.w6.w29_usb_front_guard(state, *wt)
            && minavail > 2
        {
            break 'pb PruneDecision::Continue;
        }
        let lp_br_active = config.w6.price_branch_owns_node(code, state, *wt);
        let upper_sb2_here = !lp_br_active
            && config.w6.w29_upper_sb2_at(code, *wt, *budget)
            && !config.w6.w29_usb_front_guard(state, *wt);
        let upper_sb_here = !lp_br_active
            && (upper_sb2_here
                || (!config.w6.w29_pp1_active_for(code)
                    && config.w6.upper_sb_node(
                        code,
                        state,
                        *wt,
                        *budget,
                        config.even_repair_cap > 0,
                    )));
        let bb_prefix_pd2 = config.w6.bb12_owns_upper(code)
            && (2..=3).contains(&*wt)
            && config.w6.w29_upper_pd2_at(code, *wt, *budget);
        let bb_force_s76 = !lp_br_active
            && (bb_prefix_pd2 || config.w6.w29_bb_pd2_paced_at(code, *wt, *budget));
        let wants_s76 = upper_sb_here || bb_force_s76;
        let bb76 = super::w29_bb_fib64::Bb76::new(
            code.max_row <= 6,
            code.n,
            config.w6.w29_bb_s76_fallback,
            config.w6.w29_bb_s76_full,
        );
        let run_s23_here = bb76.run_s23(
            (config.w6.w11_s23 || config.w6.w12_s23_turbo || config.w6.w12_s29_zero)
                && (!config.w6.w18_adaptive || code.max_row <= 6)
                && !wants_s76,
        );
        if run_s23_here {
            let dec = s14::run_s23_lookahead(
                code, config, state, wt, budget, best, minavail, isa_level,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:s23");
                break 'pb dec;
            }
            if state.sb_ran || !config.w6.w17_1_s70_d2look {
                break 'pb dec;
            }
        }
        if config.w6.w28_r2a_branch
            && !wants_s76
            && !state.sb_ran
            && *budget >= 6
            && !state.d4_valid
            && state.used_bitboard_d2
            && state.completion_denom == 2
            && (2 * (*budget as i64) - state.completion_total) > 8
            && !(state.defer_work_stealing && *wt <= a1::MAX_ORBITAL_DEPTH)
            && !(state.a8_root_active && state.a8_front_q != u32::MAX && *wt <= 6)
            && code.single_word_checks
            && code.max_row <= 10
        {
            let dec = s14::run_w28_r2a_wide_chooser(
                code, config, state, wt, budget, best, minavail, isa_level,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:w28_r2a");
                break 'pb dec;
            }
            if state.sb_ran {
                break 'pb PruneDecision::Continue;
            }
        }
        if (config.w6.w17_1_s70_d2look || wants_s76) && !state.sb_ran && *budget >= 6 {
            let use_s76 = wants_s76
                || (config.w6.w18_s76_d2conj
                    && bb76.use_s76(!config.w6.w18_adaptive || code.max_row > 6));
            if use_s76 {
                let dec = s14::run_s76_d2_lookahead_with_pp(
                    code,
                    config,
                    state,
                    wt,
                    budget,
                    best,
                    minavail,
                    self.pp_moat.as_deref(),
                    isa_level,
                );
                if !matches!(dec, PruneDecision::Continue) {
                    state.set_trace_tag("w6:s76");
                }
                break 'pb dec;
            }
            let dec = s14::run_s70_d2_lookahead_with_pp(
                code,
                config,
                state,
                wt,
                budget,
                best,
                minavail,
                self.pp_moat.as_deref(),
                isa_level,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:s70");
            }
            break 'pb dec;
        }
        if config.w6.s14_probe {
            let dec = s14::run_s14_lookahead(
                code, config, state, *wt, *budget, best, minavail, isa_level,
            );
            if !matches!(dec, PruneDecision::Continue) {
                state.set_trace_tag("w6:s14");
            }
            break 'pb dec;
        }
        PruneDecision::Continue
        };
        let lp_br_only_post = config.w6.w29_lp_branch_only_active(code);
        let lp_a8_guard_post = state.a8_root_active
            && (*wt == 1 || (code.max_row >= 7 && *wt <= 6 && state.a8_front_q != u32::MAX));
        if matches!(dec, PruneDecision::Continue)
            && *wt == wt_before_pb
            && !state.prep_restart
            && *best < code.m
            && state.unsatisfied(*best)
            && (config.w6.w29_lp_branch || lp_br_only_post)
            && *wt <= 12
            && !lp_a8_guard_post
            && state.sw > 0
            && state.w29_lp_price.as_ref().is_some_and(|lp| lp.active)
        {
            let do_repair = lp_br_only_post;
            let wide_signal_gate = lp_br_only_post && code.max_row >= 7;
            let mut lp = state.w29_lp_price.take().unwrap();
            let br = lp.score_disjoint_children_opts(
                code,
                state,
                *wt,
                *budget,
                *best,
                do_repair,
                wide_signal_gate,
                config.w6.w29_lp_branch_res,
            );
            state.w29_lp_price = Some(lp);
            match br {
                super::w29_lp_price::LpBranchOutcome::Prune => {
                    state.set_trace_tag("w6:lp_br_prune");
                    return PruneDecision::Prune(PruneReason::Fractional);
                }
                super::w29_lp_price::LpBranchOutcome::Selected {
                    check,
                    len,
                    sites,
                    dead_mask,
                } => {
                    assert!(
                        state.unsatisfied(check),
                        "w29_lp_price selected satisfied check {check}"
                    );
                    *best = check;
                    state.lp_br_check = check as u32;
                    state.lp_br_len = len as u8;
                    state.lp_br_sites = sites;
                    state.lp_br_dead_mask = dead_mask;
                }
                super::w29_lp_price::LpBranchOutcome::Unchanged => {}
            }
        }
        dec
    }

    #[inline(always)]
    fn filter_options(
        &self,
        code: &CsrCode,
        state: &SearchState,
        wt: usize,
        budget: usize,
        options: &mut [BranchOption],
    ) {
        self.s7.filter_options(code, state, wt, budget, options);
        if let Some(ref a1b) = self.a1b {
            a1b.filter_options(code, state, wt, budget, options);
        }
        // Wave 19 `W19-R1` (`#840`/`#842`/`#853`/`#855`): strictly on active `TransverseRootTable`
        // roots at `wt == 1`, sort `c_0` options by ascending `opt.site` (closure-free, zero
        // `p0.rs` monomorphization impact, preserves `V_2`/`V_1` on `w <= 6` `OrbitA8Table` roots).
        if self.w6.w19_r1_b2
            && code.anchor_site == 0
            && code.max_row >= 8
            && wt == 1
            && state.a8_root_active
            && !state.selected_list.is_empty()
            && self
                .a8
                .root_c0_check(state.selected_list[0] as usize)
                .is_some()
        {
            let root_v = state.selected_list[0];
            for i in 1..options.len() {
                let key = options[i];
                let key_k = key.site.wrapping_sub(root_v);
                let mut j = i;
                while j > 0 && options[j - 1].site.wrapping_sub(root_v) > key_k {
                    options[j] = options[j - 1];
                    j -= 1;
                }
                options[j] = key;
            }
        }
        // Wave 31 `W31-B2` (`--w31-deep-stab` / `+w31deepstab`) + Wave 33 Pillar 3 (`+w33lexorb`):
        // MUST run STRICTLY LAST in `filter_options`!
        if !self.use_a1b_sector {
            if let Some(ref stab) = self.w31_stab {
                stab.filter_options(state, wt, options);
            }
            if let Some(ref lex) = self.w33_lexorb {
                lex.filter_options(state, wt, options);
            }
        }
    }

    #[inline(always)]
    fn on_push_site(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        wt: usize,
        budget: usize,
    ) -> bool {
        // Cond W9-A2-6: `S1a::on_push_site` runs FIRST, then `A8` depth-2 affine, then `A11`/`W25-Strict`!
        if !self.s1a.on_push_site(code, state, v, wt, budget) {
            return false;
        }
        if (self.w6.w25_strict_coset || self.w6.w25b_a8_b2)
            && wt == 2
            && state.a8_root_active
            && state.selected_list.len() >= 2
        {
            let a8_blk0 = state.trail_mark();
            let ok = self.a8.on_push_depth2(
                code,
                state,
                state.selected_list[0] as usize,
                v,
                wt + budget,
            );
            if !ok || state.trail_mark() > a8_blk0 {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
            if !ok {
                return false;
            }
        }
        if self.w6.w25_strict_coset
            && code.w25_strict.active
            && !a11::check_w25_strict_coset(code, state, v)
        {
            return false;
        }
        if self.w6.w28_r3b_coset
            && code.w28_comp.active
            && !a11::check_w28_comp_coset(code, state, v)
        {
            return false;
        }
        if (self.w6.w9_a11_2g || self.w6.w11_a2_span || self.w6.w20_a11_tri || self.w6.w25b_tri_sat)
            && (code.a11_active || code.a11_tri_active)
        {
            return a11::on_push_site(code, state, v, self.w6.w9_a11_chain);
        }
        true
    }

    #[inline(always)]
    fn on_sibling_advance(
        &self,
        code: &CsrCode,
        state: &mut SearchState,
        v: usize,
        wt: usize,
        budget: usize,
    ) {
        if let Some(ref a1b) = self.a1b {
            let blk0 = state.trail_mark();
            a1b.on_sibling_advance(code, state, v, wt, budget);
            if state.trail_mark() > blk0 {
                state.prefix_dep_events = state.prefix_dep_events.saturating_add(1);
            }
        }
    }

    #[inline(always)]
    fn on_node_exhausted_w6(
        &self,
        code: &CsrCode,
        config: &SolverConfig,
        state: &mut SearchState,
        wt: usize,
        budget: usize,
    ) {
        if config.w6.w33_dag_nogood {
            let has_filter_sym = self.use_a1b_sector
                || self.w31_stab.is_some()
                || self.w33_lexorb.is_some();
            super::w33_bounds_dagnogood::on_node_exhausted(
                code,
                state,
                wt,
                budget,
                has_filter_sym,
            );
        } else if config.w6.w31_nogood {
            super::w31_bounds_nogood::on_node_exhausted(
                code,
                state,
                self.use_a1b_sector,
                config.w6.w31_deep_stab,
            );
        } else if config.w6.a4_nogood {
            a4::insert(code, state, wt, budget);
        }
    }
}


/// Wave 19 `Theorem W19-R1.2` (`Confined-Kernel Exact Root Collapse`, `nu <= 18`, `Cond W19-R1b`,
/// `#840`/`#841`/`#842`):
/// - `0.2 us` pre-gate: `free_cnt > active_m + 18 => Continue`.
/// - Dynamic `f_words = (free_cnt + 63) / 64`, full-`m` GF(2) RREF (`0 == 1 => Prune`),
///   descending-`piv_col` back-sub (`Cond W17-A1-8i`), and Gray enumeration starting at `step = 0`
///   verifying `wt(S | x_F) > 0 && wt <= max_wt && stab_basis.is_nontrivial_words(&cur_words)`.
#[cold]
#[inline(never)]
fn run_confined_kernel_collapse(
    code: &CsrCode,
    state: &SearchState,
    wt: usize,
    budget: usize,
    enable_cpm: bool,
    isa_level: IsaLevel,
) -> PruneDecision {
    const MAX_NU_GRAY: usize = 18;
    let max_nu_gate: usize = if enable_cpm { 34 } else { MAX_NU_GRAY };
    let nw = code.n_words;
    let mut free_cnt = 0usize;
    for w in 0..nw {
        free_cnt += unsafe { *state.free_mask.get_unchecked(w) }.count_ones() as usize;
    }
    if free_cnt == 0 {
        return PruneDecision::Continue;
    }

    // `0.2 us` pre-gate (`#842`): count active checks with >= 1 free site.
    let mut active_m = 0usize;
    if code.single_word_checks {
        for ci in 0..code.m {
            if state.avail_word(code, ci) != 0 {
                active_m += 1;
            }
        }
    } else {
        for ci in 0..code.m {
            if code.hr(ci).iter().any(|&q| !state.is_forbidden(q as usize)) {
                active_m += 1;
            }
        }
    }
    if free_cnt > active_m + max_nu_gate {
        return PruneDecision::Continue;
    }

    // Map free sites `0..free_cnt` (dynamic `f_words`, no `512`-bit truncation!).
    let mut free_sites: Vec<u32> = Vec::with_capacity(free_cnt);
    let mut site_to_col = vec![u32::MAX; code.n];
    for w in 0..nw {
        let mut fm = unsafe { *state.free_mask.get_unchecked(w) };
        let base = w << 6;
        while fm != 0 {
            let q = base + (fm.trailing_zeros() as usize);
            fm &= fm - 1;
            if q < code.n {
                site_to_col[q] = free_sites.len() as u32;
                free_sites.push(q as u32);
            }
        }
    }
    let free_cnt = free_sites.len();
    if free_cnt == 0 {
        return PruneDecision::Continue;
    }
    let f_words = (free_cnt + 63) / 64;

    // Full-`m` GF(2) forward elimination on `F`.
    let mut piv_rows: Vec<Option<Vec<u64>>> = vec![None; free_cnt];
    let mut piv_rhs = vec![0u8; free_cnt];
    let mut rank = 0usize;
    let mut row_buf = vec![0u64; f_words];

    for ci in 0..code.m {
        let rem_rows = code.m - ci;
        if free_cnt > rank + rem_rows + max_nu_gate {
            return PruneDecision::Continue;
        }
        row_buf.fill(0);
        let mut any_bit = false;
        for &q_u32 in code.hr(ci) {
            let col = site_to_col[q_u32 as usize];
            if col != u32::MAX {
                let c = col as usize;
                row_buf[c >> 6] |= 1u64 << (c & 63);
                any_bit = true;
            }
        }
        let mut rhs = u8::from(state.unsatisfied(ci));
        if !any_bit {
            if rhs != 0 {
                return PruneDecision::Prune(PruneReason::Fractional);
            }
            continue;
        }

        let mut stored = false;
        for w in 0..f_words {
            while row_buf[w] != 0 {
                let b = row_buf[w].trailing_zeros() as usize;
                let piv = (w << 6) + b;
                if let Some(ref pv) = piv_rows[piv] {
                    for w2 in w..f_words {
                        row_buf[w2] ^= pv[w2];
                    }
                    rhs ^= piv_rhs[piv];
                } else {
                    piv_rows[piv] = Some(row_buf.clone());
                    piv_rhs[piv] = rhs;
                    rank += 1;
                    stored = true;
                    break;
                }
            }
            if stored {
                break;
            }
        }
        if !stored && rhs != 0 {
            return PruneDecision::Prune(PruneReason::Fractional);
        }
    }

    let nu = free_cnt - rank;
    if nu > max_nu_gate {
        return PruneDecision::Continue;
    }

    // Collect free columns (`0..nu`) and map to `0..nu`.
    let mut free_cols: Vec<usize> = Vec::with_capacity(nu);
    let mut free_idx = vec![usize::MAX; free_cnt];
    for c in 0..free_cnt {
        if piv_rows[c].is_none() {
            free_idx[c] = free_cols.len();
            free_cols.push(c);
        }
    }

    // Descending-`piv_col` back-substitution (`Cond W17-A1-8i`) -> `rref_free` (`u64` covers `nu <= 34`!).
    let mut rref_free = vec![0u64; free_cnt];
    let mut rref_rhs = vec![0u8; free_cnt];
    for p in (0..free_cnt).rev() {
        let Some(ref pv) = piv_rows[p] else {
            continue;
        };
        let mut fm = 0u64;
        let mut rhs = piv_rhs[p];
        let start_w = p >> 6;
        for w in start_w..f_words {
            let mut m = pv[w];
            if w == start_w {
                m &= !0u64 << (p & 63);
                m &= !(1u64 << (p & 63));
            }
            let base = w << 6;
            while m != 0 {
                let c = base + (m.trailing_zeros() as usize);
                m &= m - 1;
                if free_idx[c] != usize::MAX {
                    fm ^= 1u64 << free_idx[c];
                } else {
                    fm ^= rref_free[c];
                    rhs ^= rref_rhs[c];
                }
            }
        }
        rref_free[p] = fm;
        rref_rhs[p] = rhs;
    }

    // Wave 20 `W20-A1` (`Cond W20-A1c`, `Cond W20-Astra-CPM1..9`):
    // When `19 <= nu <= 34`, invoke `#[cold]` `Astra-CPM` fiber shortening reusing our exact RREF!
    if nu > MAX_NU_GRAY {
        let sites_usize: Vec<usize> = free_sites.iter().map(|&q| q as usize).collect();
        let mut x0_sites = vec![0u64; f_words];
        let mut basis_sites: Vec<Vec<u64>> = vec![vec![0u64; f_words]; nu];
        for (j, &fc) in free_cols.iter().enumerate() {
            basis_sites[j][fc >> 6] |= 1u64 << (fc & 63);
        }
        for p in 0..free_cnt {
            if piv_rows[p].is_none() {
                continue;
            }
            let pw = p >> 6;
            let pbit = 1u64 << (p & 63);
            if rref_rhs[p] != 0 {
                x0_sites[pw] |= pbit;
            }
            let mut fm = rref_free[p];
            while fm != 0 {
                let j = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                basis_sites[j][pw] |= pbit;
            }
        }
        if let Some(dec) = s18_tightker::run_astra_cpm_fiber_check_confined(
            code,
            state,
            &sites_usize,
            &x0_sites,
            &basis_sites,
            nu,
            budget,
        ) {
            return dec;
        }
        return PruneDecision::Continue;
    }

    // Build qubit-space `cur_words = selected ^ x0` and `basis[0..nu]`.
    let mut cur_words = state.selected.words().to_vec();
    let mut basis: Vec<Vec<u64>> = vec![vec![0u64; nw]; nu];
    for (j, &fc) in free_cols.iter().enumerate() {
        let q = free_sites[fc] as usize;
        basis[j][q >> 6] |= 1u64 << (q & 63);
    }
    for p in 0..free_cnt {
        if piv_rows[p].is_none() {
            continue;
        }
        let q = free_sites[p] as usize;
        let qw = q >> 6;
        let qbit = 1u64 << (q & 63);
        if rref_rhs[p] != 0 {
            cur_words[qw] ^= qbit;
        }
        let mut fm = rref_free[p];
        while fm != 0 {
            let j = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            basis[j][qw] |= qbit;
        }
    }

    let max_wt = wt + budget;
    confined_gray_enum_dispatch(code, &mut cur_words, &basis, nu, nw, max_wt, isa_level)
}

#[inline(always)]
fn confined_gray_enum_inner(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
) -> PruneDecision {
    let total_steps = 1usize << nu;
    let mut cur_wt: usize = 0;
    for w in 0..nw {
        cur_wt += cur_words[w].count_ones() as usize;
    }

    // Exact Gray enumeration (`step = 0` FIRST per `Cond W19-R1b (iii)`!).
    for step in 0..total_steps {
        if step > 0 {
            let bit = step.trailing_zeros() as usize;
            let bvec = &basis[bit];
            let mut new_wt = 0usize;
            for w in 0..nw {
                cur_words[w] ^= bvec[w];
                new_wt += cur_words[w].count_ones() as usize;
            }
            cur_wt = new_wt;
        }
        if cur_wt > 0 && cur_wt <= max_wt && code.stab_basis.is_nontrivial_words(cur_words) {
            let mut sup = Vec::with_capacity(cur_wt);
            for w in 0..nw {
                let mut m = cur_words[w];
                let base = w << 6;
                while m != 0 {
                    sup.push(base + (m.trailing_zeros() as usize));
                    m &= m - 1;
                }
            }
            return PruneDecision::Witness(crate::state::Witness {
                weight: sup.len(),
                support: sup,
            });
        }
    }

    PruneDecision::Prune(PruneReason::Fractional)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[cold]
#[inline(never)]
unsafe fn confined_gray_enum_avx512(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
) -> PruneDecision {
    confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
#[cold]
#[inline(never)]
unsafe fn confined_gray_enum_avx2(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
) -> PruneDecision {
    confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt,bmi1,bmi2")]
#[cold]
#[inline(never)]
unsafe fn confined_gray_enum_bmi2(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
) -> PruneDecision {
    confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[cold]
#[inline(never)]
unsafe fn confined_gray_enum_popcnt(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
) -> PruneDecision {
    confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt)
}

#[cold]
#[inline(never)]
fn confined_gray_enum_dispatch(
    code: &CsrCode,
    cur_words: &mut [u64],
    basis: &[Vec<u64>],
    nu: usize,
    nw: usize,
    max_wt: usize,
    isa_level: IsaLevel,
) -> PruneDecision {
    #[cfg(target_arch = "x86_64")]
    {
        match isa_level {
            IsaLevel::Avx512Vpopcntdq => unsafe {
                confined_gray_enum_avx512(code, cur_words, basis, nu, nw, max_wt)
            },
            IsaLevel::Avx2 => unsafe {
                confined_gray_enum_avx2(code, cur_words, basis, nu, nw, max_wt)
            },
            IsaLevel::PopcntBmi2 => unsafe {
                confined_gray_enum_bmi2(code, cur_words, basis, nu, nw, max_wt)
            },
            IsaLevel::Popcnt => unsafe {
                confined_gray_enum_popcnt(code, cur_words, basis, nu, nw, max_wt)
            },
            IsaLevel::Scalar => confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        confined_gray_enum_inner(code, cur_words, basis, nu, nw, max_wt)
    }
}
