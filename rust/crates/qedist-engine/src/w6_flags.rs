//! Wave 6 parallel multi-proposal tournament toggle flags (`W6-A .. W6-G` + `P_best_w6`).
//!
//! All 7 tournament candidates share ONE single monomorphized `W6Protocol` (`ENABLE_W6 = true`),
//! keeping binary size L1i-hot and guaranteeing identical code alignment across all contenders
//! (`docs/proposals/hardware_architecture_w6.md §2.2`). `P0`, `W4`, and `W5c` have
//! `ENABLE_W6 = false` and dead-code-eliminate every Wave 6 branch at compile time!

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6Flags {
    /// `W6-A`: `S12a` balanced `SCALE=256` water-filling + 1..2-hop parity-cut dual + global `RC-0` + top-`b`.
    pub s12a_waterfill: bool,
    /// `W6-B`: `S12b` `K`-hop (`K=5`) residual-slack BFS augmenting-chain parity-cut dual + `RC-0` + top-`b`.
    pub s12b_chains: bool,
    /// `W6-C`: legacy `S13` slot (retired after 0/154 audit `#183`; kept false by default).
    pub s13_xor: bool,
    /// `W6-D`: `S14-LA` Top-4 deduplicated dual-lookahead check selection + shallow failed-literal probing (`max_row >= 8`).
    pub s14_probe: bool,
    /// `W6-E`: `LeafFast` budget-adaptive `MIS` leaf gate (`budget >= 4`), `Col1Map` 8B shrink,
    /// `A3-3::post_bound` `max_d1 = 32`, `min_stab_slack` fast-skip, branchless `sparse_hr_*` gather.
    pub leaf_fast: bool,
    /// `W6-F`: Sound thread-local L2 pure-syndrome nogood cache (`A4`, strict `Cond A4-1..4`) + `A3-4`.
    pub a4_nogood: bool,
    /// `W6-G`: `A9a` disjoint `C_P`-quotient mod-2 cuts (`A9a-Polish`) + adaptive `A1b`/`A8` hybrid +
    /// `A5a-HighDeg` + `A1a-DegOrder`.
    pub a9_a1b_hybrid: bool,
    /// Archetype-Adaptive `P_best_w6` (`#262`–`#266`): auto-enable `S12b + A9a-Polish` strictly on
    /// `code.a9_active || code.max_row >= 12` (`LS-*` LP codes), zero throughput tax on `w <= 10`!
    pub adaptive_s12: bool,
    /// Wave 7 `W7-B1` (`S12-D4`, `#299` / `Cond D4-1..6`): pure-bitboard 3-plane quarter-integer
    /// `K=5`-hop dual warm-started from `D=2` on `!a9_active && max_row <= 10` (`gap <= 1, b >= 5`).
    pub w7_d4_warm: bool,
    /// Wave 7 `W7-B1` ablation (`S12-D4` fresh from zero for `w=10` comparison).
    pub w7_d4_fresh: bool,
    /// Wave 7 `W7-B2` (`S4a-Persist`, `#299` / `Cond S4p-1..5`): trail-block dead sites inside
    /// currently unsatisfied checks `A_r \ u_alive` on tight dual nodes.
    pub w7_s4_persist: bool,
    /// Wave 8 `W8-B1`/`W8-C1` (`#330`/`#331`): Turbo `S12-D4` v2 (`ov_cnt` buckets, `dead_tight`,
    /// fused 1-hop BFS, 3-tier budget-adaptive `gap`).
    pub w8_turbo_d4: bool,
    /// Wave 8 `W8-B2` (`Cond D4-6b`): Tier-3 `budget >= 16 -> gap <= 3` escalation in `S12-D4`.
    pub w8_d4_hi_gap3: bool,
    /// Wave 8 `W8-A1` (`A1a-ClusterOrder`, `#336`): greedy reciprocal check-contraction + `S2`
    /// tie-breaking inside equal-degree orbit tiers (`!s6b_applied && orbits > 24`).
    pub w8_cluster_order: bool,
    /// Wave 9 `W9-A1` (`A8-Frontier`, `#372`, `Cond W9-A1-1..6`): `a8_root_active`-gated `s2_rank`
    /// option tie-break + `A8-Ball` Tier-1 repair sort + shallow `front_q` check/option priority.
    pub w9_a8_frontier: bool,
    /// Wave 9 `W9-A1a` ablation: `a8_root_active`-gated `s2_rank` option tie-break only.
    pub w9_a8_rank_only: bool,
    /// Wave 9 `W9-A2` (`A11-Span`, `#372`, `Cond W9-A2-1..8c`): zero-trail incremental 2-gen
    /// stabilizer coset pruning & blocking strictly gated on `max_orig_stab_wt <= 6 && cutoff >= 20`.
    pub w9_a11_2g: bool,
    /// Wave 9 `W9-A2` deep-`W` ablation: extends `A11-Span` with `sat0`-chain BFS (`z_len <= 24`).
    pub w9_a11_chain: bool,
    /// Wave 9 `W9-EA-COMP` (`#374`, `Cond W9-EA-1..7c`): unlimited-`|u_alive|` (`<= 512`) L1d
    /// XOR-accumulator even-check unit-kill fixpoint + `deg=2` equivalence-component collapse + fused `S4a/S7a`.
    pub w9_ea_comp: bool,
    /// Wave 9 `W9-B1` (`S18-Fast`, `#377`, `Cond S18-1..8`): zero-`ca` F2 inconsistency pruner on
    /// `65 <= |u_alive| <= 256` at `gap4 <= 3`.
    pub w9_s18_fast: bool,
    /// Wave 9 `W9-B2` (`S18-Cut`, `#377`, `Cond S18-1..8`): iterative `TightKer-Cut` F2 blossom /
    /// parity-cut separation + load-aware nullspace sparsification (`max_rounds = 6`).
    pub w9_s18_cut: bool,
    /// Wave 9 `W9-B2` ablation (`S18-Lite`): lightweight `TightKer-Cut` (`max_rounds = 3`).
    pub w9_s18_lite: bool,
    /// Wave 10 `W10-B` (`S20-F0`, `Cond S20-1..8d`): RREF back-substitution forced-0 blocking +
    /// `'prep_loop` restart on consistent `S18-Fast` (`1 <= |u_alive| <= 255`).
    pub w10_s20_f0: bool,
    /// Wave 10 `W10-B` (`S20-F1`, `Cond S20-4/8a`): RREF forced-1 selection via `'prep_loop` `ForceSelect`.
    pub w10_s20_f1: bool,
    /// Wave 10 `W10-B` (`S20-Gray`, `Cond S20-4/8c`): low-nullity (`r <= 8`) exact affine Gray-code
    /// pruner + forced-0/forced-1 tightening.
    pub w10_s20_gray: bool,
    /// Wave 11 `W11-B1` (`S23-D4`, `Cond S23-1..8c`): Top-8 `S1a + D2 + S12-D4` strong branching +
    /// failed-literal `'prep_loop` cascade.
    pub w11_s23: bool,
    /// Wave 11 `W11-B1` Tier-A (`S23-S18`, `Cond S23-8b`): shallow `wt <= 3 && budget >= 14`
    /// `S18+S20` strong-branching probe tier.
    pub w11_s23_s18: bool,
    /// Wave 11 `W11-B2` (`S24`, `Cond S24-1..6c`): Sibling-Tail Dual Cut + `Tight-B_2-First`
    /// option ordering.
    pub w11_s24: bool,
    /// Wave 11 `W11-A1` (`HomologyKer` `A12.1–A12.3` + `A12.0` Tail-Root Cutoff, `Cond W11-A1-1..7c`).
    pub w11_a1_hom: bool,
    /// Wave 11 `W11-A2` (`A11-v2` / `S2-MultiSpan` depth-3 `delta <= +2` bridge chains + `w <= 8`
    /// non-empty `w_min <= 6` gate, `Cond W11-A2-1..7c`).
    pub w11_a2_span: bool,
    /// Wave 12 `W11.5-S23-TURBO` (`S23_b10_K4`, `#494`): budget-tiered `S23-D4+` (`b >= 10`,
    /// `K=4` at `b=10..11`, `K=8` at `b>=12`, `zero_ca` at `g4 <= 3`, `dead_len > 0` early break,
    /// `d4_gap <= 15`, wide-gap skip, skip `A11-v2` depth-3 inside `S23` probes).
    pub w12_s23_turbo: bool,
    /// Wave 12 `W12-B1` (`S29` `ZeroProbe-B2`, `Cond S29-1..8e`): `x_q = 0` failed-literal forcing
    /// on top `K_0 = 12` `B_2` sites + `5 ns` zero-probe `Top-b` instant-force (`b >= 12, d4_gap <= 8`).
    pub w12_s29_zero: bool,
    /// Wave 12 `W12-B2` (`S30` `Tight-1R`, `Cond S30-1..5`): 1-round read-only `S18-Cut` probe
    /// escalation at `b >= 12 && 1 <= g4 <= 4` (zero writeback to caller `state.d4_scratch`/`u_alive`).
    pub w12_s30_1r: bool,
    /// Wave 13 `W13-A1` Tier-1 (`A13.0` transpose kill/forced-1 at `need == 4` + `A13.1b/c` `HCut0`
    /// `B_2`-annihilated lazy `cp_i` + `Wide-HomologyKer` `|u_alive| <= 512`, `Cond W13-A1-1..9h`).
    pub w13_a1_hcut0: bool,
    /// Wave 13 `W13-A1` Tier-2 (`A13.2` contractible `Filtered-HomDisj` at `1 <= k <= 32 && k_0 == k
    /// && all r_i == 0 && budget >= 6`, Round-0 zero-Gauss fast-cut + `2R` read-only `S18`, `Cond W13-A1-7/9f/9g`).
    pub w13_a1_homdisj: bool,
    /// Wave 13 `W13-S18-512` cold `S18Scratch512` (`PW = 8`, `b2_cap = 512`, `u16` indices `Cond W13-A1-9h`)
    /// lifting `|B_2| > 255` overflow (`994-142-40` `mB2 = 306`, `bb_*` `mU = 296`).
    pub w13_s18_512: bool,
    /// Wave 14 `W14-B1` (`S40a` `Subtree-UAlive-Lock` + `S40b` bounded `'prep_loop` `S18` re-arm
    /// `max_s18_runs = 3`, `Cond S40-1..7h`): permanently trail-block `F \ u_alive` outside `A1b` depth.
    pub w14_s40: bool,
    /// Wave 14 `W14-B1` (`S40c`, `Cond S40-4/7e/7f/7g`): stack-local `cur_free: [u64; NW]` round-end
    /// tightening inside `run_s18_cut_const` (both real nodes and `PROBE_1R`).
    pub w14_s40c: bool,
    /// Wave 14 `W14-B2` (`S42` lean, `Cond S42-1..5b`): `2R / gap <= 6` read-only `S18+S40c` probe
    /// escalation inside `S23`/`S29`.
    pub w14_s42_lean: bool,
    /// Wave 14 `W14-B2` (`S42` full, `Cond S42-1..5b`): `3R / gap <= 8` read-only `S18+S40c` probe
    /// escalation inside `S23`/`S29`.
    pub w14_s42_full: bool,
    /// Wave 14 `W14-CPU-1b` (`Cond W14-CPU-1b`): skip `!d4_valid && !used_bitboard_d2` outside `tier_a`
    /// at all `cur_b >= 10` in `s14.rs` (eliminates Cluster-6 `nm_p83` wasted `run_s23` tax).
    pub w14_s23_skip_nod2: bool,
    /// Wave 15 `W14.3-S40-FAST` (`Cond W14.3-1..3`): leaf-gated `S40a` restart
    /// (`had_unit || (budget >= 10 && blocked_cnt >= 8)`), `max_s18_runs = if b >= 10 { 2 } else { 1 }`,
    /// and `S40a` before `S20` in `w6.rs`.
    pub w15_s40_fast: bool,
    /// Wave 15 `W15-B1` (`S46` Disjunctive Conjunction, `Cond S46-1..7f`): zero-extra-probe bitboard
    /// `(U_all, F1_all)` conjunction across complete `S23` checks.
    pub w15_s46: bool,
    /// Wave 15 `W15-B2` (`S47b` `B_2` Binary Conjunction, `Cond S46-1..7f`): `(x_q = 1) v (x_q = 0)`
    /// binary conjunction on top `K_b = 8` `B_2` sites reusing `S23` cache.
    pub w15_s47b: bool,
    /// Wave 15 `W15-B3` (`S50` Multi-Tier `S42` Escalation, `Cond S50-1`): `3R/g8@b>=12`, `4R/g10@b>=14`,
    /// `5R/g12@b>=16` with `zero_ca + W11-A1` only (zero Gray8 in `S29`).
    pub w15_s50: bool,
    /// Wave 16 `W16-S46-UNSTARVE` (`Cond W16-S46-1..3`): commit `have_conj` before returning on
    /// `dead_len > 0` and reset `sb_ran = false` once (`s46_restarts == 0 -> 1`) so `S29/S46/S47b`
    /// run on the post-dead-literal settled state.
    pub w16_s46_unstarve: bool,
    /// Wave 16 `W16-S53a` (`ExpGap-S23`, `Cond W16-S53a-1..3`): `POW_150[g4]` check scoring in `S23`
    /// (preserving `best_surv` for `#497` `A8-Frontier` guard).
    pub w16_s53a_expgap: bool,
    /// Wave 16 `W16-S47b-FAST` (`#640`/`#645`): gate uncached `S47b` `x_q = 1` probes on `u0_useful`
    /// (`((fm_without_q & !u_0) != 0 || f1_0 != 0)`) while keeping ~5 ns `S23` cache hits always.
    pub w16_s47b_fast: bool,
    /// Wave 17 `W17-A1` (`Thm A16.5-Fast`, `Cond W17-A1-1..8k`): zero-`m`-bit deferred-`ca_c`
    /// `PW = 4` SplitMix64 Zobrist `S18-Cokernel-MITM` (`s = 0..2`) strictly after `W13-A1`/`zCA512`.
    pub w17_coker_mitm: bool,
    /// Wave 17 `Thm A16.5-Deficit` (`P_1..P_4` nested deficit cascade inside `w17_coker.rs`).
    pub w17_defcasc: bool,
    /// Wave 17 `W17-A1` (`Thm A16.2` `S20-BZ-Coset`, `s_max = 1`): lazy disjoint info-set coset LB
    /// (`9 <= nu <= 36`) in both `S20` (`run_s18_fast*`) and `w17_coker.rs`.
    pub w17_bz_coset: bool,
    /// Wave 17 `W17-S53a-GATE` (`#675`/`#678`): restrict `w16_s53a_expgap` to `code.max_row == 8`
    /// (unifies `w=6/8/10` champion while preserving 100% W16 parity when `false`).
    pub w17_s53a_w8_only: bool,
    /// Wave 17.1 `W17.1-S68` (`#695`/`#707`/`#710`): raise ONLY linear `s = 1` verify cap in
    /// `w17_coker.rs` to `256` (keeping quadratic `s = 2` at `(128, 64, 32)`).
    pub w17_1_s68_s1cap: bool,
    /// Wave 17.1 `W17.1-S69` (`#707`/`#710`): lift `max_s18_gap` (`12/16/24 -> 24..32` on `w <= 10`)
    /// so `S18` pulls wide-gap nodes into the `DefCasc + S23/S29` kill zone.
    pub w17_1_s69_widegap: bool,
    /// Wave 17.1 `W17.1-S70` (`#707`/`#710`, `Cond S70-1..3`): wide-gap cheap `D2`-only `ExpGap`
    /// lookahead (`probe_dual_prune` ONLY, zero `S18`/`D4`/`S20`) when `S23` did not run & `b >= 6`.
    pub w17_1_s70_d2look: bool,
    /// Wave 18 `W18-CPU-4` + `W18-A3` (`Cond W18-CPU-4a` / `Cond W18-R2-1`): full-rank `[u64; 4]`
    /// `dual_k <= 256` + `GL_k(F_2)` shortening in `W13-A1` (`false` keeps `<= 32` 100% W16/W17 parity).
    pub w18_dual_k256: bool,
    /// Wave 18 `S76` (`M3_D2Conj` + `B3_S76_DefMRV`, `Cond S76-1..3`): cheap `D2/S1a` `F0/F1`
    /// disjunctive conjunction + MRV/gap tie-breaking in `s14.rs`/`w6.rs`.
    pub w18_s76_d2conj: bool,
    /// Wave 18 `W18-A1` (`Thm A17.1`, `Cond W18-A1-1..4`): shortened-basis spatial-split exact
    /// `Kernel-MITM` for `9 <= nu <= 16` in `w17_coker.rs` + `S20`.
    pub w18_a1_kermitm: bool,
    /// Wave 18 `W18-A2` (`Thm A17.2`, `Cond W18-A2-1..6`): lazily-boxed `PW512 = 8` wide-gap
    /// `12 <= gap4 <= 23` `P_1`-only `+3*delta` lift + 1-re-entry `S18-Cut` continuation.
    pub w18_a2_wide512: bool,
    /// Wave 18 `W18-R1` (`Cond W18-R1-1..5`): check-first Transverse-BFS + Zero-Node Orbit Cascade +
    /// `< 32 KiB` L1d CSR `M_1/M_2` settled-prefix Cayley-SBP.
    pub w18_r1_sbp: bool,
    /// Wave 18 `W18-R2` (`Cond W18-R2-2`): `C3a_ProjBZ` forbidden-tier subspace projection.
    pub w18_r2_projbz: bool,
    /// Wave 18 `W18-R3` (`#741`/`#754`/`#756`): zero-metadata 4-Archetype Adaptive Controller
    /// (`Arch-1/2/3` `w = 8..10` vs `Arch-4` `w <= 6` Giant BB).
    pub w18_adaptive: bool,
    /// Wave 18.2 `W18.2-S76-Fast` (`#804`/`#807`/`#808`/`#810`): `K = 6` `DefMRV`, `d2_conj_here <= 8`
    /// with early `dead_len > 0` break at `gap4 > 8`, and `NoRest1`/`NoRearm` (`prep_restart` >= 4, `s18_rearm` >= 8).
    pub w18_2_s76_fast: bool,
    /// Wave 18.2 `W18.2-CPU-3` (`#804`/`#808`/`#810`): lean `w17_coker` (`gap4 <= 7` `&[1, 4]` on `w >= 7`,
    /// `gap4 <= 11` on `w <= 6`, `PW512` strictly `gap4 <= 3`, `reentry = false`).
    pub w18_2_lean_coker: bool,
    /// Wave 18.2 `W18.2-MidGap` (`#807`/`#810`): `max_s18_gap = 20` (`w = 8`), `16` (`w >= 9`), `32` (`w <= 6`);
    /// when `false` with `w18_2_s76_fast`, uses lean `16` (`w >= 7`) / `32` (`w <= 6`).
    pub w18_2_mid_gap: bool,
    /// Wave 19 `W19-CPU-1..4` (`#829`/`#834`/`#849`): dead `S18Scratch512.null_ca` removal +
    /// triangular `PW512` elim, deferred `null_ca` materialization (`CAP = 48`), zero-heap lazy
    /// `run_w13_a1_wide256`, and `final_elim_only` `gap4 <= 4` on `dual_k > 32`.
    pub w19_cpu_opt: bool,
    /// Wave 19 `W19-S76-Fast2` (`#835`/`#839`/`#849`): `S76-BB` cached-first monotonic cutoff +
    /// `FastPrbEv(1p, 16att, gap <= 4)` + probe no-packing strictly in `run_s70_d2_lookahead_inner`.
    pub w19_s76_fast2: bool,
    /// Wave 19 `W19-A2` (`#835`/`#839`/`#849`): gate Layer-3 `Filtered-HomDisj` in `W13-A1`
    /// (`run_w13_a1_inner` & `run_w13_a1_wide256`) strictly on `k_dual <= 32`.
    pub w19_homdisj_k32: bool,
    /// Wave 19 `W19-R1` + `Theorem W19-A1` + `W19-CPU-R1` + `Theorem W19-R1.2` (`#838`/`#840`/`#842`):
    /// universal `B <= 2` (`w >= 8`) & `R = 1` single-anchor-orbit diagonal `Transverse-BFS` (`Q_WIN = 64`),
    /// `wt == 1` `c_0` ascending-site pin, `wt <= 3 && d == minavail` `r1_fq` tie-break, and
    /// `Confined-Kernel Exact Root Collapse` (`nu <= 18`).
    pub w19_r1_b2: bool,
    /// Wave 19 `W19-R2` (`Theorem A18.1`, `#840`/`#842`/`#845`): lazy zero-Gauss diagonalized-RREF
    /// probe cut transfer inside `S76` (`W19R2Scratch` in boxed `S46ProbeCache`).
    pub w19_r2_transfer: bool,
    /// Wave 19 `W19-R3` (`Protocol S80`, `#840`/`#843`/`#846`): `g4_r2`-radar-guided sparse-`D2`
    /// `PROBE_1R` sniper (`cur_b >= 12` / `>= 14` on `n <= 512`) + Top-4 `B_2` binary conjunction.
    pub w19_r3_s80: bool,
    /// Wave 19 `W19-CPU-3` (`#829`/`#834`/`#849`): gate `w17_coker` strictly on
    /// `code.max_row <= 6 || code.n > 512`.
    pub w19_coker_n512: bool,
    /// Wave 19.1 `W19.1-Gap6` (`#884`): raise `FastPrbEv` `init_gap` from `4 -> 6` on `code.n > 512`.
    pub w191_prb_gap6: bool,
    /// Wave 20 `W20-CPU-1/1d/1e/2/4b/5` (`100%` bit-exact): `Batch-4` Wavefront + 1-cycle `vpxorq zmm`/
    /// `vpternlogq` on BOTH `PW = 4` and `PW = 8`, `NW >= 24` `hr_u16` threshold, counting-sorted flat
    /// bucket buffer + `cand_p_clean`, Step 5/6 zero-rescan, and `p0.rs` `split_tick & 31` + burst steal.
    pub w20_cpu_opt: bool,
    /// Wave 20 `W20-S81` (`S81-WF`, `Cond W20-S81-1..2`): `17` load-aware pivot sub-buckets (all `w <= 10`) +
    /// `MAX_CUTS = 12`, `max_rounds = 10`, Step-6 `delta = 1` fractional water-filling (`code.max_row >= 7`).
    pub w20_s81_wf: bool,
    /// Wave 20 `W20-A1 + W20-S87` (`Cond W20-A1a..f`, `Cond W20-S87-1..9`, `Cond W20-Astra-CPM1..9`):
    /// post-A8 zero-metadata quotient parity tables (`num_orbits <= 64`, `row_basis`-verified, `covers_all_n`),
    /// `4 ns` `O(M)` saturating DP + `S87-Lock`/`S87-TopB` (node & `S76` probes), + `#[cold]` `Astra-CPM`
    /// fiber shortening in `S20` (`17 <= nu <= 34`) & `Confined-Kernel` (`19 <= nu <= 34`).
    pub w20_s87_parity: bool,
    /// Wave 20 `W20-A2` (`Cond W20-A2a..d`): Two-Tier `S6b` + `W18-R1` pair-closure orbit ordering at odd/even `W`.
    pub w20_a2_s6b: bool,
    /// Wave 20 `W20-A3` (`Cond W20-A3-1..5`): stateless `~12 ns` tight-node F2 parity hyperplane on `!code.parity.even`.
    pub w20_a3_parrow: bool,
    /// Wave 20 `W20-S85` (`S85-Det3`, `Cond W20-S85-MT`): frontier-task-local `wdeg: Vec<u16>` check selection.
    pub w20_s85_wdeg: bool,
    /// Wave 20 `W20-S86` (`S86-2Stage`, `Cond W20-S86-1..2`): surgical `3R S81-WF` + `S46` Conjunction strong branching.
    pub w20_s86_2stage: bool,
    /// Wave 20 `W20-C1c + W20-C1f` (`#924`): `decompose.rs` `max_stripe_ker <= 12` on `whole_roots == 2 && max_row >= 8`
    /// + `p0.rs` `deg_max_mask` `pre_bound` (`3*b` vs `4*b` on `996/994/972`).
    pub w20_c1_opt: bool,
    /// Wave 20 `Astra-B15` / `Thm W20-A4.1` (`#924`): `a11.rs` `w <= 6` 3-plaquette weight-`10..12` sums.
    pub w20_a11_tri: bool,
    /// Wave 21 `W21-CPU-0a/b/c/d` + `W21-CPU-2` + `W21-CPU-3` (`NUMA96`) + `W21-A4a` (`nullity == 0`):
    /// fixes `max_row >= 7` `S81a` gate on `w <= 6`, `96c–128c` NUMA scaling, and Type-I zero-parity `S87`.
    pub w21_clean_cpu: bool,
    /// Wave 21 `W21-CPU-1` (`Cond W21-CPU-IncB2-1..15`): 3-state in-place lossless incremental `B_2`
    /// pivot & reduced-row reuse across `S81-WF`'s 10 rounds + `final_elim_only`.
    pub w21_inc_b2: bool,
    /// Wave 21 `W21-S81-R8`: `max_rounds = 8` and `rem_rounds.min(5)` stall-abort cap on `w >= 7`.
    pub w21_s81_r8: bool,
    /// Wave 22 `W22-L1-Hybrid` (`Cond W22-SOL-1..11`, `Cond W22-ASTRA-6..7`): extends L1d-hot
    /// `hr_fixed` hybrid + 2-phase `G2-First` `even_attempt_fixed` to `DW >= 24` and `DW in {12, 16}`
    /// (`slot <= 10`, `m * dw * 8 > 22 KiB`).
    pub w22_l1_hybrid: bool,
    /// Wave 22 `W22-S92` (`Tie_All`, `Cond W22-S92-1..7`): `2*(deg - 2*u) + (4 - load)` tie-break
    /// in `p0.rs` `repair_check` (all depths) and `s14.rs` `S76` `u128` candidate keys.
    pub w22_s92_tie: bool,
    /// Wave 22 `W22-A1b` + `W22-C2` (`SymSchur`, `Cond W22-A1-1..2`, `Cond W22-C2-1..8`):
    /// hard-last `B == 2`/single-anchor-orbit BFS + pure-`H_X` GF(2) RREF symmetric orbit Schur
    /// cascade (`W22-C2a/b` + `OrbOrder` + `WindowClean` + `RootC0`) strictly inside `a8.rs`.
    pub w22_a8_sym: bool,
    /// Wave 22B `W22B-CPU-1..3` (`#39` `[pre-audit-pass]`, `100.0000%` bit-exact):
    /// `S18` Step-0b `pack_valid` skip (`W22B-CPU-1`), Step-2c `any_ge1` fast-skip + `site_lv[1025]`
    /// `hr_fixed` OR-tree (`W22B-CPU-2`), and Step-5 `tw_buf` copy + Step-6 `alive: u16` (`W22B-CPU-3`).
    pub w22b_cpu: bool,
    /// Wave 23-CPU-v2 (`w23-cpu-v2`, `100.0000%` bit-exact over `w22b-cpu` & `p_best_w22`):
    /// L1d `hr_fixed` `S12-D4` BFS (`W23-CPU-3`), compile-time `even_bound_d2` `DW>=24` gate,
    /// outlined 5-tier `emit_reduced_row_slow`, compact `PW in {1,2,4}` Step-2 + `S3-C` Step-3,
    /// Step-5 register fast-reject, and `DW=16` two-hop sparse scan!
    pub w23_cpu: bool,
    /// Wave 24A "3-Cliff Smash" (`#115/#116/#117`, `100.0000%` unconditionally sound):
    /// - `w24a_c1_gap`: `even_bound_d2` high-budget `init_gap_limit` cap (`0` = legacy `P0..w23-cpu-v2` exact!).
    /// - `w24a_c1_att`: `even_bound_d2` high-budget `max_attempts` cap (`0` = legacy exact).
    /// - `w24a_c2_bridge`: `even_bound_d2` `alive_count` bridge target `target - w24a_c2_bridge` (`0` = legacy exact).
    /// - `w24a_s18_gap`: `max_s18_gap` override for `w >= 7` (`0` = legacy exact; `24`, `32`, `40`).
    /// - `w24a_probe_d2`: lift `probe_dual_prune` `even_bound_d2` gap cap from `6/10` to `24` (`false` = legacy exact).
    pub w24a_c1_gap: u8,
    pub w24a_c1_att: u16,
    pub w24a_c2_bridge: u8,
    pub w24a_s18_gap: u8,
    pub w24a_probe_d2: bool,
    /// Wave 24B (`#123/#124/#131/#133/#134`, `wave24b_w25_routes.md`, `100%` pre-audited):
    /// - `w24b_s18_pace`: progressive wide-gap `S18` pace bailout (`g_0 > 16`, `Cond W24B-G1-1`, skip `S18-512`/`w17_coker` & `>16` export).
    /// - `w24b_s76_cliff`: cliff-bounded `S76` potential `w24b_psi(g2, cliff)` (`0` = legacy `POW_150`; `8` or `10`) + `G_export=16` shortlist guard (`Cond W24B-B1-1/2`).
    pub w24b_s18_pace: bool,
    pub w24b_s76_cliff: u8,
    /// Wave 25 `W25-CPU-Fast` (`#151/#155`, `w25_cpu_synthesis_neon.md §4`, `100.0000%` bit-exact):
    /// selective `DW=16` `hr_fixed8/10` queries in `even_bound_d2`, `S18` 64B `seen` bitmap +
    /// 3-popcnt Step-5, `s12_d4` full `hr_fixed8/10`, `probe_dual_prune` slot replay, `S18-512` /
    /// `zero_ca_512` cleanup, and `32–64c` `max_peels = 8` burst stealing (`false` = legacy exact).
    pub w25_cpu: bool,
    /// Wave 25 Algorithmic Routes (`#156`, `w25_alg_synthesis_carbon.md`, `w25-a`/`w25-b`/`w25-c`):
    /// - `w25_pace_v2`: run-1 wide `S18` veto, scale-aware `c1_gap` clamp, round-2 low-gain bailout (`#01`).
    /// - `w25_s76_v2`: `128 B` 2-band `W25_PSI_TABLE`, auto-detected 4-cycle `D_q` + `Reverse(min_site)`, 2-fold `Fast2` BB (`#02`).
    /// - `w25_lift4`: standalone 4-check `F_2^4` integer lift (`w25_lift4.rs`, `#04`).
    /// - `w25_strict_coset`: full-search `A8`-safe 2-row stabilizer strict-drop/saturation + depth-2 affine `W22-C2` (`#05`).
    /// - `w25_parent_d2_proj`: `~8 ns` certified parent-`D2` linear projection in `S76` (`#08 §4`).
    pub w25_pace_v2: bool,
    pub w25_s76_v2: bool,
    pub w25_lift4: bool,
    pub w25_strict_coset: bool,
    pub w25_parent_d2_proj: bool,
    /// Wave 25B Track A (`#180/#184`, `w25_general_cpu_synthesis_neon.md`):
    /// `G11-1/2` `A1b x Wdeg` zero-split deadlock fix + adaptive frontier expansion + `wdeg_dirty`
    /// scope isolation, `G06-1` 6-slot BB + sparse `S12-D4` 1-hop commit, `G10-1/2` `S23`/`S70`/`S76`
    /// reusable scratch & O(1) probe hint, `G09` `EaDsu`/`A8`/`p0`/`S1a` spine (`false` = legacy exact).
    pub w25b_cpu: bool,
    /// Wave 25B Round-2 Algorithmic Routes (`#187`, `w25b_alg_synthesis_carbon.md`, `w25b-g1/g2/g3`):
    /// - `w25b_a8_b2`: `G01a/b` `PureHx` `B = 1..3` + `OrbitA8Table` dead-`O_1` & forced-ones + `|Stab|>=2`.
    /// - `w25b_tri_sat`: `G03a` `A11-Tri` `2*ov == w` `HalfBank` saturation blocking (`w in 6..=12`, even).
    /// - `w25b_leaf_mitm`: `G04a` decoupled zero-alloc `solve_b4_b5_mitm` (`0`=legacy, `1`=B4 `d1<=6`, `2`=B4+B5).
    /// - `w25b_mono_psi`: `G04b` strictly-increasing cliff potential (`0`=legacy, `1`=Soft, `2`=Steep).
    /// - `w25b_family_cuts`: `G02a/c` `w=9..10` `W25DerivedHxPairs` + pure-stripe `L^h_r`, `G03b/c` `tight_degree3_cut` + `POW_S23_W6`.
    /// - `w25b_s18_ceil`: `G05a` lossless `SameAlive` `S18-Ceil` + `G05b` `B=2` post-round `QuotientCut`.
    pub w25b_a8_b2: bool,
    pub w25b_tri_sat: bool,
    pub w25b_leaf_mitm: u8,
    pub w25b_mono_psi: u8,
    pub w25b_family_cuts: bool,
    pub w25b_s18_ceil: bool,
    /// `W25-CPU-Deep-Final` (`#191/#206`, `w25_cpu_deep_final_blueprint.md`, `100.0000%` bit-exact):
    /// - `w25d_m4_zmm16`: Module `M4` Xeon AVX-512F 2-ZMM zero-gather `zmm16_hit_mask8` (`DW=16`).
    /// - `w25d_m5_exact9`: Module `M5b` exact-length `w=9..10` probes (`&hr_fixed10[..hr_len]`).
    /// - `w25d_m6_d4j`: Module `M6` `S12-D4` bounded `u64 seen` 48-record inner word journal + sparse Step-5.
    pub w25d_m4_zmm16: bool,
    pub w25d_m5_exact9: bool,
    pub w25d_m6_d4j: bool,
    /// Wave 26 Stage-1 Routes (`wave26_routes_carbon_astra.md` v2 + `out_w27h_wave26_verbatim_audit_ultra.md`):
    /// - `w26_r1_quotient`: `offer26 + short_pairs26` + regular BFS + post-Schur `b_norm` `QuotientCuts` (`PW=1/2/4` & `512`).
    /// - `w26_r2_s512_s40c`: `512`-col in-loop `S40c` + `O(1)` saturated-count `Top-b` skip + `try_s18_ceil_same_alive_512`.
    /// - `w26_r3a_s87_5bin`: `s87_eval_w26` `k+1` 5-bin pair-sum pruner & `b_v >= c_v` lock (`bins[k]` uncovered + `nonempty=false`).
    /// - `w26_r3b_free_par`: `null_src`-augmented `1_F` 0/1-defect parity inside `run_s18_cut_const` (local `exact`, `S20-F0/F1` guards).
    pub w26_r1_quotient: bool,
    pub w26_r2_s512_s40c: bool,
    pub w26_r3a_s87_5bin: bool,
    pub w26_r3b_free_par: bool,
    /// Addendum 18c (`W26-SymCanon`): startup basis-hidden symmetry canonicalization + clock-free `A2a`/`A2b`.
    pub w26_sym_canon: bool,
    /// Wave 27 Stage-1 Routes (`wave27_turnkey_impl_spec.md` v12, `#325/#330/#335/#345`):
    /// - `w27_p1_tjoin`: Copy-on-clobber `R2_PUB_BOX` + Step-3 `(b2, cur_free)` exact `r2_exact` +
    ///   zero-heap Schur-Projected Residual `T-Join` (`DialGraph16` parent + `S76` child `probe_transfer`)
    ///   + `O(1)` Rank-2 `F_2^2` hyperplane DP.
    /// - `w27_p1_wide`: Cold `512..=1023`-col `S20` RREF (`run_s18_fast_1024_cold`, `nw <= 88` incl. `bb_2880`).
    /// - `w27_p2a_s86_warm`: Parent-`D4` warm-start `S86` (`W27Seed::<48>`, zero-round pre-cut, odd+even depths, `gap <= 12`).
    /// - `w27_p2c_shortforest`: Child-conditioned `B_2` `ShortForest` (`ShortForestScratch`, `max(D2, ProjD4)` dual, `<= 8` probes/node).
    /// - `w27_p3d_midceil`: Mid-gap (`1..=16`) zero-room `SameAlive-Ceil` + corrected `coker_eligible` `min_tail_gap`.
    /// - `w27_p3e_bz`: Shard-deterministic `-t`-independent `r_z`-aware `Protocol A6` (`bz.rs` + `choose_bz_order` + `bz_shard_units`).
    /// - `w27_lift4`: `W27-S` generalized `w <= 10, n/m <= 5632` `WideIndex` 4-check `F_2^4` lift + `+4` quarter-unit even-parity `eff_budget` + exact-cardinality DP.
    pub w27_p1_tjoin: bool,
    pub w27_p1_wide: bool,
    pub w27_p2a_s86_warm: bool,
    pub w27_p2c_shortforest: bool,
    pub w27_p3d_midceil: bool,
    pub w27_p3e_bz: bool,
    pub w27_lift4: bool,
    /// Wave 28 First-Principles Excluded-Tree Routes (`wave28_routes_carbon_astra_max.md`, `#558/#561/#562/#564`):
    /// - `w28_sym_fast`: `W28-SymFast` zero-drift `PreparedStripeIso` rank pre-filter + lazy canonical memo.
    /// - `w28_unclamp_m180`: drops `code.m > 180` / `code.m < 180` clamp on `w24a_s18_gap` (`#551/#620`).
    /// - `w28_unclamp_w9`: drops `code.max_row >= 9` `w25_pace_v2` `g=16` clamp (`#621`, opt-in `+w9g24`).
    /// - `w28_r1_pp1`: Route 1 (`W28-1` 2-Hop Fixed-Point `Q12` `O(w)` PDHG `LP_PP1` + Exact `Top-b`).
    /// - `w28_r1_rc_block`: Route 1 exact reduced-cost site blocking (`PP1-Fixpoint`, default on in `w28-r1`).
    /// - `w28_r2a_branch`: Route 2A (`W28-2a` Wide-Gap Characteristic-Root & Cumulative-Sibling Repaired-`D2` Chooser).
    /// - `w28_r2b_replay`: Route 2B (`W28-4` Eq.(1) `probe_split` Sibling/Ancestor Dual Replay + `S24` `w>=7`).
    /// - `w28_r3a_col2`: Route 3A (`W28-3` Duplicate-Free `BiCheck-Col2-MITM` `budget=4..9`).
    /// - `w28_r3b_coset`: Route 3B (`W28-5c` `w=7..10` Floor-Half Composite Stabilizer Bank in DFS + `S76` probes).
    pub w28_sym_fast: bool,
    pub w28_unclamp_m180: bool,
    pub w28_unclamp_w9: bool,
    pub w28_r1_pp1: bool,
    pub w28_r1_rc_block: bool,
    pub w28_r2a_branch: bool,
    pub w28_r2b_replay: bool,
    pub w28_r3a_col2: bool,
    pub w28_r3b_coset: bool,
    /// Wave 29 Route 1 (`#627/#655`, Astra Max `#87`): Exact 2-hop Sparse Markowitz LU + BFRT
    /// Bounded Dual Simplex `LP_PP1` + `Q20` integer `Top-b`/`RCblk` + `S76` `maxY` & warm child probe.
    pub w29_r1_pp1: bool,
    pub w29_r1_rc_block: bool,
    /// Wave 29 Stage-2 opt-in fast `A3` `W28-3` schedule (`#692`, Astra Max `#90`, default `false`):
    /// skips pre-D2 `W28` at `budget >= 6` and trims post-D2 `q_cap` to `256/512/768/1024`.
    pub w29_fast_a3: bool,
    /// Wave 29 Stage-2 opt-in pacing (`#705/#706/#708`, Astra Max `#91`, default `false`):
    /// restores `m < 180 -> g_eff = 16` in `S18` and paces `+pd2` to `n > 512` `(14, 16, 14, 16)`
    /// (falling back to baseline gap-4 on `n <= 512`).
    pub w29_stage2_pace: bool,
    /// Wave 29 Stage-2 opt-in `LP_PP1` locality & child-pivot knobs (`#706/#708`, default `false`):
    /// - `w29_r1_hop1` (`+hop1`): 1 even-check hop (`for hop in 0..1`) instead of 2 (`~5×` smaller `k_B`).
    /// - `w29_r1_zero_child_pivots` (`+zchild`): zero-pivot `screen_child` only in `S76` child probes.
    /// - `w29_r1_min_b10` (`+minb10`): fire `check_pp1_simplex` only on `cur_b >= 10` (skip leaf zone).
    pub w29_r1_hop1: bool,
    pub w29_r1_zero_child_pivots: bool,
    pub w29_r1_min_b10: bool,
    /// - `w29_r1_w7_only` (`+w7`): gate `w29_r1_pp1` strictly on `code.max_row >= 7` (`#709`,
    ///   100.000% `w25d-final` bit-exactness on `w <= 6` BB codes!).
    pub w29_r1_w7_only: bool,
    /// Wave 29 `#92` opt-in knobs (`#719/#720`, all default `false`):
    /// - `w29_pp1_tight_d4` (`+pp1d4`): fire `LP_PP1` on `state.d4_valid && d4_gap in 1..=8`.
    /// - `w29_child_piv_pace` (`+cpiv`): pace child pivots `<=6 -> 64, 7..=12 -> 16, >12 -> 0`.
    /// - `w29_pre_d2_screen` (`+prepp1`): run `~150 ns` `screen_report` BEFORE child `D2` in `s14.rs`.
    pub w29_pp1_tight_d4: bool,
    pub w29_child_piv_pace: bool,
    pub w29_pre_d2_screen: bool,
    /// Wave 29 Stage-1 Win A (`#801/#802`, default `false`): widen `w28_replay` cut cap from
    /// `64` to `128` (`[u64; 2]` `odd_mask`, `W28_RING_CAP = 16`, unlocking `d = 4` replay on `cap = 16..31`).
    pub w29_replay_128: bool,
    /// Wave 29 Stage-1 `#807/#809` (`+s24m`, default `false`): modernized `S24` sibling-tail dual
    /// (`blocked_siblings >= 3 && p_b >= 12` widened `D4`/`S18` + `S24-RC0` sibling harvesting & `live_rem` skip).
    pub w29_s24_modern: bool,
    /// Addendum 18g Priority (a) (`#845/#850`, `+ulp`, default `false`): upper-tree depth-gated
    /// `LP_PP1` (`wt in 1..=10, budget >= 16, wt + budget >= 28/34, sw >= 4`, stateless cold below `wdeg_min_depth`).
    pub w29_upper_lp: bool,
    /// Addendum 18g Priority (b) (`#845/#850`, `+usb`, default `false`, implies `+ulp`): upper-tree
    /// Continuous-Q20 LP Strong Branching (`wt <= 8`, `K_SB = 12/8`, `child_piv = 48/20`, `2R` unclamped `PROBE_1R` `S18`).
    pub w29_upper_sb: bool,
    /// Astra Max `#99` (`#845`, `+s76ff`, default `false`): `0.00 us/N` `S76OrderHints` fail-first
    /// option ordering + `Tight-B_2-First` on `w >= 7` (preserving `W19-R1`/`A8`/`A1b`/`w28_r2a`).
    pub w29_s76_failfirst: bool,
    /// Astra Max `#99` Batch 2 (`#845` §2.1, `+s18inh`, default `false`): `S33/S71a`-immune
    /// `ParentD4Slot` inheritance into `S24` sibling tail (`Top-b` closure + option-only `RC-0`
    /// + bounded `<= 4` `R2` singleton activation, `nw <= 32`, `0` new `<const NW>`).
    pub w29_s18_inherit: bool,
    /// Astra Max `#101` (`+a3pm`, default `false`): Addendum 18g Route 4 Tight-Pack MITM closer
    /// (`pack_len > left => Prune`, `pack_len == left` Split-Pack `col_syn_hash` MITM at `budget = 4..9`).
    pub w29_a3_pack_mitm: bool,
    /// Astra Max `#102` (`+r4hp`, default `false`): Exact `208 B` `F_2^4` Hyperplane × Cardinality ×
    /// Load-4 Deficit DP + arbitrary-rank `PackedBasis` `0 = 1` audit in parent `S18` & child `W19-R2`.
    pub w29_rank4_hyperplane: bool,
    /// Addendum 18g `#948` Lever #1 (`+a5hd`, default `false`): allow `b2_ker_cap = 16` in `decompose.rs`
    /// strictly when `whole_roots == 2 && (avg_deg_v2 - avg_deg_v1) >= 0.5` (unlocks `deg=5` anchor on `420-28-32`).
    pub w29_a5_highdeg: bool,
    /// Addendum 18g `#948` Lever #2 (`+s18fp`, default `false`): unblock `max_s18_runs` up to `4` strictly when
    /// `block_trail.len() >= s18_last_blk_len + 16`, enable `w26_r2_s512_s40c`, and widen `S18-512` overflow handoff to `<= 14`.
    pub w29_s18_fixpoint: bool,
    /// Addendum 18g `#948` Lever #3 (`+s24p`, default `false`): paced `S24` + `S24-RC0` sibling harvesting
    /// gated on `budget >= 10` and `(blocked_siblings == 3 || live_rem == 2)` on `w >= 7`.
    pub w29_s24_paced: bool,
    /// Astra Max `#107 v2` (`+p84`, default `false`): unclamped `POW_150_84` (`0..=84`) in `S76` & `S23`
    /// (`100.000%` bit-exact on `W <= 25` Guardrail-20).
    pub w29_pow150_84: bool,
    /// Addendum 18g `#958` (`+upd2`, default `false`): upper-tree full `D2 + even_bound_d2(gap=84)`
    /// probe in `S76`/`S70` for `wt in 2..=(W+1)/4` (`W >= 26` on `w=7..8`, `>= 28` on `w<=6`, `>= 24` on `w>=9`),
    /// bypassing `2*sw <= b`, `S76` `!d4 && !d2` skip, and `48` `POW_150` clamp (`0%` tax on `W <= 23` Guardrail-20).
    pub w29_upper_pd2: bool,
    /// Addendum 18g `#108` (`+mlp`, default `false`): tight-band mid-tree `#106c` `LP_PP1`
    /// (`wt >= wdeg_min_depth`, `budget >= 11`, `wt + budget >= 28`, `!d4_valid`, `d2_gap in 1..=8`,
    /// `96` cold pivots, `DeferredMask` `u_br` narrowing with `mutate_g2 = false`; `0%` on `W <= 25`).
    pub w29_mid_lp: bool,
    /// Addendum 18g `#108` (`+pd2p`, default `false`): `probe_d2_mode = 3` paced `C1/C2` for `w <= 6`
    /// `S23` probes (`wt >= wdeg_min_depth`, `budget >= 11`, `wt + budget >= 28`; `0%` on `w >= 7` & `W <= 25`).
    pub w29_probe_d2_paced: bool,
    /// Addendum 18g `#109` (`+c2b6`, default `false`): strict 1-hop-only `c2_bridge = 6` bridge tail
    /// in `even_bound_d2` for `w = 7..=10, b >= 14, W >= 26` (`w24a_cfg.3` bit 5; `0` extra `s11b_2hop`
    /// probes, `0%` on `W <= 25` Guardrail-20, 100% node-stateless).
    pub w29_c2_bridge6: bool,
    /// Addendum 18g `#109` (`+ck512`, default `false`): post-`S18-512` & `gap4 in 1..=11` vectorized
    /// `w17_coker` cascade (`levels = &[1, 2, 3, 4]`, `MAX_COLS_512`) on `w = 7..=10, n > 512, W >= 26`
    /// (`eff < raw` private stack `[0u64; 48]` trial-plane isolation; `0%` on `W <= 25`, 100% node-stateless).
    pub w29_coker_512: bool,
    /// Addendum 18g `#110` (`+s11b4`, default `false`): exact monotone two-phase `S11b` 2-hop
    /// continuation (`gap in 3..=4`, `wide_rows_left = 16`, `w24a_cfg.3` bit 4) at `b >= 14, W >= 26`
    /// (`baseline_prunes => s11b4_prunes`; `0%` on `W <= 25` Guardrail-20, 100% node-stateless).
    pub w29_s11b_gap4: bool,
    /// Addendum 18g `#1029` (`+s11b6`, default `false`): widened monotone two-phase `S11b` 2-hop
    /// continuation (`gap in 3..=6`, `wide_rows_left = 24`, fail-fast stall guard `wide_no_prog >= 8`
    /// at `cur_gap >= 5`, `w24a_cfg.3` bit 6) at `b >= 14, W >= 24` (`0%` on `W <= 23` Guardrail-20,
    /// 100% node-stateless).
    pub w29_s11b_gap6: bool,
    /// Addendum 18g `#110` (`+mpd2`, default `false`): peak-cliff `wt = 7..10` `S76` `probe_d2_mode = 4`
    /// (`1` pass, `16` att, `c1_gap = 14`, `c2_bridge = 6` at `g in 9..=14`) on `w = 7..=10, b >= 14, W >= 26, d4_gap <= 24`
    /// (`0%` on `W <= 25` Guardrail-20, 100% node-stateless).
    pub w29_mid_pd2: bool,
    /// Addendum 18g `#1001/#1004` (`+s512c`, default `false`): decoupled `S18-512` `S40c` with
    /// `max_r_512 = 3` (instead of `4`) and `0` rerun cap bump.
    pub w29_s512_s40c_3r: bool,
    /// Addendum 18g `#1001/#1002/#1004` (`+s18fp3`, default `false`): decoupled paced `S18` rerun
    /// (`max_s18_runs 2 -> 3` strictly at `budget >= 12 && block_trail.len() >= s18_last_blk_len + 48`,
    /// `overflow_gap_cap = 12` on `s18_cut_runs >= 2`; zero `budget = 4..9` leaf-rerun leak!).
    pub w29_s18_fixpoint3: bool,
    /// Addendum 18g `#1060/#1061` (`+s18fpl`, default `false`): lean `3`-run `S18` fixpoint
    /// (`budget >= 12` -> `3` runs, `budget >= 8` -> `2` runs, `block_trail.len() >= s18_last_blk_len + 24`,
    /// Run #3 paced to `max_s18_gap <= 10` on `w >= 7`, `max_rounds = 4`, `overflow_gap_cap = 8`, `max_r_512 = 2`).
    pub w29_s18_fixpoint_lean: bool,
    /// Addendum 18g `#1001/#1007` (`+s24t`, default `false`): trimmed `S24` + `probe_d2_mode = 2`
    /// (`w >= 7`: `b >= 14 && live_rem == 2 && blocked_siblings >= 3`, at most `1` call/frame).
    pub w29_s24_trimmed: bool,
    /// Addendum 18g `#1033/#1038` (`+s18ep`, default `false`): `S18-LiveCutPrune` lazy trial packing
    /// inside `S18-256` & `S18-512` Step 3 (`gap4 <= 16`, `nw <= 48`, `0` mutation of `sc.b0..2` on
    /// surviving rounds, `100%` monotone `N_new <= N_old`, `100%` node-stateless).
    pub w29_s18_early_prune: bool,
    /// Addendum 18g `#118` (`+sb2`, default `false`): upper-tree 2-ply `D2(mode=1)` check selector,
    /// dead-site blocker, and adjusted-union-slack option hint publisher (`wt + budget >= 26`, `b >= 19`).
    pub w29_upper_sb2: bool,
    /// Addendum 18g `#118` (`+d4p`, default `false`): stateless `probe_only = true` `S12-D4` + `S87`
    /// 5-bin pre-screen before `S18-Cut` at `d2_gap in (max_d4_gap + 1)..=6` (`wt + budget >= 26`, `b >= 12`).
    pub w29_d4_prescreen: bool,
    /// Addendum 18g `#1111` (`+s18hb`, default `false`): scale-invariant high-budget `S18` fixpoint
    /// (`wt + budget >= 24 && budget >= 12`: `w <= 6` allows `runs < 3` with `+24` newly blocked;
    /// `w >= 7` allows `*budget > 2 * (*wt)` `runs < 4` with `+16` newly blocked, full `max_s18_gap = 16`,
    /// and `S18-512` cap `overflow_gap_cap = 10, max_r_512 = 3` on `runs >= 3`).
    pub w29_s18_high_budget: bool,
    /// Addendum 18h `Wave LP-1A` (`+w6wf`, default `false`): unlock `W20-S81b` (`17-bkt`, `MAX_CUTS=12`,
    /// `max_rounds=8`, 5-tier `s18_wf_delta1` water-filling) on `code.max_row <= 6` (`pk_b3`, `bb_*_w6`).
    pub w29_s81_wf_w6: bool,
    /// Addendum 18h `Wave LP-1A` (`+lps18`, default `false`): strictly on `code.max_row >= 9`, lift
    /// `S18-Cut` `max_rounds 8 -> 12` (`eff_rem = rem.min(8)`) & `S18-512` `overflow_gap_cap = 16, max_r_512 = 4`.
    pub w29_lp_s18_deep: bool,
    /// Addendum 18h `Wave LP-1A` (`+ulplp`, default `false`): lower `+ulp+usb` `min_total` gate `28 -> 24`
    /// strictly on `code.max_row >= 9` (`0.00%` touch on `w <= 8`).
    pub w29_upper_lp_w24: bool,
    /// Wave 29 PP-Track #1 (`+ppmoat`, default `false`): zero-trust auto-detected disjoint-family
    /// sequential residual moat packing (`Grid::EvenWorkingCapacity`, up to 15 pairs) + exact `Lock-0`
    /// trail blocking at Hooks A (`D2`), B (`S12-D4`), and C (post-`S18-Cut`).
    pub w29_pp_moat: bool,
    /// Ablation modifier (`+ppnolock`, implies `w29_pp_moat`): disable `Lock-0` trail blocking/restarts
    /// (pure prune-only A/B).
    pub w29_pp_moat_nolock: bool,
    /// Ablation modifier (`+ppd4`, implies `w29_pp_moat`): skip Hook A (`D2`) and run on `D4` Hooks B+C only.
    pub w29_pp_moat_d4only: bool,
    /// Ablation modifier (`+ppfib`, implies `w29_pp_moat`): add 9-counter exact `FibD4` on Hooks B+C.
    pub w29_pp_moat_fib: bool,
    /// Wave 29 BB-Track #1 (`+bbc`, default `false`): Regular-Block full-`V_2` canonicalizer
    /// (`RegularBlockCanon` + `bbc_bfs` preserving `anchor_site = M`), `S18` `1792`-row fast path,
    /// `bb_2016` `DENSE_W = 32` cap (`m <= 1024`), and zero-trust `2`-orbit `A5a` fallback.
    pub w29_bb_canon: bool,
    /// Wave 29 BB-Track #2 (`+bbc2`, default `false`): Startup-certified `Z-a5-anchor` coset
    /// saturation (`BB-AnchorCoset.1`) + exact `32`-group `S87 x W27` fiber-intersection quotient (`BB-Quotient32.1`).
    pub w29_bb_quot_coset: bool,
    /// Wave 29 LP-Track #1B (`+lpprice`, default `false`): 64-row signed-price inherited certificate
    /// (`LpPriceState`, `Q = 2^20`) with `O(deg)` trail sync, `12`-edge repair, & RC literal blocking.
    pub w29_lp_price: bool,
    /// Wave 29 LP-Track #1B (`+lpschur`, implies `w29_lp_price`): 8-row 2-flip residual Schur GF(2) pruner.
    pub w29_lp_schur: bool,
    /// Wave 29 LP-Track #1B (`+lpbr`, implies `w29_lp_price`): certified disjoint-child price branching.
    pub w29_lp_branch: bool,
    /// Wave 29 LP-Track #1B (`+lpseed6`, implies `w29_lp_price`): lift upper seed depth to `wt <= 6` (`budget >= 12`).
    pub w29_lp_seed6: bool,
    /// Wave 29 LP-Track #2 (`+lpcomp`, implies `w29_lp_price`): `LpPriceCompose` 2-pass residual
    /// water-fill over all live odd checks + full-precision RC-0/mandatory-1 + local `S18-Cut` D4 seed.
    pub w29_lp_compose: bool,
    /// Wave 29 LP-Track #3 (`+lpck`, default `false`): 100.000% bit-exact full-stack acceleration
    /// of `w17_coker.rs` (`L1` zero-cost deficit skip + `L2` eager `M=U^{-1}L` & coker bitplane +
    /// `L3` `x0` check + `L4` pre-masked vectorized MITM + `L5` cached `ProjWork`).
    pub w29_lp_coker_fast: bool,
    /// Wave 29 LP-Track #1B-lean (`+lpbrw6`, default `false`): zero-tax `w <= 6, wt <= 12` disjoint-child
    /// LP branching (does NOT imply `w29_lp_price`/`w29_lp_compose`/`w29_lp_schur`; `0 B` & `0%` tax on `w >= 8`!).
    pub w29_lp_branch_w6: bool,
    /// Wave 29 LP-Track #4 (`+lpbrwide`, default `false`): zero-tax `A8`-safe lean LP disjoint-child
    /// branching extended to `w <= 10` (`wt <= 12`, stack top-3 shortlist, `u128` wide signal gate).
    pub w29_lp_branch_wide: bool,
    /// Wave 29 LP-Track #4 (`+lpd4zmm`, default `false`): `0.000%`-drift zero-STLF 2-ZMM AVX-512F `S12-D4` (`DW in {12, 16}`).
    pub w29_d4_zmm12: bool,
    /// Wave 29 LP-Track #5 (`+lpbrres`, default `false`): zero-mutation unpriced-check (`NO_SLOT`)
    /// residual dual lift + suffix empty-odd certification inside `LpPriceState::score_disjoint_children_opts`.
    pub w29_lp_branch_res: bool,
    /// Wave 29 LP-Track #5 (`+lpupd2`, default `false`): `A8`-safe `w = 9..=10` extension of upper-tree
    /// `D2+even_bound_d2(gap=84)` probe (`w_tot >= 24, b >= 17, 5*wt <= w_tot + 1`; full-lifetime `A8` frontier guard).
    pub w29_upper_pd2_w10: bool,
    /// Wave 29 LP-Track #5 (`+lpckk2`, default `false`): `0.000%`-drift register-resident `Ordered-Commit K=2`
    /// Gauss inside `w17_coker::run_single_coker_level` (`AVX2/YMM` for `W=4`, `AVX-512F/ZMM` for `W=8`).
    pub w29_lp_coker_k2: bool,
    /// Wave 29 PP-Track #2 (`+pp2radar`, implies `w29_pp_moat`): Hook A wide-gap `Moat-Radar`
    /// precision wake-up of clean `S18-Cut` (`max_rounds 12/16`, guarded pace/extrapolation overrides).
    pub w29_pp2_radar: bool,
    /// Wave 29 PP-Track #2 (`+pp2s87`, implies `w29_pp_moat`): zero-trust post-moat `S87`
    /// (`5-bin`/`9-bin`) parity-quotient pruner + exact group-floor joint `Lock-0` at Hooks A/B/C & child probes.
    pub w29_pp2_s87: bool,
    /// Wave 29 PP-Track #2 (`+pp2branch`, implies `w29_pp_moat`): bounded fresh-child `PP-MultiMoat(D2)`
    /// probe (`<= 24` probes/node, `6` pairs) inside `S76` (`s14.rs`) + dead-literal harvest + `u_br` narrowing.
    pub w29_pp2_branch: bool,
    /// Wave 29 BB-Track #4 (`+bbcpu`, default `false`): 100% bit-exact wide AVX-512/AVX2 `s18_wf_delta1`
    /// (`N = 24..48` ZMM, `N = 12..24` YMM) + `3 KiB` L1d `SITE_LV_CAP = 3073` + `6`-slot Step-2c OR-tree (`NW = 24..48`).
    pub w29_bb_wide_s18: bool,
    /// Wave 29 BB-Track #4 (`+bbs18`, default `false`): early-run (`s18_cut_runs < 2`) `S18-512` overflow
    /// escalation (`gap4 in 11..=16`, `max_r_512 = 4`) gated on `config.cutoff >= 28 && code.max_row <= 8`.
    pub w29_bb_s18_deep: bool,
    /// Wave 29 BB-Track #3 (`+bbc3`, default `false`): `u64` coupled `K <= 64` fiber-quotient deficit,
    /// Dial-bucket `T-Join`, & singleton-fiber locks (`BB-FibQuot64.1`) + diagonal coset zero-sink moat (`BB-CosetMoat.1`).
    pub w29_bb_fib64_moat: bool,
    /// Wave 29 BB-Track #5 (`+bbbr`, default `false`): `FibQuot64` child-probe pre/post-`D2` pruning,
    /// `child_g2`/`eff_d2_gap` tightening, & multi-site-safe `u_br` locking in `S76` and `S23/S29/S47b`.
    pub w29_bb_branch: bool,
    /// Wave 29 BB-Track #5 (`+bbck`, default `false`): `100.000%` outcome- & plane-identical `~3 ns/row`
    /// zero-Gauss `w17_coker` pre-filter (`Theorem BB-CokerShort.1`).
    pub w29_bb_coker_fast: bool,
    /// Wave 29 BB-Track #6 (`+bbschur`, default `false`): certified `48`-row `FibQuot64 + Pure-Half`
    /// site-level `B_2` Schur bank (`O(sw)` `by_check` RHS, `BB-FibSchur.1`) for `W27`, `W19-R2`, & `S18`.
    pub w29_bb_fib_schur: bool,
    /// Wave 29 BB-Track #6 (`+bbs76fb`, default `false`): upgrade non-`S23` `w <= 6` lookahead fallback
    /// from `S70` to full `S76` (`DefMRV`, `d2_conj`, `S80`, `+s76ff`, `W19-R2`) while keeping `S23` intact.
    pub w29_bb_s76_fallback: bool,
    /// Wave 29 BB-Track #6 (`+bbs76full`, default `false`): full `S76` takeover on `max_row <= 6 && n >= 1024`
    /// (`run_s23 = false`, `use_s76 = true`, `gap_floor = 12`).
    pub w29_bb_s76_full: bool,
    /// Wave 29 BB-Track #7 (`+bba3d2`, default `false`): certified `D2 + Pure-D4` dual-slack-guided
    /// `BiCheck-Col2-MITM` (`a3.rs`) + `O(n)` `ZeroPairs` (`n > 2048` `sw == 0` fix) + pure-`D4` preservation.
    pub w29_bb_a3_d2: bool,
    /// Wave 29 PP-Track #3 (`+s18c24`, default `false`): all-3-family `MAX_CUTS_WIDE = 24` when
    /// `init_gap4 <= 24` (or `<= 28` under `pp_deep`) + `u64` `alive` mask fix.
    pub w29_s18_cuts24: bool,
    /// Wave 29 PP-Track #3 (`+pppace`, default `false`): structural `w in 8..=10, deg <= 4, !c4`
    /// monotone gain-aware `pp_stop_rounds` replacing blind `W24B-G1` & `S18-512` `init_gap4 > 16` ban.
    pub w29_pp_smart_pace: bool,
    /// Wave 29 PP-Track #3 (`+s18fast`, default `false`): `0.000%`-drift all-family S18 CPU accelerators
    /// (`pp_ze8_exact`, PW4 ZMM ZeroEmit + hoisted `occupied`/`e` + `Ordered-Commit K=2` ILP, `sharpen_allowed`).
    pub w29_s18_fast_cpu: bool,
    /// Wave 29 PP-Track #3 (`+ppw28`, default `false`): optional `+pppace` arm widening `max_s18_gap` `24 -> 28`.
    pub w29_pp_wide28: bool,
    /// Wave 29 BB-Track #8 (`+bbvec`, default `false`): `0.000%`-drift Giant-BB `NW = 24..48` `materialize_null_ca`
    /// vectorization + `NW = 40` emitter + `W in {12, 24, 32, 40, 48}` fused Step-5 AVX-512 + `PW=3` `cand_p3`.
    pub w29_bb_s18_vec: bool,
    /// Wave 29 BB-Track #9 (`+bb620a8`, default `false`): Cross-family `c0_nbrs` `bfs_q` fix
    /// (`W19-A1` + `W22-C2` + `W19-R1`) + full-horizon `q_max = n - 1 - r_k` `TransverseRootTable`
    /// canonicality (`num_orbits <= 2 && max_stab_size == 1 && |G| * n <= 262_144`, `u16` cursor).
    pub w29_bb_full_trans_a8: bool,
    /// Wave 29 BB-Track #9 (`+pw2k2`, default `false`): `0.000%`-drift closure-free `Ordered-Commit K=2`
    /// dual-row ILP reducer inside `step3_pw2_lazy_ymm_body!` (`PW = 2` AVX2 & AVX-512).
    pub w29_s18_pw2_k2: bool,
    /// Wave 29 PP-Track #4 (`+s18zca2`, default `false`): `0.000%`-drift `Ordered-Commit K=2` +
    /// dynamic `lim = (k + 63) >> 6` scalar final-word tail + order-free marked scan in `zero_ca_inconsistent_pw4`.
    pub w29_pp4_zca2: bool,
    /// Wave 29 PP-Track #4 (`+s18fdeg`, default `false`): `0.000%`-drift branchless `vc_fixed4/5`
    /// scatter + paired 2-row AVX-512 `VPOPCNTDQ` Step-2c (`PW=4` & `PW=8`).
    pub w29_pp4_fdeg: bool,
    /// Wave 29 PP-Track #4 (`+s18emit`, default `false`): `0.000%`-drift dual-accumulator 4-pivot
    /// `VPTERNLOGQ` replay in `emit_reduced_row_slow_avx512` & `emit_reduced_row_512_avx512` (`NW in {8, 12, 16}`).
    pub w29_pp4_emit: bool,
    /// Wave 29 PP-Track #4 (`+s18dscat`, default `false`): standalone opt-in append-order `B_2`
    /// monotonic delta-scatter (`S18DeltaCache`, `100%` sound & `W25-INT-09` deterministic).
    pub w29_pp4_dscat: bool,
    /// Wave 29 PP-Track #4 (`+s18d8`, default `false`): standalone opt-in terminal `D8-HalfMix`
    /// (`L_8 = L_4 + L_2`, `max_load <= 6`, `0..=4` `res_gap4`, `100%` sound & `W25-INT-09` deterministic).
    pub w29_pp4_d8: bool,
    /// Wave 29 BB-Track #10 (`+w6wfpace`, default `false`): `w <= 6` gain-aware `w6_wf_stop_rounds`
    /// pacing + `S18` rerun `max_s18_gap = 16` & `max_rounds = 8/4` (`0%` touch on `w >= 7`).
    pub w29_w6_wf_pace: bool,
    /// Wave 29 BB-Track #10 (`+d2zmm`, default `false`): `0.000%`-drift zero-`kmov*`/zero-STLF AVX-512F
    /// `DW in {12, 16}` `even_bound_d2` + lazy `G2-First` `t_ge1` materialization.
    pub w29_d2_dw12_g2first: bool,
    /// Wave 29 BB-Track #11 (`+bb11cpu`, default `false`): `0.000%`-drift AVX-512F+`VPOPCNTDQ`
    /// `PW in {2, 3}` Step-2c Pass-1, ZMM/YMM zero-clear Pass-2, and zero-`kmov*` `DW in {12, 16}` D2 packing.
    pub w29_bb11_cpu_pack: bool,
    /// Wave 29 PP-Track #5 (`+ppb2av`, default `false`): pure zero-extra-call orthogonal `B_2`-avoiding
    /// `D2` check ordering + 1-hop repair tie-break on existing `S40a` restarts (`code.max_row >= 7`).
    pub w29_pp5_b2av: bool,
    /// Wave 29 PP-Track #5 (`+pportho`, implies `+ppb2av`, default `false`): lean `S40a` restart
    /// unclamp on `code.max_row >= 7` (`runs < 3, b >= 8, blocked >= 24, gap <= 24, mr = 8, ov_gap = 10, max_r_512 = 2, s40c512 = true`).
    pub w29_pp5_ortho: bool,
    /// Wave 29 PP-Track #5 (`+ppstall`, implies `+pportho`, default `false`): standalone tight-stall
    /// orthogonal restart (`<= 1`/node at `res_gap4 <= 4 && |B_2| >= 180 && b >= 8`).
    pub w29_pp5_stall: bool,
    /// Wave 29 PP-Track #5 (`+s18cpu5`, default `false`): `0.000%`-drift AVX-512F+`VPOPCNTDQ` hoisted
    /// `S18-512` cut-scoring loop (`NW in {8, 12, 16}`) + 4-row unrolled ZMM/YMM `clean_cand_rows_512`.
    pub w29_pp5_s18cpu: bool,
    /// Wave 29 BB-Track #12 (`+bb620sb`, default `false`): anchored `(4, 8)`-regular girth-6 BB
    /// `A8`-shifted paired upper `LP_PP1 + SB` (`wt in 4..=6, budget >= 20, W >= 28`).
    pub w29_bb_upper_sb: bool,
    /// Wave 29 BB-Track #12 (`+bbpd2p`, default `false`): anchored `(4, 8)`-regular girth-6 BB
    /// paced mid-tree `mode = 5` `D2 + even_bound_d2` (`wt >= 7, budget >= 14, W >= 28`).
    pub w29_bb_pd2_paced: bool,
    /// Wave 29 BB-Track #12 (`+bbs18g24`, default `false`): anchored `(4, 8)`-regular girth-6 BB
    /// first-run `S18-WF` `g_eff >= 20` & `MAX_CUTS_WIDE = 24` (`init_gap4 <= 24`).
    pub w29_bb_s18_g24: bool,
    /// Wave 29 BB-Track #13 (`+bb13cpu`, default `false`): `0.000%`-drift wide `NW = 24/32/48`
    /// dual-accumulator `VPTERNLOGQ` emission + zero-`kmov*` `zmm_nonzero_avx2` + hoisted-plane
    /// zero-`memset` `step5_sharpen_cuts_avx512_bb13` (`W in {8, 12, 16, 24, 32, 40, 48}`).
    pub w29_bb13_cpu: bool,
    /// Wave 29 BB-Track #14 (`+bbd4zmm`, default `false`): `0.000%`-drift `0-kmov*` unified
    /// `DW in {12, 16, 24, 32, 40, 48}` AVX-512F `S12-D4` (`mod d4z` + `fresh`/`warm`/`counts`).
    pub w29_bb_d4_wide_zmm: bool,
    /// Wave 29 LP-Track #6 (`+lps18g20`, default `false`): LP-only (`is_lp_w10_4cyc`) first-attempt
    /// `S18-Cut` `g_eff >= 20` + per-call 24-cut bank (`budget >= 15, wt+budget >= 24`).
    pub w29_lp_s18_g20: bool,
    /// Wave 29 LP-Track #6 (`+lpck512`, default `false`): LP-only (`is_lp_w10_4cyc`) lean-mode
    /// `cols in 256..=511` `w17_coker` widening (`levels = [1, 4], gap4 <= 7`).
    pub w29_lp_coker_512: bool,
    /// Wave 29 LP-Track #6 (`+lps76w10`, default `false`): LP-only (`is_lp_w10_4cyc`) `S76`
    /// `w25_short_rows` (`s70_repair_delta` 4-cycle scoring + `d2_conj` early-abort).
    pub w29_lp_s76_w10: bool,
    /// Wave 29 PP-Track #6 (`+s18tr512`, default `false`): `0.000%`-drift Triangular-Trace `S18-512`
    /// `PW=8` reducer (`32 KiB` `piv_p_only` + immediate odd-cut back-sub + lazy dirty-flag materializer).
    pub w29_pp6_tr512: bool,
    /// Wave 29 PP-Track #6 (`+pw4k4`, default `false`): `0.000%`-drift Deferred-RHS `K=4` AVX-512 /
    /// `K=2` AVX2 `s18_pw4_lazy!` with dynamic `pw4_used_words`.
    pub w29_pp6_pw4k4: bool,
    /// Wave 29 PP-Track #6 (`+pppd2`, default `false`): PP-only (`is_girth6_pp_code`) paced `S76`
    /// `D2` gap tuple `(22, 16, 22, 16, u8::MAX)`.
    pub w29_pp6_pd2: bool,
    /// Addendum 18o Fable 5.2 (`+g6rc`): forced-partner additive RC lock (pre/post-`S18`, default `false`).
    pub w30_g6rc: bool,
    /// Addendum 18o Fable 5.2 (`+g6sc`, implies `+g6rc`): certified `rc_plus` child bound in `S76` (ordering only, default `false`).
    pub w30_g6sc: bool,
    /// Addendum 18o Fable 5.2 (`+s18peel`): sparse `P0/P1/P2` 2-core peeling before dense `S18` elimination (default `false`).
    /// Wave 30 `W30-S18-PEEL` (`+s18peel`): in-loop `S18` peel + `overflow_gap_cap = 16`.
    pub w30_s18_peel: bool,
    /// Wave 4 `CODE-W4-3` (`+w4n2ortho`): unclamped orthogonal `B_2`-avoiding `S18` fixpoint (`cap=10`,
    /// `fast_gate=false`, `min_rb=4`, `cuts24`, `s512_s40c`, `max_rounds=12`, `max_s18_gap=24` on `w >= 7`).
    pub w4_n2_fixortho: bool,
    /// Wave 4 `CODE-W4-3` (`+w4n2`): full Stage-A breakthrough (`+w4n2ortho` + `!w18_2_lean_coker` +
    /// `w18_a2_reentry` + `!w21_s81_r8` + `!w25_pace_v2` + `!w24b_s18_pace` + `w29_pp_deep_call` +
    /// `w29_coker_512` + `max_rounds=16`, `max_s18_gap=32` on `w >= 7`).
    pub w4_n2_fixdeep: bool,
    /// Wave 5 `[CODE-W5-N1]` (`+w5n1hiw`): Scoped high-weight (`11 <= max_row <= 24`) D4 + S18 + W4N2
    /// route (disables legacy `adaptive_s12` hijack for `12..=24` and unlocks `S18-Cut`/`Wide88` up to
    /// `max_row <= 24`, keeping `max_row <= 10` 100% bit-exact invariant!).
    pub w5_n1_hiw: bool,
    // W31-BOUNDS
    /// Wave 31 (`--w31-cluster-s6b` / `+w31cs6b`, default `false`): post-ClusterOrder `S6b` suffix parity partition for `|Aut|=1`/high-orbit odd-cutoff codes.
    pub w31_cluster_s6b: bool,
    /// Wave 31 (`--w31-rc4c` / `+w31rc4c`, default `false`): 4-cycle overlap-aware partner cover generalizing `+g6rc`.
    pub w31_rc4c: bool,
    /// Wave 31 (`--w31-mitm68` / `+w31mitm68`, default `false`): `W31-B1` RC4-shifted balanced split-pack, dual-mode slack-1 & small-alive subset-sum MITM (`B = 4..8`).
    pub w31_mitm68: bool,
    /// Wave 31 (`--w31-d4-inherit` / `+w31d4inh`, default `false`): `W31-B3b` exact parent-`D4` inheritance & pre-`D2` child `Top-b` fast-prune / `S18` warm-start.
    pub w31_d4_inherit: bool,
    /// Wave 31 (`--w31-nogood` / `+w31nogood`, default `false`): `W31-B4` coset- & symmetry-safe bitboard-dominance syndrome nogood cache.
    pub w31_nogood: bool,
    /// Wave 31 (`--w31-blossom` / `+w31blossom`, default `false`): `W31-B3a` sequential dynamic degree-<=2 residual Edmonds Blossom odd-moat + `slack == 1` stabilizer-clique lock.
    pub w31_blossom: bool,
    /// Wave 31 (`--w31-deep-stab` / `+w31deepstab`, default `false`): `W31-B2` multi-tie `(1,1)`-crossing lex-stabilizer & cached `A1b` Schreier-Sims pruning.
    pub w31_deep_stab: bool,
    /// Wave 31b (`--w31-clean-tail` / `+w31ctail`, default `false`): `W31b-SmallKerTail` + `W31b-RootKer` certified cleanable/small-kernel tail & dead-root elimination.
    pub w31_clean_tail: bool,
    /// Wave 31b (`--w31-coset-dual` / `+w31cdual`, default `false`): `W31b-CosetDual` signed stabilizer-clique `D4` dual lifting (`+C_1+...+C_k - g`).
    pub w31_coset_dual: bool,
    /// Wave 31b (`--w31-coset-canon` / `+w31ccanon`, default `false`): `W31b-CosetCanon` joint `G x H_Z` saturated-stabilizer lex-canonicality.
    pub w31_coset_canon: bool,
    /// Wave 31b (`--w31-aff-tail` / `+w31afftail`, default `false`): `W31b-B2` universal complete-core affine-cokernel defect tail (`B = 5..12`, `g4 <= 8`).
    pub w31_aff_tail: bool,
    /// Wave 31b (`--w31-cap-cover` / `+w31capcover`, default `false`): `W31b-B3.2` stabilizer-capacitated `slack == 1/2` partner cover inside `W31-RC-4C`.
    pub w31_cap_cover: bool,
    /// Wave 31b (`--w31-rc-cascade` / `+w31rccasc`, default `false`): `W31b-B3.3` 2-ply forced-partner implication cascade inside `W31-RC-4C`.
    pub w31_rc_cascade: bool,
    /// Wave 31b (`--w31-affcore` / `+w31affcore`, default `false`): `W31b-B1.3` exact `1-Peel + 2-Contract` parity union-find `AffCore` root collapse (`wt <= 3`, all `max_row`).
    pub w31_affcore: bool,
    /// Wave 31b (`--w31-quot-bfs` / `+w31qbfs`, default `false`): `W31b-B4.2` column-verified divisor-quotient + 8-bank row-projected `SuffixBank` DP lower bound.
    pub w31_quot_bfs: bool,
    // W32-BOUNDS
    /// Wave 32 (`--w32-fast-rc` / `+w32fastrc`, default `false`): `W32-B1` ultra-sparse loaded-only & vulnerable-check RC fixpoint lock (`< 150 ns` warm).
    pub w32_fast_rc: bool,
    /// Wave 32 (`--w32-cut-bank` / `+w32bank`, default `false`): `W32-B2` explicit ancestor `row(H_X)` `CutBank` + `u32` bitmask child water-fill & 1-flip odd repair.
    pub w32_cut_bank: bool,
    /// Wave 32 (`--w32-bb-sectors` / `+w32bbsect`, default `false`): `W32-B3a` two-block parity/capacity `SectorProbe` (`surviving_left_caps: u64`).
    pub w32_bb_sectors: bool,
    /// Wave 32 (`--w32-fold-pairs` / `+w32qpair`, default `false`): `W32-B3b` column-verified divisor-quotient `(w_0, w_1)` `PairTable` (`[u64; 64]`).
    pub w32_fold_pairs: bool,
    /// Wave 32 (`--w32-eq-flow` / `+w32eqflow`, default `false`): `W32-B4a` monotone pure-`H_X` satisfied-pair `EqFlow` `D4` augmentation + zero-double-count unused-capacity prune.
    pub w32_eq_flow: bool,
    /// Wave 32 (`--w32-comp-sep` / `+w32compsep`, default `false`): `W32-B4b` full-Tanner connected-component decomposition & exact `Best2` signature-aware lower bound.
    pub w32_comp_sep: bool,
    // === W33-BOUNDS ===
    /// Wave 33 Pillar 1 (`--w33-mitm8` / `+w33mitm8`, default `false`): `W33-B1b` unconditional pre-branch `B = 4..=8` 3-plan MITM tail closure (`PackAndSlack` + `PrefixPairs` + `Col1Map`-only 2-site finish).
    pub w33_mitm8: bool,
    /// Wave 33 Pillar 1 (`--w33-mitm2` / `+w33mitm2`, default `false`): `W33-B1a` budget-free cokernel defect MITM (`B = 4..=40`, `1 <= g4 <= 7`, `|Z_0| <= 384`) + `Lock-0`.
    pub w33_mitm2: bool,
    /// Wave 33 Pillar 3 (`--w33-lex-orbit` / `+w33lexorb` / `+w33lexaut`, default `false`): `W33-B3` full-horizon `|G| <= 4096` 6-bit ordinal-bitplane multi-orbit lex-min canonicalizer (`depths 2..=5`).
    pub w33_lex_orb: bool,
    /// Wave 33 Pillar 3 (`--w33-lex-stab` / `+w33lexstab`, default `false`): `W33-B3` full-group joint `g(v ^ z)` saturated even-stabilizer canonicalizer.
    pub w33_lex_stab: bool,
    /// Wave 33 Pillar 2 (`--w33-bz-rref` / `+w33bzrref`, default `false`): `W33-B2` full-`A_elig` GF(2) RREF signed-class propagation + priced disjoint-basis BZ ISD (`nu <= 300`) + 5-bin quota-load exchange.
    pub w33_bz_rref: bool,
    /// Wave 33 Pillar 4A (`--w33-dag-nogood` / `+w33dagnogood`, default `false`): `W33-B4a` wide (`MAX_WORDS=48`) 4-way typed & slack-tagged coset-guarded DAG nogood cache.
    pub w33_dag_nogood: bool,
    /// Wave 33 Pillar 4B (`--w33-cclique` / `+w33cclique` / `+w33cgclique`, default `false`): `W33-B4b` signed conflict-clique, odd-cycle & ceiling site-rounded cuts w/ zero-trust dual verifier.
    pub w33_cclique: bool,
    // === W34-BOUNDS ===
    /// Wave 34 `W34-B1` (`--w34-primal-isd` / `+w34primal`, default `false`): clock-free deterministic pre-shard primal witness hunter (`bfs_piv` + 128-site window RREF + `QDistRnd` + 1-opt/2-opt/Tabu-2 `H_Z` descent).
    pub w34_primal_isd: bool,
    /// Wave 34 `W34-B2a` (`--w34-anc-d4` / `+w34ancd4`, default `false`): read-only `K=4` multi-ancestor `D4` `Top-B` + `RC-0` pre-`D2` pruner (zero `d4_scratch` poisoning).
    pub w34_anc_d4: bool,
    /// Wave 34 `W34-B2b` (`--w34-cut-replay` / `+w34cutreplay`, default `false`): `15 ns` single-mask disjoint `row(H_X)` cut-union replay pre-`S18`.
    pub w34_cut_replay: bool,
    /// Wave 34 `W34-B3a` (`--w34-rc-branch` / `+w34rcbranch`, default `false`): 100% stateless `gmt`-safe exponential-`rc4` check selector.
    pub w34_rc_branch: bool,
    /// Wave 34 `W34-B3b` (`--w34-d4pair` / `+w34d4pair`, default `false`): 100% stateless pure-`H_X` two-site `D4` failed-literal blocker (`r_q + r_p + 2*a_qp > gap4`).
    pub w34_d4pair: bool,
    /// Wave 34 `W34-B5a` (`--w34-fastrc2` / `+w34fastrc2`, default `false`): sparse `O(|active|)` `slack<=2` stabilizer capacity-cover fusion in `w32_bounds_fastrc`.
    pub w34_fastrc2: bool,
    /// Wave 34 `W34-B4b` (`--w34-lowk-cut` / `+w34lowk`, default `false`): priced disjoint dual-coset packing for low-`k` codes (`1 <= dual_k <= 18`).
    pub w34_lowk: bool,
    /// `w30j` `w30-auto` (`#1313` Priority 1): flags were resolved by the zero-metadata structural
    /// family router (`W30AutoFacts` on `H_X` + `cutoff` only; never `-t`/`--shard`).
    pub w30_auto: bool,
    /// `w30-auto` resolved class (`0` = Fallback/unresolved, `1` = `w <= 6`, `2` = full-4-cycle
    /// `w >= 9` LP-A, `3` = wide girth-6/partial-4-cycle). Part of `Debug` => part of checkpoint `BindKey`.
    pub w30_auto_class: u8,
    // === W31-KERNEL ===
    /// Wave 31 `W31-K1` (`--w31-v4-simd` / `+w31v4simd`): native `x86_64-v4` (`AVX-512F+VL+BW+DQ+VPOPCNTDQ`)
    /// YMM-EVEX `PW=4` K=4 reducer, fused `VPOPCNTDQ` `Top-b` & `Step-5`, and `vpermt2q+vptestmq` probes (default `false`).
    pub w31_v4_simd: bool,
    /// Wave 31 `W31-K2` (`--w31-sparse-rw` / `+w31sparserw`): compact `10 B/chunk` `RowWords` SoA +
    /// dirty-word-tracked sparse `S18` emission & masked fill/xor (default `false`, works on `v3` & `v4`).
    pub w31_sparse_rw: bool,
    /// Wave 31 `W31-K3` (`--w31-soa-align` / `+w31soaalign`): 64B-aligned SoA bitboards + idle-aware
    /// adaptive `split_mask` work-stealing cadence preserving exact `nodes(T)==nodes(1)` (default `false`).
    pub w31_soa_align: bool,
    /// Wave 31b `W31b-K1` (`--w31-s18-512v4` / `+w31s512v4`): `S18-512` single-ZMM `v4` `K=4` reducer,
    /// `pp_word8!`, `VPOPCNTDQ` `Top-b`, and ZMM `zero_ca_512` (default `false`).
    pub w31_s18_512v4: bool,
    /// Wave 31b `W31b-K1` (`--w31-s18-panel` / `+w31panel`): aligned 2-bit pair-pivot shortcut
    /// (`pair_xor[k]`) in `step3_pw4_lazy` & `elim_pw8_trace` + `pw2_k2` (accelerates `v3` & `v4`, default `false`).
    pub w31_s18_panel: bool,
    /// Wave 31b `W31b-K2` (`--w31-s18-step25` / `+w31step25`): register-resident `Step-5` AVX2/YMM-EVEX
    /// with `sharpen_allowed` + fixed-degree `Step-2` scatter (accelerates `v3` & `v4`, default `false`).
    pub w31_s18_step25: bool,
    /// Wave 31b `W31b-K3` (`--w31-v4-d2d4` / `+w31v4d2d4`): native `v4` `vpermt2q+vptestmq` & ZMM
    /// `D2`/`D4` load update across `even_bound_d2`, `probe_dual_prune_nw`, and `s12_d4` (default `false`).
    pub w31_v4_d2d4: bool,
    /// Wave 31b `W31b-K3` (`--w31-coker-v4` / `+w31cokerv4`): native `v4` `VPOPCNTDQ` + ZMM/YMM
    /// Gray sweep acceleration in `w17_coker` (default `false`).
    pub w31_coker_v4: bool,
    // === W32-KERNEL ===
    /// Wave 32 `W32-K1` (`--w32-asym-hom` / `+w32asymhom`): `0.000%`-drift 60 ns transposed Layer-2
    /// `run_w13_a1` + `'hom_classes` `32x->1x` `H_X` echelon cache + ZMM/2xYMM `zero_ca_512` (default `false`).
    pub w32_asym_hom: bool,
    /// Wave 32 `W32-K1` (`--w32-hcut-wide` / `+w32hcutw`): Limb-0 short-circuit wide `k_dual <= 256`
    /// `HCut0` (`run_w13_a1_wide256`) on PP giants `994/996/972` (default `false`).
    pub w32_hcut_wide: bool,
    /// Wave 32 `W32-K2` (`--w32-wide-d2` / `+w32wd2`): `0.000%`-drift outlined wide `DW = 24..48`
    /// `D2` + `w <= 8` `even_attempt` acceleration (`bb_2880_w6` + `pk_b3_1270`, default `false`).
    pub w32_wide_d2: bool,
    /// Wave 32 `W32-K3` (`--w32-cut-branch` / `+w32cutbr`): conflict-driven branching on `S18`
    /// `B_2`-free derived odd-RHS cut viable support `V(K*)` (`2..=6` sites, default `false`).
    pub w32_cut_branch: bool,
    // === W33-KERNEL ===
    /// Wave 33 `W33-K1` (`--w33-v4-d2d4` / `+w33v4d2d4`): width-adaptive `EVEX-256` (`NW<=16`, L0 turbo)
    /// / `ZMM-512` (`NW>16`) `D2`/`D4` bitboard updates, `Top-b`, & probes (`0.000%` drift, default `false`).
    pub w33_v4_d2d4: bool,
    /// Wave 33 `W33-K2` (`--w33-v4-s18full` / `+w33v4s18full`): width-adaptive `EVEX-256` / `ZMM-512`
    /// `S18` `Step-5`/`cpu18::Planes`, `Top-b`, `emit` `xor3`, `pw2_k2`, & `NW>16` `w17_coker` (`0.000%` drift, default `false`).
    pub w33_v4_s18full: bool,
    /// Wave 33 `W33-K3` (`--w33-v3-fast` / `+w33v3fast`): portable `x86_64-v3` (`0/0/0/0` clean)
    /// AVX2 2-pivot `emit` `xor3` + `pw2_k2` + non-`v4` `pp4_fdeg` (`0.000%` drift, default `false`).
    pub w33_v3_fast: bool,
    // === W35-BOUNDS (reserved per #7 coordination with impl-bounds) ===
    /// Wave 35 Pillar 1 (`--w35-coker-bank` / `+w35cokerbank`, default `false`): 512-lane multi-shell Coker/Dual bank.
    pub w35_coker_bank: bool,
    /// Wave 35 Pillar 2 (`--w35-aut-ply` / `+w35autply`, default `false`): multi-ply Automorphism/Coset orbit breaking.
    pub w35_aut_ply: bool,
    /// Wave 35 Pillar 3 (`--w35-mitm-tail` / `+w35mitmtail`, default `false`): large-RAM exact MITM tail syndrome tables.
    pub w35_mitm_tail: bool,
    /// Wave 35 Individual Engine (`+w35hypermoat`, default `false`): `0 B` pure-`H_X` `F2-HyperMoat`.
    pub w35_hypermoat: bool,
    /// Wave 35 Individual Engine (`+w35tjoin`, default `false`): `Graph-TJoin` bundle bound.
    pub w35_graph_tjoin: bool,
    /// Wave 35 Individual Engine (`+w35tile`, default `false`): `Local-Tile` / `IsolatedRootTile`.
    pub w35_local_tile: bool,
    /// Wave 35 Individual Engine (`+w35qmitm`, default `false`): direct Wave-3 Quotient-MITM tail (`B <= 6`).
    pub w35_qmitm: bool,
    /// Wave 35 Individual Engine (`+w35packk`, default `false`): Wave-4 `Pack-k + L1` MITM (`B = 4..8`).
    pub w35_pack_k: bool,
    /// Wave 35 Individual Engine (`+w35prefixdom`, default `false`): Wave-4 `Prefix-Dom` (`wt = 5..20`).
    pub w35_prefix_dom: bool,
    /// Wave 35 Individual Engine (`+w35cgbank`, default `false`): Wave-3 CG/XOR certified dual bank.
    pub w35_cg_bank: bool,
    /// Wave 35 Individual Engine (`+w35a2`, default `false`): Wave-3 `A2` full-live REF (`B <= 8`).
    pub w35_a2_ref: bool,
    /// Wave 35 Individual Engine (`+w35coset`, default `false`): Pillar-2 1-/2-row stabilizer translation pruning.
    pub w35_coset12: bool,
    /// Wave 9 `CleanStrip-Dual` (`--w35-cleanstrip` / `+w35cleanstrip`, default `false`): certified Q12 V/H strip packing.
    pub w35_cleanstrip: bool,
    /// Wave 10 `Q=60 u8` Deep-SPD + `M1(1b)` (`--w35-spd60` / `+w35spd60`, default `false`).
    pub w35_spd60: bool,
    /// Wave 10.2 `C19-BF-DSIMPLEX` BoxDual (`--w35-box-dual` / `+w35boxdual`, default `false`).
    pub w35_box_dual: bool,
    /// Wave 10.2b `NEON19` Q=60 Coker (`--w35-coker60` / `+w35coker60`, default `false`).
    pub w35_coker60: bool,
    /// Wave 10.2b `NEON-C19-RC-WRREF` + `Q=1024` Bridge + `RC-BRANCH` (`--w35-rc-cascade` / `+w35rccascade`, default `false`).
    pub w35_rc_cascade: bool,
    /// Wave 12B (`W35BD512`, `--w35-bd512` / `+w35bd512`, default `false`): offline-mined 512-lane `<1 us` SIMD BoxDual/CG/StabCap bank.
    pub w35_bd512: bool,
    /// Wave 12C (`W35ORB01`, `--w35-orbit-parity` / `+w35orbitparity` / `+w35orbit`, default `false`): `<0.2-1.5 us` G-equivariant Orbit-Parity dual.
    pub w35_orbit_parity: bool,
    // === W35-KERNEL ===
    /// Wave 35 Kernel (`--w35-lazy-rcef` / `+w35rcef`, default `false`): Lazy-Triangular RCEF backport.
    pub w35_lazy_rcef: bool,
    /// Wave 35 Kernel (`--w35-strong-branch` / `+w35sb`, default `false`): top-ply probe-guided strong branching (plies 1..5).
    pub w35_strong_branch: bool,
    /// Wave 10.2b Pillar C (`--w35-sib-fwd` / `+w35sibfwd`, default `false`): worker-only `NEON-C19-SIBLING-FWD`
    /// unconditional cover reduction + cross-sibling `dead_glob` bans + dependency-first ordering.
    pub w35_sib_fwd: bool,
    /// Wave 35 Kernel (`--w35-straggler-esc` / `+w35strag`, default `false`): protocol-level straggler escalation hint.
    pub w35_straggler_esc: bool,
    /// Wave 35 Accel #2 (`--cdcl-xor-leaf` / `+w35cdcl`, default `false`): exact CDCL-XOR leaf oracle hook.
    pub w35_cdcl_xor_leaf: bool,
    /// Wave 35 Accel #3 (`--bandit-coker-rows` / `+w35bandit`, default `false`): deterministic 4096-node epoch coker bandit.
    pub w35_bandit_coker: bool,

    // Parameterizable numeric thresholds (calibrated on `docs/proposals/bottleneck_profile.md`).
    /// Minimum remaining `budget` to fire `S12a`/`S12b` (default `5`).
    pub s12_min_budget: usize,
    /// Maximum `2*b - total` gap from `S11b` to fire `S12a`/`S12b` (default `3`).
    pub s12_max_gap: i64,
    /// Max outer rounds for `S12` (`6` for `W6-A`, `8` for `W6-B`).
    pub s12_max_rounds: usize,
    /// Max augmenting-chain hops for `S12` (`2` for `W6-A`, `5` for `W6-B`).
    pub s12_max_hops: usize,
    /// `S14-LA` gating thresholds (`#183` §22.5).
    pub s14_min_row_w: usize,
    pub s14_max_wt: usize,
    pub s14_min_budget: usize,
    pub s14_min_deg: usize,
}

impl Default for W6Flags {
    fn default() -> Self {
        Self {
            s12a_waterfill: false,
            s12b_chains: false,
            s13_xor: false,
            s14_probe: false,
            leaf_fast: false,
            a4_nogood: false,
            a9_a1b_hybrid: false,
            adaptive_s12: false,
            w7_d4_warm: false,
            w7_d4_fresh: false,
            w7_s4_persist: false,
            w8_turbo_d4: false,
            w8_d4_hi_gap3: false,
            w8_cluster_order: false,
            w9_a8_frontier: false,
            w9_a8_rank_only: false,
            w9_a11_2g: false,
            w9_a11_chain: false,
            w9_ea_comp: false,
            w9_s18_fast: false,
            w9_s18_cut: false,
            w9_s18_lite: false,
            w10_s20_f0: false,
            w10_s20_f1: false,
            w10_s20_gray: false,
            w11_s23: false,
            w11_s23_s18: false,
            w11_s24: false,
            w11_a1_hom: false,
            w11_a2_span: false,
            w12_s23_turbo: false,
            w12_s29_zero: false,
            w12_s30_1r: false,
            w13_a1_hcut0: false,
            w13_a1_homdisj: false,
            w13_s18_512: false,
            w14_s40: false,
            w14_s40c: false,
            w14_s42_lean: false,
            w14_s42_full: false,
            w14_s23_skip_nod2: false,
            w15_s40_fast: false,
            w15_s46: false,
            w15_s47b: false,
            w15_s50: false,
            w16_s46_unstarve: false,
            w16_s53a_expgap: false,
            w16_s47b_fast: false,
            w17_coker_mitm: false,
            w17_defcasc: false,
            w17_bz_coset: false,
            w17_s53a_w8_only: false,
            w17_1_s68_s1cap: false,
            w17_1_s69_widegap: false,
            w17_1_s70_d2look: false,
            w18_dual_k256: false,
            w18_s76_d2conj: false,
            w18_a1_kermitm: false,
            w18_a2_wide512: false,
            w18_r1_sbp: false,
            w18_r2_projbz: false,
            w18_adaptive: false,
            w18_2_s76_fast: false,
            w18_2_lean_coker: false,
            w18_2_mid_gap: false,
            w19_cpu_opt: false,
            w19_s76_fast2: false,
            w19_homdisj_k32: false,
            w19_r1_b2: false,
            w19_r2_transfer: false,
            w19_r3_s80: false,
            w19_coker_n512: false,
            w191_prb_gap6: false,
            w20_cpu_opt: false,
            w20_s81_wf: false,
            w20_s87_parity: false,
            w20_a2_s6b: false,
            w20_a3_parrow: false,
            w20_s85_wdeg: false,
            w20_s86_2stage: false,
            w20_c1_opt: false,
            w20_a11_tri: false,
            w21_clean_cpu: false,
            w21_inc_b2: false,
            w21_s81_r8: false,
            w22_l1_hybrid: false,
            w22_s92_tie: false,
            w22_a8_sym: false,
            w22b_cpu: false,
            w23_cpu: false,
            w24a_c1_gap: 0,
            w24a_c1_att: 0,
            w24a_c2_bridge: 0,
            w24a_s18_gap: 0,
            w24a_probe_d2: false,
            w24b_s18_pace: false,
            w24b_s76_cliff: 0,
            w25_cpu: false,
            w25_pace_v2: false,
            w25_s76_v2: false,
            w25_lift4: false,
            w25_strict_coset: false,
            w25_parent_d2_proj: false,
            w25b_cpu: false,
            w25b_a8_b2: false,
            w25b_tri_sat: false,
            w25b_leaf_mitm: 0,
            w25b_mono_psi: 0,
            w25b_family_cuts: false,
            w25b_s18_ceil: false,
            w25d_m4_zmm16: false,
            w25d_m5_exact9: false,
            w25d_m6_d4j: false,
            w26_r1_quotient: false,
            w26_r2_s512_s40c: false,
            w26_r3a_s87_5bin: false,
            w26_r3b_free_par: false,
            w26_sym_canon: false,
            w27_p1_tjoin: false,
            w27_p1_wide: false,
            w27_p2a_s86_warm: false,
            w27_p2c_shortforest: false,
            w27_p3d_midceil: false,
            w27_p3e_bz: false,
            w27_lift4: false,
            w28_sym_fast: false,
            w28_unclamp_m180: false,
            w28_unclamp_w9: false,
            w28_r1_pp1: false,
            w28_r1_rc_block: false,
            w28_r2a_branch: false,
            w28_r2b_replay: false,
            w28_r3a_col2: false,
            w28_r3b_coset: false,
            w29_r1_pp1: false,
            w29_r1_rc_block: false,
            w29_fast_a3: false,
            w29_stage2_pace: false,
            w29_r1_hop1: false,
            w29_r1_zero_child_pivots: false,
            w29_r1_min_b10: false,
            w29_r1_w7_only: false,
            w29_pp1_tight_d4: false,
            w29_child_piv_pace: false,
            w29_pre_d2_screen: false,
            w29_replay_128: false,
            w29_s24_modern: false,
            w29_upper_lp: false,
            w29_upper_sb: false,
            w29_s76_failfirst: false,
            w29_s18_inherit: false,
            w29_a3_pack_mitm: false,
            w29_rank4_hyperplane: false,
            w29_a5_highdeg: false,
            w29_s18_fixpoint: false,
            w29_s24_paced: false,
            w29_pow150_84: false,
            w29_upper_pd2: false,
            w29_mid_lp: false,
            w29_probe_d2_paced: false,
            w29_c2_bridge6: false,
            w29_coker_512: false,
            w29_s11b_gap4: false,
            w29_s11b_gap6: false,
            w29_mid_pd2: false,
            w29_s512_s40c_3r: false,
            w29_s18_fixpoint3: false,
            w29_s18_fixpoint_lean: false,
            w29_s24_trimmed: false,
            w29_s18_early_prune: false,
            w29_upper_sb2: false,
            w29_d4_prescreen: false,
            w29_s18_high_budget: false,
            w29_s81_wf_w6: false,
            w29_lp_s18_deep: false,
            w29_upper_lp_w24: false,
            w29_pp_moat: false,
            w29_pp_moat_nolock: false,
            w29_pp_moat_d4only: false,
            w29_pp_moat_fib: false,
            w29_bb_canon: false,
            w29_bb_quot_coset: false,
            w29_lp_price: false,
            w29_lp_schur: false,
            w29_lp_branch: false,
            w29_lp_seed6: false,
            w29_lp_compose: false,
            w29_lp_coker_fast: false,
            w29_lp_branch_w6: false,
            w29_lp_branch_wide: false,
            w29_d4_zmm12: false,
            w29_lp_branch_res: false,
            w29_upper_pd2_w10: false,
            w29_lp_coker_k2: false,
            w29_pp2_radar: false,
            w29_pp2_s87: false,
            w29_pp2_branch: false,
            w29_bb_wide_s18: false,
            w29_bb_s18_deep: false,
            w29_bb_fib64_moat: false,
            w29_bb_branch: false,
            w29_bb_coker_fast: false,
            w29_bb_fib_schur: false,
            w29_bb_s76_fallback: false,
            w29_bb_s76_full: false,
            w29_bb_a3_d2: false,
            w29_s18_cuts24: false,
            w29_pp_smart_pace: false,
            w29_s18_fast_cpu: false,
            w29_pp_wide28: false,
            w29_bb_s18_vec: false,
            w29_bb_full_trans_a8: false,
            w29_s18_pw2_k2: false,
            w29_pp4_zca2: false,
            w29_pp4_fdeg: false,
            w29_pp4_emit: false,
            w29_pp4_dscat: false,
            w29_pp4_d8: false,
            w29_w6_wf_pace: false,
            w29_d2_dw12_g2first: false,
            w29_bb11_cpu_pack: false,
            w29_pp5_b2av: false,
            w29_pp5_ortho: false,
            w29_pp5_stall: false,
            w29_pp5_s18cpu: false,
            w29_bb_upper_sb: false,
            w29_bb_pd2_paced: false,
            w29_bb_s18_g24: false,
            w29_bb13_cpu: false,
            w29_bb_d4_wide_zmm: false,
            w29_lp_s18_g20: false,
            w29_lp_coker_512: false,
            w29_lp_s76_w10: false,
            w29_pp6_tr512: false,
            w29_pp6_pw4k4: false,
            w29_pp6_pd2: false,
            w30_g6rc: false,
            w30_g6sc: false,
            w30_s18_peel: false,
            w4_n2_fixortho: false,
            w4_n2_fixdeep: false,
            w5_n1_hiw: false,
            // W31-BOUNDS
            w31_cluster_s6b: false,
            w31_rc4c: false,
            w31_mitm68: false,
            w31_d4_inherit: false,
            w31_nogood: false,
            w31_blossom: false,
            w31_deep_stab: false,
            w31_clean_tail: false,
            w31_coset_dual: false,
            w31_coset_canon: false,
            w31_aff_tail: false,
            w31_cap_cover: false,
            w31_rc_cascade: false,
            w31_affcore: false,
            w31_quot_bfs: false,
            // W32-BOUNDS
            w32_fast_rc: false,
            w32_cut_bank: false,
            w32_bb_sectors: false,
            w32_fold_pairs: false,
            w32_eq_flow: false,
            w32_comp_sep: false,
            // === W33-BOUNDS ===
            w33_mitm8: false,
            w33_mitm2: false,
            w33_lex_orb: false,
            w33_lex_stab: false,
            w33_bz_rref: false,
            w33_dag_nogood: false,
            w33_cclique: false,
            // === W34-BOUNDS ===
            w34_primal_isd: false,
            w34_anc_d4: false,
            w34_cut_replay: false,
            w34_rc_branch: false,
            w34_d4pair: false,
            w34_fastrc2: false,
            w34_lowk: false,
            w30_auto: false,
            w30_auto_class: 0,
            // === W31-KERNEL ===
            w31_v4_simd: false,
            w31_sparse_rw: false,
            w31_soa_align: false,
            w31_s18_512v4: false,
            w31_s18_panel: false,
            w31_s18_step25: false,
            w31_v4_d2d4: false,
            w31_coker_v4: false,
            // === W32-KERNEL ===
            w32_asym_hom: false,
            w32_hcut_wide: false,
            w32_wide_d2: false,
            w32_cut_branch: false,
            // === W33-KERNEL ===
            w33_v4_d2d4: false,
            w33_v4_s18full: false,
            w33_v3_fast: false,
            // === W35-BOUNDS ===
            w35_coker_bank: false,
            w35_aut_ply: false,
            w35_mitm_tail: false,
            w35_hypermoat: false,
            w35_graph_tjoin: false,
            w35_local_tile: false,
            w35_qmitm: false,
            w35_pack_k: false,
            w35_prefix_dom: false,
            w35_cg_bank: false,
            w35_a2_ref: false,
            w35_coset12: false,
            w35_cleanstrip: false,
            w35_spd60: false,
            w35_box_dual: false,
            w35_coker60: false,
            w35_rc_cascade: false,
            w35_bd512: false,
            w35_orbit_parity: false,
            // === W35-KERNEL ===
            w35_lazy_rcef: false,
            w35_strong_branch: false,
            w35_sib_fwd: false,
            w35_straggler_esc: false,
            w35_cdcl_xor_leaf: false,
            w35_bandit_coker: false,
            s12_min_budget: 5,
            s12_max_gap: 3,
            s12_max_rounds: 6,
            s12_max_hops: 2,
            s14_min_row_w: 8,
            s14_max_wt: 6,
            s14_min_budget: 10,
            s14_min_deg: 4,
        }
    }
}

/// `w30l` `w30-auto` clean measured-winner profiles (`#1359/#1394/#1395`):
/// Common set (`u2_1` + `arm5` + `+s18dscat` + `+bb13cpu` + `+bbd4zmm` + `w30i` proven CPU winners `+d2zmm+bb11cpu+s18cpu5`);
/// `+bb620a8` on `w <= 6`.
/// Note: `+lpbrw6/+lpbrwide/+lpbrres` removed from `w30-auto` defaults per `#1394/#1395` (`0.945x–0.979x` once fixed sound);
/// `+pp5` search flags (`+ppb2av/+pportho/+ppstall`) dropped per `#1359`; `+bb12`, `+lp6`, `+pp6`, `+lpbr*` stay opt-in overrides.
pub const W30_AUTO_COMMON: &str =
    "s2p+upd2+pd2p+p84+bbc+bbc2+bbcpu+bba3d2+lpck+s18fast+bbvec+pw2k2+pp4cpu+lpd4zmm+s18dscat+bb13cpu+bbd4zmm+d2zmm+bb11cpu+s18cpu5";
/// Guardrail (`cutoff in 1..=21`) / unresolved profile: `0.000%`-drift CPU kernels + `+s18dscat` (`#1345/#1354`).
pub const W30_AUTO_FALLBACK: &str =
    "lpck+s18fast+bbvec+pw2k2+pp4cpu+lpd4zmm+s18dscat+bb13cpu+bbd4zmm+d2zmm+bb11cpu+s18cpu5";
pub const W30_CLASS_FALLBACK: u8 = 0;
pub const W30_CLASS_W6: u8 = 1;
pub const W30_CLASS_LP_FULL4CYC: u8 = 2;
pub const W30_CLASS_WIDE: u8 = 3;
/// Wave 5 `[CODE-W5-N1]`: Scoped high check-weight (`11 <= max_row <= 24`) D4 + S18 + W4N2 class.
pub const W30_CLASS_HIW: u8 = 4;

/// `w30-auto` zero-metadata structural facts, a pure function of the sector check matrix `H`
/// (permutation-invariant; independent of `-t`, `--shard`, filenames, or JSON metadata).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W30AutoFacts {
    pub n: usize,
    pub m: usize,
    pub max_row: usize,
    /// Number of sites lying on a 4-cycle (some other site shares `>= 2` checks with it).
    pub four_cycle_sites: usize,
}

impl W30AutoFacts {
    fn from_rows(n: usize, rows: &[Vec<usize>]) -> Self {
        let mut max_row = 0usize;
        let mut vc: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (ri, r) in rows.iter().enumerate() {
            max_row = max_row.max(r.len());
            for &q in r {
                if q < n {
                    vc[q].push(ri as u32);
                }
            }
        }
        let mut last = vec![usize::MAX; n];
        let mut four_cycle_sites = 0usize;
        for q in 0..n {
            let mut on = false;
            'chk: for &ri in &vc[q] {
                for &u in &rows[ri as usize] {
                    if u == q || u >= n {
                        continue;
                    }
                    if last[u] == q {
                        on = true;
                        break 'chk;
                    }
                    last[u] = q;
                }
            }
            four_cycle_sites += usize::from(on);
        }
        Self {
            n,
            m: rows.len(),
            max_row,
            four_cycle_sites,
        }
    }

    pub fn from_bitvecs(n: usize, checks: &[qedist_core::algebra::BitVec]) -> Self {
        let rows: Vec<Vec<usize>> = checks.iter().map(|c| c.support()).collect();
        Self::from_rows(n, &rows)
    }

    pub fn from_sector_problem(prob: &qedist_core::lp::SectorProblem) -> Self {
        Self::from_bitvecs(prob.n, &prob.checks)
    }

    pub fn from_csr(code: &crate::csr::CsrCode) -> Self {
        let rows: Vec<Vec<usize>> = (0..code.m)
            .map(|r| code.hr(r).iter().map(|&q| q as usize).collect())
            .collect();
        Self::from_rows(code.n, &rows)
    }

    /// Structural class (`family_search_allowed = cutoff == 0 || cutoff >= 22`, `#1319` #1;
    /// Wave 5 `[CODE-W5-N1]` adds scoped `W30_CLASS_HIW` for `11 <= max_row <= 24` when `cutoff == 0 || cutoff >= 12`).
    pub fn class(facts: Option<Self>, cutoff: usize) -> u8 {
        let Some(f) = facts else {
            return W30_CLASS_FALLBACK;
        };
        if f.n == 0 || f.max_row == 0 || f.max_row > 24 {
            return W30_CLASS_FALLBACK;
        }
        if f.max_row >= 11 {
            // Only activate `W30_CLASS_HIW` (D4 + S18/Wide88 + W4N2) when `S18/Wide88` can
            // actually execute (`f.n <= 5632`, i.e., `n_words <= 88`). For `n > 5632` (e.g. `code24`
            // `NW=144`), sparse `D4` without `DirtyMask512` sweeps `0..NW` 5x/node without S18;
            // keeping `W30_CLASS_FALLBACK` (`s12ab`) preserves full 15x A2a wall speedup!
            return if f.n <= 5632 && (cutoff == 0 || cutoff >= 12) {
                W30_CLASS_HIW
            } else {
                W30_CLASS_FALLBACK
            };
        }
        if !(cutoff == 0 || cutoff >= 22) {
            return W30_CLASS_FALLBACK;
        }
        if f.max_row >= 9 && f.four_cycle_sites == f.n {
            return W30_CLASS_LP_FULL4CYC;
        }
        if f.max_row <= 6 {
            return W30_CLASS_W6;
        }
        W30_CLASS_WIDE
    }
}

impl W6Flags {
    /// Apply a single `+alias` (`enable == true`) or `-alias` (`enable == false`) override onto
    /// an already-initialized `W6Flags` (used for exact left-to-right user override replay in `w30-auto`).
    pub fn apply_w30_modifier(&mut self, enable: bool, name: &str) -> bool {
        match name {
            "s2p" | "stage2-pace" | "stage2_pace" | "w29-s2p" | "w29_stage2_pace" => {
                self.w29_stage2_pace = enable;
            }
            "upd2" | "w29-upd2" | "w29_upd2" | "w29_upper_pd2" => {
                self.w29_upper_pd2 = enable;
            }
            "pd2p" | "w29-pd2p" | "w29_pd2p" | "w29_probe_d2_paced" => {
                self.w29_probe_d2_paced = enable;
            }
            "p84" | "pow84" | "w29-p84" | "w29_pow150_84" => {
                self.w29_pow150_84 = enable;
            }
            "bbc" | "w29-bbc" | "w29_bbc" | "w29_bb_canon" => {
                self.w29_bb_canon = enable;
            }
            "bbc2" | "w29-bbc2" | "w29_bbc2" | "w29_bb_quot_coset" => {
                self.w29_bb_quot_coset = enable;
            }
            "bbcpu" | "w29-bbcpu" | "w29_bbcpu" | "w29_bb_wide_s18" => {
                self.w29_bb_wide_s18 = enable;
            }
            "bba3d2" | "w29-bba3d2" | "w29_bba3d2" | "w29_bb_a3_d2" => {
                self.w29_bb_a3_d2 = enable;
            }
            "lpbrw6" | "w29-lpbrw6" | "w29_lpbrw6" | "w29_lp_branch_w6" => {
                self.w29_lp_branch_w6 = enable;
            }
            "lpbrwide" | "w29-lpbrwide" | "w29_lpbrwide" | "w29_lp_branch_wide" => {
                self.w29_lp_branch_wide = enable;
            }
            "lpck" | "w29-lpck" | "w29_lpck" | "w29_lp_coker_fast" => {
                self.w29_lp_coker_fast = enable;
            }
            "s18fast" | "w29-s18fast" | "w29_s18fast" | "w29_s18_fast_cpu" => {
                self.w29_s18_fast_cpu = enable;
            }
            "bbvec" | "w29-bbvec" | "w29_bbvec" | "w29_bb_s18_vec" => {
                self.w29_bb_s18_vec = enable;
            }
            "bb620a8" | "w29-bb620a8" | "w29_bb620a8" | "w29_bb_full_trans_a8" => {
                self.w29_bb_full_trans_a8 = enable;
            }
            "pw2k2" | "w29-pw2k2" | "w29_pw2k2" | "w29_s18_pw2_k2" => {
                self.w29_s18_pw2_k2 = enable;
            }
            "s18zca2" | "w29-s18zca2" | "w29_s18zca2" | "w29_pp4_zca2" => {
                self.w29_pp4_zca2 = enable;
            }
            "s18fdeg" | "w29-s18fdeg" | "w29_s18fdeg" | "w29_pp4_fdeg" => {
                self.w29_pp4_fdeg = enable;
            }
            "s18emit" | "w29-s18emit" | "w29_s18emit" | "w29_pp4_emit" => {
                self.w29_pp4_emit = enable;
            }
            "pp4cpu" | "w29-pp4cpu" | "w29_pp4cpu" => {
                self.w29_pp4_zca2 = enable;
                self.w29_pp4_fdeg = enable;
                self.w29_pp4_emit = enable;
            }
            "s18dscat" | "w29-s18dscat" | "w29_s18dscat" | "w29_pp4_dscat" => {
                self.w29_pp4_dscat = enable;
            }
            "s18d8" | "w29-s18d8" | "w29_s18d8" | "w29_pp4_d8" => {
                self.w29_pp4_d8 = enable;
            }
            "pp4" | "w29-pp4" | "w29_pp4" => {
                self.w29_pp4_zca2 = enable;
                self.w29_pp4_fdeg = enable;
                self.w29_pp4_emit = enable;
                self.w29_pp4_dscat = enable;
                self.w29_pp4_d8 = enable;
            }
            "lpd4zmm" | "w29-lpd4zmm" | "w29_lpd4zmm" | "w29_d4_zmm12" => {
                self.w29_d4_zmm12 = enable;
            }
            "w6wf" | "w29-w6wf" | "w29_w6wf" | "w29_s81_wf_w6" => {
                self.w29_s81_wf_w6 = enable;
            }
            "w6wfpace" | "w29-w6wfpace" | "w29_w6wfpace" | "w29_w6_wf_pace" => {
                self.w29_w6_wf_pace = enable;
            }
            "d2zmm" | "w29-d2zmm" | "w29_d2zmm" | "w29_d2_dw12_g2first" => {
                self.w29_d2_dw12_g2first = enable;
            }
            "bb11cpu" | "w29-bb11cpu" | "w29_bb11cpu" | "w29_bb11_cpu_pack" => {
                self.w29_bb11_cpu_pack = enable;
            }
            "ppb2av" | "w29-ppb2av" | "w29_ppb2av" | "w29_pp5_b2av" => {
                self.w29_pp5_b2av = enable;
            }
            "pportho" | "w29-pportho" | "w29_pportho" | "w29_pp5_ortho" => {
                if enable {
                    self.w29_pp5_b2av = true;
                }
                self.w29_pp5_ortho = enable;
            }
            "ppstall" | "w29-ppstall" | "w29_ppstall" | "w29_pp5_stall" => {
                if enable {
                    self.w29_pp5_b2av = true;
                    self.w29_pp5_ortho = true;
                }
                self.w29_pp5_stall = enable;
            }
            "s18cpu5" | "w29-s18cpu5" | "w29_s18cpu5" | "w29_pp5_s18cpu" => {
                self.w29_pp5_s18cpu = enable;
            }
            "pp5" | "w29-pp5" | "w29_pp5" => {
                self.w29_pp5_b2av = enable;
                self.w29_pp5_ortho = enable;
                self.w29_pp5_s18cpu = enable;
                if !enable {
                    self.w29_pp5_stall = false;
                }
            }
            "lpbrres" | "w29-lpbrres" | "w29_lpbrres" | "w29_lp_branch_res" => {
                self.w29_lp_branch_res = enable;
            }
            "lpupd2" | "w29-lpupd2" | "w29_lpupd2" | "w29_upper_pd2_w10" => {
                if enable {
                    self.w29_upper_pd2 = true;
                }
                self.w29_upper_pd2_w10 = enable;
            }
            "lpckk2" | "w29-lpckk2" | "w29_lpckk2" | "w29_lp_coker_k2" => {
                self.w29_lp_coker_k2 = enable;
            }
            "bb620sb" | "w29-bb620sb" | "w29_bb620sb" | "w29_bb_upper_sb" => {
                self.w29_bb_upper_sb = enable;
            }
            "bbpd2p" | "w29-bbpd2p" | "w29_bbpd2p" | "w29_bb_pd2_paced" => {
                self.w29_bb_pd2_paced = enable;
            }
            "bbs18g24" | "w29-bbs18g24" | "w29_bbs18g24" | "w29_bb_s18_g24" => {
                self.w29_bb_s18_g24 = enable;
            }
            "bb12" | "w29-bb12" | "w29_bb12" => {
                self.w29_bb_upper_sb = enable;
                self.w29_bb_pd2_paced = enable;
                self.w29_bb_s18_g24 = enable;
            }
            "bb13cpu" | "w29-bb13cpu" | "w29_bb13cpu" | "w29_bb13_cpu" => {
                self.w29_bb13_cpu = enable;
            }
            "bbd4zmm" | "w29-bbd4zmm" | "w29_bbd4zmm" | "w29_bb_d4_wide_zmm" => {
                self.w29_bb_d4_wide_zmm = enable;
            }
            "lps18g20" | "w29-lps18g20" | "w29_lps18g20" | "w29_lp_s18_g20" => {
                self.w29_lp_s18_g20 = enable;
            }
            "lpck512" | "w29-lpck512" | "w29_lpck512" | "w29_lp_coker_512" => {
                self.w29_lp_coker_512 = enable;
            }
            "lps76w10" | "w29-lps76w10" | "w29_lps76w10" | "w29_lp_s76_w10" => {
                self.w29_lp_s76_w10 = enable;
            }
            "lp6" | "w29-lp6" | "w29_lp6" => {
                self.w29_lp_s18_g20 = enable;
                self.w29_lp_coker_512 = enable;
                self.w29_lp_s76_w10 = enable;
            }
            "s18tr512" | "w29-s18tr512" | "w29_s18tr512" | "w29_pp6_tr512" => {
                self.w29_pp6_tr512 = enable;
            }
            "pw4k4" | "w29-pw4k4" | "w29_pw4k4" | "w29_pp6_pw4k4" => {
                self.w29_pp6_pw4k4 = enable;
            }
            "pppd2" | "w29-pppd2" | "w29_pppd2" | "w29_pp6_pd2" => {
                self.w29_pp6_pd2 = enable;
            }
            "pp6" | "w29-pp6" | "w29_pp6" => {
                self.w29_pp6_tr512 = enable;
                self.w29_pp6_pw4k4 = enable;
                self.w29_pp6_pd2 = enable;
            }
            "g6rc" | "w30-g6rc" | "w30_g6rc" => {
                self.w30_g6rc = enable;
            }
            "g6sc" | "w30-g6sc" | "w30_g6sc" => {
                if enable {
                    self.w30_g6rc = true;
                }
                self.w30_g6sc = enable;
            }
            "s18peel" | "w30-s18peel" | "w30_s18_peel" => {
                self.w30_s18_peel = enable;
            }
            "w4n2ortho" | "w4-n2-ortho" | "w4_n2_fixortho" => {
                self.w4_n2_fixortho = enable;
            }
            "w4n2" | "w4-n2" | "w4_n2_fixdeep" => {
                self.w4_n2_fixdeep = enable;
                self.w4_n2_fixortho = enable;
            }
            "w5n1hiw" | "w5-n1-hiw" | "w5_n1_hiw" => {
                self.w5_n1_hiw = enable;
            }
            // W31-BOUNDS
            "w31cs6b" | "w31-cs6b" | "w31-cluster-s6b" | "w31_cluster_s6b" => {
                self.w31_cluster_s6b = enable;
            }
            "w31rc4c" | "w31-rc4c" | "w31_rc4c" => {
                self.w31_rc4c = enable;
            }
            "w31mitm68" | "w31-mitm68" | "w31_mitm68" => {
                self.w31_mitm68 = enable;
            }
            "w31d4inh" | "w31-d4inh" | "w31-d4-inherit" | "w31_d4_inherit" => {
                self.w31_d4_inherit = enable;
            }
            "w31nogood" | "w31-nogood" | "w31_nogood" => {
                self.w31_nogood = enable;
                if enable {
                    self.a4_nogood = true;
                }
            }
            "w31blossom" | "w31-blossom" | "w31_blossom" => {
                self.w31_blossom = enable;
            }
            "w31deepstab" | "w31-deepstab" | "w31-deep-stab" | "w31_deep_stab" => {
                self.w31_deep_stab = enable;
            }
            "w31ctail" | "w31-ctail" | "w31-clean-tail" | "w31_clean_tail" => {
                self.w31_clean_tail = enable;
            }
            "w31cdual" | "w31-cdual" | "w31-coset-dual" | "w31_coset_dual" => {
                self.w31_coset_dual = enable;
            }
            "w31ccanon" | "w31-ccanon" | "w31-coset-canon" | "w31_coset_canon" => {
                self.w31_coset_canon = enable;
            }
            "w31afftail" | "w31-afftail" | "w31-aff-tail" | "w31_aff_tail" => {
                self.w31_aff_tail = enable;
            }
            "w31capcover" | "w31-capcover" | "w31-cap-cover" | "w31_cap_cover" => {
                self.w31_cap_cover = enable;
            }
            "w31rccasc" | "w31-rccasc" | "w31-rc-cascade" | "w31_rc_cascade" => {
                self.w31_rc_cascade = enable;
            }
            "w31affcore" | "w31-affcore" | "w31_affcore" => {
                self.w31_affcore = enable;
            }
            "w31qbfs" | "w31-qbfs" | "w31-quot-bfs" | "w31_quot_bfs" => {
                self.w31_quot_bfs = enable;
            }
            // W32-BOUNDS
            "w32fastrc" | "w32-fastrc" | "w32-fast-rc" | "w32_fast_rc" => {
                self.w32_fast_rc = enable;
            }
            "w32bank" | "w32-bank" | "w32-cut-bank" | "w32_cut_bank" => {
                self.w32_cut_bank = enable;
            }
            "w32bbsect" | "w32-bbsect" | "w32-bb-sectors" | "w32_bb_sectors" => {
                self.w32_bb_sectors = enable;
            }
            "w32qpair" | "w32-qpair" | "w32-fold-pairs" | "w32_fold_pairs" => {
                self.w32_fold_pairs = enable;
            }
            "w32eqflow" | "w32-eqflow" | "w32-eq-flow" | "w32_eq_flow" => {
                self.w32_eq_flow = enable;
            }
            "w32compsep" | "w32-compsep" | "w32-comp-sep" | "w32_comp_sep" => {
                self.w32_comp_sep = enable;
            }
            // === W33-BOUNDS ===
            "w33mitm8" | "w33-mitm8" | "w33_mitm8" => {
                self.w33_mitm8 = enable;
            }
            "w33mitm2" | "w33-mitm2" | "w33_mitm2" => {
                self.w33_mitm2 = enable;
            }
            "w33lexorb" | "w33-lexorb" | "w33-lex-orbit" | "w33_lex_orb" | "w33lexaut"
            | "w33-lexaut" => {
                self.w33_lex_orb = enable;
            }
            "w33lexstab" | "w33-lexstab" | "w33-lex-stab" | "w33_lex_stab" => {
                self.w33_lex_stab = enable;
            }
            "w33bzrref" | "w33-bzrref" | "w33-bz-rref" | "w33_bz_rref" => {
                self.w33_bz_rref = enable;
            }
            "w33dagnogood" | "w33-dagnogood" | "w33-dag-nogood" | "w33_dag_nogood" => {
                self.w33_dag_nogood = enable;
                if enable {
                    self.a4_nogood = true;
                } else if !self.w31_nogood {
                    self.a4_nogood = false;
                }
            }
            "w33cclique" | "w33-cclique" | "w33_cclique" | "w33cgclique" | "w33-cg-clique" => {
                self.w33_cclique = enable;
            }
            // === W34-BOUNDS ===
            "w34primal" | "w34-primal" | "w34-primal-isd" | "w34_primal_isd" => {
                self.w34_primal_isd = enable;
            }
            "w34pres18" | "w34-pres18" | "w34-pre-s18" | "w34_pre_s18" => {
                self.w34_anc_d4 = enable;
                self.w34_cut_replay = enable;
            }
            "w34ancd4" | "w34-ancd4" | "w34-anc-d4" | "w34_anc_d4" => {
                self.w34_anc_d4 = enable;
            }
            "w34cutreplay" | "w34-cutreplay" | "w34-cut-replay" | "w34_cut_replay" => {
                self.w34_cut_replay = enable;
            }
            "w34rcbranch" | "w34-rcbranch" | "w34-rc-branch" | "w34_rc_branch" => {
                self.w34_rc_branch = enable;
            }
            "w34d4pair" | "w34-d4pair" | "w34_d4pair" => {
                self.w34_d4pair = enable;
            }
            "w34fastrc2" | "w34-fastrc2" | "w34_fastrc2" => {
                self.w34_fastrc2 = enable;
            }
            "w34lowk" | "w34-lowk" | "w34-lowk-cut" | "w34_lowk" => {
                self.w34_lowk = enable;
            }
            // === W31-KERNEL ===
            "w31v4simd" | "w31-v4-simd" | "w31_v4_simd" => {
                self.w31_v4_simd = enable;
            }
            "w31sparserw" | "w31-sparse-rw" | "w31_sparse_rw" => {
                self.w31_sparse_rw = enable;
            }
            "w31soaalign" | "w31-soa-align" | "w31_soa_align" => {
                self.w31_soa_align = enable;
            }
            "w31s512v4" | "w31-s18-512v4" | "w31_s18_512v4" => {
                self.w31_s18_512v4 = enable;
            }
            "w31panel" | "w31-s18-panel" | "w31_s18_panel" => {
                self.w31_s18_panel = enable;
            }
            "w31step25" | "w31-s18-step25" | "w31_s18_step25" => {
                self.w31_s18_step25 = enable;
            }
            "w31v4d2d4" | "w31-v4-d2d4" | "w31_v4_d2d4" => {
                self.w31_v4_d2d4 = enable;
            }
            "w31cokerv4" | "w31-coker-v4" | "w31_coker_v4" => {
                self.w31_coker_v4 = enable;
            }
            // === W32-KERNEL ===
            "w32asymhom" | "w32-asym-hom" | "w32_asym_hom" => {
                self.w32_asym_hom = enable;
            }
            "w32hcutw" | "w32-hcut-wide" | "w32_hcut_wide" => {
                self.w32_hcut_wide = enable;
            }
            "w32wd2" | "w32-wide-d2" | "w32_wide_d2" => {
                self.w32_wide_d2 = enable;
            }
            "w32cutbr" | "w32-cut-branch" | "w32_cut_branch" => {
                self.w32_cut_branch = enable;
            }
            // === W33-KERNEL ===
            "w33v4d2d4" | "w33-v4-d2d4" | "w33_v4_d2d4" => {
                self.w33_v4_d2d4 = enable;
            }
            "w33v4s18full" | "w33-v4-s18full" | "w33_v4_s18full" => {
                self.w33_v4_s18full = enable;
            }
            "w33v3fast" | "w33-v3-fast" | "w33_v3_fast" => {
                self.w33_v3_fast = enable;
            }
            // === W35-BOUNDS ===
            "w35cokerbank" | "w35-coker-bank" | "w35_coker_bank" => {
                self.w35_coker_bank = enable;
                self.w35_cg_bank = enable;
            }
            "w35autply" | "w35-aut-ply" | "w35_aut_ply" => {
                self.w35_aut_ply = enable;
            }
            "w35mitmtail" | "w35-mitm-tail" | "w35_mitm_tail" => {
                self.w35_mitm_tail = enable;
                self.w35_qmitm = enable;
            }
            "w35hypermoat" | "w35-hypermoat" | "w35_hypermoat" => {
                self.w35_hypermoat = enable;
            }
            "w35tjoin" | "w35-tjoin" | "w35_tjoin" | "w35graphtjoin" | "w35-graph-tjoin" => {
                self.w35_graph_tjoin = enable;
            }
            "w35tile" | "w35-tile" | "w35_tile" | "w35localtile" | "w35-local-tile" => {
                self.w35_local_tile = enable;
            }
            "w35qmitm" | "w35-qmitm" | "w35_qmitm" => {
                self.w35_qmitm = enable;
            }
            "w35packk" | "w35-packk" | "w35_packk" | "w35-pack-k" | "w35_pack_k" => {
                self.w35_pack_k = enable;
            }
            "w35prefixdom" | "w35-prefixdom" | "w35_prefixdom" | "w35-prefix-dom" => {
                self.w35_prefix_dom = enable;
            }
            "w35cgbank" | "w35-cgbank" | "w35_cgbank" | "w35-cg-bank" | "w35_cg_bank" => {
                self.w35_cg_bank = enable;
            }
            "w35a2" | "w35-a2" | "w35_a2" | "w35a2ref" | "w35-a2-ref" => {
                self.w35_a2_ref = enable;
            }
            "w35coset" | "w35-coset" | "w35_coset" | "w35coset12" | "w35-coset12" => {
                self.w35_coset12 = enable;
            }
            "w35cleanstrip" | "w35-cleanstrip" | "w35_cleanstrip" => {
                self.w35_cleanstrip = enable;
            }
            "w35spd60" | "w35-spd60" | "w35_spd60" => {
                self.w35_spd60 = enable;
            }
            "w35boxdual" | "w35-boxdual" | "w35_boxdual" | "w35-box-dual" | "w35_box_dual" => {
                self.w35_box_dual = enable;
            }
            "w35coker60" | "w35-coker60" | "w35_coker60" => {
                self.w35_coker60 = enable;
            }
            "w35rccascade" | "w35-rccascade" | "w35_rccascade" | "w35-rc-cascade"
            | "w35_rc_cascade" => {
                self.w35_rc_cascade = enable;
            }
            "w35bd512" | "w35-bd512" | "w35_bd512" | "w35-box-dual512" | "w35_box_dual512" => {
                self.w35_bd512 = enable;
            }
            "w35orbitparity" | "w35-orbit-parity" | "w35_orbit_parity" | "w35orbit"
            | "w35-orbit" | "w35_orbit" => {
                self.w35_orbit_parity = enable;
            }
            // === W35-KERNEL ===
            "w35rcef" | "w35-lazy-rcef" | "w35_lazy_rcef" => {
                self.w35_lazy_rcef = enable;
            }
            "w35sb" | "w35-strong-branch" | "w35_strong_branch" => {
                self.w35_strong_branch = enable;
            }
            "w35sibfwd" | "w35-sibfwd" | "w35_sibfwd" | "w35-sib-fwd" | "w35_sib_fwd" => {
                self.w35_sib_fwd = enable;
            }
            "w35strag" | "w35-straggler-esc" | "w35_straggler_esc" => {
                self.w35_straggler_esc = enable;
            }
            "w35cdcl" | "w35-cdcl-xor-leaf" | "w35_cdcl_xor_leaf" => {
                self.w35_cdcl_xor_leaf = enable;
            }
            "w35bandit" | "w35-bandit-coker" | "w35_bandit_coker" => {
                self.w35_bandit_coker = enable;
            }
            "ulp" | "w29-ulp" | "w29_ulp" | "w29_upper_lp" => {
                self.w29_upper_lp = enable;
                if !enable {
                    self.w29_upper_sb = false;
                }
            }
            "usb" | "w29-usb" | "w29_usb" | "w29_upper_sb" => {
                if enable {
                    self.w29_upper_lp = true;
                }
                self.w29_upper_sb = enable;
            }
            "mlp" | "w29-mlp" | "w29_mlp" | "w29_mid_lp" => {
                self.w29_mid_lp = enable;
            }
            "mpd2" | "w29-mpd2" | "w29_mpd2" | "w29_mid_pd2" => {
                self.w29_mid_pd2 = enable;
            }
            "s18c24" | "w29-s18c24" | "w29_s18c24" | "w29_s18_cuts24" => {
                self.w29_s18_cuts24 = enable;
            }
            "pppace" | "w29-pppace" | "w29_pppace" | "w29_pp_smart_pace" => {
                self.w29_pp_smart_pace = enable;
            }
            "pp3" | "w29-pp3" | "w29_pp3" => {
                self.w29_s18_cuts24 = enable;
                self.w29_pp_smart_pace = enable;
                self.w29_s18_fast_cpu = enable;
            }
            "wide" | "p1-wide" | "w27-p1-wide" | "w27_p1_wide" => {
                self.w27_p1_wide = enable;
            }
            "s76ff" | "w29-s76ff" | "w29_s76ff" | "w29_s76_failfirst" => {
                self.w29_s76_failfirst = enable;
            }
            "lps18" | "w29-lps18" | "w29_lps18" | "w29_lp_s18_deep" => {
                self.w29_lp_s18_deep = enable;
            }
            "ck512" | "w29-ck512" | "w29_ck512" | "w29_coker_512" => {
                self.w29_coker_512 = enable;
            }
            "bbck" | "w29-bbck" | "w29_bbck" | "w29_bb_coker_fast" => {
                self.w29_bb_coker_fast = enable;
            }
            "bbc3" | "w29-bbc3" | "w29_bbc3" | "w29_bb_fib64_moat" => {
                self.w29_bb_fib64_moat = enable;
            }
            "bbs18" | "w29-bbs18" | "w29_bbs18" | "w29_bb_s18_deep" => {
                self.w29_bb_s18_deep = enable;
            }
            "s18fp" | "w29-s18fp" | "w29_s18fp" | "w29_s18_fixpoint" => {
                self.w29_s18_fixpoint = enable;
            }
            "s18fp3" | "w29-s18fp3" | "w29_s18fp3" | "w29_s18_fixpoint3" => {
                self.w29_s18_fixpoint3 = enable;
            }
            "s18fpl" | "w29-s18fpl" | "w29_s18fpl" | "w29_s18_fixpoint_lean" => {
                self.w29_s18_fixpoint_lean = enable;
            }
            "s18hb" | "w29-s18hb" | "w29_s18hb" | "w29_s18_high_budget" => {
                self.w29_s18_high_budget = enable;
            }
            "s18inh" | "w29-s18inh" | "w29_s18inh" | "w29_s18_inherit" => {
                self.w29_s18_inherit = enable;
            }
            "sb2" | "w29-sb2" | "w29_sb2" | "w29_upper_sb2" => {
                self.w29_upper_sb2 = enable;
            }
            "r2b" | "w28-r2b" | "w28_r2b" => {
                self.w28_r2b_replay = enable;
            }
            "r3a" | "w28-r3a" | "w28_r3a" => {
                self.w28_r3a_col2 = enable;
            }
            "r3b" | "w28-r3b" | "w28_r3b" => {
                self.w28_r3b_coset = enable;
            }
            "r3" | "w28-r3" | "w28_r3" => {
                self.w28_r3a_col2 = enable;
                self.w28_r3b_coset = enable;
            }
            "sym" | "symcanon" | "w26-sym" | "w26_sym" | "w26-symcanon" | "w26_sym_canon" => {
                self.w26_sym_canon = enable;
            }
            _ => return false,
        }
        true
    }

    /// Longest-alias `w30-auto[(+|-)<alias>]*` override grammar (preserves hyphenated aliases such as
    /// `w29-bbvec` and `p1-wide`, and the exact user order). Returns `None` on an unknown alias or malformed tail.
    pub fn w30_auto_modifiers(token: &str) -> Option<Vec<(bool, String)>> {
        let mut tail = token
            .strip_prefix("w30-auto")
            .or_else(|| token.strip_prefix("w30_auto"))?;
        let mut result = Vec::new();
        while !tail.is_empty() {
            let enable = match tail.as_bytes()[0] {
                b'+' => true,
                b'-' => false,
                _ => return None,
            };
            let body = &tail[1..];
            let mut end = body.find('+').unwrap_or(body.len());
            loop {
                let name = body[..end].trim();
                if name.is_empty() {
                    return None;
                }
                let mut probe = Self::default();
                if probe.apply_w30_modifier(enable, name) {
                    result.push((enable, name.to_string()));
                    tail = &body[end..];
                    break;
                }
                end = body[..end].rfind('-')?;
            }
        }
        Some(result)
    }

    /// `w30-auto` resolution: class profile, then user `+alias`/`-alias` overrides replayed in exact
    /// left-to-right order (`apply_w30_modifier`).
    pub fn w30_auto_resolve(token: &str, facts: Option<W30AutoFacts>, cutoff: usize) -> Option<Self> {
        let mods = Self::w30_auto_modifiers(token)?;
        let class = W30AutoFacts::class(facts, cutoff);
        let mut f = Self::from_protocol_token("w28-base")?;
        let profile: Vec<&str> = match class {
            W30_CLASS_W6 => {
                if cutoff >= 36 {
                    // Wave 4 `[CODE-W4-2]`: `w <= 6` high-`W` (`W >= 36`) `+s18fp+w6wf` on top of
                    // `AUTO_ORB` (`-45%` N / `0.894x` wall vs `AUTO_ORB` on `bb_2880 W=38`, `logs/code_w4_2_bb2880_probe.log`).
                    W30_AUTO_COMMON
                        .split('+')
                        .chain(["bb620a8", "s18fp", "w6wf"])
                        .collect()
                } else {
                    W30_AUTO_COMMON
                        .split('+')
                        .chain(["bb620a8"])
                        .collect()
                }
            }
            W30_CLASS_LP_FULL4CYC | W30_CLASS_WIDE => W30_AUTO_COMMON
                .split('+')
                .chain(["w4n2ortho"])
                .collect(),
            W30_CLASS_HIW => W30_AUTO_COMMON
                .split('+')
                .chain(["w4n2ortho", "w5n1hiw"])
                .collect(),
            _ => W30_AUTO_FALLBACK.split('+').collect(),
        };
        for p in profile {
            if !f.apply_w30_modifier(true, p) {
                return None;
            }
        }
        for (enable, name) in &mods {
            if !f.apply_w30_modifier(*enable, name.as_str()) {
                return None;
            }
        }
        f.w30_auto = true;
        f.w30_auto_class = class;
        Some(f)
    }
}

impl W6Flags {
    /// Unified producer/consumer predicate (`#107` audit fix): true whenever `B_2`-avoiding
    /// `D2` rebucketing (`s18_avoid_b2`) is enabled (`+ppb2av`/`+pportho`/`+w4n2ortho`/`+w4n2`).
    #[inline(always)]
    pub const fn pp5_b2av_active(&self) -> bool {
        self.w29_pp5_b2av || self.w4_n2_fixortho || self.w4_n2_fixdeep
    }

    /// Returns `true` iff any Wave-35 bounds engine toggle (`w35_bounds_bridge`) is explicitly set.
    #[inline]
    pub const fn any_w35_bounds(&self) -> bool {
        self.w35_coker_bank
            || self.w35_aut_ply
            || self.w35_mitm_tail
            || self.w35_cdcl_xor_leaf
            || self.w35_hypermoat
            || self.w35_graph_tjoin
            || self.w35_local_tile
            || self.w35_qmitm
            || self.w35_pack_k
            || self.w35_prefix_dom
            || self.w35_cg_bank
            || self.w35_a2_ref
            || self.w35_coset12
            || self.w35_spd60
            || self.w35_box_dual
            || self.w35_coker60
            || self.w35_rc_cascade
            || self.w35_bd512
            || self.w35_orbit_parity
    }

    /// Parse tournament protocol tokens (`w6-a`..`w6-g`, `w6-bd`, `w6-abdeg`, `w6-all`,
    /// `p_search_w6`, `p_alg_w6`, `p_best_w6`). Returns `None` for legacy/non-W6 tokens.
    pub fn from_protocol_token(tok: &str) -> Option<Self> {
        let t = tok.trim().to_ascii_lowercase();
        // `w30j` `w30-auto`: provisional (unresolved => Fallback profile + user overrides) parse.
        // The structural router re-resolves it in `protocols/mod.rs` once `H_X` facts are known.
        if t.starts_with("w30-auto") || t.starts_with("w30_auto") {
            return Self::w30_auto_resolve(&t, None, 0);
        }
        // Composable additive route modifiers (`#373`, `wave27_turnkey_impl_spec.md §0.1`):
        // lets ONE frozen fat-LTO+PGO binary evaluate all 64 `(R1..R3, P2a..P2c)` combinations
        // (e.g., `w27-base+r1+r3`, `w27-base+r1+r2+r3+p2a+p2b+p2c`) with ZERO rebuilds!
        if t.contains('+') {
            let mut parts = t.split('+').map(str::trim);
            let head = parts.next()?;
            let is_w28_head = head.starts_with("w28")
                || head.starts_with("w29")
                || head.starts_with("p_best_w28")
                || head.starts_with("p-best-w28")
                || head.starts_with("p_best_w29")
                || head.starts_with("p-best-w29");
            let mut f = Self::from_protocol_token(head)?;
            let mut saw_mod = false;
            for m in parts {
                saw_mod = true;
                match m {
                    "r1" if is_w28_head => {
                        f.w28_r1_pp1 = true;
                        f.w28_r1_rc_block = true;
                    }
                    "r1norc" if is_w28_head => {
                        f.w28_r1_pp1 = true;
                        f.w28_r1_rc_block = false;
                    }
                    "r2" if is_w28_head => {
                        f.w28_r2a_branch = true;
                        f.w28_r2b_replay = true;
                    }
                    "r2a" if is_w28_head => f.w28_r2a_branch = true,
                    "r2b" if is_w28_head => f.w28_r2b_replay = true,
                    "r3" if is_w28_head => {
                        f.w28_r3a_col2 = true;
                        f.w28_r3b_coset = true;
                    }
                    "r3a" if is_w28_head => f.w28_r3a_col2 = true,
                    "r3b" if is_w28_head => f.w28_r3b_coset = true,
                    "w28-r1" | "w28_r1" => {
                        f.w28_r1_pp1 = true;
                        f.w28_r1_rc_block = true;
                    }
                    "w28-r1-norc" | "w28_r1_norc" => {
                        f.w28_r1_pp1 = true;
                        f.w28_r1_rc_block = false;
                    }
                    "w28-r2" | "w28_r2" => {
                        f.w28_r2a_branch = true;
                        f.w28_r2b_replay = true;
                    }
                    "w28-r2a" | "w28_r2a" => f.w28_r2a_branch = true,
                    "w28-r2b" | "w28_r2b" => f.w28_r2b_replay = true,
                    "w28-r3" | "w28_r3" => {
                        f.w28_r3a_col2 = true;
                        f.w28_r3b_coset = true;
                    }
                    "w28-r3a" | "w28_r3a" => f.w28_r3a_col2 = true,
                    "w28-r3b" | "w28_r3b" => f.w28_r3b_coset = true,
                    "w28-symfast" | "w28_symfast" | "symfast" => f.w28_sym_fast = true,
                    "w28-m180" | "w28_m180" | "unclamp-m180" => f.w28_unclamp_m180 = true,
                    "w9g24" | "w28-w9g24" | "w28_w9g24" | "unclamp-w9" => f.w28_unclamp_w9 = true,
                    "pd2" | "w24a-pd2" | "w24a_pd2" | "probe-d2" => f.w24a_probe_d2 = true,
                    "w29r1" | "w29-r1" | "w29_r1" => {
                        f.w29_r1_pp1 = true;
                        f.w29_r1_rc_block = true;
                    }
                    "w29r1norc" | "w29-r1-norc" | "w29_r1_norc" => {
                        f.w29_r1_pp1 = true;
                        f.w29_r1_rc_block = false;
                    }
                    "fa3" | "fasta3" | "fast-a3" | "fast_a3" | "w29-fa3" | "w29_fast_a3" => {
                        f.w29_fast_a3 = true;
                    }
                    "s2p" | "stage2-pace" | "stage2_pace" | "w29-s2p" | "w29_stage2_pace" => {
                        f.w29_stage2_pace = true;
                    }
                    "hop1" | "w29-hop1" | "w29_hop1" => {
                        f.w29_r1_hop1 = true;
                    }
                    "zchild" | "zero-child" | "w29-zchild" | "w29_zchild" => {
                        f.w29_r1_zero_child_pivots = true;
                    }
                    "minb10" | "w29-minb10" | "w29_minb10" => {
                        f.w29_r1_min_b10 = true;
                    }
                    "w7" | "w29-w7" | "w29_w7" => {
                        f.w29_r1_w7_only = true;
                    }
                    "pp1d4" | "w29-pp1d4" | "w29_pp1_tight_d4" => {
                        f.w29_pp1_tight_d4 = true;
                    }
                    "cpiv" | "pp1pace" | "w29-cpiv" | "w29_child_piv_pace" => {
                        f.w29_child_piv_pace = true;
                    }
                    "prepp1" | "w29-prepp1" | "w29_pre_d2_screen" => {
                        f.w29_pre_d2_screen = true;
                    }
                    "r128" | "w29-r128" | "w29_r128" | "w29_replay_128" => {
                        f.w29_replay_128 = true;
                    }
                    "s24m" | "w29-s24m" | "w29_s24m" | "w29_s24_modern" => {
                        f.w29_s24_modern = true;
                    }
                    "ulp" | "w29-ulp" | "w29_ulp" | "w29_upper_lp" => {
                        f.w29_upper_lp = true;
                    }
                    "usb" | "w29-usb" | "w29_usb" | "w29_upper_sb" => {
                        f.w29_upper_lp = true;
                        f.w29_upper_sb = true;
                    }
                    "s76ff" | "w29-s76ff" | "w29_s76ff" | "w29_s76_failfirst" => {
                        f.w29_s76_failfirst = true;
                    }
                    "s18inh" | "w29-s18inh" | "w29_s18inh" | "w29_s18_inherit" => {
                        f.w29_s18_inherit = true;
                    }
                    "a3pm" | "w29-a3pm" | "w29_a3pm" | "w29_a3_pack_mitm" => {
                        f.w29_a3_pack_mitm = true;
                    }
                    "r4hp" | "w29-r4hp" | "w29_r4hp" | "w29_rank4_hyperplane" => {
                        f.w29_rank4_hyperplane = true;
                    }
                    "a5hd" | "w29-a5hd" | "w29_a5hd" | "w29_a5_highdeg" => {
                        f.w29_a5_highdeg = true;
                    }
                    "s18fp" | "w29-s18fp" | "w29_s18fp" | "w29_s18_fixpoint" => {
                        f.w29_s18_fixpoint = true;
                    }
                    "s24p" | "w29-s24p" | "w29_s24p" | "w29_s24_paced" => {
                        f.w29_s24_paced = true;
                    }
                    "p84" | "pow84" | "w29-p84" | "w29_pow150_84" => {
                        f.w29_pow150_84 = true;
                    }
                    "upd2" | "w29-upd2" | "w29_upd2" | "w29_upper_pd2" => {
                        f.w29_upper_pd2 = true;
                    }
                    "mlp" | "w29-mlp" | "w29_mlp" | "w29_mid_lp" => {
                        f.w29_mid_lp = true;
                    }
                    "pd2p" | "w29-pd2p" | "w29_pd2p" | "w29_probe_d2_paced" => {
                        f.w29_probe_d2_paced = true;
                    }
                    "c2b6" | "w29-c2b6" | "w29_c2b6" | "w29_c2_bridge6" => {
                        f.w29_c2_bridge6 = true;
                    }
                    "ck512" | "w29-ck512" | "w29_ck512" | "w29_coker_512" => {
                        f.w29_coker_512 = true;
                    }
                    "s11b4" | "w29-s11b4" | "w29_s11b4" | "w29_s11b_gap4" => {
                        f.w29_s11b_gap4 = true;
                    }
                    "s11b6" | "w29-s11b6" | "w29_s11b6" | "w29_s11b_gap6" => {
                        f.w29_s11b_gap6 = true;
                    }
                    "mpd2" | "w29-mpd2" | "w29_mpd2" | "w29_mid_pd2" => {
                        f.w29_mid_pd2 = true;
                    }
                    "s512c" | "w29-s512c" | "w29_s512c" | "w29_s512_s40c_3r" => {
                        f.w29_s512_s40c_3r = true;
                    }
                    "s18fp3" | "w29-s18fp3" | "w29_s18fp3" | "w29_s18_fixpoint3" => {
                        f.w29_s18_fixpoint3 = true;
                    }
                    "s18fpl" | "w29-s18fpl" | "w29_s18fpl" | "w29_s18_fixpoint_lean" => {
                        f.w29_s18_fixpoint_lean = true;
                    }
                    "s24t" | "w29-s24t" | "w29_s24t" | "w29_s24_trimmed" => {
                        f.w29_s24_trimmed = true;
                    }
                    "s18ep" | "w29-s18ep" | "w29_s18ep" | "w29_s18_early_prune" => {
                        f.w29_s18_early_prune = true;
                    }
                    "sb2" | "w29-sb2" | "w29_sb2" | "w29_upper_sb2" => {
                        f.w29_upper_sb2 = true;
                    }
                    "d4p" | "w29-d4p" | "w29_d4p" | "w29_d4_prescreen" => {
                        f.w29_d4_prescreen = true;
                    }
                    "s18hb" | "w29-s18hb" | "w29_s18hb" | "w29_s18_high_budget" => {
                        f.w29_s18_high_budget = true;
                    }
                    "w6wf" | "w29-w6wf" | "w29_w6wf" => {
                        f.w29_s81_wf_w6 = true;
                    }
                    "lps18" | "w29-lps18" | "w29_lps18" => {
                        f.w29_lp_s18_deep = true;
                    }
                    "ulplp" | "w29-ulplp" | "w29_ulplp" => {
                        f.w29_upper_lp_w24 = true;
                    }
                    "ppmoat" | "w29-ppmoat" | "w29_ppmoat" | "w29_pp_moat" => {
                        f.w29_pp_moat = true;
                    }
                    "ppnolock" | "w29-ppnolock" | "w29_ppnolock" => {
                        f.w29_pp_moat = true;
                        f.w29_pp_moat_nolock = true;
                    }
                    "ppd4" | "w29-ppd4" | "w29_ppd4" => {
                        f.w29_pp_moat = true;
                        f.w29_pp_moat_d4only = true;
                    }
                    "ppfib" | "w29-ppfib" | "w29_ppfib" => {
                        f.w29_pp_moat = true;
                        f.w29_pp_moat_fib = true;
                    }
                    "bbc" | "w29-bbc" | "w29_bbc" | "w29_bb_canon" => {
                        f.w29_bb_canon = true;
                    }
                    "bbc2" | "w29-bbc2" | "w29_bbc2" | "w29_bb_quot_coset" => {
                        f.w29_bb_quot_coset = true;
                    }
                    "lpprice" | "w29-lpprice" | "w29_lpprice" | "w29_lp_price" => {
                        f.w29_lp_price = true;
                    }
                    "lpschur" | "w29-lpschur" | "w29_lpschur" | "w29_lp_schur" => {
                        f.w29_lp_price = true;
                        f.w29_lp_schur = true;
                    }
                    "lpbr" | "w29-lpbr" | "w29_lpbr" | "w29_lp_branch" => {
                        f.w29_lp_price = true;
                        f.w29_lp_branch = true;
                    }
                    "lpseed6" | "w29-lpseed6" | "w29_lpseed6" | "w29_lp_seed6" => {
                        f.w29_lp_price = true;
                        f.w29_lp_seed6 = true;
                    }
                    "lpcomp" | "w29-lpcomp" | "w29_lpcomp" | "w29_lp_compose" => {
                        f.w29_lp_price = true;
                        f.w29_lp_compose = true;
                    }
                    "lpck" | "w29-lpck" | "w29_lpck" | "w29_lp_coker_fast" => {
                        f.w29_lp_coker_fast = true;
                    }
                    "lpbrw6" | "w29-lpbrw6" | "w29_lpbrw6" | "w29_lp_branch_w6" => {
                        f.w29_lp_branch_w6 = true;
                    }
                    "lpbrwide" | "w29-lpbrwide" | "w29_lpbrwide" | "w29_lp_branch_wide" => {
                        f.w29_lp_branch_wide = true;
                    }
                    "lpd4zmm" | "w29-lpd4zmm" | "w29_lpd4zmm" | "w29_d4_zmm12" => {
                        f.w29_d4_zmm12 = true;
                    }
                    "pp2radar" | "w29-pp2radar" | "w29_pp2radar" | "w29_pp2_radar" => {
                        f.w29_pp_moat = true;
                        f.w29_pp2_radar = true;
                    }
                    "pp2s87" | "w29-pp2s87" | "w29_pp2s87" | "w29_pp2_s87" => {
                        f.w29_pp_moat = true;
                        f.w29_pp2_s87 = true;
                    }
                    "pp2branch" | "w29-pp2branch" | "w29_pp2branch" | "w29_pp2_branch" => {
                        f.w29_pp_moat = true;
                        f.w29_pp2_branch = true;
                    }
                    "pp2" | "pp2all" | "w29-pp2" | "w29_pp2" => {
                        f.w29_pp_moat = true;
                        f.w29_pp2_radar = true;
                        f.w29_pp2_s87 = true;
                        f.w29_pp2_branch = true;
                    }
                    "bbcpu" | "w29-bbcpu" | "w29_bbcpu" | "w29_bb_wide_s18" => {
                        f.w29_bb_wide_s18 = true;
                    }
                    "bbs18" | "w29-bbs18" | "w29_bbs18" | "w29_bb_s18_deep" => {
                        f.w29_bb_s18_deep = true;
                    }
                    "bbc4" | "w29-bbc4" | "w29_bbc4" => {
                        f.w29_bb_wide_s18 = true;
                        f.w29_bb_s18_deep = true;
                    }
                    "bbc3" | "w29-bbc3" | "w29_bbc3" | "w29_bb_fib64_moat" => {
                        f.w29_bb_fib64_moat = true;
                    }
                    "bbbr" | "w29-bbbr" | "w29_bbbr" | "w29_bb_branch" => {
                        f.w29_bb_branch = true;
                    }
                    "bbck" | "w29-bbck" | "w29_bbck" | "w29_bb_coker_fast" => {
                        f.w29_bb_coker_fast = true;
                    }
                    "bbc5" | "w29-bbc5" | "w29_bbc5" => {
                        f.w29_bb_branch = true;
                        f.w29_bb_coker_fast = true;
                    }
                    "bbschur" | "w29-bbschur" | "w29_bbschur" | "w29_bb_fib_schur" => {
                        f.w29_bb_fib_schur = true;
                    }
                    "bbs76fb" | "w29-bbs76fb" | "w29_bbs76fb" | "w29_bb_s76_fallback" => {
                        f.w29_bb_s76_fallback = true;
                    }
                    "bbs76full" | "w29-bbs76full" | "w29_bbs76full" | "w29_bb_s76_full" => {
                        f.w29_bb_s76_full = true;
                    }
                    "bbc6" | "w29-bbc6" | "w29_bbc6" => {
                        f.w29_bb_fib_schur = true;
                        f.w29_bb_s76_fallback = true;
                    }
                    "bba3d2" | "w29-bba3d2" | "w29_bba3d2" | "w29_bb_a3_d2" => {
                        f.w29_bb_a3_d2 = true;
                    }
                    "s18c24" | "w29-s18c24" | "w29_s18c24" | "w29_s18_cuts24" => {
                        f.w29_s18_cuts24 = true;
                    }
                    "pppace" | "w29-pppace" | "w29_pppace" | "w29_pp_smart_pace" => {
                        f.w29_pp_smart_pace = true;
                    }
                    "s18fast" | "w29-s18fast" | "w29_s18fast" | "w29_s18_fast_cpu" => {
                        f.w29_s18_fast_cpu = true;
                    }
                    "ppw28" | "w29-ppw28" | "w29_ppw28" | "w29_pp_wide28" => {
                        f.w29_pp_wide28 = true;
                    }
                    "pp3" | "w29-pp3" | "w29_pp3" => {
                        f.w29_s18_cuts24 = true;
                        f.w29_pp_smart_pace = true;
                        f.w29_s18_fast_cpu = true;
                    }
                    "bbvec" | "w29-bbvec" | "w29_bbvec" | "w29_bb_s18_vec" => {
                        f.w29_bb_s18_vec = true;
                    }
                    "bb620a8" | "w29-bb620a8" | "w29_bb620a8" | "w29_bb_full_trans_a8" => {
                        f.w29_bb_full_trans_a8 = true;
                    }
                    "pw2k2" | "w29-pw2k2" | "w29_pw2k2" | "w29_s18_pw2_k2" => {
                        f.w29_s18_pw2_k2 = true;
                    }
                    "s18zca2" | "w29-s18zca2" | "w29_s18zca2" | "w29_pp4_zca2" => {
                        f.w29_pp4_zca2 = true;
                    }
                    "s18fdeg" | "w29-s18fdeg" | "w29_s18fdeg" | "w29_pp4_fdeg" => {
                        f.w29_pp4_fdeg = true;
                    }
                    "s18emit" | "w29-s18emit" | "w29_s18emit" | "w29_pp4_emit" => {
                        f.w29_pp4_emit = true;
                    }
                    "pp4cpu" | "w29-pp4cpu" | "w29_pp4cpu" => {
                        f.w29_pp4_zca2 = true;
                        f.w29_pp4_fdeg = true;
                        f.w29_pp4_emit = true;
                    }
                    "s18dscat" | "w29-s18dscat" | "w29_s18dscat" | "w29_pp4_dscat" => {
                        f.w29_pp4_dscat = true;
                    }
                    "s18d8" | "w29-s18d8" | "w29_s18d8" | "w29_pp4_d8" => {
                        f.w29_pp4_d8 = true;
                    }
                    "pp4" | "w29-pp4" | "w29_pp4" => {
                        f.w29_pp4_zca2 = true;
                        f.w29_pp4_fdeg = true;
                        f.w29_pp4_emit = true;
                        f.w29_pp4_dscat = true;
                        f.w29_pp4_d8 = true;
                    }
                    "w6wfpace" | "w29-w6wfpace" | "w29_w6wfpace" | "w29_w6_wf_pace" => {
                        f.w29_w6_wf_pace = true;
                    }
                    "d2zmm" | "w29-d2zmm" | "w29_d2zmm" | "w29_d2_dw12_g2first" => {
                        f.w29_d2_dw12_g2first = true;
                    }
                    "bb11cpu" | "w29-bb11cpu" | "w29_bb11cpu" | "w29_bb11_cpu_pack" => {
                        f.w29_bb11_cpu_pack = true;
                    }
                    "ppb2av" | "w29-ppb2av" | "w29_ppb2av" | "w29_pp5_b2av" => {
                        f.w29_pp5_b2av = true;
                    }
                    "pportho" | "w29-pportho" | "w29_pportho" | "w29_pp5_ortho" => {
                        f.w29_pp5_b2av = true;
                        f.w29_pp5_ortho = true;
                    }
                    "ppstall" | "w29-ppstall" | "w29_ppstall" | "w29_pp5_stall" => {
                        f.w29_pp5_b2av = true;
                        f.w29_pp5_ortho = true;
                        f.w29_pp5_stall = true;
                    }
                    "s18cpu5" | "w29-s18cpu5" | "w29_s18cpu5" | "w29_pp5_s18cpu" => {
                        f.w29_pp5_s18cpu = true;
                    }
                    "pp5" | "w29-pp5" | "w29_pp5" => {
                        f.w29_pp5_b2av = true;
                        f.w29_pp5_ortho = true;
                        f.w29_pp5_s18cpu = true;
                    }
                    "lpbrres" | "w29-lpbrres" | "w29_lpbrres" | "w29_lp_branch_res" => {
                        f.w29_lp_branch_res = true;
                    }
                    "lpupd2" | "w29-lpupd2" | "w29_lpupd2" | "w29_upper_pd2_w10" => {
                        f.w29_upper_pd2 = true;
                        f.w29_upper_pd2_w10 = true;
                    }
                    "lpckk2" | "w29-lpckk2" | "w29_lpckk2" | "w29_lp_coker_k2" => {
                        f.w29_lp_coker_k2 = true;
                    }
                    "bb620sb" | "w29-bb620sb" | "w29_bb620sb" | "w29_bb_upper_sb" => {
                        f.w29_bb_upper_sb = true;
                    }
                    "bbpd2p" | "w29-bbpd2p" | "w29_bbpd2p" | "w29_bb_pd2_paced" => {
                        f.w29_bb_pd2_paced = true;
                    }
                    "bbs18g24" | "w29-bbs18g24" | "w29_bbs18g24" | "w29_bb_s18_g24" => {
                        f.w29_bb_s18_g24 = true;
                    }
                    "bb12" | "w29-bb12" | "w29_bb12" => {
                        f.w29_bb_upper_sb = true;
                        f.w29_bb_pd2_paced = true;
                        f.w29_bb_s18_g24 = true;
                    }
                    "bb13cpu" | "w29-bb13cpu" | "w29_bb13cpu" | "w29_bb13_cpu" => {
                        f.w29_bb13_cpu = true;
                    }
                    "bbd4zmm" | "w29-bbd4zmm" | "w29_bbd4zmm" | "w29_bb_d4_wide_zmm" => {
                        f.w29_bb_d4_wide_zmm = true;
                    }
                    "lps18g20" | "w29-lps18g20" | "w29_lps18g20" | "w29_lp_s18_g20" => {
                        f.w29_lp_s18_g20 = true;
                    }
                    "lpck512" | "w29-lpck512" | "w29_lpck512" | "w29_lp_coker_512" => {
                        f.w29_lp_coker_512 = true;
                    }
                    "lps76w10" | "w29-lps76w10" | "w29_lps76w10" | "w29_lp_s76_w10" => {
                        f.w29_lp_s76_w10 = true;
                    }
                    "lp6" | "w29-lp6" | "w29_lp6" => {
                        f.w29_lp_s18_g20 = true;
                        f.w29_lp_coker_512 = true;
                        f.w29_lp_s76_w10 = true;
                    }
                    "s18tr512" | "w29-s18tr512" | "w29_s18tr512" | "w29_pp6_tr512" => {
                        f.w29_pp6_tr512 = true;
                    }
                    "pw4k4" | "w29-pw4k4" | "w29_pw4k4" | "w29_pp6_pw4k4" => {
                        f.w29_pp6_pw4k4 = true;
                    }
                    "pppd2" | "w29-pppd2" | "w29_pppd2" | "w29_pp6_pd2" => {
                        f.w29_pp6_pd2 = true;
                    }
                    "pp6" | "w29-pp6" | "w29_pp6" => {
                        f.w29_pp6_tr512 = true;
                        f.w29_pp6_pw4k4 = true;
                        f.w29_pp6_pd2 = true;
                    }
                    "g6rc" | "w30-g6rc" | "w30_g6rc" => {
                        f.w30_g6rc = true;
                    }
                    "g6sc" | "w30-g6sc" | "w30_g6sc" => {
                        f.w30_g6rc = true;
                        f.w30_g6sc = true;
                    }
                    "s18peel" | "w30-s18peel" | "w30_s18_peel" => {
                        f.w30_s18_peel = true;
                    }
                    "w4n2ortho" | "w4-n2-ortho" | "w4_n2_fixortho" => {
                        f.w4_n2_fixortho = true;
                    }
                    "w4n2" | "w4-n2" | "w4_n2_fixdeep" => {
                        f.w4_n2_fixdeep = true;
                        f.w4_n2_fixortho = true;
                    }
                    "w5n1hiw" | "w5-n1-hiw" | "w5_n1_hiw" => {
                        f.w5_n1_hiw = true;
                    }
                    // W31-BOUNDS
                    "w31cs6b" | "w31-cs6b" | "w31-cluster-s6b" | "w31_cluster_s6b" => {
                        f.w31_cluster_s6b = true;
                    }
                    "w31rc4c" | "w31-rc4c" | "w31_rc4c" => {
                        f.w31_rc4c = true;
                    }
                    "w31mitm68" | "w31-mitm68" | "w31_mitm68" => {
                        f.w31_mitm68 = true;
                    }
                    "w31d4inh" | "w31-d4inh" | "w31-d4-inherit" | "w31_d4_inherit" => {
                        f.w31_d4_inherit = true;
                    }
                    "w31nogood" | "w31-nogood" | "w31_nogood" => {
                        f.w31_nogood = true;
                        f.a4_nogood = true;
                    }
                    "w31blossom" | "w31-blossom" | "w31_blossom" => {
                        f.w31_blossom = true;
                    }
                    "w31deepstab" | "w31-deepstab" | "w31-deep-stab" | "w31_deep_stab" => {
                        f.w31_deep_stab = true;
                    }
                    "w31ctail" | "w31-ctail" | "w31-clean-tail" | "w31_clean_tail" => {
                        f.w31_clean_tail = true;
                    }
                    "w31cdual" | "w31-cdual" | "w31-coset-dual" | "w31_coset_dual" => {
                        f.w31_coset_dual = true;
                    }
                    "w31ccanon" | "w31-ccanon" | "w31-coset-canon" | "w31_coset_canon" => {
                        f.w31_coset_canon = true;
                    }
                    "w31afftail" | "w31-afftail" | "w31-aff-tail" | "w31_aff_tail" => {
                        f.w31_aff_tail = true;
                    }
                    "w31capcover" | "w31-capcover" | "w31-cap-cover" | "w31_cap_cover" => {
                        f.w31_cap_cover = true;
                    }
                    "w31rccasc" | "w31-rccasc" | "w31-rc-cascade" | "w31_rc_cascade" => {
                        f.w31_rc_cascade = true;
                    }
                    "w31affcore" | "w31-affcore" | "w31_affcore" => {
                        f.w31_affcore = true;
                    }
                    "w31qbfs" | "w31-qbfs" | "w31-quot-bfs" | "w31_quot_bfs" => {
                        f.w31_quot_bfs = true;
                    }
                    // W32-BOUNDS
                    "w32fastrc" | "w32-fastrc" | "w32-fast-rc" | "w32_fast_rc" => {
                        f.w32_fast_rc = true;
                    }
                    "w32bank" | "w32-bank" | "w32-cut-bank" | "w32_cut_bank" => {
                        f.w32_cut_bank = true;
                    }
                    "w32bbsect" | "w32-bbsect" | "w32-bb-sectors" | "w32_bb_sectors" => {
                        f.w32_bb_sectors = true;
                    }
                    "w32qpair" | "w32-qpair" | "w32-fold-pairs" | "w32_fold_pairs" => {
                        f.w32_fold_pairs = true;
                    }
                    "w32eqflow" | "w32-eqflow" | "w32-eq-flow" | "w32_eq_flow" => {
                        f.w32_eq_flow = true;
                    }
                    "w32compsep" | "w32-compsep" | "w32-comp-sep" | "w32_comp_sep" => {
                        f.w32_comp_sep = true;
                    }
                    // === W33-BOUNDS ===
                    "w33mitm8" | "w33-mitm8" | "w33_mitm8" => {
                        f.w33_mitm8 = true;
                    }
                    "w33mitm2" | "w33-mitm2" | "w33_mitm2" => {
                        f.w33_mitm2 = true;
                    }
                    "w33lexorb" | "w33-lexorb" | "w33-lex-orbit" | "w33_lex_orb" | "w33lexaut"
                    | "w33-lexaut" => {
                        f.w33_lex_orb = true;
                    }
                    "w33lexstab" | "w33-lexstab" | "w33-lex-stab" | "w33_lex_stab" => {
                        f.w33_lex_stab = true;
                    }
                    "w33bzrref" | "w33-bzrref" | "w33-bz-rref" | "w33_bz_rref" => {
                        f.w33_bz_rref = true;
                    }
                    "w33dagnogood" | "w33-dagnogood" | "w33-dag-nogood" | "w33_dag_nogood" => {
                        f.w33_dag_nogood = true;
                        f.a4_nogood = true;
                    }
                    "w33cclique" | "w33-cclique" | "w33_cclique" | "w33cgclique"
                    | "w33-cg-clique" => {
                        f.w33_cclique = true;
                    }
                    // === W34-BOUNDS ===
                    "w34primal" | "w34-primal" | "w34-primal-isd" | "w34_primal_isd" => {
                        f.w34_primal_isd = true;
                    }
                    "w34pres18" | "w34-pres18" | "w34-pre-s18" | "w34_pre_s18" => {
                        f.w34_anc_d4 = true;
                        f.w34_cut_replay = true;
                    }
                    "w34ancd4" | "w34-ancd4" | "w34-anc-d4" | "w34_anc_d4" => {
                        f.w34_anc_d4 = true;
                    }
                    "w34cutreplay" | "w34-cutreplay" | "w34-cut-replay" | "w34_cut_replay" => {
                        f.w34_cut_replay = true;
                    }
                    "w34rcbranch" | "w34-rcbranch" | "w34-rc-branch" | "w34_rc_branch" => {
                        f.w34_rc_branch = true;
                    }
                    "w34d4pair" | "w34-d4pair" | "w34_d4pair" => {
                        f.w34_d4pair = true;
                    }
                    "w34fastrc2" | "w34-fastrc2" | "w34_fastrc2" => {
                        f.w34_fastrc2 = true;
                    }
                    "w34lowk" | "w34-lowk" | "w34-lowk-cut" | "w34_lowk" => {
                        f.w34_lowk = true;
                    }
                    // === W31-KERNEL ===
                    "w31v4simd" | "w31-v4-simd" | "w31_v4_simd" => {
                        f.w31_v4_simd = true;
                    }
                    "w31sparserw" | "w31-sparse-rw" | "w31_sparse_rw" => {
                        f.w31_sparse_rw = true;
                    }
                    "w31soaalign" | "w31-soa-align" | "w31_soa_align" => {
                        f.w31_soa_align = true;
                    }
                    "w31s512v4" | "w31-s18-512v4" | "w31_s18_512v4" => {
                        f.w31_s18_512v4 = true;
                    }
                    "w31panel" | "w31-s18-panel" | "w31_s18_panel" => {
                        f.w31_s18_panel = true;
                    }
                    "w31step25" | "w31-s18-step25" | "w31_s18_step25" => {
                        f.w31_s18_step25 = true;
                    }
                    "w31v4d2d4" | "w31-v4-d2d4" | "w31_v4_d2d4" => {
                        f.w31_v4_d2d4 = true;
                    }
                    "w31cokerv4" | "w31-coker-v4" | "w31_coker_v4" => {
                        f.w31_coker_v4 = true;
                    }
                    // === W32-KERNEL ===
                    "w32asymhom" | "w32-asym-hom" | "w32_asym_hom" => {
                        f.w32_asym_hom = true;
                    }
                    "w32hcutw" | "w32-hcut-wide" | "w32_hcut_wide" => {
                        f.w32_hcut_wide = true;
                    }
                    "w32wd2" | "w32-wide-d2" | "w32_wide_d2" => {
                        f.w32_wide_d2 = true;
                    }
                    "w32cutbr" | "w32-cut-branch" | "w32_cut_branch" => {
                        f.w32_cut_branch = true;
                    }
                    // === W33-KERNEL ===
                    "w33v4d2d4" | "w33-v4-d2d4" | "w33_v4_d2d4" => {
                        f.w33_v4_d2d4 = true;
                    }
                    "w33v4s18full" | "w33-v4-s18full" | "w33_v4_s18full" => {
                        f.w33_v4_s18full = true;
                    }
                    "w33v3fast" | "w33-v3-fast" | "w33_v3_fast" => {
                        f.w33_v3_fast = true;
                    }
                    // === W35-BOUNDS ===
                    "w35cokerbank" | "w35-coker-bank" | "w35_coker_bank" => {
                        f.w35_coker_bank = true;
                        f.w35_cg_bank = true;
                    }
                    "w35autply" | "w35-aut-ply" | "w35_aut_ply" => {
                        f.w35_aut_ply = true;
                    }
                    "w35mitmtail" | "w35-mitm-tail" | "w35_mitm_tail" => {
                        f.w35_mitm_tail = true;
                        f.w35_qmitm = true;
                    }
                    "w35hypermoat" | "w35-hypermoat" | "w35_hypermoat" => {
                        f.w35_hypermoat = true;
                    }
                    "w35tjoin" | "w35-tjoin" | "w35_tjoin" | "w35graphtjoin"
                    | "w35-graph-tjoin" => {
                        f.w35_graph_tjoin = true;
                    }
                    "w35tile" | "w35-tile" | "w35_tile" | "w35localtile" | "w35-local-tile" => {
                        f.w35_local_tile = true;
                    }
                    "w35qmitm" | "w35-qmitm" | "w35_qmitm" => {
                        f.w35_qmitm = true;
                    }
                    "w35packk" | "w35-packk" | "w35_packk" | "w35-pack-k" | "w35_pack_k" => {
                        f.w35_pack_k = true;
                    }
                    "w35prefixdom" | "w35-prefixdom" | "w35_prefixdom" | "w35-prefix-dom" => {
                        f.w35_prefix_dom = true;
                    }
                    "w35cgbank" | "w35-cgbank" | "w35_cgbank" | "w35-cg-bank" | "w35_cg_bank" => {
                        f.w35_cg_bank = true;
                    }
                    "w35a2" | "w35-a2" | "w35_a2" | "w35a2ref" | "w35-a2-ref" => {
                        f.w35_a2_ref = true;
                    }
                    "w35coset" | "w35-coset" | "w35_coset" | "w35coset12" | "w35-coset12" => {
                        f.w35_coset12 = true;
                    }
                    "w35cleanstrip" | "w35-cleanstrip" | "w35_cleanstrip" => {
                        f.w35_cleanstrip = true;
                    }
                    "w35spd60" | "w35-spd60" | "w35_spd60" => {
                        f.w35_spd60 = true;
                    }
                    "w35boxdual" | "w35-boxdual" | "w35_boxdual" | "w35-box-dual"
                    | "w35_box_dual" => {
                        f.w35_box_dual = true;
                    }
                    "w35coker60" | "w35-coker60" | "w35_coker60" => {
                        f.w35_coker60 = true;
                    }
                    "w35rccascade" | "w35-rccascade" | "w35_rccascade" | "w35-rc-cascade"
                    | "w35_rc_cascade" => {
                        f.w35_rc_cascade = true;
                    }
                    "w35bd512" | "w35-bd512" | "w35_bd512" | "w35-box-dual512"
                    | "w35_box_dual512" => {
                        f.w35_bd512 = true;
                    }
                    "w35orbitparity" | "w35-orbit-parity" | "w35_orbit_parity" | "w35orbit"
                    | "w35-orbit" | "w35_orbit" => {
                        f.w35_orbit_parity = true;
                    }
                    // === W35-KERNEL ===
                    "w35rcef" | "w35-lazy-rcef" | "w35_lazy_rcef" => {
                        f.w35_lazy_rcef = true;
                    }
                    "w35sb" | "w35-strong-branch" | "w35_strong_branch" => {
                        f.w35_strong_branch = true;
                    }
                    "w35sibfwd" | "w35-sibfwd" | "w35_sibfwd" | "w35-sib-fwd"
                    | "w35_sib_fwd" => {
                        f.w35_sib_fwd = true;
                    }
                    "w35strag" | "w35-straggler-esc" | "w35_straggler_esc" => {
                        f.w35_straggler_esc = true;
                    }
                    "w35cdcl" | "w35-cdcl-xor-leaf" | "w35_cdcl_xor_leaf" => {
                        f.w35_cdcl_xor_leaf = true;
                    }
                    "w35bandit" | "w35-bandit-coker" | "w35_bandit_coker" => {
                        f.w35_bandit_coker = true;
                    }
                    "r1" | "w26-r1" | "w26_r1" => f.w26_r1_quotient = true,
                    "r2" | "w26-r2" | "w26_r2" => f.w26_r2_s512_s40c = true,
                    "r3a" | "w26-r3a" | "w26_r3a" => f.w26_r3a_s87_5bin = true,
                    "r3b" | "w26-r3b" | "w26_r3b" => f.w26_r3b_free_par = true,
                    "r3" | "w26-r3" | "w26_r3" => {
                        f.w26_r3a_s87_5bin = true;
                        f.w26_r3b_free_par = true;
                    }
                    "sym" | "symcanon" | "w26-sym" | "w26_sym" | "w26-symcanon"
                    | "w26_sym_canon" => {
                        f.w26_sym_canon = true;
                    }
                    "p2a" | "w27-p2a" | "w27_p2a" => {
                        f.w20_s86_2stage = true;
                        f.w27_p2a_s86_warm = true;
                    }
                    "p2b" | "w27-p2b" | "w27_p2b" | "tjoin" | "w27-tjoin" | "w27_tjoin" => {
                        f.w27_p1_tjoin = true;
                    }
                    "p1" | "w27-p1" | "w27_p1" => {
                        f.w27_p1_tjoin = true;
                        f.w27_p1_wide = true;
                    }
                    "p2c" | "w27-p2c" | "w27_p2c" | "sf" | "shortforest" => {
                        f.w27_p2c_shortforest = true;
                    }
                    "wide" | "p1-wide" | "w27-p1-wide" | "w27_p1_wide" => {
                        f.w27_p1_wide = true;
                    }
                    "p3d" | "w27-p3d" | "w27_p3d" | "midceil" => {
                        f.w27_p3d_midceil = true;
                    }
                    "p3e" | "w27-p3e" | "w27_p3e" => {
                        f.w27_p3e_bz = true;
                    }
                    "lift4" | "w27-lift4" | "w27_lift4" => {
                        f.w27_lift4 = true;
                    }
                    _ => return None,
                }
            }
            return if saw_mod { Some(f) } else { None };
        }
        let mut f = Self::default();
        let set_w8_base = |f: &mut Self| {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.w8_turbo_d4 = true;
            f.w8_d4_hi_gap3 = true;
            f.w8_cluster_order = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
        };
        let set_w9_base = |f: &mut Self| {
            set_w8_base(f);
            f.w9_a8_frontier = true;
            f.w9_a11_2g = true;
            f.w9_ea_comp = true;
            f.w9_s18_fast = true;
            f.w9_s18_cut = true;
        };
        let set_w10_base = |f: &mut Self| {
            set_w9_base(f);
            f.w10_s20_f0 = true;
            f.w10_s20_f1 = true;
            f.w10_s20_gray = true;
        };
        let set_w12_s23t = |f: &mut Self| {
            set_w10_base(f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w11_s23 = true;
            f.w11_s23_s18 = true;
            f.w11_s24 = true;
            f.w12_s23_turbo = true;
        };
        let set_w12_base = |f: &mut Self| {
            set_w12_s23t(f);
            f.w12_s29_zero = true;
            f.w12_s30_1r = true;
        };
        let set_w13_base = |f: &mut Self| {
            set_w12_base(f);
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
        };
        let set_w14_base = |f: &mut Self| {
            set_w13_base(f);
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s42_full = true;
            f.w14_s23_skip_nod2 = true;
        };
        let set_w15_base = |f: &mut Self| {
            set_w14_base(f);
            f.w15_s40_fast = true;
            f.w15_s46 = true;
            f.w15_s47b = true;
            f.w15_s50 = true;
        };
        let set_w16_base = |f: &mut Self| {
            set_w15_base(f);
            f.w16_s46_unstarve = true;
            f.w16_s53a_expgap = true;
            f.w16_s47b_fast = true;
        };
        let set_w17_base = |f: &mut Self| {
            set_w16_base(f);
            f.w17_s53a_w8_only = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
        };
        let set_w191_base = |f: &mut Self| {
            // Wave 19.1 (`#884`): `w19-fast` + `W19.1-CPU-1..2` (`vpxorq zmm` + `PivotRow512` +
            // `MAX_NULL = 12` break) + `#877/#878/#880` (`anchor_site == 0` `c_0` pin, `!a8_protect`
            // on `w >= 8`, `max_row >= 8` guard on `w19_r1_b2`/`fast_probe`, `w18_2_mid_gap = false`).
            set_w17_base(f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_r1_sbp = true;
            f.w18_r2_projbz = true;
            f.w18_adaptive = true;
            f.w18_2_s76_fast = true;
            f.w18_2_lean_coker = true;
            f.w18_2_mid_gap = false;
            f.w19_cpu_opt = true;
            f.w19_s76_fast2 = true;
            f.w19_homdisj_k32 = true;
            f.w19_r1_b2 = true;
            f.w19_coker_n512 = true;
        };
        let set_w20_core = |f: &mut Self| {
            // Wave 20 (`#925`): `w191-fast` + `W20-CPU-1/1d/1e/2/4b/5` + `W20-S81` (`S81-WF`) +
            // `W20-A1/S87` (`4 ns` `O(M)` DP + `S87-Lock`/`TopB` + `#[cold]` `Astra-CPM`) +
            // `W20-A2` (Two-Tier `S6b`+`W18-R1` odd-`W` fix) + `W20-A3` (`~12 ns` parity hyperplane) +
            // `W20-C1c/C1f` + `a11.rs` `w <= 6` 3-plaquette sums (`100%` `nodes(T) == nodes(1)`!).
            set_w191_base(f);
            f.w20_cpu_opt = true;
            f.w20_s81_wf = true;
            f.w20_s87_parity = true;
            f.w20_a2_s6b = true;
            f.w20_a3_parrow = true;
            f.w20_c1_opt = true;
            f.w20_a11_tri = true;
        };
        let set_w21_clean = |f: &mut Self| {
            // Wave 21 (`#986`): `w20-core` + `W21-CPU-0a/b/c/d` + `W21-CPU-2` + `W21-CPU-3` (`NUMA96`) +
            // `W21-A4a` (`nullity == 0` Type-I) + `#968` `mod.rs` fixpoint (`100%` W6–W20 legacy parity!).
            set_w20_core(f);
            f.w21_clean_cpu = true;
        };
        let set_w22_base = |f: &mut Self| {
            // Wave 22 (`Cond W21-FIX-1`): rebased on fixed `w21-clean` (`w21_inc_b2 = false`).
            set_w21_clean(f);
        };
        let set_p_best_w22 = |f: &mut Self| {
            set_w22_base(f);
            f.w22_l1_hybrid = true;
            f.w22_s92_tie = true;
            f.w22_a8_sym = true;
        };
        let set_w23_cpu = |f: &mut Self| {
            set_p_best_w22(f);
            f.w22b_cpu = true;
            f.w23_cpu = true;
        };
        if matches!(t.as_str(), "w22b-cpu" | "w22b_cpu") {
            set_p_best_w22(&mut f);
            f.w22b_cpu = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w23-cpu" | "w23_cpu" | "w23-cpu-v2" | "w23_cpu_v2"
        ) {
            set_w23_cpu(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-c1" | "w24a_c1") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-c12" | "w24a_c12") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 8;
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-g24" | "w24a_g24") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-g32" | "w24a_g32") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 36;
            f.w24a_c1_att = 128;
            f.w24a_c2_bridge = 16;
            f.w24a_s18_gap = 32;
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-g40" | "w24a_g40") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 44;
            f.w24a_c1_att = 160;
            f.w24a_c2_bridge = 20;
            f.w24a_s18_gap = 40;
            return Some(f);
        }
        if matches!(t.as_str(), "w24a-g24-p" | "w24a_g24_p") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w24a_probe_d2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-g20" | "w24b_g20") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 10;
            f.w24a_s18_gap = 20;
            f.w24b_s18_pace = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-g22" | "w24b_g22") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 11;
            f.w24a_s18_gap = 22;
            f.w24b_s18_pace = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-g24-pace" | "w24b_g24_pace") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w24b_s18_pace = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-b1" | "w24b_b1") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w24b_s76_cliff = 8;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-c12-b1" | "w24b_c12_b1") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 8;
            f.w24b_s76_cliff = 8;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-full" | "w24b_full") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w24b_s18_pace = true;
            f.w24b_s76_cliff = 8;
            return Some(f);
        }
        if matches!(t.as_str(), "w24b-full-c10" | "w24b_full_c10") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w24b_s18_pace = true;
            f.w24b_s76_cliff = 10;
            return Some(f);
        }
        // Wave 25 (`#151/#155/#156` + `#160/#161` live W24B calibration: keep full uncrippled `w24a-g24`
        // `4.14x -> 7.22x` node cut + monotone `POW_150` intact!):
        // `w25-cpu-fast` (100% bit-exact vs `w24a-g24`), `w25-a`, `w25-lift4`, `w25-b`, `w25-c` / `p_best_w25`.
        if matches!(t.as_str(), "w25-cpu-fast" | "w25_cpu_fast") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25-a" | "w25_a") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25_pace_v2 = true;
            f.w25_s76_v2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25-lift4" | "w25_lift4") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25_pace_v2 = true;
            f.w25_s76_v2 = true;
            f.w25_lift4 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25-b" | "w25_b") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25_pace_v2 = true;
            f.w25_s76_v2 = true;
            f.w25_lift4 = true;
            f.w25_strict_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25-c" | "w25_c" | "p_best_w25" | "p-best-w25") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25_pace_v2 = true;
            f.w25_s76_v2 = true;
            f.w25_lift4 = true;
            f.w25_strict_coset = true;
            f.w25_parent_d2_proj = true;
            return Some(f);
        }
        // Wave 25B (`#180/#184/#187` + `#201/#203/#204` clean `w24a-g24` rebase):
        // drop `w25_pace_v2`, `w25_s76_v2`, `w25_lift4`, `w25_parent_d2_proj`; keep `w25_strict_coset`!
        let set_w25b_base = |f: &mut Self| {
            set_w23_cpu(f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25_strict_coset = true;
            f.w25b_cpu = true;
        };
        if matches!(t.as_str(), "w25b-cpu" | "w25b_cpu") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25b_cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25b-g1" | "w25b_g1") {
            set_w25b_base(&mut f);
            f.w25b_a8_b2 = true;
            f.w25b_tri_sat = true;
            f.w25b_leaf_mitm = 1;
            f.w25b_mono_psi = 1;
            return Some(f);
        }
        if matches!(t.as_str(), "w25b-g2" | "w25b_g2") {
            set_w25b_base(&mut f);
            f.w25b_a8_b2 = true;
            f.w25b_tri_sat = true;
            f.w25b_leaf_mitm = 1;
            f.w25b_mono_psi = 1;
            f.w25b_family_cuts = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w25b-g3" | "w25b_g3" | "p_best_w25b" | "p-best-w25b"
        ) {
            set_w25b_base(&mut f);
            f.w25b_a8_b2 = true;
            f.w25b_tri_sat = true;
            f.w25b_leaf_mitm = 1;
            f.w25b_mono_psi = 1;
            f.w25b_family_cuts = true;
            f.w25b_s18_ceil = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25b-g3-b5" | "w25b_g3_b5") {
            set_w25b_base(&mut f);
            f.w25b_a8_b2 = true;
            f.w25b_tri_sat = true;
            f.w25b_leaf_mitm = 2;
            f.w25b_mono_psi = 1;
            f.w25b_family_cuts = true;
            f.w25b_s18_ceil = true;
            return Some(f);
        }
        // `W25-CPU-Deep-Final` (`#191/#206`): individual A/B sub-flags + combined `w25d-cpu` & `p_best_w25_final`!
        if matches!(t.as_str(), "w25d-m4" | "w25d_m4") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25b_cpu = true;
            f.w25d_m4_zmm16 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25d-m5" | "w25d_m5") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25b_cpu = true;
            f.w25d_m5_exact9 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25d-m6" | "w25d_m6") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25b_cpu = true;
            f.w25d_m6_d4j = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w25d-cpu" | "w25d_cpu") {
            set_w23_cpu(&mut f);
            f.w24a_c1_gap = 30;
            f.w24a_c1_att = 96;
            f.w24a_c2_bridge = 12;
            f.w24a_s18_gap = 24;
            f.w25_cpu = true;
            f.w25b_cpu = true;
            f.w25d_m4_zmm16 = true;
            f.w25d_m5_exact9 = true;
            f.w25d_m6_d4j = true;
            return Some(f);
        }
        let set_w25d_final = |f: &mut Self| {
            set_w25b_base(f);
            f.w25b_a8_b2 = true;
            f.w25b_tri_sat = true;
            f.w25b_leaf_mitm = 1;
            f.w25b_mono_psi = 0; // `#248` / `#255`: restore `POW_150` (`<= 8.98M N` on `994 W=29`!)
            f.w25b_family_cuts = true;
            f.w25b_s18_ceil = true;
            f.w25d_m4_zmm16 = true;
            f.w25d_m5_exact9 = true;
            f.w25d_m6_d4j = true;
        };
        if matches!(
            t.as_str(),
            "w25d-final" | "w25d_final" | "p_best_w25_final" | "p-best-w25-final" | "p_best_w25d"
        ) {
            set_w25d_final(&mut f);
            return Some(f);
        }
        // Wave 26 (`wave26_routes_carbon_astra.md` v2, `#321`): Stage-1 isolated toggles atop crowned `w25d-final`.
        if matches!(t.as_str(), "w26-r1" | "w26_r1") {
            set_w25d_final(&mut f);
            f.w26_r1_quotient = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w26-r2" | "w26_r2") {
            set_w25d_final(&mut f);
            f.w26_r2_s512_s40c = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w26-r3a" | "w26_r3a") {
            set_w25d_final(&mut f);
            f.w26_r3a_s87_5bin = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w26-r3b" | "w26_r3b") {
            set_w25d_final(&mut f);
            f.w26_r3b_free_par = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w26-r3" | "w26_r3") {
            set_w25d_final(&mut f);
            f.w26_r3a_s87_5bin = true;
            f.w26_r3b_free_par = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w26-sym" | "w26_sym" | "w26-symcanon" | "w26_sym_canon"
        ) {
            set_w25d_final(&mut f);
            f.w26_sym_canon = true;
            return Some(f);
        }
        let set_w26_all = |f: &mut Self| {
            set_w25d_final(f);
            f.w26_r1_quotient = true;
            f.w26_r2_s512_s40c = true;
            f.w26_r3a_s87_5bin = true;
            f.w26_r3b_free_par = true;
            f.w26_sym_canon = true;
        };
        if matches!(
            t.as_str(),
            "w26-all" | "w26_all" | "p_best_w26" | "p-best-w26"
        ) {
            set_w26_all(&mut f);
            return Some(f);
        }
        // Wave 27 (`wave27_turnkey_impl_spec.md` v23, `#325/#335/#345/#373`):
        // Round-1 control `w27-base` (`w25d-final` + `w27_p1_wide` + `w27_p3d_midceil` + `w27_p3e_bz` + `w27_lift4`).
        if matches!(t.as_str(), "w27-base" | "w27_base") {
            set_w25d_final(&mut f);
            f.w27_p1_wide = true;
            f.w27_p3d_midceil = true;
            f.w27_p3e_bz = true;
            f.w27_lift4 = true;
            return Some(f);
        }
        // Stage-1 isolated toggles atop `w26-all`.
        if matches!(t.as_str(), "w27-p1" | "w27_p1") {
            set_w26_all(&mut f);
            f.w27_p1_tjoin = true;
            f.w27_p1_wide = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-p1-wide" | "w27_p1_wide") {
            set_w26_all(&mut f);
            f.w27_p1_wide = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-p2a" | "w27_p2a") {
            set_w26_all(&mut f);
            f.w20_s86_2stage = true;
            f.w27_p2a_s86_warm = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-p2c" | "w27_p2c") {
            set_w26_all(&mut f);
            f.w27_p2c_shortforest = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-p3d" | "w27_p3d") {
            set_w26_all(&mut f);
            f.w27_p3d_midceil = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-p3e" | "w27_p3e") {
            set_w26_all(&mut f);
            f.w27_p3e_bz = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w27-lift4" | "w27_lift4") {
            set_w26_all(&mut f);
            f.w27_lift4 = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w27-all" | "w27_all" | "p_best_w27" | "p-best-w27"
        ) {
            set_w26_all(&mut f);
            f.w20_s86_2stage = true;
            f.w27_p1_tjoin = true;
            f.w27_p1_wide = true;
            f.w27_p2a_s86_warm = true;
            f.w27_p2c_shortforest = true;
            f.w27_p3d_midceil = true;
            f.w27_p3e_bz = true;
            f.w27_lift4 = true;
            return Some(f);
        }
        // Wave 28 (`wave28_routes_carbon_astra_max.md`, `#562/#564`):
        let set_w28_base = |f: &mut Self| {
            set_w25d_final(f);
            f.w27_p1_wide = true;
            f.w27_p3d_midceil = true;
            f.w27_p3e_bz = true;
            f.w27_lift4 = true;
            // `#569`: drop `w26_r1_quotient` from `w28-base` (`+24.7%` free excluded CPU recovery;
            // `100%` of R1 node wins came from `w26_sym_canon`!).
            f.w26_r1_quotient = false;
            f.w26_sym_canon = true;
            f.w28_sym_fast = true;
            f.w28_unclamp_m180 = true;
        };
        if matches!(t.as_str(), "w28-base" | "w28_base") {
            set_w28_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r1" | "w28_r1") {
            set_w28_base(&mut f);
            f.w28_r1_pp1 = true;
            f.w28_r1_rc_block = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r1-norc" | "w28_r1_norc") {
            set_w28_base(&mut f);
            f.w28_r1_pp1 = true;
            f.w28_r1_rc_block = false;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r2" | "w28_r2") {
            set_w28_base(&mut f);
            f.w28_r2a_branch = true;
            f.w28_r2b_replay = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r2a" | "w28_r2a") {
            set_w28_base(&mut f);
            f.w28_r2a_branch = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r2b" | "w28_r2b") {
            set_w28_base(&mut f);
            f.w28_r2b_replay = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r3" | "w28_r3") {
            set_w28_base(&mut f);
            f.w28_r3a_col2 = true;
            f.w28_r3b_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r3a" | "w28_r3a") {
            set_w28_base(&mut f);
            f.w28_r3a_col2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w28-r3b" | "w28_r3b") {
            set_w28_base(&mut f);
            f.w28_r3b_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc" | "w29_bbc") {
            set_w25d_final(&mut f);
            f.w29_bb_canon = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc2" | "w29_bbc2") {
            set_w25d_final(&mut f);
            f.w29_bb_quot_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbcpu" | "w29_bbcpu") {
            set_w25d_final(&mut f);
            f.w29_bb_wide_s18 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbs18" | "w29_bbs18") {
            set_w25d_final(&mut f);
            f.w29_bb_s18_deep = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc4" | "w29_bbc4") {
            set_w25d_final(&mut f);
            f.w29_bb_wide_s18 = true;
            f.w29_bb_s18_deep = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc3" | "w29_bbc3") {
            set_w25d_final(&mut f);
            f.w29_bb_fib64_moat = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbbr" | "w29_bbbr") {
            set_w25d_final(&mut f);
            f.w29_bb_branch = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbck" | "w29_bbck") {
            set_w25d_final(&mut f);
            f.w29_bb_coker_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc5" | "w29_bbc5") {
            set_w25d_final(&mut f);
            f.w29_bb_branch = true;
            f.w29_bb_coker_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpcomp" | "w29_lpcomp") {
            set_w25d_final(&mut f);
            f.w29_lp_price = true;
            f.w29_lp_compose = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpck" | "w29_lpck") {
            set_w25d_final(&mut f);
            f.w29_lp_coker_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpbrw6" | "w29_lpbrw6") {
            set_w25d_final(&mut f);
            f.w29_lp_branch_w6 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpbrwide" | "w29_lpbrwide") {
            set_w25d_final(&mut f);
            f.w29_lp_branch_wide = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpd4zmm" | "w29_lpd4zmm") {
            set_w25d_final(&mut f);
            f.w29_d4_zmm12 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbschur" | "w29_bbschur") {
            set_w25d_final(&mut f);
            f.w29_bb_fib_schur = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbs76fb" | "w29_bbs76fb") {
            set_w25d_final(&mut f);
            f.w29_bb_s76_fallback = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbs76full" | "w29_bbs76full") {
            set_w25d_final(&mut f);
            f.w29_bb_s76_full = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbc6" | "w29_bbc6") {
            set_w25d_final(&mut f);
            f.w29_bb_fib_schur = true;
            f.w29_bb_s76_fallback = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bba3d2" | "w29_bba3d2") {
            set_w25d_final(&mut f);
            f.w29_bb_a3_d2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18c24" | "w29_s18c24") {
            set_w25d_final(&mut f);
            f.w29_s18_cuts24 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pppace" | "w29_pppace") {
            set_w25d_final(&mut f);
            f.w29_pp_smart_pace = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18fast" | "w29_s18fast") {
            set_w25d_final(&mut f);
            f.w29_s18_fast_cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pp3" | "w29_pp3") {
            set_w25d_final(&mut f);
            f.w29_s18_cuts24 = true;
            f.w29_pp_smart_pace = true;
            f.w29_s18_fast_cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bbvec" | "w29_bbvec") {
            set_w25d_final(&mut f);
            f.w29_bb_s18_vec = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bb620a8" | "w29_bb620a8") {
            set_w25d_final(&mut f);
            f.w29_bb_full_trans_a8 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pw2k2" | "w29_pw2k2") {
            set_w25d_final(&mut f);
            f.w29_s18_pw2_k2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18zca2" | "w29_s18zca2") {
            set_w25d_final(&mut f);
            f.w29_pp4_zca2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18fdeg" | "w29_s18fdeg") {
            set_w25d_final(&mut f);
            f.w29_pp4_fdeg = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18emit" | "w29_s18emit") {
            set_w25d_final(&mut f);
            f.w29_pp4_emit = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pp4cpu" | "w29_pp4cpu") {
            set_w25d_final(&mut f);
            f.w29_pp4_zca2 = true;
            f.w29_pp4_fdeg = true;
            f.w29_pp4_emit = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18dscat" | "w29_s18dscat") {
            set_w25d_final(&mut f);
            f.w29_pp4_dscat = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18d8" | "w29_s18d8") {
            set_w25d_final(&mut f);
            f.w29_pp4_d8 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pp4" | "w29_pp4") {
            set_w25d_final(&mut f);
            f.w29_pp4_zca2 = true;
            f.w29_pp4_fdeg = true;
            f.w29_pp4_emit = true;
            f.w29_pp4_dscat = true;
            f.w29_pp4_d8 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-w6wfpace" | "w29_w6wfpace") {
            set_w25d_final(&mut f);
            f.w29_w6_wf_pace = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-d2zmm" | "w29_d2zmm") {
            set_w25d_final(&mut f);
            f.w29_d2_dw12_g2first = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-bb11cpu" | "w29_bb11cpu") {
            set_w25d_final(&mut f);
            f.w29_bb11_cpu_pack = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-ppb2av" | "w29_ppb2av") {
            set_w25d_final(&mut f);
            f.w29_pp5_b2av = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pportho" | "w29_pportho") {
            set_w25d_final(&mut f);
            f.w29_pp5_b2av = true;
            f.w29_pp5_ortho = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-ppstall" | "w29_ppstall") {
            set_w25d_final(&mut f);
            f.w29_pp5_b2av = true;
            f.w29_pp5_ortho = true;
            f.w29_pp5_stall = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-s18cpu5" | "w29_s18cpu5") {
            set_w25d_final(&mut f);
            f.w29_pp5_s18cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-pp5" | "w29_pp5") {
            set_w25d_final(&mut f);
            f.w29_pp5_b2av = true;
            f.w29_pp5_ortho = true;
            f.w29_pp5_s18cpu = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpbrres" | "w29_lpbrres") {
            set_w28_base(&mut f);
            f.w29_lp_branch_wide = true;
            f.w29_lp_branch_res = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpupd2" | "w29_lpupd2") {
            set_w28_base(&mut f);
            f.w29_upper_pd2 = true;
            f.w29_upper_pd2_w10 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-lpckk2" | "w29_lpckk2") {
            set_w28_base(&mut f);
            f.w29_lp_coker_fast = true;
            f.w29_lp_coker_k2 = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w28-all" | "w28_all" | "p_best_w28" | "p-best-w28"
        ) {
            // `#604/#617/#620`: clean zero-regression Wave 28 winner stack (`w28-base + r2b + r3`);
            // `w28-r1` (`+r1`) and `w28-r2a` (`+r2a`) remain opt-in standalone/composable modifiers!
            set_w28_base(&mut f);
            f.w28_r2b_replay = true;
            f.w28_r3a_col2 = true;
            f.w28_r3b_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-r1" | "w29_r1" | "p_best_w29" | "p-best-w29") {
            // Wave 29 Route 1 (`#627/#655/#656`): clean `p_best_w28` + Exact 2-hop Sparse Markowitz
            // LU + BFRT Bounded Dual Simplex `LP_PP1` + `Q20` `Top-b`/`RCblk` + `S76` `maxY`/child probe.
            set_w28_base(&mut f);
            f.w28_r2b_replay = true;
            f.w28_r3a_col2 = true;
            f.w28_r3b_coset = true;
            f.w29_r1_pp1 = true;
            f.w29_r1_rc_block = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w29-r1-norc" | "w29_r1_norc") {
            set_w28_base(&mut f);
            f.w28_r2b_replay = true;
            f.w28_r3a_col2 = true;
            f.w28_r3b_coset = true;
            f.w29_r1_pp1 = true;
            f.w29_r1_rc_block = false;
            return Some(f);
        }
        if matches!(t.as_str(), "w22-cpu" | "w22_cpu") {
            set_w22_base(&mut f);
            f.w22_l1_hybrid = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w22-s92" | "w22_s92") {
            set_w22_base(&mut f);
            f.w22_s92_tie = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w22-a8" | "w22_a8") {
            set_w22_base(&mut f);
            f.w22_a8_sym = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w22-full" | "w22_full" | "p_best_w22" | "p-best-w22"
        ) {
            set_p_best_w22(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w21-clean" | "w21_clean") {
            set_w21_clean(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w21-incb2" | "w21_incb2" | "p_best_w21") {
            set_w21_clean(&mut f);
            f.w21_inc_b2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w21-incb2-r8" | "w21_incb2_r8") {
            set_w21_clean(&mut f);
            f.w21_inc_b2 = true;
            f.w21_s81_r8 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w20-core" | "w20_core" | "p_best_w20") {
            set_w20_core(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w20-wdeg" | "w20_wdeg") {
            set_w20_core(&mut f);
            f.w20_s85_wdeg = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w20-s86" | "w20_s86") {
            set_w20_core(&mut f);
            f.w20_s85_wdeg = true;
            f.w20_s86_2stage = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w20-cpu" | "w20_cpu") {
            // Pure-CPU bit-exact verification alias (`nodes(w20-cpu) == nodes(p_best_w19)`!).
            set_w191_base(&mut f);
            f.w20_cpu_opt = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w191-fast" | "w191_fast" | "p_best_w19") {
            set_w191_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w191-g6" | "w191_g6") {
            set_w191_base(&mut f);
            f.w191_prb_gap6 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w191-mg20" | "w191_mg20") {
            set_w191_base(&mut f);
            f.w18_2_mid_gap = true;
            return Some(f);
        }
        let set_w19_fast = |f: &mut Self| {
            // Wave 19 Track-A + Zero-CPU-Tax Track-B (`W19-CPU-1..4` + `W19-S76-Fast2` + `W19-A2` +
            // `W19-R1/A1` + `Confined-Kernel` + `code.max_row <= 6 || code.n > 512` `w17_coker` gate).
            set_w17_base(f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_r1_sbp = true;
            f.w18_r2_projbz = true;
            f.w18_adaptive = true;
            f.w18_2_s76_fast = true;
            f.w18_2_lean_coker = true;
            f.w18_2_mid_gap = true;
            f.w19_cpu_opt = true;
            f.w19_s76_fast2 = true;
            f.w19_homdisj_k32 = true;
            f.w19_r1_b2 = true;
            f.w19_coker_n512 = true;
        };
        if matches!(t.as_str(), "w19-fast" | "w19_fast") {
            set_w19_fast(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w19-r2" | "w19_r2") {
            set_w19_fast(&mut f);
            f.w19_r2_transfer = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w19-full" | "w19_full") {
            set_w19_fast(&mut f);
            f.w19_r2_transfer = true;
            f.w19_r3_s80 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "p_best_w182" | "p_best_w18_2") {
            // Wave 18.2 Route 3 (`P_best_w182`, 4-Archetype Adaptive Wall-Clock Crusher, `#810`):
            // - Arch-4 (`w <= 6` Giant BB): `p_best_w171` (`max_s18_gap=32` + `S46/S47b/S50` + `S70` +
            //   `W18-CPU-1..3` + `W18-A1` + `W18-R2` + `w18_2_lean_coker`, `reentry = false`)
            // - Arch-1/2/3 (`w >= 7` Pareto/CPM/CLP): exact `w182-coker7` (`max_s18_gap=20/16` + `W18-R1` +
            //   `S76` Fast-Path + `gap4 <= 7` `C3a_ProjBZ` `PW512 <= 3` + `W18-A3` `dual_k <= 256` + `W18-CPU-1..4`)!
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_r1_sbp = true;
            f.w18_r2_projbz = true;
            f.w18_adaptive = true;
            f.w18_2_s76_fast = true;
            f.w18_2_lean_coker = true;
            f.w18_2_mid_gap = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w182-coker7" | "w182_coker7") {
            // Wave 18.2 Route 2 (`#810`): Mid-Gap (`20/16/32`) + `W18-R1` + `S76` Fast-Path +
            // surgical `gap4 <= 7` `C3a_ProjBZ` (`PW512 <= 3`, `reentry = false`, `w14_s23_skip_nod2 = true`)!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s23_skip_nod2 = true;
            f.w15_s40_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_r1_sbp = true;
            f.w18_r2_projbz = true;
            f.w18_2_s76_fast = true;
            f.w18_2_lean_coker = true;
            f.w18_2_mid_gap = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w182-s76-r1" | "w182_s76_r1") {
            // Wave 18.2 Route 1 (Pure Zero-`w17_coker` Rocket, `#810`):
            // `w18-s76-fast` + `w14_s23_skip_nod2 = true` + `W18-R1` + `S76` Fast-Path (`max_s18_gap = 16/32`)!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s23_skip_nod2 = true;
            f.w15_s40_fast = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_r1_sbp = true;
            f.w18_2_s76_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "p_best_w181" | "p_best_w18_1") {
            // Wave 18.1 Full Champion (`P_best_w181`, `#757`/`#764`/`#767`/`#774`):
            // `p_best_w18` + `W18-R1` (Anchor-Compatible Transverse-BFS + Zero-Node Orbit Cascade + Phase C CSR) +
            // `W18-R2` (`C3a_ProjBZ` kernel-space forbidden-tier projection + budget-independent `Deficit-BZ`)!
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_a2_wide512 = true;
            f.w18_r1_sbp = true;
            f.w18_r2_projbz = true;
            f.w18_adaptive = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w181-r1" | "w181_r1" | "w181-r1-only" | "w181_r1_only"
        ) {
            // Wave 18.1 Route 1 ablation: `p_best_w18` + `W18-R1` only (isolates Transverse-BFS + Orbit Cascade + Phase C).
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_a2_wide512 = true;
            f.w18_r1_sbp = true;
            f.w18_adaptive = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w181-r2" | "w181_r2" | "w181-r2-only" | "w181_r2_only"
        ) {
            // Wave 18.1 Route 2 ablation: `p_best_w18` + `W18-R2` (`C3a_ProjBZ`) only.
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_a2_wide512 = true;
            f.w18_r2_projbz = true;
            f.w18_adaptive = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w181-s76-r1" | "w181_s76_r1") {
            // Wave 18.1 ultra-fast zero-`w17_coker` Pareto rocket: `w18-s76-fast` + `W18-R1`!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_r1_sbp = true;
            return Some(f);
        }
        if t == "p_best_w18" {
            // Wave 18 Route 3 (`P_best_w18`, Zero-Metadata 4-Archetype Adaptive Controller, `#757`):
            // - Arch-4 (`code.max_row <= 6` Giant BB): `p_best_w171` (`max_s18_gap=32` + `S46/S47b/S50` + `S70` + `W18-CPU-1..3` + `W18-A1/A2`)
            // - Arch-1/2/3 (`code.max_row >= 8` Pareto/CPM/CLP): `w18-alg-full` (`max_s18_gap=24` + `S76/DefMRV` + `W18-A1/A2/A3` + `W18-CPU-1..4`)
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_a2_wide512 = true;
            f.w18_adaptive = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w18-alg-full" | "w18_alg_full") {
            // Wave 18 Route 2 (Full Wide-Gap Algebraic Rocket, `#757`):
            // `w18-s76-fast` + `W18-A1` (`Kernel-MITM`) + `W18-A2` (`512`-col `gap4<=23` `+3*delta` + 1-re-entry) +
            // `W17-A1 DefCasc` + `W18-CPU-3` (`S68` post-hit break).
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            f.w18_a1_kermitm = true;
            f.w18_a2_wide512 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w18-s76-fast" | "w18_s76_fast") {
            // Wave 18 Route 1 (Pure Zero-`w17_coker` Pareto Rocket, `#757`):
            // `w16-s18-s40f` + `W18-CPU-1..4` + `S76` (`M3_D2Conj + B3_S76_DefMRV`) +
            // `max_s18_gap = 24` + `W18-A3` (`dual_k <= 256`).
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            f.w18_dual_k256 = true;
            f.w18_s76_d2conj = true;
            return Some(f);
        }
        if matches!(t.as_str(), "p_best_w171" | "p_best_w17_1") {
            // Wave 17.1 `P_best_w171` (Route 3 full champion): `P_best_w17` + `W17.1-CPU-1` (`'level:` AVX-512) +
            // `S68` (linear `s1_cap=256`) + `S69` (wide-gap `S18`) + `S70` (wide-gap `D2`-only `ExpGap` lookahead)!
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w171-s69-only" | "w171_s69_only") {
            // Wave 17.1 Route 2 clean ablation: `P_best_w17` + `S68` + `S69` (no `S70`).
            set_w17_base(&mut f);
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w171-s18-s40f" | "w171_s18_s40f") {
            // Wave 17.1 Route 1 (no-`S23` Pareto rocket): `w17-s18-s40f` + `S68` + `S69` + `S70`!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w171-s46-coker" | "w171_s46_coker") {
            // Wave 17.1 bonus route (`bb_w6` + `682`): `w17-s46-coker` + `S68` + `S69` + `S70`.
            set_w15_base(&mut f);
            f.w16_s46_unstarve = true;
            f.w16_s47b_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            f.w17_1_s68_s1cap = true;
            f.w17_1_s69_widegap = true;
            f.w17_1_s70_d2look = true;
            return Some(f);
        }
        if t == "p_best_w17" {
            // Wave 17 `P_best_w17` (Route 3 unified champion): `P_best_w16` + `W17-S53a-GATE` (`w=8` only) +
            // `W17-A1` (`S20-BZ-Coset` + `S18-Cokernel-MITM`) + `Thm A16.5-Deficit` (`P_1..P_4` cascade)!
            set_w17_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w17-s46-coker" | "w17_s46_coker") {
            // Wave 17 Route 2 (`bb_w6` + `682` rocket): `w16-s46-only` + `W17-A1` + `DefCasc` (no `S53a`).
            set_w15_base(&mut f);
            f.w16_s46_unstarve = true;
            f.w16_s47b_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w17-s18-s40f" | "w17_s18_s40f") {
            // Wave 17 Route 1 (no-`S23` Pareto rocket): `w16-s18-s40f` + `W17-A1` + `DefCasc`!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w17-s40f" | "w17_s40f") {
            // Wave 17 ablation (`w16-s40f` + `w17_s53a_w8_only` + `W17-A1` + `DefCasc`, no `S46/S47b/S50`).
            set_w14_base(&mut f);
            f.w15_s40_fast = true;
            f.w16_s53a_expgap = true;
            f.w17_s53a_w8_only = true;
            f.w17_coker_mitm = true;
            f.w17_defcasc = true;
            f.w17_bz_coset = true;
            return Some(f);
        }
        if t == "p_best_w16" {
            // Wave 16 `P_best_w16`: `W16-CPU-1/2/3` + `P_best_w15` + `W16-S46-UNSTARVE` +
            // `W16-S53a` (`ExpGap-S23`) + `W16-S47b-FAST`!
            set_w16_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w16-s40f" | "w16_s40f") {
            // Wave 16 Route 2: `w15-s40f` + `W16-CPU-1/2/3` + `W16-S53a` (`ExpGap-S23`, no `S46/S47b/S50`).
            set_w14_base(&mut f);
            f.w15_s40_fast = true;
            f.w16_s53a_expgap = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w16-s18-s40f" | "w16_s18_s40f") {
            // Wave 16 Route 1 (pure no-`S23` showdown): `w15-s18-s40f` + `W16-CPU-1/2/3`!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w16-s46-only" | "w16_s46_only") {
            // Wave 16 ablation: `P_best_w15` + `W16-S46-UNSTARVE` + `W16-S47b-FAST` (no `S53a`).
            set_w15_base(&mut f);
            f.w16_s46_unstarve = true;
            f.w16_s47b_fast = true;
            return Some(f);
        }
        if t == "p_best_w15" {
            // Wave 15 `P_best_w15`: `P_best_w14` + `W14.2-zCA512` + `W14.3-S40-FAST` + `W14.3-CPU-1/2` +
            // `W15-LP` (`S46` Disjunctive Conj + `S47b` Binary Conj + `S50` Multi-Tier `S42`)!
            set_w15_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w15-s40f" | "w15_s40f") {
            // Wave 15 Route 2: `P_best_w14` + `W14.3-S40-FAST` + `W14.3-CPU-1/2` (no `S46/S47b/S50`).
            set_w14_base(&mut f);
            f.w15_s40_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w15-s40f-nos42" | "w15_s40f_nos42") {
            set_w13_base(&mut f);
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s23_skip_nod2 = true;
            f.w15_s40_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w15-s18-s40f" | "w15_s18_s40f") {
            // Wave 15 Route 1 (pure no-`S23` showdown): `W14.2-zCA512 + W14.3-S40-FAST + W14.3-CPU-1/2`!
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w15_s40_fast = true;
            return Some(f);
        }
        if t == "p_best_w14" {
            // Wave 14 `P_best_w14`: `P_best_w13` + `S40a/b/c` (`Subtree-UAlive-Lock` + bounded Re-S18 +
            // stack `cur_free`) + `S42` full (`3R/g8`) + `W14-CPU-1b` (`w14_s23_skip_nod2`)!
            set_w14_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w14-lean" | "w14_lean") {
            set_w13_base(&mut f);
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s42_lean = true;
            f.w14_s23_skip_nod2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w14-s40" | "w14_s40") {
            set_w13_base(&mut f);
            f.w14_s40 = true;
            f.w14_s40c = true;
            f.w14_s23_skip_nod2 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w14-s40-only" | "w14_s40_only") {
            set_w13_base(&mut f);
            f.w14_s40 = true;
            f.w14_s40c = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w14-s18-s40" | "w14_s18_s40") {
            // Pure-S18 + W13-A1 + W13-512 + S40a/b/c (NO S23/S24/S29/S30/S42 — `#546` 3-route showdown!).
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            f.w14_s40 = true;
            f.w14_s40c = true;
            return Some(f);
        }
        if t == "p_best_w13" {
            // Wave 13 `P_best_w13`: `P_best_w12` + `W13-A1` (`HCut0` + `Wide-HomologyKer` +
            // Contractible `Filtered-HomDisj`) + `W13-S18-512` (`b2_cap = 512`)!
            set_w13_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w13-hcut0" | "w13_hcut0") {
            set_w12_base(&mut f);
            f.w13_a1_hcut0 = true;
            return Some(f);
        }
        if matches!(
            t.as_str(),
            "w13-homdisj" | "w13_homdisj" | "w13-a1" | "w13_a1"
        ) {
            set_w12_base(&mut f);
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w13-512" | "w13_512") {
            set_w12_base(&mut f);
            f.w13_s18_512 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w13-s18" | "w13_s18") {
            // Pure-S18 + W13-A1 + W13-512 ablation (stacked on `w12-s18` without S23/S29/S30).
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            f.w13_a1_hcut0 = true;
            f.w13_a1_homdisj = true;
            f.w13_s18_512 = true;
            return Some(f);
        }
        if t == "p_best_w12" {
            // Wave 12 `P_best_w12`: `W12-CPU-1..5` + `W11-A1/A2` + `W11.5-S23-TURBO` (`S23_b10_K4`) +
            // `S24` + `W12-B1` (`S29` `ZeroProbe-B2`) + `W12-B2` (`S30` `Tight-1R`)!
            set_w12_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w12-s18" | "w12_s18") {
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w12-s23t" | "w12_s23t") {
            set_w12_s23t(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w12-s29" | "w12_s29") {
            set_w12_s23t(&mut f);
            f.w12_s29_zero = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w12-s30" | "w12_s30") {
            set_w12_s23t(&mut f);
            f.w12_s30_1r = true;
            return Some(f);
        }
        if t == "p_best_w11" {
            // Wave 11 `P_best_w11`: `P_best_w10` + `W11-B1` (`S23-D4+` + `S23-S18`) +
            // `W11-B2` (`S24`) + `W11-A1` (`HomologyKer` + `A12.0`) + `W11-A2` (`A11-v2`)!
            set_w10_base(&mut f);
            f.w11_s23 = true;
            f.w11_s23_s18 = true;
            f.w11_s24 = true;
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-a1" | "w11_a1") {
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-a2" | "w11_a2") {
            set_w10_base(&mut f);
            f.w11_a2_span = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-alg" | "w11_alg") {
            set_w10_base(&mut f);
            f.w11_a1_hom = true;
            f.w11_a2_span = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-s23" | "w11_s23") {
            set_w10_base(&mut f);
            f.w11_s23 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-s23-s18" | "w11_s23_s18") {
            set_w10_base(&mut f);
            f.w11_s23 = true;
            f.w11_s23_s18 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-s24" | "w11_s24") {
            set_w10_base(&mut f);
            f.w11_s24 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w11-s23-s24" | "w11_s23_s24") {
            set_w10_base(&mut f);
            f.w11_s23 = true;
            f.w11_s24 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "p_best_w10" | "w10-s20" | "w10_s20") {
            // Wave 10 `P_best_w10`: `P_best_w9` + `W10-S18-HYPER` + `W10-B` (`S20` RREF F0/F1 + Gray8)!
            set_w10_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w10-s20-f0" | "w10_s20_f0") {
            set_w9_base(&mut f);
            f.w10_s20_f0 = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w10-s20-f01" | "w10_s20_f01") {
            set_w9_base(&mut f);
            f.w10_s20_f0 = true;
            f.w10_s20_f1 = true;
            return Some(f);
        }
        if t == "p_best_w9" {
            // Wave 9 `P_best_w9`: `P_best_w8` + `W9-A1` (`A8-Frontier`) + `W9-A2` (`A11-Span`) +
            // `W9-EA-COMP` + `W9-B` (`S18-Fast` + `S18-Cut` TightKer-Cut)!
            set_w9_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w9-a1" | "w9_a1") {
            set_w8_base(&mut f);
            f.w9_a8_frontier = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-a1r" | "w9_a1r") {
            set_w8_base(&mut f);
            f.w9_a8_rank_only = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-a2" | "w9_a2") {
            set_w8_base(&mut f);
            f.w9_a11_2g = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-a2c" | "w9_a2c") {
            set_w8_base(&mut f);
            f.w9_a11_2g = true;
            f.w9_a11_chain = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-alg" | "w9_alg") {
            set_w8_base(&mut f);
            f.w9_a8_frontier = true;
            f.w9_a11_2g = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-ea" | "w9_ea") {
            set_w8_base(&mut f);
            f.w9_ea_comp = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-s18-fast" | "w9_s18_fast") {
            set_w8_base(&mut f);
            f.w9_s18_fast = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-s18-lite" | "w9_s18_lite") {
            set_w8_base(&mut f);
            f.w9_s18_fast = true;
            f.w9_s18_lite = true;
            return Some(f);
        }
        if matches!(t.as_str(), "w9-s18" | "w9_s18" | "w9-b" | "w9_b") {
            set_w8_base(&mut f);
            f.w9_s18_fast = true;
            f.w9_s18_cut = true;
            return Some(f);
        }
        if t == "p_best_w8" {
            // Wave 8 Archetype-Adaptive `P_best_w8` (`W8-A1/A2` + `W8-B1/B2` Turbo `S12-D4` v2 + `W8-C1..C3`!):
            set_w8_base(&mut f);
            return Some(f);
        }
        if matches!(t.as_str(), "w8-b" | "w8_b") {
            // Wave 8 ablation: `p_best_w7` + `w8_turbo_d4` (Tier 1/2 `gap <= 0/1`, no `hi_gap3`, no `cluster_order`).
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.w8_turbo_d4 = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w8-b3" | "w8_b3") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.w8_turbo_d4 = true;
            f.w8_d4_hi_gap3 = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w8-a" | "w8_a") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.w8_cluster_order = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if t == "p_best_w7" {
            // Wave 7 Archetype-Adaptive `P_best_w7` (`W7-A` + `W7-B` `S12-D4`+`S4a-Persist` + `W7-C`!):
            // - Default (`!code.a9_active && code.max_row <= 10`): `w6-deg` + `S12-D4` (`w7_d4_warm`) + `S4a-Persist`.
            // - High-weight / disjoint-orbit LP (`code.a9_active || code.max_row >= 12`): scalar `S12b + A9a-Polish`.
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w7-b" | "w7_b") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.w7_s4_persist = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w7-bf" | "w7_bf") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_fresh = true;
            f.w7_s4_persist = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w7-b1" | "w7_b1") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_d4_warm = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if matches!(t.as_str(), "w7-b2" | "w7_b2") {
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.w7_s4_persist = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if t == "p_best_w6" {
            // Archetype-Adaptive `P_best_w6_final` (`#262`–`#266`):
            // zero-tax `w6-deg` default on `w <= 10` non-`a9` codes (`a4_nogood = false`),
            // auto-enabling `S12b + A9a-Polish` strictly on `code.a9_active || code.max_row >= 12`!
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a9_a1b_hybrid = true;
            f.adaptive_s12 = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if t == "w6-all" {
            f.s12a_waterfill = true;
            f.s12b_chains = true;
            f.s14_probe = true;
            f.leaf_fast = true;
            f.a4_nogood = true;
            f.a9_a1b_hybrid = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if t == "p_search_w6" {
            f.s12a_waterfill = true;
            f.s12b_chains = true;
            f.s14_probe = true;
            f.leaf_fast = true;
            f.s12_max_gap = 4;
            f.s12_max_rounds = 8;
            f.s12_max_hops = 5;
            return Some(f);
        }
        if t == "p_alg_w6" {
            f.a4_nogood = true;
            f.a9_a1b_hybrid = true;
            return Some(f);
        }
        let suffix = t.strip_prefix("w6-").or_else(|| t.strip_prefix("w6_"))?;
        if suffix.is_empty() {
            return None;
        }
        for ch in suffix.chars() {
            match ch {
                'a' => {
                    f.s12a_waterfill = true;
                }
                'b' => {
                    f.s12b_chains = true;
                    f.s12_max_gap = 4;
                    f.s12_max_rounds = 8;
                    f.s12_max_hops = 5;
                }
                'c' => {
                    f.s13_xor = true;
                }
                'd' => {
                    f.s14_probe = true;
                }
                'e' => {
                    f.leaf_fast = true;
                }
                'f' => {
                    f.a4_nogood = true;
                }
                'g' => {
                    f.a9_a1b_hybrid = true;
                }
                _ => return None,
            }
        }
        Some(f)
    }

    #[inline(always)]
    pub fn any_s12(&self) -> bool {
        self.s12a_waterfill || self.s12b_chains
    }

    /// Adaptive `max_row` threshold for enabling `S12ab` (`CODE-W6-N2a`: only raise `12 -> 25`
    /// under `w5_n1_hiw` when `code.n_words <= 48`, where full `S18-Cut` runs; wider codes with
    /// `n_words > 48` keep `S12ab` alive at `max_row >= 12` so `code11`'s `n=4770, NW=75` anchor
    /// retains 5-hop LP / water-fill pruning!).
    #[inline(always)]
    pub fn s12_adaptive_row_min(&self, code: &crate::csr::CsrCode) -> usize {
        if self.w5_n1_hiw && code.n_words <= 48 {
            25
        } else {
            12
        }
    }

    /// True iff `S12a`/`S12b` is active on `code` (explicit toggle OR archetype-adaptive `p_best_w6`
    /// on disjoint check-orbit `a9_active` / high-weight `max_row >= s12_adaptive_row_min(code)` codes).
    #[inline(always)]
    pub fn s12_enabled_for(&self, code: &crate::csr::CsrCode) -> bool {
        let adaptive_row_min = self.s12_adaptive_row_min(code);
        self.s12a_waterfill
            || self.s12b_chains
            || (self.adaptive_s12 && (code.a9_active || code.max_row >= adaptive_row_min))
    }

    /// True iff Wave 29 Route 1 (`LP_PP1` simplex) is active on `code` (`#709`: `+w7` skips `w <= 6`).
    #[inline(always)]
    pub fn w29_pp1_active_for(&self, code: &crate::csr::CsrCode) -> bool {
        self.w29_r1_pp1 && (!self.w29_r1_w7_only || code.max_row >= 7)
    }

    /// True iff any stateful replay / inheritance / sibling-probe feature requires an unsplit
    /// subtree floor (`wt >= wdeg_min_depth`) for `W25-INT-09` (`nodes(T) == nodes(1)`).
    /// Stateless cold `+ulp`/`+usb` are explicitly excluded (`#905` §1).
    #[inline(always)]
    pub fn has_stateful_replay_depth(&self, code: &crate::csr::CsrCode) -> bool {
        self.w28_r2b_replay
            || self.w28_r1_pp1
            || self.w29_pp1_active_for(code)
            || self.w29_s18_inherit
            || self.w29_s24_modern
            || self.w29_s24_paced
            || self.w29_s24_trimmed
            || self.w24a_probe_d2
            || self.w35_sib_fwd
    }

    /// Shared `W25-INT-09` deterministic floor for `wdeg` / stateful replay (`#905` §1):
    /// scales stateful replay floor to `(root_effective_w - 18).clamp(base, 14)` so
    /// Option-B `W = 28..41` trees preserve `99%+` multi-core work-stealing utilization
    /// while keeping `100.0000%` `nodes(T) == nodes(1)` and `100%` `w25d-final` parity.
    #[inline(always)]
    pub fn effective_wdeg_min_depth(
        &self,
        code: &crate::csr::CsrCode,
        root_effective_w: usize,
        a1b_stab: bool,
    ) -> u8 {
        let stateful_replay = self.has_stateful_replay_depth(code);
        let base = if self.w25b_cpu && a1b_stab {
            5usize
        } else if stateful_replay {
            4usize
        } else {
            3usize
        };
        if stateful_replay {
            root_effective_w.saturating_sub(18).clamp(base, 14) as u8
        } else {
            base as u8
        }
    }

    /// Family-aware top-of-tree depth cap for stateless cold `+ulp` (`#905` §2.1).
    #[inline(always)]
    pub fn w29_upper_lp_max_wt(code: &crate::csr::CsrCode) -> usize {
        if code.max_row >= 9 {
            4
        } else if code.max_row >= 7 {
            5
        } else {
            6
        }
    }

    /// Addendum 18g Priority (a) (`+ulp`, `#845/#850/#905`): stateless cold upper-tree `LP_PP1`
    /// (`wt in 1..=max_ulp_wt`, `budget >= 16`, `wt + budget >= 28/34`; `0.00%` on Guardrail-20 `W <= 25`).
    #[inline(always)]
    pub fn w29_upper_lp_at(&self, code: &crate::csr::CsrCode, wt: usize, budget: usize) -> bool {
        let max_wt = Self::w29_upper_lp_max_wt(code);
        if !self.w29_upper_lp || wt == 0 || wt > max_wt || budget < 16 {
            return false;
        }
        let min_total = if code.max_row <= 6 {
            34
        } else if self.w29_upper_lp_w24 && code.max_row >= 9 {
            24
        } else {
            28
        };
        wt + budget >= min_total
    }

    /// Addendum 18g Priority (b) (`+usb`, `#845/#850/#905`): upper-tree Continuous-Q20 LP Strong
    /// Branching (`wt <= max_ulp_wt - 1` subset of `w29_upper_lp_at`).
    #[inline(always)]
    pub fn w29_upper_sb_at(&self, code: &crate::csr::CsrCode, wt: usize, budget: usize) -> bool {
        let max_sb_wt = Self::w29_upper_lp_max_wt(code).saturating_sub(1);
        self.w29_upper_sb && wt <= max_sb_wt && self.w29_upper_lp_at(code, wt, budget)
    }

    /// Addendum 18g `#118` + `#1083` (`+sb2`): stateless upper-tree 2-ply `D2(mode=1)` gate
    /// (`0.00%` on Guardrail-20 `W <= 25`, general orbit-density depth cap, `100%` node-stateless).
    #[inline(always)]
    pub fn w29_upper_sb2_at(
        &self,
        code: &crate::csr::CsrCode,
        wt: usize,
        budget: usize,
    ) -> bool {
        if !self.w29_upper_sb2
            || wt < 2
            || code.max_row > 10
            || !code.single_word_checks
            || wt.saturating_add(budget) < 26
            || budget < 19
        {
            return false;
        }
        let max_wt = if code.max_row <= 6 {
            5
        } else if code.root_reps.len() > 64 {
            2
        } else {
            4
        };
        wt <= max_wt
    }

    /// Addendum 18g `#958` (`+upd2`) + Wave LP-5 (`+lpupd2`): upper-tree full `D2+even_bound_d2(gap=84)`
    /// probe gate. Legacy `+upd2` covers `w <= 8`; `+lpupd2` extends to `w = 9..=10`
    /// (`w_tot >= 24, budget >= 17, 5*wt <= w_tot + 1`: `wt in 2..=5` at `W=24..28`, `2..=6` at `W=29..33`).
    #[inline(always)]
    pub fn w29_upper_pd2_at(
        &self,
        code: &crate::csr::CsrCode,
        wt: usize,
        budget: usize,
    ) -> bool {
        if !self.w29_upper_pd2 || wt < 2 || code.max_row > 10 {
            return false;
        }
        let w_tot = (wt as u128) + (budget as u128);
        let wt_u = wt as u128;
        if code.max_row > 8 {
            self.w29_upper_pd2_w10 && w_tot >= 24 && budget >= 17 && 5 * wt_u <= w_tot + 1
        } else if code.max_row <= 6 {
            w_tot >= 28 && budget >= 20 && 4 * wt_u <= w_tot + 1
        } else {
            w_tot >= 26 && budget >= 21 && 5 * wt_u <= w_tot + 1
        }
    }

    /// Full-lifetime `A8`-frontier-safe `upper_pd2` gate for `s14.rs` (`L7843` & `L9971`):
    /// - On `w <= 8`: 100.000% identical to legacy `!(code.max_row >= 7 && w29_usb_front_guard(state, wt))`.
    /// - On `w >= 9`: guards the ENTIRE lifetime of an active `A8` frontier (`a8_root_active && a8_front_q != u32::MAX`),
    ///   independent of `used_bitboard_d2` and independent of `wt` (`W25-INT-09` deterministic).
    #[inline(always)]
    pub fn w29_upper_pd2_guarded_at(
        &self,
        code: &crate::csr::CsrCode,
        state: &crate::state::SearchState,
        wt: usize,
        budget: usize,
    ) -> bool {
        self.w29_upper_pd2_at(code, wt, budget)
            && if code.max_row >= 9 {
                !(state.a8_root_active && state.a8_front_q != u32::MAX)
            } else {
                code.max_row < 7 || !self.w29_usb_front_guard(state, wt)
            }
    }

    /// Addendum 18g `#108` + `#970` (`+mlp`): stateless cold tight-band mid-tree `#106c` `LP_PP1` gate
    /// (`d2_gap in 1..=8`, `!d4_valid`, `wt > upper_lp_end(code)` disjoint from `+ulp+usb`/`+bb620sb`,
    /// `budget >= 11`, `wt + budget >= 28`; `0.00%` on `W <= 25`, NOT in `has_stateful_replay_depth`).
    #[inline(always)]
    pub fn w29_mid_lp_in_band(
        &self,
        code: &crate::csr::CsrCode,
        state: &crate::state::SearchState,
        wt: usize,
        budget: usize,
    ) -> bool {
        if !self.w29_mid_lp
            || self.w29_pp1_active_for(code)
            || !code.single_word_checks
            || code.max_row > 10
            || wt <= self.upper_lp_end(code)
            || budget < 11
            || wt + budget < 28
            || state.d4_valid
            || !state.used_bitboard_d2
            || state.completion_denom != 2
        {
            return false;
        }
        let parity_step = code.parity.even && ((wt ^ budget) & 1) != 0;
        let eff_b = (budget as i64) - i64::from(parity_step);
        (1..=8).contains(&(2 * eff_b - state.completion_total))
    }

    #[inline(always)]
    pub(crate) fn bb12_owns_upper(&self, code: &crate::csr::CsrCode) -> bool {
        self.w29_bb_upper_sb && crate::csr::is_reg_girth6_bb_w8(code)
    }

    /// Wave BB-14 (`+bbd4zmm`) + Wave 31 `W31-K1` (`+w31v4simd`, bit 4): unified `S12-D4` CPU accelerator bitmask.
    #[inline(always)]
    pub(crate) fn d4_cpu_flags(&self) -> u8 {
        u8::from(self.w23_cpu)
            | (u8::from(self.w25d_m6_d4j) << 1)
            | (u8::from(self.w29_d4_zmm12 || self.w29_s18_fast_cpu) << 2)
            | (u8::from(self.w29_bb_d4_wide_zmm || self.w29_s18_fast_cpu) << 3)
            | (u8::from(self.w31_v4_simd || self.w31_v4_d2d4) << 4)
    }

    // === W31-KERNEL ===
    /// Packed `W31a + W31b` kernel toggle bitmask mirrored onto `SearchState::w31_kernel_flags`.
    #[inline(always)]
    pub(crate) fn w31_kernel_flags(&self) -> u8 {
        u8::from(self.w31_v4_simd)
            | (u8::from(self.w31_sparse_rw) << 1)
            | (u8::from(self.w31_soa_align) << 2)
            | (u8::from(self.w31_s18_512v4) << 3)
            | (u8::from(self.w31_s18_panel) << 4)
            | (u8::from(self.w31_s18_step25) << 5)
            | (u8::from(self.w31_v4_d2d4) << 6)
            | (u8::from(self.w31_coker_v4) << 7)
    }

    // === W32-KERNEL ===
    /// Packed `W32-K1/K2/K3` kernel toggle bitmask mirrored onto `SearchState::w32_kernel_flags`.
    #[inline(always)]
    pub(crate) fn w32_kernel_flags(&self) -> u8 {
        u8::from(self.w32_asym_hom)
            | (u8::from(self.w32_hcut_wide) << 1)
            | (u8::from(self.w32_wide_d2) << 2)
            | (u8::from(self.w32_cut_branch) << 3)
    }

    // === W33-KERNEL ===
    /// Packed `W33-K1/K2/K3` kernel toggle bitmask mirrored onto `SearchState::w33_kernel_flags`.
    #[inline(always)]
    pub(crate) fn w33_kernel_flags(&self) -> u8 {
        u8::from(self.w33_v4_d2d4)
            | (u8::from(self.w33_v4_s18full) << 1)
            | (u8::from(self.w33_v3_fast) << 2)
    }

    /// Wave LP-6 (`+lps18g20`, `+lpck512`, `+lps76w10`): pure-`H` structural predicate true ONLY
    /// on `w in 9..=10` 4-cycle LP codes (`514`, `682`, `640`; false on all BB/PP/`pk_b3`).
    #[inline(always)]
    pub fn is_lp_w10_4cyc(code: &crate::csr::CsrCode) -> bool {
        (9..=10).contains(&code.max_row) && code.w25_nbhd.has_four_cycle
    }

    #[inline(always)]
    pub(crate) fn w29_bb_pd2_paced_at(
        &self,
        code: &crate::csr::CsrCode,
        wt: usize,
        budget: usize,
    ) -> bool {
        self.w29_bb_pd2_paced
            && bb12_mid_band(wt, budget)
            && crate::csr::is_reg_girth6_bb_w8(code)
    }

    #[inline(always)]
    pub(crate) fn price_branch_owns_node(
        &self,
        code: &crate::csr::CsrCode,
        state: &crate::state::SearchState,
        wt: usize,
    ) -> bool {
        let a8_guard = state.a8_root_active
            && (wt == 1 || (code.max_row >= 7 && wt <= 6 && state.a8_front_q != u32::MAX));
        (self.w29_lp_branch || self.w29_lp_branch_only_active(code))
            && wt <= 12
            && !a8_guard
            && matches!(state.w29_lp_price.as_ref(), Some(lp) if lp.active)
    }

    #[inline(always)]
    pub(crate) fn upper_lp_node(
        &self,
        code: &crate::csr::CsrCode,
        state: &crate::state::SearchState,
        wt: usize,
        budget: usize,
        even_enabled: bool,
    ) -> bool {
        if self.bb12_owns_upper(code) {
            bb12_upper_band(wt, budget)
                && even_enabled
                && !self.w29_pp1_active_for(code)
                && !self.price_branch_owns_node(code, state, wt)
        } else {
            self.w29_upper_lp_at(code, wt, budget)
        }
    }

    #[inline(always)]
    pub(crate) fn upper_sb_node(
        &self,
        code: &crate::csr::CsrCode,
        state: &crate::state::SearchState,
        wt: usize,
        budget: usize,
        even_enabled: bool,
    ) -> bool {
        if self.bb12_owns_upper(code) {
            self.upper_lp_node(code, state, wt, budget, even_enabled)
                && pp1_warm_here(code, state)
        } else {
            self.w29_upper_sb_at(code, wt, budget) && !self.w29_usb_front_guard(state, wt)
        }
    }

    #[inline(always)]
    pub(crate) fn upper_lp_end(&self, code: &crate::csr::CsrCode) -> usize {
        if self.bb12_owns_upper(code) {
            6
        } else {
            Self::w29_upper_lp_max_wt(code)
        }
    }

    /// Addendum 18g `#108` + `#970` (`+pd2p`): 100% node-local `mode = 3` paced `C1/C2` gate for
    /// `w <= 6` `S23` probes across ALL depths (`budget >= 11`, `wt + budget >= 28`; `0.00%` on
    /// `w >= 7` & `W <= 25`, NOT in `has_stateful_replay_depth`).
    #[inline(always)]
    pub fn w29_pd2p_s23_at(
        &self,
        code: &crate::csr::CsrCode,
        wt: usize,
        budget: usize,
    ) -> bool {
        self.w29_probe_d2_paced && code.max_row <= 6 && budget >= 11 && wt + budget >= 28
    }

    /// Addendum 18g `#110` (`+mpd2`): peak-cliff `S76` `probe_d2_mode = 4` gate
    /// (`w = 7..=10, b >= 14, W >= 26, cur_d4_gap <= 24`; `0%` on `W <= 25` Guardrail-20).
    #[inline(always)]
    /// Active iff zero-tax lean `wt <= 12` branch-only LP mode (`+lpbrw6` for `w <= 6`,
    /// `+lpbrwide` for `w <= 10`) is enabled without full `lpprice`.
    #[inline(always)]
    pub fn w29_lp_branch_only_active(&self, code: &crate::csr::CsrCode) -> bool {
        ((self.w29_lp_branch_w6 && code.max_row <= 6)
            || (self.w29_lp_branch_wide && code.max_row <= 10))
            && !self.w29_lp_price
            && !self.w29_lp_compose
            && !self.w29_lp_schur
    }

    /// True iff `state.w29_lp_price` scratch should be allocated for `code`.
    #[inline(always)]
    pub fn w29_lp_price_needed(&self, code: &crate::csr::CsrCode) -> bool {
        self.w29_lp_price || self.w29_lp_branch_only_active(code)
    }

    pub fn w29_mid_pd2_at(
        &self,
        code: &crate::csr::CsrCode,
        wt: usize,
        budget: usize,
        cur_d4_gap: i64,
    ) -> bool {
        Self::mid_pd2_in_band(self.w29_mid_pd2, code.max_row, wt, budget, cur_d4_gap)
    }

    #[inline(always)]
    fn mid_pd2_in_band(
        enabled: bool,
        max_row: usize,
        wt: usize,
        budget: usize,
        cur_d4_gap: i64,
    ) -> bool {
        enabled
            && (7..=10).contains(&max_row)
            && budget >= 14
            && wt + budget >= 26
            && cur_d4_gap <= 24
    }

    /// Connected-frontier guard (`#107` `U4`): at `wt <= 3` when `A8` owns an active connected
    /// frontier check (`a8_front_q != u32::MAX`) and neither `D4` nor bitboard `D2` ran, preserve
    /// `select_check`'s connected check rather than jumping to a disconnected check under `+usb`.
    #[inline(always)]
    pub fn w29_usb_front_guard(
        &self,
        state: &crate::state::SearchState,
        wt: usize,
    ) -> bool {
        self.w9_a8_frontier
            && wt <= 3
            && state.a8_root_active
            && state.a8_front_q != u32::MAX
            && !state.u_alive_valid
            && !state.d4_valid
            && !state.used_bitboard_d2
    }
}

#[inline(always)]
pub(crate) fn bb12_upper_band(wt: usize, budget: usize) -> bool {
    (4..=6).contains(&wt) && budget >= 20 && wt.saturating_add(budget) >= 28
}

#[inline(always)]
pub(crate) fn bb12_mid_band(wt: usize, budget: usize) -> bool {
    wt >= 7 && budget >= 14 && wt.saturating_add(budget) >= 28
}

#[inline(always)]
pub(crate) fn pp1_warm_here(
    code: &crate::csr::CsrCode,
    state: &crate::state::SearchState,
) -> bool {
    matches!(
        state.w29_pp1.as_ref(),
        Some(sc) if sc.has_warm_slot(state.frames.len(), code)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composable_w27_base_modifiers_match_presets() {
        assert!(!W6Flags::default().w26_sym_canon);
        let legacy = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
        assert!(!legacy.w26_sym_canon);

        let base = W6Flags::from_protocol_token("w27-base").expect("w27-base");
        assert!(base.w27_p1_wide && base.w27_p3d_midceil && base.w27_p3e_bz && base.w27_lift4);
        assert!(
            !base.w26_r1_quotient
                && !base.w26_r2_s512_s40c
                && !base.w26_r3a_s87_5bin
                && !base.w26_r3b_free_par
                && !base.w26_sym_canon
                && !base.w27_p1_tjoin
                && !base.w27_p2a_s86_warm
                && !base.w27_p2c_shortforest
        );

        let mut expected_sym = base;
        expected_sym.w26_sym_canon = true;
        for modifier in [
            "sym",
            "symcanon",
            "w26-sym",
            "w26_sym",
            "w26-symcanon",
            "w26_sym_canon",
        ] {
            let tok = format!("w27-base+{modifier}");
            assert_eq!(W6Flags::from_protocol_token(&tok), Some(expected_sym));
        }

        let mut standalone_sym = legacy;
        standalone_sym.w26_sym_canon = true;
        assert_eq!(W6Flags::from_protocol_token("w26-sym"), Some(standalone_sym));
        assert!(W6Flags::from_protocol_token("w26-all")
            .expect("w26-all")
            .w26_sym_canon);

        let full_composed =
            W6Flags::from_protocol_token("w27-base+r1+r2+r3+sym+p2a+p2b+p2c").expect("composed");
        let full_preset = W6Flags::from_protocol_token("w27-all").expect("w27-all");
        assert!(full_preset.w26_sym_canon);
        assert_eq!(full_composed, full_preset);
        assert!(W6Flags::from_protocol_token("w27-base+unknown").is_none());
        assert!(W6Flags::from_protocol_token("w27-base+").is_none());
    }

    #[test]
    fn composable_w28_clean_modifiers_match_presets() {
        let legacy = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
        assert!(
            !legacy.w28_sym_fast
                && !legacy.w28_unclamp_m180
                && !legacy.w28_unclamp_w9
                && !legacy.w28_r1_pp1
                && !legacy.w28_r2a_branch
                && !legacy.w28_r2b_replay
                && !legacy.w28_r3a_col2
                && !legacy.w28_r3b_coset
        );

        let base = W6Flags::from_protocol_token("w28-base").expect("w28-base");
        assert!(base.w28_sym_fast && base.w28_unclamp_m180 && !base.w28_unclamp_w9);
        assert!(!base.w26_r1_quotient && base.w26_sym_canon);

        let clean = W6Flags::from_protocol_token("p_best_w28").expect("p_best_w28");
        let clean_all = W6Flags::from_protocol_token("w28-all").expect("w28-all");
        let composed = W6Flags::from_protocol_token("w28-base+r2b+r3").expect("w28-base+r2b+r3");
        assert_eq!(clean, clean_all);
        assert_eq!(clean, composed);
        assert!(!clean.w28_r1_pp1 && !clean.w28_r2a_branch);
        assert!(clean.w28_r2b_replay && clean.w28_r3a_col2 && clean.w28_r3b_coset);

        let w9 = W6Flags::from_protocol_token("p_best_w28+w9g24").expect("p_best_w28+w9g24");
        assert!(w9.w28_unclamp_w9 && !w9.w24a_probe_d2);
        let pd2 = W6Flags::from_protocol_token("p_best_w28+pd2").expect("p_best_w28+pd2");
        assert!(!pd2.w28_unclamp_w9 && pd2.w24a_probe_d2);
        let both =
            W6Flags::from_protocol_token("p_best_w28+w9g24+pd2").expect("p_best_w28+w9g24+pd2");
        assert!(both.w28_unclamp_w9 && both.w24a_probe_d2);

        assert!(!legacy.w29_r1_pp1 && !clean.w29_r1_pp1);
        let w29 = W6Flags::from_protocol_token("w29-r1").expect("w29-r1");
        let w29_comp = W6Flags::from_protocol_token("p_best_w28+w29r1").expect("p_best_w28+w29r1");
        assert_eq!(w29, w29_comp);
        assert!(w29.w29_r1_pp1 && w29.w29_r1_rc_block);
        let w29_norc = W6Flags::from_protocol_token("w29-r1-norc").expect("w29-r1-norc");
        assert!(w29_norc.w29_r1_pp1 && !w29_norc.w29_r1_rc_block);
        assert!(!legacy.w29_fast_a3 && !clean.w29_fast_a3 && !w29.w29_fast_a3);
        assert!(
            !legacy.w29_stage2_pace
                && !clean.w29_stage2_pace
                && !w29.w29_stage2_pace
                && !w29.w29_r1_hop1
                && !w29.w29_r1_zero_child_pivots
                && !w29.w29_r1_min_b10
                && !w29.w29_r1_w7_only
                && !w29.w29_pp1_tight_d4
                && !w29.w29_child_piv_pace
                && !w29.w29_pre_d2_screen
                && !w29.w29_replay_128
                && !w29.w29_s24_modern
                && !w29.w29_upper_lp
                && !w29.w29_upper_sb
                && !w29.w29_s76_failfirst
                && !w29.w29_s18_inherit
                && !w29.w29_a3_pack_mitm
                && !w29.w29_rank4_hyperplane
                && !w29.w29_a5_highdeg
                && !w29.w29_s18_fixpoint
                && !w29.w29_s24_paced
                && !w29.w29_pow150_84
                && !w29.w29_upper_pd2
                && !w29.w29_mid_lp
                && !w29.w29_probe_d2_paced
                && !w29.w29_c2_bridge6
                && !w29.w29_coker_512
                && !w29.w29_s11b_gap4
                && !w29.w29_s11b_gap6
                && !w29.w29_mid_pd2
                && !w29.w29_s512_s40c_3r
                && !w29.w29_s18_fixpoint3
                && !w29.w29_s18_fixpoint_lean
                && !w29.w29_s24_trimmed
                && !w29.w29_s18_early_prune
                && !w29.w29_upper_sb2
                && !w29.w29_d4_prescreen
                && !w29.w29_s18_high_budget
                && !w29.w29_s81_wf_w6
                && !w29.w29_lp_s18_deep
                && !w29.w29_upper_lp_w24
                && !w29.w29_pp_moat
                && !w29.w29_pp_moat_nolock
                && !w29.w29_pp_moat_d4only
                && !w29.w29_pp_moat_fib
                && !w29.w29_bb_canon
        );
        let w29_fa3 = W6Flags::from_protocol_token(
            "w29-r1+fa3+s2p+hop1+zchild+minb10+w7+pp1d4+cpiv+prepp1+r128+s24m+usb+s76ff+s18inh+a3pm+r4hp+a5hd+s18fp+s24p+p84+upd2+mlp+pd2p+c2b6+ck512+s11b4+s11b6+mpd2+s512c+s18fp3+s18fpl+s24t+s18ep+sb2+d4p+s18hb+w6wf+lps18+ulplp+ppmoat+ppnolock+ppd4+ppfib+bbc",
        )
        .expect(
            "w29-r1+fa3+s2p+hop1+zchild+minb10+w7+pp1d4+cpiv+prepp1+r128+s24m+usb+s76ff+s18inh+a3pm+r4hp+a5hd+s18fp+s24p+p84+upd2+mlp+pd2p+c2b6+ck512+s11b4+s11b6+mpd2+s512c+s18fp3+s18fpl+s24t+s18ep+sb2+d4p+s18hb+w6wf+lps18+ulplp+ppmoat+ppnolock+ppd4+ppfib+bbc",
        );
        assert!(
            w29_fa3.w29_r1_pp1
                && w29_fa3.w29_fast_a3
                && w29_fa3.w29_stage2_pace
                && w29_fa3.w29_r1_hop1
                && w29_fa3.w29_r1_zero_child_pivots
                && w29_fa3.w29_r1_min_b10
                && w29_fa3.w29_r1_w7_only
                && w29_fa3.w29_pp1_tight_d4
                && w29_fa3.w29_child_piv_pace
                && w29_fa3.w29_pre_d2_screen
                && w29_fa3.w29_replay_128
                && w29_fa3.w29_s24_modern
                && w29_fa3.w29_upper_lp
                && w29_fa3.w29_upper_sb
                && w29_fa3.w29_s76_failfirst
                && w29_fa3.w29_s18_inherit
                && w29_fa3.w29_a3_pack_mitm
                && w29_fa3.w29_rank4_hyperplane
                && w29_fa3.w29_a5_highdeg
                && w29_fa3.w29_s18_fixpoint
                && w29_fa3.w29_s24_paced
                && w29_fa3.w29_pow150_84
                && w29_fa3.w29_upper_pd2
                && w29_fa3.w29_mid_lp
                && w29_fa3.w29_probe_d2_paced
                && w29_fa3.w29_c2_bridge6
                && w29_fa3.w29_coker_512
                && w29_fa3.w29_s11b_gap4
                && w29_fa3.w29_s11b_gap6
                && w29_fa3.w29_mid_pd2
                && w29_fa3.w29_s512_s40c_3r
                && w29_fa3.w29_s18_fixpoint3
                && w29_fa3.w29_s18_fixpoint_lean
                && w29_fa3.w29_s24_trimmed
                && w29_fa3.w29_s18_early_prune
                && w29_fa3.w29_upper_sb2
                && w29_fa3.w29_d4_prescreen
                && w29_fa3.w29_s18_high_budget
                && w29_fa3.w29_s81_wf_w6
                && w29_fa3.w29_lp_s18_deep
                && w29_fa3.w29_upper_lp_w24
                && w29_fa3.w29_pp_moat
                && w29_fa3.w29_pp_moat_nolock
                && w29_fa3.w29_pp_moat_d4only
                && w29_fa3.w29_pp_moat_fib
                && w29_fa3.w29_bb_canon
        );
        let w25d = W6Flags::from_protocol_token("w25d-final").expect("w25d-final");
        assert!(
            !w25d.w29_s81_wf_w6
                && !w25d.w29_lp_s18_deep
                && !w25d.w29_upper_lp_w24
                && !w25d.w29_pp_moat
                && !w25d.w29_pp_moat_nolock
                && !w25d.w29_pp_moat_d4only
                && !w25d.w29_pp_moat_fib
                && !w25d.w29_bb_canon
        );
        let ulplp = W6Flags::from_protocol_token("w25d-final+ulp+ulplp").expect("ulplp");
        let ulp_only = W6Flags::from_protocol_token("w25d-final+ulp").expect("ulp");
        let mk_code = |w: usize| {
            let prob = qedist_core::lp::SectorProblem {
                label: format!("w6_flags_w{w}"),
                sector: qedist_core::code::Sector::X,
                n: 16,
                checks: vec![qedist_core::algebra::BitVec::from_support(
                    16,
                    &(0..w).collect::<Vec<_>>(),
                )
                .expect("bv")],
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            crate::csr::CsrCode::from_sector_problem(&prob).expect("csr")
        };
        let c_w8 = mk_code(8);
        let c_w9 = mk_code(9);
        assert!(!ulplp.w29_upper_lp_at(&c_w8, 1, 24)); // w <= 8, W=25 stays off
        assert!(!ulp_only.w29_upper_lp_at(&c_w9, 1, 23)); // W=24 off without +ulplp
        assert!(ulplp.w29_upper_lp_at(&c_w9, 1, 23)); // w >= 9, W=24 on with +ulplp
        assert!(W6Flags::mid_pd2_in_band(true, 8, 9, 19, 24));
        assert!(!W6Flags::mid_pd2_in_band(true, 6, 9, 19, 24)); // w <= 6 off
        assert!(!W6Flags::mid_pd2_in_band(true, 8, 9, 16, 24)); // W = 25 off
        assert!(!W6Flags::mid_pd2_in_band(true, 8, 9, 19, 25)); // d4_gap > 24 off
        let mlp_only = W6Flags::from_protocol_token("w28-base+s2p+mlp").expect("mlp");
        let pd2p_only = W6Flags::from_protocol_token("w28-base+s2p+pd2p").expect("pd2p");
        assert!(mlp_only.w29_mid_lp && !mlp_only.w29_probe_d2_paced);
        assert!(!pd2p_only.w29_mid_lp && pd2p_only.w29_probe_d2_paced);
    }

    #[test]
    fn bbc2_and_lp1b_are_additive_on_w25d_final() {
        let base = W6Flags::from_protocol_token("w25d-final").unwrap();
        assert!(!base.w29_bb_quot_coset);
        assert!(!base.w29_lp_price && !base.w29_lp_schur && !base.w29_lp_branch && !base.w29_lp_seed6);
        assert!(W6Flags::from_protocol_token("w25d-final+bbc2").unwrap().w29_bb_quot_coset);
        let lp = W6Flags::from_protocol_token("w25d-final+lpschur+lpbr+lpseed6").unwrap();
        assert!(lp.w29_lp_price && lp.w29_lp_schur && lp.w29_lp_branch && lp.w29_lp_seed6);
    }

    #[test]
    fn w30d_pp2_and_bb4_flags_are_additive_on_w25d_final() {
        for base_tok in ["w25d-final", "p_best_w28", "w29-r1"] {
            let b = W6Flags::from_protocol_token(base_tok).unwrap();
            assert!(!b.w29_pp2_radar && !b.w29_pp2_s87 && !b.w29_pp2_branch);
            assert!(!b.w29_bb_wide_s18 && !b.w29_bb_s18_deep);
        }
        let pp2 = W6Flags::from_protocol_token("w25d-final+pp2").unwrap();
        assert!(pp2.w29_pp_moat && pp2.w29_pp2_radar && pp2.w29_pp2_s87 && pp2.w29_pp2_branch);
        let pp2_split =
            W6Flags::from_protocol_token("w25d-final+pp2radar+pp2s87+pp2branch").unwrap();
        assert!(
            pp2_split.w29_pp_moat
                && pp2_split.w29_pp2_radar
                && pp2_split.w29_pp2_s87
                && pp2_split.w29_pp2_branch
        );
        let bbc4 = W6Flags::from_protocol_token("w25d-final+bbc4").unwrap();
        assert!(bbc4.w29_bb_wide_s18 && bbc4.w29_bb_s18_deep);
        let st_cpu = W6Flags::from_protocol_token("w29-bbcpu").unwrap();
        assert!(st_cpu.w29_bb_wide_s18 && !st_cpu.w29_bb_s18_deep);
        let st_s18 = W6Flags::from_protocol_token("w29-bbs18").unwrap();
        assert!(!st_s18.w29_bb_wide_s18 && st_s18.w29_bb_s18_deep);
        let st_c4 = W6Flags::from_protocol_token("w29-bbc4").unwrap();
        assert!(st_c4.w29_bb_wide_s18 && st_c4.w29_bb_s18_deep);

        let base = W6Flags::from_protocol_token("w25d-final").unwrap();
        assert!(!base.w29_bb_fib64_moat && !base.w29_bb_branch && !base.w29_bb_coker_fast);
        let c3 = W6Flags::from_protocol_token("w25d-final+bbc3").unwrap();
        assert!(c3.w29_bb_fib64_moat && !c3.w29_bb_branch && !c3.w29_bb_coker_fast);
        let c5 = W6Flags::from_protocol_token("w25d-final+bbc5").unwrap();
        assert!(!c5.w29_bb_fib64_moat && c5.w29_bb_branch && c5.w29_bb_coker_fast);
        let st_c3 = W6Flags::from_protocol_token("w29-bbc3").unwrap();
        assert!(st_c3.w29_bb_fib64_moat);
        assert!(
            !base.w29_lp_compose
                && !base.w29_bb_fib_schur
                && !base.w29_bb_s76_fallback
                && !base.w29_bb_s76_full
        );
        let lpcomp = W6Flags::from_protocol_token("w25d-final+lpcomp").unwrap();
        assert!(lpcomp.w29_lp_price && lpcomp.w29_lp_compose);
        let c6 = W6Flags::from_protocol_token("w25d-final+bbc6").unwrap();
        assert!(c6.w29_bb_fib_schur && c6.w29_bb_s76_fallback && !c6.w29_bb_s76_full);
        let full = W6Flags::from_protocol_token("w25d-final+bbs76full").unwrap();
        assert!(!full.w29_bb_fib_schur && !full.w29_bb_s76_fallback && full.w29_bb_s76_full);
        let st_c6 = W6Flags::from_protocol_token("w29-bbc6").unwrap();
        assert!(st_c6.w29_bb_fib_schur && st_c6.w29_bb_s76_fallback);
        assert!(!base.w29_lp_coker_fast);
        let lpck = W6Flags::from_protocol_token("w25d-final+lpck").unwrap();
        assert!(lpck.w29_lp_coker_fast);
        let st_lpck = W6Flags::from_protocol_token("w29-lpck").unwrap();
        assert!(st_lpck.w29_lp_coker_fast);
        assert!(!base.w29_bb_a3_d2);
        let a3d2 = W6Flags::from_protocol_token("w25d-final+bba3d2").unwrap();
        assert!(a3d2.w29_bb_a3_d2);
        let st_a3d2 = W6Flags::from_protocol_token("w29-bba3d2").unwrap();
        assert!(st_a3d2.w29_bb_a3_d2);
        assert!(!base.w29_lp_branch_w6);
        let lpbrw6 = W6Flags::from_protocol_token("w25d-final+lpbrw6").unwrap();
        assert!(lpbrw6.w29_lp_branch_w6 && !lpbrw6.w29_lp_price && !lpbrw6.w29_lp_schur);
        assert!(
            !base.w29_s18_cuts24
                && !base.w29_pp_smart_pace
                && !base.w29_s18_fast_cpu
                && !base.w29_pp_wide28
        );
        let c24 = W6Flags::from_protocol_token("w25d-final+s18c24").unwrap();
        assert!(c24.w29_s18_cuts24 && !c24.w29_pp_smart_pace && !c24.w29_s18_fast_cpu);
        let pace = W6Flags::from_protocol_token("w25d-final+pppace").unwrap();
        assert!(!pace.w29_s18_cuts24 && pace.w29_pp_smart_pace && !pace.w29_s18_fast_cpu);
        let fast = W6Flags::from_protocol_token("w25d-final+s18fast").unwrap();
        assert!(!fast.w29_s18_cuts24 && !fast.w29_pp_smart_pace && fast.w29_s18_fast_cpu);
        let pp3 = W6Flags::from_protocol_token("w25d-final+pp3").unwrap();
        assert!(
            pp3.w29_s18_cuts24
                && pp3.w29_pp_smart_pace
                && pp3.w29_s18_fast_cpu
                && !pp3.w29_pp_wide28
        );
        let pp3w = W6Flags::from_protocol_token("w25d-final+pp3+ppw28").unwrap();
        assert!(
            pp3w.w29_s18_cuts24
                && pp3w.w29_pp_smart_pace
                && pp3w.w29_s18_fast_cpu
                && pp3w.w29_pp_wide28
        );
        let st_pp3 = W6Flags::from_protocol_token("w29-pp3").unwrap();
        assert!(st_pp3.w29_s18_cuts24 && st_pp3.w29_pp_smart_pace && st_pp3.w29_s18_fast_cpu);
        assert!(!base.w29_bb_s18_vec);
        let bbvec = W6Flags::from_protocol_token("w25d-final+bbvec").unwrap();
        assert!(bbvec.w29_bb_s18_vec);
        let st_bbvec = W6Flags::from_protocol_token("w29-bbvec").unwrap();
        assert!(st_bbvec.w29_bb_s18_vec);
        assert!(!base.w29_bb_full_trans_a8 && !base.w29_s18_pw2_k2);
        let bb9a = W6Flags::from_protocol_token("w25d-final+bb620a8").unwrap();
        assert!(bb9a.w29_bb_full_trans_a8 && !bb9a.w29_s18_pw2_k2);
        let bb9b = W6Flags::from_protocol_token("w25d-final+pw2k2").unwrap();
        assert!(!bb9b.w29_bb_full_trans_a8 && bb9b.w29_s18_pw2_k2);
        assert!(W6Flags::from_protocol_token("w29-bb620a8").unwrap().w29_bb_full_trans_a8);
        assert!(W6Flags::from_protocol_token("w29-pw2k2").unwrap().w29_s18_pw2_k2);
        assert!(
            !base.w29_pp4_zca2
                && !base.w29_pp4_fdeg
                && !base.w29_pp4_emit
                && !base.w29_pp4_dscat
                && !base.w29_pp4_d8
        );
        let pp4cpu = W6Flags::from_protocol_token("w25d-final+pp4cpu").unwrap();
        assert!(
            pp4cpu.w29_pp4_zca2
                && pp4cpu.w29_pp4_fdeg
                && pp4cpu.w29_pp4_emit
                && !pp4cpu.w29_pp4_dscat
                && !pp4cpu.w29_pp4_d8
        );
        let pp4 = W6Flags::from_protocol_token("w25d-final+pp4").unwrap();
        assert!(
            pp4.w29_pp4_zca2
                && pp4.w29_pp4_fdeg
                && pp4.w29_pp4_emit
                && pp4.w29_pp4_dscat
                && pp4.w29_pp4_d8
        );
        assert!(W6Flags::from_protocol_token("w29-s18zca2").unwrap().w29_pp4_zca2);
        assert!(W6Flags::from_protocol_token("w29-s18fdeg").unwrap().w29_pp4_fdeg);
        assert!(W6Flags::from_protocol_token("w29-s18emit").unwrap().w29_pp4_emit);
        assert!(W6Flags::from_protocol_token("w29-s18dscat").unwrap().w29_pp4_dscat);
        assert!(W6Flags::from_protocol_token("w29-s18d8").unwrap().w29_pp4_d8);
        assert_eq!(W6Flags::from_protocol_token("w29-pp4cpu").unwrap(), pp4cpu);
        assert_eq!(W6Flags::from_protocol_token("w29-pp4").unwrap(), pp4);
        assert!(!base.w29_lp_branch_wide && !base.w29_d4_zmm12);
        let lpbrw = W6Flags::from_protocol_token("w25d-final+lpbrwide").unwrap();
        assert!(
            lpbrw.w29_lp_branch_wide
                && !lpbrw.w29_lp_price
                && !lpbrw.w29_lp_branch
                && !lpbrw.w29_lp_branch_w6
        );
        let d4z = W6Flags::from_protocol_token("w25d-final+lpd4zmm").unwrap();
        assert!(d4z.w29_d4_zmm12);
        assert!(W6Flags::from_protocol_token("w29-lpbrwide").unwrap().w29_lp_branch_wide);
        assert!(W6Flags::from_protocol_token("w29-lpd4zmm").unwrap().w29_d4_zmm12);
        let mk_lp_code = |w: usize| {
            let prob = qedist_core::lp::SectorProblem {
                label: format!("lp4_w{w}"),
                sector: qedist_core::code::Sector::X,
                n: 16,
                checks: vec![qedist_core::algebra::BitVec::from_support(
                    16,
                    &(0..w).collect::<Vec<_>>(),
                )
                .unwrap()],
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            crate::csr::CsrCode::from_sector_problem(&prob).unwrap()
        };
        assert!(lpbrw.w29_lp_branch_only_active(&mk_lp_code(6)));
        assert!(lpbrw.w29_lp_branch_only_active(&mk_lp_code(10)));
        assert!(!lpbrw.w29_lp_branch_only_active(&mk_lp_code(12)));
        assert!(
            !base.w29_w6_wf_pace
                && !base.w29_d2_dw12_g2first
                && !base.w29_bb11_cpu_pack
                && !base.w29_pp5_b2av
                && !base.w29_pp5_ortho
                && !base.w29_pp5_stall
                && !base.w29_pp5_s18cpu
        );
        let bb10a = W6Flags::from_protocol_token("w25d-final+w6wfpace").unwrap();
        assert!(bb10a.w29_w6_wf_pace && !bb10a.w29_d2_dw12_g2first);
        let bb10b = W6Flags::from_protocol_token("w25d-final+d2zmm").unwrap();
        assert!(!bb10b.w29_w6_wf_pace && bb10b.w29_d2_dw12_g2first);
        let bb11 = W6Flags::from_protocol_token("w25d-final+bb11cpu").unwrap();
        assert!(bb11.w29_bb11_cpu_pack);
        assert_eq!(W6Flags::from_protocol_token("w29-w6wfpace").unwrap(), bb10a);
        assert_eq!(W6Flags::from_protocol_token("w29-d2zmm").unwrap(), bb10b);
        assert_eq!(W6Flags::from_protocol_token("w29-bb11cpu").unwrap(), bb11);
        let pp5a = W6Flags::from_protocol_token("w25d-final+ppb2av").unwrap();
        assert!(pp5a.w29_pp5_b2av && !pp5a.w29_pp5_ortho && !pp5a.w29_pp5_stall && !pp5a.w29_pp5_s18cpu);
        let pp5b = W6Flags::from_protocol_token("w25d-final+pportho").unwrap();
        assert!(pp5b.w29_pp5_b2av && pp5b.w29_pp5_ortho && !pp5b.w29_pp5_stall);
        let pp5c = W6Flags::from_protocol_token("w25d-final+ppstall").unwrap();
        assert!(pp5c.w29_pp5_b2av && pp5c.w29_pp5_ortho && pp5c.w29_pp5_stall);
        let pp5d = W6Flags::from_protocol_token("w25d-final+s18cpu5").unwrap();
        assert!(pp5d.w29_pp5_s18cpu && !pp5d.w29_pp5_b2av);
        let pp5 = W6Flags::from_protocol_token("w25d-final+pp5").unwrap();
        assert!(pp5.w29_pp5_b2av && pp5.w29_pp5_ortho && !pp5.w29_pp5_stall && pp5.w29_pp5_s18cpu);
        assert_eq!(W6Flags::from_protocol_token("w29-ppb2av").unwrap(), pp5a);
        assert_eq!(W6Flags::from_protocol_token("w29-pportho").unwrap(), pp5b);
        assert_eq!(W6Flags::from_protocol_token("w29-ppstall").unwrap(), pp5c);
        assert_eq!(W6Flags::from_protocol_token("w29-s18cpu5").unwrap(), pp5d);
        assert_eq!(W6Flags::from_protocol_token("w29-pp5").unwrap(), pp5);

        // Wave LP-5 (`+lpbrres`, `+lpupd2`, `+lpckk2`) flag parsing & A8-frontier guard invariants.
        assert!(!base.w29_lp_branch_res && !base.w29_upper_pd2_w10 && !base.w29_lp_coker_k2);
        let upd2_only = W6Flags::from_protocol_token("w25d-final+upd2").unwrap();
        assert!(upd2_only.w29_upper_pd2 && !upd2_only.w29_upper_pd2_w10);
        let lpupd2 = W6Flags::from_protocol_token("w25d-final+lpupd2").unwrap();
        assert!(lpupd2.w29_upper_pd2 && lpupd2.w29_upper_pd2_w10);
        let lpbrres = W6Flags::from_protocol_token("w25d-final+lpbrres").unwrap();
        assert!(lpbrres.w29_lp_branch_res && !lpbrres.w29_lp_price && !lpbrres.w29_lp_branch_wide);
        let lpckk2 = W6Flags::from_protocol_token("w25d-final+lpckk2").unwrap();
        assert!(lpckk2.w29_lp_coker_k2 && !lpckk2.w29_lp_coker_fast);
        let st_lpbrres = W6Flags::from_protocol_token("w29-lpbrres").unwrap();
        assert!(st_lpbrres.w29_lp_branch_wide && st_lpbrres.w29_lp_branch_res);
        let st_lpupd2 = W6Flags::from_protocol_token("w29-lpupd2").unwrap();
        assert!(st_lpupd2.w29_upper_pd2 && st_lpupd2.w29_upper_pd2_w10);
        let st_lpckk2 = W6Flags::from_protocol_token("w29-lpckk2").unwrap();
        assert!(st_lpckk2.w29_lp_coker_fast && st_lpckk2.w29_lp_coker_k2);

        let c10 = mk_lp_code(10);
        let c12 = mk_lp_code(12);
        assert!(!upd2_only.w29_upper_pd2_at(&c10, 2, 22));
        assert!(lpupd2.w29_upper_pd2_at(&c10, 2, 22)); // W=24, b=22, 5*2<=25
        assert!(lpupd2.w29_upper_pd2_at(&c10, 5, 19)); // W=24, b=19, 5*5<=25
        assert!(lpupd2.w29_upper_pd2_at(&c10, 6, 23)); // W=29, b=23, 5*6<=30
        assert!(!lpupd2.w29_upper_pd2_at(&c10, 1, 25)); // wt==1
        assert!(!lpupd2.w29_upper_pd2_at(&c10, 6, 16)); // b<17
        assert!(!lpupd2.w29_upper_pd2_at(&c10, 2, 21)); // W=23<24
        assert!(!lpupd2.w29_upper_pd2_at(&c12, 2, 25)); // max_row>10
        let mut st10 = crate::state::SearchState::new(&c10, 40);
        st10.a8_root_active = true;
        st10.a8_front_q = 5;
        st10.used_bitboard_d2 = true;
        assert!(!lpupd2.w29_upper_pd2_guarded_at(&c10, &st10, 3, 21));
        assert!(!lpupd2.w29_upper_pd2_guarded_at(&c10, &st10, 7, 27));
        st10.a8_front_q = u32::MAX;
        assert!(lpupd2.w29_upper_pd2_guarded_at(&c10, &st10, 3, 21));

        // Wave BB-12 (`+bb620sb`, `+bbpd2p`, `+bbs18g24`, `+bb12`) & Wave BB-13 (`+bb13cpu`) tokens & bands.
        assert!(
            !base.w29_bb_upper_sb
                && !base.w29_bb_pd2_paced
                && !base.w29_bb_s18_g24
                && !base.w29_bb13_cpu
                && !base.w30_auto
        );
        let bb12 = W6Flags::from_protocol_token("w25d-final+bb12").unwrap();
        assert!(
            bb12.w29_bb_upper_sb
                && bb12.w29_bb_pd2_paced
                && bb12.w29_bb_s18_g24
                && !bb12.w29_upper_lp
                && !bb12.w29_upper_sb
                && !bb12.w29_s18_cuts24
        );
        let bb12_parts =
            W6Flags::from_protocol_token("w25d-final+bb620sb+bbpd2p+bbs18g24").unwrap();
        assert_eq!(bb12, bb12_parts);
        let bb13 = W6Flags::from_protocol_token("w25d-final+bb13cpu").unwrap();
        assert!(bb13.w29_bb13_cpu && !bb13.w29_bb_upper_sb);
        assert!(!bb12_upper_band(3, 25));
        assert!(bb12_upper_band(4, 24));
        assert!(bb12_upper_band(6, 22));
        assert!(!bb12_upper_band(6, 19));
        assert!(!bb12_upper_band(7, 22));
        assert!(!bb12_mid_band(6, 22));
        assert!(bb12_mid_band(7, 21));
        assert!(bb12_mid_band(14, 14));
        assert!(!bb12_mid_band(15, 13));
        assert!(!bb12_mid_band(7, 20));
    }

    #[test]
    fn w30_auto_modifier_order_and_class_routing() {
        // Longest-alias & exact left-to-right override order (including hyphenated aliases).
        assert_eq!(W6Flags::w30_auto_modifiers("w30-auto"), Some(vec![]));
        assert_eq!(
            W6Flags::w30_auto_modifiers("w30-auto+bb12"),
            Some(vec![(true, "bb12".to_string())])
        );
        assert_eq!(
            W6Flags::w30_auto_modifiers("w30-auto+w6wfpace-w6wf"),
            Some(vec![
                (true, "w6wfpace".to_string()),
                (false, "w6wf".to_string())
            ])
        );
        assert_eq!(
            W6Flags::w30_auto_modifiers("w30-auto-w29-bbvec+p1-wide"),
            Some(vec![
                (false, "w29-bbvec".to_string()),
                (true, "p1-wide".to_string())
            ])
        );
        assert!(W6Flags::w30_auto_modifiers("w30-auto+not-an-alias").is_none());

        // Order sensitivity: `+bb12-bb12` != `-bb12+bb12`.
        let facts_wide = W30AutoFacts {
            n: 620,
            m: 310,
            max_row: 8,
            four_cycle_sites: 0,
        };
        let off_then_on =
            W6Flags::w30_auto_resolve("w30-auto-bb12+bb12", Some(facts_wide), 29).unwrap();
        let on_then_off =
            W6Flags::w30_auto_resolve("w30-auto+bb12-bb12", Some(facts_wide), 29).unwrap();
        assert!(off_then_on.w29_bb_upper_sb && off_then_on.w29_bb_pd2_paced && off_then_on.w29_bb_s18_g24);
        assert!(!on_then_off.w29_bb_upper_sb && !on_then_off.w29_bb_pd2_paced && !on_then_off.w29_bb_s18_g24);
        assert!(
            !W6Flags::w30_auto_resolve("w30-auto-w29-bbvec", Some(facts_wide), 29)
                .unwrap()
                .w29_bb_s18_vec
        );

        // Cutoff guardrail boundary: `0` and `>= 22` classify; `1..=21` => Fallback (`#1319` #1).
        let facts_w6 = W30AutoFacts {
            n: 1512,
            m: 756,
            max_row: 6,
            four_cycle_sites: 0,
        };
        let facts_lp_full = W30AutoFacts {
            n: 514,
            m: 257,
            max_row: 10,
            four_cycle_sites: 514,
        };
        let facts_lp_part = W30AutoFacts {
            n: 640,
            m: 320,
            max_row: 10,
            four_cycle_sites: 288,
        };
        assert_eq!(W30AutoFacts::class(Some(facts_wide), 20), W30_CLASS_FALLBACK);
        assert_eq!(W30AutoFacts::class(Some(facts_wide), 21), W30_CLASS_FALLBACK);
        assert_eq!(W30AutoFacts::class(Some(facts_wide), 22), W30_CLASS_WIDE);
        assert_eq!(W30AutoFacts::class(Some(facts_wide), 0), W30_CLASS_WIDE);
        assert_eq!(W30AutoFacts::class(Some(facts_w6), 24), W30_CLASS_W6);
        assert_eq!(W30AutoFacts::class(Some(facts_lp_full), 24), W30_CLASS_LP_FULL4CYC);
        assert_eq!(W30AutoFacts::class(Some(facts_lp_part), 24), W30_CLASS_WIDE);

        // Class feature checks (`#1328`, `#1344`, `#1345`, `#1394`, `#1395`):
        // - `+s18dscat` and `+bb13cpu` ON across ALL classes (including Fallback).
        // - `+bb12` and `+lpbrw6/+lpbrwide/+lpbrres` OFF by default in `w30-auto` (`#1344/#1395`).
        // - `+bb620a8` ON ONLY on `W6`, OFF on `WIDE` & `LP_FULL4CYC`.
        let r_fb = W6Flags::w30_auto_resolve("w30-auto", Some(facts_wide), 20).unwrap();
        let r_w6 = W6Flags::w30_auto_resolve("w30-auto", Some(facts_w6), 24).unwrap();
        let r_full = W6Flags::w30_auto_resolve("w30-auto", Some(facts_lp_full), 24).unwrap();
        let r_part = W6Flags::w30_auto_resolve("w30-auto", Some(facts_lp_part), 24).unwrap();
        assert_eq!(r_fb.w30_auto_class, W30_CLASS_FALLBACK);
        assert!(r_fb.w29_pp4_dscat && r_fb.w29_bb13_cpu && r_fb.w29_d2_dw12_g2first && r_fb.w29_bb11_cpu_pack && r_fb.w29_pp5_s18cpu && !r_fb.w29_upper_pd2 && !r_fb.w29_lp_branch_w6 && !r_fb.w29_lp_branch_wide && !r_fb.w29_lp_branch_res);
        assert!(r_w6.w29_pp4_dscat && r_w6.w29_bb13_cpu && !r_w6.w29_lp_branch_w6 && !r_w6.w29_lp_branch_wide && !r_w6.w29_lp_branch_res && r_w6.w29_bb_full_trans_a8 && r_w6.w29_pp5_s18cpu && !r_w6.w29_pp5_b2av && !r_w6.w29_pp5_ortho && !r_w6.w29_pp5_stall);
        assert!(r_full.w29_pp4_dscat && r_full.w29_bb13_cpu && !r_full.w29_lp_branch_w6 && !r_full.w29_lp_branch_wide && !r_full.w29_lp_branch_res && !r_full.w29_bb_full_trans_a8 && r_full.w29_pp5_s18cpu && !r_full.w29_pp5_b2av && !r_full.w29_pp5_ortho && !r_full.w29_pp5_stall);
        assert!(r_part.w29_pp4_dscat && r_part.w29_bb13_cpu && !r_part.w29_lp_branch_w6 && !r_part.w29_lp_branch_wide && !r_part.w29_lp_branch_res && !r_part.w29_bb_full_trans_a8 && r_part.w29_pp5_s18cpu && !r_part.w29_pp5_b2av && !r_part.w29_pp5_ortho && !r_part.w29_pp5_stall);
        let r_opt = W6Flags::w30_auto_resolve("w30-auto+lpbrw6+lpbrwide+lpbrres", Some(facts_w6), 24).unwrap();
        assert!(r_opt.w29_lp_branch_w6 && r_opt.w29_lp_branch_wide && r_opt.w29_lp_branch_res);
        assert!(!r_w6.w29_bb_upper_sb && !r_part.w29_bb_upper_sb && !r_full.w29_bb_upper_sb);
        // Resolved `Debug` string differs across classes -> distinct checkpoint `BindKey` (`#1324`).
        assert_ne!(format!("{r_full:?}"), format!("{r_part:?}"));
        assert_ne!(format!("{r_w6:?}"), format!("{r_part:?}"));

        // Wave BB-14 (`+bbd4zmm`), Wave LP-6 (`+lps18g20`, `+lpck512`, `+lps76w10`, `+lp6`),
        // & Wave PP-6 (`+s18tr512`, `+pw4k4`, `+pppd2`, `+pp6`) flags & `d4_cpu_flags()`.
        let base = W6Flags::from_protocol_token("w25d-final").unwrap();
        assert!(
            !base.w29_bb_d4_wide_zmm
                && !base.w29_lp_s18_g20
                && !base.w29_lp_coker_512
                && !base.w29_lp_s76_w10
                && !base.w29_pp6_tr512
                && !base.w29_pp6_pw4k4
                && !base.w29_pp6_pd2
        );
        assert_eq!(base.d4_cpu_flags() & 12, 0);
        assert!(r_fb.w29_bb_d4_wide_zmm && r_w6.w29_bb_d4_wide_zmm && r_full.w29_bb_d4_wide_zmm);
        assert_eq!(r_w6.d4_cpu_flags() & 12, 12);
        let lp6 = W6Flags::from_protocol_token("w25d-final+lp6").unwrap();
        assert!(lp6.w29_lp_s18_g20 && lp6.w29_lp_coker_512 && lp6.w29_lp_s76_w10);
        assert_eq!(
            lp6,
            W6Flags::from_protocol_token("w25d-final+lps18g20+lpck512+lps76w10").unwrap()
        );
        let pp6 = W6Flags::from_protocol_token("w25d-final+pp6").unwrap();
        assert!(pp6.w29_pp6_tr512 && pp6.w29_pp6_pw4k4 && pp6.w29_pp6_pd2);
        assert_eq!(
            pp6,
            W6Flags::from_protocol_token("w25d-final+s18tr512+pw4k4+pppd2").unwrap()
        );
        assert!(!r_part.w29_pp6_tr512 && !r_part.w29_pp6_pw4k4 && !r_part.w29_lp_s18_g20);
        // Addendum 18o (`+g6rc`, `+g6sc`, `+s18peel`): opt-in default `false` on both `w25d-final` & `w30-auto`.
        assert!(!base.w30_g6rc && !base.w30_g6sc && !base.w30_s18_peel);
        assert!(!r_fb.w30_g6rc && !r_w6.w30_g6rc && !r_part.w30_g6rc && !r_part.w30_s18_peel);
        let f_g6rc = W6Flags::from_protocol_token("w28-base+g6rc").unwrap();
        assert!(f_g6rc.w30_g6rc && !f_g6rc.w30_g6sc && !f_g6rc.w30_s18_peel);
        let f_g6sc = W6Flags::from_protocol_token("w28-base+g6sc").unwrap();
        assert!(f_g6sc.w30_g6rc && f_g6sc.w30_g6sc && !f_g6sc.w30_s18_peel);
        let f_peel = W6Flags::w30_auto_resolve("w30-auto+g6sc+s18peel", Some(facts_wide), 24).unwrap();
        assert!(f_peel.w30_g6rc && f_peel.w30_g6sc && f_peel.w30_s18_peel);

        // W31-BOUNDS: all 7 Wave 31 bounds toggles default `false` and parse via `+w31*`/`-w31*`.
        assert!(
            !base.w31_cluster_s6b
                && !base.w31_rc4c
                && !base.w31_mitm68
                && !base.w31_d4_inherit
                && !base.w31_nogood
                && !base.w31_blossom
                && !base.w31_deep_stab
        );
        assert!(
            !r_part.w31_cluster_s6b
                && !r_part.w31_rc4c
                && !r_part.w31_mitm68
                && !r_part.w31_d4_inherit
                && !r_part.w31_nogood
                && !r_part.w31_blossom
                && !r_part.w31_deep_stab
        );
        let f_w31 = W6Flags::w30_auto_resolve(
            "w30-auto+w31cs6b+w31rc4c+w31mitm68+w31d4inh+w31nogood+w31blossom+w31deepstab-w31rc4c",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert!(
            f_w31.w31_cluster_s6b
                && !f_w31.w31_rc4c
                && f_w31.w31_mitm68
                && f_w31.w31_d4_inherit
                && f_w31.w31_nogood
                && f_w31.w31_blossom
                && f_w31.w31_deep_stab
        );
        let f_w31_tok = W6Flags::from_protocol_token(
            "w28-base+w31cs6b+w31rc4c+w31mitm68+w31d4inh+w31nogood+w31blossom+w31deepstab",
        )
        .unwrap();
        assert!(
            f_w31_tok.w31_cluster_s6b
                && f_w31_tok.w31_rc4c
                && f_w31_tok.w31_mitm68
                && f_w31_tok.w31_d4_inherit
                && f_w31_tok.w31_nogood
                && f_w31_tok.w31_blossom
                && f_w31_tok.w31_deep_stab
        );
        // W32-BOUNDS: all 6 Wave 32 bounds toggles default `false` and parse via `+w32*`/`-w32*`.
        assert!(
            !base.w32_fast_rc
                && !base.w32_cut_bank
                && !base.w32_bb_sectors
                && !base.w32_fold_pairs
                && !base.w32_eq_flow
                && !base.w32_comp_sep
        );
        assert!(
            !r_part.w32_fast_rc
                && !r_part.w32_cut_bank
                && !r_part.w32_bb_sectors
                && !r_part.w32_fold_pairs
                && !r_part.w32_eq_flow
                && !r_part.w32_comp_sep
        );
        let f_w32 = W6Flags::w30_auto_resolve(
            "w30-auto+w32fastrc+w32bank+w32bbsect+w32qpair+w32eqflow+w32compsep-w32bank",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert!(
            f_w32.w32_fast_rc
                && !f_w32.w32_cut_bank
                && f_w32.w32_bb_sectors
                && f_w32.w32_fold_pairs
                && f_w32.w32_eq_flow
                && f_w32.w32_comp_sep
        );
        let f_w32_tok = W6Flags::from_protocol_token(
            "w28-base+w32fastrc+w32bank+w32bbsect+w32qpair+w32eqflow+w32compsep",
        )
        .unwrap();
        assert!(
            f_w32_tok.w32_fast_rc
                && f_w32_tok.w32_cut_bank
                && f_w32_tok.w32_bb_sectors
                && f_w32_tok.w32_fold_pairs
                && f_w32_tok.w32_eq_flow
                && f_w32_tok.w32_comp_sep
        );
        // === W33-BOUNDS ===: all 7 Wave 33 bounds toggles default `false` and parse cleanly!
        assert!(
            !base.w33_mitm8
                && !base.w33_mitm2
                && !base.w33_lex_orb
                && !base.w33_lex_stab
                && !base.w33_bz_rref
                && !base.w33_dag_nogood
                && !base.w33_cclique
        );
        let f_w33 = W6Flags::w30_auto_resolve(
            "w30-auto+w33mitm8+w33mitm2+w33lexorb+w33lexstab+w33bzrref+w33dagnogood+w33cclique-w33mitm2",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert!(
            f_w33.w33_mitm8
                && !f_w33.w33_mitm2
                && f_w33.w33_lex_orb
                && f_w33.w33_lex_stab
                && f_w33.w33_bz_rref
                && f_w33.w33_dag_nogood
                && f_w33.a4_nogood
                && f_w33.w33_cclique
        );
        let f_w33_tok = W6Flags::from_protocol_token(
            "w28-base+w33mitm8+w33mitm2+w33lexaut+w33lexstab+w33bzrref+w33dagnogood+w33cgclique",
        )
        .unwrap();
        assert!(
            f_w33_tok.w33_mitm8
                && f_w33_tok.w33_mitm2
                && f_w33_tok.w33_lex_orb
                && f_w33_tok.w33_lex_stab
                && f_w33_tok.w33_bz_rref
                && f_w33_tok.w33_dag_nogood
                && f_w33_tok.a4_nogood
                && f_w33_tok.w33_cclique
        );
        // === W34-BOUNDS ===
        assert!(
            !base.w34_primal_isd
                && !base.w34_anc_d4
                && !base.w34_cut_replay
                && !base.w34_rc_branch
                && !base.w34_d4pair
                && !base.w34_fastrc2
                && !base.w34_lowk
        );
        let f_w34 = W6Flags::w30_auto_resolve(
            "w30-auto+w34primal+w34pres18+w34rcbranch+w34d4pair+w34fastrc2+w34lowk-w34cutreplay",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert!(
            f_w34.w34_primal_isd
                && f_w34.w34_anc_d4
                && !f_w34.w34_cut_replay
                && f_w34.w34_rc_branch
                && f_w34.w34_d4pair
                && f_w34.w34_fastrc2
                && f_w34.w34_lowk
        );

        // === W31-KERNEL === (`+w31v4simd`, `+w31sparserw`, `+w31soaalign`): default OFF, composable on both `w28-base` & `w30-auto`.
        assert!(!base.w31_v4_simd && !base.w31_sparse_rw && !base.w31_soa_align);
        assert_eq!(base.w31_kernel_flags(), 0);
        assert_eq!(base.d4_cpu_flags() & 16, 0);
        assert!(!r_fb.w31_v4_simd && !r_w6.w31_sparse_rw && !r_part.w31_soa_align);
        let fk = W6Flags::from_protocol_token("w28-base+w31v4simd+w31sparserw+w31soaalign").unwrap();
        assert!(fk.w31_v4_simd && fk.w31_sparse_rw && fk.w31_soa_align);
        assert_eq!(fk.w31_kernel_flags(), 0b111);
        assert_eq!(fk.d4_cpu_flags() & 16, 16);
        let fk_auto = W6Flags::w30_auto_resolve(
            "w30-auto+w31v4simd+w31sparserw+w31soaalign-w31sparserw",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert!(fk_auto.w31_v4_simd && !fk_auto.w31_sparse_rw && fk_auto.w31_soa_align);
        assert_eq!(fk_auto.w31_kernel_flags(), 0b101);
        // Wave W31b kernel tokens (all default OFF, composable on `w28-base` & `w30-auto`):
        assert!(
            !base.w31_s18_512v4
                && !base.w31_s18_panel
                && !base.w31_s18_step25
                && !base.w31_v4_d2d4
                && !base.w31_coker_v4
        );
        let fkb = W6Flags::from_protocol_token(
            "w28-base+w31s512v4+w31panel+w31step25+w31v4d2d4+w31cokerv4",
        )
        .unwrap();
        assert_eq!(fkb.w31_kernel_flags(), 0b1111_1000);
        assert_eq!(fkb.d4_cpu_flags() & 16, 16);
        let fkb_auto = W6Flags::w30_auto_resolve(
            "w30-auto+w31s512v4+w31panel+w31step25+w31v4d2d4+w31cokerv4-w31panel",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert_eq!(fkb_auto.w31_kernel_flags(), 0b1110_1000);
        // Wave W32 kernel tokens (all default OFF, composable on `w28-base` & `w30-auto`):
        assert!(
            !base.w32_asym_hom
                && !base.w32_hcut_wide
                && !base.w32_wide_d2
                && !base.w32_cut_branch
        );
        assert_eq!(base.w32_kernel_flags(), 0);
        let fk32 = W6Flags::from_protocol_token(
            "w28-base+w32asymhom+w32hcutw+w32wd2+w32cutbr",
        )
        .unwrap();
        assert_eq!(fk32.w32_kernel_flags(), 0b1111);
        let fk32_auto = W6Flags::w30_auto_resolve(
            "w30-auto+w32asymhom+w32hcutw+w32wd2+w32cutbr-w32wd2",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert_eq!(fk32_auto.w32_kernel_flags(), 0b1011);
        // Wave W33 kernel tokens (all default OFF, composable on `w28-base` & `w30-auto`):
        assert!(!base.w33_v4_d2d4 && !base.w33_v4_s18full && !base.w33_v3_fast);
        assert_eq!(base.w33_kernel_flags(), 0);
        let fk33 =
            W6Flags::from_protocol_token("w28-base+w33v4d2d4+w33v4s18full+w33v3fast").unwrap();
        assert_eq!(fk33.w33_kernel_flags(), 0b111);
        let fk33_auto = W6Flags::w30_auto_resolve(
            "w30-auto+w33v4d2d4+w33v4s18full-w33v4d2d4",
            Some(facts_wide),
            24,
        )
        .unwrap();
        assert_eq!(fk33_auto.w33_kernel_flags(), 0b010);

        // Wave 9 CleanStrip-Dual token on BOTH `w28-base+...` and `w30-auto+...`!
        // Note: `any_w35_bounds()` deliberately excludes `w35_cleanstrip` so `--cleanstrip-sector off`
        // and unsplit stripe tasks stay 100% Tier-0 zero-overhead (`#153` Fix #1).
        assert!(!base.w35_cleanstrip);
        let fcs_base = W6Flags::from_protocol_token("w28-base+w35cleanstrip").unwrap();
        assert!(fcs_base.w35_cleanstrip && !fcs_base.any_w35_bounds());
        let fcs_auto = W6Flags::w30_auto_resolve("w30-auto+w35cleanstrip", Some(facts_wide), 36).unwrap();
        assert!(fcs_auto.w35_cleanstrip && !fcs_auto.any_w35_bounds());
        let fcs_auto_off =
            W6Flags::w30_auto_resolve("w30-auto+w35cleanstrip-w35cleanstrip", Some(facts_wide), 36)
                .unwrap();
        assert!(!fcs_auto_off.w35_cleanstrip);

        // Wave 10 tokens (`+w35spd60`, `+w35boxdual`) on BOTH `w28-base+...` and `w30-auto+...`!
        assert!(!base.w35_spd60 && !base.w35_box_dual);
        for tok in ["w28-base+w35spd60", "w30-auto+w35spd60"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_spd60 && f.any_w35_bounds(), "failed {tok}");
        }
        for tok in ["w28-base+w35boxdual", "w30-auto+w35boxdual"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_box_dual && f.any_w35_bounds(), "failed {tok}");
        }
        // Wave 10.2b tokens (`+w35coker60`, `+w35rccascade`, `+w35sibfwd`) on BOTH parsers!
        assert!(!base.w35_coker60 && !base.w35_rc_cascade && !base.w35_sib_fwd);
        for tok in ["w28-base+w35coker60", "w30-auto+w35coker60"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_coker60 && f.any_w35_bounds(), "failed {tok}");
        }
        for tok in ["w28-base+w35rccascade", "w30-auto+w35rccascade"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_rc_cascade && f.any_w35_bounds(), "failed {tok}");
        }
        for tok in ["w28-base+w35sibfwd", "w30-auto+w35sibfwd"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_sib_fwd && !f.any_w35_bounds(), "failed {tok}");
        }
        // Wave 12B token (`+w35bd512`) on BOTH parsers!
        assert!(!base.w35_bd512);
        for tok in ["w28-base+w35bd512", "w30-auto+w35bd512"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_bd512 && f.any_w35_bounds(), "failed {tok}");
        }
        // Wave 12C tokens (`+w35orbitparity` / `+w35orbit`) on BOTH parsers!
        assert!(!base.w35_orbit_parity);
        for tok in [
            "w28-base+w35orbitparity",
            "w30-auto+w35orbitparity",
            "w28-base+w35orbit",
            "w30-auto+w35orbit",
        ] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w35_orbit_parity && f.any_w35_bounds(), "failed {tok}");
        }
    }

    #[test]
    fn w4_n2_flag_tokens_parse_and_default_off() {
        let base = W6Flags::from_protocol_token("w28-base+s2p+upd2+pd2p+p84+bbc+bbc2+bbcpu+bba3d2+lpck+s18fast+bbvec").unwrap();
        assert!(!base.w4_n2_fixortho && !base.w4_n2_fixdeep && !base.pp5_b2av_active());
        for tok in ["w28-base+w4n2ortho", "w30-auto+w4n2ortho"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w4_n2_fixortho && !f.w4_n2_fixdeep && f.pp5_b2av_active(), "failed {tok}");
        }
        for tok in ["w28-base+w4n2", "w30-auto+w4n2"] {
            let f = W6Flags::from_protocol_token(tok).unwrap();
            assert!(f.w4_n2_fixdeep && f.w4_n2_fixortho && f.pp5_b2av_active(), "failed {tok}");
        }
        let rev = W6Flags::from_protocol_token("w30-auto+w4n2-w4n2").unwrap();
        assert!(!rev.w4_n2_fixdeep && !rev.w4_n2_fixortho && !rev.pp5_b2av_active());

        // Wave 4 `[CODE-W4-2]` & `[CODE-W4-3]` production `w30-auto` resolution:
        let facts_w6 = W30AutoFacts { n: 2880, m: 1440, max_row: 6, four_cycle_sites: 0 };
        let facts_wide = W30AutoFacts { n: 994, m: 497, max_row: 8, four_cycle_sites: 0 };
        let r_w6_32 = W6Flags::w30_auto_resolve("w30-auto", Some(facts_w6), 32).unwrap();
        assert!(!r_w6_32.w29_s18_fixpoint && !r_w6_32.w29_s81_wf_w6 && !r_w6_32.w4_n2_fixortho);
        let r_w6_38 = W6Flags::w30_auto_resolve("w30-auto", Some(facts_w6), 38).unwrap();
        assert!(r_w6_38.w29_s18_fixpoint && r_w6_38.w29_s81_wf_w6 && !r_w6_38.w4_n2_fixortho);
        let r_wide = W6Flags::w30_auto_resolve("w30-auto", Some(facts_wide), 28).unwrap();
        assert!(r_wide.w4_n2_fixortho && !r_wide.w4_n2_fixdeep && r_wide.pp5_b2av_active());
        let r_wide_off = W6Flags::w30_auto_resolve("w30-auto-w4n2ortho", Some(facts_wide), 28).unwrap();
        assert!(!r_wide_off.w4_n2_fixortho && !r_wide_off.pp5_b2av_active());
    }

    #[test]
    fn w5_n1_hiw_flag_and_scoped_class_routing() {
        // Low-width (`rw <= 10`) stays 100% invariant with `w5_n1_hiw == false`.
        for rw in [6usize, 8, 10] {
            let f = W30AutoFacts { n: 1000, m: 500, max_row: rw, four_cycle_sites: 0 };
            let r = W6Flags::w30_auto_resolve("w30-auto", Some(f), 24).unwrap();
            assert!(!r.w5_n1_hiw, "rw={rw} must NOT set w5_n1_hiw");
        }
        // High-width (`11 <= rw <= 24`) routes to `W30_CLASS_HIW` with `+w4n2ortho+w5n1hiw`.
        for rw in [11usize, 12, 14, 16, 17, 19, 24] {
            let f = W30AutoFacts { n: 2000, m: 1000, max_row: rw, four_cycle_sites: 0 };
            assert_eq!(W30AutoFacts::class(Some(f), 11), W30_CLASS_FALLBACK);
            assert_eq!(W30AutoFacts::class(Some(f), 12), W30_CLASS_HIW);
            assert_eq!(W30AutoFacts::class(Some(f), 20), W30_CLASS_HIW);
            assert_eq!(W30AutoFacts::class(Some(f), 0), W30_CLASS_HIW);
            let r = W6Flags::w30_auto_resolve("w30-auto", Some(f), 20).unwrap();
            assert_eq!(r.w30_auto_class, W30_CLASS_HIW);
            assert!(r.w5_n1_hiw && r.w4_n2_fixortho && r.pp5_b2av_active());
            let r_off = W6Flags::w30_auto_resolve("w30-auto-w5n1hiw", Some(f), 20).unwrap();
            assert!(!r_off.w5_n1_hiw);
        }
        // `n > 5632` (`n_words > 88`, e.g., `code24` `n=9216`) stays `W30_CLASS_FALLBACK` so
        // sparse `D4` does not run without `S18/Wide88` or `DirtyMask512`.
        let f_hi_n = W30AutoFacts { n: 9216, m: 3072, max_row: 12, four_cycle_sites: 0 };
        assert_eq!(W30AutoFacts::class(Some(f_hi_n), 16), W30_CLASS_FALLBACK);
        let r_hi_n = W6Flags::w30_auto_resolve("w30-auto", Some(f_hi_n), 16).unwrap();
        assert!(!r_hi_n.w5_n1_hiw);
        // `rw >= 25` remains `W30_CLASS_FALLBACK` with `w5_n1_hiw == false`.
        let f25 = W30AutoFacts { n: 2000, m: 1000, max_row: 25, four_cycle_sites: 0 };
        assert_eq!(W30AutoFacts::class(Some(f25), 20), W30_CLASS_FALLBACK);
        let r25 = W6Flags::w30_auto_resolve("w30-auto", Some(f25), 20).unwrap();
        assert!(!r25.w5_n1_hiw);
    }

    #[test]
    fn w6_n2a_adaptive_s12_threshold_respects_n_words_48_boundary() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let mk_hiw_code = |n: usize| -> crate::csr::CsrCode {
            let row0: Vec<usize> = (0..14).collect();
            let row1: Vec<usize> = (7..21).collect(); // overlapping checks -> a9_active == false
            let checks = vec![
                BitVec::from_support(n, &row0).expect("bv0"),
                BitVec::from_support(n, &row1).expect("bv1"),
            ];
            let prob = SectorProblem {
                label: format!("w6_n2a_n{n}"),
                sector: Sector::Z,
                n,
                checks,
                stabilizers: Vec::new(),
                anchor_site: 0,
                stripes: Vec::new(),
                fiber: 0,
                period: 1,
                generators: Vec::new(),
            };
            crate::csr::CsrCode::from_sector_problem(&prob).expect("csr")
        };

        let mut f = W6Flags::default();
        f.adaptive_s12 = true;
        f.w5_n1_hiw = true;

        // n_words = 47 (n=3008) and n_words = 48 (n=3072): full S18-Cut available -> threshold = 25, s12 disabled for max_row=14.
        for (n, exp_nw) in [(3008usize, 47usize), (3072usize, 48usize)] {
            let code = mk_hiw_code(n);
            assert_eq!(code.n_words, exp_nw);
            assert!(!code.a9_active);
            assert_eq!(code.max_row, 14);
            assert_eq!(f.s12_adaptive_row_min(&code), 25);
            assert!(!f.s12_enabled_for(&code));
        }

        // n_words = 49 (n=3073): beyond full S18-Cut -> threshold = 12, s12 stays enabled for max_row=14!
        let code49 = mk_hiw_code(3073);
        assert_eq!(code49.n_words, 49);
        assert!(!code49.a9_active);
        assert_eq!(code49.max_row, 14);
        assert_eq!(f.s12_adaptive_row_min(&code49), 12);
        assert!(f.s12_enabled_for(&code49));
    }
}
