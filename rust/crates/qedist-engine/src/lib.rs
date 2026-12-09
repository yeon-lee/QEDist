//! High-performance exact CSS minimum-distance search engine.
//!
//! Architecture:
//! - `bitset`: Const-generic fixed-width `BitSet<const W: usize>` + dynamic `DynBitSet`.
//! - `simd`: Safe runtime x86_64 ISA dispatch (`Scalar`, `Popcnt`, `PopcntBmi2`, `Avx2`, `Avx512Vpopcntdq`).
//! - `csr`: Cache-resident flat CSR incidence representation.
//! - `state`: Zero-allocation thread-local DFS state with undo trail.
//! - `protocols`: Zero-cost generic `SearchProtocol` extension point + faithful `P0` (`rust-qedist`).
//! - `parallel`: Lock-free `crossbeam-deque` work-stealing scheduler with deterministic coverage.

pub mod bitset;
pub mod bz;
pub mod checkpoint;
pub mod csr;
// === W35-ACCEL1 ===
pub mod frontier_split;
#[cfg(feature = "midtree_forensics")]
pub mod midtree_forensics;
pub mod parallel;
// === W35-BOUNDS ===
pub mod prep_cache;
// === END W35-BOUNDS ===
pub mod protocols;
pub mod simd;
pub mod state;
// === W35-TIER ===
pub mod tier_controller;
pub mod w6_flags;

pub use bitset::{BitSet, DynBitSet};
pub use bz::{
    try_solve_bz, try_solve_bz_until, try_solve_bz_with_isa, try_solve_bz_with_isa_and_shard, DEFAULT_BZ_MAX_EVALS,
};
pub use checkpoint::{Checkpoint, CheckpointHandle};
pub use csr::{CsrCode, RowChunk};
pub use parallel::solve_problem;
pub use protocols::{
    probe_sector_problem_by_name, run_protocol_by_name, run_sector_problem_by_name,
    solve_sector_problem, Compose, P0Protocol, PruneDecision, PruneReason, SearchProtocol,
};
pub use simd::{detect_isa_level, IsaLevel};
pub use state::{
    BranchOption, FractionalMode, SearchResult, SearchState, SearchStatus, SolverConfig,
    SolverStats, Witness,
};
pub use tier_controller::{
    CodeFingerprint, KnuthProbeReport, PrepCacheManifest, StragglerConfig, TierConfig,
    TierDecision, TierLevel, TierMode,
};
pub use w6_flags::W6Flags;
