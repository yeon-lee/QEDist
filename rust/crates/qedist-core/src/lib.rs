//! Pure-Rust core data types, GF(2) linear algebra, CSS code validation,
//! symmetry orbit verification, automatic automorphism discovery (`A2`),
//! generalized / HGP Künneth decomposition (`A5`), and LP tensor-block decomposition.
//!
//! Conventions match `yeon-lee/QEDist` 100%:
//! - Sector `Z`: syndrome checks = `H_X`, stabilizers = `H_Z`.
//! - Sector `X`: syndrome checks = `H_Z`, stabilizers = `H_X`.

pub mod algebra;
pub mod automorphism;
pub mod code;
pub mod decompose;
pub mod formats;
pub mod lp;
pub mod symmetry;

pub use algebra::{BitVec, F2Basis, KernelParity};
pub use automorphism::{
    discover_sector_exchange_am1, discover_symmetries, transfer_witness_via_exchange,
    try_certify_declared_exchange, verify_sector_exchange, verify_sector_exchange_cert,
    verify_sector_exchange_row_map, verify_sector_exchange_span, wl_qubit_cells, AutoConfig,
    DiscoveredSymmetry, ExchangeDirection, SectorExchangeCert, SectorExchangeMode,
};
pub use code::{CSSCode, Sector};
pub use decompose::{
    decompose_sector, detect_hgp, AnchorStripeDecomposition, HgpConstituentTask, HgpDecomposition,
    SectorDecomposition,
};
pub use lp::{LpLayout, SectorProblem};
pub use symmetry::SymmetryOrbits;
