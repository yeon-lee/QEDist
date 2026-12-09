//! Wave 35+ Persistent Zero-Copy Preprocessing Cache (`code_prep.bin`).
//!
//! Supports two hardware-aware profiles (W35 `#16`):
//! - **`CompactOsg` (`<= 500 MiB`, no MITM tail table):** Dual/Coker bank + Trace-trained 512-lane
//!   row/pivot profile + Multi-ply Aut/Coset orbits; safe for OSG 1–4c / <= 2 GiB backfill slots
//!   (loaded via owned aligned snapshot or read-only mmap).
//! - **`IccHighRam` (`64–256 GiB`, full MITM tail table):** Zero-copy read-only `mmap` on ICC
//!   high-RAM nodes shared across all shards and all cutoffs (`W, W+1, ...`).
//!
//! Binary layout (little-endian x86_64/aarch64; every header, directory, and section 64B aligned):
//! - `[0..128)` : `PrepHeader` (magic, version, endian tag, tier, profile, dims, SHA-256
//!   `CodeFingerprint`, section_count, dir_offset, total_file_len, `dir_checksum`, `header_checksum`).
//! - `[128..128 + 64 * section_count)` : `SectionEntry` directory (64B each; covered by `dir_checksum`).
//! - `[offset..offset + byte_len)` : 64-byte aligned, non-overlapping section payloads.
//!
//! Zero external dependencies beyond `std` (100% static musl-portable).

#[cfg(not(all(target_endian = "little", target_pointer_width = "64")))]
compile_error!("prep_cache.rs binary format requires a 64-bit little-endian target");

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::csr::CsrCode;

#[path = "protocols/w35_bounds_dualbank.rs"]
pub mod w35_bounds_dualbank;
#[path = "protocols/w35_bounds_autcoset.rs"]
pub mod w35_bounds_autcoset;
#[path = "protocols/w35_bounds_mitm_table.rs"]
pub mod w35_bounds_mitm_table;
#[path = "protocols/w35_bounds_cdcl_xor.rs"]
pub mod w35_bounds_cdcl_xor;
#[path = "protocols/w35_bounds_bridge.rs"]
pub mod w35_bounds_bridge;
#[path = "protocols/w35_bounds_cg_twisted.rs"]
pub mod w35_bounds_cg_twisted;
#[path = "protocols/w35_bounds_qmitm.rs"]
pub mod w35_bounds_qmitm;
#[path = "protocols/w35_bounds_local_tile.rs"]
pub mod w35_bounds_local_tile;
#[path = "protocols/w35_bounds_hypermoat.rs"]
pub mod w35_bounds_hypermoat;
#[path = "protocols/w35_bounds_graph_tjoin.rs"]
pub mod w35_bounds_graph_tjoin;
#[path = "protocols/w35_bounds_cleanstrip.rs"]
pub mod w35_bounds_cleanstrip;
#[path = "protocols/w35_bounds_spd60.rs"]
pub mod w35_bounds_spd60;
#[path = "protocols/w35_bounds_box_dual.rs"]
pub mod w35_bounds_box_dual;
#[path = "protocols/w35_bounds_coker60.rs"]
pub mod w35_bounds_coker60;
#[path = "protocols/w35_bounds_rc_cascade.rs"]
pub mod w35_bounds_rc_cascade;
#[path = "protocols/w35_bounds_box_dual512.rs"]
pub mod w35_bounds_box_dual512;
#[path = "protocols/w35_bounds_orbit_parity.rs"]
pub mod w35_bounds_orbit_parity;

pub use w35_bounds_dualbank::{
    Decision, Deductions, Deps, NodeRef, Phase, Pricing, PublicDomain,
    SectorBinding, SectorFrame, Side, TerminalCss, TrivialDomain, WordSet,
};

pub fn dual_bank_from_trace<'a>(
    frame: &'a SectorFrame<'a>,
    rows: &[w35_bounds_dualbank::RowPlan],
    trace: &TraceRowPivotView<'_>,
) -> Result<w35_bounds_dualbank::DualBank512<'a>, w35_bounds_dualbank::BankError> {
    w35_bounds_dualbank::DualBank512::from_trace(frame, rows, |k| {
        trace.top_k_coker_rows(k)
    })
}

/// Magic bytes identifying a `code_prep.bin` file (`"QEDPREP\0"`).
pub const PREP_MAGIC: [u8; 8] = *b"QEDPREP\0";
/// Current on-disk format version.
pub const PREP_FORMAT_VERSION: u32 = 1;
/// Little-endian verification tag (`0x0102_0304`).
pub const PREP_ENDIAN_TAG: u32 = 0x0102_0304;
/// Required byte alignment for header, directory, and every section payload (AVX-512 cache line).
pub const PREP_ALIGN: usize = 64;
/// Fixed header size in bytes (2 cache lines).
pub const PREP_HEADER_BYTES: usize = 128;
/// Fixed directory entry size in bytes (1 cache line).
pub const PREP_SECTION_ENTRY_BYTES: usize = 64;
/// Maximum number of sections allowed in a valid cache file.
pub const PREP_MAX_SECTIONS: usize = 32;
/// Maximum OSG compact `code_prep.bin` size (500 MiB).
pub const PREP_OSG_COMPACT_MAX_BYTES: u64 = 500 * 1024 * 1024;
/// Maximum compact-OSG exact weight<=2 Pair32 MITM section size (32 MiB, §2/§7).
pub const PREP_OSG_MAX_MITM_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum compact-OSG Wave-4 `LocalTileCatalog` (`W35TILE`) section size (`16 MiB`, `#75`).
pub const PREP_OSG_MAX_LOCAL_TILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum compact-OSG Wave-7 `QuotientMitmSector` (`QEDT3MIT`) section size (`80 MiB`, `< 16%`
/// of 500 MiB cap; fits `CompactExact3` Bloom3+Exact3 for `pk1270`/`bb2880`/`bb2304`, `#110`).
pub const PREP_OSG_MAX_QMITM_BYTES: u64 = 80 * 1024 * 1024;
/// Maximum compact-OSG Wave-12B `DualCokerBank` v2 (`W35BD512`) section size (`16 MiB`, `#281`).
pub const PREP_OSG_MAX_BOX_DUAL512_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum compact-OSG Wave-12C `OrbitParityBank` (`W35ORB01`) section size (`64 KiB`, `#298`).
pub const PREP_OSG_MAX_ORBIT_PARITY_BYTES: u64 = 64 * 1024;
/// Default full-section checksum verification threshold on `unsafe load_mmap` (500 MiB).
pub const PREP_FAST_ATTACH_BYTES: u64 = PREP_OSG_COMPACT_MAX_BYTES;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Self-contained FIPS-180-4 SHA-256 (zero external crates, musl-portable)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    fn update_u32_le(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    #[inline]
    fn update_u64_le(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn digest_u64(data: &[u8]) -> u64 {
        let mut h = Self::new();
        h.update(data);
        let d = h.finalize();
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
    }
}

/// Self-contained FIPS-180-4 SHA-256 digest helper shared with bounds codecs (`W35SURV1`).
pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

// ---------------------------------------------------------------------------
// Public Fingerprint, Tier, Profile, Options, and Error Types
// ---------------------------------------------------------------------------

/// Cryptographic SHA-256 fingerprint of a canonicalized `CsrCode` instance.
/// Covers `(n, m, g, anchor_site, parity.even, is_anchor_subproblem, hr_off/hr_cols,
/// gr_off/gr_cols, site_orbit_rep, generators)` so any code or symmetry change invalidates cache.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CodeFingerprint(pub [u8; 32]);

impl CodeFingerprint {
    pub fn from_csr(code: &CsrCode) -> Self {
        let mut h = Sha256::new();
        h.update(b"QEDIST-CODE-PREP-V1\0");
        h.update_u64_le(code.n as u64);
        h.update_u64_le(code.m as u64);
        h.update_u64_le(code.g as u64);
        h.update_u64_le(code.anchor_site as u64);
        h.update(&[
            u8::from(code.parity.even),
            u8::from(code.is_anchor_subproblem),
        ]);
        h.update_u64_le(code.hr_off.len() as u64);
        for &v in &code.hr_off {
            h.update_u32_le(v);
        }
        h.update_u64_le(code.hr_cols.len() as u64);
        for &v in &code.hr_cols {
            h.update_u32_le(v);
        }
        h.update_u64_le(code.gr_off.len() as u64);
        for &v in &code.gr_off {
            h.update_u32_le(v);
        }
        h.update_u64_le(code.gr_cols.len() as u64);
        for &v in &code.gr_cols {
            h.update_u32_le(v);
        }
        // Include symmetry orbits & generators so different symmetry configs cannot alias!
        h.update_u64_le(code.site_orbit_rep.len() as u64);
        for &v in &code.site_orbit_rep {
            h.update_u64_le(v as u64);
        }
        h.update_u64_le(code.generators.len() as u64);
        for g in &code.generators {
            h.update_u64_le(g.len() as u64);
            for &v in g {
                h.update_u64_le(v as u64);
            }
        }
        Self(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }
}

impl fmt::Debug for CodeFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CodeFingerprint({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for CodeFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// 3-Tier adaptive preprocessing tier recorded in `code_prep.bin`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PrepTier {
    /// <= 10 CPU-h jobs: pure fast path, zero preprocessing overhead.
    #[default]
    Tier0 = 0,
    /// 10–500 CPU-h jobs: moderate upfront prep (minutes to ~5 CPU-h).
    Tier1 = 1,
    /// >= 500–20,000 CPU-h mega-certifications: heavy upfront prep (20–200 CPU-h).
    Tier2 = 2,
}

impl TryFrom<u8> for PrepTier {
    type Error = PrepCacheError;

    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Tier0),
            1 => Ok(Self::Tier1),
            2 => Ok(Self::Tier2),
            other => Err(PrepCacheError::Corrupt(format!("invalid PrepTier {other}"))),
        }
    }
}

/// Hardware-aware deployment profile (W35 `#16`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PrepProfile {
    /// OSG backfill sweet spot (`<= 500 MiB` cache, `<= 2 GiB` RSS, no large MITM table).
    #[default]
    CompactOsg = 0,
    /// ICC high-RAM node (`64–256 GiB` mmap MITM tail table + all Dual/Coker/Aut/Trace sections).
    IccHighRam = 1,
}

impl TryFrom<u8> for PrepProfile {
    type Error = PrepCacheError;

    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::CompactOsg),
            1 => Ok(Self::IccHighRam),
            other => Err(PrepCacheError::Corrupt(format!(
                "invalid PrepProfile {other}"
            ))),
        }
    }
}

/// Build options controlling which preprocessing sections are generated into `code_prep.bin`.
#[derive(Clone, Debug)]
pub struct PrepBuildOptions {
    pub tier: PrepTier,
    pub profile: PrepProfile,
    pub ram_budget_bytes: u64,
    pub max_prep_secs: u64,
    pub enable_dual_coker: bool,
    pub enable_aut_coset: bool,
    pub enable_mitm_tail: bool,
}

impl Default for PrepBuildOptions {
    fn default() -> Self {
        Self::for_tier(PrepTier::Tier1)
    }
}

impl PrepBuildOptions {
    pub fn for_tier(tier: PrepTier) -> Self {
        match tier {
            PrepTier::Tier0 => Self {
                tier,
                profile: PrepProfile::CompactOsg,
                ram_budget_bytes: 0,
                max_prep_secs: 0,
                enable_dual_coker: false,
                enable_aut_coset: false,
                enable_mitm_tail: false,
            },
            PrepTier::Tier1 => Self::compact_osg(PrepTier::Tier1),
            PrepTier::Tier2 => Self::icc_high_ram(64),
        }
    }

    /// OSG compact profile (`<= 500 MiB` `code_prep.bin`, Dual/Coker + Aut/Coset + Trace, NO MITM).
    pub fn compact_osg(tier: PrepTier) -> Self {
        Self {
            tier,
            profile: PrepProfile::CompactOsg,
            ram_budget_bytes: PREP_OSG_COMPACT_MAX_BYTES,
            max_prep_secs: if tier == PrepTier::Tier2 { 1800 } else { 300 },
            enable_dual_coker: tier != PrepTier::Tier0,
            enable_aut_coset: tier != PrepTier::Tier0,
            enable_mitm_tail: false,
        }
    }

    /// ICC high-RAM profile (`64–256 GiB` mmap MITM tail + all Dual/Coker/Aut/Trace sections).
    pub fn icc_high_ram(ram_gib: u64) -> Self {
        let clamped_gib = ram_gib.clamp(64, 256);
        Self {
            tier: PrepTier::Tier2,
            profile: PrepProfile::IccHighRam,
            ram_budget_bytes: clamped_gib * 1024 * 1024 * 1024,
            max_prep_secs: 7200,
            enable_dual_coker: true,
            enable_aut_coset: true,
            enable_mitm_tail: true,
        }
    }
}

/// Typed section identifiers stored in the `code_prep.bin` section directory.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    /// Pillar 1: 512-lane AVX-512 multi-shell Coker/Dual cutting-plane bank.
    DualCokerBank = 1,
    /// Pillar 2: Multi-ply Schreier-Sims automorphism stabilizer subgroups & CSS coset tables.
    AutCosetOrbits = 2,
    /// Pillar 3: Large-RAM exact weight <= 3..4 syndrome-to-min-weight MITM tail tables (ICC only).
    MitmTailTable = 3,
    /// Provenance & telemetry UTF-8 JSON blob.
    MetadataJson = 4,
    /// W35 Accelerator #3: Trace-trained `W-2, W-1` per-coker-row pruning efficacy & pivot weights.
    TraceRowPivotProfile = 5,
    /// Wave-3 Quotient-MITM sector (`QEDT3MIT`, CompactOsg `w<=3` Bloom16 or IccHighRam `w<=4` exact).
    QuotientMitmSector = 6,
    /// Wave-4 Graph-TJoin catalog (`GTJ1`, strict-triangle unit metric + verified translations).
    GraphTJoinCatalog = 7,
    /// Wave-4 Local-Tile catalog (`W35TILE`, 8 KiB scalar + 112 KiB L/R Pareto slabs).
    LocalTileCatalog = 8,
    /// Wave-12C multi-sector `G`-equivariant Orbit-Parity bank (`W35ORB01`, `< 6 KiB`, `#298`).
    OrbitParityBank = 9,
}

impl TryFrom<u32> for SectionKind {
    type Error = PrepCacheError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::DualCokerBank),
            2 => Ok(Self::AutCosetOrbits),
            3 => Ok(Self::MitmTailTable),
            4 => Ok(Self::MetadataJson),
            5 => Ok(Self::TraceRowPivotProfile),
            6 => Ok(Self::QuotientMitmSector),
            7 => Ok(Self::GraphTJoinCatalog),
            8 => Ok(Self::LocalTileCatalog),
            9 => Ok(Self::OrbitParityBank),
            other => Err(PrepCacheError::Corrupt(format!(
                "unknown section kind {other}"
            ))),
        }
    }
}

#[derive(Debug)]
pub enum PrepCacheError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    EndianMismatch(u32),
    FingerprintMismatch {
        expected: CodeFingerprint,
        found: CodeFingerprint,
    },
    ChecksumMismatch {
        context: &'static str,
        expected: u64,
        found: u64,
    },
    Corrupt(String),
}

impl fmt::Display for PrepCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "prep_cache I/O error: {e}"),
            Self::InvalidMagic => write!(f, "prep_cache: invalid magic header"),
            Self::UnsupportedVersion(v) => {
                write!(f, "prep_cache: unsupported format version {v}")
            }
            Self::EndianMismatch(e) => write!(f, "prep_cache: endian mismatch 0x{e:08x}"),
            Self::FingerprintMismatch { expected, found } => write!(
                f,
                "prep_cache: code fingerprint mismatch (expected {expected}, found {found})"
            ),
            Self::ChecksumMismatch {
                context,
                expected,
                found,
            } => write!(
                f,
                "prep_cache: checksum mismatch in {context} (expected 0x{expected:016x}, found 0x{found:016x})"
            ),
            Self::Corrupt(msg) => write!(f, "prep_cache: corrupt archive: {msg}"),
        }
    }
}

impl std::error::Error for PrepCacheError {}

impl From<io::Error> for PrepCacheError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

// ---------------------------------------------------------------------------
// On-disk Header & Section Directory (Little-Endian, Directory-Checksummed)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepHeader {
    pub format_version: u32,
    pub tier: PrepTier,
    pub profile: PrepProfile,
    pub flags: u32,
    pub n: u32,
    pub m: u32,
    pub g: u32,
    pub anchor_site: u32,
    pub code_fingerprint: CodeFingerprint,
    pub section_count: u32,
    pub dir_offset: u64,
    pub total_file_len: u64,
    pub dir_checksum: u64,
    pub header_checksum: u64,
}

impl PrepHeader {
    fn encode(&self) -> [u8; PREP_HEADER_BYTES] {
        let mut buf = [0u8; PREP_HEADER_BYTES];
        buf[0..8].copy_from_slice(&PREP_MAGIC);
        buf[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        buf[12..16].copy_from_slice(&PREP_ENDIAN_TAG.to_le_bytes());
        buf[16] = self.tier as u8;
        buf[17] = self.profile as u8;
        // 18..20 reserved zero
        buf[20..24].copy_from_slice(&self.flags.to_le_bytes());
        buf[24..28].copy_from_slice(&self.n.to_le_bytes());
        buf[28..32].copy_from_slice(&self.m.to_le_bytes());
        buf[32..36].copy_from_slice(&self.g.to_le_bytes());
        buf[36..40].copy_from_slice(&self.anchor_site.to_le_bytes());
        buf[40..72].copy_from_slice(&self.code_fingerprint.0);
        buf[72..76].copy_from_slice(&self.section_count.to_le_bytes());
        // 76..80 reserved zero
        buf[80..88].copy_from_slice(&self.dir_offset.to_le_bytes());
        buf[88..96].copy_from_slice(&self.total_file_len.to_le_bytes());
        buf[96..104].copy_from_slice(&self.dir_checksum.to_le_bytes());
        // 104..120 reserved zero
        let cksum = Sha256::digest_u64(&buf[0..120]);
        buf[120..128].copy_from_slice(&cksum.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8]) -> Result<Self, PrepCacheError> {
        if buf.len() < PREP_HEADER_BYTES {
            return Err(PrepCacheError::Corrupt(format!(
                "file truncated: {} < {PREP_HEADER_BYTES}",
                buf.len()
            )));
        }
        if buf[0..8] != PREP_MAGIC {
            return Err(PrepCacheError::InvalidMagic);
        }
        let format_version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if format_version != PREP_FORMAT_VERSION {
            return Err(PrepCacheError::UnsupportedVersion(format_version));
        }
        let endian = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if endian != PREP_ENDIAN_TAG {
            return Err(PrepCacheError::EndianMismatch(endian));
        }
        let stored_cksum = u64::from_le_bytes(buf[120..128].try_into().unwrap());
        let calc_cksum = Sha256::digest_u64(&buf[0..120]);
        if stored_cksum != calc_cksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "header",
                expected: stored_cksum,
                found: calc_cksum,
            });
        }
        let tier = PrepTier::try_from(buf[16])?;
        let profile = PrepProfile::try_from(buf[17])?;
        let flags = u32::from_le_bytes(buf[20..24].try_into().unwrap());
        let n = u32::from_le_bytes(buf[24..28].try_into().unwrap());
        let m = u32::from_le_bytes(buf[28..32].try_into().unwrap());
        let g = u32::from_le_bytes(buf[32..36].try_into().unwrap());
        let anchor_site = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        let mut fp = [0u8; 32];
        fp.copy_from_slice(&buf[40..72]);
        let section_count = u32::from_le_bytes(buf[72..76].try_into().unwrap());
        let dir_offset = u64::from_le_bytes(buf[80..88].try_into().unwrap());
        let total_file_len = u64::from_le_bytes(buf[88..96].try_into().unwrap());
        let dir_checksum = u64::from_le_bytes(buf[96..104].try_into().unwrap());
        if (section_count as usize) > PREP_MAX_SECTIONS {
            return Err(PrepCacheError::Corrupt(format!(
                "section_count {section_count} exceeds max {PREP_MAX_SECTIONS}"
            )));
        }
        if dir_offset != PREP_HEADER_BYTES as u64 {
            return Err(PrepCacheError::Corrupt(format!(
                "invalid dir_offset {dir_offset}"
            )));
        }
        Ok(Self {
            format_version,
            tier,
            profile,
            flags,
            n,
            m,
            g,
            anchor_site,
            code_fingerprint: CodeFingerprint(fp),
            section_count,
            dir_offset,
            total_file_len,
            dir_checksum,
            header_checksum: stored_cksum,
        })
    }
}

/// 64-byte section directory entry (no silent truncation: `meta: [u64; 2]` + `aux_u32: u32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionEntry {
    pub kind: SectionKind,
    pub version: u32,
    pub flags: u32,
    pub aux_u32: u32,
    pub offset: u64,
    pub byte_len: u64,
    pub elem_count: u64,
    pub checksum: u64,
    pub meta: [u64; 2],
}

impl SectionEntry {
    fn encode(&self) -> [u8; PREP_SECTION_ENTRY_BYTES] {
        let mut buf = [0u8; PREP_SECTION_ENTRY_BYTES];
        buf[0..4].copy_from_slice(&(self.kind as u32).to_le_bytes());
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.aux_u32.to_le_bytes());
        buf[16..24].copy_from_slice(&self.offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.elem_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.checksum.to_le_bytes());
        buf[48..56].copy_from_slice(&self.meta[0].to_le_bytes());
        buf[56..64].copy_from_slice(&self.meta[1].to_le_bytes());
        buf
    }

    fn decode(buf: &[u8]) -> Result<Self, PrepCacheError> {
        if buf.len() < PREP_SECTION_ENTRY_BYTES {
            return Err(PrepCacheError::Corrupt("truncated section entry".into()));
        }
        let kind = SectionKind::try_from(u32::from_le_bytes(buf[0..4].try_into().unwrap()))?;
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let flags = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let aux_u32 = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let byte_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let elem_count = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let checksum = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let m0 = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let m1 = u64::from_le_bytes(buf[56..64].try_into().unwrap());
        Ok(Self {
            kind,
            version,
            flags,
            aux_u32,
            offset,
            byte_len,
            elem_count,
            checksum,
            meta: [m0, m1],
        })
    }
}

#[inline]
fn checked_align_up_64(x: u64) -> Result<u64, PrepCacheError> {
    x.checked_add(PREP_ALIGN as u64 - 1)
        .map(|v| v & !(PREP_ALIGN as u64 - 1))
        .ok_or_else(|| PrepCacheError::Corrupt("offset alignment overflow".into()))
}

// ---------------------------------------------------------------------------
// Zero-Dependency Aligned Owned Snapshot & Read-Only Linux mmap Backing
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u8; 64]);

struct AlignedOwned {
    lines: Vec<CacheLine>,
    len: usize,
}

impl AlignedOwned {
    fn from_bytes(src: &[u8]) -> Self {
        let n_lines = src.len().div_ceil(64);
        let mut lines = vec![CacheLine([0u8; 64]); n_lines];
        if !src.is_empty() {
            // SAFETY: `lines` has `n_lines * 64 >= src.len()` initialized bytes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(lines.as_mut_ptr() as *mut u8, n_lines * 64)
            };
            dst[..src.len()].copy_from_slice(src);
        }
        Self {
            lines,
            len: src.len(),
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `lines` owns `>= self.len` initialized bytes aligned to 64 bytes.
            unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const u8, self.len) }
        }
    }
}

#[cfg(unix)]
mod unix_mmap {
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;
    use std::ptr::NonNull;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;
    const MADV_RANDOM: i32 = 1;

    // Guaranteed 64-bit target by top-of-file compile_error!; `off_t` is `i64` on LP64 Linux glibc/musl.
    type OffT = i64;

    extern "C" {
        fn mmap(
            addr: *mut u8,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: OffT,
        ) -> *mut u8;
        fn munmap(addr: *mut u8, length: usize) -> i32;
        fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
    }

    /// Read-only POSIX `mmap` region (page-aligned => always 64-byte AVX-512 aligned).
    ///
    /// # Immutability Contract
    /// Callers must only map immutable published `code_prep.bin` files (published via atomic
    /// temp-file + rename and never mutated or truncated in place). For files <= 500 MiB on
    /// shared filesystems where external truncation is a concern, prefer `PrepCache::load_owned`.
    pub struct MmapRegion {
        ptr: NonNull<u8>,
        len: usize,
    }

    // SAFETY: Read-only private mapping of an immutable published cache file.
    unsafe impl Send for MmapRegion {}
    unsafe impl Sync for MmapRegion {}

    impl MmapRegion {
        pub fn map_readonly(file: &File, len: usize) -> io::Result<Self> {
            if len == 0 || len > (isize::MAX as usize) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid mmap length for prep_cache file",
                ));
            }
            // SAFETY: Valid open fd, `0 < len <= isize::MAX`, `PROT_READ | MAP_PRIVATE`, offset 0.
            let raw = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == MAP_FAILED || raw.is_null() {
                return Err(io::Error::last_os_error());
            }
            if len >= 64 * 1024 * 1024 {
                unsafe {
                    let _ = madvise(raw, len, MADV_RANDOM);
                }
            }
            let ptr = NonNull::new(raw).expect("non-null mmap ptr");
            Ok(Self { ptr, len })
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            // SAFETY: `0 < self.len <= isize::MAX`; immutable published file contract holds until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` came directly from `mmap`.
            unsafe {
                let _ = munmap(self.ptr.as_ptr(), self.len);
            }
        }
    }
}

enum PrepBacking {
    #[cfg(unix)]
    Mmap(unix_mmap::MmapRegion),
    Owned(AlignedOwned),
}

impl PrepBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Self::Mmap(m) => m.as_bytes(),
            Self::Owned(o) => o.as_bytes(),
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Copy Pod Casting & Typed Section Views (Pillars 1, 2, 3 & Accel #3)
// ---------------------------------------------------------------------------

mod sealed {
    pub trait PodSealed {}
}

/// Plain-old-data marker for safe zero-copy views into 64-byte aligned sections.
///
/// # Safety
/// Every bit pattern is valid, type has no padding UB or interior mutability,
/// and `align_of::<Self>() <= 64`.
pub unsafe trait Pod: Copy + sealed::PodSealed + 'static {}

impl sealed::PodSealed for u32 {}
unsafe impl Pod for u32 {}

impl sealed::PodSealed for u64 {}
unsafe impl Pod for u64 {}

/// Single 16-byte open-addressed MITM tail table slot (4 slots per 64-byte cache line).
/// Supports up to 256 GiB (`16B` slots) via ICC read-only `mmap`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MitmTailSlot {
    /// 64-bit syndrome key (low 64 bits of canonical syndrome or Zobrist hash).
    pub syn_key: u64,
    /// Upper 24 bits: secondary tag; low 8 bits: candidate weight (`0` = empty slot).
    pub tag_and_wt: u32,
    /// Packed witness descriptor or overflow index.
    pub witness_packed: u32,
}

impl sealed::PodSealed for MitmTailSlot {}
unsafe impl Pod for MitmTailSlot {}

impl MitmTailSlot {
    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.tag_and_wt & 0xff) == 0
    }

    #[inline]
    pub const fn weight(&self) -> u8 {
        (self.tag_and_wt & 0xff) as u8
    }

    #[inline]
    pub const fn tag(&self) -> u32 {
        self.tag_and_wt >> 8
    }
}

/// W35 Accelerator #3: Per-coker-row pruning efficacy recorded on `W-2, W-1` runs (16 B, Pod).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CokerRowTrace {
    pub row_id: u32,
    pub eval_count: u32,
    pub prune_hits: u32,
    /// Fixed-point efficacy score (higher = stronger pruner; e.g. Q16 hit-rate / UCB1 weight).
    pub score_q16: u32,
}

impl sealed::PodSealed for CokerRowTrace {}
unsafe impl Pod for CokerRowTrace {}

/// W35 Accelerator #3: Per-site or per-check pivot ordering weight from `W-2, W-1` runs (16 B, Pod).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PivotWeightTrace {
    pub entity_id: u32,
    pub branch_count: u32,
    pub subtree_nodes_scaled: u32,
    /// Higher = prefer branching earlier (Q16.16 fixed-point priority).
    pub priority_q16: u32,
}

impl sealed::PodSealed for PivotWeightTrace {}
unsafe impl Pod for PivotWeightTrace {}

/// Safely cast an aligned byte subslice into `&[T]` after verifying alignment and exact length.
fn cast_aligned_slice<T: Pod>(bytes: &[u8]) -> Result<&[T], PrepCacheError> {
    let elem_size = std::mem::size_of::<T>();
    let elem_align = std::mem::align_of::<T>();
    if elem_size == 0 || elem_align > PREP_ALIGN {
        return Err(PrepCacheError::Corrupt("invalid Pod layout".into()));
    }
    if bytes.len() % elem_size != 0 {
        return Err(PrepCacheError::Corrupt(format!(
            "section length {} not divisible by elem size {elem_size}",
            bytes.len()
        )));
    }
    let ptr = bytes.as_ptr();
    if (ptr as usize) % elem_align != 0 {
        return Err(PrepCacheError::Corrupt(format!(
            "section pointer {:p} not aligned to {elem_align}",
            ptr
        )));
    }
    let count = bytes.len() / elem_size;
    // SAFETY: `T: Pod` accepts any bit pattern, pointer is aligned, and `count * elem_size == bytes.len()`.
    Ok(unsafe { std::slice::from_raw_parts(ptr as *const T, count) })
}

/// Zero-copy view of Section 1 (`DualCokerBank`): 512-lane AVX-512 multi-shell Coker/Dual bank.
#[derive(Clone, Copy, Debug)]
pub struct DualCokerBankView<'a> {
    pub num_shells: u32,
    pub lanes_per_shell: u32,
    pub n_words: u32,
    pub words: &'a [u64],
    pub entry: SectionEntry,
}

/// Zero-copy view of Section 2 (`AutCosetOrbits`): Multi-ply Schreier-Sims & CSS coset tables.
#[derive(Clone, Copy, Debug)]
pub struct AutCosetView<'a> {
    pub max_ply: u32,
    pub num_generators: u32,
    pub n: u32,
    pub table_u32: &'a [u32],
    pub entry: SectionEntry,
}

/// Zero-copy view of Section 3 (`MitmTailTable`): Large-RAM exact weight `<= 3..4` tail table.
///
/// **Exactness Contract:** `lookup_candidate` returns an *unverified* hash/tag match; callers
/// MUST verify the candidate witness against the full exact syndrome before accepting a witness,
/// and MUST ONLY treat misses as an exact absence proof when the table was built with
/// `max_probe_len > 0` enforcing complete insertion of all weight `<= max_tail_wt` patterns!
#[derive(Clone, Copy, Debug)]
pub struct MitmTailView<'a> {
    pub max_tail_wt: u32,
    pub hash_bits: u32,
    pub max_probe_len: u32,
    pub slots: &'a [MitmTailSlot],
    pub entry: SectionEntry,
}

/// Collision-complete linear-probe iterator over matching `(syn_key, tag24)` slots.
pub struct MitmProbeIter<'a> {
    slots: &'a [MitmTailSlot],
    mask: usize,
    idx: usize,
    remaining: usize,
    syn_key: u64,
    want_tag: u32,
}

impl<'a> Iterator for MitmProbeIter<'a> {
    type Item = MitmTailSlot;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.remaining > 0 {
            self.remaining -= 1;
            let slot = self.slots[self.idx];
            self.idx = (self.idx + 1) & self.mask;
            if slot.is_empty() {
                self.remaining = 0;
                return None;
            }
            if slot.syn_key == self.syn_key && slot.tag() == self.want_tag {
                return Some(slot);
            }
        }
        None
    }
}

impl<'a> MitmTailView<'a> {
    /// Iterate ALL colliding slots matching `(syn_key, tag24)` along the probe sequence until an
    /// empty slot or `max_probe_len` (0 => full table). Callers must verify each yielded candidate
    /// against the exact syndrome so an earlier hash+tag collision cannot shadow a valid entry.
    #[inline]
    pub fn probe_candidates(&self, syn_key: u64, tag24: u32) -> MitmProbeIter<'a> {
        let len = self.slots.len();
        if len == 0 || !len.is_power_of_two() {
            return MitmProbeIter {
                slots: &[],
                mask: 0,
                idx: 0,
                remaining: 0,
                syn_key,
                want_tag: 0,
            };
        }
        let limit = if self.max_probe_len == 0 {
            len
        } else {
            (self.max_probe_len as usize).min(len)
        };
        let mask = len - 1;
        MitmProbeIter {
            slots: self.slots,
            mask,
            idx: (syn_key as usize) & mask,
            remaining: limit,
            syn_key,
            want_tag: tag24 & 0x00ff_ffff,
        }
    }

    /// Convenience first-match lookup (prefer `probe_candidates` when verifying collisions).
    #[inline]
    pub fn lookup_candidate(&self, syn_key: u64, tag24: u32) -> Option<MitmTailSlot> {
        self.probe_candidates(syn_key, tag24).next()
    }
}

/// Zero-copy view of Section 5 (`TraceRowPivotProfile`): `W-2, W-1` coker-row efficacy & pivot weights.
#[derive(Clone, Copy, Debug)]
pub struct TraceRowPivotView<'a> {
    pub source_cutoff: u32,
    pub coker_rows: &'a [CokerRowTrace],
    pub pivot_weights: &'a [PivotWeightTrace],
    pub entry: SectionEntry,
}

impl<'a> TraceRowPivotView<'a> {
    /// Deterministic top-`k` (e.g. `512`) coker row IDs ranked by `(score_q16, prune_hits, -row_id)`.
    pub fn top_k_coker_rows(&self, k: usize) -> Vec<u32> {
        let mut ranked: Vec<&CokerRowTrace> = self.coker_rows.iter().collect();
        ranked.sort_unstable_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| b.prune_hits.cmp(&a.prune_hits))
                .then_with(|| a.row_id.cmp(&b.row_id))
        });
        ranked.into_iter().take(k).map(|r| r.row_id).collect()
    }
}

// ---------------------------------------------------------------------------
// Atomic Writer (`PrepCacheWriter`)
// ---------------------------------------------------------------------------

struct PendingSection {
    kind: SectionKind,
    version: u32,
    flags: u32,
    aux_u32: u32,
    elem_count: u64,
    meta: [u64; 2],
    data: Vec<u8>,
}

/// Builder / atomic writer for `code_prep.bin`.
/// Retries temp-file creation on `AlreadyExists`, cleans up only its own file, fsyncs file +
/// parent dir, renames atomically, and maps the exact handle it wrote (zero post-rename race).
pub struct PrepCacheWriter {
    tier: PrepTier,
    profile: PrepProfile,
    flags: u32,
    n: u32,
    m: u32,
    g: u32,
    anchor_site: u32,
    fingerprint: CodeFingerprint,
    sections: Vec<PendingSection>,
}

impl PrepCacheWriter {
    pub fn new(code: &CsrCode, tier: PrepTier) -> Result<Self, PrepCacheError> {
        Self::new_with_profile(code, tier, PrepProfile::CompactOsg)
    }

    pub fn new_with_profile(
        code: &CsrCode,
        tier: PrepTier,
        profile: PrepProfile,
    ) -> Result<Self, PrepCacheError> {
        Ok(Self {
            tier,
            profile,
            flags: 0,
            n: u32::try_from(code.n)
                .map_err(|_| PrepCacheError::Corrupt("code.n exceeds u32".into()))?,
            m: u32::try_from(code.m)
                .map_err(|_| PrepCacheError::Corrupt("code.m exceeds u32".into()))?,
            g: u32::try_from(code.g)
                .map_err(|_| PrepCacheError::Corrupt("code.g exceeds u32".into()))?,
            anchor_site: u32::try_from(code.anchor_site)
                .map_err(|_| PrepCacheError::Corrupt("code.anchor_site exceeds u32".into()))?,
            fingerprint: CodeFingerprint::from_csr(code),
            sections: Vec::new(),
        })
    }

    pub fn add_section_bytes(
        &mut self,
        kind: SectionKind,
        version: u32,
        flags: u32,
        aux_u32: u32,
        elem_count: u64,
        meta: [u64; 2],
        data: Vec<u8>,
    ) -> Result<(), PrepCacheError> {
        let ver_ok = version == 1 || (kind == SectionKind::DualCokerBank && version == 2);
        if !ver_ok {
            return Err(PrepCacheError::UnsupportedVersion(version));
        }
        if kind == SectionKind::DualCokerBank
            && version == 2
            && self.profile == PrepProfile::CompactOsg
            && (data.len() as u64) > PREP_OSG_MAX_BOX_DUAL512_BYTES
        {
            return Err(PrepCacheError::Corrupt(format!(
                "CompactOsg rejects DualCokerBank v2 of {} bytes (> {} MiB cap)",
                data.len(),
                PREP_OSG_MAX_BOX_DUAL512_BYTES / (1024 * 1024)
            )));
        }
        if kind == SectionKind::OrbitParityBank
            && self.profile == PrepProfile::CompactOsg
            && (data.len() as u64) > PREP_OSG_MAX_ORBIT_PARITY_BYTES
        {
            return Err(PrepCacheError::Corrupt(format!(
                "CompactOsg rejects OrbitParityBank of {} bytes (> {} KiB cap)",
                data.len(),
                PREP_OSG_MAX_ORBIT_PARITY_BYTES / 1024
            )));
        }
        if kind == SectionKind::MitmTailTable {
            if elem_count > 0 && !elem_count.is_power_of_two() {
                return Err(PrepCacheError::Corrupt(format!(
                    "MitmTailTable elem_count ({elem_count}) must be 0 or a power of two"
                )));
            }
            if self.profile == PrepProfile::CompactOsg
                && (data.len() as u64) > PREP_OSG_MAX_MITM_BYTES
            {
                return Err(PrepCacheError::Corrupt(format!(
                    "CompactOsg rejects MitmTailTable of {} bytes (> {} MiB cap)",
                    data.len(),
                    PREP_OSG_MAX_MITM_BYTES / (1024 * 1024)
                )));
            }
        }
        if self.sections.len() >= PREP_MAX_SECTIONS {
            return Err(PrepCacheError::Corrupt(
                "too many sections in PrepCacheWriter".into(),
            ));
        }
        if self.sections.iter().any(|s| s.kind == kind) {
            return Err(PrepCacheError::Corrupt(format!(
                "duplicate section kind {kind:?}"
            )));
        }
        self.sections.push(PendingSection {
            kind,
            version,
            flags,
            aux_u32,
            elem_count,
            meta,
            data,
        });
        Ok(())
    }

    pub fn add_pod_section<T: Pod>(
        &mut self,
        kind: SectionKind,
        version: u32,
        flags: u32,
        aux_u32: u32,
        meta: [u64; 2],
        elems: &[T],
    ) -> Result<(), PrepCacheError> {
        let byte_len = std::mem::size_of_val(elems);
        let mut raw = vec![0u8; byte_len];
        if byte_len > 0 {
            // SAFETY: `T: Pod` has no uninit padding bytes.
            let src = unsafe { std::slice::from_raw_parts(elems.as_ptr() as *const u8, byte_len) };
            raw.copy_from_slice(src);
        }
        self.add_section_bytes(
            kind,
            version,
            flags,
            aux_u32,
            elems.len() as u64,
            meta,
            raw,
        )
    }

    /// Add Wave-12B `DualCokerBank` `version = 2` (`W35BD512`, `#281` Guard #5) section.
    pub fn add_box_dual512(
        &mut self,
        wire: &w35_bounds_box_dual512::Bd512WireBank,
    ) -> Result<(), PrepCacheError> {
        let payload = wire
            .encode_padded_8()
            .map_err(|e| PrepCacheError::Corrupt(format!("W35BD512 encode failed: {e}")))?;
        let elem_count = (payload.len() / 8) as u64;
        self.add_section_bytes(
            SectionKind::DualCokerBank,
            2,
            u32::from(wire.css_side),
            u32::from(wire.q_scale),
            elem_count,
            [wire.lanes.len() as u64, wire.cuts.len() as u64],
            payload,
        )
    }

    /// Add Wave-12C multi-sector `OrbitParityBank` (`W35ORB01`, `< 6 KiB`, `#298`) section.
    pub fn add_orbit_parity_bank(
        &mut self,
        wire: &w35_bounds_orbit_parity::OrbWireBundle,
    ) -> Result<(), PrepCacheError> {
        let payload = wire
            .encode_padded_8()
            .map_err(|e| PrepCacheError::Corrupt(format!("W35ORB01 encode failed: {e}")))?;
        let elem_count = (payload.len() / 8) as u64;
        self.add_section_bytes(
            SectionKind::OrbitParityBank,
            1,
            u32::from(wire.css_side),
            wire.sectors.len() as u32,
            elem_count,
            [wire.stab_rank as u64, wire.sectors.len() as u64],
            payload,
        )
    }

    /// Add W35 Accelerator #3 `TraceRowPivotProfile` section (`W-2, W-1` coker-row & pivot traces).
    pub fn add_trace_row_pivot_profile(
        &mut self,
        source_cutoff: u32,
        coker_rows: &[CokerRowTrace],
        pivot_weights: &[PivotWeightTrace],
    ) -> Result<(), PrepCacheError> {
        let b0 = std::mem::size_of_val(coker_rows);
        let b1 = std::mem::size_of_val(pivot_weights);
        let total_b = b0
            .checked_add(b1)
            .ok_or_else(|| PrepCacheError::Corrupt("trace section size overflow".into()))?;
        let mut raw = vec![0u8; total_b];
        if b0 > 0 {
            let src0 = unsafe { std::slice::from_raw_parts(coker_rows.as_ptr() as *const u8, b0) };
            raw[..b0].copy_from_slice(src0);
        }
        if b1 > 0 {
            let src1 =
                unsafe { std::slice::from_raw_parts(pivot_weights.as_ptr() as *const u8, b1) };
            raw[b0..b0 + b1].copy_from_slice(src1);
        }
        let elem_count = (coker_rows.len() as u64)
            .checked_add(pivot_weights.len() as u64)
            .ok_or_else(|| PrepCacheError::Corrupt("trace elem count overflow".into()))?;
        self.add_section_bytes(
            SectionKind::TraceRowPivotProfile,
            1,
            0,
            source_cutoff,
            elem_count,
            [coker_rows.len() as u64, pivot_weights.len() as u64],
            raw,
        )
    }

    fn build_layout(&self) -> Result<(PrepHeader, Vec<SectionEntry>, Vec<u8>), PrepCacheError> {
        let dir_offset = PREP_HEADER_BYTES as u64;
        let dir_bytes = (self.sections.len() as u64)
            .checked_mul(PREP_SECTION_ENTRY_BYTES as u64)
            .ok_or_else(|| PrepCacheError::Corrupt("directory size overflow".into()))?;
        let dir_end = dir_offset
            .checked_add(dir_bytes)
            .ok_or_else(|| PrepCacheError::Corrupt("directory end overflow".into()))?;
        let mut cursor = checked_align_up_64(dir_end)?;
        let mut entries = Vec::with_capacity(self.sections.len());
        let mut dir_raw = Vec::with_capacity(dir_bytes as usize);
        for s in &self.sections {
            let offset = checked_align_up_64(cursor)?;
            let byte_len = s.data.len() as u64;
            let end = offset
                .checked_add(byte_len)
                .ok_or_else(|| PrepCacheError::Corrupt("section end overflow".into()))?;
            let checksum = Sha256::digest_u64(&s.data);
            let e = SectionEntry {
                kind: s.kind,
                version: s.version,
                flags: s.flags,
                aux_u32: s.aux_u32,
                offset,
                byte_len,
                elem_count: s.elem_count,
                checksum,
                meta: s.meta,
            };
            dir_raw.extend_from_slice(&e.encode());
            entries.push(e);
            cursor = checked_align_up_64(end)?;
        }
        if cursor > (isize::MAX as u64) {
            return Err(PrepCacheError::Corrupt(
                "total cache size exceeds addressable isize::MAX".into(),
            ));
        }
        if self.profile == PrepProfile::CompactOsg && cursor > PREP_OSG_COMPACT_MAX_BYTES {
            return Err(PrepCacheError::Corrupt(format!(
                "CompactOsg cache size {cursor} exceeds 500 MiB limit ({PREP_OSG_COMPACT_MAX_BYTES})"
            )));
        }
        let dir_checksum = Sha256::digest_u64(&dir_raw);
        let header = PrepHeader {
            format_version: PREP_FORMAT_VERSION,
            tier: self.tier,
            profile: self.profile,
            flags: self.flags,
            n: self.n,
            m: self.m,
            g: self.g,
            anchor_site: self.anchor_site,
            code_fingerprint: self.fingerprint,
            section_count: entries.len() as u32,
            dir_offset,
            total_file_len: cursor,
            dir_checksum,
            header_checksum: 0,
        };
        // Pre-validate all directory invariants before any disk write or atomic rename!
        PrepCache::validate_entries(&header, &entries, dir_end)?;
        Ok((header, entries, dir_raw))
    }

    /// Serialize into a 64-byte aligned in-memory `PrepCache`.
    pub fn finish_in_memory(self) -> Result<PrepCache, PrepCacheError> {
        let (header, entries, dir_raw) = self.build_layout()?;
        let total = usize::try_from(header.total_file_len)
            .map_err(|_| PrepCacheError::Corrupt("in-memory buffer size overflow".into()))?;
        let mut buf = vec![0u8; total];
        let hdr_bytes = header.encode();
        buf[0..PREP_HEADER_BYTES].copy_from_slice(&hdr_bytes);
        buf[PREP_HEADER_BYTES..PREP_HEADER_BYTES + dir_raw.len()].copy_from_slice(&dir_raw);
        for (s, e) in self.sections.iter().zip(entries.iter()) {
            let off = e.offset as usize;
            buf[off..off + s.data.len()].copy_from_slice(&s.data);
        }
        PrepCache::from_backing(
            PrepBacking::Owned(AlignedOwned::from_bytes(&buf)),
            &self.fingerprint,
            true,
            None,
        )
    }

    /// Atomically publish `code_prep.bin` (`create_new` + validate + `sync_all` + `rename` +
    /// parent dir sync) and return the validated `PrepHeader` without mapping the file.
    /// Recommended for multi-GiB ICC caches (`64–256 GiB`) before opening via `unsafe load_mmap_with_verify`.
    pub fn finish_atomic_to_disk(self, path: &Path) -> Result<PrepHeader, PrepCacheError> {
        let (header, _file) = self.publish_file(path)?;
        Ok(header)
    }

    /// Atomically write `code_prep.bin` (`<= 500 MiB`) and return a safe owned-snapshot `PrepCache`
    /// built directly from the verified written file descriptor (zero post-rename race, zero mmap UB).
    /// Checks the 500 MiB cap BEFORE creating/renaming so an oversized ICC cache NEVER overwrites
    /// an existing valid file at `path` (use `finish_atomic_to_disk` + `unsafe load_mmap_with_verify`).
    pub fn finish_atomic(self, path: &Path) -> Result<PrepCache, PrepCacheError> {
        let fp = self.fingerprint;
        let (header_preview, _, _) = self.build_layout()?;
        if header_preview.total_file_len > PREP_OSG_COMPACT_MAX_BYTES {
            return Err(PrepCacheError::Corrupt(format!(
                "file {} bytes exceeds safe owned cap ({PREP_OSG_COMPACT_MAX_BYTES}); use finish_atomic_to_disk + unsafe load_mmap_with_verify",
                header_preview.total_file_len
            )));
        }
        let (header, mut file) = self.publish_file(path)?;
        use std::io::Seek;
        file.seek(io::SeekFrom::Start(0))?;
        let mut bytes = Vec::with_capacity(header.total_file_len as usize);
        file.take(PREP_OSG_COMPACT_MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if (bytes.len() as u64) != header.total_file_len {
            return Err(PrepCacheError::Corrupt(format!(
                "written file length {} != expected {}",
                bytes.len(),
                header.total_file_len
            )));
        }
        PrepCache::from_backing(
            PrepBacking::Owned(AlignedOwned::from_bytes(&bytes)),
            &fp,
            true,
            Some(path.to_path_buf()),
        )
    }

    fn publish_file(self, path: &Path) -> Result<(PrepHeader, File), PrepCacheError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let (header, entries, dir_raw) = self.build_layout()?;
        let base_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("code_prep.bin");

        // Retry `create_new` on collisions; ONLY unlink a temp file we actually created.
        let mut created: Option<(PathBuf, File)> = None;
        for attempt in 0..64u32 {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".{base_name}.tmp.{}.{seq}.{attempt}", std::process::id());
            let candidate = path.with_file_name(tmp_name);
            match OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .open(&candidate)
            {
                Ok(f) => {
                    created = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(PrepCacheError::Io(e)),
            }
        }
        let (tmp_path, mut file) = created.ok_or_else(|| {
            PrepCacheError::Io(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "failed to allocate unique temp file for code_prep.bin",
            ))
        })?;

        let write_res = (|| -> io::Result<()> {
            let hdr_bytes = header.encode();
            file.write_all(&hdr_bytes)?;
            file.write_all(&dir_raw)?;
            let mut written = PREP_HEADER_BYTES as u64 + dir_raw.len() as u64;
            let zeros = [0u8; PREP_ALIGN];
            for (s, e) in self.sections.iter().zip(entries.iter()) {
                if e.offset > written {
                    let mut pad = (e.offset - written) as usize;
                    while pad > 0 {
                        let chunk = pad.min(PREP_ALIGN);
                        file.write_all(&zeros[..chunk])?;
                        pad -= chunk;
                    }
                    written = e.offset;
                }
                file.write_all(&s.data)?;
                written += s.data.len() as u64;
            }
            if header.total_file_len > written {
                let mut pad = (header.total_file_len - written) as usize;
                while pad > 0 {
                    let chunk = pad.min(PREP_ALIGN);
                    file.write_all(&zeros[..chunk])?;
                    pad -= chunk;
                }
            }
            file.sync_all()?;
            Ok(())
        })();

        if let Err(e) = write_res {
            drop(file);
            let _ = fs::remove_file(&tmp_path);
            return Err(PrepCacheError::Io(e));
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            drop(file);
            let _ = fs::remove_file(&tmp_path);
            return Err(PrepCacheError::Io(e));
        }
        if let Some(parent) = path.parent() {
            let dir_p = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            if let Ok(df) = File::open(dir_p) {
                let _ = df.sync_all();
            }
        }
        Ok((header, file))
    }
}

// ---------------------------------------------------------------------------
// Read-Only Loaded `PrepCache` (`Send + Sync`)
// ---------------------------------------------------------------------------

/// Loaded read-only preprocessing cache (`mmap`-backed on ICC high-RAM or owned aligned snapshot
/// on OSG compact shards). Safe to wrap in `Arc<PrepCache>` across all worker threads.
pub struct PrepCache {
    backing: PrepBacking,
    header: PrepHeader,
    entries: Vec<SectionEntry>,
    source_path: Option<PathBuf>,
}

impl fmt::Debug for PrepCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrepCache")
            .field("tier", &self.header.tier)
            .field("profile", &self.header.profile)
            .field("fingerprint", &self.header.code_fingerprint)
            .field("sections", &self.entries.len())
            .field("total_bytes", &self.header.total_file_len)
            .field("source_path", &self.source_path)
            .finish()
    }
}

impl PrepCache {
    /// Safely load `code_prep.bin` (`<= 500 MiB`) into a 64B-aligned owned memory snapshot with
    /// full section-payload checksum verification (immune to concurrent file truncation/`SIGBUS`).
    /// For multi-GiB ICC high-RAM files (`64–256 GiB`), use `unsafe fn load_mmap_with_verify`.
    pub fn load(path: &Path, expected_fp: &CodeFingerprint) -> Result<Self, PrepCacheError> {
        Self::load_owned(path, expected_fp, true)
    }

    /// Safely load `code_prep.bin` (`<= 500 MiB`) from an opened fd into a 64B-aligned owned
    /// memory snapshot. Validates header + directory + profile/size bounds BEFORE allocating or
    /// reading the payload, and bounds reads with `Read::take(cap + 1)` so a concurrently growing
    /// inode can never exceed the limit.
    pub fn load_owned(
        path: &Path,
        expected_fp: &CodeFingerprint,
        full_checksum: bool,
    ) -> Result<Self, PrepCacheError> {
        Self::load_owned_with_max_bytes(path, expected_fp, full_checksum, PREP_OSG_COMPACT_MAX_BYTES)
    }

    /// Safely load `code_prep.bin` from an opened fd enforcing `min(max_bytes, PREP_OSG_COMPACT_MAX_BYTES)`
    /// directly on the opened `File` descriptor (eliminates path-level `fs::metadata` TOCTOU, `#86`).
    pub fn load_owned_with_max_bytes(
        path: &Path,
        expected_fp: &CodeFingerprint,
        full_checksum: bool,
        max_bytes: u64,
    ) -> Result<Self, PrepCacheError> {
        let cap = max_bytes.min(PREP_OSG_COMPACT_MAX_BYTES);
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < PREP_HEADER_BYTES as u64 {
            return Err(PrepCacheError::Corrupt(format!(
                "file length {file_len} < header size {PREP_HEADER_BYTES}"
            )));
        }
        if file_len > cap {
            return Err(PrepCacheError::Corrupt(format!(
                "file length {file_len} exceeds safe owned limit ({cap}); use unsafe load_mmap_with_verify on ICC"
            )));
        }
        // Step 1: Read & validate fixed 128B header BEFORE reading directory or payload.
        let mut hdr_buf = [0u8; PREP_HEADER_BYTES];
        file.read_exact(&mut hdr_buf).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                PrepCacheError::Corrupt("truncated header".into())
            } else {
                PrepCacheError::Io(e)
            }
        })?;
        let header = PrepHeader::decode(&hdr_buf)?;
        if header.code_fingerprint != *expected_fp {
            return Err(PrepCacheError::FingerprintMismatch {
                expected: *expected_fp,
                found: header.code_fingerprint,
            });
        }
        if header.total_file_len > cap {
            return Err(PrepCacheError::Corrupt(format!(
                "header total_file_len {} exceeds safe owned limit ({cap})",
                header.total_file_len
            )));
        }
        // Step 2: Read & validate directory BEFORE allocating/reading the bulk payload!
        let dir_len = (header.section_count as usize)
            .checked_mul(PREP_SECTION_ENTRY_BYTES)
            .ok_or_else(|| PrepCacheError::Corrupt("directory length overflow".into()))?;
        let dir_end = (PREP_HEADER_BYTES as u64)
            .checked_add(dir_len as u64)
            .ok_or_else(|| PrepCacheError::Corrupt("directory end overflow".into()))?;
        if dir_end > header.total_file_len {
            return Err(PrepCacheError::Corrupt(
                "section directory extends past header total_file_len".into(),
            ));
        }
        let mut dir_buf = vec![0u8; dir_len];
        file.read_exact(&mut dir_buf).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                PrepCacheError::Corrupt("truncated section directory".into())
            } else {
                PrepCacheError::Io(e)
            }
        })?;
        let calc_dir_cksum = Sha256::digest_u64(&dir_buf);
        if calc_dir_cksum != header.dir_checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "directory",
                expected: header.dir_checksum,
                found: calc_dir_cksum,
            });
        }
        let mut pre_entries = Vec::with_capacity(header.section_count as usize);
        for i in 0..(header.section_count as usize) {
            let off = i * PREP_SECTION_ENTRY_BYTES;
            pre_entries.push(SectionEntry::decode(
                &dir_buf[off..off + PREP_SECTION_ENTRY_BYTES],
            )?);
        }
        Self::validate_entries(&header, &pre_entries, dir_end)?;

        // Step 3: Verify exact file length BEFORE reserving payload capacity (blocks truncated-file OOM).
        let fd_len = file.metadata()?.len();
        if fd_len != header.total_file_len {
            return Err(PrepCacheError::Corrupt(format!(
                "file length {fd_len} != header total_file_len {}",
                header.total_file_len
            )));
        }

        // Step 4: Bounded read of remaining payload (`take(remaining.min(cap) + 1)` detects concurrent growth!).
        let remaining = header.total_file_len - dir_end;
        let max_rem = cap.saturating_sub(dir_end);
        if remaining > max_rem {
            return Err(PrepCacheError::Corrupt(format!(
                "remaining payload {remaining} exceeds fd cap ({max_rem})"
            )));
        }
        let mut bytes = Vec::with_capacity(header.total_file_len as usize);
        bytes.extend_from_slice(&hdr_buf);
        bytes.extend_from_slice(&dir_buf);
        file.take(remaining.min(max_rem).saturating_add(1))
            .read_to_end(&mut bytes)?;
        if (bytes.len() as u64) != header.total_file_len {
            return Err(PrepCacheError::Corrupt(format!(
                "file size changed or truncated during read: got {}, expected {}",
                bytes.len(),
                header.total_file_len
            )));
        }
        Self::from_backing(
            PrepBacking::Owned(AlignedOwned::from_bytes(&bytes)),
            expected_fp,
            full_checksum,
            Some(path.to_path_buf()),
        )
    }

    /// Load `code_prep.bin` via read-only `mmap` (for `64–256 GiB` ICC high-RAM caches).
    ///
    /// # Safety
    /// Following the `memmap2` soundness contract, the caller MUST guarantee that the backing file
    /// at `path` is immutable (never modified or truncated in place by this or any other process)
    /// for the entire lifetime of the returned `PrepCache`.
    pub unsafe fn load_mmap_with_verify(
        path: &Path,
        expected_fp: &CodeFingerprint,
        full_checksum: bool,
    ) -> Result<Self, PrepCacheError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < PREP_HEADER_BYTES as u64 {
            return Err(PrepCacheError::Corrupt(format!(
                "file length {file_len} < header size {PREP_HEADER_BYTES}"
            )));
        }
        if file_len > (isize::MAX as u64) {
            return Err(PrepCacheError::Corrupt(
                "file length exceeds isize::MAX".into(),
            ));
        }
        let len_usize = usize::try_from(file_len)
            .map_err(|_| PrepCacheError::Corrupt("file exceeds addressable usize".into()))?;
        #[cfg(unix)]
        let backing = PrepBacking::Mmap(unix_mmap::MmapRegion::map_readonly(&file, len_usize)?);
        #[cfg(not(unix))]
        let backing = {
            let mut f = file;
            let mut bytes = Vec::with_capacity(len_usize);
            f.read_to_end(&mut bytes)?;
            PrepBacking::Owned(AlignedOwned::from_bytes(&bytes))
        };
        let verify_all = full_checksum || file_len <= PREP_FAST_ATTACH_BYTES;
        Self::from_backing(backing, expected_fp, verify_all, Some(path.to_path_buf()))
    }

    fn validate_entries(
        header: &PrepHeader,
        entries: &[SectionEntry],
        dir_end: u64,
    ) -> Result<(), PrepCacheError> {
        if header.profile == PrepProfile::CompactOsg
            && header.total_file_len > PREP_OSG_COMPACT_MAX_BYTES
        {
            return Err(PrepCacheError::Corrupt(format!(
                "CompactOsg cache exceeds 500 MiB cap ({} > {PREP_OSG_COMPACT_MAX_BYTES})",
                header.total_file_len
            )));
        }
        let mut prev_end = dir_end;
        for (idx, e) in entries.iter().enumerate() {
            let ver_ok = e.version == 1 || (e.kind == SectionKind::DualCokerBank && e.version == 2);
            if !ver_ok {
                return Err(PrepCacheError::UnsupportedVersion(e.version));
            }
            if entries[..idx].iter().any(|prev| prev.kind == e.kind) {
                return Err(PrepCacheError::Corrupt(format!(
                    "duplicate section kind {:?}",
                    e.kind
                )));
            }
            if (e.offset as usize) % PREP_ALIGN != 0 {
                return Err(PrepCacheError::Corrupt(format!(
                    "section {:?} offset {} not {PREP_ALIGN}-byte aligned",
                    e.kind, e.offset
                )));
            }
            if e.offset < prev_end {
                return Err(PrepCacheError::Corrupt(format!(
                    "section {:?} overlaps previous region ({} < {prev_end})",
                    e.kind, e.offset
                )));
            }
            let end = e
                .offset
                .checked_add(e.byte_len)
                .ok_or_else(|| PrepCacheError::Corrupt("section end overflow".into()))?;
            if end > header.total_file_len {
                return Err(PrepCacheError::Corrupt(format!(
                    "section {:?} extends past EOF ({end} > {})",
                    e.kind, header.total_file_len
                )));
            }
            prev_end = end;
            match e.kind {
                SectionKind::DualCokerBank => {
                    if e.byte_len != e.elem_count.saturating_mul(8) {
                        return Err(PrepCacheError::Corrupt(
                            "DualCokerBank byte_len != elem_count * 8".into(),
                        ));
                    }
                    if e.version == 2
                        && header.profile == PrepProfile::CompactOsg
                        && e.byte_len > PREP_OSG_MAX_BOX_DUAL512_BYTES
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg DualCokerBank v2 exceeds 16 MiB cap".into(),
                        ));
                    }
                }
                SectionKind::AutCosetOrbits => {
                    if e.byte_len != e.elem_count.saturating_mul(4) {
                        return Err(PrepCacheError::Corrupt(
                            "AutCosetOrbits byte_len != elem_count * 4".into(),
                        ));
                    }
                }
                SectionKind::MitmTailTable => {
                    if e.elem_count > 0 && !e.elem_count.is_power_of_two() {
                        return Err(PrepCacheError::Corrupt(
                            "MitmTailTable elem_count must be 0 or power of two".into(),
                        ));
                    }
                    if e.byte_len != e.elem_count.saturating_mul(16) {
                        return Err(PrepCacheError::Corrupt(
                            "MitmTailTable byte_len != elem_count * 16".into(),
                        ));
                    }
                    if header.profile == PrepProfile::CompactOsg
                        && e.byte_len > PREP_OSG_MAX_MITM_BYTES
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg MitmTailTable exceeds 32 MiB cap".into(),
                        ));
                    }
                }
                SectionKind::TraceRowPivotProfile => {
                    let sum = e.meta[0].checked_add(e.meta[1]).ok_or_else(|| {
                        PrepCacheError::Corrupt("TraceRowPivotProfile meta overflow".into())
                    })?;
                    if sum != e.elem_count || e.byte_len != sum.saturating_mul(16) {
                        return Err(PrepCacheError::Corrupt(
                            "TraceRowPivotProfile elem_count/byte_len mismatch".into(),
                        ));
                    }
                }
                SectionKind::MetadataJson => {}
                SectionKind::QuotientMitmSector => {
                    if header.profile == PrepProfile::CompactOsg
                        && e.byte_len > PREP_OSG_MAX_QMITM_BYTES
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg QuotientMitmSector exceeds 80 MiB cap".into(),
                        ));
                    }
                }
                SectionKind::GraphTJoinCatalog => {
                    if header.profile == PrepProfile::CompactOsg
                        && e.byte_len > w35_bounds_graph_tjoin::COMPACT_BYTES as u64
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg GraphTJoinCatalog exceeds 14.1 MiB cap".into(),
                        ));
                    }
                }
                SectionKind::LocalTileCatalog => {
                    if header.profile == PrepProfile::CompactOsg
                        && e.byte_len > PREP_OSG_MAX_LOCAL_TILE_BYTES
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg LocalTileCatalog exceeds 16 MiB cap".into(),
                        ));
                    }
                }
                SectionKind::OrbitParityBank => {
                    if e.byte_len != e.elem_count.saturating_mul(8) {
                        return Err(PrepCacheError::Corrupt(
                            "OrbitParityBank byte_len != elem_count * 8".into(),
                        ));
                    }
                    if header.profile == PrepProfile::CompactOsg
                        && e.byte_len > PREP_OSG_MAX_ORBIT_PARITY_BYTES
                    {
                        return Err(PrepCacheError::Corrupt(
                            "CompactOsg OrbitParityBank exceeds 64 KiB cap".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn from_backing(
        backing: PrepBacking,
        expected_fp: &CodeFingerprint,
        full_checksum: bool,
        source_path: Option<PathBuf>,
    ) -> Result<Self, PrepCacheError> {
        let bytes = backing.as_bytes();
        let header = PrepHeader::decode(bytes)?;
        if header.code_fingerprint != *expected_fp {
            return Err(PrepCacheError::FingerprintMismatch {
                expected: *expected_fp,
                found: header.code_fingerprint,
            });
        }
        if header.total_file_len != bytes.len() as u64 {
            return Err(PrepCacheError::Corrupt(format!(
                "header total_file_len {} != actual bytes {}",
                header.total_file_len,
                bytes.len()
            )));
        }
        let dir_start = header.dir_offset as usize;
        let dir_len = (header.section_count as usize)
            .checked_mul(PREP_SECTION_ENTRY_BYTES)
            .ok_or_else(|| PrepCacheError::Corrupt("directory length overflow".into()))?;
        let dir_end = dir_start
            .checked_add(dir_len)
            .ok_or_else(|| PrepCacheError::Corrupt("directory overflow".into()))?;
        if dir_end > bytes.len() {
            return Err(PrepCacheError::Corrupt(
                "section directory extends past EOF".into(),
            ));
        }
        let calc_dir_cksum = Sha256::digest_u64(&bytes[dir_start..dir_end]);
        if calc_dir_cksum != header.dir_checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "directory",
                expected: header.dir_checksum,
                found: calc_dir_cksum,
            });
        }

        let mut entries = Vec::with_capacity(header.section_count as usize);
        for i in 0..(header.section_count as usize) {
            let off = dir_start + i * PREP_SECTION_ENTRY_BYTES;
            entries.push(SectionEntry::decode(
                &bytes[off..off + PREP_SECTION_ENTRY_BYTES],
            )?);
        }
        Self::validate_entries(&header, &entries, dir_end as u64)?;
        let must_verify_all = full_checksum || header.profile == PrepProfile::CompactOsg;
        for e in &entries {
            if must_verify_all || e.kind == SectionKind::MetadataJson {
                let start = e.offset as usize;
                let end = start + e.byte_len as usize;
                let calc = Sha256::digest_u64(&bytes[start..end]);
                if calc != e.checksum {
                    return Err(PrepCacheError::ChecksumMismatch {
                        context: "section",
                        expected: e.checksum,
                        found: calc,
                    });
                }
            }
        }

        Ok(Self {
            backing,
            header,
            entries,
            source_path,
        })
    }

    pub fn build_in_memory(
        code: &CsrCode,
        opts: &PrepBuildOptions,
    ) -> Result<Self, PrepCacheError> {
        Self::populate_writer(code, opts)?.finish_in_memory()
    }

    pub fn build_and_save(
        code: &CsrCode,
        opts: &PrepBuildOptions,
        path: &Path,
    ) -> Result<Self, PrepCacheError> {
        Self::populate_writer(code, opts)?.finish_atomic(path)
    }

    /// Wave-5 turnkey `code_prep.bin` builder: populates all applicable Wave-1..4 sections
    /// (`AutCosetOrbits`, `GraphTJoinCatalog`, `LocalTileCatalog`, and `QuotientMitmSector`
    /// respecting `CompactOsg` vs `IccHighRam` caps) and publishes atomically to `path`.
    pub fn build_w35_and_save(
        code: &CsrCode,
        css_side: u8,
        opts: &PrepBuildOptions,
        path: &Path,
    ) -> Result<Self, PrepCacheError> {
        Self::populate_w35_writer(code, css_side, opts)?.finish_atomic(path)
    }

    /// Wave-12B (`#290`/`#291`/`#292`): Stream-publish `code_prep.bin` atomically to `path` WITHOUT
    /// the 500 MiB owned-RAM reload cap (unblocks `IccHighRam` `> 500 MiB` `w <= 4` MITM archives!),
    /// returning `PrepHeader` so `--prep-only` can log `sections`/`fingerprint` without reloading.
    pub fn build_w35_and_save_to_disk(
        code: &CsrCode,
        css_side: u8,
        opts: &PrepBuildOptions,
        path: &Path,
    ) -> Result<PrepHeader, PrepCacheError> {
        Self::populate_w35_writer(code, css_side, opts)?.finish_atomic_to_disk(path)
    }

    /// In-memory Wave-5 turnkey `code_prep.bin` builder (ideal for tests & non-persisted Tier-1).
    pub fn build_w35_in_memory(
        code: &CsrCode,
        css_side: u8,
        opts: &PrepBuildOptions,
    ) -> Result<Self, PrepCacheError> {
        Self::populate_w35_writer(code, css_side, opts)?.finish_in_memory()
    }

    fn populate_w35_writer(
        code: &CsrCode,
        css_side: u8,
        opts: &PrepBuildOptions,
    ) -> Result<PrepCacheWriter, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!(
                "invalid css_side {css_side} (must be 0 or 1)"
            )));
        }

        // Build Wave-3/7 Quotient-MITM FIRST so its authenticated `artifact_digest` is recorded
        // in `MetadataJson` (covered by `dir_checksum` + `MetadataJson` SHA-256!).
        let mut qmitm_built: Option<(u64, [u64; 2], Vec<u8>, String)> = None;
        if !code.generators.is_empty() && code.generators.len() <= 2 && code.n <= 4096 {
            if let Ok(action) = w35_bounds_qmitm::from_csr(code) {
                if action.group_order() >= 2 {
                    let c3 = w35_bounds_qmitm::burnside_support_orbit_cap(&action, 3)
                        .unwrap_or(u64::MAX);
                    let c4 = w35_bounds_qmitm::burnside_support_orbit_cap(&action, 4)
                        .unwrap_or(u64::MAX);
                    let compact_exact3_ok = c3 <= 4_000_000
                        && w35_bounds_qmitm::plan_compact_exact3_pow2(c3)
                            .is_ok_and(|(_, tot)| tot <= PREP_OSG_MAX_QMITM_BYTES);
                    let q_profile = match opts.profile {
                        PrepProfile::CompactOsg => {
                            if compact_exact3_ok {
                                w35_bounds_qmitm::Profile::CompactExact3
                            } else {
                                w35_bounds_qmitm::Profile::CompactOsg
                            }
                        }
                        PrepProfile::IccHighRam => {
                            let icc_cap = opts
                                .ram_budget_bytes
                                .min(28 * 1024 * 1024 * 1024);
                            if opts.enable_mitm_tail
                                && w35_bounds_qmitm::plan_icc_section_pow2(c3, c4)
                                    .is_ok_and(|(_, tot)| tot <= icc_cap)
                            {
                                w35_bounds_qmitm::Profile::IccHighRam
                            } else if compact_exact3_ok {
                                w35_bounds_qmitm::Profile::CompactExact3
                            } else {
                                w35_bounds_qmitm::Profile::CompactOsg
                            }
                        }
                    };
                    if c3 <= 4_000_000 {
                        let sec_res = w35_bounds_qmitm::QuotientMitmBuilder::new(
                            &action,
                            css_side,
                            q_profile,
                            w35_bounds_qmitm::KeyScheme::FieldPhase,
                            0x5733_3551_4d49_544d,
                        )
                        .build()
                        .or_else(|_| {
                            if q_profile != w35_bounds_qmitm::Profile::CompactOsg {
                                w35_bounds_qmitm::QuotientMitmBuilder::new(
                                    &action,
                                    css_side,
                                    w35_bounds_qmitm::Profile::CompactOsg,
                                    w35_bounds_qmitm::KeyScheme::FieldPhase,
                                    0x5733_3551_4d49_544d,
                                )
                                .build()
                            } else {
                                Err("compact osg qmitm build failed")
                            }
                        });
                        if let Ok(sec) = sec_res {
                            if let Ok(sec_bytes) = sec.to_bytes() {
                                let fits = opts.profile != PrepProfile::CompactOsg
                                    || (sec_bytes.len() as u64) <= PREP_OSG_MAX_QMITM_BYTES;
                                if fits {
                                    let dig = CodeFingerprint(sec.header().artifact_digest).to_hex();
                                    qmitm_built = Some((
                                        sec.header().bloom_blocks,
                                        [sec.header().rows3, sec.header().rows4],
                                        sec_bytes,
                                        dig,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        let q_dig_ref = qmitm_built.as_ref().map(|x| x.3.as_str());
        let mut w = Self::populate_writer_with_qmitm_digest(code, opts, q_dig_ref)?;

        // 1. Wave-4 Graph-TJoin (`GTJ1`): pure Dependency / Boundary catalog bound to `css_side`.
        if code.n <= 65536 && code.m <= 65536 {
            if let Ok(cat) = w35_bounds_graph_tjoin::from_csr_for_sector(code, css_side) {
                if !cat.shapes().is_empty() {
                    let mut gtj_bytes = Vec::new();
                    if w35_bounds_graph_tjoin::encode_graph_section(&cat, &mut gtj_bytes).is_ok() {
                        let fits = opts.profile != PrepProfile::CompactOsg
                            || gtj_bytes.len() <= w35_bounds_graph_tjoin::COMPACT_BYTES;
                        if fits {
                            w.add_section_bytes(
                                SectionKind::GraphTJoinCatalog,
                                1,
                                0,
                                u32::from(css_side),
                                cat.shapes().len() as u64,
                                [cat.bundles().len() as u64, cat.action_count() as u64],
                                gtj_bytes,
                            )?;
                        }
                    }
                }
            }
        }

        // 2. Wave-4 Local-Tile (`W35TILE`): 8 KiB scalar catalog bounded to <= 16 MiB on CompactOsg (`#75`).
        if code.n <= 65536 && code.m <= 65536 {
            if let Ok(mut mat) = w35_bounds_local_tile::from_csr(code) {
                mat.sector = css_side;
                let policy = if code.max_row <= 6 {
                    w35_bounds_local_tile::Policy::BbRadiusTwo
                } else {
                    w35_bounds_local_tile::Policy::Small { neighbors: 2 }
                };
                let cat_res = w35_bounds_local_tile::Catalog::build(&mat, policy, false, &[])
                    .or_else(|_| {
                        w35_bounds_local_tile::Catalog::build(
                            &mat,
                            w35_bounds_local_tile::Policy::Small { neighbors: 2 },
                            false,
                            &[],
                        )
                    });
                if let Ok(cat) = cat_res {
                    if !cat.tiles.is_empty() {
                        if let Ok(tile_bytes) =
                            w35_bounds_local_tile::encode_tile_section(&mat, &cat)
                        {
                            let fits = opts.profile != PrepProfile::CompactOsg
                                || (tile_bytes.len() as u64) <= PREP_OSG_MAX_LOCAL_TILE_BYTES;
                            if fits {
                                w.add_section_bytes(
                                    SectionKind::LocalTileCatalog,
                                    1,
                                    0,
                                    u32::from(css_side),
                                    cat.tiles.len() as u64,
                                    [cat.shapes.len() as u64, 0],
                                    tile_bytes,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        // 3. Emit Wave-3/7 Quotient-MITM section (`QEDT3MIT`) if built.
        if let Some((bloom_blocks, aux, sec_bytes, _)) = qmitm_built {
            w.add_section_bytes(
                SectionKind::QuotientMitmSector,
                1,
                0,
                u32::from(css_side),
                bloom_blocks,
                aux,
                sec_bytes,
            )?;
        }

        // 4. Emit Wave-12C multi-sector `OrbitParityBank` (`W35ORB01`, `< 6 KiB`, `#298`) if applicable.
        if !code.generators.is_empty() && code.n <= 65536 && code.stab_basis.rank() > 0 {
            let cs_cat = w35_bounds_cleanstrip::CleanStripCatalog::discover_and_certify(
                code, css_side,
            );
            let orb_params = if opts.tier == PrepTier::Tier2 || opts.profile == PrepProfile::IccHighRam {
                w35_bounds_orbit_parity::MineOrbitParams::offline_deep()
            } else {
                w35_bounds_orbit_parity::MineOrbitParams::online_fast()
            };
            if let Some(bundle) = w35_bounds_orbit_parity::mine_orbit_parity_bundle(
                code,
                css_side,
                cs_cat.as_ref(),
                orb_params,
            ) {
                if let Ok(enc_len) = bundle.encode_padded_8().map(|b| b.len() as u64) {
                    let fits = opts.profile != PrepProfile::CompactOsg
                        || enc_len <= PREP_OSG_MAX_ORBIT_PARITY_BYTES;
                    if fits {
                        let _ = w.add_orbit_parity_bank(&bundle);
                    }
                }
            }
        }

        Ok(w)
    }

    /// Extract `qmitm_artifact_digest` recorded in `MetadataJson` (ASCII byte-safe, zero UTF-8 slicing).
    pub fn qmitm_artifact_digest(&self) -> Option<[u8; 32]> {
        let meta = self.metadata_json()?.as_bytes();
        let key = b"\"qmitm_artifact_digest\":\"";
        let pos = meta.windows(key.len()).position(|w| w == key)?;
        let hex = meta.get(pos + key.len()..pos + key.len() + 64)?;
        if !hex.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (hex[2 * i] as char).to_digit(16)? as u8;
            let lo = (hex[2 * i + 1] as char).to_digit(16)? as u8;
            out[i] = (hi << 4) | lo;
        }
        Some(out)
    }

    /// Decode `QuotientMitmSector` directly from a **locally trusted** `code_prep.bin`
    /// (e.g. built in the same job via `--prep-only`), verifying `MetadataJson` SHA-256,
    /// `PrepHeader::dir_checksum`, section SHA-256, `matrix_action_digest`, and Burnside
    /// `profile.layout(action)`. For untrusted external caches, callers MUST pin an out-of-band
    /// digest via `decode_qmitm_sector(action, css_side, trusted_artifact_digest)`.
    pub fn decode_qmitm_sector_from_trusted_cache<'a>(
        &self,
        action: &'a w35_bounds_qmitm::VerifiedQuotientAction,
        css_side: u8,
    ) -> Result<Option<w35_bounds_qmitm::QuotientSector<'a>>, PrepCacheError> {
        let Some(meta_entry) = self.section_entry(SectionKind::MetadataJson) else {
            return Ok(None);
        };
        let meta_bytes = self.section_bytes(SectionKind::MetadataJson).unwrap();
        let calc_meta = Sha256::digest_u64(meta_bytes);
        if calc_meta != meta_entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "metadata_json",
                expected: meta_entry.checksum,
                found: calc_meta,
            });
        }
        let Some(digest) = self.qmitm_artifact_digest() else {
            return Ok(None);
        };
        self.decode_qmitm_sector(action, css_side, &digest)
    }

    /// Zero-trust decode of the Wave-3 `QuotientMitmSector` section (`QEDT3MIT`) against `action`
    /// and a caller-supplied `trusted_artifact_digest` (`#75`: NEVER self-copied from `bytes[96..128]`!).
    /// Independently derives & verifies `matrix_action_digest(action, css_side, scheme)` AND `entry.aux_u32 == css_side`.
    pub fn decode_qmitm_sector<'a>(
        &self,
        action: &'a w35_bounds_qmitm::VerifiedQuotientAction,
        css_side: u8,
        trusted_artifact_digest: &[u8; 32],
    ) -> Result<Option<w35_bounds_qmitm::QuotientSector<'a>>, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!("invalid css_side {css_side}")));
        }
        let Some(entry) = self.section_entry(SectionKind::QuotientMitmSector) else {
            return Ok(None);
        };
        if entry.aux_u32 != u32::from(css_side) {
            return Err(PrepCacheError::Corrupt(format!(
                "qmitm css_side mismatch: expected {css_side}, section has {}",
                entry.aux_u32
            )));
        }
        let bytes = self.section_bytes(SectionKind::QuotientMitmSector).unwrap();
        let calc = Sha256::digest_u64(bytes);
        if calc != entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "qmitm_sector",
                expected: entry.checksum,
                found: calc,
            });
        }
        if bytes.len() < 128 {
            return Err(PrepCacheError::Corrupt("qmitm section < 128 bytes".into()));
        }
        let scheme_raw = u32::from_le_bytes(bytes[56..60].try_into().unwrap());
        let scheme = match scheme_raw {
            1 => w35_bounds_qmitm::KeyScheme::LexAnchor,
            2 => w35_bounds_qmitm::KeyScheme::FieldPhase,
            other => {
                return Err(PrepCacheError::Corrupt(format!(
                    "unknown qmitm key scheme {other}"
                )))
            }
        };
        let expected_mat_digest =
            w35_bounds_qmitm::matrix_action_digest(action, css_side, scheme).map_err(|e| {
                PrepCacheError::Corrupt(format!("qmitm matrix_action_digest failed: {e}"))
            })?;
        if bytes[64..96] != expected_mat_digest {
            return Err(PrepCacheError::Corrupt(
                "qmitm matrix_action_digest does not match trusted VerifiedQuotientAction".into(),
            ));
        }
        let sec = w35_bounds_qmitm::QuotientSector::from_bytes(
            action,
            css_side,
            trusted_artifact_digest,
            bytes,
        )
        .map_err(|e| PrepCacheError::Corrupt(format!("qmitm decode failed: {e}")))?;
        Ok(Some(sec))
    }

    /// Zero-trust decode of the Wave-4 `GraphTJoinCatalog` section (`GTJ1`) against `code` and caller `css_side` (`#75`).
    pub fn decode_graph_tjoin(
        &self,
        code: &CsrCode,
        css_side: u8,
    ) -> Result<Option<w35_bounds_graph_tjoin::GraphCatalog>, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!("invalid css_side {css_side}")));
        }
        let Some(entry) = self.section_entry(SectionKind::GraphTJoinCatalog) else {
            return Ok(None);
        };
        if entry.aux_u32 != u32::from(css_side) {
            return Err(PrepCacheError::Corrupt(format!(
                "graph_tjoin css_side mismatch: expected {css_side}, section has {}",
                entry.aux_u32
            )));
        }
        let bytes = self.section_bytes(SectionKind::GraphTJoinCatalog).unwrap();
        let calc = Sha256::digest_u64(bytes);
        if calc != entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "graph_tjoin",
                expected: entry.checksum,
                found: calc,
            });
        }
        let rows: Vec<Vec<u32>> = (0..code.m).map(|r| code.hr(r).to_vec()).collect();
        let sector = w35_bounds_graph_tjoin::OrderedSector {
            sector: css_side,
            n_cols: code.n,
            rows: &rows,
            source_rows: &[],
            source_columns: &[],
            column_blocks: &[],
        };
        let prof = match self.header.profile {
            PrepProfile::CompactOsg => w35_bounds_graph_tjoin::PrepProfile::CompactOsg,
            PrepProfile::IccHighRam => w35_bounds_graph_tjoin::PrepProfile::IccHighRam,
        };
        let cat = w35_bounds_graph_tjoin::decode_graph_section(bytes, sector, prof)
            .map_err(|e| PrepCacheError::Corrupt(format!("graph_tjoin decode failed: {e:?}")))?;
        Ok(Some(cat))
    }

    /// Zero-trust decode of the Wave-4 `LocalTileCatalog` section (`W35TILE`) against `code` and caller `css_side` (`#75`).
    pub fn decode_local_tile(
        &self,
        code: &CsrCode,
        css_side: u8,
    ) -> Result<Option<(w35_bounds_local_tile::Matrix, w35_bounds_local_tile::Catalog)>, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!("invalid css_side {css_side}")));
        }
        let Some(entry) = self.section_entry(SectionKind::LocalTileCatalog) else {
            return Ok(None);
        };
        if entry.aux_u32 != u32::from(css_side) {
            return Err(PrepCacheError::Corrupt(format!(
                "local_tile css_side mismatch: expected {css_side}, section has {}",
                entry.aux_u32
            )));
        }
        let bytes = self.section_bytes(SectionKind::LocalTileCatalog).unwrap();
        let calc = Sha256::digest_u64(bytes);
        if calc != entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "local_tile",
                expected: entry.checksum,
                found: calc,
            });
        }
        let mut mat = w35_bounds_local_tile::from_csr(code)
            .map_err(|e| PrepCacheError::Corrupt(format!("local_tile matrix failed: {e}")))?;
        mat.sector = css_side;
        let cat = w35_bounds_local_tile::decode_tile_section(&mat, bytes)
            .map_err(|e| PrepCacheError::Corrupt(format!("local_tile decode failed: {e}")))?;
        Ok(Some((mat, cat)))
    }

    fn populate_writer(
        code: &CsrCode,
        opts: &PrepBuildOptions,
    ) -> Result<PrepCacheWriter, PrepCacheError> {
        Self::populate_writer_with_qmitm_digest(code, opts, None)
    }

    fn populate_writer_with_qmitm_digest(
        code: &CsrCode,
        opts: &PrepBuildOptions,
        qmitm_artifact_digest_hex: Option<&str>,
    ) -> Result<PrepCacheWriter, PrepCacheError> {
        let mut w = PrepCacheWriter::new_with_profile(code, opts.tier, opts.profile)?;
        let fp = CodeFingerprint::from_csr(code);
        let has_aut = opts.enable_aut_coset && !code.site_orbit_rep.is_empty();
        let has_mitm = qmitm_artifact_digest_hex.is_some();
        let qmitm_extra = match qmitm_artifact_digest_hex {
            Some(hex) => format!(",\"qmitm_artifact_digest\":\"{hex}\""),
            None => String::new(),
        };
        let meta_json = format!(
            "{{\"format_version\":{},\"tier\":{},\"profile\":{},\"label\":{:?},\"n\":{},\"m\":{},\"g\":{},\"anchor_site\":{},\"fingerprint\":\"{}\",\"ram_budget_bytes\":{},\"max_prep_secs\":{},\"has_dual_coker\":false,\"has_aut_coset\":{},\"has_mitm_tail\":{}{}}}",
            PREP_FORMAT_VERSION,
            opts.tier as u8,
            opts.profile as u8,
            code.label,
            code.n,
            code.m,
            code.g,
            code.anchor_site,
            fp.to_hex(),
            opts.ram_budget_bytes,
            opts.max_prep_secs,
            has_aut,
            has_mitm,
            qmitm_extra,
        );
        w.add_section_bytes(
            SectionKind::MetadataJson,
            1,
            0,
            0,
            1,
            [0, 0],
            meta_json.into_bytes(),
        )?;

        if opts.enable_aut_coset && !code.site_orbit_rep.is_empty() {
            let n = code.n;
            let num_gens = code.generators.len();
            let mut flat_u32 = Vec::with_capacity(n + num_gens * n);
            for &rep in &code.site_orbit_rep {
                flat_u32.push(rep as u32);
            }
            for g in &code.generators {
                if g.len() == n {
                    for &img in g {
                        flat_u32.push(img as u32);
                    }
                }
            }
            let stored_gens = (flat_u32.len().saturating_sub(n)) / n.max(1);
            w.add_pod_section(
                SectionKind::AutCosetOrbits,
                1,
                0,
                n as u32,
                [1, stored_gens as u64],
                &flat_u32,
            )?;
        }

        Ok(w)
    }

    #[inline]
    pub fn header(&self) -> &PrepHeader {
        &self.header
    }

    #[inline]
    pub fn fingerprint(&self) -> CodeFingerprint {
        self.header.code_fingerprint
    }

    #[inline]
    pub fn tier(&self) -> PrepTier {
        self.header.tier
    }

    #[inline]
    pub fn profile(&self) -> PrepProfile {
        self.header.profile
    }

    /// True iff this cache satisfies OSG backfill compact limits (`<= 500 MiB`, no MITM tail table).
    #[inline]
    pub fn is_osg_compact(&self) -> bool {
        self.header.total_file_len <= PREP_OSG_COMPACT_MAX_BYTES
            && self.section_entry(SectionKind::MitmTailTable).is_none()
    }

    #[inline]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    #[inline]
    pub fn sections(&self) -> &[SectionEntry] {
        &self.entries
    }

    pub fn section_entry(&self, kind: SectionKind) -> Option<SectionEntry> {
        self.entries.iter().copied().find(|e| e.kind == kind)
    }

    pub fn section_bytes(&self, kind: SectionKind) -> Option<&[u8]> {
        let e = self.section_entry(kind)?;
        let start = e.offset as usize;
        let end = start + e.byte_len as usize;
        Some(&self.backing.as_bytes()[start..end])
    }

    pub fn metadata_json(&self) -> Option<&str> {
        let b = self.section_bytes(SectionKind::MetadataJson)?;
        std::str::from_utf8(b).ok()
    }

    pub fn dual_coker_bank(&self) -> Result<Option<DualCokerBankView<'_>>, PrepCacheError> {
        let Some(entry) = self.section_entry(SectionKind::DualCokerBank) else {
            return Ok(None);
        };
        // `#281` Guard #5: strict separation — NEVER cross-decode `v2` (`W35BD512`) as legacy `v1`!
        if entry.version != 1 {
            return Ok(None);
        }
        let bytes = self.section_bytes(SectionKind::DualCokerBank).unwrap();
        let words = cast_aligned_slice::<u64>(bytes)?;
        Ok(Some(DualCokerBankView {
            num_shells: entry.meta[0] as u32,
            lanes_per_shell: entry.meta[1] as u32,
            n_words: entry.aux_u32,
            words,
            entry,
        }))
    }

    /// Zero-trust decode of Wave-12B `DualCokerBank` `version = 2` (`W35BD512`, `#281` Guard #5).
    /// Returns `Ok(None)` if no `DualCokerBank` section exists OR if it is legacy `version == 1`.
    pub fn decode_box_dual512(
        &self,
        code: &CsrCode,
        css_side: u8,
    ) -> Result<Option<w35_bounds_box_dual512::BoxDual512Bank>, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!("invalid css_side {css_side}")));
        }
        let Some(entry) = self.section_entry(SectionKind::DualCokerBank) else {
            return Ok(None);
        };
        if entry.version != 2 {
            return Ok(None);
        }
        if entry.flags != u32::from(css_side) {
            return Err(PrepCacheError::Corrupt(format!(
                "DualCokerBank v2 css_side mismatch: expected {css_side}, section flags={}",
                entry.flags
            )));
        }
        let bytes = self.section_bytes(SectionKind::DualCokerBank).unwrap();
        let calc = Sha256::digest_u64(bytes);
        if calc != entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "box_dual512",
                expected: entry.checksum,
                found: calc,
            });
        }
        let bank = w35_bounds_box_dual512::BoxDual512Bank::decode_and_certify(bytes, code, css_side)
            .map_err(|e| PrepCacheError::Corrupt(format!("W35BD512 certify failed: {e}")))?;
        Ok(Some(bank))
    }

    /// Atomically write a standalone/updated `code_prep.bin` carrying `DualCokerBank` v2 (`W35BD512`)
    /// (used by `--prep-only --mine-box-dual512`).
    pub fn write_with_box_dual512(
        path: &Path,
        code: &CsrCode,
        opts: &PrepBuildOptions,
        wire: &w35_bounds_box_dual512::Bd512WireBank,
    ) -> Result<PrepHeader, PrepCacheError> {
        let mut w = Self::populate_writer(code, opts)?;
        w.add_box_dual512(wire)?;
        w.finish_atomic_to_disk(path)
    }

    /// Return verified raw `W35ORB01` bundle bytes on matching `css_side` (verifying section checksum).
    pub fn orbit_parity_raw_bytes(&self, css_side: u8) -> Result<Option<Vec<u8>>, PrepCacheError> {
        if css_side > 1 {
            return Err(PrepCacheError::Corrupt(format!("invalid css_side {css_side}")));
        }
        let Some(entry) = self.section_entry(SectionKind::OrbitParityBank) else {
            return Ok(None);
        };
        if entry.flags != u32::from(css_side) {
            return Err(PrepCacheError::Corrupt(format!(
                "OrbitParityBank css_side mismatch: expected {css_side}, section flags={}",
                entry.flags
            )));
        }
        let bytes = self.section_bytes(SectionKind::OrbitParityBank).unwrap();
        let calc = Sha256::digest_u64(bytes);
        if calc != entry.checksum {
            return Err(PrepCacheError::ChecksumMismatch {
                context: "orbit_parity",
                expected: entry.checksum,
                found: calc,
            });
        }
        Ok(Some(bytes.to_vec()))
    }

    /// Zero-trust decode & certify Wave-12C `OrbitParityBank` (`W35ORB01`) for `cleanstrip_sector`.
    pub fn decode_orbit_parity_bank(
        &self,
        code: &CsrCode,
        css_side: u8,
        cleanstrip_sector: u8,
        cat: Option<&w35_bounds_cleanstrip::CleanStripCatalog>,
    ) -> Result<Option<w35_bounds_orbit_parity::OrbitParityBank>, PrepCacheError> {
        let Some(raw) = self.orbit_parity_raw_bytes(css_side)? else {
            return Ok(None);
        };
        w35_bounds_orbit_parity::OrbitParityBank::decode_and_certify_for_sector(
            &raw,
            code,
            css_side,
            cleanstrip_sector,
            cat,
        )
        .map_err(|e| PrepCacheError::Corrupt(format!("W35ORB01 certify failed: {e}")))
    }

    pub fn aut_coset(&self) -> Result<Option<AutCosetView<'_>>, PrepCacheError> {
        let Some(entry) = self.section_entry(SectionKind::AutCosetOrbits) else {
            return Ok(None);
        };
        let bytes = self.section_bytes(SectionKind::AutCosetOrbits).unwrap();
        let table_u32 = cast_aligned_slice::<u32>(bytes)?;
        Ok(Some(AutCosetView {
            max_ply: entry.meta[0] as u32,
            num_generators: entry.meta[1] as u32,
            n: entry.aux_u32,
            table_u32,
            entry,
        }))
    }

    pub fn mitm_tail(&self) -> Result<Option<MitmTailView<'_>>, PrepCacheError> {
        let Some(entry) = self.section_entry(SectionKind::MitmTailTable) else {
            return Ok(None);
        };
        let bytes = self.section_bytes(SectionKind::MitmTailTable).unwrap();
        let slots = cast_aligned_slice::<MitmTailSlot>(bytes)?;
        Ok(Some(MitmTailView {
            max_tail_wt: entry.meta[0] as u32,
            hash_bits: entry.meta[1] as u32,
            max_probe_len: entry.aux_u32,
            slots,
            entry,
        }))
    }

    pub fn trace_row_pivot_profile(&self) -> Result<Option<TraceRowPivotView<'_>>, PrepCacheError> {
        let Some(entry) = self.section_entry(SectionKind::TraceRowPivotProfile) else {
            return Ok(None);
        };
        let bytes = self.section_bytes(SectionKind::TraceRowPivotProfile).unwrap();
        let n_coker = usize::try_from(entry.meta[0])
            .map_err(|_| PrepCacheError::Corrupt("coker trace count overflow".into()))?;
        let n_pivot = usize::try_from(entry.meta[1])
            .map_err(|_| PrepCacheError::Corrupt("pivot trace count overflow".into()))?;
        let b0 = n_coker
            .checked_mul(std::mem::size_of::<CokerRowTrace>())
            .ok_or_else(|| PrepCacheError::Corrupt("coker trace byte overflow".into()))?;
        let b1 = n_pivot
            .checked_mul(std::mem::size_of::<PivotWeightTrace>())
            .ok_or_else(|| PrepCacheError::Corrupt("pivot trace byte overflow".into()))?;
        if b0.checked_add(b1) != Some(bytes.len()) {
            return Err(PrepCacheError::Corrupt(format!(
                "TraceRowPivotProfile size mismatch: expected {}, got {}",
                b0.saturating_add(b1),
                bytes.len()
            )));
        }
        let coker_rows = cast_aligned_slice::<CokerRowTrace>(&bytes[..b0])?;
        let pivot_weights = cast_aligned_slice::<PivotWeightTrace>(&bytes[b0..])?;
        Ok(Some(TraceRowPivotView {
            source_cutoff: entry.aux_u32,
            coker_rows,
            pivot_weights,
            entry,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn sample_csr(flip_bit: bool, with_gen: bool) -> CsrCode {
        let mut c0 = vec![0, 1, 2, 3];
        if flip_bit {
            c0.push(4);
        }
        let gens = if with_gen {
            vec![vec![1, 0, 3, 2, 5, 4, 7, 6]]
        } else {
            Vec::new()
        };
        let prob = SectorProblem {
            label: "prep_cache_test".to_string(),
            sector: Sector::Z,
            n: 8,
            checks: vec![
                BitVec::from_support(8, &c0).unwrap(),
                BitVec::from_support(8, &[4, 5, 6, 7]).unwrap(),
            ],
            stabilizers: vec![BitVec::from_support(8, &[0, 1, 4, 5]).unwrap()],
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: gens,
        };
        CsrCode::from_sector_problem(&prob).unwrap()
    }

    #[test]
    fn sha256_fips_180_4_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            CodeFingerprint(h_empty.finalize()).to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            CodeFingerprint(h_abc.finalize()).to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn fingerprint_distinguishes_check_and_symmetry_changes() {
        let c1 = sample_csr(false, true);
        let c2 = sample_csr(true, true);
        let c3 = sample_csr(false, false);
        assert_eq!(CodeFingerprint::from_csr(&c1), CodeFingerprint::from_csr(&c1));
        assert_ne!(CodeFingerprint::from_csr(&c1), CodeFingerprint::from_csr(&c2));
        assert_ne!(CodeFingerprint::from_csr(&c1), CodeFingerprint::from_csr(&c3));
    }

    #[test]
    fn prep_cache_send_sync_directory_checksum_and_atomic_mmap_roundtrip() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PrepCache>();

        let code = sample_csr(false, true);
        let fp = CodeFingerprint::from_csr(&code);
        let mut w = PrepCacheWriter::new_with_profile(&code, PrepTier::Tier2, PrepProfile::IccHighRam)
            .unwrap();
        let coker_words = vec![0xdead_beef_cafe_babe_u64; 16];
        w.add_pod_section(
            SectionKind::DualCokerBank,
            1,
            0,
            1,
            [2, 512],
            &coker_words,
        )
        .unwrap();
        let mut slots = vec![MitmTailSlot::default(); 16];
        let key = 0x1234_5678_9abc_def5_u64;
        slots[(key as usize) & 15] = MitmTailSlot {
            syn_key: key,
            tag_and_wt: (0x00ab_cdef << 8) | 3,
            witness_packed: 42,
        };
        // Collision-complete linear-probe iterator test (2 colliding entries with same key & tag24).
        let idx0 = (key as usize) & 15;
        slots[(idx0 + 1) & 15] = MitmTailSlot {
            syn_key: key,
            tag_and_wt: (0x00ab_cdef << 8) | 3,
            witness_packed: 99,
        };
        w.add_pod_section(SectionKind::MitmTailTable, 1, 0, 16, [3, 4], &slots)
            .unwrap();
        let coker_trace = [
            CokerRowTrace {
                row_id: 7,
                eval_count: 100,
                prune_hits: 10,
                score_q16: 6553,
            },
            CokerRowTrace {
                row_id: 3,
                eval_count: 100,
                prune_hits: 55,
                score_q16: 36044,
            },
        ];
        let pivot_trace = [PivotWeightTrace {
            entity_id: 2,
            branch_count: 40,
            subtree_nodes_scaled: 12,
            priority_q16: 90000,
        }];
        w.add_trace_row_pivot_profile(41, &coker_trace, &pivot_trace)
            .unwrap();

        let dir = std::env::temp_dir().join(format!("qedist_prep_test_{}", std::process::id()));
        let path = dir.join("code_prep.bin");
        let _ = fs::remove_file(&path);
        let loaded = w.finish_atomic(&path).unwrap();
        assert_eq!(loaded.tier(), PrepTier::Tier2);
        assert_eq!(loaded.profile(), PrepProfile::IccHighRam);
        assert!(!loaded.is_osg_compact()); // has MITM section
        assert_eq!(loaded.fingerprint(), fp);

        let coker = loaded.dual_coker_bank().unwrap().unwrap();
        assert_eq!(coker.num_shells, 2);
        assert_eq!(coker.lanes_per_shell, 512);
        assert_eq!(coker.n_words, 1);
        assert_eq!(coker.words.len(), 16);
        assert_eq!(coker.words[0], 0xdead_beef_cafe_babe_u64);
        assert_eq!((coker.words.as_ptr() as usize) % PREP_ALIGN, 0);

        let mitm = loaded.mitm_tail().unwrap().unwrap();
        assert_eq!(mitm.max_tail_wt, 3);
        assert_eq!(mitm.max_probe_len, 16);
        let hits: Vec<u32> = mitm
            .probe_candidates(key, 0x00ab_cdef)
            .map(|s| s.witness_packed)
            .collect();
        assert_eq!(hits, vec![42, 99]);
        let hit = mitm.lookup_candidate(key, 0x00ab_cdef).expect("mitm hit");
        assert_eq!(hit.weight(), 3);
        assert_eq!(hit.witness_packed, 42);
        assert!(mitm.lookup_candidate(key, 0x0011_2233).is_none());

        let tr = loaded.trace_row_pivot_profile().unwrap().unwrap();
        assert_eq!(tr.source_cutoff, 41);
        assert_eq!(tr.top_k_coker_rows(1), vec![3]);
        assert_eq!(tr.top_k_coker_rows(5), vec![3, 7]);
        assert_eq!(tr.pivot_weights.len(), 1);
        assert_eq!(tr.pivot_weights[0].entity_id, 2);

        // Owned-snapshot load path (default safe) + unsafe mmap path (ICC high-RAM).
        let owned = PrepCache::load(&path, &fp).unwrap();
        assert_eq!(owned.fingerprint(), fp);
        let mapped = unsafe { PrepCache::load_mmap_with_verify(&path, &fp, true) }.unwrap();
        assert_eq!(mapped.fingerprint(), fp);

        // Reject non-power-of-two MITM table in writer.
        let mut w_bad = PrepCacheWriter::new(&code, PrepTier::Tier1).unwrap();
        assert!(w_bad
            .add_pod_section(
                SectionKind::MitmTailTable,
                1,
                0,
                16,
                [2, 4],
                &vec![MitmTailSlot::default(); 12],
            )
            .is_err());

        // Fingerprint mismatch rejection.
        let other_fp = CodeFingerprint::from_csr(&sample_csr(true, true));
        assert!(matches!(
            PrepCache::load(&path, &other_fp),
            Err(PrepCacheError::FingerprintMismatch { .. })
        ));

        // Directory tampering detection (even with full_checksum = false on mmap!).
        let mut raw_dir = fs::read(&path).unwrap();
        raw_dir[PREP_HEADER_BYTES + 12] ^= 0x01; // flip aux_u32 inside directory
        let bad_dir = dir.join("code_prep_baddir.bin");
        fs::write(&bad_dir, &raw_dir).unwrap();
        assert!(matches!(
            unsafe { PrepCache::load_mmap_with_verify(&bad_dir, &fp, false) },
            Err(PrepCacheError::ChecksumMismatch {
                context: "directory",
                ..
            })
        ));

        // Section payload corruption detection.
        let mut raw = fs::read(&path).unwrap();
        let mitm_off = loaded
            .section_entry(SectionKind::MitmTailTable)
            .unwrap()
            .offset as usize;
        raw[mitm_off] ^= 0xff;
        let bad_path = dir.join("code_prep_corrupt.bin");
        fs::write(&bad_path, &raw).unwrap();
        assert!(matches!(
            PrepCache::load_owned(&bad_path, &fp, true),
            Err(PrepCacheError::ChecksumMismatch {
                context: "section",
                ..
            })
        ));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bad_dir);
        let _ = fs::remove_file(&bad_path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn build_osg_compact_profile_roundtrip() {
        let code = sample_csr(false, true);
        let opts = PrepBuildOptions::compact_osg(PrepTier::Tier1);
        let cache = PrepCache::build_in_memory(&code, &opts).unwrap();
        assert_eq!(cache.tier(), PrepTier::Tier1);
        assert_eq!(cache.profile(), PrepProfile::CompactOsg);
        assert!(cache.is_osg_compact());
        assert!(cache.metadata_json().unwrap().contains("prep_cache_test"));
        let aut = cache.aut_coset().unwrap().unwrap();
        assert_eq!(aut.n, 8);
        assert_eq!(aut.num_generators, 1);
    }

    #[test]
    fn load_owned_rejects_bad_header_or_truncated_payload_before_copy() {
        let code = sample_csr(false, true);
        let fp = CodeFingerprint::from_csr(&code);
        let dir = std::env::temp_dir().join(format!("qedist_prep_hdr_test_{}", std::process::id()));
        let path = dir.join("trunc_prep.bin");
        let w = PrepCacheWriter::new(&code, PrepTier::Tier1).unwrap();
        let _ = w.finish_atomic(&path).unwrap();

        // Append 1 trailing byte -> bounded `.take(remaining + 1)` MUST detect size mismatch!
        let mut grown = fs::read(&path).unwrap();
        grown.push(0xaa);
        let grown_path = dir.join("grown_prep.bin");
        fs::write(&grown_path, &grown).unwrap();
        assert!(matches!(
            PrepCache::load_owned(&grown_path, &fp, true),
            Err(PrepCacheError::Corrupt(_))
        ));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&grown_path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn build_w35_end_to_end_roundtrip_all_wave4_sections() {
        // Cyclic 4-qubit ring with shift generator [1,2,3,0]: exercises QMITM + GraphTJoin + LocalTile!
        let prob = SectorProblem {
            label: "w35_e2e_prep_ring4".to_string(),
            sector: Sector::Z,
            n: 4,
            checks: vec![
                BitVec::from_support(4, &[0, 1]).unwrap(),
                BitVec::from_support(4, &[1, 2]).unwrap(),
                BitVec::from_support(4, &[2, 3]).unwrap(),
                BitVec::from_support(4, &[0, 3]).unwrap(),
            ],
            stabilizers: Vec::new(),
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![vec![1, 2, 3, 0]],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let fp = CodeFingerprint::from_csr(&code);
        let dir = std::env::temp_dir().join(format!("qedist_w35_e2e_{}", std::process::id()));
        let path = dir.join("code_prep_w35.bin");

        let opts = PrepBuildOptions::compact_osg(PrepTier::Tier1);
        let built = PrepCache::build_w35_and_save(&code, 0, &opts, &path).unwrap();
        assert!(built.is_osg_compact());

        let loaded = PrepCache::load_owned(&path, &fp, true).unwrap();
        let gtj = loaded.decode_graph_tjoin(&code, 0).unwrap().unwrap();
        assert!(!gtj.shapes().is_empty());
        // Wrong css_side MUST be rejected (#75)!
        assert!(loaded.decode_graph_tjoin(&code, 1).is_err());
        let (_mat, tile_cat) = loaded.decode_local_tile(&code, 0).unwrap().unwrap();
        assert!(!tile_cat.tiles.is_empty());
        assert!(loaded.decode_local_tile(&code, 1).is_err());
        let action = w35_bounds_qmitm::from_csr(&code).unwrap();
        let expected_sec = w35_bounds_qmitm::QuotientMitmBuilder::new(
            &action,
            0,
            w35_bounds_qmitm::Profile::CompactExact3,
            w35_bounds_qmitm::KeyScheme::FieldPhase,
            0x5733_3551_4d49_544d,
        )
        .build()
        .unwrap();
        let qsec = loaded
            .decode_qmitm_sector(&action, 0, &expected_sec.header().artifact_digest)
            .unwrap()
            .unwrap();
        assert!(qsec.belongs_to(&action));
        // Wrong artifact digest pin MUST be rejected (#75)!
        assert!(loaded.decode_qmitm_sector(&action, 0, &[0u8; 32]).is_err());

        // Wave-8 (#127/#130): verify CompactOsg accepts QuotientMitmSector > 10.5 MiB up to 80 MiB!
        let mut w_big = PrepCacheWriter::new_with_profile(
            &code,
            PrepTier::Tier1,
            PrepProfile::CompactOsg,
        )
        .unwrap();
        w_big
            .add_section_bytes(
                SectionKind::QuotientMitmSector,
                1,
                0,
                0,
                1,
                [1, 0],
                vec![0u8; 12 * 1024 * 1024],
            )
            .unwrap();
        assert!(w_big.finish_in_memory().is_ok());

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn test_w12b_prep_cache_dual_coker_v2_roundtrip_and_v1_separation() {
        let code = sample_csr(false, false);
        let wire = w35_bounds_box_dual512::Bd512WireBank {
            css_side: 0,
            q_scale: w35_bounds_box_dual512::BD512_DEFAULT_Q,
            n: code.n as u32,
            m: code.m as u32,
            g: code.g as u32,
            cuts: vec![w35_bounds_box_dual512::Bd512CutWitness::RawCheck { row: 0 }],
            lanes: vec![w35_bounds_box_dual512::Bd512LaneWitness {
                terms: vec![(0, 120)],
            }],
        };

        let mut w_v2 = PrepCacheWriter::new_with_profile(&code, PrepTier::Tier1, PrepProfile::CompactOsg).unwrap();
        w_v2.add_box_dual512(&wire).unwrap();
        let loaded_v2 = w_v2.finish_in_memory().unwrap();
        // `#281` Guard #5: v2 MUST NOT cross-decode as legacy v1, MUST decode on css_side=0, MUST reject css_side=1!
        assert!(loaded_v2.dual_coker_bank().unwrap().is_none());
        let bd = loaded_v2.decode_box_dual512(&code, 0).unwrap().unwrap();
        assert_eq!(bd.num_lanes, 1);
        assert_eq!(bd.q_scale, 120);
        assert!(loaded_v2.decode_box_dual512(&code, 1).is_err());

        // Legacy v1 MUST NOT cross-decode as v2!
        let mut w_v1 = PrepCacheWriter::new_with_profile(&code, PrepTier::Tier1, PrepProfile::CompactOsg).unwrap();
        w_v1.add_pod_section(
            SectionKind::DualCokerBank,
            1,
            0,
            1,
            [1, 1],
            &[0u64, 1u64],
        )
        .unwrap();
        let loaded_v1 = w_v1.finish_in_memory().unwrap();
        assert!(loaded_v1.dual_coker_bank().unwrap().is_some());
        assert!(loaded_v1.decode_box_dual512(&code, 0).unwrap().is_none());
    }

    #[test]
    fn test_w12c_prep_cache_orbit_parity_bank_roundtrip() {
        // Build `L = 3` toric code (`n = 18`, `k = 2`, 2 translation generators).
        let l = 3usize;
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| (x % l) * l + (y % l);
        let v_edge = |x: usize, y: usize| l * l + (x % l) * l + (y % l);
        let mut hx = Vec::new();
        let mut hz = Vec::new();
        for x in 0..l {
            for y in 0..l {
                let xm = (x + l - 1) % l;
                let ym = (y + l - 1) % l;
                let mut sb = BitVec::zeros(n);
                for q in [h_edge(x, y), h_edge(xm, y), v_edge(x, y), v_edge(x, ym)] {
                    sb.set(q);
                }
                hx.push(sb);
                let mut pb = BitVec::zeros(n);
                for q in [
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ] {
                    pb.set(q);
                }
                hz.push(pb);
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for x in 0..l {
            for y in 0..l {
                gx[h_edge(x, y)] = h_edge(x + 1, y);
                gx[v_edge(x, y)] = v_edge(x + 1, y);
                gy[h_edge(x, y)] = h_edge(x, y + 1);
                gy[v_edge(x, y)] = v_edge(x, y + 1);
            }
        }
        let prob = SectorProblem {
            label: "toric3_prep".into(),
            sector: Sector::Z,
            n,
            checks: hx,
            stabilizers: hz,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: vec![gx, gy],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();
        let bundle = w35_bounds_orbit_parity::mine_orbit_parity_bundle(
            &code,
            0,
            None,
            w35_bounds_orbit_parity::MineOrbitParams::unit_test(),
        )
        .expect("toric3 orbit-parity bundle must build");

        let mut w =
            PrepCacheWriter::new_with_profile(&code, PrepTier::Tier1, PrepProfile::CompactOsg)
                .unwrap();
        w.add_orbit_parity_bank(&bundle).unwrap();
        let loaded = w.finish_in_memory().unwrap();
        let bank = loaded
            .decode_orbit_parity_bank(&code, 0, w35_bounds_cleanstrip::CLEANSTRIP_SECTOR_OFF, None)
            .unwrap()
            .expect("must decode OrbitParityBank for sector OFF");
        assert_eq!(bank.d_sec, 2);
        // On pure-translation toric-3, Theorem `ORB-TIER-COVER` uses `q = [1, 1]` -> `K = 2` exact buckets covering all 3 classes!
        assert_eq!(bank.buckets.len(), 2);
        // Wrong css_side MUST fail!
        assert!(loaded
            .decode_orbit_parity_bank(&code, 1, w35_bounds_cleanstrip::CLEANSTRIP_SECTOR_OFF, None)
            .is_err());
    }
}
