#![forbid(unsafe_code)]

//! Wave-12C (`NEON-W12-ORBIT-PARITY`, `W35ORB01`): `< 0.2–1.5 us` `G`-Equivariant Multi-Tier
//! Orbit-Parity Dual Bound (`turnkey_w12c_orbit_parity_and_sech_fast.md` `#298`, `#295` Guards #1–#4).
//!
//! - **Post-`S2` Zero-Trust Certification:** Independently verifies `H_Z * u_i == 0` against the
//!   full unreduced `code.stab_basis.rows()` (NEVER `S2`-truncated `code.gr`!) AND `u_i in Z_S + L_S`
//!   for EVERY expanded orbit member `u_i in O_t` (`SecV`: `row(H_X) + L_V`, zero `L_H` leakage;
//!   `SecH`: `row(H_X) + L_V + L_H`).
//! - **Theorem `ORB-TIER-COVER`:** Exact multi-tier residual-quotient cover certifying `dim(V_T) == d_S`
//!   (100% cover of all `2^{d_S} - 1` nonzero homology classes in `< 1 ms`), with `S_b^+ ⊔ S_b^- = O_t`
//!   exact on every bucket (`Popcnt1A` + `Popcnt1B` + `D2Slack` + intersection `rc_banned`).
//! - **Hard Invariants:** `#![forbid(unsafe_code)]`, zero external deps, zero runtime floats,
//!   zero `HashMap`/`RandomState`, zero steady-state heap allocations, zero `S2`/`anchor`/`domain_f`
//!   coupling, strict tail-bit masking (`#295` #2), `bank_identity` scratch reset (`#295` #1).

use std::collections::VecDeque;

use qedist_core::algebra::{BitVec, F2Basis};

use crate::csr::CsrCode;
use crate::prep_cache::{sha256_bytes, w35_bounds_cleanstrip as cleanstrip, CodeFingerprint};

/// Magic bytes identifying a `W35ORB01` multi-sector orbit-parity witness bundle.
pub const ORB_MAGIC: [u8; 8] = *b"W35ORB01";
/// Wire format version for `W35ORB01`.
pub const ORB_WIRE_VERSION: u16 = 1;
/// CompactOsg size cap for `SectionKind::OrbitParityBank` (`64 KiB`; typical `< 6 KiB`).
pub const ORB_OSG_MAX_BYTES: u64 = 64 * 1024;
/// Maximum number of tiers per sector (`1..=4`).
pub const ORB_MAX_TIERS: usize = 4;
/// Maximum orbit size per tier (`2048` vectors = `32` `u64` words).
pub const ORB_MAX_ORBIT_SIZE: usize = 2048;
/// Word count for the maximum orbit bitboard (`2048 / 64 = 32`).
pub const ORB_MAX_WORDS: usize = 32;
/// Maximum total exact buckets per sector across all tiers.
pub const ORB_MAX_BUCKETS: usize = 512;
/// Maximum homology dimension `d_S` supported by `u64` coordinate packing.
pub const ORB_MAX_DIM: usize = 64;
/// Maximum residual-quotient dimension per tier (`2^8 - 1 = 255` buckets).
pub const ORB_MAX_TIER_Q: usize = 8;
/// Maximum number of generators addressable by `gen_mask: u32`.
pub const ORB_MAX_GENS: usize = 32;
/// Honest Go-gate numerator for cyclic `d_S > 8` LP codes (`min_b (sb_cnt[b] / mb[b]) >= 8.0`).
pub const ORB_LP_GO_GATE_MIN_RATIO: i64 = 8;

/// Map `CleanStripSector` (`0..=4`) strictly to `W35ORB01` `sector_id` (`#295` Guard #4):
/// - `OFF (0) -> Some(0)`
/// - `V (1) -> Some(1)`
/// - `H (2) | H_THIN (3) | H_REM (4) -> Some(2)` (both `HThin` & `HRem` are strict subsets of `SecH`!)
/// - Any unknown sector -> `None` (NEVER alias to `0` or `1`!).
#[inline]
pub const fn map_cleanstrip_sector_to_orb_sector(cleanstrip_sector: u8) -> Option<u8> {
    match cleanstrip_sector {
        cleanstrip::CLEANSTRIP_SECTOR_OFF => Some(0),
        cleanstrip::CLEANSTRIP_SECTOR_V => Some(1),
        cleanstrip::CLEANSTRIP_SECTOR_H
        | cleanstrip::CLEANSTRIP_SECTOR_H_THIN
        | cleanstrip::CLEANSTRIP_SECTOR_H_REM => Some(2),
        _ => None,
    }
}

#[inline(always)]
const fn tail_mask(word_idx: usize, bit_len: usize) -> u64 {
    let rem = bit_len.saturating_sub(word_idx << 6);
    if rem >= 64 {
        !0u64
    } else if rem == 0 {
        0u64
    } else {
        (1u64 << rem) - 1
    }
}

#[inline(always)]
fn popcnt_and(a: &[u64], b: &[u64]) -> i64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x & y).count_ones();
    }
    i64::from(s)
}

#[inline(always)]
fn popcnt_xor(a: &[u64], b: &[u64]) -> i64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x ^ y).count_ones();
    }
    i64::from(s)
}

#[inline(always)]
fn dot_f2_words(a: &[u64], b: &[u64]) -> u32 {
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc ^= x & y;
    }
    acc.count_ones() & 1
}

// ---------------------------------------------------------------------------
// Wire Format (`W35ORB01`, Multi-Sector Witness-Only Bundle, `< 6 KiB`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrbSectorRecord {
    pub sector_id: u8,
    pub d_sec: u8,
    pub gen_mask: u32,
    pub seeds: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrbWireBundle {
    pub css_side: u8,
    pub n: u32,
    pub m: u32,
    pub stab_rank: u32,
    pub sectors: Vec<OrbSectorRecord>,
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "W35ORB01 cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "W35ORB01 truncated: need {len} bytes at {}, len={}",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn verify_strictly_ascending_u32(slice: &[u32], limit: usize, name: &str) -> Result<(), String> {
    let mut prev: Option<u32> = None;
    for &v in slice {
        if (v as usize) >= limit {
            return Err(format!("{name} entry {v} out of range >= {limit}"));
        }
        if let Some(p) = prev {
            if v <= p {
                return Err(format!("{name} not strictly ascending ({v} <= {p})"));
            }
        }
        prev = Some(v);
    }
    Ok(())
}

impl OrbWireBundle {
    /// Encode `OrbWireBundle` into canonical little-endian `W35ORB01` bytes, zero-padded to an
    /// 8-byte multiple with exact `payload_len` recorded in the header (`§3.1`).
    pub fn encode_padded_8(&self) -> Result<Vec<u8>, String> {
        if self.css_side > 1 {
            return Err(format!("W35ORB01 invalid css_side {}", self.css_side));
        }
        if self.n == 0 || self.m == 0 || self.stab_rank == 0 {
            return Err("W35ORB01 invalid zero dims/stab_rank".into());
        }
        if self.sectors.is_empty() || self.sectors.len() > 3 {
            return Err(format!(
                "W35ORB01 num_sectors {} must be in 1..=3",
                self.sectors.len()
            ));
        }
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(&ORB_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes()); // payload_len backpatched below
        out.extend_from_slice(&ORB_WIRE_VERSION.to_le_bytes());
        out.push(self.css_side);
        out.push(self.sectors.len() as u8);
        out.extend_from_slice(&self.n.to_le_bytes());
        out.extend_from_slice(&self.m.to_le_bytes());
        out.extend_from_slice(&self.stab_rank.to_le_bytes());

        let mut prev_sec: Option<u8> = None;
        for sec in &self.sectors {
            if sec.sector_id > 2 {
                return Err(format!("W35ORB01 invalid sector_id {}", sec.sector_id));
            }
            if let Some(p) = prev_sec {
                if sec.sector_id <= p {
                    return Err(format!(
                        "W35ORB01 sector_id not strictly ascending ({} <= {p})",
                        sec.sector_id
                    ));
                }
            }
            prev_sec = Some(sec.sector_id);
            if sec.d_sec == 0 || usize::from(sec.d_sec) > ORB_MAX_DIM {
                return Err(format!("W35ORB01 invalid d_sec {}", sec.d_sec));
            }
            if sec.seeds.is_empty() || sec.seeds.len() > ORB_MAX_TIERS {
                return Err(format!(
                    "W35ORB01 invalid num_tiers {} (must be 1..={ORB_MAX_TIERS})",
                    sec.seeds.len()
                ));
            }
            if sec.gen_mask == 0 {
                return Err("W35ORB01 gen_mask must be non-zero".into());
            }
            out.push(sec.sector_id);
            out.push(sec.d_sec);
            out.push(sec.seeds.len() as u8);
            out.push(0u8); // reserved
            out.extend_from_slice(&sec.gen_mask.to_le_bytes());
            for (ti, seed) in sec.seeds.iter().enumerate() {
                if seed.is_empty() || seed.len() > self.n as usize {
                    return Err(format!(
                        "W35ORB01 sector {} tier {ti} invalid seed len {}",
                        sec.sector_id,
                        seed.len()
                    ));
                }
                let slen = u16::try_from(seed.len())
                    .map_err(|_| "W35ORB01 seed_len exceeds u16::MAX".to_string())?;
                verify_strictly_ascending_u32(seed, self.n as usize, "W35ORB01.seed")?;
                out.extend_from_slice(&slen.to_le_bytes());
                for &q in seed {
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }

        let payload_len = u32::try_from(out.len())
            .map_err(|_| "W35ORB01 payload exceeds u32::MAX".to_string())?;
        out[8..12].copy_from_slice(&payload_len.to_le_bytes());
        while (out.len() & 7) != 0 {
            out.push(0u8);
        }
        Ok(out)
    }

    /// Decode and validate the entire wire bundle framing (`payload_len`, `0x00` pad bytes,
    /// ascending `sector_id`, exact EOF across ALL records).
    pub fn decode_checked(bytes: &[u8]) -> Result<Self, String> {
        const HDR_LEN: usize = 28;
        if bytes.len() < HDR_LEN {
            return Err("W35ORB01 payload too short for header".into());
        }
        let mut rd = WireReader::new(bytes);
        if rd.read_bytes(8)? != ORB_MAGIC {
            return Err("W35ORB01 bad magic".into());
        }
        let payload_len = rd.read_u32()? as usize;
        if payload_len < HDR_LEN || payload_len > bytes.len() {
            return Err(format!(
                "W35ORB01 invalid payload_len {payload_len} vs total {}",
                bytes.len()
            ));
        }
        let pad_len = bytes.len() - payload_len;
        if pad_len > 7 {
            return Err(format!("W35ORB01 trailing pad_len {pad_len} > 7"));
        }
        if bytes[payload_len..].iter().any(|&b| b != 0) {
            return Err("W35ORB01 non-zero trailing alignment pad byte".into());
        }

        let mut rd = WireReader::new(&bytes[..payload_len]);
        let _ = rd.read_bytes(12)?; // magic + payload_len
        let ver = rd.read_u16()?;
        if ver != ORB_WIRE_VERSION {
            return Err(format!("W35ORB01 unsupported version {ver}"));
        }
        let css_side = rd.read_u8()?;
        if css_side > 1 {
            return Err(format!("W35ORB01 invalid css_side {css_side}"));
        }
        let num_sectors = rd.read_u8()? as usize;
        if num_sectors == 0 || num_sectors > 3 {
            return Err(format!("W35ORB01 invalid num_sectors {num_sectors}"));
        }
        let n = rd.read_u32()?;
        let m = rd.read_u32()?;
        let stab_rank = rd.read_u32()?;
        if n == 0 || m == 0 || stab_rank == 0 {
            return Err("W35ORB01 zero dims or stab_rank".into());
        }

        let mut sectors = Vec::with_capacity(num_sectors);
        let mut prev_sec: Option<u8> = None;
        for _ in 0..num_sectors {
            let sector_id = rd.read_u8()?;
            if sector_id > 2 {
                return Err(format!("W35ORB01 invalid sector_id {sector_id}"));
            }
            if let Some(p) = prev_sec {
                if sector_id <= p {
                    return Err(format!(
                        "W35ORB01 sector_id not strictly ascending ({sector_id} <= {p})"
                    ));
                }
            }
            prev_sec = Some(sector_id);
            let d_sec = rd.read_u8()?;
            if d_sec == 0 || usize::from(d_sec) > ORB_MAX_DIM {
                return Err(format!("W35ORB01 invalid d_sec {d_sec}"));
            }
            let num_tiers = rd.read_u8()? as usize;
            if num_tiers == 0 || num_tiers > ORB_MAX_TIERS {
                return Err(format!("W35ORB01 invalid num_tiers {num_tiers}"));
            }
            let reserved = rd.read_u8()?;
            if reserved != 0 {
                return Err(format!("W35ORB01 non-zero reserved byte {reserved}"));
            }
            let gen_mask = rd.read_u32()?;
            if gen_mask == 0 {
                return Err("W35ORB01 gen_mask == 0".into());
            }
            let mut seeds = Vec::with_capacity(num_tiers);
            for _ in 0..num_tiers {
                let slen = rd.read_u16()? as usize;
                if slen == 0 || slen > n as usize {
                    return Err(format!("W35ORB01 invalid seed_len {slen}"));
                }
                let mut seed = Vec::with_capacity(slen);
                for _ in 0..slen {
                    seed.push(rd.read_u32()?);
                }
                verify_strictly_ascending_u32(&seed, n as usize, "W35ORB01.seed")?;
                seeds.push(seed);
            }
            sectors.push(OrbSectorRecord {
                sector_id,
                d_sec,
                gen_mask,
                seeds,
            });
        }
        if rd.pos != payload_len {
            return Err(format!(
                "W35ORB01 trailing unparsed bytes: cursor {} != payload_len {payload_len}",
                rd.pos
            ));
        }
        Ok(Self {
            css_side,
            n,
            m,
            stab_rank,
            sectors,
        })
    }
}

// ---------------------------------------------------------------------------
// Post-S2 Zero-Trust Exact Sector Subspaces `(Z_S, L_S)` & Alpha Extractor
// ---------------------------------------------------------------------------

struct SectorSubspaceBasis {
    n: usize,
    nw: usize,
    d_sec: usize,
    /// Original `L_S` basis vectors (`d_sec` rows, each `nw` words, tail bits `>= n` strictly `0`).
    l_rows: Vec<Vec<u64>>,
    /// Combined tagged echelon basis of `Z_S + L_S`: `(row_words, pivot_bit, alpha_tag_u64)`.
    /// Invariant: `row_k ≡ sum_j bit_j(alpha_tag_k) * l_rows[j] (mod Z_S)`.
    echelon_rows: Vec<Vec<u64>>,
    echelon_pivots: Vec<usize>,
    echelon_tags: Vec<u64>,
    /// Number of leading rows belonging strictly to `Z_S` (`echelon_tags[i] == 0` for `i < z_rank`).
    z_rank: usize,
}

impl SectorSubspaceBasis {
    fn words_from_sites(n: usize, sites: &[u32]) -> Result<Vec<u64>, String> {
        let nw = n.div_ceil(64);
        let mut w = vec![0u64; nw];
        for &q32 in sites {
            let q = q32 as usize;
            if q >= n {
                return Err(format!("site {q} >= n ({n})"));
            }
            w[q >> 6] ^= 1u64 << (q & 63);
        }
        Ok(w)
    }

    fn in_ker_hz(code: &CsrCode, words: &[u64]) -> bool {
        let nw = code.n.div_ceil(64);
        debug_assert!(words.len() >= nw);
        for row in code.stab_basis.rows() {
            let rw = row.words();
            if dot_f2_words(&rw[..nw], &words[..nw]) != 0 {
                return false;
            }
        }
        true
    }

    fn first_one(words: &[u64]) -> Option<usize> {
        for (wi, &w) in words.iter().enumerate() {
            if w != 0 {
                return Some((wi << 6) + (w.trailing_zeros() as usize));
            }
        }
        None
    }

    fn insert_basis_row(
        echelon_rows: &mut Vec<Vec<u64>>,
        echelon_pivots: &mut Vec<usize>,
        echelon_tags: &mut Vec<u64>,
        mut v: Vec<u64>,
        mut tag: u64,
    ) -> bool {
        let nw = v.len();
        for i in 0..echelon_rows.len() {
            let p = echelon_pivots[i];
            if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                let r = &echelon_rows[i];
                for j in 0..nw {
                    v[j] ^= r[j];
                }
                tag ^= echelon_tags[i];
            }
        }
        if let Some(p) = Self::first_one(&v) {
            echelon_rows.push(v);
            echelon_pivots.push(p);
            echelon_tags.push(tag);
            true
        } else {
            false
        }
    }

    /// Build exact `(Z_S, L_S)` directly from `code.hr`, unreduced `code.stab_basis.rows()`, and
    /// (for `SecV`/`SecH`) `cat.{v,h}.strips[0].rows`.
    fn build(
        code: &CsrCode,
        sector_id: u8,
        cat: Option<&cleanstrip::CleanStripCatalog>,
    ) -> Result<Self, String> {
        let n = code.n;
        let nw = n.div_ceil(64);
        if n == 0 || code.m == 0 {
            return Err("empty CsrCode".into());
        }
        if code.stab_basis.n() != n || code.stab_basis.rank() == 0 {
            return Err("invalid or empty code.stab_basis".into());
        }

        let mut echelon_rows: Vec<Vec<u64>> = Vec::with_capacity(code.m + 64);
        let mut echelon_pivots: Vec<usize> = Vec::with_capacity(code.m + 64);
        let mut echelon_tags: Vec<u64> = Vec::with_capacity(code.m + 64);

        // Insert `row(H_X)` into `Z_S` (also verify CSS orthogonality `H_Z * H_X^T == 0`).
        for r in 0..code.m {
            let rw = Self::words_from_sites(n, code.hr(r))?;
            if !Self::in_ker_hz(code, &rw) {
                return Err(format!("CSS violation: H_Z * H_X[row {r}] != 0"));
            }
            Self::insert_basis_row(
                &mut echelon_rows,
                &mut echelon_pivots,
                &mut echelon_tags,
                rw,
                0u64,
            );
        }

        let mut l_rows: Vec<Vec<u64>> = Vec::new();
        match sector_id {
            0 => {
                // `OFF`: `Z_S = row(H_X)`, `L_S = ker(H_Z) / row(H_X)`.
                let hx_rank = echelon_rows.len();
                let ker_dim = n.saturating_sub(code.stab_basis.rank());
                if ker_dim <= hx_rank {
                    return Err("OFF sector has zero logical dimension".into());
                }
                let expected_k = ker_dim - hx_rank;
                if expected_k > ORB_MAX_DIM {
                    return Err(format!(
                        "OFF sector d_S={expected_k} exceeds ORB_MAX_DIM ({ORB_MAX_DIM})"
                    ));
                }

                // Fast path: verify `code.dual_rows_dense` if populated with matching `expected_k`!
                let mut fast_ok = false;
                if code.dual_k == expected_k && code.dual_rows_dense.len() == expected_k * nw {
                    let mut tmp_rows = echelon_rows.clone();
                    let mut tmp_pivs = echelon_pivots.clone();
                    let mut tmp_tags = echelon_tags.clone();
                    let mut cand_l = Vec::with_capacity(expected_k);
                    let mut ok = true;
                    for j in 0..expected_k {
                        let mut v = code.dual_rows_dense[j * nw..(j + 1) * nw].to_vec();
                        v[nw - 1] &= tail_mask(nw - 1, n);
                        if !Self::in_ker_hz(code, &v) {
                            ok = false;
                            break;
                        }
                        if !Self::insert_basis_row(
                            &mut tmp_rows,
                            &mut tmp_pivs,
                            &mut tmp_tags,
                            v.clone(),
                            1u64 << j,
                        ) {
                            ok = false;
                            break;
                        }
                        cand_l.push(v);
                    }
                    if ok && cand_l.len() == expected_k {
                        echelon_rows = tmp_rows;
                        echelon_pivots = tmp_pivs;
                        echelon_tags = tmp_tags;
                        l_rows = cand_l;
                        fast_ok = true;
                    }
                }

                if !fast_ok {
                    // Exact fallback: compute `ker(H_Z)` directly from unreduced `code.stab_basis`.
                    let ker_basis = code.stab_basis.kernel_basis();
                    for kb in ker_basis {
                        let mut v = kb.words()[..nw].to_vec();
                        v[nw - 1] &= tail_mask(nw - 1, n);
                        if !Self::in_ker_hz(code, &v) {
                            return Err("internal ker(H_Z) verification failed".into());
                        }
                        let j = l_rows.len();
                        if j < ORB_MAX_DIM
                            && Self::insert_basis_row(
                                &mut echelon_rows,
                                &mut echelon_pivots,
                                &mut echelon_tags,
                                v.clone(),
                                1u64 << j,
                            )
                        {
                            l_rows.push(v);
                        }
                    }
                    if l_rows.len() != expected_k {
                        return Err(format!(
                            "OFF sector L_S rank {} != expected {expected_k}",
                            l_rows.len()
                        ));
                    }
                }
                let z_rank = hx_rank;
                return Ok(Self {
                    n,
                    nw,
                    d_sec: l_rows.len(),
                    l_rows,
                    echelon_rows,
                    echelon_pivots,
                    echelon_tags,
                    z_rank,
                });
            }
            1 => {
                // `SecV`: `Z_S = row(H_X)`, `L_S = span(cat.v.strips[0].rows)`.
                let cat = cat.ok_or_else(|| "SecV requires CleanStripCatalog".to_string())?;
                if cat.v.strips.is_empty() {
                    return Err("CleanStripCatalog has empty V strips".into());
                }
                let z_rank = echelon_rows.len();
                let v_list = &cat.v.strips[0].rows;
                let d_v = v_list.len();
                if d_v == 0 || d_v > ORB_MAX_DIM {
                    return Err(format!("SecV invalid d_V={d_v}"));
                }
                for j in 0..d_v {
                    let v = Self::words_from_sites(n, v_list.get(j))?;
                    if !Self::in_ker_hz(code, &v) {
                        return Err(format!("SecV L_V[{j}] not in ker(H_Z)"));
                    }
                    if !Self::insert_basis_row(
                        &mut echelon_rows,
                        &mut echelon_pivots,
                        &mut echelon_tags,
                        v.clone(),
                        1u64 << j,
                    ) {
                        return Err(format!("SecV L_V[{j}] dependent on Z_S + prev L_V"));
                    }
                    l_rows.push(v);
                }
                return Ok(Self {
                    n,
                    nw,
                    d_sec: d_v,
                    l_rows,
                    echelon_rows,
                    echelon_pivots,
                    echelon_tags,
                    z_rank,
                });
            }
            2 => {
                // `SecH` (`H`/`HThin`/`HRem`): `Z_S = row(H_X) + L_V`, `L_S = span(cat.h.strips[0].rows)`.
                let cat = cat.ok_or_else(|| "SecH requires CleanStripCatalog".to_string())?;
                if cat.v.strips.is_empty() || cat.h.strips.is_empty() {
                    return Err("CleanStripCatalog missing V or H strips".into());
                }
                let v_list = &cat.v.strips[0].rows;
                for j in 0..v_list.len() {
                    let v = Self::words_from_sites(n, v_list.get(j))?;
                    if !Self::in_ker_hz(code, &v) {
                        return Err(format!("SecH L_V[{j}] not in ker(H_Z)"));
                    }
                    Self::insert_basis_row(
                        &mut echelon_rows,
                        &mut echelon_pivots,
                        &mut echelon_tags,
                        v,
                        0u64,
                    );
                }
                let z_rank = echelon_rows.len();
                let h_list = &cat.h.strips[0].rows;
                let d_h = h_list.len();
                if d_h == 0 || d_h > ORB_MAX_DIM {
                    return Err(format!("SecH invalid d_H={d_h}"));
                }
                for j in 0..d_h {
                    let h = Self::words_from_sites(n, h_list.get(j))?;
                    if !Self::in_ker_hz(code, &h) {
                        return Err(format!("SecH L_H[{j}] not in ker(H_Z)"));
                    }
                    if !Self::insert_basis_row(
                        &mut echelon_rows,
                        &mut echelon_pivots,
                        &mut echelon_tags,
                        h.clone(),
                        1u64 << j,
                    ) {
                        return Err(format!("SecH L_H[{j}] dependent on Z_S + prev L_H"));
                    }
                    l_rows.push(h);
                }
                return Ok(Self {
                    n,
                    nw,
                    d_sec: d_h,
                    l_rows,
                    echelon_rows,
                    echelon_pivots,
                    echelon_tags,
                    z_rank,
                });
            }
            other => Err(format!("unsupported orb sector_id {other}")),
        }
    }

    /// Return `Some(alpha)` iff `words in Z_S + L_S`, where `alpha in 0..(1 << d_sec)` is the
    /// unique coordinate of `words` modulo `Z_S` in the `l_rows` basis. Returns `None` if NOT in `Z_S + L_S`.
    fn extract_alpha(&self, words: &[u64], buf: &mut [u64]) -> Option<u64> {
        debug_assert_eq!(words.len(), self.nw);
        debug_assert_eq!(buf.len(), self.nw);
        buf.copy_from_slice(words);
        buf[self.nw - 1] &= tail_mask(self.nw - 1, self.n);
        let mut tag = 0u64;
        for i in 0..self.echelon_rows.len() {
            let p = self.echelon_pivots[i];
            if ((buf[p >> 6] >> (p & 63)) & 1) != 0 {
                let r = &self.echelon_rows[i];
                for j in 0..self.nw {
                    buf[j] ^= r[j];
                }
                tag ^= self.echelon_tags[i];
            }
        }
        if buf.iter().any(|&w| w != 0) {
            None
        } else {
            Some(tag)
        }
    }

    /// Return `true` iff `words in Z_S`.
    fn in_z_s(&self, words: &[u64], buf: &mut [u64]) -> bool {
        buf.copy_from_slice(words);
        buf[self.nw - 1] &= tail_mask(self.nw - 1, self.n);
        for i in 0..self.z_rank {
            let p = self.echelon_pivots[i];
            if ((buf[p >> 6] >> (p & 63)) & 1) != 0 {
                let r = &self.echelon_rows[i];
                for j in 0..self.nw {
                    buf[j] ^= r[j];
                }
            }
        }
        buf.iter().all(|&w| w == 0)
    }

    /// Construct physical vector `sum_{j in alpha} L_S[j]` (exact representative with coordinate `alpha`).
    fn synthesize_from_alpha(&self, alpha: u64) -> Vec<u64> {
        let mut v = vec![0u64; self.nw];
        let mut a = alpha;
        while a != 0 {
            let j = a.trailing_zeros() as usize;
            a &= a - 1;
            if j < self.d_sec {
                for w in 0..self.nw {
                    v[w] ^= self.l_rows[j][w];
                }
            }
        }
        v
    }
}

fn validate_bijection(perm: &[usize], n: usize) -> bool {
    if perm.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for &img in perm {
        if img >= n || seen[img] {
            return false;
        }
        seen[img] = true;
    }
    true
}

fn apply_perm_words(perm: &[usize], src: &[u64], dst: &mut [u64], n: usize) {
    dst.fill(0);
    for (wi, &word0) in src.iter().enumerate() {
        let mut w = word0 & tail_mask(wi, n);
        let base = wi << 6;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            w &= w - 1;
            let img = perm[base + tz];
            dst[img >> 6] |= 1u64 << (img & 63);
        }
    }
}

fn words_to_sorted_sites(words: &[u64], n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for (wi, &word0) in words.iter().enumerate() {
        let mut w = word0 & tail_mask(wi, n);
        let base = wi << 6;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            w &= w - 1;
            out.push((base + tz) as u32);
        }
    }
    out
}

/// Deterministically BFS-expand `seed_words` under `gens` up to `ORB_MAX_ORBIT_SIZE`, returning
/// canonically sorted distinct vectors (each `nw` words, tail bits `>= n` strictly `0`).
fn expand_orbit_words(
    seed_words: Vec<u64>,
    gens: &[&[usize]],
    n: usize,
) -> Result<Vec<Vec<u64>>, String> {
    let nw = n.div_ceil(64);
    let mut seed = seed_words;
    seed[nw - 1] &= tail_mask(nw - 1, n);
    if seed.iter().all(|&w| w == 0) {
        return Err("zero seed vector in orbit expansion".into());
    }
    let mut orbit: Vec<Vec<u64>> = vec![seed.clone()];
    let mut queue: VecDeque<Vec<u64>> = VecDeque::new();
    queue.push_back(seed);
    let mut img = vec![0u64; nw];

    while let Some(cur) = queue.pop_front() {
        for &g in gens {
            apply_perm_words(g, &cur, &mut img, n);
            if orbit.binary_search(&img).is_err() {
                if orbit.len() >= ORB_MAX_ORBIT_SIZE {
                    return Err(format!(
                        "orbit size exceeds ORB_MAX_ORBIT_SIZE ({ORB_MAX_ORBIT_SIZE})"
                    ));
                }
                let pos = orbit.binary_search(&img).unwrap_err();
                let cloned = img.clone();
                orbit.insert(pos, cloned.clone());
                queue.push_back(cloned);
            }
        }
    }
    Ok(orbit)
}

// ---------------------------------------------------------------------------
// Certified Runtime Bank & Zero-Allocation Worker Scratch
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct OrbitTier {
    pub n_vecs: usize,
    pub words: usize,
    pub m_all: i64,
    /// Flat `[n * words]` table: bit `i` of site `q` is `1` iff `q in u_{t,i}` (bits `>= n_vecs` strictly `0`).
    pub site_masks: Vec<u64>,
}

impl OrbitTier {
    #[inline(always)]
    pub fn site_slice(&self, q: usize) -> &[u64] {
        let s = q * self.words;
        &self.site_masks[s..s + self.words]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OrbitBucket {
    pub tier: u8,
    pub words: u8,
    pub sb_off: u32,
    pub sb_cnt: i64,
    pub mb: i64,
}

#[derive(Clone, Debug)]
pub struct OrbitParityBank {
    /// Cryptographic identity digest (guards `OrbitParityScratch` against cross-sector/cross-code reuse, `#295` #1).
    pub identity_sha256: [u8; 32],
    pub n: usize,
    pub m: usize,
    pub css_side: u8,
    pub sector_id: u8,
    pub d_sec: u8,
    pub tiers: Vec<OrbitTier>,
    pub buckets: Vec<OrbitBucket>,
    /// Flat packed bucket masks (strictly tail-zeroed beyond `tier.n_vecs`, `#295` #2).
    pub sb_masks: Vec<u64>,
    /// Exact bottleneck bucket ratio `root_lb_num / root_lb_den = min_b (sb_cnt[b] / mb[b])`.
    pub root_lb_num: i64,
    pub root_lb_den: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrbitParityFastOutcome {
    /// All `K` buckets refuted in Phase 1 (`~150–400 ns`, skips `populate_snapshot` + `CleanStrip` + `S18`!).
    Pruned,
    /// At least 1 bucket survived; `can_run_phase2` is `true` iff `1 <= surviving <= 16 && min_gap_wt <= 4`.
    Survived {
        surviving: usize,
        can_run_phase2: bool,
    },
    /// Fail-open skip (disjointness violation or empty budget/words).
    Skip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrbitParityPhase2Outcome {
    /// An odd `H_X` check has `0` live sites (pure-`H_X` prune; caller bumps `prefix_dep_events` iff `live_deps_u8 != 0`).
    PrunedEmptyOddCheck,
    /// All surviving buckets refuted by `Popcnt1A/1B + D2Slack` (homology + prefix dependent!).
    PrunedByHom,
    /// Survived Phase 2; `rc_banned_len` global sites populated in `sc.rc_banned_glob` (only when `exact_wt_ok`).
    Survived { rc_banned_len: usize },
}

/// Worker-local zero-allocation scratch for Phase 1 & Phase 2 (`#295` Guards #1–#3).
#[derive(Clone, Debug)]
pub struct OrbitParityScratch {
    pub bank_identity: [u8; 32],
    pub saved_selected_words: Vec<u64>,
    pub par: [[u64; ORB_MAX_WORDS]; ORB_MAX_TIERS],
    pub surviving_buckets: Vec<u16>,
    pub last_min_gap_wt: i64,
    // Phase 2 scratch:
    odd_checks: Vec<(u16, u32)>,
    touched_live_sites: Vec<u32>,
    site_seen_epoch: Vec<u32>,
    site_epoch: u32,
    cov_act_1a: Vec<i64>,
    cov_act_1b: Vec<i64>,
    d2_add_1a: Vec<i64>,
    d2_add_1b: Vec<i64>,
    saved_d2_1a: [Vec<(u32, i64)>; 4],
    saved_d2_1b: [Vec<(u32, i64)>; 4],
    ban_intersect: Vec<u64>,
    pub rc_banned_glob: Vec<u32>,
}

impl Default for OrbitParityScratch {
    fn default() -> Self {
        Self {
            bank_identity: [0u8; 32],
            saved_selected_words: Vec::new(),
            par: [[0u64; ORB_MAX_WORDS]; ORB_MAX_TIERS],
            surviving_buckets: Vec::with_capacity(ORB_MAX_BUCKETS),
            last_min_gap_wt: i64::MAX,
            odd_checks: Vec::with_capacity(64),
            touched_live_sites: Vec::with_capacity(128),
            site_seen_epoch: Vec::new(),
            site_epoch: 0,
            cov_act_1a: Vec::new(),
            cov_act_1b: Vec::new(),
            d2_add_1a: Vec::new(),
            d2_add_1b: Vec::new(),
            saved_d2_1a: [
                Vec::with_capacity(64),
                Vec::with_capacity(64),
                Vec::with_capacity(64),
                Vec::with_capacity(64),
            ],
            saved_d2_1b: [
                Vec::with_capacity(64),
                Vec::with_capacity(64),
                Vec::with_capacity(64),
                Vec::with_capacity(64),
            ],
            ban_intersect: Vec::new(),
            rc_banned_glob: Vec::with_capacity(64),
        }
    }
}

impl OrbitParityBank {
    #[inline(always)]
    pub fn bucket_mask(&self, bk: &OrbitBucket) -> &[u64] {
        let s = bk.sb_off as usize;
        &self.sb_masks[s..s + usize::from(bk.words)]
    }

    /// Zero-trust decode a `W35ORB01` bundle and certify the record matching `cleanstrip_sector`
    /// (`#295` Guard #4: `0 -> 0`, `1 -> 1`, `2|3|4 -> 2`, unknown -> `Ok(None)`).
    pub fn decode_and_certify_for_sector(
        bytes: &[u8],
        code: &CsrCode,
        expected_css_side: u8,
        cleanstrip_sector: u8,
        cat: Option<&cleanstrip::CleanStripCatalog>,
    ) -> Result<Option<Self>, String> {
        if expected_css_side > 1 {
            return Err(format!("invalid expected_css_side {expected_css_side}"));
        }
        let bundle = OrbWireBundle::decode_checked(bytes)?;
        if bundle.css_side != expected_css_side {
            return Err(format!(
                "W35ORB01 css_side mismatch: expected {expected_css_side}, got {}",
                bundle.css_side
            ));
        }
        if bundle.n as usize != code.n
            || bundle.m as usize != code.m
            || code.stab_basis.n() != code.n
            || code.stab_basis.rank() == 0
            || bundle.stab_rank as usize != code.stab_basis.rank()
        {
            return Err(format!(
                "W35ORB01 dims/stab_rank mismatch: wire=({},{},{}) vs code=({},{},{})",
                bundle.n,
                bundle.m,
                bundle.stab_rank,
                code.n,
                code.m,
                code.stab_basis.rank()
            ));
        }
        let Some(target_sec_id) = map_cleanstrip_sector_to_orb_sector(cleanstrip_sector) else {
            return Ok(None);
        };
        let Some(rec) = bundle.sectors.iter().find(|s| s.sector_id == target_sec_id) else {
            return Ok(None);
        };
        let bank = Self::certify_sector_record(rec, code, expected_css_side, cat)?;
        Ok(Some(bank))
    }

    /// Zero-trust certify a single `OrbSectorRecord` against `code` (Theorem `ORB-TIER-COVER`,
    /// post-`S2` `code.stab_basis.rows()`, zero `L_H` leakage on `SecV`).
    pub fn certify_sector_record(
        rec: &OrbSectorRecord,
        code: &CsrCode,
        css_side: u8,
        cat: Option<&cleanstrip::CleanStripCatalog>,
    ) -> Result<Self, String> {
        if css_side > 1 {
            return Err(format!("invalid css_side {css_side}"));
        }
        if rec.sector_id > 2 {
            return Err(format!("invalid sector_id {}", rec.sector_id));
        }
        if rec.gen_mask == 0 {
            return Err("gen_mask == 0".into());
        }
        if rec.seeds.is_empty() || rec.seeds.len() > ORB_MAX_TIERS {
            return Err(format!("invalid num_tiers {}", rec.seeds.len()));
        }

        let n = code.n;
        let nw = n.div_ceil(64);
        // Validate all generators selected by `gen_mask` (strictly `< 32` & `< code.generators.len()`).
        let mut sel_gens: Vec<&[usize]> = Vec::new();
        for g_idx in 0..ORB_MAX_GENS {
            if ((rec.gen_mask >> g_idx) & 1) != 0 {
                let g = code.generators.get(g_idx).ok_or_else(|| {
                    format!(
                        "gen_mask selects generator {g_idx} >= generators.len() ({})",
                        code.generators.len()
                    )
                })?;
                if !validate_bijection(g, n) {
                    return Err(format!("generator {g_idx} is not a bijection on 0..{n}"));
                }
                sel_gens.push(g.as_slice());
            }
        }
        if sel_gens.is_empty() {
            return Err("no generators selected by gen_mask".into());
        }

        // Build exact post-`S2` `(Z_S, L_S)` basis using unreduced `code.stab_basis.rows()`.
        let subspace = SectorSubspaceBasis::build(code, rec.sector_id, cat)?;
        if subspace.d_sec != usize::from(rec.d_sec) {
            return Err(format!(
                "d_sec mismatch: wire={} vs actual={}",
                rec.d_sec, subspace.d_sec
            ));
        }
        let d_sec = subspace.d_sec;

        // Theorem `ORB-TIER-COVER`: inductive `V_0 = {0}`, `V_{t+1} = V_t + U_t`.
        let mut v_basis: Vec<(u64, u32)> = Vec::with_capacity(d_sec);
        let mut tiers: Vec<OrbitTier> = Vec::with_capacity(rec.seeds.len());
        let mut buckets: Vec<OrbitBucket> = Vec::new();
        let mut sb_masks: Vec<u64> = Vec::new();
        let mut scratch_buf = vec![0u64; nw];

        for (t_idx, seed_sites) in rec.seeds.iter().enumerate() {
            if seed_sites.is_empty() || seed_sites.len() > n {
                return Err(format!("tier {t_idx} invalid seed len"));
            }
            verify_strictly_ascending_u32(seed_sites, n, "OrbSectorRecord.seed")?;
            let seed_words = SectorSubspaceBasis::words_from_sites(n, seed_sites)?;

            // Deterministically BFS-expand orbit `O_t`.
            let orbit = expand_orbit_words(seed_words, &sel_gens, n)?;
            let n_vecs = orbit.len();
            if n_vecs == 0 || n_vecs > ORB_MAX_ORBIT_SIZE {
                return Err(format!("tier {t_idx} orbit len {n_vecs} out of range"));
            }
            let words = n_vecs.div_ceil(64);

            // Independently verify EVERY `u_i in O_t`: `H_Z * u_i == 0` AND `u_i in Z_S + L_S`!
            let mut alphas: Vec<u64> = Vec::with_capacity(n_vecs);
            let mut site_masks = vec![0u64; n * words];
            for (i, u) in orbit.iter().enumerate() {
                if !SectorSubspaceBasis::in_ker_hz(code, u) {
                    return Err(format!(
                        "tier {t_idx} orbit vec {i} fails H_Z * u_i == 0 against code.stab_basis"
                    ));
                }
                let alpha = subspace
                    .extract_alpha(u, &mut scratch_buf)
                    .ok_or_else(|| {
                        format!(
                            "tier {t_idx} orbit vec {i} NOT in Z_S + L_S (sector_id={})",
                            rec.sector_id
                        )
                    })?;
                alphas.push(alpha);

                let iw = i >> 6;
                let ib = 1u64 << (i & 63);
                for (wi, &word0) in u.iter().enumerate() {
                    let mut w = word0 & tail_mask(wi, n);
                    let base = wi << 6;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let q = base + tz;
                        site_masks[q * words + iw] |= ib;
                    }
                }
            }

            // Compute `m_all = max_{q in 0..n} cov_{O_t}(q)`.
            let mut m_all = 0i64;
            for q in 0..n {
                let sl = &site_masks[q * words..(q + 1) * words];
                let mut c = 0u32;
                for &w in sl {
                    c += w.count_ones();
                }
                if i64::from(c) > m_all {
                    m_all = i64::from(c);
                }
            }
            if m_all <= 0 {
                return Err(format!("tier {t_idx} has m_all == 0"));
            }

            // Residual-quotient basis `(w_0..w_{q_t-1})` extending `V_t` to `V_t + U_t`.
            let reduce_mod_v = |mut x: u64, vb: &[(u64, u32)]| -> u64 {
                for &(row, piv) in vb {
                    if ((x >> piv) & 1) != 0 {
                        x ^= row;
                    }
                }
                x
            };
            let mut tier_pivs: Vec<(u64, u32, u8)> = Vec::with_capacity(ORB_MAX_TIER_Q);
            for &a in &alphas {
                let mut x = reduce_mod_v(a, &v_basis);
                let mut g_mask = 0u8;
                for &(row, piv, tag) in &tier_pivs {
                    if ((x >> piv) & 1) != 0 {
                        x ^= row;
                        g_mask ^= tag;
                    }
                }
                if x != 0 {
                    let j = tier_pivs.len();
                    if j >= ORB_MAX_TIER_Q {
                        return Err(format!(
                            "tier {t_idx} quotient dim q_t > {ORB_MAX_TIER_Q}"
                        ));
                    }
                    let piv = x.trailing_zeros();
                    let entry_tag = (1u8 << j) ^ g_mask;
                    tier_pivs.push((x, piv, entry_tag));
                }
            }
            let q_t = tier_pivs.len();
            if q_t == 0 {
                return Err(format!(
                    "tier {t_idx} adds 0 quotient dimension (redundant tier)"
                ));
            }
            let tier_buckets = (1usize << q_t) - 1;
            if buckets.len() + tier_buckets > ORB_MAX_BUCKETS {
                return Err(format!(
                    "total bucket count {} exceeds ORB_MAX_BUCKETS ({ORB_MAX_BUCKETS})",
                    buckets.len() + tier_buckets
                ));
            }

            // Extract exact `gamma(u_i) in F2^{q_t}` for every `u_i in O_t`.
            let mut gammas: Vec<u8> = Vec::with_capacity(n_vecs);
            for &a in &alphas {
                let mut x = reduce_mod_v(a, &v_basis);
                let mut g = 0u8;
                for &(row, piv, tag) in &tier_pivs {
                    if ((x >> piv) & 1) != 0 {
                        x ^= row;
                        g ^= tag;
                    }
                }
                if x != 0 {
                    return Err("internal residual-quotient reduction error".into());
                }
                gammas.push(g);
            }

            // Advance `V_{t+1} = V_t + U_t`.
            for &(row, piv, _) in &tier_pivs {
                v_basis.push((row, piv));
            }

            // Enumerate all `2^{q_t} - 1` nonzero `f in F2^{q_t} \ {0}`.
            for f in 1u16..=(tier_buckets as u16) {
                let f_u8 = f as u8;
                let sb_off = sb_masks.len() as u32;
                let mut mask = vec![0u64; words];
                let mut sb_cnt = 0i64;
                for (i, &g) in gammas.iter().enumerate() {
                    if ((g & f_u8).count_ones() & 1) != 0 {
                        mask[i >> 6] |= 1u64 << (i & 63);
                        sb_cnt += 1;
                    }
                }
                // Bits `>= n_vecs` are strictly `0` by construction (`i < n_vecs`).
                if sb_cnt <= 0 {
                    return Err(format!("tier {t_idx} bucket f={f} has empty S_b^+"));
                }
                let mut mb = 0i64;
                for q in 0..n {
                    let c = popcnt_and(&site_masks[q * words..(q + 1) * words], &mask);
                    if c > mb {
                        mb = c;
                    }
                }
                if mb <= 0 {
                    return Err(format!("tier {t_idx} bucket f={f} has mb == 0"));
                }
                sb_masks.extend_from_slice(&mask);
                buckets.push(OrbitBucket {
                    tier: t_idx as u8,
                    words: words as u8,
                    sb_off,
                    sb_cnt,
                    mb,
                });
            }

            tiers.push(OrbitTier {
                n_vecs,
                words,
                m_all,
                site_masks,
            });
        }

        // Theorem `ORB-TIER-COVER`: assert `dim(V_T) == d_S` (100% cover of all `2^{d_S} - 1` classes!).
        if v_basis.len() != d_sec {
            return Err(format!(
                "incomplete ORB-TIER-COVER: dim(V_T)={} < d_sec={d_sec}",
                v_basis.len()
            ));
        }

        // Compute exact bottleneck rational `min_b (sb_cnt[b] / mb[b])` (zero floats!).
        let mut root_lb_num = buckets[0].sb_cnt;
        let mut root_lb_den = buckets[0].mb;
        for bk in &buckets[1..] {
            if i128::from(bk.sb_cnt) * i128::from(root_lb_den)
                < i128::from(root_lb_num) * i128::from(bk.mb)
            {
                root_lb_num = bk.sb_cnt;
                root_lb_den = bk.mb;
            }
        }

        // Compute cryptographic `identity_sha256` binding `(code_fp, css_side, sector_id, rec)` (`#295` #1).
        let fp = CodeFingerprint::from_csr(code);
        let mut id_buf = Vec::with_capacity(128);
        id_buf.extend_from_slice(b"W35ORB01-ID\0");
        id_buf.extend_from_slice(&fp.0);
        id_buf.push(css_side);
        id_buf.push(rec.sector_id);
        id_buf.push(rec.d_sec);
        id_buf.extend_from_slice(&rec.gen_mask.to_le_bytes());
        for seed in &rec.seeds {
            id_buf.extend_from_slice(&(seed.len() as u32).to_le_bytes());
            for &q in seed {
                id_buf.extend_from_slice(&q.to_le_bytes());
            }
        }
        let identity_sha256 = sha256_bytes(&id_buf);

        Ok(Self {
            identity_sha256,
            n,
            m: code.m,
            css_side,
            sector_id: rec.sector_id,
            d_sec: rec.d_sec,
            tiers,
            buckets,
            sb_masks,
            root_lb_num,
            root_lb_den,
        })
    }

    /// Exact integer check: `min_b (sb_cnt[b] / mb[b]) >= min_ratio` (zero floats!).
    #[inline]
    pub fn meets_min_root_lb(&self, min_ratio: i64) -> bool {
        i128::from(self.root_lb_num) >= i128::from(min_ratio) * i128::from(self.root_lb_den)
    }

    /// Phase 1 (`~150–400 ns`, BEFORE `populate_snapshot`!):
    /// - Enforces `#295` Guard #1 (`bank_identity` + `saved_selected_words.len()` reset check).
    /// - Enforces `#295` Guard #2 (strict tail-bit masking on `selected_words` & `free_mask`, and
    ///   `O(nw)` disjointness check BEFORE mutating scratch!).
    /// - Incremental XOR diff updates `sc.par[t]` in `~12 ns` on `bb_2880`.
    /// - Sweeps all `K` buckets with exact integer `Popcnt1A` + `Popcnt1B` (`checked_mul`).
    pub fn probe_orbit_parity_fast(
        &self,
        selected_words: &[u64],
        free_mask: &[u64],
        eff_b: usize,
        sc: &mut OrbitParityScratch,
    ) -> OrbitParityFastOutcome {
        sc.surviving_buckets.clear();
        sc.last_min_gap_wt = i64::MAX;
        if self.buckets.is_empty() || eff_b == 0 {
            return OrbitParityFastOutcome::Skip;
        }
        let nw = self.n.div_ceil(64);
        if selected_words.len() < nw || free_mask.len() < nw {
            return OrbitParityFastOutcome::Skip;
        }

        // `#295` Guard #1 (CRITICAL): reset incremental scratch on bank/sector/code switch!
        if sc.bank_identity != self.identity_sha256 || sc.saved_selected_words.len() != nw {
            sc.saved_selected_words.resize(nw, 0);
            sc.saved_selected_words.fill(0);
            sc.par = [[0u64; ORB_MAX_WORDS]; ORB_MAX_TIERS];
            sc.bank_identity = self.identity_sha256;
        }

        // `#295` Guard #2: strict tail-bit masking + disjointness check BEFORE mutating scratch!
        for w in 0..nw {
            let tm = tail_mask(w, self.n);
            if ((selected_words[w] & tm) & (free_mask[w] & tm)) != 0 {
                return OrbitParityFastOutcome::Skip;
            }
        }

        let Ok(eff_b_i64) = i64::try_from(eff_b) else {
            return OrbitParityFastOutcome::Skip;
        };

        // Incremental `O(nw)` XOR diff updating `sc.par[t]` ONLY on the `1..3` changed prefix bits!
        let n_tiers = self.tiers.len();
        for w in 0..nw {
            let cur = selected_words[w] & tail_mask(w, self.n);
            let mut diff = cur ^ sc.saved_selected_words[w];
            if diff == 0 {
                continue;
            }
            sc.saved_selected_words[w] = cur;
            let base_q = w << 6;
            while diff != 0 {
                let tz = diff.trailing_zeros() as usize;
                diff &= diff - 1;
                let q = base_q + tz;
                for t in 0..n_tiers {
                    let tier = &self.tiers[t];
                    let sm = tier.site_slice(q);
                    let par_t = &mut sc.par[t][..tier.words];
                    for k in 0..tier.words {
                        par_t[k] ^= sm[k];
                    }
                }
            }
        }

        // Sweep all `K` buckets with `Popcnt1A` + `Popcnt1B`.
        let mut min_gap_wt = i64::MAX;
        for (b_idx, bk) in self.buckets.iter().enumerate() {
            let t = usize::from(bk.tier);
            let w = usize::from(bk.words);
            let tier = &self.tiers[t];
            let par_t = &sc.par[t][..w];
            let sb = self.bucket_mask(bk);

            let act_1a = bk.sb_cnt - popcnt_and(par_t, sb);
            let gap_1a = match bk.mb.checked_mul(eff_b_i64) {
                Some(lim_1a) => {
                    if act_1a > lim_1a {
                        continue;
                    }
                    lim_1a - act_1a
                }
                None => i64::MAX,
            };

            let act_1b = popcnt_xor(par_t, sb);
            let gap_1b = match tier.m_all.checked_mul(eff_b_i64) {
                Some(lim_1b) => {
                    if act_1b > lim_1b {
                        continue;
                    }
                    lim_1b - act_1b
                }
                None => i64::MAX,
            };

            sc.surviving_buckets.push(b_idx as u16);
            let gw = (gap_1a / bk.mb).min(gap_1b / tier.m_all);
            if gw < min_gap_wt {
                min_gap_wt = gw;
            }
        }

        sc.last_min_gap_wt = min_gap_wt;
        if sc.surviving_buckets.is_empty() {
            OrbitParityFastOutcome::Pruned
        } else {
            let surv = sc.surviving_buckets.len();
            OrbitParityFastOutcome::Survived {
                surviving: surv,
                can_run_phase2: surv <= 16 && min_gap_wt <= 4,
            }
        }
    }

    /// Phase 2 (`~1.5 us`, AFTER `populate_snapshot` & BEFORE `CleanStrip`):
    /// - Runs `Popcnt1A + D2Slack` & `Popcnt1B + D2Slack` on the `<= 16` surviving buckets.
    /// - Computes exact surviving-bucket intersection `rc_banned` (strictly when `exact_wt_ok && 1 <= alive <= 4`)
    ///   iterating ALL live sites `q in F` for `cov_act(q) + d2_add[q]` (`#295` Guard #3!).
    /// Phase 2 (`Scalar` default wrapper for tests/callers without resolved `IsaLevel`).
    pub fn probe_orbit_parity_d2slack_and_locks(
        &self,
        code: &CsrCode,
        live: &[u64],
        syndrome: &[u64],
        eff_b: usize,
        exact_wt_ok: bool,
        sc: &mut OrbitParityScratch,
    ) -> OrbitParityPhase2Outcome {
        self.probe_orbit_parity_d2slack_and_locks_with_isa(
            code,
            live,
            syndrome,
            eff_b,
            exact_wt_ok,
            sc,
            crate::simd::IsaLevel::Scalar,
        )
    }

    /// Phase 2 (`CODE-W3A-1`, `--force-isa`-pure):
    /// - Uses `crate::simd::and_popcount_words_with_isa(..., isa_level)` (100% safe, scalar-identical).
    /// - Caches non-zero `d2_add_{1a,1b}` per surviving bucket (`0..4`) during Pass 1 BEFORE sparse
    ///   clearing, eliminating duplicate `run_d2_pack` in Pass 2 while still computing EXACT physical
    ///   orbit incidence on EVERY candidate live site in `ban_intersect` (Astra 6-site guardrail!).
    #[allow(clippy::too_many_arguments)]
    pub fn probe_orbit_parity_d2slack_and_locks_with_isa(
        &self,
        code: &CsrCode,
        live: &[u64],
        syndrome: &[u64],
        eff_b: usize,
        exact_wt_ok: bool,
        sc: &mut OrbitParityScratch,
        isa_level: crate::simd::IsaLevel,
    ) -> OrbitParityPhase2Outcome {
        sc.rc_banned_glob.clear();
        let n_surv = sc.surviving_buckets.len();
        if n_surv == 0 || n_surv > 16 || eff_b == 0 {
            return OrbitParityPhase2Outcome::Survived { rc_banned_len: 0 };
        }
        let nw = self.n.div_ceil(64);
        let mw = self.m.div_ceil(64);
        if live.len() < nw || syndrome.len() < mw || code.n != self.n || code.m != self.m {
            return OrbitParityPhase2Outcome::Survived { rc_banned_len: 0 };
        }
        let Ok(eff_b_i64) = i64::try_from(eff_b) else {
            return OrbitParityPhase2Outcome::Survived { rc_banned_len: 0 };
        };

        // Ensure scratch buffers have length `n` / `nw`.
        if sc.site_seen_epoch.len() < self.n {
            sc.site_seen_epoch.resize(self.n, 0);
            sc.cov_act_1a.resize(self.n, 0);
            sc.cov_act_1b.resize(self.n, 0);
            sc.d2_add_1a.resize(self.n, 0);
            sc.d2_add_1b.resize(self.n, 0);
        }
        if sc.ban_intersect.len() < nw {
            sc.ban_intersect.resize(nw, 0);
        }

        // Gather odd `H_X` checks & distinct live sites touched by odd checks.
        sc.odd_checks.clear();
        sc.touched_live_sites.clear();
        sc.site_epoch = sc.site_epoch.wrapping_add(1);
        if sc.site_epoch == 0 {
            sc.site_seen_epoch.fill(0);
            sc.site_epoch = 1;
        }
        let ep = sc.site_epoch;

        for wi in 0..mw {
            let mut sw = syndrome[wi] & tail_mask(wi, self.m);
            let base_r = wi << 6;
            while sw != 0 {
                let tz = sw.trailing_zeros() as usize;
                sw &= sw - 1;
                let r = base_r + tz;
                let mut ldeg = 0u16;
                for &q32 in code.hr(r) {
                    let q = q32 as usize;
                    if q < self.n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
                        ldeg = ldeg.saturating_add(1);
                        if sc.site_seen_epoch[q] != ep {
                            sc.site_seen_epoch[q] = ep;
                            sc.touched_live_sites.push(q32);
                        }
                    }
                }
                if ldeg == 0 {
                    // Immediate pure-`H_X` prune (`#295` #3: distinct from hom prune!).
                    return OrbitParityPhase2Outcome::PrunedEmptyOddCheck;
                }
                sc.odd_checks.push((ldeg, r as u32));
            }
        }
        sc.odd_checks.sort_unstable();

        // Helper closure-style inline D2Slack pass on `(act_mask, m_cap, act_cnt)` populating `d2_add`.
        let run_d2_pack = |tier: &OrbitTier,
                           act_mask: &[u64],
                           m_cap: i64,
                           touched: &[u32],
                           odd_checks: &[(u16, u32)],
                           cov_act: &mut [i64],
                           d2_add: &mut [i64]|
         -> i64 {
            for &q32 in touched {
                let q = q32 as usize;
                cov_act[q] =
                    i64::from(crate::simd::and_popcount_words_with_isa(tier.site_slice(q), act_mask, isa_level));
                d2_add[q] = 0;
            }
            let mut sum_y = 0i64;
            for &(_, r32) in odd_checks {
                let mut min_slack = m_cap;
                for &q32 in code.hr(r32 as usize) {
                    let q = q32 as usize;
                    if q < self.n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
                        let slack = m_cap - (cov_act[q] + d2_add[q]);
                        if slack < min_slack {
                            min_slack = slack;
                            if min_slack <= 0 {
                                break;
                            }
                        }
                    }
                }
                if min_slack > 0 {
                    sum_y = sum_y.saturating_add(min_slack);
                    for &q32 in code.hr(r32 as usize) {
                        let q = q32 as usize;
                        if q < self.n && ((live[q >> 6] >> (q & 63)) & 1) != 0 {
                            d2_add[q] += min_slack;
                        }
                    }
                }
            }
            sum_y
        };

        // Pass 1: Run `Popcnt1A + D2Slack` & `Popcnt1B + D2Slack` on every surviving bucket (`<= 16`),
        // snapshotting non-zero `d2_add` into `saved_d2_{1a,1b}[n_alive]` (for `n_alive < 4`) BEFORE clearing.
        let mut alive_info: [(u16, i64, i64); 16] = [(0, 0, 0); 16];
        let mut n_alive = 0usize;
        let mut act_mask_1a = [0u64; ORB_MAX_WORDS];
        let mut act_mask_1b = [0u64; ORB_MAX_WORDS];

        for i in 0..n_surv {
            let b_idx = sc.surviving_buckets[i] as usize;
            let bk = &self.buckets[b_idx];
            let t = usize::from(bk.tier);
            let w = usize::from(bk.words);
            let tier = &self.tiers[t];
            let par_t = &sc.par[t][..w];
            let sb = self.bucket_mask(bk);

            let mut act_1a = 0i64;
            for k in 0..w {
                let m1a = sb[k] & !par_t[k];
                act_mask_1a[k] = m1a;
                act_1a += i64::from(m1a.count_ones());
            }
            let sum_y_1a = run_d2_pack(
                tier,
                &act_mask_1a[..w],
                bk.mb,
                &sc.touched_live_sites,
                &sc.odd_checks,
                &mut sc.cov_act_1a,
                &mut sc.d2_add_1a,
            );
            let lb_1a = act_1a.saturating_add(sum_y_1a);
            let gap_1a_opt = match bk.mb.checked_mul(eff_b_i64) {
                Some(lim_1a) => {
                    if lb_1a > lim_1a {
                        None
                    } else {
                        Some(lim_1a - lb_1a)
                    }
                }
                None => Some(i64::MAX),
            };
            if let Some(gap_1a) = gap_1a_opt {
                if n_alive < 4 && gap_1a < bk.mb {
                    let dst = &mut sc.saved_d2_1a[n_alive];
                    dst.clear();
                    for &q32 in &sc.touched_live_sites {
                        let q = q32 as usize;
                        let v = sc.d2_add_1a[q];
                        if v != 0 {
                            dst.push((q32, v));
                            sc.d2_add_1a[q] = 0;
                        }
                    }
                } else {
                    if n_alive < 4 {
                        sc.saved_d2_1a[n_alive].clear();
                    }
                    for &q32 in &sc.touched_live_sites {
                        sc.d2_add_1a[q32 as usize] = 0;
                    }
                }

                let mut act_1b = 0i64;
                for k in 0..w {
                    let m1b = par_t[k] ^ sb[k];
                    act_mask_1b[k] = m1b;
                    act_1b += i64::from(m1b.count_ones());
                }
                let sum_y_1b = run_d2_pack(
                    tier,
                    &act_mask_1b[..w],
                    tier.m_all,
                    &sc.touched_live_sites,
                    &sc.odd_checks,
                    &mut sc.cov_act_1b,
                    &mut sc.d2_add_1b,
                );
                let lb_1b = act_1b.saturating_add(sum_y_1b);
                let gap_1b_opt = match tier.m_all.checked_mul(eff_b_i64) {
                    Some(lim_1b) => {
                        if lb_1b > lim_1b {
                            None
                        } else {
                            Some(lim_1b - lb_1b)
                        }
                    }
                    None => Some(i64::MAX),
                };
                if let Some(gap_1b) = gap_1b_opt {
                    if n_alive < 4 && gap_1b < tier.m_all {
                        let dst = &mut sc.saved_d2_1b[n_alive];
                        dst.clear();
                        for &q32 in &sc.touched_live_sites {
                            let q = q32 as usize;
                            let v = sc.d2_add_1b[q];
                            if v != 0 {
                                dst.push((q32, v));
                                sc.d2_add_1b[q] = 0;
                            }
                        }
                    } else {
                        if n_alive < 4 {
                            sc.saved_d2_1b[n_alive].clear();
                        }
                        for &q32 in &sc.touched_live_sites {
                            sc.d2_add_1b[q32 as usize] = 0;
                        }
                    }
                    alive_info[n_alive] = (b_idx as u16, gap_1a, gap_1b);
                    n_alive += 1;
                } else {
                    for &q32 in &sc.touched_live_sites {
                        sc.d2_add_1b[q32 as usize] = 0;
                    }
                }
            } else {
                for &q32 in &sc.touched_live_sites {
                    sc.d2_add_1a[q32 as usize] = 0;
                }
            }
        }

        if n_alive == 0 {
            return OrbitParityPhase2Outcome::PrunedByHom;
        }

        // Pass 2: Surviving-bucket intersection `rc_banned` (strictly `exact_wt_ok && 1 <= n_alive <= 4`!).
        if !exact_wt_ok || n_alive > 4 {
            return OrbitParityPhase2Outcome::Survived { rc_banned_len: 0 };
        }
        // 0-ns skip: if ANY surviving bucket has BOTH `gap_1a >= mb` AND `gap_1b >= m_all`, intersection is empty!
        for &(b_u16, gap_1a, gap_1b) in &alive_info[..n_alive] {
            let bk = &self.buckets[usize::from(b_u16)];
            let tier = &self.tiers[usize::from(bk.tier)];
            if gap_1a >= bk.mb && gap_1b >= tier.m_all {
                return OrbitParityPhase2Outcome::Survived { rc_banned_len: 0 };
            }
        }

        // Initialize `ban_intersect` to `live` (masked to `0..n`) and intersect across all `n_alive` buckets!
        for w in 0..nw {
            sc.ban_intersect[w] = live[w] & tail_mask(w, self.n);
        }

        for (slot, &(b_u16, gap_1a, gap_1b)) in alive_info[..n_alive].iter().enumerate() {
            let bk = &self.buckets[usize::from(b_u16)];
            let t = usize::from(bk.tier);
            let w = usize::from(bk.words);
            let tier = &self.tiers[t];
            let par_t = &sc.par[t][..w];
            let sb = self.bucket_mask(bk);

            let use_1a = gap_1a < bk.mb;
            let use_1b = gap_1b < tier.m_all;
            let min_load_1a = bk.mb - gap_1a;
            let min_load_1b = tier.m_all - gap_1b;

            // Restore Pass-1 cached `d2_add` sparsely (ZERO duplicate `run_d2_pack`!).
            if use_1a {
                for k in 0..w {
                    act_mask_1a[k] = sb[k] & !par_t[k];
                }
                for &(q32, v) in &sc.saved_d2_1a[slot] {
                    sc.d2_add_1a[q32 as usize] = v;
                }
            }
            if use_1b {
                for k in 0..w {
                    act_mask_1b[k] = par_t[k] ^ sb[k];
                }
                for &(q32, v) in &sc.saved_d2_1b[slot] {
                    sc.d2_add_1b[q32 as usize] = v;
                }
            }

            // `#295` Guard #3 & Astra 6-site guardrail (CRITICAL): compute EXACT physical orbit incidence
            // `and_popcount_words_with_isa(sm, act_mask, isa_level) + d2_add[q]` over ALL remaining
            // candidate live sites `q in F` (NEVER default `cov_act(q)` to `0` outside `touched_live_sites`!).
            let mut any_left = false;
            for wi in 0..nw {
                let mut bits = sc.ban_intersect[wi];
                if bits == 0 {
                    continue;
                }
                let mut kept = 0u64;
                let base_q = wi << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = base_q + tz;
                    let sm = tier.site_slice(q);
                    let ban_1a = use_1a
                        && (i64::from(crate::simd::and_popcount_words_with_isa(
                            sm,
                            &act_mask_1a[..w],
                            isa_level,
                        )) + sc.d2_add_1a[q])
                            < min_load_1a;
                    let ban_1b = !ban_1a
                        && use_1b
                        && (i64::from(crate::simd::and_popcount_words_with_isa(
                            sm,
                            &act_mask_1b[..w],
                            isa_level,
                        )) + sc.d2_add_1b[q])
                            < min_load_1b;
                    if ban_1a || ban_1b {
                        kept |= 1u64 << tz;
                    }
                }
                sc.ban_intersect[wi] = kept;
                if kept != 0 {
                    any_left = true;
                }
            }

            // Clear `d2_add_{1a,1b}` sparsely using exact cached indices after EVERY bucket!
            if use_1a {
                for &(q32, _) in &sc.saved_d2_1a[slot] {
                    sc.d2_add_1a[q32 as usize] = 0;
                }
            }
            if use_1b {
                for &(q32, _) in &sc.saved_d2_1b[slot] {
                    sc.d2_add_1b[q32 as usize] = 0;
                }
            }
            if !any_left {
                break;
            }
        }

        for wi in 0..nw {
            let mut bits = sc.ban_intersect[wi];
            let base_q = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                sc.rc_banned_glob.push((base_q + tz) as u32);
            }
        }
        OrbitParityPhase2Outcome::Survived {
            rc_banned_len: sc.rc_banned_glob.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Block-Balanced Seed Discovery & Integer SA Miner (`§3.3`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct MineOrbitParams {
    pub restarts: usize,
    pub steps_per_restart: usize,
}

impl MineOrbitParams {
    /// Fast `< 0.5s` deterministic mine for online startup when `code_prep.bin` lacks `W35ORB01`.
    pub const fn online_fast() -> Self {
        Self {
            restarts: 16,
            steps_per_restart: 60_000,
        }
    }

    /// Deep deterministic mine for `--prep-only` offline `code_prep.bin` generation (`§3.3`).
    pub const fn offline_deep() -> Self {
        Self {
            restarts: 64,
            steps_per_restart: 200_000,
        }
    }

    /// Lightweight deterministic preset for unit tests.
    pub const fn unit_test() -> Self {
        Self {
            restarts: 4,
            steps_per_restart: 4_000,
        }
    }
}

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Filter `code.generators` (up to 32) to valid bijections preserving `row(H_X)`, `row(H_Z)`,
/// `Z_S`, and `Z_S + L_S`. Returns `(gen_mask, selected_gen_indices, induced_l_action_mats)`.
fn discover_sector_preserving_gens(
    code: &CsrCode,
    subspace: &SectorSubspaceBasis,
) -> (u32, Vec<usize>, Vec<Vec<u64>>) {
    let n = code.n;
    let nw = n.div_ceil(64);
    let mut hx_basis = F2Basis::new(n);
    for r in 0..code.m {
        let mut bv = BitVec::zeros(n);
        for &q in code.hr(r) {
            bv.set(q as usize);
        }
        hx_basis.add(bv);
    }

    let mut mask = 0u32;
    let mut kept = Vec::new();
    let mut mats = Vec::new();
    let mut img = vec![0u64; nw];
    let mut buf = vec![0u64; nw];

    for (g_idx, g) in code.generators.iter().enumerate().take(ORB_MAX_GENS) {
        if !validate_bijection(g, n) {
            continue;
        }
        // Check `g(row(H_X)) <= row(H_X)`.
        let mut ok = true;
        for row in hx_basis.rows() {
            apply_perm_words(g, row.words(), &mut img, n);
            if hx_basis.is_nontrivial_words(&img) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Check `g(row(H_Z)) <= row(H_Z)` against unreduced `code.stab_basis`.
        for row in code.stab_basis.rows() {
            apply_perm_words(g, row.words(), &mut img, n);
            if code.stab_basis.is_nontrivial_words(&img) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Check `g(Z_S) <= Z_S`.
        for z_i in 0..subspace.z_rank {
            apply_perm_words(g, &subspace.echelon_rows[z_i], &mut img, n);
            if !subspace.in_z_s(&img, &mut buf) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Check `g(L_S) <= Z_S + L_S` and record induced `d_S x d_S` action matrix (col `j` = `alpha(g(L_S[j]))`).
        let mut mat = Vec::with_capacity(subspace.d_sec);
        for j in 0..subspace.d_sec {
            apply_perm_words(g, &subspace.l_rows[j], &mut img, n);
            if let Some(a) = subspace.extract_alpha(&img, &mut buf) {
                mat.push(a);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        mask |= 1u32 << g_idx;
        kept.push(g_idx);
        mats.push(mat);
    }
    (mask, kept, mats)
}

#[inline]
fn apply_alpha_mat(mat: &[u64], mut alpha: u64) -> u64 {
    let mut out = 0u64;
    while alpha != 0 {
        let j = alpha.trailing_zeros() as usize;
        alpha &= alpha - 1;
        out ^= mat[j];
    }
    out
}

fn compute_qubit_blocks(n: usize, gens: &[&[usize]]) -> (Vec<usize>, Vec<usize>) {
    let mut block_of = vec![usize::MAX; n];
    let mut block_sizes = Vec::new();
    let mut q_buf = VecDeque::new();
    for s in 0..n {
        if block_of[s] != usize::MAX {
            continue;
        }
        let bid = block_sizes.len();
        block_of[s] = bid;
        let mut sz = 1usize;
        q_buf.push_back(s);
        while let Some(u) = q_buf.pop_front() {
            for &g in gens {
                let v = g[u];
                if block_of[v] == usize::MAX {
                    block_of[v] = bid;
                    sz += 1;
                    q_buf.push_back(v);
                }
            }
        }
        block_sizes.push(sz);
    }
    (block_of, block_sizes)
}

/// Pure-integer deterministic block-balanced simulated annealing (`§3.3`, ZERO floats!).
/// Minimizes `(max_scaled_block_wt, total_wt)` over `u + row(H_X)` so `H_Z * u == 0` and `alpha(u)`
/// remain 100% invariant at every single step.
fn sa_optimize_seed(
    code: &CsrCode,
    init_words: &[u64],
    block_of: &[usize],
    block_sizes: &[usize],
    params: MineOrbitParams,
    rng_seed: u64,
) -> Vec<u64> {
    let n = code.n;
    let m = code.m;
    let nw = n.div_ceil(64);
    let num_blocks = block_sizes.len().max(1);
    let max_bsz = block_sizes.iter().copied().max().unwrap_or(1) as u64;
    // Scale each block's weight by `1024 * max_bsz / bsz` (exact integer normalization for unequal blocks;
    // reduces to `1024 * bwt` when all blocks have identical size, as on BB!).
    let block_scale: Vec<u64> = block_sizes
        .iter()
        .map(|&bsz| (1024u64 * max_bsz) / (bsz.max(1) as u64))
        .collect();

    let mut best_u = init_words.to_vec();
    let mut best_max_score = u64::MAX;
    let mut best_total_wt = usize::MAX;

    let mut u = vec![0u64; nw];
    let mut block_wt = vec![0usize; num_blocks];
    let mut active_sites: Vec<u32> = Vec::with_capacity(n);
    let mut site_pos: Vec<u32> = vec![u32::MAX; n];
    let mut delta_blocks: Vec<(usize, isize)> = Vec::with_capacity(16);

    // Fixed integer Metropolis acceptance probabilities (scaled to `0..1024`) across 8 cooling stages
    // for `(delta_max_score == 0 && delta_wt == +1/+2)` or `(delta_max_score == +1 step)`: ZERO floats!
    const PROB_SAME_MAX_WT_POS: [u64; 8] = [420, 320, 220, 140, 80, 40, 16, 4];
    const PROB_WORSE_MAX: [u64; 8] = [160, 96, 48, 20, 8, 2, 0, 0];

    let mut rng = rng_seed;

    for restart in 0..params.restarts.max(1) {
        u.copy_from_slice(init_words);
        u[nw - 1] &= tail_mask(nw - 1, n);
        // Diversify restarts > 0 with a small random walk of `4 + (restart % 12)` `H_X` rows.
        if restart > 0 {
            let walk = 4 + (restart % 12);
            for _ in 0..walk {
                let r = (splitmix64(&mut rng) as usize) % m;
                for &q32 in code.hr(r) {
                    let q = q32 as usize;
                    u[q >> 6] ^= 1u64 << (q & 63);
                }
            }
        }

        block_wt.fill(0);
        active_sites.clear();
        site_pos.fill(u32::MAX);
        let mut total_wt = 0usize;
        for wi in 0..nw {
            let mut bits = u[wi] & tail_mask(wi, n);
            let base = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = base + tz;
                block_wt[block_of[q]] += 1;
                site_pos[q] = active_sites.len() as u32;
                active_sites.push(q as u32);
                total_wt += 1;
            }
        }
        let compute_max_score = |bwt: &[usize]| -> u64 {
            let mut mx = 0u64;
            for (b, &w) in bwt.iter().enumerate() {
                let sc = (w as u64).saturating_mul(block_scale[b]);
                if sc > mx {
                    mx = sc;
                }
            }
            mx
        };
        let mut cur_max_score = compute_max_score(&block_wt);
        if (cur_max_score, total_wt) < (best_max_score, best_total_wt) {
            best_max_score = cur_max_score;
            best_total_wt = total_wt;
            best_u.copy_from_slice(&u);
        }

        let steps = params.steps_per_restart.max(1);
        for step in 0..steps {
            let stage = (step * 8) / steps;
            let r = if !active_sites.is_empty() && (splitmix64(&mut rng) % 10) < 8 {
                // 80% targeted: sample an active site (preferring max-score block).
                let mut picked_q = active_sites[(splitmix64(&mut rng) as usize) % active_sites.len()] as usize;
                for _ in 0..4 {
                    if (block_wt[block_of[picked_q]] as u64) * block_scale[block_of[picked_q]]
                        == cur_max_score
                    {
                        break;
                    }
                    picked_q =
                        active_sites[(splitmix64(&mut rng) as usize) % active_sites.len()] as usize;
                }
                let vc = code.vc(picked_q);
                if vc.is_empty() {
                    (splitmix64(&mut rng) as usize) % m
                } else {
                    vc[(splitmix64(&mut rng) as usize) % vc.len()] as usize
                }
            } else {
                (splitmix64(&mut rng) as usize) % m
            };

            let hr = code.hr(r);
            delta_blocks.clear();
            let mut delta_wt: isize = 0;
            for &q32 in hr {
                let q = q32 as usize;
                let was_set = ((u[q >> 6] >> (q & 63)) & 1) != 0;
                let d: isize = if was_set { -1 } else { 1 };
                delta_wt += d;
                let b = block_of[q];
                if let Some(entry) = delta_blocks.iter_mut().find(|e| e.0 == b) {
                    entry.1 += d;
                } else {
                    delta_blocks.push((b, d));
                }
            }
            let new_total_wt = (total_wt as isize + delta_wt) as usize;
            if new_total_wt == 0 {
                continue;
            }
            // Compute `new_max_score` (fast O(|blocks|) check; `num_blocks` is typically 2..16 on BB/LP!).
            let mut new_max_score = 0u64;
            for (b, &w) in block_wt.iter().enumerate() {
                let mut nw_b = w as isize;
                for &(db, dd) in &delta_blocks {
                    if db == b {
                        nw_b += dd;
                    }
                }
                let sc = (nw_b as u64).saturating_mul(block_scale[b]);
                if sc > new_max_score {
                    new_max_score = sc;
                }
            }

            let accept = if (new_max_score, new_total_wt) <= (cur_max_score, total_wt) {
                true
            } else if new_max_score == cur_max_score {
                delta_wt <= 4 && (splitmix64(&mut rng) & 1023) < PROB_SAME_MAX_WT_POS[stage]
            } else {
                let step_sz = block_scale.iter().copied().max().unwrap_or(1024);
                new_max_score <= cur_max_score.saturating_add(step_sz)
                    && (splitmix64(&mut rng) & 1023) < PROB_WORSE_MAX[stage]
            };

            if accept {
                for &q32 in hr {
                    let q = q32 as usize;
                    let bit = 1u64 << (q & 63);
                    let was_set = (u[q >> 6] & bit) != 0;
                    u[q >> 6] ^= bit;
                    if was_set {
                        let pos = site_pos[q] as usize;
                        let last = active_sites.pop().unwrap();
                        if pos < active_sites.len() {
                            active_sites[pos] = last;
                            site_pos[last as usize] = pos as u32;
                        }
                        site_pos[q] = u32::MAX;
                    } else {
                        site_pos[q] = active_sites.len() as u32;
                        active_sites.push(q32);
                    }
                }
                for &(b, dd) in &delta_blocks {
                    block_wt[b] = (block_wt[b] as isize + dd) as usize;
                }
                total_wt = new_total_wt;
                cur_max_score = new_max_score;
                if (cur_max_score, total_wt) < (best_max_score, best_total_wt) {
                    best_max_score = cur_max_score;
                    best_total_wt = total_wt;
                    best_u.copy_from_slice(&u);
                }
            }
        }
    }
    best_u
}

// ---------------------------------------------------------------------------
// Exact GF(2)[x] Polynomial Factorization (`u128`) for Cyclic `d_S > 8` LP Discovery
// ---------------------------------------------------------------------------

#[inline]
fn poly_deg(p: u128) -> usize {
    if p == 0 {
        0
    } else {
        127 - (p.leading_zeros() as usize)
    }
}

fn poly_rem(mut a: u128, b: u128) -> u128 {
    let db = poly_deg(b);
    while a != 0 {
        let da = poly_deg(a);
        if da < db {
            break;
        }
        a ^= b << (da - db);
    }
    a
}

fn poly_div(mut a: u128, b: u128) -> u128 {
    let db = poly_deg(b);
    let mut q = 0u128;
    while a != 0 {
        let da = poly_deg(a);
        if da < db {
            break;
        }
        let s = da - db;
        q |= 1u128 << s;
        a ^= b << s;
    }
    q
}

fn poly_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = poly_rem(a, b);
        a = b;
        b = r;
    }
    a
}

fn poly_mul_mod(a: u128, b: u128, m: u128) -> u128 {
    let dm = poly_deg(m);
    let mut res = 0u128;
    let mut cur = poly_rem(a, m);
    let mut bb = b;
    while bb != 0 {
        if (bb & 1) != 0 {
            res ^= cur;
        }
        bb >>= 1;
        if bb != 0 {
            cur <<= 1;
            if ((cur >> dm) & 1) != 0 {
                cur ^= m;
            }
        }
    }
    res
}

fn poly_sq_mod(a: u128, m: u128) -> u128 {
    poly_mul_mod(a, a, m)
}

fn poly_eval_mat(poly: u128, mat: &[u64], v: u64) -> u64 {
    let mut out = 0u64;
    let mut cur = v;
    let mut p = poly;
    while p != 0 {
        if (p & 1) != 0 {
            out ^= cur;
        }
        p >>= 1;
        if p != 0 {
            cur = apply_alpha_mat(mat, cur);
        }
    }
    out
}

/// Minimal polynomial of `v` under `mat` over GF(2) (degree `<= d_sec <= 64`, fits in `u128`).
fn minimal_poly_vec(mat: &[u64], v: u64, d_sec: usize) -> u128 {
    let mut basis_vec: Vec<u64> = Vec::with_capacity(d_sec);
    let mut basis_piv: Vec<u32> = Vec::with_capacity(d_sec);
    let mut basis_poly: Vec<u128> = Vec::with_capacity(d_sec);
    let mut cur = v;
    for k in 0..=d_sec {
        let mut x = cur;
        let mut p = 1u128 << k;
        for i in 0..basis_vec.len() {
            if ((x >> basis_piv[i]) & 1) != 0 {
                x ^= basis_vec[i];
                p ^= basis_poly[i];
            }
        }
        if x == 0 {
            return p;
        }
        basis_vec.push(x);
        basis_piv.push(x.trailing_zeros());
        basis_poly.push(p);
        cur = apply_alpha_mat(mat, cur);
    }
    1u128
}

/// Deterministic GF(2)[x] irreducible factors of degree `<= 8` dividing `f` (DDF + trace EDF).
fn factor_small_irreducibles_le8(mut f: u128) -> Vec<(u128, usize)> {
    let mut out = Vec::new();
    let mut rng: u64 = 0x12C0_08B1_F2F2_2026;
    // Strip repeated factors via square-free iteration (each pass extracts distinct irreducibles of deg 1..=8).
    let mut h = 2u128; // x
    for deg in 1..=ORB_MAX_TIER_Q {
        h = poly_sq_mod(h, f); // h = x^{2^deg} mod f
        let g = poly_gcd(h ^ 2u128, f);
        if g > 1 {
            // Equal-degree split `g` (product of distinct irreducibles of exact degree `deg`)!
            let mut work = vec![g];
            while let Some(cur) = work.pop() {
                if poly_deg(cur) == deg {
                    out.push((cur, deg));
                    continue;
                }
                let mut split = false;
                for _ in 0..64 {
                    let mut a = (splitmix64(&mut rng) as u128) & ((1u128 << poly_deg(cur)) - 1);
                    if a <= 1 {
                        a = 2;
                    }
                    // Trace Tr_deg(a) = sum_{j=0}^{deg-1} a^{2^j} mod cur
                    let mut tr = a;
                    let mut sq = a;
                    for _ in 1..deg {
                        sq = poly_sq_mod(sq, cur);
                        tr ^= sq;
                    }
                    let d = poly_gcd(tr, cur);
                    if d > 1 && d < cur {
                        work.push(d);
                        work.push(poly_div(cur, d));
                        split = true;
                        break;
                    }
                }
                if !split {
                    break;
                }
            }
            while poly_rem(f, g) == 0 {
                f = poly_div(f, g);
            }
            if f <= 1 {
                break;
            }
            h = poly_rem(h, f);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Discover candidate tier seed alpha lists for `d_S <= 8` (BB `SecV`/`SecH`) OR cyclic `d_S <= 64` (LP).
fn discover_candidate_alpha_covers(d_sec: usize, mats: &[Vec<u64>]) -> Vec<Vec<u64>> {
    if d_sec == 0 || d_sec > ORB_MAX_DIM || mats.is_empty() {
        return Vec::new();
    }
    let mut covers: Vec<Vec<u64>> = Vec::new();

    if d_sec <= ORB_MAX_TIER_Q {
        let max_a = (1usize << d_sec) - 1;
        let mut seen = vec![false; max_a + 1];
        // `(dim_span, orb_len, rep_alpha, basis_rows)`
        let mut orbits: Vec<(usize, usize, u64, Vec<u64>)> = Vec::new();
        let mut q_buf = VecDeque::new();

        for start in 1..=max_a {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            q_buf.push_back(start as u64);
            let mut members = vec![start as u64];
            while let Some(u) = q_buf.pop_front() {
                for m in mats {
                    let v = apply_alpha_mat(m, u);
                    if v != 0 && !seen[v as usize] {
                        seen[v as usize] = true;
                        members.push(v);
                        q_buf.push_back(v);
                    }
                }
            }
            // Compute F2 span dim of `members`.
            let mut b: Vec<(u64, u32)> = Vec::new();
            for &x0 in &members {
                let mut x = x0;
                for &(r, p) in &b {
                    if ((x >> p) & 1) != 0 {
                        x ^= r;
                    }
                }
                if x != 0 {
                    b.push((x, x.trailing_zeros()));
                }
            }
            let b_rows: Vec<u64> = b.iter().map(|&(r, _)| r).collect();
            orbits.push((b.len(), members.len(), start as u64, b_rows));
        }

        // Candidate 1: ascending `(dim_span, orb_len, rep_alpha)` greedy cover (`K=9` on `bb_2880` `SecH`!).
        orbits.sort_unstable_by_key(|o| (o.0, o.1, o.2));
        {
            let mut v_basis: Vec<(u64, u32)> = Vec::new();
            let mut picked = Vec::new();
            for o in &orbits {
                if v_basis.len() == d_sec || picked.len() >= ORB_MAX_TIERS {
                    break;
                }
                let mut added = false;
                for &r0 in &o.3 {
                    let mut x = r0;
                    for &(br, bp) in &v_basis {
                        if ((x >> bp) & 1) != 0 {
                            x ^= br;
                        }
                    }
                    if x != 0 {
                        v_basis.push((x, x.trailing_zeros()));
                        added = true;
                    }
                }
                if added {
                    picked.push(o.2);
                }
            }
            if v_basis.len() == d_sec && !picked.is_empty() {
                covers.push(picked);
            }
        }

        // Candidate 1b: descending `dim_span` (ascending `orb_len`) greedy cover (handles codes with > 4 fixed points).
        orbits.sort_unstable_by_key(|o| (std::cmp::Reverse(o.0), o.1, o.2));
        {
            let mut v_basis: Vec<(u64, u32)> = Vec::new();
            let mut picked = Vec::new();
            for o in &orbits {
                if v_basis.len() == d_sec || picked.len() >= ORB_MAX_TIERS {
                    break;
                }
                let mut added = false;
                for &r0 in &o.3 {
                    let mut x = r0;
                    for &(br, bp) in &v_basis {
                        if ((x >> bp) & 1) != 0 {
                            x ^= br;
                        }
                    }
                    if x != 0 {
                        v_basis.push((x, x.trailing_zeros()));
                        added = true;
                    }
                }
                if added {
                    picked.push(o.2);
                }
            }
            if v_basis.len() == d_sec && !picked.is_empty() && !covers.contains(&picked) {
                covers.push(picked);
            }
        }

        // Candidate 2+: minimal `orb_len` single-orbit full-span covers (`orb[4]` on `bb_2880` `SecV`, `orb[6]` on `bb_2304`!).
        let mut full_orbs: Vec<(usize, u64)> = orbits
            .iter()
            .filter(|o| o.0 == d_sec)
            .map(|o| (o.1, o.2))
            .collect();
        full_orbs.sort_unstable();
        for &(_, rep) in full_orbs.iter().take(4) {
            let cand = vec![rep];
            if !covers.contains(&cand) {
                covers.push(cand);
            }
        }
    } else if mats.len() == 1 {
        // Cyclic `d_S > 8` LP decomposition (`pk_b3_1270`: `28 = 7 + 7 + 7 + 7`!).
        let mat = &mats[0];
        let mut v_basis: Vec<(u64, u32)> = Vec::new();
        let mut picked: Vec<u64> = Vec::new();

        for bit in 0..d_sec {
            if v_basis.len() == d_sec || picked.len() >= ORB_MAX_TIERS {
                break;
            }
            let e_j = 1u64 << bit;
            let mut rem = e_j;
            for &(r, p) in &v_basis {
                if ((rem >> p) & 1) != 0 {
                    rem ^= r;
                }
            }
            if rem == 0 {
                continue;
            }
            let mp = minimal_poly_vec(mat, e_j, d_sec);
            let factors = factor_small_irreducibles_le8(mp);
            for (fac, deg) in factors {
                if v_basis.len() == d_sec || picked.len() >= ORB_MAX_TIERS {
                    break;
                }
                if deg == 0 || deg > ORB_MAX_TIER_Q {
                    continue;
                }
                let q_poly = poly_div(mp, fac);
                let w = poly_eval_mat(q_poly, mat, e_j);
                if w == 0 {
                    continue;
                }
                // Check if orbit of `w` expands `v_basis` by `1..=8` dims.
                let mut tmp_v = v_basis.clone();
                let mut cur = w;
                let mut added_dim = 0usize;
                for _ in 0..deg {
                    let mut x = cur;
                    for &(r, p) in &tmp_v {
                        if ((x >> p) & 1) != 0 {
                            x ^= r;
                        }
                    }
                    if x != 0 {
                        tmp_v.push((x, x.trailing_zeros()));
                        added_dim += 1;
                    }
                    cur = apply_alpha_mat(mat, cur);
                }
                if (1..=ORB_MAX_TIER_Q).contains(&added_dim) {
                    v_basis = tmp_v;
                    picked.push(w);
                }
            }
        }
        if v_basis.len() == d_sec && !picked.is_empty() && picked.len() <= ORB_MAX_TIERS {
            covers.push(picked);
        }
    }

    covers
}

/// Deterministically mine & zero-trust certify an `OrbitParityBank` for a single sector (`sector_id in 0..=2`),
/// returning BOTH the compact witness `OrbSectorRecord` and certified `OrbitParityBank`.
/// Enforces the honest `min_b (sb_cnt[b] / mb[b]) >= 8.0` Go-gate on `d_S > 8` cyclic LP codes!
pub fn mine_orbit_parity_for_sector(
    code: &CsrCode,
    css_side: u8,
    sector_id: u8,
    cat: Option<&cleanstrip::CleanStripCatalog>,
    params: MineOrbitParams,
) -> Option<(OrbSectorRecord, OrbitParityBank)> {
    let subspace = SectorSubspaceBasis::build(code, sector_id, cat).ok()?;
    let (gen_mask, sel_idx, mats) = discover_sector_preserving_gens(code, &subspace);
    if gen_mask == 0 || sel_idx.is_empty() {
        return None;
    }
    let sel_gens: Vec<&[usize]> = sel_idx.iter().map(|&i| code.generators[i].as_slice()).collect();
    let (block_of, block_sizes) = compute_qubit_blocks(code.n, &sel_gens);
    let cand_covers = discover_candidate_alpha_covers(subspace.d_sec, &mats);
    if cand_covers.is_empty() {
        return None;
    }

    let mut best: Option<(OrbSectorRecord, OrbitParityBank)> = None;
    for (ci, alphas) in cand_covers.iter().enumerate() {
        let mut seeds: Vec<Vec<u32>> = Vec::with_capacity(alphas.len());
        let mut ok = true;
        for (ti, &alpha) in alphas.iter().enumerate() {
            let init_w = subspace.synthesize_from_alpha(alpha);
            // Verify raw physical orbit stays within `ORB_MAX_ORBIT_SIZE` before spending SA steps!
            if expand_orbit_words(init_w.clone(), &sel_gens, code.n).is_err() {
                ok = false;
                break;
            }
            let rng_seed = 0x5733_354F_5242_0001u64
                ^ ((sector_id as u64) << 40)
                ^ ((ci as u64) << 24)
                ^ ((ti as u64) << 8)
                ^ alpha;
            let opt_w = sa_optimize_seed(code, &init_w, &block_of, &block_sizes, params, rng_seed);
            let sites = words_to_sorted_sites(&opt_w, code.n);
            if sites.is_empty() {
                ok = false;
                break;
            }
            seeds.push(sites);
        }
        if !ok {
            continue;
        }
        let rec = OrbSectorRecord {
            sector_id,
            d_sec: subspace.d_sec as u8,
            gen_mask,
            seeds,
        };
        let Ok(bank) = OrbitParityBank::certify_sector_record(&rec, code, css_side, cat) else {
            continue;
        };
        // Honest Go-gate on `d_S > 8` cyclic LP codes (`§3.3`: `min_b (sb_cnt / mb) >= 8.0`)!
        if subspace.d_sec > ORB_MAX_TIER_Q && !bank.meets_min_root_lb(ORB_LP_GO_GATE_MIN_RATIO) {
            continue;
        }
        let is_better = match &best {
            None => true,
            Some((_, prev)) => {
                let lhs = i128::from(bank.root_lb_num) * i128::from(prev.root_lb_den);
                let rhs = i128::from(prev.root_lb_num) * i128::from(bank.root_lb_den);
                if lhs != rhs {
                    lhs > rhs
                } else if bank.buckets.len() != prev.buckets.len() {
                    bank.buckets.len() < prev.buckets.len()
                } else {
                    let s_new: usize = bank.tiers.iter().map(|t| t.n_vecs).sum();
                    let s_old: usize = prev.tiers.iter().map(|t| t.n_vecs).sum();
                    s_new < s_old
                }
            }
        };
        if is_better {
            best = Some((rec, bank));
        }
    }
    best
}

/// Build a multi-sector `OrbWireBundle` (`OFF`, `SecV`, and/or `SecH`) suitable for storing in
/// `PrepCache` `SectionKind::OrbitParityBank = 9` (`< 6 KiB`).
pub fn mine_orbit_parity_bundle(
    code: &CsrCode,
    css_side: u8,
    cat: Option<&cleanstrip::CleanStripCatalog>,
    params: MineOrbitParams,
) -> Option<OrbWireBundle> {
    if code.n == 0 || code.m == 0 || code.stab_basis.rank() == 0 {
        return None;
    }
    let mut sectors = Vec::new();
    // Sector 0 (`OFF`): mine if `d_S <= 8` or cyclic `d_S <= 64` (subject to `>= 8.0` Go-gate).
    if let Some((rec, _)) = mine_orbit_parity_for_sector(code, css_side, 0, None, params) {
        sectors.push(rec);
    }
    // Sectors 1 (`SecV`) & 2 (`SecH`) whenever a certified `CleanStripCatalog` is available.
    if let Some(c) = cat {
        if let Some((rec, _)) = mine_orbit_parity_for_sector(code, css_side, 1, Some(c), params) {
            sectors.push(rec);
        }
        if let Some((rec, _)) = mine_orbit_parity_for_sector(code, css_side, 2, Some(c), params) {
            sectors.push(rec);
        }
    }
    if sectors.is_empty() {
        return None;
    }
    Some(OrbWireBundle {
        css_side,
        n: code.n as u32,
        m: code.m as u32,
        stab_rank: code.stab_basis.rank() as u32,
        sectors,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (`2^n` Exhaustive, Toroidal BB, Tamper, `T=1==T=4`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use qedist_core::algebra::BitVec;
    use qedist_core::code::Sector;
    use qedist_core::lp::SectorProblem;

    fn make_csr_with_gens(
        n: usize,
        hx_rows: &[Vec<usize>],
        hz_rows: &[Vec<usize>],
        gens: Vec<Vec<usize>>,
    ) -> CsrCode {
        let checks: Vec<BitVec> = hx_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let stabilizers: Vec<BitVec> = hz_rows
            .iter()
            .map(|r| BitVec::from_support(n, r).unwrap())
            .collect();
        let problem = SectorProblem {
            label: "orb_test".into(),
            sector: Sector::Z,
            n,
            checks,
            stabilizers,
            anchor_site: 0,
            stripes: Vec::new(),
            fiber: 1,
            period: 1,
            generators: gens,
        };
        CsrCode::from_sector_problem(&problem).unwrap()
    }

    /// Build a `(2 * L * L)` toric code on an `L x L` square torus (`n = 2 L^2`, `d = L`, `k = 2`),
    /// with translation generators `(x+1, y)` and `(x, y+1)`!
    /// Horizontal edges: `0..L^2` (`(x,y) -> x*L + y`); vertical edges: `L^2..2*L^2`.
    fn make_toric_code(l: usize) -> (CsrCode, Vec<u32>, Vec<u32>) {
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| (x % l) * l + (y % l);
        let v_edge = |x: usize, y: usize| l * l + (x % l) * l + (y % l);

        // Star checks (H_X): 4 edges incident to vertex `(x, y)`.
        let mut hx = Vec::with_capacity(l * l);
        // Plaquette stabilizers (H_Z): 4 edges around face `(x, y)`.
        let mut hz = Vec::with_capacity(l * l);
        for x in 0..l {
            for y in 0..l {
                let xm = (x + l - 1) % l;
                let ym = (y + l - 1) % l;
                let mut star = vec![h_edge(x, y), h_edge(xm, y), v_edge(x, y), v_edge(x, ym)];
                star.sort_unstable();
                hx.push(star);
                let mut plaq = vec![
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ];
                plaq.sort_unstable();
                hz.push(plaq);
            }
        }
        // Translation generators `gx: (x,y)->(x+1,y)`, `gy: (x,y)->(x,y+1)`.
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
        // Dual X-logicals (in `ker(H_Z) \ row(H_X)`):
        // `u_h`: horizontal ribbon of vertical edges `(0..L, 0)` (anticommutes with vertical Z-loop!).
        let mut u_h: Vec<u32> = (0..l).map(|x| v_edge(x, 0) as u32).collect();
        u_h.sort_unstable();
        // `u_v`: vertical ribbon of horizontal edges `(0, 0..L)` (anticommutes with horizontal Z-loop!).
        let mut u_v: Vec<u32> = (0..l).map(|y| h_edge(0, y) as u32).collect();
        u_v.sort_unstable();

        let code = make_csr_with_gens(n, &hx, &hz, vec![gx, gy]);
        (code, u_h, u_v)
    }

    #[test]
    fn test_w12c_exhaustive_2n_toric3_phase1_phase2_and_rc_banned() {
        // `L = 3` toric code: `n = 18` qubits, `d = 3`, `k = 2` (`2^18` exhaustive ground truth!).
        // Post-`S2` `build_s2` verifies zero-trust uses unreduced `code.stab_basis.rows()`!
        let (code_raw, _, _) = make_toric_code(3);
        let (code, _) = crate::protocols::s2::build_s2(&code_raw, true);

        let (rec, bank) =
            mine_orbit_parity_for_sector(&code, 0, 0, None, MineOrbitParams::unit_test())
                .expect("toric-3 OFF orbit-parity mine must succeed");
        assert_eq!(bank.d_sec, 2);
        // Pure-translation toric-3: `q = [1, 1]` -> `K = (2^1 - 1) + (2^1 - 1) = 2` exact buckets covering all 3 nonzero classes!
        assert_eq!(bank.buckets.len(), 2);

        // Round-trip `W35ORB01` wire codec!
        let bundle = OrbWireBundle {
            css_side: 0,
            n: code.n as u32,
            m: code.m as u32,
            stab_rank: code.stab_basis.rank() as u32,
            sectors: vec![rec],
        };
        let encoded = bundle.encode_padded_8().unwrap();
        assert_eq!(encoded.len() & 7, 0);
        let dec = OrbitParityBank::decode_and_certify_for_sector(&encoded, &code, 0, 0, None)
            .unwrap()
            .expect("must decode sector 0");
        assert_eq!(dec.identity_sha256, bank.identity_sha256);

        // Precompute ALL nontrivial Z-codewords `c in ker(H_X) \ row(H_Z)` on `n = 18`!
        let mut all_nontrivial: Vec<u32> = Vec::new();
        for mask in 1u32..(1u32 << 18) {
            let mut syn_ok = true;
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (mask >> q) & 1;
                }
                if p != 0 {
                    syn_ok = false;
                    break;
                }
            }
            if syn_ok && code.stab_basis.is_nontrivial_words(&[u64::from(mask)]) {
                all_nontrivial.push(mask);
            }
        }
        assert!(!all_nontrivial.is_empty());

        let mut sc = OrbitParityScratch::default();
        let mut rng: u64 = 0x12C0_2E18_CAFE_BABEu64;
        let mut p1_prunes = 0usize;
        let mut p2_prunes = 0usize;
        let mut total_locks = 0usize;

        for trial in 0..1000 {
            let mut sel = 0u32;
            let mut blk = 0u32;
            for q in 0..18 {
                let r = splitmix64(&mut rng) % 100;
                if r < 12 {
                    sel |= 1u32 << q;
                } else if r < 42 {
                    blk |= 1u32 << q;
                }
            }
            let free = ((1u32 << 18) - 1) & !(sel | blk);
            let mut syn = 0u64;
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= (sel >> q) & 1;
                }
                if p != 0 {
                    syn |= 1u64 << r;
                }
            }
            let eff_b = 1 + ((splitmix64(&mut rng) as usize) % 3);

            // Ground-truth valid completions `x subset free`, `|x| <= eff_b`, `sel | x` nontrivial in `ker(H_X)`!
            let valid_sols: Vec<u32> = all_nontrivial
                .iter()
                .copied()
                .filter(|&c| {
                    (c & sel) == sel
                        && (c & blk) == 0
                        && ((c ^ sel).count_ones() as usize) <= eff_b
                })
                .map(|c| c ^ sel)
                .collect();

            // Inject dirty high bits `>= 18` into `sel` and `free` to test `#295` Guard #2 tail masking!
            let dirty_sel = u64::from(sel) | (0xFFFF_0000_0000_0000u64);
            let dirty_free = u64::from(free) | (0xFFFF_0000_0000_0000u64);
            let p1 = dec.probe_orbit_parity_fast(&[dirty_sel], &[dirty_free], eff_b, &mut sc);
            match p1 {
                OrbitParityFastOutcome::Pruned => {
                    assert!(
                        valid_sols.is_empty(),
                        "UNSOUND Phase-1 PRUNE on trial={trial} eff_b={eff_b}!"
                    );
                    p1_prunes += 1;
                }
                OrbitParityFastOutcome::Survived { can_run_phase2, .. } => {
                    if can_run_phase2 {
                        let p2 = dec.probe_orbit_parity_d2slack_and_locks(
                            &code,
                            &[u64::from(free)],
                            &[syn],
                            eff_b,
                            true,
                            &mut sc,
                        );
                        match p2 {
                            OrbitParityPhase2Outcome::PrunedEmptyOddCheck
                            | OrbitParityPhase2Outcome::PrunedByHom => {
                                assert!(
                                    valid_sols.is_empty(),
                                    "UNSOUND Phase-2 PRUNE on trial={trial} eff_b={eff_b}!"
                                );
                                p2_prunes += 1;
                            }
                            OrbitParityPhase2Outcome::Survived { rc_banned_len } => {
                                assert_eq!(rc_banned_len, sc.rc_banned_glob.len());
                                for &q in &sc.rc_banned_glob {
                                    for &x in &valid_sols {
                                        assert_eq!(
                                            (x >> q) & 1,
                                            0,
                                            "UNSOUND rc_banned q={q} trial={trial}!"
                                        );
                                    }
                                }
                                total_locks += rc_banned_len;
                            }
                        }
                    }
                }
                OrbitParityFastOutcome::Skip => panic!("disjoint sel/free must not skip!"),
            }
        }
        assert!(p1_prunes > 50, "expected Phase-1 prunes, got {p1_prunes}");
        assert!(
            p2_prunes > 50 && total_locks > 10,
            "expected Phase-2 prunes ({p2_prunes}) & rc_banned locks ({total_locks})"
        );
    }

    #[test]
    fn test_w12c_zero_trust_tamper_guards_and_bank_identity_reset() {
        let (code_raw, u_h, u_v) = make_toric_code(3);
        let (code, _) = crate::protocols::s2::build_s2(&code_raw, true);

        // 1. Reject forged non-logical vector (`H_Z * u != 0`, single site `{0}`).
        let bad_hz = OrbSectorRecord {
            sector_id: 0,
            d_sec: 2,
            gen_mask: 0b11,
            seeds: vec![vec![0]],
        };
        assert!(
            OrbitParityBank::certify_sector_record(&bad_hz, &code, 0, None).is_err(),
            "Forged vector failing H_Z * u == 0 MUST be rejected!"
        );

        // 2. Reject incomplete cover (`dim(V_T) = 1 < d_sec = 2`: only `u_h` without `u_v`!).
        let incomplete = OrbSectorRecord {
            sector_id: 0,
            d_sec: 2,
            gen_mask: 0b11,
            seeds: vec![u_h.clone()],
        };
        assert!(
            OrbitParityBank::certify_sector_record(&incomplete, &code, 0, None).is_err(),
            "Incomplete ORB-TIER-COVER (dim=1 < d_sec=2) MUST be rejected!"
        );

        // 3. Valid 2-tier cover `[u_h, u_v]` certifies & rejects non-zero trailing alignment pad (`#298`)!
        let valid_rec = OrbSectorRecord {
            sector_id: 0,
            d_sec: 2,
            gen_mask: 0b11,
            seeds: vec![u_h, u_v],
        };
        let valid_bundle = OrbWireBundle {
            css_side: 0,
            n: code.n as u32,
            m: code.m as u32,
            stab_rank: code.stab_basis.rank() as u32,
            sectors: vec![valid_rec.clone()],
        };
        let mut enc = valid_bundle.encode_padded_8().unwrap();
        let b0 = OrbitParityBank::decode_and_certify_for_sector(&enc, &code, 0, 0, None)
            .unwrap()
            .unwrap();
        // Sector mismatch (`css_side = 1`) rejected!
        assert!(OrbitParityBank::decode_and_certify_for_sector(&enc, &code, 1, 0, None).is_err());
        // `#295` Guard #4: unknown cleanstrip_sector (99) returns `Ok(None)`, never aliases to 0/1!
        assert!(
            OrbitParityBank::decode_and_certify_for_sector(&enc, &code, 0, 99, None)
                .unwrap()
                .is_none()
        );
        // Non-zero trailing alignment pad byte rejected!
        let plen = u32::from_le_bytes(enc[8..12].try_into().unwrap()) as usize;
        if plen < enc.len() {
            enc[plen] = 0x55;
            assert!(
                OrbitParityBank::decode_and_certify_for_sector(&enc, &code, 0, 0, None).is_err(),
                "Non-zero trailing alignment pad byte MUST be rejected!"
            );
        }

        // 4. `#295` Guard #1 & #2: `bank_identity` reset & disjointness fail-open without corrupting scratch!
        let mut sc = OrbitParityScratch::default();
        // Overlap `sel & free != 0` MUST return `Skip` and NOT mutate `saved_selected_words`!
        let skip_res = b0.probe_orbit_parity_fast(&[0b11], &[0b10], 2, &mut sc);
        assert_eq!(skip_res, OrbitParityFastOutcome::Skip);
        assert_eq!(sc.saved_selected_words[0], 0);
        assert_eq!(sc.par[0][0], 0);

        // Pollute `sc.par` with garbage under a different `bank_identity` -> calling `b0` MUST reset cleanly!
        sc.bank_identity = [0xEE; 32];
        sc.saved_selected_words = vec![0xFFFF];
        sc.par[0][0] = 0xDEAD_BEEF;
        let r_reused = b0.probe_orbit_parity_fast(&[0b1], &[0b1111_1111_1111_1111_10], 2, &mut sc);
        let mut sc_fresh = OrbitParityScratch::default();
        let r_fresh =
            b0.probe_orbit_parity_fast(&[0b1], &[0b1111_1111_1111_1111_10], 2, &mut sc_fresh);
        assert_eq!(r_reused, r_fresh);
        assert_eq!(sc.par, sc_fresh.par);
        assert_eq!(sc.bank_identity, b0.identity_sha256);
    }

    #[test]
    fn test_w12c_bb_gross144_secv_sech_zero_lh_leak_and_planted_codeword() {
        // Real BB Gross-144 code (`l=12, m=6`, `n=144`, `k=12`, `d=12`, `SecV` + `SecH` CleanStrip)!
        // Build Gross-144 directly from its canonical polynomials `A = x^3 + y + y^2`, `B = y^3 + x + x^2`.
        let ell = 12usize;
        let emm = 6usize;
        let half = ell * emm;
        let n = 2 * half;
        let idx = |blk: usize, x: usize, y: usize| blk * half + (x % ell) * emm + (y % emm);

        let a_terms = [(3usize, 0usize), (0, 1), (0, 2)];
        let b_terms = [(0usize, 3usize), (1, 0), (2, 0)];
        let mut hx = Vec::with_capacity(half);
        let mut hz = Vec::with_capacity(half);
        for x in 0..ell {
            for y in 0..emm {
                // H_X = [A | B]
                let mut rx = Vec::with_capacity(6);
                for &(dx, dy) in &a_terms {
                    rx.push(idx(0, x + dx, y + dy));
                }
                for &(dx, dy) in &b_terms {
                    rx.push(idx(1, x + dx, y + dy));
                }
                rx.sort_unstable();
                hx.push(rx);
                // H_Z = [B^T | A^T]
                let mut rz = Vec::with_capacity(6);
                for &(dx, dy) in &b_terms {
                    rz.push(idx(0, x + ell - dx, y + emm - dy));
                }
                for &(dx, dy) in &a_terms {
                    rz.push(idx(1, x + ell - dx, y + emm - dy));
                }
                rz.sort_unstable();
                hz.push(rz);
            }
        }
        let mut gx = vec![0usize; n];
        let mut gy = vec![0usize; n];
        for blk in 0..2 {
            for x in 0..ell {
                for y in 0..emm {
                    gx[idx(blk, x, y)] = idx(blk, x + 1, y);
                    gy[idx(blk, x, y)] = idx(blk, x, y + 1);
                }
            }
        }
        let code_raw = make_csr_with_gens(n, &hx, &hz, vec![gx, gy]);
        let (code, _) = crate::protocols::s2::build_s2(&code_raw, true);

        let cat = cleanstrip::CleanStripCatalog::discover_and_certify(&code, 0)
            .expect("Gross-144 CleanStripCatalog must certify");
        // Verify deterministic `SecV` & `SecH` mining (`T=1 == repeat` byte-identical!).
        let bundle1 =
            mine_orbit_parity_bundle(&code, 0, Some(&cat), MineOrbitParams::unit_test())
                .expect("Gross-144 multi-sector W35ORB01 bundle must build");
        let bundle2 =
            mine_orbit_parity_bundle(&code, 0, Some(&cat), MineOrbitParams::unit_test())
                .expect("Gross-144 repeat mine must succeed");
        let bytes1 = bundle1.encode_padded_8().unwrap();
        let bytes2 = bundle2.encode_padded_8().unwrap();
        assert_eq!(bytes1, bytes2, "Deterministic miner MUST be byte-identical!");
        assert!(bytes1.len() < 6144, "W35ORB01 bundle must be < 6 KiB");

        let bank_v = OrbitParityBank::decode_and_certify_for_sector(
            &bytes1,
            &code,
            0,
            cleanstrip::CLEANSTRIP_SECTOR_V,
            Some(&cat),
        )
        .unwrap()
        .expect("SecV bank must certify");
        let bank_h = OrbitParityBank::decode_and_certify_for_sector(
            &bytes1,
            &code,
            0,
            cleanstrip::CLEANSTRIP_SECTOR_H,
            Some(&cat),
        )
        .unwrap()
        .expect("SecH bank must certify");
        // `#295` Guard #4: `HThin` (3) & `HRem` (4) MUST map to `sector_id = 2` (`bank_h`)!
        let bank_hrem = OrbitParityBank::decode_and_certify_for_sector(
            &bytes1,
            &code,
            0,
            cleanstrip::CLEANSTRIP_SECTOR_H_REM,
            Some(&cat),
        )
        .unwrap()
        .expect("HRem must map to SecH bank");
        assert_eq!(bank_hrem.sector_id, 2);
        assert_eq!(bank_hrem.identity_sha256, bank_h.identity_sha256);

        // Zero `L_H` leakage check: injecting an `L_H` seed into `SecV` (`sector_id = 1`) MUST FAIL!
        let h_rec = bundle1
            .sectors
            .iter()
            .find(|s| s.sector_id == 2)
            .expect("SecH record");
        let leaked_v = OrbSectorRecord {
            sector_id: 1,
            d_sec: bank_v.d_sec,
            gen_mask: h_rec.gen_mask,
            seeds: h_rec.seeds.clone(),
        };
        assert!(
            OrbitParityBank::certify_sector_record(&leaked_v, &code, 0, Some(&cat)).is_err(),
            "Injecting SecH seed (L_H component) into SecV MUST be rejected!"
        );

        // Planted-codeword zero-false-prune check (`fp == 0`) on real nontrivial Gross-144 codewords!
        let mut hx_basis = F2Basis::new(n);
        for r in 0..code.m {
            let mut bv = BitVec::zeros(n);
            for &q in code.hr(r) {
                bv.set(q as usize);
            }
            hx_basis.add(bv);
        }
        let ker_hx = hx_basis.kernel_basis();
        let nw = n.div_ceil(64);
        let mw = code.m.div_ceil(64);
        let mut sc = OrbitParityScratch::default();
        let mut tested_v = 0usize;
        let mut tested_h = 0usize;
        for cw in &ker_hx {
            if !code.stab_basis.is_nontrivial(cw) {
                continue;
            }
            let c_words = cw.words();
            let in_v = cat.eval_sector_leaf(c_words, cleanstrip::CLEANSTRIP_SECTOR_V)
                == cleanstrip::SectorLeaf::InSector;
            let in_h = cat.eval_sector_leaf(c_words, cleanstrip::CLEANSTRIP_SECTOR_H)
                == cleanstrip::SectorLeaf::InSector;
            let sites = words_to_sorted_sites(c_words, n);
            let half_k = sites.len() / 2;
            let mut sel = vec![0u64; nw];
            for &q in &sites[..half_k] {
                sel[(q as usize) >> 6] |= 1u64 << ((q as usize) & 63);
            }
            let mut free = vec![!0u64; nw];
            free[nw - 1] &= tail_mask(nw - 1, n);
            for w in 0..nw {
                free[w] &= !sel[w];
            }
            let mut syn = vec![0u64; mw];
            for r in 0..code.m {
                let mut p = 0u32;
                for &q in code.hr(r) {
                    p ^= ((sel[(q as usize) >> 6] >> ((q as usize) & 63)) & 1) as u32;
                }
                if (p & 1) != 0 {
                    syn[r >> 6] |= 1u64 << (r & 63);
                }
            }
            let eff_b = sites.len() - half_k;
            if in_v {
                let p1 = bank_v.probe_orbit_parity_fast(&sel, &free, eff_b, &mut sc);
                assert_ne!(
                    p1,
                    OrbitParityFastOutcome::Pruned,
                    "Planted SecV codeword MUST NEVER be pruned in Phase 1!"
                );
                if let OrbitParityFastOutcome::Survived {
                    can_run_phase2: true,
                    ..
                } = p1
                {
                    let p2 = bank_v.probe_orbit_parity_d2slack_and_locks(
                        &code, &free, &syn, eff_b, true, &mut sc,
                    );
                    assert!(matches!(p2, OrbitParityPhase2Outcome::Survived { .. }));
                    for &q in &sc.rc_banned_glob {
                        assert!(
                            !sites[half_k..].contains(&q),
                            "Planted SecV codeword site MUST NEVER be rc_banned!"
                        );
                    }
                }
                tested_v += 1;
            }
            if in_h {
                let p1 = bank_h.probe_orbit_parity_fast(&sel, &free, eff_b, &mut sc);
                assert_ne!(
                    p1,
                    OrbitParityFastOutcome::Pruned,
                    "Planted SecH codeword MUST NEVER be pruned in Phase 1!"
                );
                if let OrbitParityFastOutcome::Survived {
                    can_run_phase2: true,
                    ..
                } = p1
                {
                    let p2 = bank_h.probe_orbit_parity_d2slack_and_locks(
                        &code, &free, &syn, eff_b, true, &mut sc,
                    );
                    assert!(matches!(p2, OrbitParityPhase2Outcome::Survived { .. }));
                    for &q in &sc.rc_banned_glob {
                        assert!(
                            !sites[half_k..].contains(&q),
                            "Planted SecH codeword site MUST NEVER be rc_banned!"
                        );
                    }
                }
                tested_h += 1;
            }
        }
        assert!(tested_v > 0 && tested_h > 0, "tested_v={tested_v} tested_h={tested_h}");
    }

    /// Wave 36 `[CODE-W3A-1]` Astra Max 6-site counterexample + multi-ISA Pass-2 parity test:
    /// Sites: 0=p, 1=a, 2=r, 3=b, 4=q, 5=d. Checks: {p,a}, {r,b}. Stabilizer: {d}.
    /// Active H dual row: {q} (touches `q` which is NOT in `touched_live_sites = {a,b}`!).
    /// Prefix {p,r}, live {a,b,q}, B=3 => packed gap = 0, load(q) = 1 == min_load => `q` MUST SURVIVE!
    #[test]
    fn w3a1_astra_6site_untouched_site_and_isa_parity() {
        use qedist_core::algebra::BitVec;
        use qedist_core::code::Sector;
        use qedist_core::lp::SectorProblem;

        let prob = SectorProblem {
            label: "astra_6site".into(),
            sector: Sector::Z,
            n: 6,
            checks: vec![
                BitVec::from_support(6, &[0, 1]).unwrap(), // p + a
                BitVec::from_support(6, &[2, 3]).unwrap(), // r + b
            ],
            stabilizers: vec![BitVec::from_support(6, &[5]).unwrap()], // d
            anchor_site: 0,
            stripes: vec![],
            fiber: 0,
            period: 1,
            generators: vec![],
        };
        let code = CsrCode::from_sector_problem(&prob).unwrap();

        // Single-tier bank containing dual row `{q = 4}` (`m_all = 1`, `mb = 1`, `sb_cnt = 1`):
        let mut site_masks = vec![0u64; 6];
        site_masks[4] = 1u64; // site q=4 hits dual vector 0
        let bank = OrbitParityBank {
            identity_sha256: [0xA6; 32],
            n: 6,
            m: 2,
            css_side: 0,
            sector_id: 2,
            d_sec: 1,
            tiers: vec![OrbitTier {
                n_vecs: 1,
                words: 1,
                m_all: 1,
                site_masks,
            }],
            buckets: vec![OrbitBucket {
                tier: 0,
                words: 1,
                sb_off: 0,
                sb_cnt: 1,
                mb: 1,
            }],
            sb_masks: vec![1u64],
            root_lb_num: 1,
            root_lb_den: 1,
        };

        let sel = [ (1u64 << 0) | (1u64 << 2) ]; // prefix {p=0, r=2}
        let live = [ (1u64 << 1) | (1u64 << 3) | (1u64 << 4) ]; // free {a=1, b=3, q=4}
        let syn = [ 0b11u64 ]; // both checks odd!
        let det_isa = crate::simd::detect_isa_level();

        for isa in [
            crate::simd::IsaLevel::Scalar,
            crate::simd::IsaLevel::Avx2,
            det_isa,
        ] {
            let mut sc = OrbitParityScratch::default();
            let p1 = bank.probe_orbit_parity_fast(&sel, &live, 3, &mut sc);
            assert!(matches!(p1, OrbitParityFastOutcome::Survived { can_run_phase2: true, .. }));
            let p2 = bank.probe_orbit_parity_d2slack_and_locks_with_isa(
                &code, &live, &syn, 3, true, &mut sc, isa,
            );
            assert!(matches!(p2, OrbitParityPhase2Outcome::Survived { .. }));
            assert!(
                !sc.rc_banned_glob.contains(&4),
                "Astra 6-site counterexample FAILED: untouched live site q=4 with load 1==min_load was falsely banned under {isa:?}!"
            );
            assert!(sc.rc_banned_glob.is_empty(), "expected 0 banned sites at gap=0, got {:?}", sc.rc_banned_glob);
        }
    }

    #[test]
    fn test_w4_orb_multiword_vpopcntdq_vector_isa_parity() {
        // Astra `#107` seal: exercise >1-word (`words = 8`, 512 dual rows) vector path in
        // `and_popcount_words_with_isa` across Scalar, Avx2, and detected ISA (`Avx512Vpopcntdq`).
        let mut a = [0u64; 8];
        let mut b = [0u64; 8];
        for i in 0..8 {
            a[i] = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((i as u64) + 1) ^ 0xA5A5_5A5A_F0F0_0F0Fu64;
            b[i] = 0xBF58_476D_1CE4_E5B9u64.wrapping_mul((i as u64) + 3) ^ 0x5555_AAAA_3333_CCCCu64;
        }
        let ref_pop: u32 = a.iter().zip(b.iter()).map(|(&x, &y)| (x & y).count_ones()).sum();
        let det = crate::simd::detect_isa_level();
        for isa in [
            crate::simd::IsaLevel::Scalar,
            crate::simd::IsaLevel::Popcnt,
            crate::simd::IsaLevel::PopcntBmi2,
            crate::simd::IsaLevel::Avx2,
            det,
        ] {
            let got = crate::simd::and_popcount_words_with_isa(&a, &b, isa);
            assert_eq!(got, ref_pop, "multi-word ORB popcount mismatch under {isa:?}");
        }
    }
}
