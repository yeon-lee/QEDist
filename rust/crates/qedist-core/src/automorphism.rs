//! Protocol `A2`: Pure-Rust Tanner-Graph Automorphism (`A2a`) & Sector-Exchange (`A2b`) Discovery.
//!
//! Features:
//! - Hopcroft-style $O(|E|\log|V|)$ equitable partition refinement (`bliss`/McKay flat arrays).
//! - Bottom-up BSGS individualization-refinement with MCR orbit pruning (`max_time_ms = 50`,
//!   `max_refine_nodes = 4096`, zero external dependencies, 100% static musl-portable).
//! - Optional low-weight row-space enrichment for tiny basis-reduced codes (`n <= 32, m' <= 12`).
//! - **Zero-trust GF(2) Verification Gate**: every emitted generator is verified via
//!   `validate_generators` (Theorem `A2.1`), and every sector-exchange permutation is verified
//!   via `same_span` on both `H_X` and `H_Z` (Theorem `A2.2`).
//! - Exports `wl_qubit_cells()` for Stage 2 of Protocol `A5`.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::algebra::{BitVec, F2Basis};
use crate::code::{CSSCode, Sector};
use crate::symmetry::{validate_generators, validate_permutation};

/// Configuration limits for bounded automorphism / isomorphism search.
#[derive(Clone, Copy, Debug)]
pub struct AutoConfig {
    pub max_time_ms: u64,
    pub max_refine_nodes: usize,
    pub enable_small_enrichment: bool,
    /// Whether to run `A2b` sector-exchange isomorphism search (skip on single-sector runs!).
    pub discover_exchange: bool,
    /// Dedicated `A2b` sector-exchange wall budget (`W8-A2`, `Cond W8-A2-1..3`, decoupled from `A2a`!).
    pub exchange_time_ms: u64,
    /// Dedicated `A2b` refinement node budget (`W8-A2`).
    pub exchange_refine_nodes: usize,
    /// Addendum 18c (`W26-SymCanon`): startup basis-hidden symmetry canonicalization + clock-free
    /// deterministic `A2a`/`A2b` work budgets (`Cond W21-SHARD-1`, `false` on legacy/flags-off).
    pub w26_sym_canon: bool,
    /// `W27-BK`: clock-free deterministic `A2a`/`A2b` refinement budgets on the raw Tanner graph
    /// (`true` under `w27-*`, `--shard`, and `--checkpoint`/`--resume`; `false` on unsharded `w25d-final`).
    pub clock_free: bool,
}

impl Default for AutoConfig {
    fn default() -> Self {
        Self {
            max_time_ms: 60,
            max_refine_nodes: 2048,
            enable_small_enrichment: true,
            discover_exchange: true,
            exchange_time_ms: 150,
            exchange_refine_nodes: 4096,
            w26_sym_canon: false,
            clock_free: false,
        }
    }
}

/// Zero-regret adaptive `A2` budget (`#84` #1 + `#87` #1 + `#122` §12.1 + `W8-A2` `#336`):
/// - Declared symmetry: `20ms / 512` (`50ms / 1024` for `n >= 2000`, e.g., `ls_*`/`nm_p83`).
/// - Unsymmetrized: `60ms / 2048` (`150ms / 4096` for `n >= 700`, `300ms / 4096` for `n >= 900`).
/// - Decoupled `A2b` budget (`W8-A2` + `CODE-W5-AM1`): widened for large-`n` two-hub exchange!
pub fn adaptive_auto_config(code: &CSSCode, discover_exchange: bool) -> AutoConfig {
    let run_ex = discover_exchange && code.sector_exchange.is_none();
    let (exchange_time_ms, exchange_refine_nodes) = if run_ex {
        if code.n >= 900 {
            (1500, 4096)
        } else {
            (500, 4096)
        }
    } else {
        (0, 0)
    };
    let has_declared = code.cyclic_period > 1 || !code.symmetry_generators.is_empty();
    if has_declared {
        let (max_time_ms, max_refine_nodes) = if code.n >= 2000 {
            (50, 1024)
        } else {
            (20, 512)
        };
        AutoConfig {
            max_time_ms,
            max_refine_nodes,
            enable_small_enrichment: true,
            discover_exchange,
            exchange_time_ms,
            exchange_refine_nodes,
            w26_sym_canon: false,
            clock_free: false,
        }
    } else {
        let (max_time_ms, max_refine_nodes) = if code.n >= 900 {
            (300, code.n.max(4096))
        } else if code.n >= 700 || code.n <= 420 {
            (150, 4096)
        } else {
            (60, 2048)
        };
        AutoConfig {
            max_time_ms,
            max_refine_nodes,
            enable_small_enrichment: true,
            discover_exchange,
            exchange_time_ms,
            exchange_refine_nodes,
            w26_sym_canon: false,
            clock_free: false,
        }
    }
}

/// Verification mode of a physical qubit `X <-> Z` sector-exchange certificate (`CODE-W5-AM1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectorExchangeMode {
    /// Exact original-row bijections preserving empty and duplicate row multiplicities:
    /// `hx[i].permute(qubit_perm) == hz[x_to_z[i]]` and `hz[j].permute(qubit_perm) == hx[z_to_x[j]]`.
    RawRowMap {
        x_to_z: Vec<usize>,
        z_to_x: Vec<usize>,
    },
    /// Full GF(2) row-space equality in both directions using the same physical qubit permutation:
    /// `span(hx.permute(qubit_perm)) == span(hz)` and `span(hz.permute(qubit_perm)) == span(hx)`.
    RowSpaceSpan,
}

impl SectorExchangeMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RawRowMap { .. } => "raw_row_map",
            Self::RowSpaceSpan => "row_space_span",
        }
    }
}

/// Direction of applying a verified physical qubit sector-exchange permutation `tau`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeDirection {
    /// Apply forward permutation `q -> tau[q]`.
    Forward,
    /// Apply inverse permutation `q -> tau^{-1}[q]`.
    Inverse,
}

impl ExchangeDirection {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Inverse => "inverse",
        }
    }

    pub fn as_u8(&self) -> u8 {
        match self {
            Self::Forward => 1,
            Self::Inverse => 2,
        }
    }
}

/// Independently verifiable physical `X <-> Z` sector-exchange certificate (`CODE-W5-AM1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectorExchangeCert {
    pub qubit_perm: Vec<usize>,
    pub mode: SectorExchangeMode,
    pub digest_sha256: [u8; 32],
}

impl SectorExchangeCert {
    pub fn compute_digest(qubit_perm: &[usize], mode: &SectorExchangeMode) -> [u8; 32] {
        let mut buf = Vec::with_capacity(64 + qubit_perm.len() * 4);
        buf.extend_from_slice(b"QEDIST-EXCH-V1\0");
        buf.extend_from_slice(&(qubit_perm.len() as u64).to_le_bytes());
        for &q in qubit_perm {
            buf.extend_from_slice(&(q as u64).to_le_bytes());
        }
        match mode {
            SectorExchangeMode::RawRowMap { x_to_z, z_to_x } => {
                buf.push(1);
                buf.extend_from_slice(&(x_to_z.len() as u64).to_le_bytes());
                for &r in x_to_z {
                    buf.extend_from_slice(&(r as u64).to_le_bytes());
                }
                buf.extend_from_slice(&(z_to_x.len() as u64).to_le_bytes());
                for &r in z_to_x {
                    buf.extend_from_slice(&(r as u64).to_le_bytes());
                }
            }
            SectorExchangeMode::RowSpaceSpan => {
                buf.push(2);
            }
        }
        sha256_bytes(&buf)
    }

    pub fn new_raw(qubit_perm: Vec<usize>, x_to_z: Vec<usize>, z_to_x: Vec<usize>) -> Self {
        let mode = SectorExchangeMode::RawRowMap { x_to_z, z_to_x };
        let digest_sha256 = Self::compute_digest(&qubit_perm, &mode);
        Self {
            qubit_perm,
            mode,
            digest_sha256,
        }
    }

    pub fn new_span(qubit_perm: Vec<usize>) -> Self {
        let mode = SectorExchangeMode::RowSpaceSpan;
        let digest_sha256 = Self::compute_digest(&qubit_perm, &mode);
        Self {
            qubit_perm,
            mode,
            digest_sha256,
        }
    }

    pub fn digest_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.digest_sha256 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    pub fn inverse_qubit_perm(&self) -> Option<Vec<usize>> {
        let n = self.qubit_perm.len();
        if validate_permutation(&self.qubit_perm, n, "sector_exchange").is_err() {
            return None;
        }
        let mut inv = vec![0usize; n];
        for (i, &img) in self.qubit_perm.iter().enumerate() {
            inv[img] = i;
        }
        Some(inv)
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external dependencies, musl-portable).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, &val) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

/// Verified discovery output from `A2a` + `A2b`.
#[derive(Clone, Debug)]
pub struct DiscoveredSymmetry {
    /// Verified qubit permutation generators (union of existing + newly discovered, deduplicated).
    pub generators: Vec<Vec<usize>>,
    /// Number of newly discovered generators from `A2a`.
    pub new_generators: usize,
    /// Verified sector-exchange permutation `tau` (`tau(row(H_X)) = row(H_Z)` and vice versa).
    pub sector_exchange: Option<Vec<usize>>,
    /// Full independently verified sector-exchange certificate (`CODE-W5-AM1`).
    pub sector_exchange_cert: Option<SectorExchangeCert>,
    /// Whether `sector_exchange` was newly discovered by `A2b`.
    pub discovered_exchange: bool,
    /// Elapsed discovery time in seconds.
    pub elapsed_s: f64,
}

/// Compact flat-CSR Tanner graph on `nv = n + m_x + m_z` vertices:
/// `0..n` = qubits, `n..n+m_x` = unique nonzero X checks, `n+m_x..nv` = unique nonzero Z checks.
struct TannerGraph {
    n: usize,
    mx: usize,
    mz: usize,
    nv: usize,
    adj_off: Vec<u32>,
    adj: Vec<u32>,
}

impl TannerGraph {
    fn from_code(code: &CSSCode, enable_small_enrichment: bool) -> Self {
        let mut hx_rows = dedup_nonzero(&code.hx);
        let mut hz_rows = dedup_nonzero(&code.hz);

        // Optional low-weight row-space enrichment for tiny basis-reduced codes (e.g. Steane [[7,1,3]]).
        if enable_small_enrichment && code.n <= 32 {
            if !hx_rows.is_empty() && hx_rows.len() <= 12 {
                hx_rows = enrich_small_rows(code.n, &hx_rows);
            }
            if !hz_rows.is_empty() && hz_rows.len() <= 12 {
                hz_rows = enrich_small_rows(code.n, &hz_rows);
            }
        }
        Self::from_dedup_rows(code.n, &hx_rows, &hz_rows)
    }

    fn from_dedup_rows(n: usize, hx_rows: &[BitVec], hz_rows: &[BitVec]) -> Self {
        let mx = hx_rows.len();
        let mz = hz_rows.len();
        let nv = n + mx + mz;

        let mut deg = vec![0u32; nv];
        let mut x_sups = Vec::with_capacity(mx);
        for (i, r) in hx_rows.iter().enumerate() {
            let sup = r.support();
            deg[n + i] = sup.len() as u32;
            for &q in &sup {
                deg[q] += 1;
            }
            x_sups.push(sup);
        }
        let mut z_sups = Vec::with_capacity(mz);
        for (i, r) in hz_rows.iter().enumerate() {
            let sup = r.support();
            deg[n + mx + i] = sup.len() as u32;
            for &q in &sup {
                deg[q] += 1;
            }
            z_sups.push(sup);
        }

        let mut adj_off = Vec::with_capacity(nv + 1);
        let mut total = 0u32;
        for &d in &deg {
            adj_off.push(total);
            total += d;
        }
        adj_off.push(total);

        let mut adj = vec![0u32; total as usize];
        let mut cur = adj_off[..nv].to_vec();
        for (i, sup) in x_sups.iter().enumerate() {
            let cv = (n + i) as u32;
            for &q in sup {
                adj[cur[cv as usize] as usize] = q as u32;
                cur[cv as usize] += 1;
                adj[cur[q] as usize] = cv;
                cur[q] += 1;
            }
        }
        for (i, sup) in z_sups.iter().enumerate() {
            let cv = (n + mx + i) as u32;
            for &q in sup {
                adj[cur[cv as usize] as usize] = q as u32;
                cur[cv as usize] += 1;
                adj[cur[q] as usize] = cv;
                cur[q] += 1;
            }
        }
        // Sort neighbor lists so exact adjacency check is O(deg log deg) or binary search.
        for v in 0..nv {
            let s = adj_off[v] as usize;
            let e = adj_off[v + 1] as usize;
            adj[s..e].sort_unstable();
        }

        Self {
            n,
            mx,
            mz,
            nv,
            adj_off,
            adj,
        }
    }

    /// Build a two-hub colored Tanner graph (`CODE-W5-AM1`) on `nv = n + mx + mz + 2` vertices:
    /// - `0..n` = qubits
    /// - `n..n+mx` = X checks (each connected to its qubits AND to `hub_x = n + mx + mz`)
    /// - `n+mx..n+mx+mz` = Z checks (each connected to its qubits AND to `hub_z = n + mx + mz + 1`)
    fn from_two_hub_rows(n: usize, hx_rows: &[BitVec], hz_rows: &[BitVec]) -> Self {
        let mx = hx_rows.len();
        let mz = hz_rows.len();
        let hub_x = n + mx + mz;
        let hub_z = hub_x + 1;
        let nv = hub_z + 1;

        let mut deg = vec![0u32; nv];
        let mut x_sups = Vec::with_capacity(mx);
        for (i, r) in hx_rows.iter().enumerate() {
            let sup = r.support();
            deg[n + i] = (sup.len() + 1) as u32;
            deg[hub_x] += 1;
            for &q in &sup {
                deg[q] += 1;
            }
            x_sups.push(sup);
        }
        let mut z_sups = Vec::with_capacity(mz);
        for (i, r) in hz_rows.iter().enumerate() {
            let sup = r.support();
            deg[n + mx + i] = (sup.len() + 1) as u32;
            deg[hub_z] += 1;
            for &q in &sup {
                deg[q] += 1;
            }
            z_sups.push(sup);
        }

        let mut adj_off = Vec::with_capacity(nv + 1);
        let mut total = 0u32;
        for &d in &deg {
            adj_off.push(total);
            total += d;
        }
        adj_off.push(total);

        let mut adj = vec![0u32; total as usize];
        let mut cur = adj_off[..nv].to_vec();
        for (i, sup) in x_sups.iter().enumerate() {
            let cv = (n + i) as u32;
            for &q in sup {
                adj[cur[cv as usize] as usize] = q as u32;
                cur[cv as usize] += 1;
                adj[cur[q] as usize] = cv;
                cur[q] += 1;
            }
            adj[cur[cv as usize] as usize] = hub_x as u32;
            cur[cv as usize] += 1;
            adj[cur[hub_x] as usize] = cv;
            cur[hub_x] += 1;
        }
        for (i, sup) in z_sups.iter().enumerate() {
            let cv = (n + mx + i) as u32;
            for &q in sup {
                adj[cur[cv as usize] as usize] = q as u32;
                cur[cv as usize] += 1;
                adj[cur[q] as usize] = cv;
                cur[q] += 1;
            }
            adj[cur[cv as usize] as usize] = hub_z as u32;
            cur[cv as usize] += 1;
            adj[cur[hub_z] as usize] = cv;
            cur[hub_z] += 1;
        }
        for v in 0..nv {
            let s = adj_off[v] as usize;
            let e = adj_off[v + 1] as usize;
            adj[s..e].sort_unstable();
        }
        Self {
            n,
            mx,
            mz,
            nv,
            adj_off,
            adj,
        }
    }

    #[inline(always)]
    fn neighbors(&self, v: usize) -> &[u32] {
        let s = self.adj_off[v] as usize;
        let e = self.adj_off[v + 1] as usize;
        &self.adj[s..e]
    }

    /// Verify in O(|E| log deg) that vertex bijection `perm` is an exact graph isomorphism.
    fn is_automorphism(&self, perm: &[u32]) -> bool {
        self.is_isomorphism(self, perm)
    }

    /// Verify in O(|E| log deg) that `perm: V(self) -> V(other)` is an exact graph isomorphism.
    fn is_isomorphism(&self, other: &TannerGraph, perm: &[u32]) -> bool {
        if perm.len() != self.nv
            || self.nv != other.nv
            || self.n != other.n
            || self.mx != other.mx
            || self.mz != other.mz
        {
            return false;
        }
        for u in 0..self.nv {
            let pu = perm[u] as usize;
            let nu = self.neighbors(u);
            let npu = other.neighbors(pu);
            if nu.len() != npu.len() {
                return false;
            }
            for &v in nu {
                let pv = perm[v as usize];
                if npu.binary_search(&pv).is_err() {
                    return false;
                }
            }
        }
        true
    }
}

fn dedup_nonzero(rows: &[BitVec]) -> Vec<BitVec> {
    let mut seen: HashSet<BitVec> = HashSet::with_capacity(rows.len());
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        if !r.is_zero() && seen.insert(r.clone()) {
            out.push(r.clone());
        }
    }
    out
}

fn enrich_small_rows(n: usize, rows: &[BitVec]) -> Vec<BitVec> {
    let basis = F2Basis::from_rows(n, rows);
    let r = basis.rank();
    if r == 0 || r > 12 {
        return rows.to_vec();
    }
    let max_wt = rows.iter().map(|v| v.weight()).max().unwrap_or(0);
    let b_rows = basis.rows();
    let mut seen: HashSet<BitVec> = HashSet::new();
    let mut out = Vec::new();
    // Enumerate all 2^r - 1 combinations, keeping words of weight <= max_wt.
    let mut cur = BitVec::zeros(n);
    let total = 1usize << r;
    let mut prev_gray = 0usize;
    for step in 1..total {
        let gray = step ^ (step >> 1);
        let diff = gray ^ prev_gray;
        let bit = diff.trailing_zeros() as usize;
        prev_gray = gray;
        cur.xor_assign(&b_rows[bit]);
        if cur.weight() <= max_wt && seen.insert(cur.clone()) {
            out.push(cur.clone());
        }
    }
    if out.len() <= 256 {
        out
    } else {
        rows.to_vec()
    }
}

const W26_MAX_CANON_WEIGHT: usize = 16;
const W26_EXACT_MAX_RANK: usize = 15;
const W26_MAX_EXACT_ROWS: usize = 1024;
const W26_MAX_CANON_ROWS: usize = 2048;
const W26_MAX_CANON_EDGES: usize = 32_768;
const W26_MAX_COMPONENT_EXTRAS: usize = 64;
const W26_MAX_PAIR_INCIDENCES: usize = 250_000;
const W26_MAX_TRIPLE_ROWS: usize = 512;
const W26_MAX_HUB_TRIPLES: usize = 50_000;
const W26_MAX_BASE_WORK: u64 = 600_000;
const W26_MAX_A2A_WORK: u64 = 500_000;

#[inline]
fn cmp_canonical_row(a: &BitVec, b: &BitVec) -> std::cmp::Ordering {
    a.weight()
        .cmp(&b.weight())
        .then_with(|| a.words().cmp(b.words()))
}

fn sort_dedup_canonical(rows: &mut Vec<BitVec>) {
    rows.retain(|r| !r.is_zero());
    rows.sort_unstable_by(cmp_canonical_row);
    rows.dedup();
}

/// Exact basis-independent minimal-spanning-weight canonicalization for `rank <= 15`
/// (`Theorem W26-SymCanon.1`, `out_w26_sym_canon:86-154` + pre-materialization edge cap).
fn exact_sector_rows_w26(n: usize, basis: &F2Basis) -> Option<Vec<BitVec>> {
    let rank = basis.rank();
    if rank == 0 {
        return Some(Vec::new());
    }
    if rank > W26_EXACT_MAX_RANK {
        return None;
    }

    let basis_rows = basis.rows();
    let total = 1usize << rank;
    let mut weighted_masks: Vec<(usize, usize)> = Vec::with_capacity(total - 1);
    let mut row = BitVec::zeros(n);

    for step in 1..total {
        let changed_bit = step.trailing_zeros() as usize;
        row.xor_assign(&basis_rows[changed_bit]);
        let gray = step ^ (step >> 1);
        weighted_masks.push((row.weight(), gray));
    }
    weighted_masks.sort_unstable();

    let mut pivots = [0usize; W26_EXACT_MAX_RANK];
    let mut span_rank = 0usize;
    let mut threshold = None;

    for &(weight, mut mask) in &weighted_masks {
        while mask != 0 {
            let pivot = mask.trailing_zeros() as usize;
            if pivots[pivot] == 0 {
                pivots[pivot] = mask;
                span_rank += 1;
                break;
            }
            mask ^= pivots[pivot];
        }
        if span_rank == rank {
            threshold = Some(weight);
            break;
        }
    }

    let threshold = threshold?;
    let count = weighted_masks.partition_point(|&(weight, _)| weight <= threshold);
    if count > W26_MAX_EXACT_ROWS {
        return None;
    }
    weighted_masks[..count]
        .iter()
        .try_fold(W26_MAX_CANON_EDGES, |left, &(w, _)| left.checked_sub(w))?;

    let mut rows: Vec<(usize, BitVec)> = Vec::with_capacity(count);
    let mut row = BitVec::zeros(n);
    for step in 1..total {
        let changed_bit = step.trailing_zeros() as usize;
        row.xor_assign(&basis_rows[changed_bit]);
        let weight = row.weight();
        if weight <= threshold {
            rows.push((weight, row.clone()));
        }
    }

    rows.sort_unstable_by(|(wa, a), (wb, b)| {
        wa.cmp(wb).then_with(|| a.words().cmp(b.words()))
    });
    Some(rows.into_iter().map(|(_, r)| r).collect())
}

/// Merge genuinely new candidates in `1..=w_cap` using whole-weight-shell prefix acceptance
/// so coordinate-permutation & sector-exchange equivariance hold even if higher shells overflow.
fn merge_candidates_by_weight_prefix(
    rows: &mut Vec<BitVec>,
    mut cands: Vec<BitVec>,
    w_cap: usize,
    max_rows: usize,
    max_edges: usize,
) -> usize {
    cands.retain(|r| {
        let w = r.weight();
        w >= 1 && w <= w_cap && rows.binary_search_by(|probe| cmp_canonical_row(probe, r)).is_err()
    });
    if cands.is_empty() {
        return 0;
    }
    sort_dedup_canonical(&mut cands);
    cands.retain(|r| rows.binary_search_by(|probe| cmp_canonical_row(probe, r)).is_err());
    if cands.is_empty() {
        return 0;
    }

    let cur_rows = rows.len();
    let cur_edges: usize = rows.iter().map(BitVec::weight).sum();
    if cur_rows >= max_rows || cur_edges >= max_edges {
        return 0;
    }

    let mut accept_len = 0usize;
    let mut idx = 0usize;
    let mut running_rows = cur_rows;
    let mut running_edges = cur_edges;

    while idx < cands.len() {
        let w = cands[idx].weight();
        let shell_start = idx;
        while idx < cands.len() && cands[idx].weight() == w {
            idx += 1;
        }
        let shell_cnt = idx - shell_start;
        let shell_edges = shell_cnt.saturating_mul(w);
        if running_rows.saturating_add(shell_cnt) <= max_rows
            && running_edges.saturating_add(shell_edges) <= max_edges
        {
            running_rows += shell_cnt;
            running_edges += shell_edges;
            accept_len = idx;
        } else {
            break;
        }
    }

    if accept_len == 0 {
        return 0;
    }
    rows.extend(cands.into_iter().take(accept_len));
    sort_dedup_canonical(rows);
    accept_len
}

/// Enumerate connected-component XOR sums (`1 <= wt <= w_cap`) on the overlap graph of `subset`
/// where two rows are adjacent iff they share at least `min_overlap` qubits.
fn collect_overlap_component_sums(
    n: usize,
    subset: &[&BitVec],
    min_overlap: usize,
    w_cap: usize,
    out: &mut Vec<BitVec>,
) {
    let m = subset.len();
    if m == 0 {
        return;
    }
    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, r) in subset.iter().enumerate() {
        let sup = r.support();
        for &q in &sup {
            inc[q].push(i as u32);
        }
        sups.push(sup);
    }

    if min_overlap >= 2 {
        let mut pair_inc = 0usize;
        for list in &inc {
            let d = list.len();
            pair_inc = pair_inc.saturating_add(d.saturating_mul(d.saturating_sub(1)) / 2);
            if pair_inc > W26_MAX_PAIR_INCIDENCES {
                return;
            }
        }
    }

    let mut visited = vec![false; m];
    let mut qubit_used = vec![false; n];
    let mut ov_cnt = if min_overlap >= 2 {
        vec![0u16; m]
    } else {
        Vec::new()
    };
    let mut touched: Vec<u32> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();

    for start in 0..m {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp_xor = BitVec::zeros(n);
        let mut comp_size = 0usize;

        while let Some(u) = queue.pop() {
            comp_xor.xor_assign(subset[u]);
            comp_size += 1;
            if min_overlap <= 1 {
                for &q in &sups[u] {
                    if !qubit_used[q] {
                        qubit_used[q] = true;
                        for &v_u32 in &inc[q] {
                            let v = v_u32 as usize;
                            if !visited[v] {
                                visited[v] = true;
                                queue.push(v);
                            }
                        }
                    }
                }
            } else {
                touched.clear();
                for &q in &sups[u] {
                    for &v_u32 in &inc[q] {
                        let v = v_u32 as usize;
                        if !visited[v] {
                            if ov_cnt[v] == 0 {
                                touched.push(v_u32);
                            }
                            ov_cnt[v] = ov_cnt[v].saturating_add(1);
                        }
                    }
                }
                for &v_u32 in &touched {
                    let v = v_u32 as usize;
                    let cnt = ov_cnt[v] as usize;
                    ov_cnt[v] = 0;
                    if cnt >= min_overlap && !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
        }

        if comp_size >= 2 {
            let wt = comp_xor.weight();
            if (1..=w_cap).contains(&wt) {
                out.push(comp_xor);
            }
        }
    }
}

/// Step 1 (`O(|E|)`): recover missing checks via component sums (raw `>=1`, raw `>=2`, strict
/// interior `deg1 == 0`, and non-private core `2 * deg1 <= wt` fixing `out_w26_sym_canon:36-48`)
/// plus GF(2)-verified coordinate-equivariant degree-shell indicators (`basis.contains`).
fn recover_component_and_degree_checks_w26(
    n: usize,
    rows: &mut Vec<BitVec>,
    basis: &F2Basis,
    w_cap: usize,
) {
    if rows.is_empty() {
        return;
    }
    let mut deg = vec![0u32; n];
    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(rows.len());
    let mut global_xor = BitVec::zeros(n);
    for r in rows.iter() {
        global_xor.xor_assign(r);
        let sup = r.support();
        for &q in &sup {
            deg[q] += 1;
        }
        sups.push(sup);
    }

    let mut cands: Vec<BitVec> = Vec::new();
    let gw = global_xor.weight();
    if (1..=w_cap).contains(&gw) {
        cands.push(global_xor.clone());
    }

    let mut active_comp = BitVec::zeros(n);
    let mut even_pos = BitVec::zeros(n);
    let mut deg_counts = [0usize; W26_MAX_CANON_WEIGHT + 1];
    for (q, &d) in deg.iter().enumerate() {
        if d > 0 {
            if !global_xor.get(q) {
                active_comp.set(q);
            }
            if (d & 1) == 0 {
                even_pos.set(q);
            }
            let du = d as usize;
            if du <= W26_MAX_CANON_WEIGHT {
                deg_counts[du] += 1;
            }
        }
    }
    for cand in [active_comp, even_pos] {
        let w = cand.weight();
        if (1..=w_cap).contains(&w) && basis.contains(&cand) {
            cands.push(cand);
        }
    }
    for d_shell in 1..=W26_MAX_CANON_WEIGHT {
        if (1..=w_cap).contains(&deg_counts[d_shell]) {
            let mut shell_vec = BitVec::zeros(n);
            for (q, &d) in deg.iter().enumerate() {
                if d as usize == d_shell {
                    shell_vec.set(q);
                }
            }
            if basis.contains(&shell_vec) {
                cands.push(shell_vec);
            }
        }
    }

    let all_refs: Vec<&BitVec> = rows.iter().collect();
    collect_overlap_component_sums(n, &all_refs, 1, w_cap, &mut cands);
    collect_overlap_component_sums(n, &all_refs, 2, w_cap, &mut cands);

    let mut strict_interior: Vec<&BitVec> = Vec::new();
    let mut non_private_core: Vec<&BitVec> = Vec::new();
    for (r, sup) in rows.iter().zip(sups.iter()) {
        let deg1_cnt = sup.iter().filter(|&&q| deg[q] == 1).count();
        if deg1_cnt == 0 {
            strict_interior.push(r);
        }
        if 2 * deg1_cnt <= sup.len() {
            non_private_core.push(r);
        }
    }
    if strict_interior.len() >= 2 && strict_interior.len() < rows.len() {
        collect_overlap_component_sums(n, &strict_interior, 1, w_cap, &mut cands);
    }
    if non_private_core.len() >= 2 && non_private_core.len() < rows.len() {
        collect_overlap_component_sums(n, &non_private_core, 1, w_cap, &mut cands);
    }

    let cur_edges: usize = rows.iter().map(BitVec::weight).sum();
    let max_rows = rows
        .len()
        .saturating_add(W26_MAX_COMPONENT_EXTRAS)
        .max(W26_MAX_CANON_ROWS);
    let max_edges = cur_edges
        .saturating_add(W26_MAX_COMPONENT_EXTRAS * W26_MAX_CANON_WEIGHT)
        .max(W26_MAX_CANON_EDGES);
    merge_candidates_by_weight_prefix(rows, cands, w_cap, max_rows, max_edges);
}

#[inline]
fn xor_weight(a: &[u64], b: &[u64]) -> usize {
    let mut wt = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        wt += (x ^ y).count_ones() as usize;
    }
    wt
}

struct BoundedW26Cands<'a> {
    rows: &'a [BitVec],
    buckets: [HashSet<BitVec>; W26_MAX_CANON_WEIGHT + 1],
    count: usize,
    ceiling: usize,
    row_room: usize,
    edge_room: usize,
    edges: usize,
}

impl<'a> BoundedW26Cands<'a> {
    fn new(rows: &'a [BitVec], w_cap: usize, cur_edges: usize) -> Self {
        let row_room = W26_MAX_CANON_ROWS.saturating_sub(rows.len());
        let edge_room = W26_MAX_CANON_EDGES.saturating_sub(cur_edges);
        let ceiling = if row_room == 0 || edge_room == 0 {
            0
        } else {
            w_cap.min(W26_MAX_CANON_WEIGHT).min(edge_room)
        };
        Self {
            rows,
            buckets: core::array::from_fn(|_| HashSet::new()),
            count: 0,
            ceiling,
            row_room,
            edge_room,
            edges: 0,
        }
    }

    #[inline]
    fn push(&mut self, row: BitVec) {
        let w = row.weight();
        if w == 0 || w > self.ceiling {
            return;
        }
        if self.buckets[w].contains(&row) {
            return;
        }
        if self
            .rows
            .binary_search_by(|r| cmp_canonical_row(r, &row))
            .is_ok()
        {
            return;
        }
        self.buckets[w].insert(row);
        self.count += 1;
        self.edges += w;

        while self.count > self.row_room || self.edges > self.edge_room {
            let mut h = self.ceiling;
            while h > 0 && self.buckets[h].is_empty() {
                h -= 1;
            }
            debug_assert!(h > 0);
            let dropped = self.buckets[h].len();
            self.buckets[h].clear();
            self.count -= dropped;
            self.edges -= dropped * h;
            self.ceiling = h - 1;
        }
    }

    fn into_sorted_vec(self) -> Vec<BitVec> {
        let mut out = Vec::with_capacity(self.count);
        for bucket in self.buckets {
            if !bucket.is_empty() {
                let start = out.len();
                out.extend(bucket);
                out[start..].sort_unstable_by(cmp_canonical_row);
            }
        }
        out
    }
}

/// Step 2: Hub-centered connected 3-row stratum (`b ^ u ^ v` for `u < v` in `N(b)`).
fn expand_hub_triple_stratum_w26(n: usize, rows: &mut Vec<BitVec>, w_cap: usize) -> usize {
    let m = rows.len();
    if m < 3 || m > W26_MAX_TRIPLE_ROWS {
        return 0;
    }
    let cur_edges: usize = rows.iter().map(BitVec::weight).sum();
    if cur_edges > W26_MAX_CANON_EDGES {
        return 0;
    }

    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, r) in rows.iter().enumerate() {
        let sup = r.support();
        for &q in &sup {
            inc[q].push(i as u32);
        }
        sups.push(sup);
    }

    let mut pair_inc = 0usize;
    for list in &inc {
        let d = list.len();
        pair_inc = pair_inc.saturating_add(d.saturating_mul(d.saturating_sub(1)) / 2);
        if pair_inc > W26_MAX_PAIR_INCIDENCES {
            return 0;
        }
    }

    let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); m];
    let mut seen = vec![0u32; m];
    let mut hub_triples = 0usize;
    for b in 0..m {
        let epoch = (b + 1) as u32;
        seen[b] = epoch;
        for &q in &sups[b] {
            for &u_u32 in &inc[q] {
                let u = u_u32 as usize;
                if seen[u] != epoch {
                    seen[u] = epoch;
                    nbrs[b].push(u_u32);
                }
            }
        }
        nbrs[b].sort_unstable();
        let d = nbrs[b].len();
        hub_triples = hub_triples.saturating_add(d.saturating_mul(d.saturating_sub(1)) / 2);
        if hub_triples > W26_MAX_HUB_TRIPLES {
            return 0;
        }
    }

    let max_wt_s = rows.last().map_or(0, BitVec::weight);
    let mut staged = BoundedW26Cands::new(rows, w_cap, cur_edges);
    if staged.ceiling == 0 {
        return 0;
    }
    for b in 0..m {
        if staged.ceiling == 0 {
            break;
        }
        let nb = &nbrs[b];
        for ia in 0..nb.len() {
            if staged.ceiling == 0 {
                break;
            }
            let u = nb[ia] as usize;
            let mut ab = rows[b].clone();
            ab.xor_assign(&rows[u]);
            if ab.weight() > staged.ceiling.saturating_add(max_wt_s) {
                continue;
            }
            for ib in (ia + 1)..nb.len() {
                if staged.ceiling == 0 {
                    break;
                }
                let v = nb[ib] as usize;
                let wt = xor_weight(ab.words(), rows[v].words());
                if (1..=staged.ceiling).contains(&wt) {
                    let mut abc = ab.clone();
                    abc.xor_assign(&rows[v]);
                    staged.push(abc);
                }
            }
        }
    }

    let cands = staged.into_sorted_vec();
    merge_candidates_by_weight_prefix(rows, cands, w_cap, W26_MAX_CANON_ROWS, W26_MAX_CANON_EDGES)
}

/// Step 3: Exact `ov_cnt` 2-row overlap stratum (`rows[i] ^ rows[j]` materialized only when `<= w_cap`).
fn expand_pair_stratum_w26(n: usize, rows: &mut Vec<BitVec>, w_cap: usize) -> usize {
    let m = rows.len();
    if m < 2 || m > W26_MAX_CANON_ROWS {
        return 0;
    }
    let cur_edges: usize = rows.iter().map(BitVec::weight).sum();
    if cur_edges > W26_MAX_CANON_EDGES {
        return 0;
    }

    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut wts: Vec<usize> = Vec::with_capacity(m);
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, r) in rows.iter().enumerate() {
        let sup = r.support();
        wts.push(sup.len());
        for &q in &sup {
            inc[q].push(i as u32);
        }
        sups.push(sup);
    }

    let mut pair_inc = 0usize;
    for list in &inc {
        let d = list.len();
        pair_inc = pair_inc.saturating_add(d.saturating_mul(d.saturating_sub(1)) / 2);
        if pair_inc > W26_MAX_PAIR_INCIDENCES {
            return 0;
        }
    }

    let mut ov_cnt = vec![0u16; m];
    let mut touched: Vec<u32> = Vec::new();
    let mut staged = BoundedW26Cands::new(rows, w_cap, cur_edges);
    if staged.ceiling == 0 {
        return 0;
    }

    for i in 0..m {
        if staged.ceiling == 0 {
            break;
        }
        touched.clear();
        for &q in &sups[i] {
            for &j_u32 in &inc[q] {
                let j = j_u32 as usize;
                if j > i {
                    if ov_cnt[j] == 0 {
                        touched.push(j_u32);
                    }
                    ov_cnt[j] = ov_cnt[j].saturating_add(1);
                }
            }
        }
        let wi = wts[i];
        for &j_u32 in &touched {
            let j = j_u32 as usize;
            let ov = ov_cnt[j] as usize;
            ov_cnt[j] = 0;
            let xor_wt = (wi + wts[j]).saturating_sub(2 * ov);
            if (1..=staged.ceiling).contains(&xor_wt) {
                let mut comb = rows[i].clone();
                comb.xor_assign(&rows[j]);
                staged.push(comb);
            }
        }
    }

    let cands = staged.into_sorted_vec();
    merge_candidates_by_weight_prefix(rows, cands, w_cap, W26_MAX_CANON_ROWS, W26_MAX_CANON_EDGES)
}

/// Filter `rows` (already sorted by ascending `(weight, words())`) to the minimal weight threshold
/// `w*(rows)` whose prefix spans `basis.rank()`, purging higher-weight scrambled basis rows.
fn filter_to_minimal_spanning_weight(n: usize, rows: &mut Vec<BitVec>, basis: &F2Basis) -> bool {
    let target_rank = basis.rank();
    if target_rank == 0 {
        let changed = !rows.is_empty();
        rows.clear();
        return changed;
    }
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        return false;
    };
    if first.weight() >= last.weight() {
        return false;
    }

    let mut acc = F2Basis::new(n);
    let mut w_star = None;
    for r in rows.iter() {
        acc.add(r.clone());
        if acc.rank() == target_rank {
            w_star = Some(r.weight());
            break;
        }
    }
    if let Some(ws) = w_star {
        if ws < last.weight() {
            let cut = rows.partition_point(|r| r.weight() <= ws);
            rows.truncate(cut);
            return true;
        }
    }
    false
}

/// Addendum 18c / `W27-BI.1` (`out_w27bi:54-175`): Clock-free (`Cond W21-SHARD-1`), zero-bloat,
/// `same_span`-verified stabilizer presentation healer for basis-scrambled / RREF (`Trigger A`) and
/// stripped-translate (`Trigger B`) tasks under `w26_sym_canon == true`.
/// Preserves every already `G`-invariant presentation (and every `raw_max <= 16` `gens.is_empty()`
/// presentation) completely untouched (`0` row/order/duplicate changes on unscrambled codes!).
pub fn heal_problem_stabilizers_w26(prob: &mut crate::lp::SectorProblem) {
    use std::collections::BTreeSet;

    let n = prob.n;
    if n == 0 || prob.stabilizers.is_empty() {
        return;
    }
    let Some(rounded) = n.checked_add(63) else {
        return;
    };
    let nw = rounded / 64;
    let fits = |r: &BitVec| {
        r.len() == n
            && r.words().len() == nw
            && (n % 64 == 0 || (r.words()[nw - 1] >> (n % 64)) == 0)
    };
    if !prob.stabilizers.iter().all(&fits) {
        return;
    }

    let mut raw_nonzero = prob.stabilizers.clone();
    sort_dedup_canonical(&mut raw_nonzero);
    if raw_nonzero.is_empty() {
        return;
    }
    let raw_min = raw_nonzero[0].weight();
    let raw_max = raw_nonzero[raw_nonzero.len() - 1].weight();

    let mut gens: Vec<&[usize]> = Vec::new();
    let mut saw_pointwise_fixer = false;
    for p in &prob.generators {
        if p.len() != n || gens.contains(&p.as_slice()) {
            continue;
        }
        let mut hit = vec![false; n];
        if p.iter().any(|&q| q >= n || std::mem::replace(&mut hit[q], true)) {
            continue;
        }
        if raw_nonzero.iter().all(|r| r.permute(p) == *r) {
            saw_pointwise_fixer = true;
            continue;
        }
        if gens.len() >= 512 || (gens.len() + 1).saturating_mul(raw_nonzero.len()) > 250_000 {
            return;
        }
        gens.push(p.as_slice());
    }

    if gens.is_empty() {
        if saw_pointwise_fixer || raw_max <= 16 {
            return;
        }
    } else {
        let closed = raw_nonzero.iter().all(|r| {
            gens.iter().all(|&p| {
                let img = r.permute(p);
                raw_nonzero
                    .binary_search_by(|s| cmp_canonical_row(s, &img))
                    .is_ok()
            })
        });
        if closed {
            return;
        }
    }
    drop(raw_nonzero);

    let orig = F2Basis::from_rows(n, &prob.stabilizers);
    if orig.rank() == 0 {
        return;
    }
    let mut replacement = None;
    if orig.rank() <= W26_EXACT_MAX_RANK || raw_max > 12 || raw_min < raw_max {
        let cand = canonicalize_sector_w26(n, &prob.stabilizers, &orig);
        if !cand.is_empty()
            && cand.len() <= prob.stabilizers.len()
            && cand.len() <= W26_MAX_CANON_ROWS
            && cand.iter().all(&fits)
        {
            let raw_edges: u128 = prob.stabilizers.iter().map(|r| r.weight() as u128).sum();
            let cand_edges: u128 = cand.iter().map(|r| r.weight() as u128).sum();
            let cand_max = cand.iter().map(BitVec::weight).max().unwrap();
            if cand_max < raw_max
                && cand_edges < raw_edges
                && F2Basis::from_rows(n, &cand).same_span(&orig)
            {
                replacement = Some(cand);
            }
        }
    }

    if gens.is_empty() {
        if let Some(cand) = replacement {
            prob.stabilizers = cand;
        }
        return;
    }

    if replacement.is_none() && prob.stabilizers.len() > W26_MAX_CANON_ROWS {
        return;
    }
    let mut rows = replacement.unwrap_or_else(|| prob.stabilizers.clone());
    let seed_len = rows.len();
    let mut seen: BTreeSet<Vec<u64>> = rows
        .iter()
        .filter(|r| !r.is_zero())
        .map(|r| r.words().to_vec())
        .collect();

    let mut i = 0usize;
    while i < rows.len() {
        if !rows[i].is_zero() {
            for &p in &gens {
                let img = rows[i].permute(p);
                if seen.contains(img.words()) {
                    continue;
                }
                if rows.len() - seed_len == 64
                    || rows.len() == W26_MAX_CANON_ROWS
                    || !orig.contains(&img)
                {
                    return;
                }
                seen.insert(img.words().to_vec());
                rows.push(img);
            }
        }
        i += 1;
    }

    if rows.len() == seed_len && seed_len == prob.stabilizers.len() {
        // Only install if `replacement` actually fired; otherwise nothing changed.
        if rows != prob.stabilizers && F2Basis::from_rows(n, &rows).same_span(&orig) {
            prob.stabilizers = rows;
        }
        return;
    }

    rows[seed_len..].sort_unstable_by(cmp_canonical_row);
    if F2Basis::from_rows(n, &rows).same_span(&orig) {
        prob.stabilizers = rows;
    }
}

fn canonicalize_sector_w26(n: usize, raw_rows: &[BitVec], basis: &F2Basis) -> Vec<BitVec> {
    canonicalize_sector_w26_with_cap(n, raw_rows, basis, None)
}

fn canonicalize_sector_w26_with_cap(
    n: usize,
    raw_rows: &[BitVec],
    basis: &F2Basis,
    cap_override: Option<usize>,
) -> Vec<BitVec> {
    if n == 0 || basis.rank() == 0 {
        return Vec::new();
    }
    if let Some(exact) = exact_sector_rows_w26(n, basis) {
        return exact;
    }

    let mut rows: Vec<BitVec> = raw_rows.to_vec();
    sort_dedup_canonical(&mut rows);
    if rows.is_empty() {
        return rows;
    }

    let raw_max = rows.last().map_or(0, BitVec::weight);
    let w_cap = cap_override.unwrap_or(raw_max).min(W26_MAX_CANON_WEIGHT);
    recover_component_and_degree_checks_w26(n, &mut rows, basis, w_cap);
    expand_hub_triple_stratum_w26(n, &mut rows, w_cap);
    for _ in 0..2 {
        if expand_pair_stratum_w26(n, &mut rows, w_cap) == 0 {
            break;
        }
    }
    if filter_to_minimal_spanning_weight(n, &mut rows, basis) {
        let settled_cap = rows.last().map_or(0, BitVec::weight).min(w_cap);
        if settled_cap >= 1 && expand_pair_stratum_w26(n, &mut rows, settled_cap) > 0 {
            filter_to_minimal_spanning_weight(n, &mut rows, basis);
        }
    }
    rows
}

fn canonicalize_code_rows_w26(code: &CSSCode) -> (Vec<BitVec>, Vec<BitVec>) {
    let hx_max = code.hx.iter().map(BitVec::weight).max().unwrap_or(0);
    let hz_max = code.hz.iter().map(BitVec::weight).max().unwrap_or(0);
    let shared_cap = W26_MAX_CANON_WEIGHT.min(hx_max.max(hz_max));
    let hx = canonicalize_sector_w26_with_cap(code.n, &code.hx, &code.bx, Some(shared_cap));
    let hz = canonicalize_sector_w26_with_cap(code.n, &code.hz, &code.bz, Some(shared_cap));
    (hx, hz)
}

/// Ordered vertex partition in McKay/`bliss` flat-array representation.
#[derive(Clone)]
struct Partition {
    elems: Vec<u32>,
    inv: Vec<u32>,
    cell_start: Vec<u32>,
    cell_len: Vec<u32>,
    cell_of: Vec<u32>,
    num_cells: usize,
}

/// Reusable scratch workspace for Hopcroft equitable partition refinement (zero per-step allocs).
struct RefineScratch {
    cnt: Vec<u32>,
    touched_verts: Vec<u32>,
    touched_cells: Vec<u32>,
    cell_marked: Vec<u32>,
    mark_epoch: u32,
    // `CODE-W6-N1a`: per-cell sparse touched-vertex linked list (`O(k)` refinement without scanning untouched verts).
    cell_touch_head: Vec<u32>,
    cell_touch_cnt: Vec<u32>,
    cell_max_cnt: Vec<u32>,
    vert_next: Vec<u32>,
    worklist: Vec<u32>,
    in_worklist: Vec<bool>,
    // Per-cell bucket scratch & counting-sort output buffer
    cell_verts: Vec<u32>,
    sort_buf: Vec<u32>,
    // Deterministic clock-free refinement work counter (`Cond W21-SHARD-1`).
    work_steps: u64,
}

impl RefineScratch {
    fn new(nv: usize) -> Self {
        Self {
            cnt: vec![0u32; nv],
            touched_verts: Vec::with_capacity(nv),
            touched_cells: Vec::with_capacity(nv),
            cell_marked: vec![0u32; nv],
            mark_epoch: 0,
            cell_touch_head: vec![u32::MAX; nv],
            cell_touch_cnt: vec![0u32; nv],
            cell_max_cnt: vec![0u32; nv],
            vert_next: vec![u32::MAX; nv],
            worklist: Vec::with_capacity(nv),
            in_worklist: vec![false; nv],
            cell_verts: Vec::with_capacity(nv),
            sort_buf: Vec::with_capacity(nv),
            work_steps: 0,
        }
    }
}

/// Trace-prefix mode for lossless `CODE-W6-F2` early abort during `Partition::refine`.
enum RefineTraceMode<'a> {
    Ignore,
    Record(&'a mut Vec<u64>),
    Match(&'a [u64]),
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Partition {
    /// Build initial partition from vertex color buckets (ordered by color ID `0, 1, 2`).
    fn from_color_ranges(ranges: &[(usize, usize)]) -> Self {
        let nv: usize = ranges.iter().map(|&(s, e)| e - s).sum();
        let mut elems = Vec::with_capacity(nv);
        let mut inv = vec![0u32; nv];
        let mut cell_start = vec![0u32; nv];
        let mut cell_len = vec![0u32; nv];
        let mut cell_of = vec![0u32; nv];
        let mut num_cells = 0usize;

        for &(s, e) in ranges {
            if s == e {
                continue;
            }
            let c_start = elems.len() as u32;
            let c_id = c_start;
            for v in s..e {
                let pos = elems.len() as u32;
                elems.push(v as u32);
                inv[v] = pos;
                cell_of[v] = c_id;
            }
            cell_start[c_id as usize] = c_start;
            cell_len[c_id as usize] = (e - s) as u32;
            num_cells += 1;
        }
        Self {
            elems,
            inv,
            cell_start,
            cell_len,
            cell_of,
            num_cells,
        }
    }

    /// Build initial partition from arbitrary disjoint vertex color buckets.
    fn from_color_buckets(nv: usize, buckets: &[Vec<u32>]) -> Self {
        let mut elems = Vec::with_capacity(nv);
        let mut inv = vec![0u32; nv];
        let mut cell_start = vec![0u32; nv];
        let mut cell_len = vec![0u32; nv];
        let mut cell_of = vec![0u32; nv];
        let mut num_cells = 0usize;

        for b in buckets {
            if b.is_empty() {
                continue;
            }
            let c_start = elems.len() as u32;
            let c_id = c_start;
            for &v in b {
                let pos = elems.len() as u32;
                elems.push(v);
                inv[v as usize] = pos;
                cell_of[v as usize] = c_id;
            }
            cell_start[c_id as usize] = c_start;
            cell_len[c_id as usize] = b.len() as u32;
            num_cells += 1;
        }
        debug_assert_eq!(elems.len(), nv);
        Self {
            elems,
            inv,
            cell_start,
            cell_len,
            cell_of,
            num_cells,
        }
    }

    #[inline(always)]
    fn is_discrete(&self) -> bool {
        self.num_cells == self.elems.len()
    }

    /// Individualize vertex `v` out of its cell into a singleton at the FRONT of the cell.
    /// Returns the new singleton cell ID (which is the old cell start) to push as splitter.
    fn individualize(&mut self, v: u32) -> u32 {
        let c_id = self.cell_of[v as usize] as usize;
        let len = self.cell_len[c_id];
        debug_assert!(len >= 2);
        let pos = self.inv[v as usize] as usize;
        // Swap `v` to the front of its cell `c_id`.
        if pos != c_id {
            let front_v = self.elems[c_id];
            self.elems[c_id] = v;
            self.elems[pos] = front_v;
            self.inv[v as usize] = c_id as u32;
            self.inv[front_v as usize] = pos as u32;
        }
        let rest_id = (c_id + 1) as u32;
        self.cell_len[c_id] = 1;
        self.cell_start[rest_id as usize] = rest_id;
        self.cell_len[rest_id as usize] = len - 1;
        for p in (c_id + 1)..(c_id + len as usize) {
            let u = self.elems[p] as usize;
            self.cell_of[u] = rest_id;
        }
        self.num_cells += 1;
        c_id as u32
    }

    /// Hopcroft-style equitable refinement starting from initial splitter worklist.
    /// Returns deterministic `trace_hash` of the refinement sequence.
    fn refine(
        &mut self,
        graph: &TannerGraph,
        initial_splitters: &[u32],
        scratch: &mut RefineScratch,
    ) -> u64 {
        self.refine_inner(graph, initial_splitters, scratch, RefineTraceMode::Ignore)
            .expect("Ignore trace mode never aborts")
    }

    /// Equitable refinement recording exact split-event tokens into `trace_out` (`CODE-W6-F2`).
    fn refine_recording(
        &mut self,
        graph: &TannerGraph,
        initial_splitters: &[u32],
        scratch: &mut RefineScratch,
        trace_out: &mut Vec<u64>,
    ) -> u64 {
        trace_out.clear();
        self.refine_inner(
            graph,
            initial_splitters,
            scratch,
            RefineTraceMode::Record(trace_out),
        )
        .expect("Record trace mode never aborts")
    }

    /// Equitable refinement with lossless trace-prefix early abort (`CODE-W6-F2`).
    /// Immediately aborts (cleaning ALL `scratch.cnt` and `scratch.in_worklist` entries per `#208`)
    /// on the first split event differing from `expected_trace`, returning `None`.
    fn refine_matching(
        &mut self,
        graph: &TannerGraph,
        initial_splitters: &[u32],
        scratch: &mut RefineScratch,
        expected_trace: &[u64],
    ) -> Option<u64> {
        self.refine_inner(
            graph,
            initial_splitters,
            scratch,
            RefineTraceMode::Match(expected_trace),
        )
    }

    /// `CODE-W6-N1a` (`O(k)` sparse in-place cell splitting + 65-bin counting sort) +
    /// `CODE-W6-F2` (lossless trace-prefix early abort with guaranteed scratch cleanup).
    fn refine_inner(
        &mut self,
        graph: &TannerGraph,
        initial_splitters: &[u32],
        scratch: &mut RefineScratch,
        mut trace_mode: RefineTraceMode<'_>,
    ) -> Option<u64> {
        let nv = graph.nv;
        scratch.worklist.clear();
        for &c in initial_splitters {
            if !scratch.in_worklist[c as usize] {
                scratch.in_worklist[c as usize] = true;
                scratch.worklist.push(c);
            }
        }

        let mut trace_hash = mix64(self.num_cells as u64);
        let mut trace_idx = 0usize;
        let mut aborted = false;

        while let Some(s_id) = scratch.worklist.pop() {
            scratch.in_worklist[s_id as usize] = false;
            if self.is_discrete() {
                break;
            }
            let s_start = self.cell_start[s_id as usize] as usize;
            let s_len = self.cell_len[s_id as usize] as usize;

            scratch.mark_epoch = scratch.mark_epoch.wrapping_add(1);
            if scratch.mark_epoch == 0 {
                scratch.cell_marked.fill(0);
                scratch.mark_epoch = 1;
            }
            let epoch = scratch.mark_epoch;
            scratch.touched_verts.clear();
            scratch.touched_cells.clear();

            for pos in s_start..(s_start + s_len) {
                let u = self.elems[pos] as usize;
                let nbrs = graph.neighbors(u);
                scratch.work_steps = scratch.work_steps.saturating_add(nbrs.len().max(1) as u64);
                for &w_u32 in nbrs {
                    let w = w_u32 as usize;
                    let prev = scratch.cnt[w];
                    let new_cnt = prev + 1;
                    scratch.cnt[w] = new_cnt;
                    if prev == 0 {
                        scratch.touched_verts.push(w_u32);
                        let c = self.cell_of[w] as usize;
                        if self.cell_len[c] > 1 {
                            if scratch.cell_marked[c] != epoch {
                                scratch.cell_marked[c] = epoch;
                                scratch.touched_cells.push(c as u32);
                                scratch.cell_touch_head[c] = w_u32;
                                scratch.cell_touch_cnt[c] = 1;
                                scratch.cell_max_cnt[c] = 1;
                                scratch.vert_next[w] = u32::MAX;
                            } else {
                                scratch.vert_next[w] = scratch.cell_touch_head[c];
                                scratch.cell_touch_head[c] = w_u32;
                                scratch.cell_touch_cnt[c] += 1;
                            }
                        }
                    } else {
                        let c = self.cell_of[w] as usize;
                        if self.cell_len[c] > 1 && new_cnt > scratch.cell_max_cnt[c] {
                            scratch.cell_max_cnt[c] = new_cnt;
                        }
                    }
                }
            }

            // Sort touched cells canonically so trace_hash & split order are 100% deterministic!
            scratch.touched_cells.sort_unstable();

            'cells: for i in 0..scratch.touched_cells.len() {
                let c_id = scratch.touched_cells[i] as usize;
                let c_start = self.cell_start[c_id] as usize;
                let c_len = self.cell_len[c_id] as usize;
                let k = scratch.cell_touch_cnt[c_id] as usize;
                if c_len <= 1 || k == 0 {
                    continue;
                }
                let max_c = scratch.cell_max_cnt[c_id] as usize;

                let was_in_wl = scratch.in_worklist[c_id];
                let mut max_sub_len = 0usize;
                let mut max_sub_id = c_id as u32;
                let mut sub_ids_start = 0usize;
                let mut new_subs: [u32; 64] = [0; 64];
                let mut new_subs_overflow: Vec<u32> = Vec::new();
                let mut first_sub = true;
                let mut cur = c_start;

                if k < c_len {
                    // Sparse `O(k)` path (`CODE-W6-N1a`): strictly non-uniform because `z_len = c_len - k > 0`
                    // untouched vertices have `cnt == 0` while `k > 0` touched vertices have `cnt >= 1`!
                    let z_len = c_len - k;
                    let tail_start = c_start + z_len;

                    // Collect the `k` touched vertices from the per-cell linked list.
                    scratch.cell_verts.clear();
                    let mut v_cur = scratch.cell_touch_head[c_id];
                    while v_cur != u32::MAX {
                        scratch.cell_verts.push(v_cur);
                        v_cur = scratch.vert_next[v_cur as usize];
                    }
                    debug_assert_eq!(scratch.cell_verts.len(), k);

                    // Swap ONLY the `k` touched vertices into `[tail_start .. c_start + c_len)` in `O(k)`.
                    // All `z_len` untouched (`cnt == 0`) vertices stay in `[c_start .. tail_start)` with
                    // `cell_of == c_id` unchanged (ZERO writes to untouched `cell_of`!).
                    let mut dst = tail_start;
                    for &v in &scratch.cell_verts {
                        let pos = self.inv[v as usize] as usize;
                        if pos < tail_start {
                            while scratch.cnt[self.elems[dst] as usize] != 0 {
                                dst += 1;
                            }
                            let other = self.elems[dst];
                            self.elems[pos] = other;
                            self.elems[dst] = v;
                            self.inv[other as usize] = pos as u32;
                            self.inv[v as usize] = dst as u32;
                            dst += 1;
                        }
                    }

                    // Carve count-0 untouched subcell `[c_start .. tail_start)` in `O(1)`!
                    self.cell_start[c_id] = c_start as u32;
                    self.cell_len[c_id] = z_len as u32;
                    first_sub = false;
                    cur = tail_start;

                    let tok0 = ((c_id as u64) << 32) ^ (z_len as u64);
                    match &mut trace_mode {
                        RefineTraceMode::Ignore => {}
                        RefineTraceMode::Record(out) => out.push(tok0),
                        RefineTraceMode::Match(exp) => {
                            if trace_idx >= exp.len() || exp[trace_idx] != tok0 {
                                aborted = true;
                                break 'cells;
                            }
                            trace_idx += 1;
                        }
                    }
                    trace_hash = mix64(trace_hash ^ tok0);
                    max_sub_len = z_len;
                    max_sub_id = c_id as u32;
                    new_subs[0] = c_id as u32;
                    sub_ids_start = 1;
                } else {
                    // Dense `k == c_len` path: all vertices in cell were touched (`cnt >= 1`).
                    let first_cnt = scratch.cnt[self.elems[c_start] as usize];
                    let mut uniform = true;
                    for p in (c_start + 1)..(c_start + c_len) {
                        if scratch.cnt[self.elems[p] as usize] != first_cnt {
                            uniform = false;
                            break;
                        }
                    }
                    if uniform {
                        continue;
                    }
                    scratch.cell_verts.clear();
                    scratch
                        .cell_verts
                        .extend_from_slice(&self.elems[c_start..(c_start + c_len)]);
                }

                // Sort `scratch.cell_verts` (len = `k`, all `cnt in 1..=max_c`) by ascending `cnt`:
                // 65-bin counting sort when `max_c <= 64` (zero comparisons!), comparison sort fallback otherwise.
                let sorted_slice: &[u32] = if max_c <= 64 {
                    let mut bins = [0usize; 65];
                    for &v in &scratch.cell_verts {
                        bins[scratch.cnt[v as usize] as usize] += 1;
                    }
                    let mut off = [0usize; 65];
                    let mut acc = 0usize;
                    for cv in 1..=max_c {
                        off[cv] = acc;
                        acc += bins[cv];
                    }
                    scratch.sort_buf.resize(k, 0);
                    for &v in &scratch.cell_verts {
                        let cv = scratch.cnt[v as usize] as usize;
                        scratch.sort_buf[off[cv]] = v;
                        off[cv] += 1;
                    }
                    &scratch.sort_buf[..k]
                } else {
                    scratch
                        .cell_verts
                        .sort_unstable_by_key(|&v| scratch.cnt[v as usize]);
                    &scratch.cell_verts[..k]
                };

                // Write back sorted touched vertices & carve subcells in ascending `cnt` order.
                let mut idx = 0usize;
                while idx < k {
                    let count_val = scratch.cnt[sorted_slice[idx] as usize];
                    let sub_start = cur;
                    while idx < k && scratch.cnt[sorted_slice[idx] as usize] == count_val {
                        let v = sorted_slice[idx];
                        self.elems[cur] = v;
                        self.inv[v as usize] = cur as u32;
                        self.cell_of[v as usize] = sub_start as u32;
                        cur += 1;
                        idx += 1;
                    }
                    let sub_len = cur - sub_start;
                    self.cell_start[sub_start] = sub_start as u32;
                    self.cell_len[sub_start] = sub_len as u32;
                    if !first_sub {
                        self.num_cells += 1;
                    }
                    first_sub = false;

                    let tok = ((c_id as u64) << 32)
                        ^ ((count_val as u64) << 16)
                        ^ (sub_len as u64);
                    match &mut trace_mode {
                        RefineTraceMode::Ignore => {}
                        RefineTraceMode::Record(out) => out.push(tok),
                        RefineTraceMode::Match(exp) => {
                            if trace_idx >= exp.len() || exp[trace_idx] != tok {
                                aborted = true;
                                break 'cells;
                            }
                            trace_idx += 1;
                        }
                    }
                    trace_hash = mix64(trace_hash ^ tok);

                    if sub_len > max_sub_len {
                        max_sub_len = sub_len;
                        max_sub_id = sub_start as u32;
                    }
                    if sub_ids_start < 64 {
                        new_subs[sub_ids_start] = sub_start as u32;
                        sub_ids_start += 1;
                    } else {
                        new_subs_overflow.push(sub_start as u32);
                    }
                }

                // Hopcroft smaller-half rule: if original cell was in worklist, push all subcells;
                // otherwise push all subcells EXCEPT the largest!
                let mut push_sub = |sub: u32| {
                    if !was_in_wl && sub == max_sub_id {
                        return;
                    }
                    if !scratch.in_worklist[sub as usize] {
                        scratch.in_worklist[sub as usize] = true;
                        scratch.worklist.push(sub);
                    }
                };
                for &sub in &new_subs[..sub_ids_start] {
                    push_sub(sub);
                }
                for &sub in &new_subs_overflow {
                    push_sub(sub);
                }
            }

            // ALWAYS clear touched counts before exiting or advancing (guarantees clean scratch on `F2` abort!).
            for &w in &scratch.touched_verts {
                scratch.cnt[w as usize] = 0;
            }
            if aborted {
                break;
            }
        }

        // Clean up any leftover `in_worklist` flags (both discrete early exit and `F2` early abort!).
        while let Some(c) = scratch.worklist.pop() {
            scratch.in_worklist[c as usize] = false;
        }

        if aborted {
            return None;
        }
        if let RefineTraceMode::Match(exp) = &trace_mode {
            if trace_idx != exp.len() {
                return None;
            }
        }

        // Mix final cell-size signature into trace_hash for strong mismatch filtering.
        let mut pos = 0usize;
        while pos < nv {
            let len = self.cell_len[pos] as usize;
            trace_hash = mix64(trace_hash ^ ((pos as u64) << 20) ^ (len as u64));
            pos += len;
        }
        Some(trace_hash)
    }

    /// Select target non-singleton cell: prioritize qubit cells (`v < n`), then smallest size >= 2,
    /// then smallest cell start index.
    fn select_target_cell(&self, n: usize) -> Option<usize> {
        let nv = self.elems.len();
        let mut best_qubit: Option<(usize, usize)> = None; // (len, cell_start)
        let mut best_other: Option<(usize, usize)> = None;
        let mut pos = 0usize;
        while pos < nv {
            let len = self.cell_len[pos] as usize;
            if len >= 2 {
                let first_v = self.elems[pos] as usize;
                if first_v < n {
                    if best_qubit.map_or(true, |(bl, _)| len < bl) {
                        best_qubit = Some((len, pos));
                    }
                } else if best_other.map_or(true, |(bl, _)| len < bl) {
                    best_other = Some((len, pos));
                }
            }
            pos += len;
        }
        best_qubit.or(best_other).map(|(_, c)| c)
    }

    /// Return sorted elements of cell `c_id`.
    fn cell_members_sorted(&self, c_id: usize) -> Vec<u32> {
        let s = self.cell_start[c_id] as usize;
        let l = self.cell_len[c_id] as usize;
        let mut v = self.elems[s..(s + l)].to_vec();
        v.sort_unstable();
        v
    }

    /// Return qubit color cells (`v < n`) as sorted `Vec<Vec<usize>>`.
    fn qubit_cells(&self, n: usize) -> Vec<Vec<usize>> {
        let nv = self.elems.len();
        let mut cells = Vec::new();
        let mut pos = 0usize;
        while pos < nv {
            let len = self.cell_len[pos] as usize;
            let first_v = self.elems[pos] as usize;
            if first_v < n {
                let mut cell: Vec<usize> = self.elems[pos..(pos + len)]
                    .iter()
                    .map(|&x| x as usize)
                    .collect();
                cell.sort_unstable();
                cells.push(cell);
            }
            pos += len;
        }
        cells
    }
}

/// Extract vertex bijection `perm` mapping discrete leaf `base_leaf` -> `cand_leaf`:
/// `perm[base_leaf.elems[p]] = cand_leaf.elems[p]`.
fn leaf_bijection(base_leaf: &Partition, cand_leaf: &Partition) -> Vec<u32> {
    let nv = base_leaf.elems.len();
    let mut perm = vec![0u32; nv];
    for p in 0..nv {
        perm[base_leaf.elems[p] as usize] = cand_leaf.elems[p];
    }
    perm
}

/// Check cell-size histogram equality between two partitions.
fn same_cell_structure(a: &Partition, b: &Partition) -> bool {
    if a.num_cells != b.num_cells {
        return false;
    }
    let nv = a.elems.len();
    let mut pos = 0usize;
    while pos < nv {
        let la = a.cell_len[pos];
        if la != b.cell_len[pos] {
            return false;
        }
        pos += la as usize;
    }
    true
}

#[inline(always)]
fn budget_exhausted(
    nodes_used: usize,
    max_nodes: usize,
    work_steps: u64,
    work_limit: u64,
    clock_deadline: Option<Instant>,
) -> bool {
    nodes_used >= max_nodes
        || work_steps >= work_limit
        || clock_deadline.is_some_and(|dl| Instant::now() >= dl)
}

/// Recursive bounded forward search trying to match `cand_pi` at `level` to `base_leaf`.
#[allow(clippy::too_many_arguments)]
fn find_matching_leaf(
    graph: &TannerGraph,
    base_target_cells: &[usize],
    base_trace_hashes: &[u64],
    base_traces: &[Vec<u64>],
    base_leaf: &Partition,
    level: usize,
    cand_pi: &Partition,
    scratch: &mut RefineScratch,
    nodes_used: &mut usize,
    max_nodes: usize,
    work_limit: u64,
    clock_deadline: Option<Instant>,
) -> Option<Vec<u32>> {
    if budget_exhausted(
        *nodes_used,
        max_nodes,
        scratch.work_steps,
        work_limit,
        clock_deadline,
    ) {
        return None;
    }
    if level == base_target_cells.len() {
        if cand_pi.is_discrete() {
            let perm = leaf_bijection(base_leaf, cand_pi);
            if graph.is_automorphism(&perm) {
                return Some(perm);
            }
        }
        return None;
    }
    let target_cell = base_target_cells[level];
    let members = cand_pi.cell_members_sorted(target_cell);
    let expected_hash = base_trace_hashes[level];
    let expected_trace = &base_traces[level];

    for c in members {
        if budget_exhausted(
            *nodes_used,
            max_nodes,
            scratch.work_steps,
            work_limit,
            clock_deadline,
        ) {
            return None;
        }
        *nodes_used += 1;
        let mut next_pi = cand_pi.clone();
        let splitter = next_pi.individualize(c);
        let Some(h) = next_pi.refine_matching(graph, &[splitter], scratch, expected_trace) else {
            continue;
        };
        if h != expected_hash {
            continue;
        }
        if let Some(perm) = find_matching_leaf(
            graph,
            base_target_cells,
            base_trace_hashes,
            base_traces,
            base_leaf,
            level + 1,
            &next_pi,
            scratch,
            nodes_used,
            max_nodes,
            work_limit,
            clock_deadline,
        ) {
            return Some(perm);
        }
    }
    None
}

/// Compute 1-WL equitable partition qubit color cells (reused by Protocol `A5` Stage 2).
pub fn wl_qubit_cells(code: &CSSCode) -> Vec<Vec<usize>> {
    wl_qubit_cells_w26(code, false)
}

/// Addendum 18c / `W27-BC` (`Theorem W27-BC.1`): 1-WL qubit color cells on either raw or
/// `W26-SymCanon`-canonicalized Tanner graph.
pub fn wl_qubit_cells_w26(code: &CSSCode, w26_sym_canon: bool) -> Vec<Vec<usize>> {
    let graph = if w26_sym_canon {
        let (hx, hz) = canonicalize_code_rows_w26(code);
        TannerGraph::from_dedup_rows(code.n, &dedup_nonzero(&hx), &dedup_nonzero(&hz))
    } else {
        TannerGraph::from_code(code, false)
    };
    let mut pi = Partition::from_color_ranges(&[
        (0, graph.n),
        (graph.n, graph.n + graph.mx),
        (graph.n + graph.mx, graph.nv),
    ]);
    let mut init_splitters = Vec::new();
    let mut pos = 0usize;
    while pos < graph.nv {
        init_splitters.push(pos as u32);
        pos += pi.cell_len[pos] as usize;
    }
    let mut scratch = RefineScratch::new(graph.nv);
    pi.refine(&graph, &init_splitters, &mut scratch);
    pi.qubit_cells(graph.n)
}

/// Discover verified Tanner-graph automorphisms (`A2a`) and optional sector exchange (`A2b`).
///
/// Every emitted generator passes `validate_generators` (exact GF(2) row-space invariance),
/// and any discovered `sector_exchange` passes exact `same_span` on both `H_X` and `H_Z`.
pub fn discover_symmetries(code: &CSSCode, cfg: AutoConfig) -> DiscoveredSymmetry {
    let clock_free = cfg.w26_sym_canon || cfg.clock_free;
    let start = (!clock_free).then(Instant::now);
    let clock_deadline = start.map(|t| t + Duration::from_millis(cfg.max_time_ms));

    // Seed with existing declared generators + cyclic translation (if period > 1).
    let mut verified_gens: Vec<Vec<usize>> = Vec::new();
    let mut gen_set: HashSet<Vec<usize>> = HashSet::new();
    let identity: Vec<usize> = (0..code.n).collect();
    gen_set.insert(identity);

    if code.cyclic_period > 1 {
        let p = code.cyclic_period;
        let trans: Vec<usize> = (0..code.n)
            .map(|j| (j / p) * p + (j + 1) % p)
            .collect();
        if (!cfg.w26_sym_canon
            || validate_generators(std::slice::from_ref(&trans), code.n, &code.bx, &code.bz)
                .is_ok())
            && gen_set.insert(trans.clone())
        {
            verified_gens.push(trans);
        }
    }
    for g in &code.symmetry_generators {
        if (!cfg.w26_sym_canon
            || validate_generators(std::slice::from_ref(g), code.n, &code.bx, &code.bz).is_ok())
            && gen_set.insert(g.clone())
        {
            verified_gens.push(g.clone());
        }
    }
    let initial_gen_count = verified_gens.len();

    let (graph, canon_rows_opt) = if cfg.w26_sym_canon {
        let (hx_canon, hz_canon) = canonicalize_code_rows_w26(code);
        let g = TannerGraph::from_dedup_rows(code.n, &hx_canon, &hz_canon);
        (g, Some((hx_canon, hz_canon)))
    } else {
        (TannerGraph::from_code(code, cfg.enable_small_enrichment), None)
    };
    let mut scratch = RefineScratch::new(graph.nv);

    // Initial coloring Pi^(1): qubits=0, X-checks=1, Z-checks=2.
    let mut root_pi = Partition::from_color_ranges(&[
        (0, graph.n),
        (graph.n, graph.n + graph.mx),
        (graph.n + graph.mx, graph.nv),
    ]);
    let mut init_splitters = Vec::new();
    let mut pos = 0usize;
    while pos < graph.nv {
        init_splitters.push(pos as u32);
        pos += root_pi.cell_len[pos] as usize;
    }
    let _ = root_pi.refine(&graph, &init_splitters, &mut scratch);

    // Build leftmost base path to discrete leaf `base_leaf` with edge-scaled deterministic
    // work budget (`CODE-W5-N3`, capped cleanly so large unsymmetrized codes like `code4/5/24`
    // complete their base path while declared cyclic codes stay fast).
    let a2a_edges = graph.adj.len() as u64;
    let has_declared_sym = code.cyclic_period > 1 || !code.symmetry_generators.is_empty();
    let a2a_base_limit = if has_declared_sym {
        W26_MAX_BASE_WORK
            .max(a2a_edges.saturating_mul(12))
            .min(4_000_000)
    } else {
        2_000_000u64
            .max(a2a_edges.saturating_mul(64))
            .min(16_000_000)
    };
    let mut pi_levels: Vec<Partition> = Vec::new();
    let mut target_cells: Vec<usize> = Vec::new();
    let mut base_verts: Vec<u32> = Vec::new();
    let mut trace_hashes: Vec<u64> = Vec::new();
    let mut base_traces: Vec<Vec<u64>> = Vec::new();

    let mut cur_pi = root_pi.clone();
    while let Some(c_id) = cur_pi.select_target_cell(graph.n) {
        if clock_free && scratch.work_steps >= a2a_base_limit {
            break;
        }
        let members = cur_pi.cell_members_sorted(c_id);
        let b = members[0];
        pi_levels.push(cur_pi.clone());
        target_cells.push(c_id);
        base_verts.push(b);
        let splitter = cur_pi.individualize(b);
        let mut trace = Vec::new();
        let h = cur_pi.refine_recording(&graph, &[splitter], &mut scratch, &mut trace);
        trace_hashes.push(h);
        base_traces.push(trace);
    }
    let base_leaf = cur_pi;
    let base_discrete = !clock_free || base_leaf.is_discrete();

    // Bottom-up BSGS strong generator search (`A2a`), seeded with lifted initial generators (`A2-Seed`).
    let mut seeded_full_gens: Vec<Vec<u32>> = Vec::new();
    if !verified_gens.is_empty() {
        let mut x_map: HashMap<&[u32], u32> = HashMap::with_capacity(graph.mx);
        for i in 0..graph.mx {
            let v = graph.n + i;
            x_map.insert(graph.neighbors(v), v as u32);
        }
        let mut z_map: HashMap<&[u32], u32> = HashMap::with_capacity(graph.mz);
        for i in 0..graph.mz {
            let v = graph.n + graph.mx + i;
            z_map.insert(graph.neighbors(v), v as u32);
        }
        let mut tmp_sup: Vec<u32> = Vec::new();
        for gamma in &verified_gens {
            let mut full = vec![0u32; graph.nv];
            for (q, &img) in gamma.iter().enumerate() {
                full[q] = img as u32;
            }
            let mut ok = true;
            for i in 0..graph.mx {
                let v = graph.n + i;
                tmp_sup.clear();
                for &q in graph.neighbors(v) {
                    tmp_sup.push(gamma[q as usize] as u32);
                }
                tmp_sup.sort_unstable();
                if let Some(&img_v) = x_map.get(tmp_sup.as_slice()) {
                    full[v] = img_v;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                for i in 0..graph.mz {
                    let v = graph.n + graph.mx + i;
                    tmp_sup.clear();
                    for &q in graph.neighbors(v) {
                        tmp_sup.push(gamma[q as usize] as u32);
                    }
                    tmp_sup.sort_unstable();
                    if let Some(&img_v) = z_map.get(tmp_sup.as_slice()) {
                        full[v] = img_v;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && graph.is_automorphism(&full) {
                let mut inv = vec![0u32; graph.nv];
                for (u, &img) in full.iter().enumerate() {
                    inv[img as usize] = u as u32;
                }
                let same = inv == full;
                seeded_full_gens.push(full);
                if !same {
                    seeded_full_gens.push(inv);
                }
            }
        }
    }
    let mut seeded_added = vec![false; seeded_full_gens.len()];

    let mut nodes_used = 0usize;
    let a2a_search_budget = if has_declared_sym {
        W26_MAX_A2A_WORK
            .max(a2a_edges.saturating_mul(8))
            .min(4_000_000)
    } else {
        2_000_000u64
            .max(a2a_edges.saturating_mul(64))
            .min(16_000_000)
    };
    let a2a_work_limit = if clock_free {
        scratch.work_steps.saturating_add(a2a_search_budget)
    } else {
        u64::MAX
    };
    // Pre-hash original nonzero rows for O(|E|) zero-trust raw-row-set generator verification
    // (preserving both `H_X` and `H_Z` row sets immediately implies `R_X`/`R_Z` invariance;
    // falls back to full `validate_generators` GF(2) span check for non-raw basis automorphisms).
    let raw_hx_set: HashSet<&BitVec> = code.hx.iter().collect();
    let raw_hz_set: HashSet<&BitVec> = code.hz.iter().collect();
    let mut full_level_gens: Vec<Vec<u32>> = Vec::new(); // full-graph generators found at levels >= l

    if base_discrete {
        for l in (0..pi_levels.len()).rev() {
            if budget_exhausted(
                nodes_used,
                cfg.max_refine_nodes,
                scratch.work_steps,
                a2a_work_limit,
                clock_deadline,
            ) {
                break;
            }
            // Seed any lifted known generator fixing `base_verts[0..l]` (`A2-Seed`).
            for (si, sg) in seeded_full_gens.iter().enumerate() {
                if !seeded_added[si]
                    && base_verts[..l]
                        .iter()
                        .all(|&bv| sg[bv as usize] == bv)
                {
                    seeded_added[si] = true;
                    full_level_gens.push(sg.clone());
                }
            }
            let b_l = base_verts[l];
            let members = pi_levels[l].cell_members_sorted(target_cells[l]);

            // Maintain orbit of `b_l` and Theorem `A2.4` closed `done` set (b_l orbit + failed orbits)
            // under generators fixing `b_0..b_{l-1}` (`full_level_gens`).
            let mut orbit = vec![false; graph.nv];
            let mut queue = vec![b_l];
            orbit[b_l as usize] = true;
            let expand_orbit = |queue: &mut Vec<u32>, marks: &mut [bool], gens: &[Vec<u32>]| {
                while let Some(u) = queue.pop() {
                    for g in gens {
                        let img = g[u as usize];
                        if !marks[img as usize] {
                            marks[img as usize] = true;
                            queue.push(img);
                        }
                    }
                }
            };
            expand_orbit(&mut queue, &mut orbit, &full_level_gens);
            let mut done = orbit.clone();

            for &c in &members {
                if done[c as usize] {
                    continue;
                }
                if budget_exhausted(
                    nodes_used,
                    cfg.max_refine_nodes,
                    scratch.work_steps,
                    a2a_work_limit,
                    clock_deadline,
                ) {
                    break;
                }
                nodes_used += 1;
                let mut cand_pi = pi_levels[l].clone();
                let splitter = cand_pi.individualize(c);
                let matched_hash = cand_pi.refine_matching(
                    &graph,
                    &[splitter],
                    &mut scratch,
                    &base_traces[l],
                );
                if matched_hash != Some(trace_hashes[l]) {
                    // Theorem A2.4: entire orbit of failed `c` under `full_level_gens` also fails!
                    done[c as usize] = true;
                    queue.push(c);
                    expand_orbit(&mut queue, &mut done, &full_level_gens);
                    continue;
                }
                if let Some(full_perm) = find_matching_leaf(
                    &graph,
                    &target_cells,
                    &trace_hashes,
                    &base_traces,
                    &base_leaf,
                    l + 1,
                    &cand_pi,
                    &mut scratch,
                    &mut nodes_used,
                    cfg.max_refine_nodes,
                    a2a_work_limit,
                    clock_deadline,
                ) {
                    // Extract qubit restriction `gamma` and pass through ZERO-TRUST verification gate
                    // (fast O(|E|) bijection + raw-row-set invariance, falling back to full GF(2) span check).
                    let gamma: Vec<usize> = full_perm[..code.n].iter().map(|&x| x as usize).collect();
                    let gamma_ok = gen_set.contains(&gamma)
                        || (validate_permutation(&gamma, code.n, "a2a_gen").is_ok()
                            && ((code.hx.iter().all(|r| raw_hx_set.contains(&r.permute(&gamma)))
                                && code.hz.iter().all(|r| raw_hz_set.contains(&r.permute(&gamma))))
                                || validate_generators(
                                    std::slice::from_ref(&gamma),
                                    code.n,
                                    &code.bx,
                                    &code.bz,
                                )
                                .is_ok()));
                    if gamma_ok {
                        if gen_set.insert(gamma.clone()) {
                            verified_gens.push(gamma);
                        }
                        let mut inv = vec![0u32; graph.nv];
                        for (u, &img) in full_perm.iter().enumerate() {
                            inv[img as usize] = u as u32;
                        }
                        let same = inv == full_perm;
                        full_level_gens.push(full_perm);
                        if !same {
                            full_level_gens.push(inv);
                        }
                        // Re-expand `orbit` and `done` under enlarged `full_level_gens`.
                        for v in 0..graph.nv {
                            if orbit[v] {
                                queue.push(v as u32);
                            }
                        }
                        expand_orbit(&mut queue, &mut orbit, &full_level_gens);
                        for v in 0..graph.nv {
                            if orbit[v] {
                                done[v] = true;
                            }
                            if done[v] {
                                queue.push(v as u32);
                            }
                        }
                        expand_orbit(&mut queue, &mut done, &full_level_gens);
                    } else {
                        done[c as usize] = true;
                        queue.push(c);
                        expand_orbit(&mut queue, &mut done, &full_level_gens);
                    }
                } else {
                    // Theorem A2.4: entire orbit of failed `c` under `full_level_gens` also fails!
                    done[c as usize] = true;
                    queue.push(c);
                    expand_orbit(&mut queue, &mut done, &full_level_gens);
                }
            }
        }
    }

    // Automatic Sector-Exchange Discovery (`A2b` / `CODE-W5-AM1`):
    // 1. Independently validate any declared `code.sector_exchange` against original matrices.
    // 2. If uncertified and requested, run the general two-hub (`hub_x <-> hub_z`, 1 global qubit
    //    color, check multiplicity colors) sector-exchange finder with scaled deterministic work
    //    window, followed by bounded overlap-cluster / canonical span enrichment if raw fails.
    // 3. Every candidate passes the independent bidirectional verifier (`verify_sector_exchange_cert`);
    //    hitting a budget returns `None` (`unknown`, cleanly retaining both sectors).
    let mut sector_exchange_cert: Option<SectorExchangeCert> = code
        .sector_exchange
        .as_deref()
        .and_then(|tau| try_certify_declared_exchange(code, tau));
    let mut discovered_exchange = false;

    if cfg.discover_exchange
        && (clock_free || cfg.exchange_time_ms > 0)
        && cfg.exchange_refine_nodes > 0
        && sector_exchange_cert.is_none()
        && code.bx.rank() == code.bz.rank()
    {
        if let Some(cert) = discover_sector_exchange_am1(
            code,
            &verified_gens,
            cfg,
            clock_free,
            canon_rows_opt.as_ref(),
        ) {
            sector_exchange_cert = Some(cert);
            discovered_exchange = true;
        }
    }
    let sector_exchange = sector_exchange_cert
        .as_ref()
        .map(|c| c.qubit_perm.clone());

    DiscoveredSymmetry {
        new_generators: verified_gens.len().saturating_sub(initial_gen_count),
        generators: verified_gens,
        sector_exchange,
        sector_exchange_cert,
        discovered_exchange,
        elapsed_s: start.map_or(0.0, |t| t.elapsed().as_secs_f64()),
    }
}

/// Independent zero-trust verification of a raw original-row sector-exchange certificate
/// (`CODE-W5-AM1`). Checks bijections on `tau`, `x_to_z`, and `z_to_x`, and verifies BOTH
/// `hx[i].permute(tau) == hz[x_to_z[i]]` AND `hz[j].permute(tau) == hx[z_to_x[j]]` with the
/// SAME physical qubit permutation `tau` (preserving empty and duplicate row multiplicities).
pub fn verify_sector_exchange_row_map(
    code: &CSSCode,
    tau: &[usize],
    x_to_z: &[usize],
    z_to_x: &[usize],
) -> bool {
    if validate_permutation(tau, code.n, "sector_exchange").is_err() {
        return false;
    }
    let mx = code.hx.len();
    let mz = code.hz.len();
    if mx != mz {
        return false;
    }
    if validate_permutation(x_to_z, mx, "x_to_z").is_err()
        || validate_permutation(z_to_x, mz, "z_to_x").is_err()
    {
        return false;
    }
    for (i, row) in code.hx.iter().enumerate() {
        if row.permute(tau) != code.hz[x_to_z[i]] {
            return false;
        }
    }
    for (j, row) in code.hz.iter().enumerate() {
        if row.permute(tau) != code.hx[z_to_x[j]] {
            return false;
        }
    }
    true
}

/// Independent zero-trust GF(2) row-space verification of a sector-exchange permutation `tau`
/// in BOTH directions using the SAME physical qubit permutation `tau` (Theorem `A2.2` / `CODE-W5-AM1`).
pub fn verify_sector_exchange_span(code: &CSSCode, tau: &[usize]) -> bool {
    if validate_permutation(tau, code.n, "sector_exchange").is_err() {
        return false;
    }
    if code.bx.rank() != code.bz.rank() {
        return false;
    }
    let mut hx_perm = Vec::with_capacity(code.hx.len());
    for r in &code.hx {
        let p = r.permute(tau);
        if !code.bz.contains(&p) {
            return false;
        }
        hx_perm.push(p);
    }
    let mut hz_perm = Vec::with_capacity(code.hz.len());
    for r in &code.hz {
        let p = r.permute(tau);
        if !code.bx.contains(&p) {
            return false;
        }
        hz_perm.push(p);
    }
    let bxp = F2Basis::from_rows(code.n, &hx_perm);
    let bzp = F2Basis::from_rows(code.n, &hz_perm);
    bxp.same_span(&code.bz) && bzp.same_span(&code.bx)
}

/// Zero-trust GF(2) verification of a sector-exchange permutation `tau` (Theorem `A2.2`).
pub fn verify_sector_exchange(code: &CSSCode, tau: &[usize]) -> bool {
    verify_sector_exchange_span(code, tau)
}

/// Independent zero-trust verifier for a full `SectorExchangeCert` (rechecks canonical digest
/// and dispatches strictly to raw original-row verification or full bidirectional GF(2) span check).
pub fn verify_sector_exchange_cert(code: &CSSCode, cert: &SectorExchangeCert) -> bool {
    let expected = SectorExchangeCert::compute_digest(&cert.qubit_perm, &cert.mode);
    if cert.digest_sha256 != expected {
        return false;
    }
    match &cert.mode {
        SectorExchangeMode::RawRowMap { x_to_z, z_to_x } => {
            verify_sector_exchange_row_map(code, &cert.qubit_perm, x_to_z, z_to_x)
        }
        SectorExchangeMode::RowSpaceSpan => verify_sector_exchange_span(code, &cert.qubit_perm),
    }
}

/// Certify a declared physical qubit permutation `tau` as a `SectorExchangeCert` (preferring
/// `O(|E|)` `RawRowMap` if original rows match bijectively, else full bidirectional `RowSpaceSpan`).
pub fn try_certify_declared_exchange(code: &CSSCode, tau: &[usize]) -> Option<SectorExchangeCert> {
    if validate_permutation(tau, code.n, "sector_exchange").is_err() {
        return None;
    }
    if code.hx.len() == code.hz.len() {
        let m = code.hx.len();
        let mut hz_map: HashMap<&BitVec, Vec<usize>> = HashMap::with_capacity(m);
        for (j, r) in code.hz.iter().enumerate() {
            hz_map.entry(r).or_default().push(j);
        }
        let mut hx_map: HashMap<&BitVec, Vec<usize>> = HashMap::with_capacity(m);
        for (i, r) in code.hx.iter().enumerate() {
            hx_map.entry(r).or_default().push(i);
        }
        let mut hz_used: HashMap<&BitVec, usize> = HashMap::with_capacity(hz_map.len());
        let mut x_to_z = Vec::with_capacity(m);
        let mut raw_ok = true;
        for row in &code.hx {
            let img = row.permute(tau);
            if let Some(list) = hz_map.get(&img) {
                let entry = hz_used.entry(&code.hz[list[0]]).or_insert(0);
                if *entry < list.len() {
                    x_to_z.push(list[*entry]);
                    *entry += 1;
                } else {
                    raw_ok = false;
                    break;
                }
            } else {
                raw_ok = false;
                break;
            }
        }
        if raw_ok {
            let mut hx_used: HashMap<&BitVec, usize> = HashMap::with_capacity(hx_map.len());
            let mut z_to_x = Vec::with_capacity(m);
            for row in &code.hz {
                let img = row.permute(tau);
                if let Some(list) = hx_map.get(&img) {
                    let entry = hx_used.entry(&code.hx[list[0]]).or_insert(0);
                    if *entry < list.len() {
                        z_to_x.push(list[*entry]);
                        *entry += 1;
                    } else {
                        raw_ok = false;
                        break;
                    }
                } else {
                    raw_ok = false;
                    break;
                }
            }
            if raw_ok {
                let cert = SectorExchangeCert::new_raw(tau.to_vec(), x_to_z, z_to_x);
                if verify_sector_exchange_cert(code, &cert) {
                    return Some(cert);
                }
            }
        }
    }
    if verify_sector_exchange_span(code, tau) {
        let cert = SectorExchangeCert::new_span(tau.to_vec());
        if verify_sector_exchange_cert(code, &cert) {
            return Some(cert);
        }
    }
    None
}

/// Transfer a verified physical logical witness across sectors using a certified exchange in the
/// recorded direction, independently re-verifying certificate, weight, syndrome, and nontriviality
/// on original code matrices.
pub fn transfer_witness_via_exchange(
    code: &CSSCode,
    cert: &SectorExchangeCert,
    witness_support: &[usize],
    from_sector: Sector,
    direction: ExchangeDirection,
) -> Result<(Vec<usize>, Sector), String> {
    if !verify_sector_exchange_cert(code, cert) {
        return Err("sector-exchange certificate failed independent verification".into());
    }
    if !code.verify_witness_support(witness_support, from_sector) {
        return Err("source physical witness failed independent CSS verification".into());
    }
    let to_sector = match from_sector {
        Sector::Z => Sector::X,
        Sector::X => Sector::Z,
    };
    let perm: Vec<usize> = match direction {
        ExchangeDirection::Forward => cert.qubit_perm.clone(),
        ExchangeDirection::Inverse => cert
            .inverse_qubit_perm()
            .ok_or_else(|| "invalid sector-exchange permutation inverse".to_string())?,
    };
    let mut mapped: Vec<usize> = witness_support.iter().map(|&q| perm[q]).collect();
    mapped.sort_unstable();
    mapped.dedup();
    if mapped.len() != witness_support.len() || !code.verify_witness_support(&mapped, to_sector) {
        return Err("transferred physical witness failed independent CSS verification".into());
    }
    Ok((mapped, to_sector))
}

/// Orbit-pruned recursive isomorphism search on the two-hub graph (`CODE-W5-AM1`).
#[allow(clippy::too_many_arguments)]
fn find_two_hub_matching_leaf(
    graph: &TannerGraph,
    base_target_cells: &[usize],
    base_trace_hashes: &[u64],
    base_traces: &[Vec<u64>],
    base_leaf: &Partition,
    level: usize,
    cand_pi: &Partition,
    level_gens: &[&[u32]],
    scratch: &mut RefineScratch,
    nodes_used: &mut usize,
    max_nodes: usize,
    work_limit: u64,
    clock_deadline: Option<Instant>,
) -> Option<Vec<u32>> {
    if budget_exhausted(
        *nodes_used,
        max_nodes,
        scratch.work_steps,
        work_limit,
        clock_deadline,
    ) {
        return None;
    }
    if level == base_target_cells.len() {
        if cand_pi.is_discrete() {
            let perm = leaf_bijection(base_leaf, cand_pi);
            let hub_x = graph.n + graph.mx + graph.mz;
            let hub_z = hub_x + 1;
            if perm[hub_x] == hub_z as u32
                && perm[hub_z] == hub_x as u32
                && graph.is_automorphism(&perm)
            {
                return Some(perm);
            }
        }
        return None;
    }
    let target_cell = base_target_cells[level];
    let members = cand_pi.cell_members_sorted(target_cell);
    let expected_hash = base_trace_hashes[level];
    let expected_trace = &base_traces[level];

    let mut done = if level_gens.is_empty() {
        Vec::new()
    } else {
        vec![false; graph.nv]
    };
    let mut queue: Vec<u32> = Vec::new();

    for c in members {
        if !done.is_empty() && done[c as usize] {
            continue;
        }
        if budget_exhausted(
            *nodes_used,
            max_nodes,
            scratch.work_steps,
            work_limit,
            clock_deadline,
        ) {
            return None;
        }
        *nodes_used += 1;
        let mut next_pi = cand_pi.clone();
        let splitter = next_pi.individualize(c);
        if next_pi.refine_matching(graph, &[splitter], scratch, expected_trace)
            == Some(expected_hash)
        {
            let next_gens: Vec<&[u32]> = level_gens
                .iter()
                .copied()
                .filter(|g| g[c as usize] == c)
                .collect();
            if let Some(perm) = find_two_hub_matching_leaf(
                graph,
                base_target_cells,
                base_trace_hashes,
                base_traces,
                base_leaf,
                level + 1,
                &next_pi,
                &next_gens,
                scratch,
                nodes_used,
                max_nodes,
                work_limit,
                clock_deadline,
            ) {
                return Some(perm);
            }
        }
        if !done.is_empty() {
            done[c as usize] = true;
            queue.push(c);
            while let Some(u) = queue.pop() {
                for g in level_gens {
                    let img = g[u as usize];
                    if !done[img as usize] {
                        done[img as usize] = true;
                        queue.push(img);
                    }
                }
            }
        }
    }
    None
}

/// Single unified aggregate budget ledger for `discover_sector_exchange_am1` (`CODE-W6-SEAL0`).
/// Charged across Gram/preparation, graph construction, BOTH root refinements, raw, exact-span,
/// canonical, overlap-cluster enrichment attempts, and physical verification without ever resetting
/// between presentations. Distinct from `A2a` compatibility accounting.
struct A2bBudgetLedger {
    work_used: u64,
    work_limit: u64,
    nodes_used: usize,
    nodes_limit: usize,
    clock_deadline: Option<Instant>,
}

impl A2bBudgetLedger {
    fn new(work_limit: u64, nodes_limit: usize, clock_deadline: Option<Instant>) -> Self {
        Self {
            work_used: 0,
            work_limit,
            nodes_used: 0,
            nodes_limit,
            clock_deadline,
        }
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.work_used >= self.work_limit
            || self.nodes_used >= self.nodes_limit
            || self.clock_deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    /// Preflight and charge `units` of work; returns `false` if aggregate cap or deadline is exceeded.
    #[inline]
    fn charge_work(&mut self, units: u64) -> bool {
        if self.exhausted() {
            return false;
        }
        self.work_used = self.work_used.saturating_add(units);
        !self.exhausted()
    }
}

/// Core two-hub sector-exchange isomorphism search on deduplicated nonzero rows with multiplicities.
/// Shares one aggregate `A2bBudgetLedger` across all presentations and root refinements.
fn search_two_hub_exchange(
    n: usize,
    hx_rows: &[BitVec],
    hx_mults: &[usize],
    hz_rows: &[BitVec],
    hz_mults: &[usize],
    known_aut_gens: &[Vec<usize>],
    ledger: &mut A2bBudgetLedger,
) -> Option<Vec<u32>> {
    if ledger.exhausted() {
        return None;
    }
    let mu = hx_rows.len();
    if mu != hz_rows.len() || mu != hx_mults.len() || mu != hz_mults.len() {
        return None;
    }
    if mu == 0 {
        let mut perm: Vec<u32> = (0..(n + 2) as u32).collect();
        perm[n] = (n + 1) as u32;
        perm[n + 1] = n as u32;
        return Some(perm);
    }

    let pres_edges: u64 = hx_rows
        .iter()
        .chain(hz_rows.iter())
        .map(|r| r.weight() as u64)
        .sum::<u64>()
        .saturating_mul(2)
        .saturating_add((mu as u64).saturating_mul(2));
    // Preflight presentation histogram + graph build cost against the aggregate ledger.
    if !ledger.charge_work(pres_edges.saturating_add(n as u64).max(1)) {
        return None;
    }

    // Fast O(|E|) necessary invariants: sorted (weight, mult) histograms and swapped qubit degree pairs.
    let mut x_hist: Vec<(usize, usize)> = hx_rows
        .iter()
        .zip(hx_mults.iter())
        .map(|(r, &m)| (r.weight(), m))
        .collect();
    let mut z_hist: Vec<(usize, usize)> = hz_rows
        .iter()
        .zip(hz_mults.iter())
        .map(|(r, &m)| (r.weight(), m))
        .collect();
    x_hist.sort_unstable();
    z_hist.sort_unstable();
    if x_hist != z_hist {
        return None;
    }

    let mut q_xdeg = vec![0u32; n];
    let mut q_zdeg = vec![0u32; n];
    for r in hx_rows {
        for q in r.support() {
            q_xdeg[q] += 1;
        }
    }
    for r in hz_rows {
        for q in r.support() {
            q_zdeg[q] += 1;
        }
    }
    let mut deg_ab: Vec<(u32, u32)> = (0..n).map(|q| (q_xdeg[q], q_zdeg[q])).collect();
    let mut deg_ba: Vec<(u32, u32)> = (0..n).map(|q| (q_zdeg[q], q_xdeg[q])).collect();
    deg_ab.sort_unstable();
    deg_ba.sort_unstable();
    if deg_ab != deg_ba {
        return None;
    }

    let graph = TannerGraph::from_two_hub_rows(n, hx_rows, hz_rows);
    let hub_x = n + 2 * mu;
    let hub_z = hub_x + 1;

    // Build initial coloring:
    // - Color 0: all qubits 0..n (1 global qubit color)
    // - Check color(s): X and Z checks of equal multiplicity share one color (1 global check color when all mult == 1)
    // - Hub color: {hub_x, hub_z} (2 interchangeable side hubs)
    let mut buckets: Vec<Vec<u32>> = Vec::new();
    buckets.push((0..n as u32).collect());
    let mut mult_map: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
    for (i, &m) in hx_mults.iter().enumerate() {
        mult_map.entry(m).or_default().push((n + i) as u32);
    }
    for (j, &m) in hz_mults.iter().enumerate() {
        mult_map.entry(m).or_default().push((n + mu + j) as u32);
    }
    for (_m, verts) in mult_map {
        buckets.push(verts);
    }
    buckets.push(vec![hub_x as u32, hub_z as u32]);

    let init_pi = Partition::from_color_buckets(graph.nv, &buckets);
    let mut scratch = RefineScratch::new(graph.nv);
    // Start `scratch.work_steps` at the aggregate ledger's cumulative total so BOTH root
    // refinements, base-leaf construction, and matching-leaf search share ONE cap!
    scratch.work_steps = ledger.work_used;
    let agg_work_limit = ledger.work_limit;
    let clock_deadline = ledger.clock_deadline;

    // Hub-first split: base individualizes `hub_x` first, swap individualizes `hub_z` first.
    let mut base_pi = init_pi.clone();
    let _ = base_pi.individualize(hub_x as u32);
    let mut init_splitters = Vec::new();
    let mut pos = 0usize;
    while pos < graph.nv {
        init_splitters.push(pos as u32);
        pos += base_pi.cell_len[pos] as usize;
    }
    let base_root_hash = base_pi.refine(&graph, &init_splitters, &mut scratch);
    ledger.work_used = scratch.work_steps;
    if ledger.exhausted() {
        return None;
    }

    let mut swap_pi = init_pi;
    let _ = swap_pi.individualize(hub_z as u32);
    let swap_root_hash = swap_pi.refine(&graph, &init_splitters, &mut scratch);
    ledger.work_used = scratch.work_steps;
    if ledger.exhausted() || base_root_hash != swap_root_hash || !same_cell_structure(&base_pi, &swap_pi) {
        return None;
    }

    let mut target_cells: Vec<usize> = Vec::new();
    let mut trace_hashes: Vec<u64> = Vec::new();
    let mut base_traces: Vec<Vec<u64>> = Vec::new();
    let mut cur_pi = base_pi;
    while let Some(c_id) = cur_pi.select_target_cell(n) {
        if scratch.work_steps >= agg_work_limit
            || clock_deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            ledger.work_used = scratch.work_steps;
            return None;
        }
        let members = cur_pi.cell_members_sorted(c_id);
        let b = members[0];
        target_cells.push(c_id);
        let splitter = cur_pi.individualize(b);
        let mut trace = Vec::new();
        let h = cur_pi.refine_recording(&graph, &[splitter], &mut scratch, &mut trace);
        trace_hashes.push(h);
        base_traces.push(trace);
    }
    ledger.work_used = scratch.work_steps;
    if ledger.exhausted() || !cur_pi.is_discrete() {
        return None;
    }
    let base_leaf = cur_pi;

    // Lift known side-preserving qubit automorphisms to `TwoHubGraph` (fixing `hub_x`, `hub_z`)
    // for multi-level orbit pruning during the swap search.
    let mut lifted_gens: Vec<Vec<u32>> = Vec::new();
    if !known_aut_gens.is_empty() {
        let mut x_map: HashMap<&[u32], u32> = HashMap::with_capacity(mu);
        for i in 0..mu {
            let v = n + i;
            let nbrs = graph.neighbors(v);
            // Neighbors excluding `hub_x` (largest vertex id, so always at the end of sorted slice).
            x_map.insert(&nbrs[..nbrs.len().saturating_sub(1)], v as u32);
        }
        let mut z_map: HashMap<&[u32], u32> = HashMap::with_capacity(mu);
        for j in 0..mu {
            let v = n + mu + j;
            let nbrs = graph.neighbors(v);
            z_map.insert(&nbrs[..nbrs.len().saturating_sub(1)], v as u32);
        }
        let mut tmp_sup: Vec<u32> = Vec::new();
        for gamma in known_aut_gens {
            if gamma.len() != n {
                continue;
            }
            let mut full = vec![0u32; graph.nv];
            for (q, &img) in gamma.iter().enumerate() {
                full[q] = img as u32;
            }
            full[hub_x] = hub_x as u32;
            full[hub_z] = hub_z as u32;
            let mut ok = true;
            for i in 0..mu {
                let v = n + i;
                let nbrs = graph.neighbors(v);
                tmp_sup.clear();
                for &q in &nbrs[..nbrs.len().saturating_sub(1)] {
                    tmp_sup.push(gamma[q as usize] as u32);
                }
                tmp_sup.sort_unstable();
                if let Some(&img_v) = x_map.get(tmp_sup.as_slice()) {
                    full[v] = img_v;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                for j in 0..mu {
                    let v = n + mu + j;
                    let nbrs = graph.neighbors(v);
                    tmp_sup.clear();
                    for &q in &nbrs[..nbrs.len().saturating_sub(1)] {
                        tmp_sup.push(gamma[q as usize] as u32);
                    }
                    tmp_sup.sort_unstable();
                    if let Some(&img_v) = z_map.get(tmp_sup.as_slice()) {
                        full[v] = img_v;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && graph.is_automorphism(&full) {
                let mut inv = vec![0u32; graph.nv];
                for (u, &img) in full.iter().enumerate() {
                    inv[img as usize] = u as u32;
                }
                let same = inv == full;
                lifted_gens.push(full);
                if !same {
                    lifted_gens.push(inv);
                }
            }
        }
    }

    let gen_refs: Vec<&[u32]> = lifted_gens.iter().map(Vec::as_slice).collect();
    let res = find_two_hub_matching_leaf(
        &graph,
        &target_cells,
        &trace_hashes,
        &base_traces,
        &base_leaf,
        0,
        &swap_pi,
        &gen_refs,
        &mut scratch,
        &mut ledger.nodes_used,
        ledger.nodes_limit,
        agg_work_limit,
        clock_deadline,
    );
    ledger.work_used = scratch.work_steps;
    res
}

/// Overlap-cluster low-weight enrichment (`CODE-W5-AM1`):
/// Connects rows sharing `>= threshold` qubits; for each cluster of size `2..=12`, enumerates all
/// nonzero XOR sums of weight `<= w_cap` (coordinate-permutation equivariant, strictly bounded).
fn enrich_overlap_clusters_am1(
    n: usize,
    rows: &[BitVec],
    threshold: usize,
    w_cap: usize,
    ledger: &mut A2bBudgetLedger,
) -> Option<Vec<BitVec>> {
    const MAX_CLUSTER_SIZE: usize = 12;
    const MAX_BANK_ROWS: usize = 4096;

    if ledger.exhausted() {
        return None;
    }
    let m = rows.len();
    if m == 0 || w_cap == 0 {
        return Some(Vec::new());
    }
    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, r) in rows.iter().enumerate() {
        let sup = r.support();
        for &q in &sup {
            inc[q].push(i as u32);
        }
        sups.push(sup);
    }

    let mut pair_inc = 0usize;
    for list in &inc {
        let d = list.len();
        pair_inc = pair_inc.saturating_add(d.saturating_mul(d.saturating_sub(1)) / 2);
        if pair_inc > W26_MAX_PAIR_INCIDENCES {
            return None;
        }
    }
    if !ledger.charge_work((pair_inc as u64).saturating_add(m as u64).max(1)) {
        return None;
    }

    let mut visited = vec![false; m];
    let mut ov_cnt = vec![0u16; m];
    let mut touched: Vec<u32> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    let mut bank: HashSet<BitVec> = HashSet::with_capacity(m.min(MAX_BANK_ROWS));
    for r in rows {
        bank.insert(r.clone());
    }

    for start in 0..m {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp: Vec<usize> = Vec::new();
        while let Some(u) = queue.pop() {
            comp.push(u);
            touched.clear();
            for &q in &sups[u] {
                for &v_u32 in &inc[q] {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        if ov_cnt[v] == 0 {
                            touched.push(v_u32);
                        }
                        ov_cnt[v] = ov_cnt[v].saturating_add(1);
                    }
                }
            }
            for &v_u32 in &touched {
                let v = v_u32 as usize;
                let cnt = ov_cnt[v] as usize;
                ov_cnt[v] = 0;
                if cnt >= threshold && !visited[v] {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        if (2..=MAX_CLUSTER_SIZE).contains(&comp.len()) {
            let k = comp.len();
            let total = 1usize << k;
            if !ledger.charge_work(total as u64) {
                return None;
            }
            let mut cur = BitVec::zeros(n);
            let mut prev_gray = 0usize;
            for step in 1..total {
                let gray = step ^ (step >> 1);
                let bit = (gray ^ prev_gray).trailing_zeros() as usize;
                prev_gray = gray;
                cur.xor_assign(&rows[comp[bit]]);
                let wt = cur.weight();
                if (1..=w_cap).contains(&wt) && bank.insert(cur.clone()) && bank.len() > MAX_BANK_ROWS
                {
                    return None;
                }
            }
        }
    }

    let mut out: Vec<BitVec> = bank.into_iter().collect();
    out.sort_unstable_by(cmp_canonical_row);
    Some(out)
}

/// Exact GF(2) Gram-matrix rank `rank(H * H^T) = dim(R / (R cap R^perp))`, invariant under
/// every physical qubit permutation and every row-basis change (`CODE-W5-AM1` fast-bailout).
fn sparse_gram_rank_f2(n: usize, rows: &[BitVec]) -> usize {
    let m = rows.len();
    if m == 0 {
        return 0;
    }
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut sups: Vec<Vec<usize>> = Vec::with_capacity(m);
    for (i, r) in rows.iter().enumerate() {
        let sup = r.support();
        for &q in &sup {
            inc[q].push(i);
        }
        sups.push(sup);
    }
    let mut basis = F2Basis::new(m);
    for sup in &sups {
        let mut g = BitVec::zeros(m);
        for &q in sup {
            for &j in &inc[q] {
                g.toggle(j);
            }
        }
        if !g.is_zero() {
            basis.add(g);
        }
    }
    basis.rank()
}

/// General two-hub `X <-> Z` sector-exchange finder (`CODE-W5-AM1`):
/// 1. Raw original-row two-hub search (preserving duplicate & empty row multiplicities).
/// 2. If uncertified and ranks match: bounded small-rank exact span, `W26-SymCanon` canonical rows
///    (when enabled), and bounded overlap-cluster low-weight enrichment (`code30` + basis-shifted codes).
/// Returns `None` (`unknown`) cleanly if uncertified within deterministic work/time bounds.
pub fn discover_sector_exchange_am1(
    code: &CSSCode,
    known_aut_gens: &[Vec<usize>],
    cfg: AutoConfig,
    clock_free: bool,
    canon_rows: Option<&(Vec<BitVec>, Vec<BitVec>)>,
) -> Option<SectorExchangeCert> {
    let total_nnz: u64 = code
        .hx
        .iter()
        .chain(code.hz.iter())
        .map(|r| r.weight() as u64)
        .sum();
    let est_edges = total_nnz
        .saturating_mul(2)
        .saturating_add((code.hx.len() + code.hz.len()) as u64);
    let agg_work_limit = 2_500_000u64.max(est_edges.saturating_mul(12)).min(6_000_000);
    let clock_deadline =
        (!clock_free).then(|| Instant::now() + Duration::from_millis(cfg.exchange_time_ms));
    let mut ledger = A2bBudgetLedger::new(
        agg_work_limit,
        cfg.exchange_refine_nodes.min(512),
        clock_deadline,
    );
    discover_sector_exchange_am1_with_ledger(code, known_aut_gens, cfg, canon_rows, &mut ledger)
}

fn discover_sector_exchange_am1_with_ledger(
    code: &CSSCode,
    known_aut_gens: &[Vec<usize>],
    cfg: AutoConfig,
    canon_rows: Option<&(Vec<BitVec>, Vec<BitVec>)>,
    ledger: &mut A2bBudgetLedger,
) -> Option<SectorExchangeCert> {
    if code.bx.rank() != code.bz.rank() || ledger.exhausted() {
        return None;
    }
    let verify_cost: u64 = code
        .hx
        .iter()
        .chain(code.hz.iter())
        .map(|r| r.weight() as u64)
        .sum::<u64>()
        .saturating_add(code.n as u64)
        .max(1);
    // Fast exact algebraic invariant: `rank(H_X H_X^T) == rank(H_Z H_Z^T)` (rejects non-self-dual
    // codes like `code10/23/24` before any backtracking or span enrichment).
    if code.hx.len() <= 3200 && code.hz.len() <= 3200 {
        if !ledger.charge_work(verify_cost) {
            return None;
        }
        let rx_g = sparse_gram_rank_f2(code.n, &code.hx);
        let rz_g = sparse_gram_rank_f2(code.n, &code.hz);
        if rx_g != rz_g {
            return None;
        }
    }

    // Stage 1: Raw original-row two-hub exchange (preserving empty & duplicate row multiplicities).
    if code.hx.len() == code.hz.len() && !ledger.exhausted() {
        let mut hx_empty: Vec<usize> = Vec::new();
        let mut hz_empty: Vec<usize> = Vec::new();
        let mut hx_by_bv: HashMap<&BitVec, Vec<usize>> = HashMap::with_capacity(code.hx.len());
        let mut hz_by_bv: HashMap<&BitVec, Vec<usize>> = HashMap::with_capacity(code.hz.len());
        for (i, r) in code.hx.iter().enumerate() {
            if r.is_zero() {
                hx_empty.push(i);
            } else {
                hx_by_bv.entry(r).or_default().push(i);
            }
        }
        for (j, r) in code.hz.iter().enumerate() {
            if r.is_zero() {
                hz_empty.push(j);
            } else {
                hz_by_bv.entry(r).or_default().push(j);
            }
        }
        if hx_empty.len() == hz_empty.len() && hx_by_bv.len() == hz_by_bv.len() {
            let mut hx_groups: Vec<(BitVec, Vec<usize>)> = hx_by_bv
                .into_iter()
                .map(|(r, idxs)| (r.clone(), idxs))
                .collect();
            let mut hz_groups: Vec<(BitVec, Vec<usize>)> = hz_by_bv
                .into_iter()
                .map(|(r, idxs)| (r.clone(), idxs))
                .collect();
            hx_groups.sort_unstable_by(|a, b| cmp_canonical_row(&a.0, &b.0));
            hz_groups.sort_unstable_by(|a, b| cmp_canonical_row(&a.0, &b.0));

            let hx_u: Vec<BitVec> = hx_groups.iter().map(|(r, _)| r.clone()).collect();
            let hz_u: Vec<BitVec> = hz_groups.iter().map(|(r, _)| r.clone()).collect();
            let hx_mults: Vec<usize> = hx_groups.iter().map(|(_, v)| v.len()).collect();
            let hz_mults: Vec<usize> = hz_groups.iter().map(|(_, v)| v.len()).collect();
            let mu = hx_u.len();

            if let Some(perm) = search_two_hub_exchange(
                code.n,
                &hx_u,
                &hx_mults,
                &hz_u,
                &hz_mults,
                known_aut_gens,
                ledger,
            ) {
                let tau: Vec<usize> = perm[..code.n].iter().map(|&x| x as usize).collect();
                let m = code.hx.len();
                let mut x_to_z = vec![usize::MAX; m];
                let mut z_to_x = vec![usize::MAX; m];
                for (&xi, &zi) in hx_empty.iter().zip(hz_empty.iter()) {
                    x_to_z[xi] = zi;
                    z_to_x[zi] = xi;
                }
                let mut map_ok = true;
                for i in 0..mu {
                    let img = perm[code.n + i] as usize;
                    if img < code.n + mu || img >= code.n + 2 * mu {
                        map_ok = false;
                        break;
                    }
                    let j = img - (code.n + mu);
                    if hx_groups[i].1.len() != hz_groups[j].1.len() {
                        map_ok = false;
                        break;
                    }
                    for (&xi, &zi) in hx_groups[i].1.iter().zip(hz_groups[j].1.iter()) {
                        x_to_z[xi] = zi;
                    }
                }
                if map_ok {
                    for j in 0..mu {
                        let img = perm[code.n + mu + j] as usize;
                        if img < code.n || img >= code.n + mu {
                            map_ok = false;
                            break;
                        }
                        let i = img - code.n;
                        if hz_groups[j].1.len() != hx_groups[i].1.len() {
                            map_ok = false;
                            break;
                        }
                        for (&zi, &xi) in hz_groups[j].1.iter().zip(hx_groups[i].1.iter()) {
                            z_to_x[zi] = xi;
                        }
                    }
                }
                if map_ok {
                    let cert = SectorExchangeCert::new_raw(tau, x_to_z, z_to_x);
                    let _ = ledger.charge_work(verify_cost);
                    if verify_sector_exchange_cert(code, &cert) {
                        return Some(cert);
                    }
                }
            }
        }
    }

    if ledger.exhausted() {
        return None;
    }

    // Helper for span-mode two-hub attempts followed by independent original-matrix span verification.
    let try_span_rows =
        |xr: &[BitVec], zr: &[BitVec], ledger: &mut A2bBudgetLedger| -> Option<SectorExchangeCert> {
            if xr.is_empty() || xr.len() != zr.len() || ledger.exhausted() {
                return None;
            }
            let ones = vec![1usize; xr.len()];
            let perm = search_two_hub_exchange(
                code.n,
                xr,
                &ones,
                zr,
                &ones,
                known_aut_gens,
                ledger,
            )?;
            let tau: Vec<usize> = perm[..code.n].iter().map(|&x| x as usize).collect();
            let cert = SectorExchangeCert::new_span(tau);
            let _ = ledger.charge_work(verify_cost);
            if verify_sector_exchange_cert(code, &cert) {
                Some(cert)
            } else {
                None
            }
        };

    // Stage 2a: Exact low-weight row space for tiny ranks (`rank <= 15`, e.g. Steane / small basis shifts).
    if code.bx.rank() > 0
        && code.bx.rank() <= W26_EXACT_MAX_RANK
        && cfg.enable_small_enrichment
        && ledger.charge_work(1u64 << code.bx.rank().min(16))
    {
        if let (Some(ex_x), Some(ex_z)) = (
            exact_sector_rows_w26(code.n, &code.bx),
            exact_sector_rows_w26(code.n, &code.bz),
        ) {
            if let Some(cert) = try_span_rows(&ex_x, &ex_z, ledger) {
                return Some(cert);
            }
        }
    }

    if ledger.exhausted() {
        return None;
    }

    // Stage 2b: `W26-SymCanon` canonicalized presentations (when enabled).
    if let Some((hx_c, hz_c)) = canon_rows {
        let hx_u = dedup_nonzero(hx_c);
        let hz_u = dedup_nonzero(hz_c);
        if let Some(cert) = try_span_rows(&hx_u, &hz_u, ledger) {
            return Some(cert);
        }
    }

    if ledger.exhausted() {
        return None;
    }

    // Stage 2c: Bounded overlap-cluster low-weight enrichment (recovers basis-shifted local-patch
    // self-duality such as QT `code30` while remaining O(ms) and coordinate-equivariant).
    if code.bx.rank() > 0 && code.n <= 4096 && code.hx.len() <= 2048 && code.hz.len() <= 2048 {
        let hx_u = dedup_nonzero(&code.hx);
        let hz_u = dedup_nonzero(&code.hz);
        let w_cap = hx_u
            .iter()
            .chain(hz_u.iter())
            .map(BitVec::weight)
            .max()
            .unwrap_or(0)
            .min(W26_MAX_CANON_WEIGHT);
        if w_cap > 0 {
            for threshold in [3usize, 2, 4] {
                if ledger.exhausted() {
                    break;
                }
                let Some(bx_rows) =
                    enrich_overlap_clusters_am1(code.n, &hx_u, threshold, w_cap, ledger)
                else {
                    continue;
                };
                let Some(bz_rows) =
                    enrich_overlap_clusters_am1(code.n, &hz_u, threshold, w_cap, ledger)
                else {
                    continue;
                };
                if bx_rows.len() == bz_rows.len()
                    && (bx_rows.len() > hx_u.len() || bz_rows.len() > hz_u.len())
                {
                    if let Some(cert) = try_span_rows(&bx_rows, &bz_rows, ledger) {
                        return Some(cert);
                    }
                }
            }
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn find_matching_iso_leaf(
    g1: &TannerGraph,
    g2: &TannerGraph,
    base_target_cells: &[usize],
    base_trace_hashes: &[u64],
    base_traces: &[Vec<u64>],
    base_leaf: &Partition,
    level: usize,
    cand_pi: &Partition,
    scratch: &mut RefineScratch,
    nodes_used: &mut usize,
    max_nodes: usize,
    work_limit: u64,
    clock_deadline: Option<Instant>,
) -> Option<Vec<u32>> {
    if budget_exhausted(
        *nodes_used,
        max_nodes,
        scratch.work_steps,
        work_limit,
        clock_deadline,
    ) {
        return None;
    }
    if level == base_target_cells.len() {
        if cand_pi.is_discrete() {
            let perm = leaf_bijection(base_leaf, cand_pi);
            if g1.is_isomorphism(g2, &perm) {
                return Some(perm);
            }
        }
        return None;
    }
    let target_cell = base_target_cells[level];
    let members = cand_pi.cell_members_sorted(target_cell);
    let expected_hash = base_trace_hashes[level];
    let expected_trace = &base_traces[level];

    for c in members {
        if budget_exhausted(
            *nodes_used,
            max_nodes,
            scratch.work_steps,
            work_limit,
            clock_deadline,
        ) {
            return None;
        }
        *nodes_used += 1;
        let mut next_pi = cand_pi.clone();
        let splitter = next_pi.individualize(c);
        if next_pi.refine_matching(g2, &[splitter], scratch, expected_trace)
            != Some(expected_hash)
        {
            continue;
        }
        if let Some(perm) = find_matching_iso_leaf(
            g1,
            g2,
            base_target_cells,
            base_trace_hashes,
            base_traces,
            base_leaf,
            level + 1,
            &next_pi,
            scratch,
            nodes_used,
            max_nodes,
            work_limit,
            clock_deadline,
        ) {
            return Some(perm);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn are_stripes_isomorphic_on_rows(
    n: usize,
    h1_raw: &[BitVec],
    s1_raw: &[BitVec],
    h2_raw: &[BitVec],
    s2_raw: &[BitVec],
    h1_d: &[BitVec],
    s1_d: &[BitVec],
    h2_d: &[BitVec],
    s2_d: &[BitVec],
    gens2: &[Vec<usize>],
    clock_free: bool,
) -> bool {
    if h1_d.len() != h2_d.len() || s1_d.len() != s2_d.len() {
        return false;
    }

    // Fast structural degree-profile fingerprint check.
    let profile = |rows: &[BitVec]| -> (Vec<usize>, Vec<u32>) {
        let mut rw: Vec<usize> = rows.iter().map(|r| r.weight()).collect();
        rw.sort_unstable();
        let mut cd = vec![0u32; n];
        for r in rows {
            for q in r.support() {
                cd[q] += 1;
            }
        }
        cd.sort_unstable();
        (rw, cd)
    };
    if profile(h1_d) != profile(h2_d) || profile(s1_d) != profile(s2_d) {
        return false;
    }

    let g1 = TannerGraph::from_dedup_rows(n, h1_d, s1_d);
    let g2 = TannerGraph::from_dedup_rows(n, h2_d, s2_d);
    let mut scratch = RefineScratch::new(g1.nv);

    let init_pi = |g: &TannerGraph, sc: &mut RefineScratch| -> (Partition, u64) {
        let mut pi = Partition::from_color_ranges(&[
            (0, g.n),
            (g.n, g.n + g.mx),
            (g.n + g.mx, g.nv),
        ]);
        let mut splitters = Vec::new();
        let mut p = 0usize;
        while p < g.nv {
            splitters.push(p as u32);
            p += pi.cell_len[p] as usize;
        }
        let h = pi.refine(g, &splitters, sc);
        (pi, h)
    };
    let (root_pi1, hash1) = init_pi(&g1, &mut scratch);
    let (root_pi2, hash2) = init_pi(&g2, &mut scratch);
    if hash1 != hash2 || !same_cell_structure(&root_pi1, &root_pi2) {
        return false;
    }

    // Build leftmost base path on `g1`.
    let mut target_cells: Vec<usize> = Vec::new();
    let mut trace_hashes: Vec<u64> = Vec::new();
    let mut base_traces: Vec<Vec<u64>> = Vec::new();
    let mut cur_pi = root_pi1;
    while let Some(c_id) = cur_pi.select_target_cell(g1.n) {
        if clock_free && scratch.work_steps >= W26_MAX_BASE_WORK {
            return false;
        }
        let members = cur_pi.cell_members_sorted(c_id);
        let b = members[0];
        target_cells.push(c_id);
        let splitter = cur_pi.individualize(b);
        let mut trace = Vec::new();
        let h = cur_pi.refine_recording(&g1, &[splitter], &mut scratch, &mut trace);
        trace_hashes.push(h);
        base_traces.push(trace);
    }
    let base_leaf = cur_pi;
    if clock_free && !base_leaf.is_discrete() {
        return false;
    }

    // Lift known `gens2` onto `g2` for Theorem `A2.4` level-0 orbit pruning.
    let mut lifted_g2: Vec<Vec<u32>> = Vec::new();
    if !gens2.is_empty() {
        let mut x_map: HashMap<&[u32], u32> = HashMap::with_capacity(g2.mx);
        for i in 0..g2.mx {
            let v = g2.n + i;
            x_map.insert(g2.neighbors(v), v as u32);
        }
        let mut z_map: HashMap<&[u32], u32> = HashMap::with_capacity(g2.mz);
        for i in 0..g2.mz {
            let v = g2.n + g2.mx + i;
            z_map.insert(g2.neighbors(v), v as u32);
        }
        let mut tmp_sup: Vec<u32> = Vec::new();
        for gamma in gens2 {
            if gamma.len() != n {
                continue;
            }
            let mut full = vec![0u32; g2.nv];
            for (q, &img) in gamma.iter().enumerate() {
                full[q] = img as u32;
            }
            let mut ok = true;
            for i in 0..g2.mx {
                let v = g2.n + i;
                tmp_sup.clear();
                for &q in g2.neighbors(v) {
                    tmp_sup.push(gamma[q as usize] as u32);
                }
                tmp_sup.sort_unstable();
                if let Some(&img_v) = x_map.get(tmp_sup.as_slice()) {
                    full[v] = img_v;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                for i in 0..g2.mz {
                    let v = g2.n + g2.mx + i;
                    tmp_sup.clear();
                    for &q in g2.neighbors(v) {
                        tmp_sup.push(gamma[q as usize] as u32);
                    }
                    tmp_sup.sort_unstable();
                    if let Some(&img_v) = z_map.get(tmp_sup.as_slice()) {
                        full[v] = img_v;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && g2.is_automorphism(&full) {
                let mut inv = vec![0u32; g2.nv];
                for (u, &img) in full.iter().enumerate() {
                    inv[img as usize] = u as u32;
                }
                let same = inv == full;
                lifted_g2.push(full);
                if !same {
                    lifted_g2.push(inv);
                }
            }
        }
    }

    // Zero-trust GF(2) verification closure on ORIGINAL `(h1_raw, s1_raw)` vs `(h2_raw, s2_raw)`.
    let verify_psi = |iso_perm: &[u32]| -> bool {
        let psi: Vec<usize> = iso_perm[..n].iter().map(|&x| x as usize).collect();
        if validate_permutation(&psi, n, "stripe_iso").is_err() {
            return false;
        }
        let h1_p: Vec<BitVec> = h1_raw.iter().map(|r| r.permute(&psi)).collect();
        let s1_p: Vec<BitVec> = s1_raw.iter().map(|r| r.permute(&psi)).collect();
        F2Basis::from_rows(n, &h1_p).same_span(&F2Basis::from_rows(n, h2_raw))
            && F2Basis::from_rows(n, &s1_p).same_span(&F2Basis::from_rows(n, s2_raw))
    };

    let clock_deadline = (!clock_free).then(|| Instant::now() + Duration::from_millis(25));
    let work_limit = if clock_free {
        scratch.work_steps.saturating_add(W26_MAX_A2A_WORK)
    } else {
        u64::MAX
    };
    let max_nodes = 512usize;
    let mut nodes_used = 0usize;

    if target_cells.is_empty() {
        if let Some(iso_perm) = find_matching_iso_leaf(
            &g1,
            &g2,
            &target_cells,
            &trace_hashes,
            &base_traces,
            &base_leaf,
            0,
            &root_pi2,
            &mut scratch,
            &mut nodes_used,
            max_nodes,
            work_limit,
            clock_deadline,
        ) {
            return verify_psi(&iso_perm);
        }
        return false;
    }

    let members0 = root_pi2.cell_members_sorted(target_cells[0]);
    let mut done0 = vec![false; g2.nv];
    let mut q0: Vec<u32> = Vec::new();
    for &c in &members0 {
        if done0[c as usize] {
            continue;
        }
        if budget_exhausted(
            nodes_used,
            max_nodes,
            scratch.work_steps,
            work_limit,
            clock_deadline,
        ) {
            break;
        }
        nodes_used += 1;
        let mut next_pi = root_pi2.clone();
        let splitter = next_pi.individualize(c);
        if next_pi.refine_matching(&g2, &[splitter], &mut scratch, &base_traces[0])
            == Some(trace_hashes[0])
        {
            if let Some(iso_perm) = find_matching_iso_leaf(
                &g1,
                &g2,
                &target_cells,
                &trace_hashes,
                &base_traces,
                &base_leaf,
                1,
                &next_pi,
                &mut scratch,
                &mut nodes_used,
                max_nodes,
                work_limit,
                clock_deadline,
            ) {
                if verify_psi(&iso_perm) {
                    return true;
                }
            }
        }
        done0[c as usize] = true;
        q0.push(c);
        while let Some(u) = q0.pop() {
            for g in &lifted_g2 {
                let img = g[u as usize];
                if !done0[img as usize] {
                    done0[img as usize] = true;
                    q0.push(img);
                }
            }
        }
    }
    false
}

/// Wave 7 `W7-A2` (`Cond A5a-SS-3, 6`, Theorem `A5.5`):
/// Zero-trust stripe-to-stripe isomorphism detector within the same CSS sector.
/// Returns `true` ONLY after explicitly verifying a qubit bijection `psi` with
/// `same_span(psi(h1), h2) && same_span(psi(s1), s2)` over GF(2)!
pub fn are_stripes_isomorphic(
    n1: usize,
    h1: &[BitVec],
    s1: &[BitVec],
    n2: usize,
    h2: &[BitVec],
    s2: &[BitVec],
    gens2: &[Vec<usize>],
) -> bool {
    are_stripes_isomorphic_w26(n1, h1, s1, n2, h2, s2, gens2, false)
}

/// Addendum 18c / `W27-BC` (`Theorem W27-BC.1`): Clock-free (`Cond W21-SHARD-1`) two-stage
/// stripe isomorphism detector with canonical RREF-invariant fallback when `w26_sym_canon == true`.
#[allow(clippy::too_many_arguments)]
pub fn are_stripes_isomorphic_w26(
    n1: usize,
    h1: &[BitVec],
    s1: &[BitVec],
    n2: usize,
    h2: &[BitVec],
    s2: &[BitVec],
    gens2: &[Vec<usize>],
    w26_sym_canon: bool,
) -> bool {
    are_stripes_isomorphic_w26_cfg(
        n1,
        h1,
        s1,
        n2,
        h2,
        s2,
        gens2,
        w26_sym_canon,
        w26_sym_canon,
    )
}

/// Wave 28 `W28-SymFast` (`Theorem W28-5c.3`): Zero-drift per-stripe memoization for
/// `are_stripes_isomorphic_w26_cfg` with exact `(rank_h, rank_s)` pre-filtering and lazy
/// `canonicalize_sector_w26` evaluation (`<= 2S` total canonicalizations across `S` stripes!).
pub struct PreparedStripeIso<'a> {
    pub n: usize,
    pub h_raw: &'a [BitVec],
    pub s_raw: &'a [BitVec],
    pub h_dedup: Vec<BitVec>,
    pub s_dedup: Vec<BitVec>,
    bases: std::sync::OnceLock<(F2Basis, F2Basis)>,
    canon_dedup: std::sync::OnceLock<(Vec<BitVec>, Vec<BitVec>)>,
}

impl<'a> PreparedStripeIso<'a> {
    pub fn new(n: usize, h_raw: &'a [BitVec], s_raw: &'a [BitVec]) -> Self {
        Self {
            n,
            h_raw,
            s_raw,
            h_dedup: dedup_nonzero(h_raw),
            s_dedup: dedup_nonzero(s_raw),
            bases: std::sync::OnceLock::new(),
            canon_dedup: std::sync::OnceLock::new(),
        }
    }

    fn bases(&self) -> &(F2Basis, F2Basis) {
        self.bases.get_or_init(|| {
            (
                F2Basis::from_rows(self.n, self.h_raw),
                F2Basis::from_rows(self.n, self.s_raw),
            )
        })
    }

    pub fn ranks(&self) -> (usize, usize) {
        let (bh, bs) = self.bases();
        (bh.rank(), bs.rank())
    }

    fn w26_dedup(&self) -> &(Vec<BitVec>, Vec<BitVec>) {
        self.canon_dedup.get_or_init(|| {
            let (bh, bs) = self.bases();
            (
                dedup_nonzero(&canonicalize_sector_w26(self.n, self.h_raw, bh)),
                dedup_nonzero(&canonicalize_sector_w26(self.n, self.s_raw, bs)),
            )
        })
    }
}

/// Wave 28 `W28-SymFast`: Exact zero-drift prepared stripe isomorphism check.
pub fn are_stripes_isomorphic_prepared(
    a: &PreparedStripeIso<'_>,
    b: &PreparedStripeIso<'_>,
    gens2: &[Vec<usize>],
    w26_sym_canon: bool,
    clock_free: bool,
) -> bool {
    if a.n == 0 || a.n != b.n {
        return false;
    }
    if a.h_dedup == b.h_dedup && a.s_dedup == b.s_dedup {
        return true;
    }
    let clock_free = w26_sym_canon || clock_free;
    if are_stripes_isomorphic_on_rows(
        a.n,
        a.h_raw,
        a.s_raw,
        b.h_raw,
        b.s_raw,
        &a.h_dedup,
        &a.s_dedup,
        &b.h_dedup,
        &b.s_dedup,
        gens2,
        clock_free,
    ) {
        return true;
    }
    if !w26_sym_canon {
        return false;
    }
    if a.ranks() != b.ranks() {
        return false;
    }
    let (h1_c, s1_c) = a.w26_dedup();
    let (h2_c, s2_c) = b.w26_dedup();
    are_stripes_isomorphic_on_rows(
        a.n, a.h_raw, a.s_raw, b.h_raw, b.s_raw, h1_c, s1_c, h2_c, s2_c, gens2, clock_free,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn are_stripes_isomorphic_w26_cfg(
    n1: usize,
    h1: &[BitVec],
    s1: &[BitVec],
    n2: usize,
    h2: &[BitVec],
    s2: &[BitVec],
    gens2: &[Vec<usize>],
    w26_sym_canon: bool,
    clock_free: bool,
) -> bool {
    let clock_free = w26_sym_canon || clock_free;
    if n1 == 0 || n1 != n2 {
        return false;
    }
    let a = PreparedStripeIso::new(n1, h1, s1);
    let b = PreparedStripeIso::new(n2, h2, s2);
    are_stripes_isomorphic_prepared(&a, &b, gens2, w26_sym_canon, clock_free)
}

/// Filter generators for `--profile lp` keeping ALL generators that preserve both LP tensor
/// blocks (`< first_sites` vs `>= first_sites`) (`A2-LP-Split`, Theorem `A1.1`).
///
/// `lp_sector_problems` passes all block-preserving generators to `Z/X-anchor` and restricts
/// to stripe-preserving generators only when inducing `local_generators` for `Z/X-stripe`.
pub fn filter_lp_block_generators(code: &CSSCode, generators: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let Some(ref lp) = code.lp_layout else {
        return generators.to_vec();
    };
    let first_sites = lp.first_sites();
    generators
        .iter()
        .filter(|gen| {
            !gen.iter()
                .enumerate()
                .any(|(s, &img)| (s < first_sites) != (img < first_sites))
        })
        .cloned()
        .collect()
}

/// Filter generators for `--profile lp` so every generator preserves both LP tensor blocks
/// and induces a uniform action across LP stripes (per `verify/soundness_audit.md` `A2a/b`).
pub fn filter_lp_compatible_generators(code: &CSSCode, generators: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let Some(ref lp) = code.lp_layout else {
        return generators.to_vec();
    };
    let first_sites = lp.first_sites();
    let fiber = lp.block_size;

    // Build stripe coordinate maps for both Z and X stripes.
    let stripes_z: Vec<Vec<usize>> = (0..lp.sc)
        .map(|b| (0..lp.sa).map(|a| a * lp.sc + b).collect())
        .collect();
    let stripes_x: Vec<Vec<usize>> = (0..lp.sa)
        .map(|a| (0..lp.sc).map(|b| a * lp.sc + b).collect())
        .collect();

    let preserves_stripes = |gen: &[usize], stripes: &[Vec<usize>]| -> bool {
        let sites: Vec<Vec<usize>> = stripes
            .iter()
            .map(|blocks| {
                blocks
                    .iter()
                    .flat_map(|&b| (0..fiber).map(move |off| b * fiber + off))
                    .collect()
            })
            .collect();
        let mut coords = vec![(usize::MAX, usize::MAX); code.n];
        for (si, row) in sites.iter().enumerate() {
            for (loc, &s) in row.iter().enumerate() {
                coords[s] = (si, loc);
            }
        }
        let mut common: Option<Vec<usize>> = None;
        for row in &sites {
            let mut target_st: Option<usize> = None;
            let mut local = Vec::with_capacity(row.len());
            for &s in row {
                let (st, loc) = coords[gen[s]];
                if st == usize::MAX {
                    return false;
                }
                if let Some(ts) = target_st {
                    if ts != st {
                        return false;
                    }
                } else {
                    target_st = Some(st);
                }
                local.push(loc);
            }
            if let Some(ref prev) = common {
                if prev != &local {
                    return false;
                }
            } else {
                common = Some(local);
            }
        }
        true
    };

    generators
        .iter()
        .filter(|gen| {
            // Must preserve tensor blocks `< first_sites` vs `>= first_sites`.
            if gen
                .iter()
                .enumerate()
                .any(|(s, &img)| (s < first_sites) != (img < first_sites))
            {
                return false;
            }
            preserves_stripes(gen, &stripes_z) && preserves_stripes(gen, &stripes_x)
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod w27_bc_stripe_tests {
    use super::*;

    #[test]
    fn canonical_stripe_match_recovers_reversed_stabilizer_rref() {
        let n = 6;
        let row = |support: &[usize]| {
            let mut r = BitVec::zeros(n);
            for &q in support {
                r.set(q);
            }
            r
        };
        let reverse = [5usize, 4, 3, 2, 1, 0];

        let h1 = vec![row(&[3, 4])];
        let h2 = vec![row(&[1, 2])];
        let s1 = vec![row(&[0, 3, 4, 5]), row(&[1, 2, 3, 4, 5])];
        let s2 = vec![row(&[0, 1, 2, 5]), row(&[3, 4, 5])];

        let mapped_h: Vec<BitVec> = h1.iter().map(|r| r.permute(&reverse)).collect();
        let mapped_s: Vec<BitVec> = s1.iter().map(|r| r.permute(&reverse)).collect();
        assert!(F2Basis::from_rows(n, &mapped_h).same_span(&F2Basis::from_rows(n, &h2)));
        assert!(F2Basis::from_rows(n, &mapped_s).same_span(&F2Basis::from_rows(n, &s2)));

        // Raw RREF stabilizer weight multisets are {4, 5} vs {3, 4}; canonical mode recovers it!
        assert!(!are_stripes_isomorphic(n, &h1, &s1, n, &h2, &s2, &[]));
        assert!(are_stripes_isomorphic_w26(
            n, &h1, &s1, n, &h2, &s2, &[], true
        ));
    }

    #[test]
    fn w6_seal0_a2b_aggregate_budget_never_resets_across_presentations() {
        // Build Steane [[7,1,3]] with full-rank basis-shifted H_Z (`r0^r1`, `r1^r2`, `r2`: rank 3,
        // same span as H_X!) so raw fails or Stage 2a/2c would run under one shared aggregate ledger.
        let hx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let hz = vec![vec![0, 1, 4, 5], vec![1, 2, 3, 4], vec![3, 4, 5, 6]];
        let code = CSSCode::from_sparse(
            Some("steane_a2b_cap".into()),
            7,
            &hx,
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let cfg = AutoConfig::default();

        // 1. Tiny aggregate work budget (below Gram + root refine) MUST exhaust and return None
        //    without resetting across Stage 1 / Stage 2a / Stage 2b / Stage 2c!
        let mut tiny = A2bBudgetLedger::new(10, 512, None);
        assert!(discover_sector_exchange_am1_with_ledger(&code, &[], cfg, None, &mut tiny).is_none());
        assert!(tiny.exhausted());

        // 2. Zero node budget MUST exhaust immediately and return None.
        let mut zero_nodes = A2bBudgetLedger::new(1_000_000, 0, None);
        assert!(
            discover_sector_exchange_am1_with_ledger(&code, &[], cfg, None, &mut zero_nodes)
                .is_none()
        );

        // 3. Normal aggregate budget succeeds and charges nonzero cumulative work > 0.
        let mut normal = A2bBudgetLedger::new(1_000_000, 512, None);
        let cert = discover_sector_exchange_am1_with_ledger(&code, &[], cfg, None, &mut normal)
            .expect("normal aggregate budget must certify Steane exchange");
        assert!(verify_sector_exchange_cert(&code, &cert));
        assert!(normal.work_used > 0 && normal.work_used < normal.work_limit);
    }

    #[test]
    fn w6_f2_n1a_sparse_refine_high_deg_and_abort_scratch_cleanliness() {
        // 1. Test both sparse `k << c_len` (counting sort `max_c <= 64`) and high-degree `max_c > 64` fallback!
        // Build a TannerGraph with 80 qubits + 2 checks (one touching 70 qubits -> high degree > 64!).
        let n = 80usize;
        let row_hi: Vec<usize> = (0..70).collect();
        let row_lo1: Vec<usize> = vec![0, 1, 2, 70, 71];
        let row_lo2: Vec<usize> = vec![3, 4, 72, 73, 74];
        let hx = vec![
            BitVec::from_support(n, &row_hi).unwrap(),
            BitVec::from_support(n, &row_lo1).unwrap(),
            BitVec::from_support(n, &row_lo2).unwrap(),
        ];
        let hz = vec![
            BitVec::from_support(n, &[0, 3, 75]).unwrap(),
            BitVec::from_support(n, &[1, 4, 76]).unwrap(),
        ];
        let g = TannerGraph::from_dedup_rows(n, &hx, &hz);
        let mut sc = RefineScratch::new(g.nv);
        let mut pi = Partition::from_color_ranges(&[
            (0, g.n),
            (g.n, g.n + g.mx),
            (g.n + g.mx, g.nv),
        ]);
        let mut init_splitters = Vec::new();
        let mut p = 0usize;
        while p < g.nv {
            init_splitters.push(p as u32);
            p += pi.cell_len[p] as usize;
        }
        let mut base_trace = Vec::new();
        let h_root = pi.refine_recording(&g, &init_splitters, &mut sc, &mut base_trace);
        assert!(sc.cnt.iter().all(|&x| x == 0), "cnt must be clean after refine_recording");
        assert!(sc.in_worklist.iter().all(|&b| !b), "in_worklist must be clean after refine_recording");
        assert!(sc.worklist.is_empty());

        // Verify partition invariants: inv[elems[pos]] == pos, cell_of[elems[pos]] == cell_start.
        let mut pos = 0usize;
        while pos < g.nv {
            let len = pi.cell_len[pos] as usize;
            assert!(len >= 1);
            assert_eq!(pi.cell_start[pos] as usize, pos);
            for q in pos..(pos + len) {
                let v = pi.elems[q] as usize;
                assert_eq!(pi.inv[v] as usize, q);
                assert_eq!(pi.cell_of[v] as usize, pos);
            }
            pos += len;
        }

        // Verify `refine_matching` succeeds on identical trace and returns identical hash.
        let mut pi_match = Partition::from_color_ranges(&[
            (0, g.n),
            (g.n, g.n + g.mx),
            (g.n + g.mx, g.nv),
        ]);
        assert_eq!(
            pi_match.refine_matching(&g, &init_splitters, &mut sc, &base_trace),
            Some(h_root)
        );
        assert!(sc.cnt.iter().all(|&x| x == 0));
        assert!(sc.in_worklist.iter().all(|&b| !b));

        // 2. Force early abort mid-refinement by corrupting token 0 (and token 1) of `expected_trace`!
        assert!(base_trace.len() >= 2);
        for corrupt_idx in [0usize, 1usize] {
            let mut bad_trace = base_trace.clone();
            bad_trace[corrupt_idx] ^= 1;
            let mut pi_abort = Partition::from_color_ranges(&[
                (0, g.n),
                (g.n, g.n + g.mx),
                (g.n + g.mx, g.nv),
            ]);
            let work_before = sc.work_steps;
            let res = pi_abort.refine_matching(&g, &init_splitters, &mut sc, &bad_trace);
            assert_eq!(res, None, "corrupted trace token {corrupt_idx} must abort");
            assert!(
                sc.work_steps >= work_before,
                "F2 early abort must NEVER refund work_steps"
            );
            assert!(
                sc.cnt.iter().all(|&x| x == 0),
                "F2 abort MUST zero every scratch.cnt entry (corrupt_idx={corrupt_idx})"
            );
            assert!(
                sc.in_worklist.iter().all(|&b| !b),
                "F2 abort MUST clear every scratch.in_worklist flag (corrupt_idx={corrupt_idx})"
            );
            assert!(sc.worklist.is_empty());
        }

        // 3. After forced aborts, verify full `discover_symmetries` on Steane [[7,1,3]] still finds
        //    all symmetries cleanly (single orbit of size 7, |Aut| = 168)!
        let shx = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let steane = CSSCode::from_sparse(
            Some("steane_f2_n1a".into()),
            7,
            &shx,
            &shx,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let sym = discover_symmetries(&steane, AutoConfig::default());
        let orbs = crate::SymmetryOrbits::compute(7, &sym.generators, 1).unwrap();
        assert_eq!(orbs.representatives.len(), 1, "Steane must collapse to 1 orbit");
    }
}
