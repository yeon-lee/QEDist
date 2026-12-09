//! `CODE-W5-AM3a`: General Matrix-Only Disjoint Dual-Logical Lower Bound Certificate
//! & Independent Zero-Trust Verifier.
//!
//! Theorem (Disjoint Dual-Logical Intersection Bound):
//! For any CSS code `(H_X, H_Z)` with `k = n - rank(H_X) - rank(H_Z) > 0`, let the target
//! sector be `S ∈ {X, Z}` with dual sector `D = opposite(S)` (`H_check`, `H_opp` for `D`).
//! Suppose there exist `k` families `F_1, ..., F_k` of dual logical supports such that:
//!   1. Every `u ∈ F_j` satisfies `H_check u = 0 (mod 2)` and `u ∉ row(H_opp)`.
//!   2. For each `j`, all `u ∈ F_j` lie in the SAME homology class: `u ⊕ u_0^{(j)} ∈ row(H_opp)`.
//!   3. For each `j`, the supports in `F_j` are pairwise qubit-disjoint.
//!   4. The `k` classes `[u_0^{(1)}], ..., [u_0^{(k)}]` are linearly independent in
//!      `ker(H_check) / row(H_opp)` (equivalently `rank(row(H_opp) ∪ {u_0^{(1)}, ..., u_0^{(k)}}) = rank(H_opp) + k`).
//!
//! Then `[u_0^{(1)}], ..., [u_0^{(k)}]` span the entire dual logical space. Any nontrivial
//! target logical `v ∈ ker(H_opp) \ row(H_check)` must anticommute with at least one basis
//! class `[u_0^{(j)}]`, hence with EVERY `u ∈ F_j` (since `v ∈ ker(H_opp)`). Because the
//! `|F_j|` supports in `F_j` are pairwise disjoint, `|v| >= |F_j| >= min_i |F_i|`.
//! Moreover, every `u ∈ F_j` is a verified physical logical witness in dual sector `D`.

use std::collections::HashMap;

use qedist_core::algebra::{BitVec, F2Basis};
use qedist_core::code::{CSSCode, Sector};
use serde::Serialize;

/// Maximum `k` for attempting `AM3a` discovery (`neon-design` `#146` overhead guardrail).
const AM3A_MAX_K: usize = 256;
/// Maximum check weight considered during partner-matching discovery (discovery is untrusted;
/// the independent verifier always checks ALL original rows of `H_X` and `H_Z`).
const AM3A_MAX_DISCOVERY_ROW_WT: usize = 32;

/// Self-contained certified disjoint dual-logical lower bound for one target sector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisjointDualLowerBoundCert {
    pub target_sector: Sector,
    pub dual_sector: Sector,
    pub families: Vec<Vec<Vec<usize>>>,
    pub lower_bound: usize,
    pub min_dual_witness: Vec<usize>,
    pub digest_sha256: [u8; 32],
}

/// JSON-serializable summary of a verified `DisjointDualLowerBoundCert`.
#[derive(Clone, Debug, Serialize)]
pub struct DisjointDualCertOutput {
    pub target_sector: String,
    pub dual_sector: String,
    pub families_count: usize,
    pub lower_bound: usize,
    pub min_dual_witness_weight: usize,
    pub digest_sha256: String,
    pub verified: bool,
}

impl DisjointDualLowerBoundCert {
    pub fn digest_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.digest_sha256 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    pub fn compute_digest(&self, n: usize, k: usize) -> [u8; 32] {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"QEDIST-AM3A-DISJOINT-DUAL-V1\0");
        bytes.extend_from_slice(&(n as u64).to_le_bytes());
        bytes.extend_from_slice(&(k as u64).to_le_bytes());
        bytes.push(match self.target_sector {
            Sector::Z => 0,
            Sector::X => 1,
        });
        bytes.push(match self.dual_sector {
            Sector::Z => 0,
            Sector::X => 1,
        });
        bytes.extend_from_slice(&(self.lower_bound as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.families.len() as u64).to_le_bytes());
        for fam in &self.families {
            bytes.extend_from_slice(&(fam.len() as u64).to_le_bytes());
            for sup in fam {
                bytes.extend_from_slice(&(sup.len() as u64).to_le_bytes());
                for &q in sup {
                    bytes.extend_from_slice(&(q as u64).to_le_bytes());
                }
            }
        }
        bytes.extend_from_slice(&(self.min_dual_witness.len() as u64).to_le_bytes());
        for &q in &self.min_dual_witness {
            bytes.extend_from_slice(&(q as u64).to_le_bytes());
        }
        sha256_bytes(&bytes)
    }

    pub fn to_output(&self, verified: bool) -> DisjointDualCertOutput {
        DisjointDualCertOutput {
            target_sector: self.target_sector.as_str().to_string(),
            dual_sector: self.dual_sector.as_str().to_string(),
            families_count: self.families.len(),
            lower_bound: self.lower_bound,
            min_dual_witness_weight: self.min_dual_witness.len(),
            digest_sha256: self.digest_hex(),
            verified,
        }
    }
}

#[inline]
pub fn opposite_sector(s: Sector) -> Sector {
    match s {
        Sector::Z => Sector::X,
        Sector::X => Sector::Z,
    }
}

/// Independent zero-trust verifier for `DisjointDualLowerBoundCert`.
///
/// Checks ALL mathematical hypotheses directly against the original CSS code matrices:
/// 1. Digest integrity, sector duality, and exact `k = n - rank(H_X) - rank(H_Z) > 0`.
/// 2. `families.len() == k`, every family non-empty, `lower_bound == min_j |F_j| >= 1`.
/// 3. Within every family `F_j`: strictly sorted valid supports `< n`, pairwise disjointness,
///    exact zero syndrome against ALL original `H_check` rows, nontriviality of `F_j[0]`
///    modulo fresh `F2Basis::from_rows(n, H_opp)`, and exact stabilizer equivalence
///    `u ⊕ F_j[0] ∈ row(H_opp)` for all `u ∈ F_j`.
/// 4. Full quotient rank: `rank(row(H_opp) ∪ {F_1[0], ..., F_k[0]}) == rank(H_opp) + k`.
/// 5. `min_dual_witness` is a verified physical logical in `dual_sector` achieving the
///    minimum support weight across all family representatives.
pub fn verify_disjoint_dual_lower_bound_cert(
    code: &CSSCode,
    cert: &DisjointDualLowerBoundCert,
) -> bool {
    if code.n == 0 || code.k == 0 {
        return false;
    }
    if cert.dual_sector != opposite_sector(cert.target_sector) {
        return false;
    }
    if cert.digest_sha256 != cert.compute_digest(code.n, code.k) {
        return false;
    }
    if cert.families.len() != code.k {
        return false;
    }
    let min_fam = cert.families.iter().map(|f| f.len()).min().unwrap_or(0);
    if min_fam == 0 || cert.lower_bound != min_fam {
        return false;
    }

    let (check_rows, opp_rows, expected_opp_rank) = match cert.dual_sector {
        Sector::X => (&code.hz, &code.hx, code.bx.rank()),
        Sector::Z => (&code.hx, &code.hz, code.bz.rank()),
    };

    // Independently reconstruct `opp_basis` from original matrix rows and verify CSS rank invariant.
    let opp_basis = F2Basis::from_rows(code.n, opp_rows);
    if opp_basis.rank() != expected_opp_rank {
        return false;
    }
    if code.n.saturating_sub(code.bx.rank() + code.bz.rank()) != code.k {
        return false;
    }

    // Build exact sparse column incidence for ALL original `check_rows` (including any duplicates)
    // so syndrome verification is O(|sup| * col_deg) while checking every single original row.
    let mut check_inc: Vec<Vec<usize>> = vec![Vec::new(); code.n];
    for (r_idx, row) in check_rows.iter().enumerate() {
        for q in row.support() {
            if q >= code.n {
                return false;
            }
            check_inc[q].push(r_idx);
        }
    }
    let mut syn = vec![0u8; check_rows.len()];
    let mut touched_rows: Vec<usize> = Vec::new();
    let mut seen_qubits = vec![0u32; code.n];
    let mut fam_epoch: u32 = 0;

    let mut quot_basis = opp_basis.clone();
    let mut min_wt = usize::MAX;
    let mut witness_found_in_families = false;

    for fam in &cert.families {
        if fam.is_empty() {
            return false;
        }
        fam_epoch = fam_epoch.wrapping_add(1);
        if fam_epoch == 0 {
            seen_qubits.fill(0);
            fam_epoch = 1;
        }

        let mut ref_bv: Option<BitVec> = None;

        for sup in fam {
            if sup.is_empty() {
                return false;
            }
            // Strict sortedness, valid range `< n`, and pairwise disjointness within `fam`.
            let mut prev: Option<usize> = None;
            for &q in sup {
                if q >= code.n {
                    return false;
                }
                if let Some(p) = prev {
                    if q <= p {
                        return false;
                    }
                }
                prev = Some(q);
                if seen_qubits[q] == fam_epoch {
                    return false;
                }
                seen_qubits[q] = fam_epoch;
            }

            // Exact zero-syndrome check against ALL original `check_rows`.
            for &q in sup {
                for &r_idx in &check_inc[q] {
                    if syn[r_idx] == 0 {
                        touched_rows.push(r_idx);
                    }
                    syn[r_idx] ^= 1;
                }
            }
            let mut syn_ok = true;
            for &r_idx in &touched_rows {
                if syn[r_idx] != 0 {
                    syn_ok = false;
                    syn[r_idx] = 0;
                }
            }
            touched_rows.clear();
            if !syn_ok {
                return false;
            }

            let Ok(v) = BitVec::from_support(code.n, sup) else {
                return false;
            };
            if let Some(ref r0) = ref_bv {
                // Exact stabilizer equivalence: `v ^ r0 in row(H_opp)`.
                let mut diff = v;
                diff.xor_assign(r0);
                if !opp_basis.contains(&diff) {
                    return false;
                }
            } else {
                // First representative must be nontrivial modulo `row(H_opp)` and independent
                // of all previously verified family classes in `ker(H_check) / row(H_opp)`.
                if opp_basis.contains(&v) {
                    return false;
                }
                if !quot_basis.add(v.clone()) {
                    return false;
                }
                ref_bv = Some(v);
            }

            if sup.len() < min_wt {
                min_wt = sup.len();
            }
            if *sup == cert.min_dual_witness {
                witness_found_in_families = true;
            }
        }
    }

    if quot_basis.rank() != opp_basis.rank() + code.k {
        return false;
    }
    if !witness_found_in_families
        || cert.min_dual_witness.len() != min_wt
        || !code.verify_witness_support(&cert.min_dual_witness, cert.dual_sector)
    {
        return false;
    }
    true
}

/// Fast disjointness check for two strictly ascending `u32` slices.
#[inline]
fn slices_disjoint(a: &[u32], b: &[u32]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            return false;
        }
        if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    true
}

/// Matrix-only general discovery of a certified disjoint dual-logical lower bound (`CODE-W5-AM3a`).
///
/// Uses unique opposite-disjoint partner Union-Find with an `O(|E|)` single-pass syndrome
/// fast-bailout so non-matching codes exit in `< 5 ms` BEFORE allocating any `BitVec`/`F2Basis`.
/// Every returned certificate has already passed `verify_disjoint_dual_lower_bound_cert`.
pub fn discover_disjoint_dual_lower_bound(
    code: &CSSCode,
    target_sector: Sector,
) -> Option<DisjointDualLowerBoundCert> {
    let n = code.n;
    let k = code.k;
    if n == 0 || k == 0 || k > AM3A_MAX_K {
        return None;
    }
    let dual_sector = opposite_sector(target_sector);
    let (check_rows, opp_rows, opp_basis) = match dual_sector {
        Sector::X => (&code.hz, &code.hx, &code.bx),
        Sector::Z => (&code.hx, &code.hz, &code.bz),
    };
    if check_rows.is_empty() || opp_rows.is_empty() {
        return None;
    }

    // Build sorted sparse column incidence on `opp_rows`.
    let mut opp_inc: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (r_idx, row) in opp_rows.iter().enumerate() {
        let r_u32 = r_idx as u32;
        for q in row.support() {
            opp_inc[q].push(r_u32);
        }
    }

    // Step A: Unique opposite-disjoint partner Union-Find across `check_rows`.
    let mut parent: Vec<u32> = (0..n as u32).collect();
    #[inline]
    fn find(parent: &mut [u32], mut x: usize) -> usize {
        while parent[x] as usize != x {
            let p = parent[x] as usize;
            parent[x] = parent[p];
            x = p;
        }
        x
    }

    let mut partner_edges = 0usize;
    let mut row_sup: Vec<usize> = Vec::with_capacity(AM3A_MAX_DISCOVERY_ROW_WT);
    for row in check_rows {
        let w = row.weight();
        if !(2..=AM3A_MAX_DISCOVERY_ROW_WT).contains(&w) {
            continue;
        }
        row_sup.clear();
        row_sup.extend(row.support());
        for &q in &row_sup {
            let iq = &opp_inc[q];
            let mut partner: Option<usize> = None;
            let mut multi = false;
            for &t in &row_sup {
                if t == q {
                    continue;
                }
                if slices_disjoint(iq, &opp_inc[t]) {
                    if partner.is_some() {
                        multi = true;
                        break;
                    }
                    partner = Some(t);
                }
            }
            if !multi {
                if let Some(t) = partner {
                    let a = find(&mut parent, q);
                    let b = find(&mut parent, t);
                    if a != b {
                        if a < b {
                            parent[b] = a as u32;
                        } else {
                            parent[a] = b as u32;
                        }
                    }
                    partner_edges += 1;
                }
            }
        }
    }
    if partner_edges == 0 {
        return None;
    }

    // Assign dense component IDs `comp_of[q]`.
    let mut root_to_comp = vec![u32::MAX; n];
    let mut comp_of = vec![0u32; n];
    let mut comp_sizes: Vec<u32> = Vec::new();
    for q in 0..n {
        let r = find(&mut parent, q);
        let c = if root_to_comp[r] == u32::MAX {
            let cid = comp_sizes.len() as u32;
            root_to_comp[r] = cid;
            comp_sizes.push(0);
            cid
        } else {
            root_to_comp[r]
        };
        comp_of[q] = c;
        comp_sizes[c as usize] += 1;
    }
    let num_comps = comp_sizes.len();
    if num_comps < k {
        return None;
    }

    // Step B: Single-pass O(|E|) zero-syndrome filter across ALL components simultaneously
    // BEFORE allocating any BitVec or doing any GF(2) reduction!
    let mut bad_comp = vec![false; num_comps];
    let mut comp_parity = vec![0u8; num_comps];
    let mut touched_comps: Vec<usize> = Vec::new();
    for row in check_rows {
        for q in row.support() {
            let c = comp_of[q] as usize;
            if comp_parity[c] == 0 {
                touched_comps.push(c);
            }
            comp_parity[c] ^= 1;
        }
        for &c in &touched_comps {
            if comp_parity[c] != 0 {
                bad_comp[c] = true;
                comp_parity[c] = 0;
            }
        }
        touched_comps.clear();
    }

    let mut good_comp_map = vec![u32::MAX; num_comps];
    let mut good_comps: Vec<Vec<usize>> = Vec::new();
    for c in 0..num_comps {
        if !bad_comp[c] && comp_sizes[c] > 0 {
            good_comp_map[c] = good_comps.len() as u32;
            good_comps.push(Vec::with_capacity(comp_sizes[c] as usize));
        }
    }
    if good_comps.len() < k {
        return None;
    }
    for q in 0..n {
        let g = good_comp_map[comp_of[q] as usize];
        if g != u32::MAX {
            good_comps[g as usize].push(q);
        }
    }

    // Step C: Reduce surviving zero-syndrome components modulo `opp_basis` and group by
    // canonical homology class remainder (components are automatically pairwise disjoint!).
    let mut class_map: HashMap<Vec<u64>, (BitVec, Vec<Vec<usize>>)> = HashMap::new();
    for sup in good_comps {
        let v = BitVec::from_support(n, &sup).ok()?;
        let rem = opp_basis.reduce(v);
        if rem.is_zero() {
            continue;
        }
        let key = rem.words().to_vec();
        class_map
            .entry(key)
            .or_insert_with(|| (rem, Vec::new()))
            .1
            .push(sup);
    }
    if class_map.len() < k {
        return None;
    }

    // Deterministic matroid-optimal greedy selection: sort classes by descending family size
    // and pick `k` linearly independent remainders in `F_2^n` (equivalent to quotient independence).
    let mut classes: Vec<(BitVec, Vec<Vec<usize>>)> = class_map.into_values().collect();
    for (_, fam) in &mut classes {
        fam.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    }
    classes.sort_unstable_by(|a, b| {
        b.1.len()
            .cmp(&a.1.len())
            .then_with(|| a.1[0].cmp(&b.1[0]))
            .then_with(|| a.0.words().cmp(b.0.words()))
    });

    let mut rem_basis = F2Basis::new(n);
    let mut selected_families: Vec<Vec<Vec<usize>>> = Vec::with_capacity(k);
    for (rem_bv, fam) in classes {
        if rem_basis.add(rem_bv) {
            selected_families.push(fam);
            if selected_families.len() == k {
                break;
            }
        }
    }
    if selected_families.len() < k {
        return None;
    }

    // Step D: Build certificate and run independent zero-trust verifier.
    let lower_bound = selected_families.iter().map(|f| f.len()).min()?;
    let min_dual_witness = selected_families
        .iter()
        .flat_map(|f| f.iter())
        .min_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)))?
        .clone();

    let mut cert = DisjointDualLowerBoundCert {
        target_sector,
        dual_sector,
        families: selected_families,
        lower_bound,
        min_dual_witness,
        digest_sha256: [0u8; 32],
    };
    cert.digest_sha256 = cert.compute_digest(n, k);

    if verify_disjoint_dual_lower_bound_cert(code, &cert) {
        Some(cert)
    } else {
        None
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies).
fn sha256_bytes(data: &[u8]) -> [u8; 32] {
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
    let mut msg = Vec::with_capacity(data.len() + 72);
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
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a standard 2D `L x L` toric code `[[2 L^2, 2, L]]`.
    fn build_toric_2d(l: usize) -> CSSCode {
        let n = 2 * l * l;
        let h_edge = |x: usize, y: usize| -> usize { (y % l) * l + (x % l) };
        let v_edge = |x: usize, y: usize| -> usize { l * l + (y % l) * l + (x % l) };
        let mut hx = Vec::with_capacity(l * l);
        let mut hz = Vec::with_capacity(l * l);
        for y in 0..l {
            for x in 0..l {
                // Star (vertex) X-check.
                let mut sx = vec![
                    h_edge(x, y),
                    h_edge((x + l - 1) % l, y),
                    v_edge(x, y),
                    v_edge(x, (y + l - 1) % l),
                ];
                sx.sort_unstable();
                hx.push(sx);
                // Plaquette Z-check.
                let mut sz = vec![
                    h_edge(x, y),
                    h_edge(x, (y + 1) % l),
                    v_edge(x, y),
                    v_edge((x + 1) % l, y),
                ];
                sz.sort_unstable();
                hz.push(sz);
            }
        }
        CSSCode::from_sparse(
            Some(format!("toric2d_L{l}")),
            n,
            &hx,
            &hz,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap()
    }

    #[test]
    fn w5_am3a_toric_2d_exact_bound_and_tamper_rejection() {
        for l in [4usize, 6] {
            let code = build_toric_2d(l);
            assert_eq!(code.n, 2 * l * l);
            assert_eq!(code.k, 2);

            let cert_z = discover_disjoint_dual_lower_bound(&code, Sector::Z)
                .expect("toric 2D Z lower bound cert must be discovered");
            assert_eq!(cert_z.lower_bound, l);
            assert_eq!(cert_z.min_dual_witness.len(), l);
            assert!(verify_disjoint_dual_lower_bound_cert(&code, &cert_z));

            let cert_x = discover_disjoint_dual_lower_bound(&code, Sector::X)
                .expect("toric 2D X lower bound cert must be discovered");
            assert_eq!(cert_x.lower_bound, l);
            assert_eq!(cert_x.min_dual_witness.len(), l);
            assert!(verify_disjoint_dual_lower_bound_cert(&code, &cert_x));

            // Tamper 1: overlapping qubits within a family MUST be rejected.
            let mut bad_overlap = cert_z.clone();
            bad_overlap.families[0][1] = bad_overlap.families[0][0].clone();
            bad_overlap.digest_sha256 = bad_overlap.compute_digest(code.n, code.k);
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_overlap),
                "overlapping supports in family must be rejected"
            );

            // Tamper 2: duplicate homology class (incomplete quotient rank < k) MUST be rejected.
            let mut bad_rank = cert_z.clone();
            bad_rank.families[1] = bad_rank.families[0].clone();
            bad_rank.digest_sha256 = bad_rank.compute_digest(code.n, code.k);
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_rank),
                "rank-deficient families (< k independent classes) must be rejected"
            );

            // Tamper 3: non-equivalent rep mixed into family MUST be rejected.
            let mut bad_equiv = cert_z.clone();
            bad_equiv.families[0][1] = cert_z.families[1][0].clone();
            bad_equiv.digest_sha256 = bad_equiv.compute_digest(code.n, code.k);
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_equiv),
                "non-equivalent homology class rep in family must be rejected"
            );

            // Tamper 4: non-zero syndrome support MUST be rejected.
            let mut bad_syn = cert_z.clone();
            let mut corrupted = bad_syn.families[0][0].clone();
            corrupted.pop();
            bad_syn.families[0][0] = corrupted;
            bad_syn.digest_sha256 = bad_syn.compute_digest(code.n, code.k);
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_syn),
                "non-zero syndrome rep must be rejected"
            );

            // Tamper 5: stale digest MUST be rejected.
            let mut bad_digest = cert_z.clone();
            bad_digest.digest_sha256[0] ^= 0xFF;
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_digest),
                "tampered digest must be rejected"
            );

            // Tamper 6: inflated lower_bound MUST be rejected.
            let mut bad_lb = cert_z.clone();
            bad_lb.lower_bound += 1;
            bad_lb.digest_sha256 = bad_lb.compute_digest(code.n, code.k);
            assert!(
                !verify_disjoint_dual_lower_bound_cert(&code, &bad_lb),
                "inflated lower_bound must be rejected"
            );
        }
    }

    #[test]
    fn w5_am3a_steane_negative_bailout() {
        let hx = vec![
            vec![0, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let code = CSSCode::from_sparse(
            Some("steane_am3a".into()),
            7,
            &hx,
            &hx,
            1,
            vec![],
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        assert!(discover_disjoint_dual_lower_bound(&code, Sector::Z).is_none());
        assert!(discover_disjoint_dual_lower_bound(&code, Sector::X).is_none());
    }
}
