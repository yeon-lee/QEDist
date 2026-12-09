//! Bit-packed GF(2) vector and linear algebra routines.

use std::fmt;

/// Dynamic bit-packed binary vector over GF(2), backed by `u64` words.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BitVec {
    len: usize,
    words: Vec<u64>,
}

impl BitVec {
    #[inline]
    pub fn zeros(len: usize) -> Self {
        let num_words = (len + 63) / 64;
        Self {
            len,
            words: vec![0u64; num_words],
        }
    }

    #[inline]
    pub fn ones(len: usize) -> Self {
        let num_words = (len + 63) / 64;
        let mut words = vec![!0u64; num_words];
        let rem = len % 64;
        if rem != 0 && num_words > 0 {
            words[num_words - 1] = (1u64 << rem) - 1;
        }
        Self { len, words }
    }

    #[inline]
    pub fn all_ones(len: usize) -> Self {
        Self::ones(len)
    }

    pub fn from_support(len: usize, support: &[usize]) -> Result<Self, String> {
        let mut bv = Self::zeros(len);
        for &idx in support {
            if idx >= len {
                return Err(format!("support coordinate {idx} outside 0..{}", len));
            }
            if bv.get(idx) {
                return Err(format!("repeated support coordinate {idx}"));
            }
            bv.set(idx);
        }
        Ok(bv)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Clear any padding bits at index `>= self.len` in the final word.
    #[inline]
    pub fn mask_tail(&mut self) {
        let rem = self.len & 63;
        if rem != 0 {
            if let Some(last) = self.words.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
    }

    /// Mutable access to backing `u64` words. Callers writing the final word should preserve
    /// zero padding bits at index `>= self.len` (or call `mask_tail()`); `F2Basis` and
    /// `KernelParity` defensively mask padding bits on entry.
    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub fn toggle(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] ^= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    pub fn weight(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    pub fn first_one(&self) -> Option<usize> {
        self.first_one_from(0)
    }

    #[inline]
    pub fn first_one_from(&self, start_word: usize) -> Option<usize> {
        for (wi, &w) in self.words[start_word..].iter().enumerate() {
            if w != 0 {
                return Some(((start_word + wi) << 6) + (w.trailing_zeros() as usize));
            }
        }
        None
    }

    #[inline]
    pub fn last_one(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate().rev() {
            if w != 0 {
                return Some((wi << 6) + (63 - w.leading_zeros() as usize));
            }
        }
        None
    }

    #[inline]
    pub fn highest_bit(&self) -> Option<usize> {
        self.last_one()
    }

    #[inline]
    pub fn xor_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.words.len(), other.words.len());
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a ^= b;
        }
    }

    #[inline]
    pub fn xor_assign_from_word(&mut self, other: &Self, start_word: usize) {
        debug_assert_eq!(self.words.len(), other.words.len());
        for (a, &b) in self.words[start_word..]
            .iter_mut()
            .zip(other.words[start_word..].iter())
        {
            *a ^= b;
        }
    }

    #[inline]
    pub fn dot_parity(&self, other: &Self) -> bool {
        debug_assert_eq!(self.words.len(), other.words.len());
        let mut acc = 0u64;
        for (&a, &b) in self.words.iter().zip(other.words.iter()) {
            acc ^= a & b;
        }
        (acc.count_ones() & 1) != 0
    }

    pub fn support(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.weight());
        for (wi, &word) in self.words.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(base + tz);
                w &= w - 1;
            }
        }
        out
    }

    pub fn permute(&self, perm: &[usize]) -> Self {
        debug_assert_eq!(perm.len(), self.len);
        let mut out = Self::zeros(self.len);
        for (wi, &word) in self.words.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.set(perm[base + tz]);
                w &= w - 1;
            }
        }
        out
    }
}

impl fmt::Debug for BitVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BitVec")
            .field("len", &self.len)
            .field("support", &self.support())
            .finish()
    }
}

/// Row-echelon basis over GF(2) supporting fast membership testing,
/// rank calculation, and kernel basis computation.
#[derive(Clone, Debug)]
pub struct F2Basis {
    n: usize,
    /// Basis rows in echelon form; `rows[i]` has strictly lowest set bit `pivots[i]`.
    rows: Vec<BitVec>,
    pivots: Vec<usize>,
    /// O(1) pivot lookup: `pivot_row[p] = i` iff `pivots[i] == p`, else `u32::MAX`.
    pivot_row: Vec<u32>,
}

impl F2Basis {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            rows: Vec::new(),
            pivots: Vec::new(),
            pivot_row: vec![u32::MAX; n],
        }
    }

    pub fn from_rows(n: usize, rows: &[BitVec]) -> Self {
        let mut basis = Self::new(n);
        for row in rows {
            basis.add(row.clone());
        }
        basis
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Return the stored echelon basis rows (`rows[i]` has strictly lowest set bit `pivots[i]`,
    /// with distinct pivots spanning the exact row space). The row presentation can depend on
    /// insertion order; call [`Self::to_rref`] for the unique canonical insertion-order-independent
    /// basis.
    #[inline]
    pub fn rows(&self) -> &[BitVec] {
        &self.rows
    }

    #[inline]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Reduce `v` modulo the basis rows (in-place) to its unique canonical coset representative
    /// (zero on all pivot columns) via strictly ascending set-bit lookup (`O(nnz)` vs `O(rank)`).
    /// Defensively masks any padding bits `>= self.n` in `v`.
    #[inline]
    pub fn reduce_in_place(&self, v: &mut BitVec) {
        assert_eq!(
            v.len(),
            self.n,
            "F2Basis::reduce_in_place length mismatch ({} != {})",
            v.len(),
            self.n
        );
        v.mask_tail();
        let num_words = v.words.len();
        for w in 0..num_words {
            let mut word = v.words[w];
            let base = w << 6;
            while word != 0 {
                let b = word.trailing_zeros() as usize;
                let p = base + b;
                let r_idx = self.pivot_row[p];
                if r_idx != u32::MAX {
                    v.xor_assign_from_word(&self.rows[r_idx as usize], w);
                    // Bits `<= b` in `v.words[w]` are now finalized (`b` cleared, `< b` untouched).
                    word = if b < 63 {
                        v.words[w] & (!0u64 << (b + 1))
                    } else {
                        0
                    };
                } else {
                    word &= word - 1;
                }
            }
        }
    }

    /// Reduce a raw slice of `u64` words modulo the basis. Returns `true` iff
    /// the remainder is non-zero (i.e. NOT in the row space).
    #[inline]
    pub fn is_nontrivial_words(&self, words: &[u64]) -> bool {
        let num_words = (self.n + 63) / 64;
        assert!(
            words.len() >= num_words,
            "F2Basis::is_nontrivial_words slice too short ({} < {})",
            words.len(),
            num_words
        );
        let check_buf = |buf: &mut [u64]| -> bool {
            let rem = self.n & 63;
            if rem != 0 && num_words > 0 {
                buf[num_words - 1] &= (1u64 << rem) - 1;
            }
            for w in 0..num_words {
                let mut word = buf[w];
                let base = w << 6;
                while word != 0 {
                    let b = word.trailing_zeros() as usize;
                    let p = base + b;
                    let r_idx = self.pivot_row[p];
                    if r_idx == u32::MAX {
                        // No pivot at `p` and all remaining pivots are `> p` -> guaranteed nontrivial!
                        return true;
                    }
                    let rw = self.rows[r_idx as usize].words();
                    for j in w..num_words {
                        buf[j] ^= rw[j];
                    }
                    word = buf[w];
                }
            }
            false
        };
        // Stack buffer for common sizes <= 8192 qubits (128 u64 words = 1 KiB).
        if num_words <= 128 {
            let mut buf = [0u64; 128];
            buf[..num_words].copy_from_slice(&words[..num_words]);
            check_buf(&mut buf[..num_words])
        } else {
            let mut buf = words[..num_words].to_vec();
            check_buf(&mut buf)
        }
    }

    pub fn reduce(&self, mut v: BitVec) -> BitVec {
        self.reduce_in_place(&mut v);
        v
    }

    #[inline]
    pub fn contains(&self, v: &BitVec) -> bool {
        assert_eq!(
            v.len(),
            self.n,
            "F2Basis::contains length mismatch ({} != {})",
            v.len(),
            self.n
        );
        !self.is_nontrivial_words(v.words())
    }

    #[inline]
    pub fn is_nontrivial(&self, v: &BitVec) -> bool {
        assert_eq!(
            v.len(),
            self.n,
            "F2Basis::is_nontrivial length mismatch ({} != {})",
            v.len(),
            self.n
        );
        self.is_nontrivial_words(v.words())
    }

    /// Add a row to the echelon basis. Returns `true` if linearly independent.
    /// Defensively masks any padding bits `>= self.n` in `v`.
    pub fn add(&mut self, mut v: BitVec) -> bool {
        assert_eq!(
            v.len(),
            self.n,
            "F2Basis::add length mismatch ({} != {})",
            v.len(),
            self.n
        );
        v.mask_tail();
        let mut wi = 0usize;
        while let Some(p) = v.first_one_from(wi) {
            wi = p >> 6;
            let r_idx = self.pivot_row[p];
            if r_idx == u32::MAX {
                let idx = self.rows.len();
                self.rows.push(v);
                self.pivots.push(p);
                self.pivot_row[p] = idx as u32;
                return true;
            }
            v.xor_assign_from_word(&self.rows[r_idx as usize], wi);
        }
        false
    }

    /// Convert to Reduced Row Echelon Form (RREF) sorted by ascending pivot column.
    pub fn to_rref(&self) -> Self {
        let mut order: Vec<usize> = (0..self.rows.len()).collect();
        order.sort_unstable_by_key(|&i| self.pivots[i]);
        let mut rows: Vec<BitVec> = order.iter().map(|&i| self.rows[i].clone()).collect();
        let pivots: Vec<usize> = order.iter().map(|&i| self.pivots[i]).collect();
        // Back-substitute so each pivot column has only a single 1.
        for i in (0..rows.len()).rev() {
            let p = pivots[i];
            let pw = p >> 6;
            let pivot_row_bv = rows[i].clone();
            for r in &mut rows[..i] {
                if r.get(p) {
                    r.xor_assign_from_word(&pivot_row_bv, pw);
                }
            }
        }
        let mut pivot_row = vec![u32::MAX; self.n];
        for (i, &p) in pivots.iter().enumerate() {
            pivot_row[p] = i as u32;
        }
        Self {
            n: self.n,
            rows,
            pivots,
            pivot_row,
        }
    }

    /// Compute a basis for the right kernel `ker(H) = { v in F2^n : H v = 0 }`.
    pub fn kernel_basis(&self) -> Vec<BitVec> {
        let rref = self.to_rref();
        let mut is_pivot = vec![false; self.n];
        for &p in &rref.pivots {
            is_pivot[p] = true;
        }
        let mut out = Vec::with_capacity(self.n - rref.rank());
        for free in 0..self.n {
            if is_pivot[free] {
                continue;
            }
            let mut v = BitVec::zeros(self.n);
            v.set(free);
            for (row, &p) in rref.rows.iter().zip(rref.pivots.iter()) {
                if row.get(free) {
                    v.set(p);
                }
            }
            out.push(v);
        }
        out
    }

    /// Check whether `self` and `other` span the exact same row space over GF(2).
    pub fn same_span(&self, other: &Self) -> bool {
        if self.n != other.n || self.rank() != other.rank() {
            return false;
        }
        self.rows.iter().all(|r| other.contains(r))
    }
}

/// Check whether two sets of binary rows span the same subspace over GF(2).
pub fn same_span(n: usize, a: &[BitVec], b: &[BitVec]) -> bool {
    let ba = F2Basis::from_rows(n, a);
    let bb = F2Basis::from_rows(n, b);
    ba.same_span(&bb)
}

/// Even-kernel parity certificate.
///
/// Every word in `ker(H)` has even Hamming weight iff the all-ones vector
/// lies in `rowspace(H)`. When true, `certificate_rows` gives the exact subset
/// of row indices of `H` whose XOR equals the all-ones vector.
#[derive(Clone, Debug)]
pub struct KernelParity {
    pub even: bool,
    pub certificate_rows: Vec<usize>,
}

impl KernelParity {
    pub fn compute(n: usize, checks: &[BitVec]) -> Self {
        let m = checks.len();
        let mut rows: Vec<BitVec> = Vec::new();
        let mut combs: Vec<BitVec> = Vec::new();
        let mut pivot_row: Vec<u32> = vec![u32::MAX; n];

        for (i, check) in checks.iter().enumerate() {
            assert_eq!(
                check.len(),
                n,
                "KernelParity::compute check length mismatch ({} != {n})",
                check.len()
            );
            let mut row = check.clone();
            row.mask_tail();
            let mut comb = BitVec::zeros(m);
            comb.set(i);
            let mut wi = 0usize;
            while let Some(p) = row.first_one_from(wi) {
                wi = p >> 6;
                let r_idx = pivot_row[p];
                if r_idx == u32::MAX {
                    let idx = rows.len();
                    pivot_row[p] = idx as u32;
                    rows.push(row);
                    combs.push(comb);
                    break;
                }
                row.xor_assign_from_word(&rows[r_idx as usize], wi);
                comb.xor_assign(&combs[r_idx as usize]);
            }
        }

        let mut ones = BitVec::ones(n);
        let mut comb = BitVec::zeros(m);
        let mut wi = 0usize;
        while let Some(p) = ones.first_one_from(wi) {
            wi = p >> 6;
            let r_idx = pivot_row[p];
            if r_idx == u32::MAX {
                break;
            }
            ones.xor_assign_from_word(&rows[r_idx as usize], wi);
            comb.xor_assign(&combs[r_idx as usize]);
        }
        let even = ones.is_zero();
        let certificate_rows = if even { comb.support() } else { Vec::new() };
        Self {
            even,
            certificate_rows,
        }
    }

    /// Independently verify the parity certificate via XOR alone.
    pub fn verify(&self, n: usize, checks: &[BitVec]) -> bool {
        if !self.even {
            return self.certificate_rows.is_empty();
        }
        let mut acc = BitVec::zeros(n);
        for &r in &self.certificate_rows {
            if r >= checks.len() || checks[r].len() != n {
                return false;
            }
            acc.xor_assign(&checks[r]);
        }
        acc.mask_tail();
        acc == BitVec::ones(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w5_n2a_f2basis_pivot_row_canonical_reduce_and_kernel_parity() {
        let n = 135usize;
        let raw_rows = vec![
            BitVec::from_support(n, &[5, 10, 70, 134]).unwrap(),
            BitVec::from_support(n, &[2, 5, 8, 70]).unwrap(),
            BitVec::from_support(n, &[2, 8, 10, 134]).unwrap(), // sum of row 0 and row 1
            BitVec::from_support(n, &[64, 65, 130]).unwrap(),
            BitVec::from_support(n, &[0, 64, 134]).unwrap(),
        ];
        let b = F2Basis::from_rows(n, &raw_rows);
        assert_eq!(b.rank(), 4);
        assert!(b.contains(&raw_rows[2]));
        let mut combo = raw_rows[0].clone();
        combo.xor_assign(&raw_rows[3]);
        combo.xor_assign(&raw_rows[4]);
        assert!(b.contains(&combo));
        assert!(!b.is_nontrivial_words(combo.words()));

        // Perturbed vector must be nontrivial and reduce identically across equivalent coset reps.
        let mut v1 = BitVec::from_support(n, &[3, 66, 133]).unwrap();
        let mut v2 = v1.clone();
        v2.xor_assign(&raw_rows[1]);
        v2.xor_assign(&raw_rows[4]);
        assert!(b.is_nontrivial(&v1));
        assert!(b.is_nontrivial(&v2));
        let r1 = b.reduce(v1.clone());
        let r2 = b.reduce(v2.clone());
        assert_eq!(r1, r2, "canonical coset remainder must match");
        // Verify RREF matches same_span and canonical remainders!
        let rref = b.to_rref();
        assert!(b.same_span(&rref));
        assert_eq!(rref.reduce(v1), r1);

        // Verify trailing garbage bits in caller buffer don't panic `is_nontrivial_words`.
        let mut raw_words = combo.words().to_vec();
        let last = raw_words.len() - 1;
        raw_words[last] |= 1u64 << 63; // bit >= 135 (tail bit)
        assert!(!b.is_nontrivial_words(&raw_words));

        // Verify KernelParity::compute with O(1) pivot_row on even & odd codes.
        let even_checks = vec![
            BitVec::from_support(6, &[0, 1, 2]).unwrap(),
            BitVec::from_support(6, &[3, 4, 5]).unwrap(),
            BitVec::from_support(6, &[1, 2, 3, 4]).unwrap(),
        ];
        let kp_even = KernelParity::compute(6, &even_checks);
        assert!(kp_even.even);
        assert!(kp_even.verify(6, &even_checks));

        let odd_checks = vec![
            BitVec::from_support(6, &[0, 1, 2]).unwrap(),
            BitVec::from_support(6, &[2, 3, 4]).unwrap(),
        ];
        let kp_odd = KernelParity::compute(6, &odd_checks);
        assert!(!kp_odd.even);
        assert!(kp_odd.verify(6, &odd_checks));
    }

    #[test]
    fn w6_seal0_f2basis_padding_bits_never_panic_and_rref_canonical() {
        // Astra Wave-6 `#201/#206` counterexample: length-1 BitVec with padding bit 1 set via `words_mut()`.
        let mut dirty_zero = BitVec::zeros(1);
        dirty_zero.words_mut()[0] = 0b10; // padding bit 1 set, logical bit 0 clear!
        let mut b1 = F2Basis::new(1);
        assert!(!b1.add(dirty_zero.clone()), "padding-only vector must be zero");
        assert_eq!(b1.rank(), 0);

        let mut dirty_one = BitVec::zeros(1);
        dirty_one.words_mut()[0] = 0b11; // logical bit 0 + padding bit 1 set
        assert!(b1.add(dirty_one.clone()));
        assert_eq!(b1.rank(), 1);
        assert_eq!(b1.rows()[0].words()[0], 0b01, "stored basis row must mask tail");

        let mut probe = dirty_zero.clone();
        b1.reduce_in_place(&mut probe);
        assert_eq!(probe.words()[0], 0, "reduce_in_place must clear padding bits");
        assert!(b1.contains(&dirty_zero));
        assert!(b1.contains(&dirty_one));

        // KernelParity::compute with dirty padding bit must not panic and must verify cleanly.
        let kp = KernelParity::compute(1, &[dirty_one]);
        assert!(kp.even);
        assert!(kp.verify(1, &[BitVec::from_support(1, &[0]).unwrap()]));

        // Exposed-row contract (`e_1, e_0+e_1`): span, rank, canonical reduce, and RREF are invariant.
        let e0 = BitVec::from_support(2, &[0]).unwrap();
        let e1 = BitVec::from_support(2, &[1]).unwrap();
        let e01 = BitVec::from_support(2, &[0, 1]).unwrap();
        let b_a = F2Basis::from_rows(2, &[e1.clone(), e01.clone()]);
        let b_b = F2Basis::from_rows(2, &[e0.clone(), e1.clone()]);
        assert_eq!(b_a.rank(), 2);
        assert!(b_a.same_span(&b_b));
        assert_eq!(b_a.to_rref().rows(), b_b.to_rref().rows());
        for mask in 0u64..4 {
            let mut v = BitVec::zeros(2);
            v.words_mut()[0] = mask;
            assert_eq!(b_a.reduce(v.clone()), b_b.reduce(v));
        }
    }
}
