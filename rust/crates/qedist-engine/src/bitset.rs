//! Const-generic fixed-width `BitSet<const W: usize>` and dynamic `DynBitSet` fallback.

/// Fixed-width stack-allocated bitset of `W * 64` bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(align(32))]
pub struct BitSet<const W: usize> {
    pub words: [u64; W],
}

impl<const W: usize> Default for BitSet<W> {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

impl<const W: usize> BitSet<W> {
    #[inline(always)]
    pub const fn zero() -> Self {
        Self { words: [0u64; W] }
    }

    #[inline(always)]
    pub fn clear_all(&mut self) {
        self.words = [0u64; W];
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < W * 64);
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline(always)]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < W * 64);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline(always)]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < W * 64);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline(always)]
    pub fn toggle(&mut self, idx: usize) {
        debug_assert!(idx < W * 64);
        self.words[idx >> 6] ^= 1u64 << (idx & 63);
    }

    #[inline(always)]
    pub fn xor_assign(&mut self, other: &Self) {
        for i in 0..W {
            self.words[i] ^= other.words[i];
        }
    }

    #[inline(always)]
    pub fn count_ones(&self) -> u32 {
        let mut acc = 0u32;
        for i in 0..W {
            acc += self.words[i].count_ones();
        }
        acc
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        let mut acc = 0u64;
        for i in 0..W {
            acc |= self.words[i];
        }
        acc == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u64] {
        &self.words
    }
}

/// Dynamic bitset fallback supporting arbitrary qubit counts `n`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DynBitSet {
    len: usize,
    words: Vec<u64>,
}

impl DynBitSet {
    #[inline]
    pub fn zeros(len: usize) -> Self {
        Self {
            len,
            words: vec![0u64; (len + 63) / 64],
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline(always)]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    #[inline(always)]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        ((unsafe { *self.words.get_unchecked(idx >> 6) } >> (idx & 63)) & 1) != 0
    }

    #[inline(always)]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        unsafe { *self.words.get_unchecked_mut(idx >> 6) |= 1u64 << (idx & 63) };
    }

    #[inline(always)]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        unsafe { *self.words.get_unchecked_mut(idx >> 6) &= !(1u64 << (idx & 63)) };
    }

    #[inline(always)]
    pub fn toggle(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        unsafe { *self.words.get_unchecked_mut(idx >> 6) ^= 1u64 << (idx & 63) };
    }

    pub fn support(&self) -> Vec<usize> {
        let mut out = Vec::new();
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
}
