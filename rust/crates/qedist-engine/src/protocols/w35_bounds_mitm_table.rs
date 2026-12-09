#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashSet;
use std::convert::{TryFrom, TryInto};
use std::ops::Range;

pub type Words = Vec<u64>;
pub type Key = [u8; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Overflow,
    Capacity,
    Integrity,
    Incomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deps(pub u8);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Defer,
    Exclude(Deps),
    Witness(Vec<u32>),
}

pub trait PublicDomain {
    fn accepts_witness(&self, physical: &[u32]) -> bool;
}

impl<F: Fn(&[u32]) -> bool> PublicDomain for F {
    fn accepts_witness(&self, physical: &[u32]) -> bool {
        self(physical)
    }
}

pub struct NodeRef<'a> {
    pub selected: &'a [u64],
    pub fixed_zero: &'a [u64],
    pub live: &'a [u64],
    pub syndrome: &'a [u64],
    pub logical: Option<&'a [u64]>,
    pub remaining: i64,
    pub state_epoch: u64,
    pub live_deps: Deps,
    pub domain: &'a dyn PublicDomain,
}

pub(super) fn word_count(bits: usize) -> usize {
    bits.div_ceil(64)
}

pub(super) fn bit(x: &[u64], i: usize) -> bool {
    x[i / 64] & (1u64 << (i % 64)) != 0
}

pub(super) fn toggle(x: &mut [u64], i: usize) {
    x[i / 64] ^= 1u64 << (i % 64);
}

pub(super) fn xor(dst: &mut [u64], src: &[u64]) {
    debug_assert_eq!(dst.len(), src.len());
    for (a, b) in dst.iter_mut().zip(src) {
        *a ^= *b;
    }
}

pub(super) fn ones(x: &[u64]) -> impl Iterator<Item = usize> + '_ {
    x.iter().enumerate().flat_map(|(w, &value)| {
        let mut rest = value;
        std::iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let i = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(64 * w + i)
        })
    })
}

fn valid_bits(x: &[u64], n: usize) -> bool {
    x.len() == word_count(n)
        && (n % 64 == 0 || x.last().is_some_and(|w| w >> (n % 64) == 0))
}

pub(super) fn image(cols: &[Words], support: &[u64], width: usize) -> Words {
    let mut out = vec![0; width];
    for i in ones(support) {
        xor(&mut out, &cols[i]);
    }
    out
}

fn remainder(base: &[Option<Words>], x: &mut [u64]) -> Option<usize> {
    loop {
        let pivot = ones(x).next()?;
        match &base[pivot] {
            Some(row) => xor(x, row),
            None => return Some(pivot),
        }
    }
}

fn insert_basis(base: &mut [Option<Words>], mut row: Words) -> bool {
    if let Some(pivot) = remainder(base, &mut row) {
        base[pivot] = Some(row);
        true
    } else {
        false
    }
}

/// H and L are column-major. Each original G row is a physical bitset.
/// The terminal callback returns None when its result is unresolved.
pub struct SectorRef<'a> {
    pub(super) h: &'a [Words],
    pub(super) rows: u32,
    pub(super) logical: Option<(u32, &'a [Words])>,
    g_basis: Vec<Option<Words>>,
    max_col_wt: u32,
    terminal: &'a (dyn Fn(&[u32]) -> Option<bool> + Sync),
}

impl<'a> SectorRef<'a> {
    pub fn new(
        rows: u32,
        h: &'a [Words],
        g_rows: &[Words],
        logical: Option<(u32, &'a [Words])>,
        terminal: &'a (dyn Fn(&[u32]) -> Option<bool> + Sync),
    ) -> Result<Self, Error> {
        let n = h.len();
        u32::try_from(n).map_err(|_| Error::Overflow)?;
        if n == 0 && rows > 0 {
            return Err(Error::Invalid);
        }
        if h.iter().any(|c| !valid_bits(c, rows as usize)) {
            return Err(Error::Invalid);
        }
        if let Some((k, l)) = logical {
            if (n == 0 && k > 0) || l.len() != n || l.iter().any(|c| !valid_bits(c, k as usize)) {
                return Err(Error::Invalid);
            }
        }

        let hw = word_count(rows as usize);
        let mut g_basis = vec![None; n];
        let mut g_rank = 0;
        for g in g_rows {
            if !valid_bits(g, n) || image(h, g, hw).iter().any(|&v| v != 0) {
                return Err(Error::Invalid);
            }
            if let Some((k, l)) = logical {
                if image(l, g, word_count(k as usize)).iter().any(|&v| v != 0) {
                    return Err(Error::Invalid);
                }
            }
            g_rank += usize::from(insert_basis(&mut g_basis, g.clone()));
        }
        if let Some((k, l)) = logical {
            let width = hw.checked_add(word_count(k as usize)).ok_or(Error::Overflow)?;
            let mut basis = vec![None; width.checked_mul(64).ok_or(Error::Overflow)?];
            let mut rank = 0;
            for (hc, lc) in h.iter().zip(l) {
                let mut col = hc.clone();
                col.extend_from_slice(lc);
                rank += usize::from(insert_basis(&mut basis, col));
            }
            if rank != n - g_rank {
                return Err(Error::Invalid);
            }
        }
        let max_col_wt = h.iter()
            .map(|c| c.iter().map(|w| w.count_ones()).sum::<u32>())
            .max().unwrap_or(0);
        Ok(Self { h, rows, logical, g_basis, max_col_wt, terminal })
    }

    pub fn n(&self) -> u32 {
        self.h.len() as u32
    }

    pub(super) fn valid_node(&self, node: &NodeRef<'_>) -> bool {
        let n = self.h.len();
        if [node.selected, node.fixed_zero, node.live].iter().any(|x| !valid_bits(x, n))
            || !valid_bits(node.syndrome, self.rows as usize)
        {
            return false;
        }
        for ((p, z), f) in node.selected.iter().zip(node.fixed_zero).zip(node.live) {
            if p & z != 0 || (p | z) & f != 0 {
                return false;
            }
        }
        if image(self.h, node.selected, node.syndrome.len()) != node.syndrome {
            return false;
        }
        match (node.logical, self.logical) {
            (None, _) => true,
            (Some(o), Some((k, l))) => {
                valid_bits(o, k as usize) && image(l, node.selected, o.len()) == o
            }
            (Some(_), None) => false,
        }
    }

    pub(super) fn physical(
        &self,
        selected: &[u64],
        domain: &dyn PublicDomain,
    ) -> Option<Option<Vec<u32>>> {
        if image(self.h, selected, word_count(self.rows as usize)).iter().any(|&w| w != 0)
            || remainder(&self.g_basis, &mut selected.to_vec()).is_none()
        {
            return Some(None);
        }
        let sites: Vec<_> = ones(selected).map(|i| i as u32).collect();
        if !domain.accepts_witness(&sites) {
            return Some(None);
        }
        (self.terminal)(&sites).map(|ok| ok.then_some(sites))
    }
}

// All calls have k <= 4 and n <= u32::MAX. Even the intermediate
// product before division fits u128.
fn choose(n: u32, k: usize) -> u128 {
    if k > n as usize {
        return 0;
    }
    let mut c = 1u128;
    for j in 0..k {
        c = c * (u128::from(n) - j as u128) / (j as u128 + 1);
    }
    c
}

pub fn support_count(n: u32, t: u8) -> Result<u64, Error> {
    if t > 4 {
        return Err(Error::Invalid);
    }
    u64::try_from((0..=usize::from(t)).map(|k| choose(n, k)).sum::<u128>())
        .map_err(|_| Error::Overflow)
}

pub fn support_to_id(n: u32, support: &[u32]) -> Result<u64, Error> {
    if support.len() > 4 || support.windows(2).any(|w| w[0] >= w[1])
        || support.last().is_some_and(|&i| i >= n)
    {
        return Err(Error::Invalid);
    }
    let offset: u128 = (0..support.len()).map(|k| choose(n, k)).sum();
    let rank: u128 = support.iter().enumerate().map(|(i, &v)| choose(v, i + 1)).sum();
    u64::try_from(offset + rank).map_err(|_| Error::Overflow)
}

pub fn id_to_support(n: u32, id: u64) -> Result<Vec<u32>, Error> {
    let mut rank = u128::from(id);
    for weight in 0..=4 {
        let count = choose(n, weight);
        if rank >= count {
            rank -= count;
            continue;
        }
        let mut out = vec![0; weight];
        let mut end = n;
        for k in (1..=weight).rev() {
            let mut lo = k as u32 - 1;
            let mut hi = end - 1;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if choose(mid, k) <= rank {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            out[k - 1] = lo;
            rank -= choose(lo, k);
            end = lo;
        }
        return Ok(out);
    }
    Err(Error::Invalid)
}

fn advance(n: u32, r: &mut Vec<u32>) {
    for i in 0..r.len() {
        let end = r.get(i + 1).copied().unwrap_or(n);
        if r[i] + 1 < end {
            r[i] += 1;
            for (j, v) in r[..i].iter_mut().enumerate() {
                *v = j as u32;
            }
            return;
        }
    }
    let next = r.len() + 1;
    r.clear();
    r.extend(0..next as u32);
}

const SHA_K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
];

fn compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (dst, src) in w.iter_mut().zip(block.chunks_exact(4)) {
        *dst = u32::from_be_bytes(src.try_into().expect("four bytes"));
    }
    for i in 16..64 {
        let x = w[i - 15];
        let y = w[i - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (&k, &v) in SHA_K.iter().zip(&w) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(v);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (dst, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h].iter().copied()) {
        *dst = dst.wrapping_add(v);
    }
}

pub fn sha256(bytes: &[u8]) -> Key {
    let mut state = [
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    ];
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        compress(&mut state, block);
    }
    let rem = blocks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let used = if rem.len() < 56 { 64 } else { 128 };
    tail[used - 8..used].copy_from_slice(&(bytes.len() as u64).wrapping_mul(8).to_be_bytes());
    for block in tail[..used].chunks_exact(64) {
        compress(&mut state, block);
    }
    let mut digest = [0; 32];
    for (dst, v) in digest.chunks_exact_mut(4).zip(&state) {
        dst.copy_from_slice(&v.to_be_bytes());
    }
    digest
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut x = i as u32;
        let mut j = 0;
        while j < 8 {
            x = (x >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(x & 1));
            j += 1;
        }
        table[i] = x;
        i += 1;
    }
    table
}

pub fn crc32c(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = crc_table();
    let mut x = u32::MAX;
    for &b in bytes {
        x = TABLE[((x as u8) ^ b) as usize] ^ (x >> 8);
    }
    !x
}

pub const CHUNK: usize = 1 << 20;
pub const PAIR_CAP: u64 = 32 << 20;

fn align(x: u64, unit: u64) -> Result<u64, Error> {
    x.div_ceil(unit).checked_mul(unit).ok_or(Error::Overflow)
}

pub fn charged_bytes(len: u64) -> Result<u64, Error> {
    let checks = len.div_ceil(CHUNK as u64).checked_mul(36).ok_or(Error::Overflow)?;
    align(len, 4096)?.checked_add(align(checks, 4096)?).ok_or(Error::Overflow)
}

pub struct Integrity {
    pub records: Vec<u8>,
    pub digest: Key,
}

impl Integrity {
    pub fn build(data: &[u8]) -> Result<Self, Error> {
        let len = data.len().div_ceil(CHUNK).checked_mul(36).ok_or(Error::Overflow)?;
        let mut records = Vec::new();
        records.try_reserve_exact(len).map_err(|_| Error::Capacity)?;
        for chunk in data.chunks(CHUNK) {
            records.extend_from_slice(&crc32c(chunk).to_le_bytes());
            records.extend_from_slice(&sha256(chunk));
        }
        Ok(Self { digest: sha256(&records), records })
    }

    /// expected_digest comes from the validated enclosing directory.
    pub fn verify(data: &[u8], records: &[u8], expected_digest: &Key) -> Result<(), Error> {
        if data.len().div_ceil(CHUNK).checked_mul(36) != Some(records.len())
            || sha256(records) != *expected_digest
        {
            return Err(Error::Integrity);
        }
        for (chunk, rec) in data.chunks(CHUNK).zip(records.chunks_exact(36)) {
            if rec[..4] != crc32c(chunk).to_le_bytes() || rec[4..] != sha256(chunk) {
                return Err(Error::Integrity);
            }
        }
        Ok(())
    }
}

fn xor_key(dst: &mut Key, src: &Key) {
    for (a, b) in dst.iter_mut().zip(src) {
        *a ^= *b;
    }
}

pub struct SyndromeKeyer {
    seeds: Vec<Key>,
}

impl SyndromeKeyer {
    pub fn new(binding_key: &Key, rows: u32) -> Self {
        let mut input = Vec::from(&b"QBW35/syn/v1"[..]);
        input.extend_from_slice(binding_key);
        let prefix = input.len();
        input.extend_from_slice(&[0; 4]);
        let seeds = (0..rows).map(|i| {
            input[prefix..].copy_from_slice(&i.to_le_bytes());
            sha256(&input)
        }).collect();
        Self { seeds }
    }

    pub fn key(&self, syndrome: &[u64]) -> Result<Key, Error> {
        if !valid_bits(syndrome, self.seeds.len()) {
            return Err(Error::Invalid);
        }
        let mut key = [0; 32];
        for i in ones(syndrome) {
            xor_key(&mut key, &self.seeds[i]);
        }
        Ok(key)
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
pub struct Action {
    /// Source-to-destination permutations.
    pub sites: Vec<u32>,
    pub rows: Vec<u32>,
}

fn permutation(p: &[u32], n: usize) -> bool {
    if p.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for &v in p {
        let i = v as usize;
        if i >= n || std::mem::replace(&mut seen[i], true) {
            return false;
        }
    }
    true
}

fn permute_bits(s: &[u64], p: &[u32]) -> Words {
    let mut out = vec![0; s.len()];
    for i in ones(s) {
        toggle(&mut out, p[i] as usize);
    }
    out
}

// Compare row 0 first, with zero preceding one.
fn syndrome_cmp(a: &[u64], b: &[u64]) -> Ordering {
    for (&x, &y) in a.iter().zip(b) {
        let d = x ^ y;
        if d != 0 {
            let mask = 1u64 << d.trailing_zeros();
            return (x & mask).cmp(&(y & mask));
        }
    }
    Ordering::Equal
}

pub struct Routing<'a> {
    sector: &'a SectorRef<'a>,
    binding: Key,
    keyer: SyndromeKeyer,
    columns: Vec<Key>,
    group: Vec<Action>,
    inverse_sites: Vec<Vec<u32>>,
}

impl<'a> Routing<'a> {
    /// A capped subgroup closure fails before any index can use it.
    pub fn new(
        sector: &'a SectorRef<'a>,
        binding: Key,
        generators: &[Action],
        group_cap: usize,
    ) -> Result<Self, Error> {
        let n = sector.h.len();
        let rows = sector.rows as usize;
        for g in generators {
            if !permutation(&g.sites, n) || !permutation(&g.rows, rows) {
                return Err(Error::Invalid);
            }
            for (i, col) in sector.h.iter().enumerate() {
                if permute_bits(col, &g.rows) != sector.h[g.sites[i] as usize] {
                    return Err(Error::Invalid);
                }
            }
        }
        let mut group = Vec::new();
        if !generators.is_empty() {
            if group_cap == 0 {
                return Err(Error::Capacity);
            }
            let id = Action {
                sites: (0..sector.n()).collect(),
                rows: (0..sector.rows).collect(),
            };
            let mut seen = HashSet::new();
            seen.insert(id.clone());
            group.push(id);
            let mut i = 0;
            while i < group.len() {
                for g in generators {
                    let a = &group[i];
                    let next = Action {
                        sites: a.sites.iter().map(|&v| g.sites[v as usize]).collect(),
                        rows: a.rows.iter().map(|&v| g.rows[v as usize]).collect(),
                    };
                    if seen.insert(next.clone()) {
                        if group.len() >= group_cap {
                            return Err(Error::Capacity);
                        }
                        group.push(next);
                    }
                }
                i += 1;
            }
        }
        let inverse_sites = group.iter().map(|a| {
            let mut inv = vec![0; n];
            for (i, &v) in a.sites.iter().enumerate() {
                inv[v as usize] = i as u32;
            }
            inv
        }).collect();
        let keyer = SyndromeKeyer::new(&binding, sector.rows);
        let columns = sector.h.iter().map(|c| keyer.key(c)).collect::<Result<_, _>>()?;
        Ok(Self { sector, binding, keyer, columns, group, inverse_sites })
    }

    fn canonical(&self, s: &[u64]) -> (Words, usize) {
        let mut best = s.to_vec();
        let mut transporter = 0;
        for (i, a) in self.group.iter().enumerate().skip(1) {
            let candidate = permute_bits(s, &a.rows);
            if syndrome_cmp(&candidate, &best) == Ordering::Less {
                best = candidate;
                transporter = i;
            }
        }
        (best, transporter)
    }

    fn syndrome(&self, r: &[u32]) -> Words {
        let mut s = vec![0; word_count(self.sector.rows as usize)];
        for &v in r {
            xor(&mut s, &self.sector.h[v as usize]);
        }
        s
    }

    fn record_key(&self, r: &[u32], id: u64) -> Result<Option<Key>, Error> {
        if self.group.is_empty() {
            let mut key = [0; 32];
            for &v in r {
                xor_key(&mut key, &self.columns[v as usize]);
            }
            return Ok(Some(key));
        }
        let s = self.syndrome(r);
        if self.canonical(&s).0 != s {
            return Ok(None);
        }
        for a in &self.group {
            if permute_bits(&s, &a.rows) == s {
                let mut moved: Vec<_> = r.iter().map(|&v| a.sites[v as usize]).collect();
                moved.sort_unstable();
                if support_to_id(self.sector.n(), &moved)? < id {
                    return Ok(None);
                }
            }
        }
        self.keyer.key(&s).map(Some)
    }

    fn walk(
        &self,
        ranges: &[Range<u64>],
        mut visit: impl FnMut(u64, &Key) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for range in ranges {
            let mut r = id_to_support(self.sector.n(), range.start)?;
            for id in range.clone() {
                if let Some(key) = self.record_key(&r, id)? {
                    visit(id, &key)?;
                }
                if id + 1 < range.end {
                    advance(self.sector.n(), &mut r);
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Pair32,
    All8,
    Bloom512(u8),
}

impl Codec {
    fn fields(self) -> Result<(u32, u8, u8, u64), Error> {
        match self {
            Self::Pair32 => Ok((7, 2, 0, 4)),
            Self::All8 => Ok((8, 3, 0, 8)),
            Self::Bloom512(b @ (12 | 16)) => Ok((9, 4, b, 0)),
            Self::Bloom512(_) => Err(Error::Invalid),
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Bloom512(pub [u64; 8]);

impl Bloom512 {
    pub fn mask(key: &Key) -> Self {
        Self(std::array::from_fn(|j| 1u64 << (key[8 + j] & 63)))
    }

    pub fn contains(&self, mask: &Self) -> bool {
        self.0.iter().zip(&mask.0).all(|(a, b)| a & b == *b)
    }

    pub fn merge_tile(dst: &mut [Self], src: &[Self]) -> Result<(), Error> {
        if dst.len() != src.len() {
            return Err(Error::Invalid);
        }
        for (block, contribution) in dst.iter_mut().zip(src) {
            for (a, b) in block.0.iter_mut().zip(&contribution.0) {
                *a |= *b;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Layout {
    count: usize,
    aux: usize,
    array1: usize,
    len: usize,
    stride: usize,
    t: u8,
}

fn size(x: u64) -> Result<usize, Error> {
    usize::try_from(x).map_err(|_| Error::Overflow)
}

impl Layout {
    fn new(codec: Codec, n: u32, count: u64, budget: u64) -> Result<Self, Error> {
        let (_, t, b, stride) = codec.fields()?;
        let ambient = support_count(n, t)?;
        if count == 0 || count > ambient {
            return Err(Error::Invalid);
        }
        if codec == Codec::Pair32 && ambient - 1 > u64::from(u32::MAX) {
            return Err(Error::Capacity);
        }
        let (aux, array1, len) = if stride == 0 {
            let m = u64::try_from((u128::from(count) * u128::from(b)).div_ceil(512))
                .map_err(|_| Error::Overflow)?;
            let len = m.checked_mul(64).and_then(|x| x.checked_add(256)).ok_or(Error::Overflow)?;
            (m, 0, len)
        } else {
            let k = count.div_ceil(8);
            let dir = (k + 1).checked_mul(8).ok_or(Error::Overflow)?;
            let a1 = align(dir, 64)?.checked_add(256).ok_or(Error::Overflow)?;
            let len = stride.checked_mul(count).and_then(|x| x.checked_add(a1))
                .ok_or(Error::Overflow)?;
            (k, a1, len)
        };
        let charge = charged_bytes(len)?;
        if charge > budget || (codec == Codec::Pair32 && charge > PAIR_CAP) {
            return Err(Error::Capacity);
        }
        Ok(Self {
            count: size(count)?, aux: size(aux)?, array1: size(array1)?,
            len: size(len)?, stride: size(stride)?, t,
        })
    }

    fn header(self, codec: Codec, sector: &SectorRef<'_>) -> Result<[u8; 256], Error> {
        let (number, t, b, _) = codec.fields()?;
        let mut h = [0; 256];
        for (i, v) in [number, 1, sector.n(), sector.rows].iter().enumerate() {
            h[4*i..4*i+4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [self.count as u64, self.aux as u64, 256, self.array1 as u64]
            .iter().enumerate()
        {
            put64(&mut h, 16 + 8*i, *v);
        }
        h[64] = t;
        h[65] = b;
        Ok(h)
    }
}

pub fn exact_data_len(codec: Codec, n: u32) -> Result<u64, Error> {
    let (_, t, _, stride) = codec.fields()?;
    if stride == 0 {
        return Err(Error::Invalid);
    }
    Ok(Layout::new(codec, n, support_count(n, t)?, u64::MAX)?.len as u64)
}

fn get64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off+8].try_into().expect("validated word offset"))
}

fn put64(data: &mut [u8], off: usize, value: u64) {
    data[off..off+8].copy_from_slice(&value.to_le_bytes());
}

fn bucket(key: &Key, count: usize) -> usize {
    (get64(key, 0) % count as u64) as usize
}

fn zero_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| Error::Capacity)?;
    out.resize(len, value);
    Ok(out)
}

pub struct Index<'a> {
    routing: &'a Routing<'a>,
    layout: Layout,
    data: Vec<u8>,
}

impl<'a> Index<'a> {
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn build(routing: &'a Routing<'a>, codec: Codec, budget: u64) -> Result<Self, Error> {
        let ambient = support_count(routing.sector.n(), codec.fields()?.1)?;
        Self::build_ranges(routing, codec, budget, &[0..ambient])
    }

    /// Ranges are in ordinal order. Only a fully enumerated index is returned.
    pub fn build_ranges(
        routing: &'a Routing<'a>,
        codec: Codec,
        budget: u64,
        ranges: &[Range<u64>],
    ) -> Result<Self, Error> {
        let n = routing.sector.n();
        let ambient = support_count(n, codec.fields()?.1)?;
        let mut end = 0;
        for r in ranges {
            if r.start != end || r.end <= r.start || r.end > ambient {
                return Err(Error::Incomplete);
            }
            end = r.end;
        }
        if end != ambient {
            return Err(Error::Incomplete);
        }
        let count = if routing.group.is_empty() {
            ambient
        } else {
            let mut total = 0u64;
            routing.walk(ranges, |_, _| {
                total = total.checked_add(1).ok_or(Error::Overflow)?;
                Ok(())
            })?;
            total
        };
        let l = Layout::new(codec, n, count, budget)?;
        let mut data = zero_vec(l.len, 0u8)?;
        data[..256].copy_from_slice(&l.header(codec, routing.sector)?);
        if l.stride == 0 {
            routing.walk(ranges, |_, key| {
                let off = 256 + 64 * bucket(key, l.aux);
                let mask = Bloom512::mask(key);
                for (j, &lane) in mask.0.iter().enumerate() {
                    let pos = off + 8*j;
                    let merged = get64(&data, pos) | lane;
                    put64(&mut data, pos, merged);
                }
                Ok(())
            })?;
        } else {
            let mut cursor = zero_vec(l.aux, 0usize)?;
            routing.walk(ranges, |_, key| {
                cursor[bucket(key, l.aux)] += 1;
                Ok(())
            })?;
            let mut total = 0usize;
            for (i, c) in cursor.iter_mut().enumerate() {
                put64(&mut data, 256 + 8*i, total as u64);
                let len = *c;
                *c = total;
                total = total.checked_add(len).ok_or(Error::Overflow)?;
            }
            if total != l.count {
                return Err(Error::Incomplete);
            }
            put64(&mut data, 256 + 8*l.aux, total as u64);
            routing.walk(ranges, |id, key| {
                let slot = &mut cursor[bucket(key, l.aux)];
                let off = l.array1 + *slot * l.stride;
                *slot += 1;
                if l.stride == 4 {
                    let short = u32::try_from(id).map_err(|_| Error::Overflow)?;
                    data[off..off+4].copy_from_slice(&short.to_le_bytes());
                } else {
                    put64(&mut data, off, id);
                }
                Ok(())
            })?;
        }
        Ok(Self { routing, layout: l, data })
    }

    /// Takes ownership of the validated bytes. Binding and checks_digest
    /// must be taken from the authenticated/validated outer directory.
    /// Replaying placement also detects self-consistently checksummed omissions.
    pub fn open(
        routing: &'a Routing<'a>,
        codec: Codec,
        data: Vec<u8>,
        binding: &Key,
        records: &[u8],
        checks_digest: &Key,
        budget: u64,
    ) -> Result<Self, Error> {
        if binding != &routing.binding || data.len() < 256 {
            return Err(Error::Invalid);
        }
        let l = Layout::new(codec, routing.sector.n(), get64(&data, 16), budget)?;
        if data.len() != l.len || data[..256] != l.header(codec, routing.sector)? {
            return Err(Error::Invalid);
        }
        Integrity::verify(&data, records, checks_digest)?;
        let index = Self { routing, layout: l, data };
        let mut cursor = Vec::new();
        if l.stride != 0 {
            cursor.try_reserve_exact(l.aux).map_err(|_| Error::Capacity)?;
            let mut prev = 0;
            for k in 0..=l.aux {
                let next = get64(&index.data, 256 + 8*k);
                if next < prev || next > l.count as u64 || (k == 0 && next != 0) {
                    return Err(Error::Invalid);
                }
                if k < l.aux {
                    cursor.push(next as usize);
                }
                prev = next;
            }
            if prev != l.count as u64 {
                return Err(Error::Incomplete);
            }
        }
        let through = support_count(routing.sector.n(), l.t)?;
        let mut seen = 0u64;
        routing.walk(&[0..through], |id, key| {
            let k = bucket(key, l.aux);
            if l.stride == 0 {
                if !index.maybe(key) {
                    return Err(Error::Incomplete);
                }
            } else {
                let pos = cursor[k];
                if pos >= index.boundary(k + 1) || index.ordinal(pos) != id {
                    return Err(Error::Incomplete);
                }
                cursor[k] += 1;
            }
            seen += 1;
            Ok(())
        })?;
        if seen != l.count as u64 {
            return Err(Error::Incomplete);
        }
        Ok(index)
    }

    fn boundary(&self, k: usize) -> usize {
        get64(&self.data, 256 + 8*k) as usize
    }

    fn ordinal(&self, pos: usize) -> u64 {
        let off = self.layout.array1 + self.layout.stride * pos;
        if self.layout.stride == 4 {
            u64::from(u32::from_le_bytes(self.data[off..off+4].try_into().expect("ordinal")))
        } else {
            get64(&self.data, off)
        }
    }

    fn maybe(&self, key: &Key) -> bool {
        let off = 256 + 64 * bucket(key, self.layout.aux);
        let block = Bloom512(std::array::from_fn(|j| get64(&self.data, off + 8*j)));
        block.contains(&Bloom512::mask(key))
    }
}

fn spend(credits: &mut u64) -> Result<(), Error> {
    *credits = credits.checked_sub(1).ok_or(Error::Capacity)?;
    Ok(())
}

struct Search<'a> {
    index: &'a Index<'a>,
    domain: &'a dyn PublicDomain,
    selected: Words,
    live: Words,
    deps: Deps,
    credits: u64,
}

impl Search<'_> {
    fn candidate(&self, r: &[u32], s: &[u64], b: u64) -> Option<Option<Vec<u32>>> {
        let route = self.index.routing;
        if r.len() as u64 > b || r.windows(2).any(|v| v[0] >= v[1])
            || r.iter().any(|&v| {
                v >= route.sector.n() || !bit(&self.live, v as usize)
                    || bit(&self.selected, v as usize)
            })
            || route.syndrome(r) != s
        {
            return Some(None);
        }
        let mut physical = self.selected.clone();
        for &v in r {
            toggle(&mut physical, v as usize);
        }
        route.sector.physical(&physical, self.domain)
    }

    fn run(&mut self, s: &mut [u64], b: u64, steps: u8) -> Result<Decision, Error> {
        spend(&mut self.credits)?;
        let idx = self.index;
        let route = idx.routing;
        let sector = route.sector;
        let wt: u64 = s.iter().map(|w| u64::from(w.count_ones())).sum();
        if u128::from(wt) > u128::from(b) * u128::from(sector.max_col_wt) {
            return Ok(Decision::Exclude(self.deps));
        }
        let mut unresolved = false;
        if wt == 0 {
            match self.candidate(&[], s, b) {
                Some(Some(w)) => return Ok(Decision::Witness(w)),
                None => unresolved = true,
                Some(None) => {}
            }
        }
        let (canonical, t) = route.canonical(s);
        let key = route.keyer.key(&canonical)?;
        let covered = b <= u64::from(idx.layout.t);
        if idx.layout.stride == 0 {
            if !idx.maybe(&key) && covered {
                return Ok(Decision::Exclude(self.deps));
            }
        } else {
            let k = bucket(&key, idx.layout.aux);
            for pos in idx.boundary(k)..idx.boundary(k + 1) {
                spend(&mut self.credits)?;
                let r = id_to_support(sector.n(), idx.ordinal(pos))?;
                if r.len() as u64 > b || route.syndrome(&r) != canonical {
                    continue;
                }
                if route.group.is_empty() {
                    match self.candidate(&r, s, b) {
                        Some(Some(w)) => return Ok(Decision::Witness(w)),
                        None => unresolved = true,
                        Some(None) => {}
                    }
                } else {
                    for h in &route.group {
                        spend(&mut self.credits)?;
                        if permute_bits(&canonical, &h.rows) != canonical {
                            continue;
                        }
                        let mut lift: Vec<_> = r.iter()
                            .map(|&v| route.inverse_sites[t][h.sites[v as usize] as usize])
                            .collect();
                        lift.sort_unstable();
                        match self.candidate(&lift, s, b) {
                            Some(Some(w)) => return Ok(Decision::Witness(w)),
                            None => unresolved = true,
                            Some(None) => {}
                        }
                    }
                }
            }
            if covered && !unresolved {
                return Ok(Decision::Exclude(Deps(self.deps.0 | 2 | 4)));
            }
        }
        if steps == 0 || b == 0 || wt == 0 {
            return Ok(Decision::Defer);
        }
        let row = ones(s).next().ok_or(Error::Invalid)?;
        let mut all_excluded = true;
        let mut deps = self.deps.0;
        for q in 0..sector.h.len() {
            if !bit(&self.live, q) || !bit(&sector.h[q], row) {
                continue;
            }
            toggle(&mut self.selected, q);
            toggle(&mut self.live, q);
            xor(s, &sector.h[q]);
            let result = self.run(s, b - 1, steps - 1);
            xor(s, &sector.h[q]);
            toggle(&mut self.live, q);
            toggle(&mut self.selected, q);
            match result? {
                w @ Decision::Witness(_) => return Ok(w),
                Decision::Defer => all_excluded = false,
                Decision::Exclude(d) => deps |= d.0,
            }
        }
        Ok(if all_excluded { Decision::Exclude(Deps(deps)) } else { Decision::Defer })
    }
}

/// A direct-only call uses steps=0. Credits bound recursive nodes, bucket
/// records, and stabilizer elements examined during lift enumeration.
pub fn probe_mitm(index: &Index<'_>, node: &NodeRef<'_>, steps: u8, credits: u64) -> Decision {
    if steps > 2 || !index.routing.sector.valid_node(node) {
        return Decision::Defer;
    }
    let deps = Deps(node.live_deps.0 | 1);
    if node.remaining < 0 {
        return Decision::Exclude(deps);
    }
    let mut search = Search {
        index, domain: node.domain, selected: node.selected.to_vec(),
        live: node.live.to_vec(), deps, credits,
    };
    search.run(&mut node.syndrome.to_vec(), node.remaining as u64, steps)
        .unwrap_or(Decision::Defer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accept(_: &[u32]) -> bool { true }
    fn terminal(_: &[u32]) -> Option<bool> { Some(true) }

    fn probe(index: &Index<'_>, p: u64, f: u64, b: i64, steps: u8) -> Decision {
        let sector = index.routing.sector;
        let s = image(sector.h, &[p], word_count(sector.rows as usize));
        let node = NodeRef {
            selected: &[p], fixed_zero: &[0], live: &[f], syndrome: &s, logical: None,
            remaining: b, state_epoch: 0, live_deps: Deps(0), domain: &accept,
        };
        probe_mitm(index, &node, steps, u64::MAX)
    }

    #[test]
    fn rank_is_reversible() {
        for n in 0..=14 {
            let count = support_count(n, 4).unwrap();
            for id in 0..count {
                let r = id_to_support(n, id).unwrap();
                assert_eq!(support_to_id(n, &r), Ok(id));
            }
            assert!(id_to_support(n, count).is_err());
        }
        assert_eq!(support_to_id(0, &[]), Ok(0));
        assert!(support_to_id(3, &[1, 1]).is_err());
        assert!(support_to_id(3, &[2, 1]).is_err());
        assert!(support_to_id(3, &[3]).is_err());
        assert!(support_count(u32::MAX, 4).is_err());
    }

    #[test]
    fn hashes_and_integrity() {
        fn hex(k: Key) -> String {
            k.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().concat()
        }
        assert_eq!(hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(sha256(&[b'a'; 64])),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
        assert_eq!(crc32c(b"123456789"), 0xe3069283);
        let mut data = vec![17; CHUNK + 1];
        let mut checks = Integrity::build(&data).unwrap();
        assert_eq!(checks.records.len(), 72);
        assert!(Integrity::verify(&data, &checks.records, &checks.digest).is_ok());
        data[CHUNK] ^= 1;
        assert!(Integrity::verify(&data, &checks.records, &checks.digest).is_err());
        data[CHUNK] ^= 1;
        checks.records[0] ^= 1;
        assert!(Integrity::verify(&data, &checks.records, &checks.digest).is_err());
    }

    #[test]
    fn compact_charge_and_cap_equality() {
        assert_eq!(support_count(2880, 2), Ok(4_148_641));
        let len = exact_data_len(Codec::Pair32, 2880).unwrap();
        let cap = charged_bytes(len).unwrap();
        assert_eq!(cap, 5066 * 4096);
        assert!(cap < PAIR_CAP);
        let n = support_count(2880, 2).unwrap();
        assert!(Layout::new(Codec::Pair32, 2880, n, cap).is_ok());
        assert!(Layout::new(Codec::Pair32, 2880, n, cap - 1).is_err());
        assert!(charged_bytes(u64::MAX).is_err());
    }

    #[test]
    fn constant_hash_keeps_all_ordinals_and_heavier_witness() {
        let cols = vec![vec![3], vec![3], vec![2], vec![1]];
        let sector = SectorRef::new(2, &cols, &[vec![3]], None, &terminal).unwrap();
        let mut route = Routing::new(&sector, [9; 32], &[], 0).unwrap();
        route.keyer.seeds.fill([0; 32]);
        route.columns.fill([0; 32]);
        for codec in [Codec::Pair32, Codec::All8] {
            let idx = Index::build(&route, codec, u64::MAX).unwrap();
            assert_eq!(idx.boundary(1), idx.layout.count);
            for pos in 0..idx.layout.count {
                assert_eq!(idx.ordinal(pos), pos as u64);
            }
            assert_eq!(probe(&idx, 1, 14, 2, 0), Decision::Witness(vec![0, 2, 3]));
        }
        for b in [12, 16] {
            let idx = Index::build(&route, Codec::Bloom512(b), u64::MAX).unwrap();
            for id in 0..support_count(4, 4).unwrap() {
                let r = id_to_support(4, id).unwrap();
                assert!(idx.maybe(&route.keyer.key(&route.syndrome(&r)).unwrap()));
            }
        }
    }

    #[test]
    fn integrity_routing_manifest_and_tiles() {
        let h: Vec<_> = (0..6).map(|i| vec![1 << i]).collect();
        let sector = SectorRef::new(6, &h, &[], None, &terminal).unwrap();
        let route = Routing::new(&sector, [1; 32], &[], 0).unwrap();
        for codec in [Codec::Pair32, Codec::All8, Codec::Bloom512(12)] {
            assert!(Index::build_ranges(&route, codec, u64::MAX, &[0..3, 4..5]).is_err());
            let idx = Index::build(&route, codec, u64::MAX).unwrap();
            let open = |bytes: Vec<u8>, binding: &Key| {
                let checks = Integrity::build(&bytes).unwrap();
                Index::open(&route, codec, bytes, binding, &checks.records, &checks.digest, u64::MAX)
                    .is_ok()
            };
            assert!(open(idx.data.clone(), &[1; 32]));
            assert!(!open(idx.data.clone(), &[2; 32]));
            assert!(!open(idx.data[..255].to_vec(), &[1; 32]));
            let mut damaged = idx.data.clone();
            if idx.layout.stride == 0 {
                damaged[256..].fill(0);
            } else {
                damaged[256] = 1;
            }
            assert!(!open(damaged, &[1; 32]));
        }
        let a = Bloom512::mask(&[0; 32]);
        let b = Bloom512::mask(&[7; 32]);
        let mut tile = [a];
        Bloom512::merge_tile(&mut tile, &[b]).unwrap();
        assert!(tile[0].contains(&a) && tile[0].contains(&b));
    }

    #[test]
    fn radius_boundary_and_fresh_odd_rows() {
        let h: Vec<_> = [1, 2, 4, 8, 1, 2, 4, 8, 48].iter().map(|&x| vec![x]).collect();
        let sector = SectorRef::new(6, &h, &[], None, &terminal).unwrap();
        let route = Routing::new(&sector, [0; 32], &[], 0).unwrap();
        let idx = Index::build(&route, Codec::Pair32, u64::MAX).unwrap();
        assert!(matches!(probe(&idx, 7, 112, 2, 0), Decision::Exclude(_)));
        assert_eq!(probe(&idx, 7, 112, 3, 0), Decision::Defer);
        assert_eq!(probe(&idx, 7, 112, 3, 1), Decision::Witness(vec![0,1,2,4,5,6]));
        assert_eq!(probe(&idx, 15, 240, 4, 1), Decision::Defer);
        assert_eq!(probe(&idx, 15, 240, 4, 2), Decision::Witness((0..8).collect()));
        assert!(matches!(probe(&idx, 15, 112, 4, 2), Decision::Exclude(_)));
        assert_eq!(probe(&idx, 0, 17, 2, 0), Decision::Witness(vec![0,4]));
    }

    #[test]
    fn bloom_absence_and_unresolved_child() {
        let h: Vec<_> = (0..10).map(|i| vec![1 << (i % 5)]).collect();
        let unknown = |_: &[u32]| None;
        let sector = SectorRef::new(5, &h, &[], None, &unknown).unwrap();
        let route = Routing::new(&sector, [3; 32], &[], 0).unwrap();
        let idx = Index::build(&route, Codec::Bloom512(16), u64::MAX).unwrap();
        // Zeroing only the probe credits also covers cancellation before a proof.
        assert_eq!(probe(&idx, 31, 992, 5, 0), Decision::Defer);
        assert!(matches!(probe(&idx, 31, 992, 4, 0), Decision::Exclude(_)));
        let exact = Index::build(&route, Codec::All8, u64::MAX).unwrap();
        assert_eq!(probe(&exact, 31, 992, 5, 2), Decision::Defer);
    }

    #[test]
    fn transporter_and_physical_kernel() {
        let h = vec![vec![1], vec![1], vec![2], vec![2]];
        let sector = SectorRef::new(2, &h, &[], None, &terminal).unwrap();
        let swap = Action { sites: vec![2,3,0,1], rows: vec![1,0] };
        let kernel = Action { sites: vec![1,0,3,2], rows: vec![0,1] };
        let generators = [swap, kernel];
        assert!(Routing::new(&sector, [0;32], &generators, 3).is_err());
        let route = Routing::new(&sector, [0;32], &generators, 4).unwrap();
        let (c, t) = route.canonical(&[1]);
        assert_eq!(c, vec![2]);
        assert_ne!(t, 0);
        let idx = Index::build(&route, Codec::Pair32, u64::MAX).unwrap();
        assert!(idx.layout.count < support_count(4, 2).unwrap() as usize);
        assert_eq!(probe(&idx, 1, 2, 1, 0), Decision::Witness(vec![0,1]));
        let bad = Action { sites: vec![2,3,0,1], rows: vec![0,1] };
        assert!(Routing::new(&sector, [0;32], &[bad], 4).is_err());
    }
}
