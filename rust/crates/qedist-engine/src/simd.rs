//! Safe runtime x86_64 ISA feature detection and bit-parallel kernels.
//!
//! Compiles cleanly for generic `x86_64-unknown-linux-gnu` and static
//! `x86_64-unknown-linux-musl` WITHOUT `-C target-cpu=native`. At runtime,
//! `is_x86_feature_detected!` dispatches into `#[target_feature(...)]`
//! specialized kernels so hardware `POPCNT`, `TZCNT`/`BLSR` (BMI1/BMI2),
//! `AVX2`, and `AVX-512 VPOPCNTDQ` are used whenever the host CPU supports them.
//!
//! Dual-ISA Purity (`W31-K1`):
//! - Portable `x86_64-v3` musl builds emit 0/0/0/0 forbidden AVX-512VL/BW/DQ/`pext`/`pdep`
//!   instructions (all native `v4` intrinsics are compile-time gated on `target_feature`).
//! - Native `x86_64-v4` builds (`-C target-cpu=x86-64-v4 -C target-feature=+avx512vpopcntdq`)
//!   inline zero-overhead ZMM/YMM-EVEX + `VPOPCNTDQ` primitives.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Compile-time predicate: `true` iff compiled natively for `x86_64-v4` + `VPOPCNTDQ`.
pub const HAS_NATIVE_V4: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
));

/// Detected hardware ISA acceleration tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IsaLevel {
    Scalar,
    Popcnt,
    PopcntBmi2,
    Avx2,
    Avx512Vpopcntdq,
}

impl IsaLevel {
    /// Limit a library caller's requested tier to what this build can use on this CPU.
    #[inline]
    pub(crate) fn for_host(self) -> Self {
        self.min(detect_isa_level())
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            IsaLevel::Scalar => "scalar",
            IsaLevel::Popcnt => "popcnt",
            IsaLevel::PopcntBmi2 => "popcnt+bmi2",
            IsaLevel::Avx2 => "avx2+bmi2+popcnt",
            IsaLevel::Avx512Vpopcntdq => "avx512vpopcntdq+avx2+bmi2+popcnt",
        }
    }

    pub fn from_str_loose(s: &str) -> Result<Option<Self>, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(None),
            "scalar" | "scalar-sse2" | "sse2" => Ok(Some(IsaLevel::Scalar)),
            "popcnt" => Ok(Some(IsaLevel::Popcnt)),
            "bmi2" | "popcnt-bmi2" | "popcnt+bmi2" => Ok(Some(IsaLevel::PopcntBmi2)),
            "avx2" | "avx2-bmi2" | "avx2+bmi2+popcnt" => Ok(Some(IsaLevel::Avx2)),
            "avx512" | "avx512-vpopcnt" | "avx512vpopcntdq" => {
                Ok(Some(IsaLevel::Avx512Vpopcntdq))
            }
            other => Err(format!(
                "unknown --force-isa '{other}' (expected auto|scalar|popcnt|bmi2|avx2|avx512)"
            )),
        }
    }
}

/// Detect the highest supported ISA level on the current CPU (cached).
pub fn detect_isa_level() -> IsaLevel {
    static CACHED: OnceLock<IsaLevel> = OnceLock::new();
    *CACHED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(not(feature = "strict_v3"))]
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vpopcntdq")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("popcnt")
            {
                return IsaLevel::Avx512Vpopcntdq;
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("popcnt")
            {
                return IsaLevel::Avx2;
            }
            if is_x86_feature_detected!("popcnt")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
            {
                return IsaLevel::PopcntBmi2;
            }
            if is_x86_feature_detected!("popcnt") {
                return IsaLevel::Popcnt;
            }
        }
        IsaLevel::Scalar
    })
}

/// Runtime predicate: `true` iff this binary permits runtime EVEX-256 (`not(feature = "strict_v3")`)
/// AND the host CPU supports ALL 9 features required by the width-adaptive EVEX-256 + VPOPCNTDQ
/// kernels (`avx512f`, `avx512vl`, `avx512bw`, `avx512dq`, `avx512vpopcntdq`, `avx2`, `bmi1`,
/// `bmi2`, `popcnt`). Strictly preserves BMI2 authorization per kernel.
#[inline]
pub fn has_runtime_evex256() -> bool {
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    {
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vpopcntdq")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("popcnt")
        })
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "strict_v3"))))]
    {
        false
    }
}

/// True iff `isa_level` authorizes AVX-512 (respecting `--force-isa`!) AND the build + host CPU
/// support full EVEX-256 (`avx512f+vl+bw+dq+vpopcntdq+avx2+bmi1+bmi2+popcnt`).
#[inline]
pub fn evex256_authorized(isa_level: IsaLevel) -> bool {
    matches!(isa_level, IsaLevel::Avx512Vpopcntdq) && has_runtime_evex256()
}

/// Resolve an optional forced ISA override, ensuring the host CPU supports it safely.
pub fn resolve_isa_level(force: Option<IsaLevel>) -> Result<IsaLevel, String> {
    let hw = detect_isa_level();
    match force {
        None => Ok(hw),
        Some(req) => {
            if req <= hw {
                Ok(req)
            } else {
                Err(format!(
                    "requested ISA '{}' is not supported by host CPU (max: '{}')",
                    req.as_str(),
                    hw.as_str()
                ))
            }
        }
    }
}

/// Fast runtime-dispatched XOR-assign over `u64` word slices (`dst[w] ^= src[w]`).
#[inline]
pub fn xor_words_in_place(dst: &mut [u64], src: &[u64]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if dst.len() >= 8 {
            // SAFETY: compile-time `avx512f` + `avx2` guaranteed on native `x86_64-v4`.
            unsafe { xor_words_avx512_v4(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 if dst.len() >= 4 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                unsafe { xor_words_avx2(dst, src) };
                return;
            }
            _ => {}
        }
    }
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a ^= b;
    }
}

/// Fast 3-way XOR-assign over `u64` word slices (`dst[w] ^= a[w] ^ b[w]`).
/// Uses single-instruction `vpternlogq(0x96)` on native `x86_64-v4` and AVX2 on `v3`.
#[inline]
pub fn ternary_xor3_words(dst: &mut [u64], a: &[u64], b: &[u64]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if dst.len() >= 4 {
            // SAFETY: compile-time `avx512f` + `avx512vl` guaranteed on native `x86_64-v4`.
            unsafe { ternary_xor3_words_v4(dst, a, b) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 if dst.len() >= 4 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                unsafe { ternary_xor3_words_avx2(dst, a, b) };
                return;
            }
            _ => {}
        }
    }
    for i in 0..dst.len() {
        dst[i] ^= a[i] ^ b[i];
    }
}

/// Fast runtime-dispatched total popcount over `u64` word slices.
#[inline]
pub fn popcount_words(words: &[u64]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            #[cfg(not(feature = "strict_v3"))]
            IsaLevel::Avx512Vpopcntdq if words.len() >= 8 => {
                // SAFETY: `detect_isa_level()` checked `avx512f` + `avx512vpopcntdq`.
                return unsafe { popcount_words_avx512(words) };
            }
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 | IsaLevel::PopcntBmi2 | IsaLevel::Popcnt => {
                // SAFETY: `detect_isa_level()` checked `popcnt`.
                return unsafe { popcount_words_popcnt(words) };
            }
            IsaLevel::Scalar => {}
        }
    }
    words.iter().map(|w| w.count_ones()).sum()
}

/// Fast popcount of intersection `sum_w (a[w] & b[w]).count_ones()`.
#[inline]
pub fn and_popcount_words(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if a.len() >= 4 {
            // SAFETY: compile-time `avx512f` + `avx512vl` + `avx512vpopcntdq` guaranteed on native `v4`.
            return unsafe { and_popcount_words_v4(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 | IsaLevel::PopcntBmi2 | IsaLevel::Popcnt => {
                // SAFETY: `detect_isa_level()` checked `popcnt`.
                return unsafe { and_popcount_words_popcnt(a, b) };
            }
            IsaLevel::Scalar => {}
        }
    }
    let mut acc = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x & y).count_ones();
    }
    acc
}

/// Count set bits in the intersection using at most the requested instruction set.
/// Requests above the host's capabilities fall back to a supported implementation.
#[inline]
pub fn and_popcount_words_with_isa(a: &[u64], b: &[u64], isa_level: IsaLevel) -> u32 {
    assert_eq!(a.len(), b.len());
    let isa_level = isa_level.for_host();
    #[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
    if a.len() >= 4 && evex256_authorized(isa_level) {
        return unsafe { and_popcount_words_v4_rt(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if !matches!(isa_level, IsaLevel::Scalar) {
        return unsafe { and_popcount_words_popcnt(a, b) };
    }
    let _ = isa_level;
    let mut acc = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x & y).count_ones();
    }
    acc
}

#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vpopcntdq,avx2,bmi1,bmi2,popcnt")]
#[inline]
unsafe fn and_popcount_words_v4_rt(a: &[u64], b: &[u64]) -> u32 {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_popcnt_epi64,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm512_add_epi64, _mm512_and_si512,
        _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64, _mm512_setzero_si512,
    };
    let n = a.len();
    let mut i = 0usize;
    let mut total = 0u64;
    if n > 16 {
        let mut vacc = _mm512_setzero_si512();
        while i + 8 <= n {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            vacc = _mm512_add_epi64(vacc, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
            i += 8;
        }
        total += _mm512_reduce_add_epi64(vacc) as u64;
    } else if n >= 4 {
        let mut vacc = _mm256_setzero_si256();
        while i + 4 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
            vacc = _mm256_add_epi64(vacc, _mm256_popcnt_epi64(_mm256_and_si256(va, vb)));
            i += 4;
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), vacc);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
    if i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let pc = _mm256_popcnt_epi64(_mm256_and_si256(va, vb));
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
        i += 4;
    }
    while i < n {
        total += u64::from((*a.get_unchecked(i) & *b.get_unchecked(i)).count_ones());
        i += 1;
    }
    total as u32
}

/// Fast bitboard subset-violation test: returns `true` iff `∃ w: (a[w] & !b[w]) != 0`
/// (i.e. `a` is NOT a subset of `b`). Hot loop for `W31-B4` nogood dominance & `S40a`.
#[inline]
pub fn andnot_any_words(a: &[u64], b: &[u64]) -> bool {
    assert_eq!(a.len(), b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if a.len() >= 4 {
            // SAFETY: compile-time `avx512f` + `avx512vl` guaranteed on native `v4`.
            return unsafe { andnot_any_words_v4(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 if a.len() >= 4 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                return unsafe { andnot_any_words_avx2(a, b) };
            }
            _ => {}
        }
    }
    for (&x, &y) in a.iter().zip(b.iter()) {
        if (x & !y) != 0 {
            return true;
        }
    }
    false
}

/// Fast runtime-dispatched GF(2) dot-product parity `(a & b).popcount() & 1`.
#[inline]
pub fn dot_parity_words(a: &[u64], b: &[u64]) -> bool {
    assert_eq!(a.len(), b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if a.len() >= 4 {
            // SAFETY: compile-time `avx512f` + `avx512vl` + `avx512vpopcntdq` guaranteed on native `v4`.
            return unsafe { dot_parity_words_v4(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 if a.len() >= 4 => {
                // SAFETY: `detect_isa_level()` checked `avx2` + `popcnt`.
                return unsafe { dot_parity_words_avx2(a, b) };
            }
            _ => {}
        }
    }
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc ^= x & y;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if detect_isa_level() >= IsaLevel::Popcnt {
            // SAFETY: `popcnt` verified.
            return unsafe { popcnt64(acc) & 1 != 0 };
        }
    }
    (acc.count_ones() & 1) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline]
unsafe fn popcnt64(x: u64) -> u32 {
    x.count_ones()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn popcount_words_popcnt(words: &[u64]) -> u32 {
    let mut acc = 0u32;
    for &w in words {
        acc += w.count_ones();
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn and_popcount_words_popcnt(a: &[u64], b: &[u64]) -> u32 {
    let mut acc = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x & y).count_ones();
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_words_avx2(dst: &mut [u64], src: &[u64]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};
    let n = dst.len();
    let mut i = 0;
    while i + 4 <= n {
        let va = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(src.as_ptr().add(i).cast());
        let vr = _mm256_xor_si256(va, vb);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), vr);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) ^= *src.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_xor3_words_avx2(dst: &mut [u64], a: &[u64], b: &[u64]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};
    let n = dst.len();
    let mut i = 0;
    while i + 4 <= n {
        let vd = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let vr = _mm256_xor_si256(_mm256_xor_si256(vd, va), vb);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), vr);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) ^= *a.get_unchecked(i) ^ *b.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn andnot_any_words_avx2(a: &[u64], b: &[u64]) -> bool {
    use std::arch::x86_64::{_mm256_andnot_si256, _mm256_loadu_si256, _mm256_testz_si256};
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        // `_mm256_andnot_si256(vb, va)` computes `(!vb) & va == va & !vb`.
        let diff = _mm256_andnot_si256(vb, va);
        if _mm256_testz_si256(diff, diff) == 0 {
            return true;
        }
        i += 4;
    }
    while i < n {
        if (*a.get_unchecked(i) & !*b.get_unchecked(i)) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn dot_parity_words_avx2(a: &[u64], b: &[u64]) -> bool {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_setzero_si256, _mm256_xor_si256, _mm_cvtsi128_si64, _mm_srli_si128, _mm_xor_si128,
    };
    let n = a.len();
    let mut i = 0;
    let mut vacc = _mm256_setzero_si256();
    while i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        vacc = _mm256_xor_si256(vacc, _mm256_and_si256(va, vb));
        i += 4;
    }
    let lo = _mm256_castsi256_si128(vacc);
    let hi = _mm256_extracti128_si256::<1>(vacc);
    let x128 = _mm_xor_si128(lo, hi);
    let f64 = _mm_xor_si128(x128, _mm_srli_si128::<8>(x128));
    let mut acc = _mm_cvtsi128_si64(f64) as u64;
    while i < n {
        acc ^= *a.get_unchecked(i) & *b.get_unchecked(i);
        i += 1;
    }
    (acc.count_ones() & 1) != 0
}

#[cfg(all(target_arch = "x86_64", not(feature = "strict_v3")))]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
unsafe fn popcount_words_avx512(words: &[u64]) -> u32 {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512,
    };
    let n = words.len();
    let mut i = 0;
    let mut vacc = _mm512_setzero_si512();
    while i + 8 <= n {
        let v = _mm512_loadu_si512(words.as_ptr().add(i).cast());
        let pc = _mm512_popcnt_epi64(v);
        vacc = _mm512_add_epi64(vacc, pc);
        i += 8;
    }
    let mut lanes = [0u64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr().cast(), vacc);
    let mut total: u64 = lanes.iter().sum();
    while i < n {
        total += words.get_unchecked(i).count_ones() as u64;
        i += 1;
    }
    total as u32
}

// =========================================================================
// Native `x86_64-v4` (`AVX-512F+VL+BW+DQ+VPOPCNTDQ`) compile-time gated ops
// Zero instructions emitted in portable `x86_64-v3` musl builds!
// =========================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn xor_words_avx512_v4(dst: &mut [u64], src: &[u64]) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256, _mm512_loadu_si512,
        _mm512_storeu_si512, _mm512_xor_si512,
    };
    let n = dst.len();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(dst.as_ptr().add(i).cast());
        let vb = _mm512_loadu_si512(src.as_ptr().add(i).cast());
        _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), _mm512_xor_si512(va, vb));
        i += 8;
    }
    if i + 4 <= n {
        let va = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(src.as_ptr().add(i).cast());
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_xor_si256(va, vb));
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) ^= *src.get_unchecked(i);
        i += 1;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn ternary_xor3_words_v4(dst: &mut [u64], a: &[u64], b: &[u64]) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_ternarylogic_epi64, _mm512_loadu_si512,
        _mm512_storeu_si512, _mm512_ternarylogic_epi64,
    };
    let n = dst.len();
    let mut i = 0;
    while i + 8 <= n {
        let vd = _mm512_loadu_si512(dst.as_ptr().add(i).cast());
        let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
        let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
        let vr = _mm512_ternarylogic_epi64::<0x96>(vd, va, vb);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), vr);
        i += 8;
    }
    if i + 4 <= n {
        let vd = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let vr = _mm256_ternarylogic_epi64::<0x96>(vd, va, vb);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), vr);
        i += 4;
    }
    while i < n {
        *dst.get_unchecked_mut(i) ^= *a.get_unchecked(i) ^ *b.get_unchecked(i);
        i += 1;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn and_popcount_words_v4(a: &[u64], b: &[u64]) -> u32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_popcnt_epi64, _mm256_storeu_si256,
        _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_popcnt_epi64,
        _mm512_reduce_add_epi64, _mm512_setzero_si512,
    };
    let n = a.len();
    let mut i = 0;
    let mut total = 0u64;
    if n >= 8 {
        let mut vacc = _mm512_setzero_si512();
        while i + 8 <= n {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            vacc = _mm512_add_epi64(vacc, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
            i += 8;
        }
        total += _mm512_reduce_add_epi64(vacc) as u64;
    }
    if i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let pc = _mm256_popcnt_epi64(_mm256_and_si256(va, vb));
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), pc);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
        i += 4;
    }
    while i < n {
        total += (*a.get_unchecked(i) & *b.get_unchecked(i)).count_ones() as u64;
        i += 1;
    }
    total as u32
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn andnot_any_words_v4(a: &[u64], b: &[u64]) -> bool {
    use std::arch::x86_64::{
        _mm256_andnot_si256, _mm256_loadu_si256, _mm256_test_epi64_mask, _mm512_andnot_si512,
        _mm512_loadu_si512, _mm512_test_epi64_mask,
    };
    let n = a.len();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
        let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
        let diff = _mm512_andnot_si512(vb, va);
        if _mm512_test_epi64_mask(diff, diff) != 0 {
            return true;
        }
        i += 8;
    }
    if i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let diff = _mm256_andnot_si256(vb, va);
        if _mm256_test_epi64_mask(diff, diff) != 0 {
            return true;
        }
        i += 4;
    }
    while i < n {
        if (*a.get_unchecked(i) & !*b.get_unchecked(i)) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn dot_parity_words_v4(a: &[u64], b: &[u64]) -> bool {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_xor_si256, _mm512_and_si512, _mm512_castsi512_si256, _mm512_extracti64x4_epi64,
        _mm512_loadu_si512, _mm512_setzero_si512, _mm512_xor_si512, _mm_cvtsi128_si64,
        _mm_srli_si128, _mm_xor_si128,
    };
    let n = a.len();
    let mut i = 0;
    let mut yacc = std::arch::x86_64::_mm256_setzero_si256();
    if n >= 8 {
        let mut zacc = _mm512_setzero_si512();
        while i + 8 <= n {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            zacc = _mm512_xor_si512(zacc, _mm512_and_si512(va, vb));
            i += 8;
        }
        yacc = _mm256_xor_si256(
            _mm512_castsi512_si256(zacc),
            _mm512_extracti64x4_epi64::<1>(zacc),
        );
    }
    if i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        yacc = _mm256_xor_si256(yacc, _mm256_and_si256(va, vb));
        i += 4;
    }
    let lo = _mm256_castsi256_si128(yacc);
    let hi = _mm256_extracti128_si256::<1>(yacc);
    let x128 = _mm_xor_si128(lo, hi);
    let f64 = _mm_xor_si128(x128, _mm_srli_si128::<8>(x128));
    let mut acc = _mm_cvtsi128_si64(f64) as u64;
    while i < n {
        acc ^= *a.get_unchecked(i) & *b.get_unchecked(i);
        i += 1;
    }
    (acc.count_ones() & 1) != 0
}

/// Wave 33 (`W33-K2` / Pillar 2 `+w33bzrref` helper):
/// Compute `(hamming_weight, load4_total)` of `x = a ^ b` over `nw` words given `(b0, b1, b2)`,
/// where site load is `4*b2 + 2*b1 + b0` (standard `D4` binary encoding, `b2 => b1 == b0 == 0`).
///
/// - Native `x86_64-v4` (`nw <= 16`): 100% **EVEX-256 (`__m256i`, ZERO ZMM -> Ice Lake L0 turbo!)**
///   using `_mm256_maskz_loadu_epi64` on partial 1..3-word tails and `_mm256_popcnt_epi64`.
/// - Portable `x86_64-v3` (`0/0/0/0` forbidden AVX-512): exact scalar `count_ones()` loop.
#[inline]
pub fn xor_weight_and_load4_nw16(
    a: &[u64],
    b: &[u64],
    b0: &[u64],
    b1: &[u64],
    b2: &[u64],
    nw: usize,
) -> (u32, u32) {
    assert!(
        nw <= 16
            && a.len() >= nw
            && b.len() >= nw
            && b0.len() >= nw
            && b1.len() >= nw
            && b2.len() >= nw
    );
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        if nw > 0 {
            use std::arch::x86_64::{
                _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_maskz_loadu_epi64,
                _mm256_popcnt_epi64, _mm256_setzero_si256, _mm256_slli_epi64, _mm256_storeu_si256,
                _mm256_xor_si256,
            };
            unsafe {
                let mut vw = _mm256_setzero_si256();
                let mut vl = _mm256_setzero_si256();
                let mut i = 0usize;
                while i + 4 <= nw {
                    let va = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                    let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast());
                    let x = _mm256_xor_si256(va, vb);
                    let m0 = _mm256_loadu_si256(b0.as_ptr().add(i).cast());
                    let m1 = _mm256_loadu_si256(b1.as_ptr().add(i).cast());
                    let m2 = _mm256_loadu_si256(b2.as_ptr().add(i).cast());
                    vw = _mm256_add_epi64(vw, _mm256_popcnt_epi64(x));
                    let c0 = _mm256_popcnt_epi64(_mm256_and_si256(x, m0));
                    let c1 = _mm256_slli_epi64::<1>(_mm256_popcnt_epi64(_mm256_and_si256(x, m1)));
                    let c2 = _mm256_slli_epi64::<2>(_mm256_popcnt_epi64(_mm256_and_si256(x, m2)));
                    vl = _mm256_add_epi64(vl, _mm256_add_epi64(_mm256_add_epi64(c0, c1), c2));
                    i += 4;
                }
                if i < nw {
                    let rem = nw - i;
                    let mask = ((1u8 << rem) - 1) as u8;
                    let va = _mm256_maskz_loadu_epi64(mask, a.as_ptr().add(i).cast());
                    let vb = _mm256_maskz_loadu_epi64(mask, b.as_ptr().add(i).cast());
                    let x = _mm256_xor_si256(va, vb);
                    let m0 = _mm256_maskz_loadu_epi64(mask, b0.as_ptr().add(i).cast());
                    let m1 = _mm256_maskz_loadu_epi64(mask, b1.as_ptr().add(i).cast());
                    let m2 = _mm256_maskz_loadu_epi64(mask, b2.as_ptr().add(i).cast());
                    vw = _mm256_add_epi64(vw, _mm256_popcnt_epi64(x));
                    let c0 = _mm256_popcnt_epi64(_mm256_and_si256(x, m0));
                    let c1 = _mm256_slli_epi64::<1>(_mm256_popcnt_epi64(_mm256_and_si256(x, m1)));
                    let c2 = _mm256_slli_epi64::<2>(_mm256_popcnt_epi64(_mm256_and_si256(x, m2)));
                    vl = _mm256_add_epi64(vl, _mm256_add_epi64(_mm256_add_epi64(c0, c1), c2));
                }
                let mut lw = [0u64; 4];
                let mut ll = [0u64; 4];
                _mm256_storeu_si256(lw.as_mut_ptr().cast(), vw);
                _mm256_storeu_si256(ll.as_mut_ptr().cast(), vl);
                let wt = (lw[0] + lw[1] + lw[2] + lw[3]) as u32;
                let ld = (ll[0] + ll[1] + ll[2] + ll[3]) as u32;
                return (wt, ld);
            }
        }
    }
    let mut wt = 0u32;
    let mut ld = 0u32;
    for i in 0..nw {
        let x = a[i] ^ b[i];
        wt += x.count_ones();
        ld += (x & b0[i]).count_ones()
            + 2 * (x & b1[i]).count_ones()
            + 4 * (x & b2[i]).count_ones();
    }
    (wt, ld)
}

// ============================================================================
// Wave-12B (`W35BD512`, `W31-K1` Dual-ISA Pure): 512-Lane `i16` SIMD Primitives
// ============================================================================

/// Scalar reference for `add_i16_512` (`dst[i] = dst[i].wrapping_add(src[i])`).
#[inline]
pub fn add_i16_512_scalar(dst: &mut [i16; 512], src: &[i16; 512]) {
    for i in 0..512 {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

/// Scalar reference for `add_scaled_i16_512` (`dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(scale))`).
#[inline]
pub fn add_scaled_i16_512_scalar(dst: &mut [i16; 512], src: &[i16; 512], scale: i16) {
    if scale == 0 {
        return;
    }
    if scale == 1 {
        add_i16_512_scalar(dst, src);
        return;
    }
    for i in 0..512 {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(scale));
    }
}

/// Scalar reference for `cmp_gt_i16_512_mask`: bit `l` set iff `vals[l] > thresh`.
#[inline]
pub fn cmp_gt_i16_512_mask_scalar(vals: &[i16; 512], thresh: i16) -> [u64; 8] {
    let mut out = [0u64; 8];
    for w in 0..8 {
        let base = w << 6;
        let mut mask = 0u64;
        for b in 0..64 {
            if vals[base + b] > thresh {
                mask |= 1u64 << b;
            }
        }
        out[w] = mask;
    }
    out
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn add_i16_512_v4(dst: &mut [i16; 512], src: &[i16; 512]) {
    use std::arch::x86_64::{_mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512};
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        let vd = _mm512_loadu_si512(dp.add(i).cast());
        let vs = _mm512_loadu_si512(sp.add(i).cast());
        _mm512_storeu_si512(dp.add(i).cast(), _mm512_add_epi16(vd, vs));
        i += 32;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn add_scaled_i16_512_v4(dst: &mut [i16; 512], src: &[i16; 512], scale: i16) {
    use std::arch::x86_64::{
        _mm512_add_epi16, _mm512_loadu_si512, _mm512_mullo_epi16, _mm512_set1_epi16,
        _mm512_storeu_si512,
    };
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vscale = _mm512_set1_epi16(scale);
    let mut i = 0usize;
    while i < 512 {
        let vd = _mm512_loadu_si512(dp.add(i).cast());
        let vs = _mm512_loadu_si512(sp.add(i).cast());
        let vp = _mm512_mullo_epi16(vs, vscale);
        _mm512_storeu_si512(dp.add(i).cast(), _mm512_add_epi16(vd, vp));
        i += 32;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vpopcntdq",
))]
#[inline]
unsafe fn cmp_gt_i16_512_mask_v4(vals: &[i16; 512], thresh: i16) -> [u64; 8] {
    use std::arch::x86_64::{_mm512_cmpgt_epi16_mask, _mm512_loadu_si512, _mm512_set1_epi16};
    let vp = vals.as_ptr();
    let vt = _mm512_set1_epi16(thresh);
    let mut out = [0u64; 8];
    for w in 0..8 {
        let base = w << 6;
        let v0 = _mm512_loadu_si512(vp.add(base).cast());
        let v1 = _mm512_loadu_si512(vp.add(base + 32).cast());
        let lo = u64::from(_mm512_cmpgt_epi16_mask(v0, vt));
        let hi = u64::from(_mm512_cmpgt_epi16_mask(v1, vt));
        out[w] = lo | (hi << 32);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_i16_512_avx2(dst: &mut [i16; 512], src: &[i16; 512]) {
    use std::arch::x86_64::{_mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256};
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        let vd0 = _mm256_loadu_si256(dp.add(i).cast());
        let vs0 = _mm256_loadu_si256(sp.add(i).cast());
        let vd1 = _mm256_loadu_si256(dp.add(i + 16).cast());
        let vs1 = _mm256_loadu_si256(sp.add(i + 16).cast());
        _mm256_storeu_si256(dp.add(i).cast(), _mm256_add_epi16(vd0, vs0));
        _mm256_storeu_si256(dp.add(i + 16).cast(), _mm256_add_epi16(vd1, vs1));
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled_i16_512_avx2(dst: &mut [i16; 512], src: &[i16; 512], scale: i16) {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_set1_epi16,
        _mm256_storeu_si256,
    };
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vscale = _mm256_set1_epi16(scale);
    let mut i = 0usize;
    while i < 512 {
        let vd0 = _mm256_loadu_si256(dp.add(i).cast());
        let vs0 = _mm256_loadu_si256(sp.add(i).cast());
        let vd1 = _mm256_loadu_si256(dp.add(i + 16).cast());
        let vs1 = _mm256_loadu_si256(sp.add(i + 16).cast());
        _mm256_storeu_si256(
            dp.add(i).cast(),
            _mm256_add_epi16(vd0, _mm256_mullo_epi16(vs0, vscale)),
        );
        _mm256_storeu_si256(
            dp.add(i + 16).cast(),
            _mm256_add_epi16(vd1, _mm256_mullo_epi16(vs1, vscale)),
        );
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmp_gt_i16_512_mask_avx2(vals: &[i16; 512], thresh: i16) -> [u64; 8] {
    use std::arch::x86_64::{
        _mm256_cmpgt_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_packs_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };
    let vp = vals.as_ptr();
    let vt = _mm256_set1_epi16(thresh);
    let mut out = [0u64; 8];
    for w in 0..8 {
        let base = w << 6;
        let c0 = _mm256_cmpgt_epi16(_mm256_loadu_si256(vp.add(base).cast()), vt);
        let c1 = _mm256_cmpgt_epi16(_mm256_loadu_si256(vp.add(base + 16).cast()), vt);
        // `_mm256_packs_epi16` packs in-lane `[c0_lo, c1_lo, c0_hi, c1_hi]`; permute `0xD8`
        // (`[0, 2, 1, 3]`) restores linear `[c0_lo, c0_hi, c1_lo, c1_hi]` before `movemask`.
        let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c0, c1));
        let lo = (_mm256_movemask_epi8(p0) as u32) as u64;

        let c2 = _mm256_cmpgt_epi16(_mm256_loadu_si256(vp.add(base + 32).cast()), vt);
        let c3 = _mm256_cmpgt_epi16(_mm256_loadu_si256(vp.add(base + 48).cast()), vt);
        let p1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c2, c3));
        let hi = (_mm256_movemask_epi8(p1) as u32) as u64;

        out[w] = lo | (hi << 32);
    }
    out
}

/// 512-lane wrapping `i16` vector add (`dst[l] = dst[l].wrapping_add(src[l])`).
/// `W31-K1` Dual-ISA pure: compile-time AVX-512BW ZMM on native `v4`, runtime AVX2 YMM on `v3`,
/// bit-identical scalar fallback otherwise.
#[inline]
pub fn add_i16_512(dst: &mut [i16; 512], src: &[i16; 512]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        // SAFETY: compile-time `avx512f` + `avx512bw` guaranteed on native `x86_64-v4`.
        unsafe { add_i16_512_v4(dst, src) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                unsafe { add_i16_512_avx2(dst, src) };
                return;
            }
            _ => {}
        }
    }
    add_i16_512_scalar(dst, src);
}

/// 512-lane wrapping `i16` scaled add (`dst[l] = dst[l].wrapping_add(src[l].wrapping_mul(scale))`).
/// `W31-K1` Dual-ISA pure: compile-time AVX-512BW ZMM on native `v4`, runtime AVX2 YMM on `v3`,
/// bit-identical scalar fallback otherwise.
#[inline]
pub fn add_scaled_i16_512(dst: &mut [i16; 512], src: &[i16; 512], scale: i16) {
    if scale == 0 {
        return;
    }
    if scale == 1 {
        add_i16_512(dst, src);
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        // SAFETY: compile-time `avx512f` + `avx512bw` guaranteed on native `x86_64-v4`.
        unsafe { add_scaled_i16_512_v4(dst, src, scale) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                unsafe { add_scaled_i16_512_avx2(dst, src, scale) };
                return;
            }
            _ => {}
        }
    }
    add_scaled_i16_512_scalar(dst, src, scale);
}

/// 512-lane strict signed `>` comparison returning `[u64; 8]` bitmask (bit `l` set iff `vals[l] > thresh`).
/// `W31-K1` Dual-ISA pure: compile-time AVX-512BW ZMM on native `v4`, runtime AVX2 YMM on `v3`,
/// bit-identical scalar fallback otherwise.
#[inline]
pub fn cmp_gt_i16_512_mask(vals: &[i16; 512], thresh: i16) -> [u64; 8] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vpopcntdq",
    ))]
    {
        // SAFETY: compile-time `avx512f` + `avx512bw` guaranteed on native `x86_64-v4`.
        return unsafe { cmp_gt_i16_512_mask_v4(vals, thresh) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        match detect_isa_level() {
            IsaLevel::Avx512Vpopcntdq | IsaLevel::Avx2 => {
                // SAFETY: `detect_isa_level()` checked `avx2` support.
                return unsafe { cmp_gt_i16_512_mask_avx2(vals, thresh) };
            }
            _ => {}
        }
    }
    cmp_gt_i16_512_mask_scalar(vals, thresh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requested_isa_is_bounded_by_host() {
        use IsaLevel::*;
        let host = detect_isa_level();
        if let Ok(expected) = std::env::var("QEDIST_TEST_EXPECT_ISA") {
            assert_eq!(host.as_str(), expected, "unexpected instruction set on the test host");
            #[cfg(target_arch = "x86_64")]
            match expected.as_str() {
                "scalar" => assert!(!is_x86_feature_detected!("popcnt")),
                "popcnt" => {
                    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
                    assert!(!is_x86_feature_detected!("bmi2"));
                }
                _ => unreachable!("unknown CPU test fixture"),
            }
        }
        let a = [u64::MAX, 0, 0xf0, 0xff];
        let b = [1, u64::MAX, 0x0f, 0xff];
        for requested in [Scalar, Popcnt, PopcntBmi2, Avx2, Avx512Vpopcntdq] {
            let permitted = if requested <= host { requested } else { host };
            assert_eq!(requested.for_host(), permitted);
            assert_eq!(resolve_isa_level(Some(requested)).is_ok(), requested <= host);
            assert_eq!(and_popcount_words_with_isa(&a, &b, requested), 9);
        }
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn simd_primitives_parity_nw_0_to_48() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for nw in 0..=48usize {
            let a: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let c: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();

            // xor_words_in_place
            let mut got_xor = a.clone();
            let mut ref_xor = a.clone();
            xor_words_in_place(&mut got_xor, &b);
            for i in 0..nw {
                ref_xor[i] ^= b[i];
            }
            assert_eq!(got_xor, ref_xor, "xor_words_in_place mismatch at nw={nw}");

            // ternary_xor3_words
            let mut got_t3 = a.clone();
            let mut ref_t3 = a.clone();
            ternary_xor3_words(&mut got_t3, &b, &c);
            for i in 0..nw {
                ref_t3[i] ^= b[i] ^ c[i];
            }
            assert_eq!(got_t3, ref_t3, "ternary_xor3_words mismatch at nw={nw}");

            // popcount_words
            let ref_pc: u32 = a.iter().map(|w| w.count_ones()).sum();
            assert_eq!(popcount_words(&a), ref_pc, "popcount_words mismatch at nw={nw}");

            // and_popcount_words
            let ref_apc: u32 = a.iter().zip(b.iter()).map(|(&x, &y)| (x & y).count_ones()).sum();
            assert_eq!(
                and_popcount_words(&a, &b),
                ref_apc,
                "and_popcount_words mismatch at nw={nw}"
            );

            // dot_parity_words
            let ref_dp = (ref_apc & 1) != 0;
            assert_eq!(
                dot_parity_words(&a, &b),
                ref_dp,
                "dot_parity_words mismatch at nw={nw}"
            );

            // andnot_any_words: general random + exact subset + single-bit violation at every word
            let ref_an = a.iter().zip(b.iter()).any(|(&x, &y)| (x & !y) != 0);
            assert_eq!(
                andnot_any_words(&a, &b),
                ref_an,
                "andnot_any_words random mismatch at nw={nw}"
            );
            let sub: Vec<u64> = a.iter().zip(b.iter()).map(|(&x, &y)| x & y).collect();
            assert!(!andnot_any_words(&sub, &b), "exact subset falsely flagged at nw={nw}");
            if nw > 0 {
                for bad_w in [0, nw / 2, nw - 1] {
                    let mut viol = sub.clone();
                    let inv = !b[bad_w];
                    if inv != 0 {
                        let bit = 1u64 << inv.trailing_zeros();
                        viol[bad_w] |= bit;
                        assert!(
                            andnot_any_words(&viol, &b),
                            "single-bit violation missed at nw={nw}, w={bad_w}"
                        );
                    }
                }
            }
        }

        // Wave 33 `xor_weight_and_load4_nw16` parity across `nw = 0..=16` (including partial 1..3-word tails!)
        for nw in 0..=16usize {
            let a: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let b: Vec<u64> = (0..nw).map(|_| lcg(&mut seed)).collect();
            let mut b2 = vec![0u64; nw];
            let mut b1 = vec![0u64; nw];
            let mut b0 = vec![0u64; nw];
            for i in 0..nw {
                let r2 = lcg(&mut seed) & lcg(&mut seed);
                b2[i] = r2;
                b1[i] = lcg(&mut seed) & !r2;
                b0[i] = lcg(&mut seed) & !r2;
            }
            let mut exp_w = 0u32;
            let mut exp_l = 0u32;
            for i in 0..nw {
                let x = a[i] ^ b[i];
                exp_w += x.count_ones();
                exp_l += (x & b0[i]).count_ones()
                    + 2 * (x & b1[i]).count_ones()
                    + 4 * (x & b2[i]).count_ones();
            }
            assert_eq!(
                xor_weight_and_load4_nw16(&a, &b, &b0, &b1, &b2, nw),
                (exp_w, exp_l),
                "xor_weight_and_load4_nw16 mismatch nw={nw}"
            );
        }
    }

    #[test]
    fn simd_i16_512_parity_all_isas() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;

        // 1. Single-bit position sweep across all 512 lanes for `cmp_gt_i16_512_mask`
        //    (catches any AVX2/AVX-512 lane-ordering or permute bug immediately!).
        for pos in 0..512usize {
            let mut vals = [0i16; 512];
            vals[pos] = 1;
            let got = cmp_gt_i16_512_mask(&vals, 0);
            let exp = cmp_gt_i16_512_mask_scalar(&vals, 0);
            assert_eq!(got, exp, "single-bit cmp_gt mismatch at pos={pos}");
            let mut want = [0u64; 8];
            want[pos >> 6] = 1u64 << (pos & 63);
            assert_eq!(got, want, "single-bit mask mismatch at pos={pos}");
            #[cfg(target_arch = "x86_64")]
            if matches!(detect_isa_level(), IsaLevel::Avx2 | IsaLevel::Avx512Vpopcntdq) {
                let got_avx2 = unsafe { cmp_gt_i16_512_mask_avx2(&vals, 0) };
                assert_eq!(got_avx2, want, "avx2 single-bit mismatch at pos={pos}");
            }
        }

        // 2. Random & extreme values across `add_i16_512`, `add_scaled_i16_512`, `cmp_gt_i16_512_mask`.
        let scales = [-17i16, -2, -1, 0, 1, 2, 7, 120, i16::MIN, i16::MAX];
        let thresholds = [
            i16::MIN,
            -32_000,
            -121,
            -1,
            0,
            1,
            120,
            32_000,
            i16::MAX - 1,
            i16::MAX,
        ];
        for trial in 0..64usize {
            let mut a = [0i16; 512];
            let mut b = [0i16; 512];
            for i in 0..512 {
                if trial == 0 {
                    // Explicit extreme boundary stress
                    a[i] = match i % 6 {
                        0 => i16::MIN,
                        1 => -32_000,
                        2 => -1,
                        3 => 0,
                        4 => 32_000,
                        _ => i16::MAX,
                    };
                    b[i] = match (i / 6) % 5 {
                        0 => -120,
                        1 => -1,
                        2 => 0,
                        3 => 1,
                        _ => 120,
                    };
                } else {
                    a[i] = (lcg(&mut seed) >> 48) as i16;
                    b[i] = (lcg(&mut seed) >> 48) as i16;
                }
            }

            let mut got_add = a;
            let mut exp_add = a;
            add_i16_512(&mut got_add, &b);
            add_i16_512_scalar(&mut exp_add, &b);
            assert_eq!(got_add, exp_add, "add_i16_512 mismatch trial={trial}");
            #[cfg(target_arch = "x86_64")]
            if matches!(detect_isa_level(), IsaLevel::Avx2 | IsaLevel::Avx512Vpopcntdq) {
                let mut got_avx2 = a;
                unsafe { add_i16_512_avx2(&mut got_avx2, &b) };
                assert_eq!(got_avx2, exp_add, "add_i16_512_avx2 mismatch trial={trial}");
            }

            for &sc in &scales {
                let mut got_s = a;
                let mut exp_s = a;
                add_scaled_i16_512(&mut got_s, &b, sc);
                add_scaled_i16_512_scalar(&mut exp_s, &b, sc);
                assert_eq!(got_s, exp_s, "add_scaled_i16_512 mismatch trial={trial} sc={sc}");
                #[cfg(target_arch = "x86_64")]
                if matches!(detect_isa_level(), IsaLevel::Avx2 | IsaLevel::Avx512Vpopcntdq) {
                    let mut got_avx2 = a;
                    unsafe { add_scaled_i16_512_avx2(&mut got_avx2, &b, sc) };
                    assert_eq!(
                        got_avx2, exp_s,
                        "add_scaled_i16_512_avx2 mismatch trial={trial} sc={sc}"
                    );
                }
            }

            for &th in &thresholds {
                let got_m = cmp_gt_i16_512_mask(&a, th);
                let exp_m = cmp_gt_i16_512_mask_scalar(&a, th);
                assert_eq!(got_m, exp_m, "cmp_gt_i16_512_mask mismatch trial={trial} th={th}");
                #[cfg(target_arch = "x86_64")]
                if matches!(detect_isa_level(), IsaLevel::Avx2 | IsaLevel::Avx512Vpopcntdq) {
                    let got_avx2 = unsafe { cmp_gt_i16_512_mask_avx2(&a, th) };
                    assert_eq!(
                        got_avx2, exp_m,
                        "cmp_gt_i16_512_mask_avx2 mismatch trial={trial} th={th}"
                    );
                }
            }
        }
    }

    #[test]
    fn w5_seal0_strict_v3_caps_global_resolver_at_avx2() {
        let hw = detect_isa_level();
        #[cfg(feature = "strict_v3")]
        {
            assert!(
                hw <= IsaLevel::Avx2,
                "strict_v3 build must cap detect_isa_level() at Avx2, got {:?}",
                hw
            );
            assert!(
                resolve_isa_level(Some(IsaLevel::Avx512Vpopcntdq)).is_err(),
                "strict_v3 build must reject --force-isa avx512"
            );
            assert!(!evex256_authorized(IsaLevel::Avx512Vpopcntdq));
        }
        assert!(resolve_isa_level(Some(IsaLevel::Scalar)).is_ok());
        assert_eq!(resolve_isa_level(None).unwrap(), hw);
    }
}
