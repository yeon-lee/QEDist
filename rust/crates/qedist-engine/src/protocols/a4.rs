//! Protocol `A4-CDCL` (`W6-F`): Sound Thread-Local L2 Pure-Syndrome Nogood Cache.
//!
//! Strictly implements `docs/proposals/algebra_protocols.md §13.4` (Theorem `A4.4`)
//! and `verify/soundness_audit.md` (`Cond A4-1..5`):
//! - Thread-local lock-free `4096`-slot L2-resident table (zero cross-thread atomics,
//!   0 bytes allocated when `!config.w6.a4_nogood`!).
//! - Exact sorted `syn_checks: [u16; 9]` verification (ZERO hash-only hits per `Cond A4-4`!).
//! - Exact `dual_sig: u64` coset-class match (`1 <= k <= 64` via `code.dual_col_u64`) so
//!   `S_cur ^ S_store in row(H_Z)` is 100% guaranteed (zero trivial/nontrivial coset confusion!).
//! - Complete `req_forb: [u16; 4]` = ALL of `F_store \ F_root` (`extra_forb <= 4`, `Cond A4-5`)
//!   with monotone `F_store ⊆ F_cur` check, strictly gated to coset-free (`wt + budget < min_stab_slack`),
//!   symmetry-free (`!a8_active_for_root && !use_a1b_sector`), parity-invariant subtrees (`Cond A4-1..2`).

use std::cell::RefCell;

use crate::csr::CsrCode;
use crate::state::SearchState;

const TABLE_SIZE: usize = 4096;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const A4_MIN_B: usize = 4;
const A4_MAX_B: usize = 16;
const A4_MAX_SW: usize = 9;
const A4_MAX_REQ: usize = 4;

#[derive(Clone, Copy)]
struct A4Entry {
    dual_sig: u64,
    epoch: u32,
    budget: u8,
    sw: u8,
    req_len: u8,
    syn_checks: [u16; A4_MAX_SW],
    req_forb: [u16; A4_MAX_REQ],
}

impl Default for A4Entry {
    fn default() -> Self {
        Self {
            dual_sig: 0,
            epoch: 0,
            budget: 0,
            sw: 0,
            req_len: 0,
            syn_checks: [0; A4_MAX_SW],
            req_forb: [0; A4_MAX_REQ],
        }
    }
}

struct A4Cache {
    slots: Vec<A4Entry>,
    epoch: u32,
    root_forb_len: usize,
    root_eligible: bool,
}

impl A4Cache {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            epoch: 1,
            root_forb_len: 0,
            root_eligible: false,
        }
    }

    #[inline]
    fn ensure_alloc(&mut self) {
        if self.slots.is_empty() {
            self.slots = vec![A4Entry::default(); TABLE_SIZE];
        }
    }
}

thread_local! {
    static A4_CACHE: RefCell<A4Cache> = RefCell::new(A4Cache::new());
}

#[inline(always)]
fn compute_dual_sig64(code: &CsrCode, state: &SearchState) -> u64 {
    let mut sig = 0u64;
    for &q_u32 in &state.selected_list {
        sig ^= unsafe { *code.dual_col_u64.get_unchecked(q_u32 as usize) };
    }
    sig
}

#[inline(always)]
fn extract_sorted_syn(
    code: &CsrCode,
    state: &SearchState,
    out: &mut [u16; A4_MAX_SW],
) -> usize {
    let mut len = 0usize;
    if code.m_words <= 64 {
        let mut ne = state.syn_nonempty;
        while ne != 0 {
            let wi = ne.trailing_zeros() as usize;
            ne &= ne - 1;
            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                if len >= A4_MAX_SW {
                    return usize::MAX;
                }
                out[len] = (base + (bits.trailing_zeros() as usize)) as u16;
                len += 1;
                bits &= bits - 1;
            }
        }
    } else {
        for wi in 0..code.m_words {
            let mut bits = unsafe { *state.syndrome.get_unchecked(wi) };
            let base = wi << 6;
            while bits != 0 {
                if len >= A4_MAX_SW {
                    return usize::MAX;
                }
                out[len] = (base + (bits.trailing_zeros() as usize)) as u16;
                len += 1;
                bits &= bits - 1;
            }
        }
    }
    len
}

#[inline(always)]
fn hash_slot(syn_hash: u64, dual_sig: u64, epoch: u32) -> usize {
    let mut h = syn_hash ^ dual_sig.rotate_left(17) ^ ((epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    (h as usize) & TABLE_MASK
}

/// Reset thread-local `A4-CDCL` epoch at root start (O(1) invalidation, zero memset!).
#[inline(always)]
pub fn on_root_start(
    code: &CsrCode,
    state: &SearchState,
    a8_active_for_root: bool,
    use_a1b_sector: bool,
    s6_parity_safe: bool,
) {
    let eligible = !code.dual_col_u64.is_empty()
        && code.n <= u16::MAX as usize
        && code.m <= u16::MAX as usize
        && !a8_active_for_root
        && !use_a1b_sector
        && s6_parity_safe;

    A4_CACHE.with(|cell| {
        let mut c = cell.borrow_mut();
        c.epoch = c.epoch.wrapping_add(1);
        if c.epoch == 0 {
            c.epoch = 1;
            for slot in &mut c.slots {
                slot.epoch = 0;
            }
        }
        c.root_forb_len = state.block_trail.len();
        c.root_eligible = eligible;
    });
}

/// Cold-outlined `A4-CDCL` lookup (`Cond A4-1..5`): returns `true` iff current node is
/// mathematically guaranteed to have NO valid completion of weight `<= budget`.
#[cold]
#[inline(never)]
pub fn lookup(code: &CsrCode, state: &SearchState, wt: usize, budget: usize) -> bool {
    let sw = state.sw as usize;
    if budget < A4_MIN_B || budget > A4_MAX_B || sw == 0 || sw > A4_MAX_SW {
        return false;
    }
    if wt + budget >= code.min_stab_slack {
        return false;
    }

    A4_CACHE.with(|cell| {
        let c = cell.borrow();
        if !c.root_eligible || c.slots.is_empty() {
            return false;
        }
        let dual_sig = compute_dual_sig64(code, state);
        let idx = hash_slot(state.syn_hash, dual_sig, c.epoch);
        let ent = unsafe { c.slots.get_unchecked(idx) };
        if ent.epoch != c.epoch
            || (ent.sw as usize) != sw
            || (ent.budget as usize) < budget
            || ent.dual_sig != dual_sig
        {
            return false;
        }

        // Exact sorted syndrome comparison (`Cond A4-4`: ZERO hash-only hits!).
        let mut syn_cur = [0u16; A4_MAX_SW];
        let slen = extract_sorted_syn(code, state, &mut syn_cur);
        if slen != sw || syn_cur[..sw] != ent.syn_checks[..sw] {
            return false;
        }

        // Monotone `F_store ⊆ F_cur` check (`Cond A4-5`): every `q in req_forb` must be forbidden!
        for i in 0..(ent.req_len as usize) {
            if !state.is_forbidden(ent.req_forb[i] as usize) {
                return false;
            }
        }
        true
    })
}

/// Cold-outlined `A4-CDCL` insert on clean frame exhaustion (`Cond A4-1..5`).
#[cold]
#[inline(never)]
pub fn insert(code: &CsrCode, state: &SearchState, wt: usize, budget: usize) {
    let sw = state.sw as usize;
    if budget < A4_MIN_B || budget > A4_MAX_B || sw == 0 || sw > A4_MAX_SW {
        return;
    }
    // Strictly require coset-free subtree (`wt + budget < min_stab_slack`) so no stabilizer
    // saturation/coset prune could have depended on `S`!
    if wt + budget >= code.min_stab_slack {
        return;
    }

    A4_CACHE.with(|cell| {
        let mut c = cell.borrow_mut();
        if !c.root_eligible {
            return;
        }
        let trail_len = state.block_trail.len();
        if trail_len < c.root_forb_len {
            return;
        }
        let extra = trail_len - c.root_forb_len;
        if extra > A4_MAX_REQ {
            return;
        }

        let mut syn_cur = [0u16; A4_MAX_SW];
        let slen = extract_sorted_syn(code, state, &mut syn_cur);
        if slen != sw {
            return;
        }

        c.ensure_alloc();
        let dual_sig = compute_dual_sig64(code, state);
        let idx = hash_slot(state.syn_hash, dual_sig, c.epoch);
        let mut req_forb = [0u16; A4_MAX_REQ];
        for i in 0..extra {
            req_forb[i] = state.block_trail[c.root_forb_len + i] as u16;
        }
        c.slots[idx] = A4Entry {
            dual_sig,
            epoch: c.epoch,
            budget: budget as u8,
            sw: sw as u8,
            req_len: extra as u8,
            syn_checks: syn_cur,
            req_forb,
        };
    });
}
