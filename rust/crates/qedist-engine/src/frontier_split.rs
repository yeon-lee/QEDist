//! Wave 35 Accelerator #1: Adaptive 2-Level OSG Re-Sharding (`FrontierCheckpointV2`, `QDFRNT02`).
//!
//! Zero external crate dependencies (portable static musl):
//! - Atomic write via unique `create_new` temp file + `sync_all` + `rename` + parent dir sync.
//! - Full SHA-256 envelope digest over header (`0..160`) + payload (`RunBinding`, `CompletedStats`,
//!   and canonical remaining `Vec<WorkTask>`).
//! - Deterministic 16-way (or arbitrary `M`-way) child shard slicing (`idx % M == s`) on resume,
//!   guaranteeing `parent_done ⊎ child_0 ⊎ ... ⊎ child_{M-1} == original parent domain`!

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::checkpoint::encode_csr_matrices;
use crate::csr::CsrCode;
use crate::parallel::WorkTask;
use crate::state::{BranchOption, CleanStripSector, FractionalMode, SolverConfig, SolverStats};

pub const FRONTIER_V2_MAGIC: [u8; 8] = *b"QDFRNT02";
pub const FRONTIER_V2_VERSION: u16 = 3;
pub const FRONTIER_V2_HEADER_BYTES: usize = 192;
pub const MAX_FRONTIER_V2_TASKS: usize = 4_000_000;
pub const MAX_SHARD_CHAIN_DEPTH: usize = 64;

/// Wave 10 `CleanStrip-Dual v2` sector-bound checkpoint envelope magic (`turnkey_w10_midtree_2x10x.md` §4).
pub const CLEANSTRIP_CKPT_MAGIC: [u8; 8] = *b"QDCSTR02";
pub const CLEANSTRIP_CKPT_VERSION: u16 = 2;
/// `completed_mask` bit 0: `SubproblemV` completed cleanly.
pub const CLEANSTRIP_DONE_V: u8 = 1 << 0;
/// `completed_mask` bit 1: `SubproblemHThin` completed cleanly.
pub const CLEANSTRIP_DONE_HTHIN: u8 = 1 << 1;
const MAX_CLEANSTRIP_IDENTITY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CLEANSTRIP_PAYLOAD_BYTES: usize = 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierRunBinding {
    pub csr_sha256: [u8; 32],
    pub profile_sha256: [u8; 32],
    pub cutoff: u32,
    pub effective_w: u32,
    pub sector_tag: u32,
    pub task_index: u32,
    /// Full ordered ancestor shard slice chain `(si, st)` applied from root to this checkpoint
    /// (e.g. `[(0, 2)]` for parent `0/2`, `[(0, 2), (3, 16)]` for child `3/16` of `0/2`).
    pub shard_chain: Vec<(u32, u32)>,
    pub parent_shard_index: u32,
    pub parent_shard_total: u32,
}

impl FrontierRunBinding {
    pub fn from_run(
        code: &CsrCode,
        sector_key: &str,
        protocol_token: &str,
        cutoff: usize,
        effective_w: usize,
        plan_sha256: [u8; 32],
        shard_chain_usize: &[(usize, usize)],
    ) -> Result<Self, String> {
        let cutoff_u32 = u32::try_from(cutoff)
            .map_err(|_| format!("cutoff {cutoff} exceeds u32 frontier limit"))?;
        let eff_u32 = u32::try_from(effective_w)
            .map_err(|_| format!("effective_w {effective_w} exceeds u32 frontier limit"))?;
        if shard_chain_usize.len() > MAX_SHARD_CHAIN_DEPTH {
            return Err(format!(
                "shard_chain depth {} exceeds maximum {}",
                shard_chain_usize.len(),
                MAX_SHARD_CHAIN_DEPTH
            ));
        }
        let mut shard_chain = Vec::with_capacity(shard_chain_usize.len());
        for &(si, st) in shard_chain_usize {
            let si_u = u32::try_from(si)
                .map_err(|_| format!("shard_index {si} exceeds u32 frontier limit"))?;
            let st_u = u32::try_from(st)
                .map_err(|_| format!("shard_total {st} exceeds u32 frontier limit"))?;
            if st_u == 0 || si_u >= st_u {
                return Err(format!("invalid shard coordinate {si}/{st}"));
            }
            shard_chain.push((si_u, st_u));
        }
        let csr_bytes = encode_csr_matrices(code);
        let csr_sha256 = sha256_bytes(&csr_bytes);
        let mut prof = Vec::with_capacity(96 + sector_key.len() + protocol_token.len());
        prof.extend_from_slice(b"QEDIST-PROF-V2:");
        prof.extend_from_slice(&plan_sha256);
        prof.extend_from_slice(sector_key.as_bytes());
        prof.push(0);
        prof.extend_from_slice(protocol_token.as_bytes());
        prof.push(0);
        prof.extend_from_slice(&(cutoff as u64).to_le_bytes());
        prof.extend_from_slice(&(effective_w as u64).to_le_bytes());
        let profile_sha256 = sha256_bytes(&prof);
        let sector_tag = if sector_key.to_ascii_lowercase().contains('x') {
            1
        } else {
            2
        };
        let task_index = if let Some((idx_str, _)) = sector_key.split_once(':') {
            idx_str.parse::<u32>().map_err(|_| {
                format!("invalid task_index prefix in sector_key '{sector_key}'")
            })?
        } else {
            0
        };
        let (pi, pm) = shard_chain.last().copied().unwrap_or((0, 1));
        Ok(Self {
            csr_sha256,
            profile_sha256,
            cutoff: cutoff_u32,
            effective_w: eff_u32,
            sector_tag,
            task_index,
            shard_chain,
            parent_shard_index: pi,
            parent_shard_total: pm,
        })
    }

    pub fn verify_compatible(&self, expected: &Self) -> Result<(), String> {
        if self.csr_sha256 != expected.csr_sha256 {
            return Err("frontier checkpoint CSR matrix fingerprint mismatch".into());
        }
        if self.profile_sha256 != expected.profile_sha256 {
            return Err("frontier checkpoint search profile/plan/protocol/sector mismatch".into());
        }
        if self.cutoff != expected.cutoff || self.effective_w != expected.effective_w {
            return Err(format!(
                "frontier checkpoint cutoff mismatch: file W={}/eff={} vs expected W={}/eff={}",
                self.cutoff, self.effective_w, expected.cutoff, expected.effective_w
            ));
        }
        if self.task_index != expected.task_index {
            return Err(format!(
                "frontier checkpoint task_index mismatch: file={} expected={}",
                self.task_index, expected.task_index
            ));
        }
        Ok(())
    }
}

/// Hash the ordered sequence of subtasks (`0..tasks.len()`) so skipping `0..task_index` on
/// resume is cryptographically committed to the exact ordered subtask plan (`#61` HIGH #4).
pub fn compute_plan_sha256(entries: &[(usize, &str, usize, usize, usize, usize, [u8; 32])]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"QEDIST-PLAN-V2:");
    h.update(&(entries.len() as u64).to_le_bytes());
    for &(idx, label, n, m, g, anchor, fp) in entries {
        h.update(&(idx as u64).to_le_bytes());
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        h.update(&(m as u64).to_le_bytes());
        h.update(&(g as u64).to_le_bytes());
        h.update(&(anchor as u64).to_le_bytes());
        h.update(&fp);
    }
    h.finalize()
}

/// Apply an ordered chain of deterministic round-robin shard slices sequentially (`#61` CRITICAL #1).
pub fn slice_shard_chain(mut tasks: Vec<WorkTask>, chain: &[(usize, usize)]) -> Vec<WorkTask> {
    for &(si, st) in chain {
        tasks = slice_child_shard(tasks, si, st);
    }
    tasks
}

#[derive(Clone, Debug)]
pub struct FrontierCheckpointV2 {
    pub binding: FrontierRunBinding,
    pub parent_nodes_done: u64,
    pub completed_stats: SolverStats,
    pub remaining_tasks: Vec<WorkTask>,
    pub artifact_sha256_hex: String,
}

/// Deterministically sort remaining tasks heaviest/shallowest-first (`wt` ascending, remaining
/// budget descending, then canonical tie-breakers) so snake-stride child partitioning (`#207`/`#208`)
/// balances shallow heavy subtrees evenly across all child shards while remaining order-independent.
pub fn canonicalize_tasks(tasks: &mut [WorkTask]) {
    let rem_b = |t: &WorkTask| -> usize {
        t.frame_budget
            .unwrap_or_else(|| t.root_effective_w.saturating_sub(t.selected.len()))
    };
    tasks.sort_by(|a, b| {
        a.selected
            .len()
            .cmp(&b.selected.len())
            .then_with(|| rem_b(b).cmp(&rem_b(a)))
            .then_with(|| a.selected.cmp(&b.selected))
            .then_with(|| a.blocked.cmp(&b.blocked))
            .then_with(|| a.root_effective_w.cmp(&b.root_effective_w))
            .then_with(|| a.frame_budget.cmp(&b.frame_budget))
            .then_with(|| a.escalation_tier.cmp(&b.escalation_tier))
            .then_with(|| {
                let cmp_opt = |x: &BranchOption, y: &BranchOption| {
                    x.site
                        .cmp(&y.site)
                        .then_with(|| x.score.cmp(&y.score))
                        .then_with(|| x.impossible.cmp(&y.impossible))
                };
                match (&a.pending_options, &b.pending_options) {
                    (None, None) => std::cmp::Ordering::Equal,
                    (None, Some(_)) => std::cmp::Ordering::Less,
                    (Some(_), None) => std::cmp::Ordering::Greater,
                    (Some(ao), Some(bo)) => {
                        for (x, y) in ao.iter().zip(bo.iter()) {
                            let c = cmp_opt(x, y);
                            if c != std::cmp::Ordering::Equal {
                                return c;
                            }
                        }
                        ao.len().cmp(&bo.len())
                    }
                }
            })
    });
}

/// Deterministic snake (boustrophedon) modulo-stride slice for child shard `s / m` (`0 <= s < m`).
/// Paired with shallowest-first `canonicalize_tasks` (`#207`/`#208`), band `2k` assigns `0..m-1`
/// and band `2k+1` assigns `m-1..0`, flattening monotonic L1 re-sharding skew while guaranteeing
/// an exact 100% disjoint union cover across all `m` shards and arbitrary `slice_shard_chain` depths.
pub fn slice_child_shard(tasks: Vec<WorkTask>, shard_index: usize, shard_total: usize) -> Vec<WorkTask> {
    if shard_total <= 1 {
        return tasks;
    }
    tasks
        .into_iter()
        .enumerate()
        .filter_map(|(idx, t)| {
            let band = idx / shard_total;
            let pos = idx % shard_total;
            let owner = if (band & 1) == 0 {
                pos
            } else {
                shard_total - 1 - pos
            };
            (owner == shard_index).then_some(t)
        })
        .collect()
}

/// Purely algebraic, zero-`prepare_node` exact splitter for drained `pending_options` tasks.
/// Splits `WorkTask`s with `pending_options.len() >= 2` in half (adding `opts[..mid]` to the
/// right half's `blocked`, matching `try_split_for_steal`) until `tasks.len() >= target_min`
/// or no task has `>= 2` pending options left.
pub fn split_pending_options_to_target(tasks: &mut Vec<WorkTask>, target_min: usize) {
    while tasks.len() < target_min {
        let mut did_split = false;
        let prev = std::mem::take(tasks);
        let mut next = Vec::with_capacity(prev.len() * 2);
        for mut t in prev {
            let can_split = t.pending_options.as_ref().is_some_and(|o| o.len() >= 2);
            if can_split && next.len() < target_min {
                let mut opts = t.pending_options.take().unwrap();
                let mid = opts.len() / 2;
                let right_opts = opts.split_off(mid);
                let mut right_blocked = Vec::with_capacity(t.blocked.len() + opts.len());
                right_blocked.extend_from_slice(&t.blocked);
                for o in &opts {
                    right_blocked.push(o.site);
                }
                let right = WorkTask {
                    selected: t.selected.clone(),
                    blocked: right_blocked,
                    pending_options: Some(right_opts),
                    sibling_scan_start: t.sibling_scan_start,
                    root_effective_w: t.root_effective_w,
                    frame_budget: t.frame_budget,
                    frontier_id: t.frontier_id,
                    lp_price_ckpt: None,
                    escalation_tier: t.escalation_tier,
                };
                t.pending_options = Some(opts);
                next.push(t);
                next.push(right);
                did_split = true;
            } else {
                next.push(t);
            }
        }
        *tasks = next;
        if !did_split {
            break;
        }
    }
}

fn encode_tasks_v2(shard_chain: &[(u32, u32)], tasks: &[WorkTask]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + shard_chain.len() * 8 + tasks.len() * 96);
    out.extend_from_slice(&(shard_chain.len() as u32).to_le_bytes());
    for &(si, st) in shard_chain {
        out.extend_from_slice(&si.to_le_bytes());
        out.extend_from_slice(&st.to_le_bytes());
    }
    out.extend_from_slice(&(tasks.len() as u64).to_le_bytes());
    for t in tasks {
        out.extend_from_slice(&(t.root_effective_w as u64).to_le_bytes());
        match t.frame_budget {
            Some(fb) => {
                out.push(1);
                out.extend_from_slice(&(fb as u64).to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(t.escalation_tier);
        out.extend_from_slice(&(t.selected.len() as u32).to_le_bytes());
        for &s in &t.selected {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&(t.blocked.len() as u32).to_le_bytes());
        for &b in &t.blocked {
            out.extend_from_slice(&b.to_le_bytes());
        }
        match &t.pending_options {
            Some(opts) => {
                out.push(1);
                out.extend_from_slice(&(opts.len() as u32).to_le_bytes());
                for o in opts {
                    out.extend_from_slice(&o.site.to_le_bytes());
                    out.extend_from_slice(&o.score.to_le_bytes());
                    out.push(u8::from(o.impossible));
                }
            }
            None => out.push(0),
        }
    }
    out
}

fn decode_tasks_v2(data: &[u8]) -> Result<(Vec<(u32, u32)>, Vec<WorkTask>), String> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = pos
            .checked_add(n)
            .ok_or_else(|| "frontier checkpoint offset overflow".to_string())?;
        if end > data.len() {
            return Err("frontier checkpoint truncated inside task stream".into());
        }
        let s = &data[*pos..end];
        *pos = end;
        Ok(s)
    };
    let chain_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
    if chain_len > MAX_SHARD_CHAIN_DEPTH {
        return Err(format!(
            "frontier checkpoint shard_chain depth {chain_len} exceeds {MAX_SHARD_CHAIN_DEPTH}"
        ));
    }
    let mut shard_chain = Vec::with_capacity(chain_len);
    for _ in 0..chain_len {
        let si = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        let st = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        if st == 0 || si >= st {
            return Err(format!("invalid shard_chain entry {si}/{st}"));
        }
        shard_chain.push((si, st));
    }
    let count = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap()) as usize;
    if count > MAX_FRONTIER_V2_TASKS {
        return Err(format!("frontier checkpoint task count {count} exceeds limit"));
    }
    let mut tasks = Vec::with_capacity(count.min(65536));
    for _ in 0..count {
        let root_effective_w = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap()) as usize;
        let has_fb = take(&mut pos, 1)?[0];
        let frame_budget = match has_fb {
            0 => None,
            1 => Some(u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap()) as usize),
            _ => return Err(format!("invalid frame_budget tag {has_fb}")),
        };
        let escalation_tier = take(&mut pos, 1)?[0];
        let sel_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut selected = Vec::with_capacity(sel_len.min(4096));
        for _ in 0..sel_len {
            selected.push(u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()));
        }
        let blk_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut blocked = Vec::with_capacity(blk_len.min(65536));
        for _ in 0..blk_len {
            blocked.push(u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()));
        }
        let has_opts = take(&mut pos, 1)?[0];
        let pending_options = match has_opts {
            0 => None,
            1 => {
                let olen = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
                let mut opts = Vec::with_capacity(olen.min(4096));
                for _ in 0..olen {
                    let site = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
                    let score = i16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
                    let impossible = take(&mut pos, 1)?[0] != 0;
                    opts.push(BranchOption {
                        site,
                        score,
                        impossible,
                    });
                }
                Some(opts)
            }
            _ => return Err(format!("invalid pending_options tag {has_opts}")),
        };
        tasks.push(WorkTask {
            selected,
            blocked,
            pending_options,
            sibling_scan_start: 0,
            root_effective_w,
            frame_budget,
            frontier_id: u32::MAX,
            lp_price_ckpt: None,
            escalation_tier,
        });
    }
    if pos != data.len() {
        return Err(format!(
            "frontier checkpoint has {} trailing bytes",
            data.len() - pos
        ));
    }
    Ok((shard_chain, tasks))
}

/// Atomically serialize, digest, and publish `FrontierCheckpointV2` to `path`.
/// Returns the lowercase 64-char SHA-256 hex digest of the published artifact.
pub fn write_frontier_checkpoint_v2(
    path: &Path,
    binding: &FrontierRunBinding,
    parent_nodes_done: u64,
    completed_stats: &SolverStats,
    remaining_tasks: &[WorkTask],
) -> Result<String, String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if binding.shard_chain.len() > MAX_SHARD_CHAIN_DEPTH {
        return Err(format!(
            "frontier checkpoint shard_chain depth {} exceeds maximum {}",
            binding.shard_chain.len(),
            MAX_SHARD_CHAIN_DEPTH
        ));
    }
    if remaining_tasks.len() > MAX_FRONTIER_V2_TASKS {
        return Err(format!(
            "frontier checkpoint task count {} exceeds maximum {}",
            remaining_tasks.len(),
            MAX_FRONTIER_V2_TASKS
        ));
    }
    let stats_bytes = serde_json::to_vec(completed_stats)
        .map_err(|e| format!("failed to serialize completed_stats: {e}"))?;
    let task_bytes = encode_tasks_v2(&binding.shard_chain, remaining_tasks);

    let mut hdr = [0u8; FRONTIER_V2_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&FRONTIER_V2_MAGIC);
    hdr[8..10].copy_from_slice(&FRONTIER_V2_VERSION.to_le_bytes());
    hdr[10..12].copy_from_slice(&(FRONTIER_V2_HEADER_BYTES as u16).to_le_bytes());
    hdr[12..16].copy_from_slice(&binding.task_index.to_le_bytes());
    hdr[16..48].copy_from_slice(&binding.csr_sha256);
    hdr[48..80].copy_from_slice(&binding.profile_sha256);
    // 80..112 parent_work_id = sha256(csr || profile || full shard_chain)
    let mut pwid_in = Vec::with_capacity(72 + binding.shard_chain.len() * 8);
    pwid_in.extend_from_slice(&binding.csr_sha256);
    pwid_in.extend_from_slice(&binding.profile_sha256);
    pwid_in.extend_from_slice(&(binding.shard_chain.len() as u32).to_le_bytes());
    for &(si, st) in &binding.shard_chain {
        pwid_in.extend_from_slice(&si.to_le_bytes());
        pwid_in.extend_from_slice(&st.to_le_bytes());
    }
    hdr[80..112].copy_from_slice(&sha256_bytes(&pwid_in));

    hdr[112..116].copy_from_slice(&binding.cutoff.to_le_bytes());
    hdr[116..120].copy_from_slice(&binding.effective_w.to_le_bytes());
    hdr[120..124].copy_from_slice(&binding.parent_shard_index.to_le_bytes());
    hdr[124..128].copy_from_slice(&binding.parent_shard_total.to_le_bytes());

    hdr[128..136].copy_from_slice(&parent_nodes_done.to_le_bytes());
    hdr[136..144].copy_from_slice(&(remaining_tasks.len() as u64).to_le_bytes());
    hdr[144..152].copy_from_slice(&(stats_bytes.len() as u64).to_le_bytes());
    hdr[152..160].copy_from_slice(&(task_bytes.len() as u64).to_le_bytes());

    let mut hasher = Sha256::new();
    hasher.update(&hdr[0..160]);
    hasher.update(&stats_bytes);
    hasher.update(&task_bytes);
    let digest = hasher.finalize();
    hdr[160..192].copy_from_slice(&digest);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("frtmp.{}.{}", std::process::id(), seq));
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("failed to create '{}': {e}", tmp.display()))?;
        f.write_all(&hdr)
            .and_then(|_| f.write_all(&stats_bytes))
            .and_then(|_| f.write_all(&task_bytes))
            .and_then(|_| f.sync_all())
            .map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("failed to write '{}': {e}", tmp.display())
            })?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp.display(),
            path.display()
        )
    })?;
    let dir_path = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(dir_path)
        .and_then(|dir| dir.sync_all())
        .map_err(|e| format!("failed to sync directory '{}': {e}", dir_path.display()))?;
    Ok(hex_bytes(&digest))
}

/// Parse and cryptographically verify raw `QDFRNT02` bytes in memory (shared by direct
/// `load_frontier_checkpoint_v2_verified` and `QDCSTR02` sector bundles).
pub fn parse_frontier_checkpoint_v2_verified(
    all: &[u8],
    label: &str,
) -> Result<FrontierCheckpointV2, String> {
    if all.len() < FRONTIER_V2_HEADER_BYTES {
        return Err(format!(
            "frontier checkpoint '{label}' truncated ({} < {} bytes)",
            all.len(),
            FRONTIER_V2_HEADER_BYTES
        ));
    }
    if all[0..8] != FRONTIER_V2_MAGIC {
        return Err("invalid frontier checkpoint magic (expected QDFRNT02)".into());
    }
    let ver = u16::from_le_bytes(all[8..10].try_into().unwrap());
    let hbytes = u16::from_le_bytes(all[10..12].try_into().unwrap()) as usize;
    let task_index = u32::from_le_bytes(all[12..16].try_into().unwrap());
    if ver != FRONTIER_V2_VERSION || hbytes != FRONTIER_V2_HEADER_BYTES {
        return Err(format!(
            "unsupported frontier checkpoint version={ver} header_bytes={hbytes}"
        ));
    }
    let mut csr_sha256 = [0u8; 32];
    csr_sha256.copy_from_slice(&all[16..48]);
    let mut profile_sha256 = [0u8; 32];
    profile_sha256.copy_from_slice(&all[48..80]);
    let cutoff = u32::from_le_bytes(all[112..116].try_into().unwrap());
    let effective_w = u32::from_le_bytes(all[116..120].try_into().unwrap());
    let parent_shard_index = u32::from_le_bytes(all[120..124].try_into().unwrap());
    let parent_shard_total = u32::from_le_bytes(all[124..128].try_into().unwrap());
    if parent_shard_total == 0 || parent_shard_index >= parent_shard_total {
        return Err(format!(
            "invalid parent shard metadata {parent_shard_index}/{parent_shard_total} in '{label}'"
        ));
    }
    let parent_nodes_done = u64::from_le_bytes(all[128..136].try_into().unwrap());
    let expected_task_count = u64::from_le_bytes(all[136..144].try_into().unwrap()) as usize;
    let stats_len = u64::from_le_bytes(all[144..152].try_into().unwrap()) as usize;
    let tasks_len = u64::from_le_bytes(all[152..160].try_into().unwrap()) as usize;

    let expected_total = FRONTIER_V2_HEADER_BYTES
        .checked_add(stats_len)
        .and_then(|x| x.checked_add(tasks_len))
        .ok_or_else(|| "frontier checkpoint length overflow".to_string())?;
    if all.len() != expected_total {
        return Err(format!(
            "frontier checkpoint size mismatch: file={} expected={}",
            all.len(),
            expected_total
        ));
    }
    let stats_slice = &all[FRONTIER_V2_HEADER_BYTES..FRONTIER_V2_HEADER_BYTES + stats_len];
    let tasks_slice = &all[FRONTIER_V2_HEADER_BYTES + stats_len..];

    let mut hasher = Sha256::new();
    hasher.update(&all[0..160]);
    hasher.update(stats_slice);
    hasher.update(tasks_slice);
    let computed = hasher.finalize();
    if computed[..] != all[160..192] {
        return Err("frontier checkpoint SHA-256 digest verification failed".into());
    }

    let completed_stats: SolverStats = serde_json::from_slice(stats_slice)
        .map_err(|e| format!("invalid completed_stats JSON in frontier checkpoint: {e}"))?;
    let (shard_chain, remaining_tasks) = decode_tasks_v2(tasks_slice)?;
    if remaining_tasks.len() != expected_task_count {
        return Err(format!(
            "frontier checkpoint task count mismatch: header={} decoded={}",
            expected_task_count,
            remaining_tasks.len()
        ));
    }
    let (last_si, last_st) = shard_chain.last().copied().unwrap_or((0, 1));
    if last_si != parent_shard_index || last_st != parent_shard_total {
        return Err("frontier checkpoint shard_chain tail disagrees with header".into());
    }
    let binding = FrontierRunBinding {
        csr_sha256,
        profile_sha256,
        cutoff,
        effective_w,
        sector_tag: 0,
        task_index,
        shard_chain,
        parent_shard_index,
        parent_shard_total,
    };
    Ok(FrontierCheckpointV2 {
        binding,
        parent_nodes_done,
        completed_stats,
        remaining_tasks,
        artifact_sha256_hex: hex_bytes(&computed),
    })
}

/// Validate restored frontier tasks against the bound sector's site count `n`
/// before worker dispatch or expansion. Prevents out-of-range site coordinates
/// from reaching unchecked solver indexing.
pub fn validate_frontier_tasks(tasks: &[WorkTask], n: usize) -> Result<(), String> {
    for (ti, task) in tasks.iter().enumerate() {
        for (si, &s) in task.selected.iter().enumerate() {
            if (s as usize) >= n {
                return Err(format!(
                    "frontier task {ti}: selected site {s} out of range (n={n})"
                ));
            }
            if task.selected[..si].contains(&s) {
                return Err(format!(
                    "frontier task {ti}: duplicate selected site {s}"
                ));
            }
        }
        for &b in &task.blocked {
            if (b as usize) >= n {
                return Err(format!(
                    "frontier task {ti}: blocked site {b} out of range (n={n})"
                ));
            }
        }
        if task.sibling_scan_start > task.blocked.len() {
            return Err(format!(
                "frontier task {ti}: sibling_scan_start {} exceeds blocked trail len {}",
                task.sibling_scan_start,
                task.blocked.len()
            ));
        }
        if let Some(ref opts) = task.pending_options {
            for opt in opts {
                if (opt.site as usize) >= n {
                    return Err(format!(
                        "frontier task {ti}: pending option site {} out of range (n={n})",
                        opt.site
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Load and cryptographically verify `FrontierCheckpointV2` ONCE from disk (`#61` HIGH #3
/// TOCTOU fix: caller routes on `binding.task_index`/`binding.shard_chain` and passes the exact
/// in-memory `Arc<FrontierCheckpointV2>` into `SolverConfig::resume_frontier_loaded`).
pub fn load_frontier_checkpoint_v2_verified(path: &Path) -> Result<FrontierCheckpointV2, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open frontier checkpoint '{}': {e}", path.display()))?;
    let mut all = Vec::new();
    f.read_to_end(&mut all)
        .map_err(|e| format!("failed to read frontier checkpoint '{}': {e}", path.display()))?;
    parse_frontier_checkpoint_v2_verified(&all, &path.display().to_string())
}

/// Canonical SHA-256 over the exact `CsrCode` matrices & coordinate layout (`encode_csr_matrices`).
pub fn csr_matrices_sha256(code: &CsrCode) -> [u8; 32] {
    sha256_bytes(&encode_csr_matrices(code))
}

/// Canonical SHA-256 over solver options that affect frontier generation or interpretation.
pub fn compute_solver_options_sha256(cfg: &SolverConfig) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"QDCSTR-OPTS-V1:");
    h.update(&[
        u8::from(cfg.use_coset_pruning),
        u8::from(cfg.use_parity_cutoff),
        u8::from(cfg.proposed_additions),
        cfg.tier.resolved_tier.as_u8(),
    ]);
    match cfg.fractional_mode {
        FractionalMode::Off => h.update(&[0u8, 0, 0]),
        FractionalMode::Uniform => h.update(&[1u8, 0, 0]),
        FractionalMode::Denom(d) => {
            h.update(&[2u8]);
            h.update(&d.to_le_bytes());
        }
    }
    h.update(&(cfg.repair_depth as u64).to_le_bytes());
    h.update(&(cfg.even_repair_cap as u64).to_le_bytes());
    h.finalize()
}

/// Peek the first 8 magic bytes of a frontier checkpoint file (`QDFRNT02` vs `QDCSTR02`).
pub fn peek_checkpoint_magic(path: &Path) -> Result<[u8; 8], String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open checkpoint '{}': {e}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)
        .map_err(|e| format!("failed to read checkpoint magic from '{}': {e}", path.display()))?;
    Ok(magic)
}

/// Create a unique same-directory staging path for writing an inner `QDFRNT02` snapshot
/// prior to atomic `QDCSTR02` bundle publication (`turnkey_w9_cleanstrip_dual.md` §6).
pub fn create_staging_ckpt_path(target: &Path, sector: CleanStripSector) -> PathBuf {
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("frontier");
    parent.join(format!(
        ".{stem}.qdcstr_stage_{}_{pid}_{seq}.tmp",
        sector.as_str()
    ))
}

/// Canonical authenticated identity bound into a `QDCSTR02` CleanStrip sector checkpoint bundle.
#[derive(Clone, Debug)]
pub struct CleanStripCkptIdentity {
    pub format_version: u16,
    /// `1 = SubproblemV`, `2 = SubproblemH`, `3 = SubproblemHThin`, `4 = SubproblemHRem`.
    pub resolved_sector: u8,
    /// True iff the certified catalog admits 3-way `V -> HThin -> HRem` dispatch.
    pub has_thin_split: bool,
    pub task_index: u32,
    pub css_side: u8,
    pub anchor_site: u32,
    pub cutoff: u32,
    pub shard_chain: Vec<(u32, u32)>,
    pub parent_shard_index: u32,
    pub parent_shard_total: u32,
    pub plan_sha256: [u8; 32],
    pub csr_sha256: [u8; 32],
    pub catalog_digest: [u8; 32],
    pub options_sha256: [u8; 32],
    pub protocol_token: String,
    /// Bitmask of completed earlier child sectors (`CLEANSTRIP_DONE_V = 0b01`, `CLEANSTRIP_DONE_HTHIN = 0b10`).
    pub completed_mask: u8,
    /// Persisted stats of completed earlier child sectors under the same validated identity (never double-counted on resume).
    pub completed_stats: Option<SolverStats>,
}

impl CleanStripCkptIdentity {
    fn validate_invariants(&self) -> Result<(), String> {
        if self.format_version != CLEANSTRIP_CKPT_VERSION {
            return Err(format!(
                "unsupported QDCSTR02 format_version={}",
                self.format_version
            ));
        }
        if !(1..=4).contains(&self.resolved_sector) {
            return Err(format!(
                "invalid QDCSTR02 resolved_sector={} (expected 1=V, 2=H, 3=HThin, 4=HRem)",
                self.resolved_sector
            ));
        }
        if self.css_side > 1 {
            return Err(format!("invalid QDCSTR02 css_side={}", self.css_side));
        }
        if self.parent_shard_total == 0 || self.parent_shard_index >= self.parent_shard_total {
            return Err(format!(
                "invalid QDCSTR02 parent shard {}/{}",
                self.parent_shard_index, self.parent_shard_total
            ));
        }
        if self.shard_chain.len() > MAX_SHARD_CHAIN_DEPTH {
            return Err(format!(
                "QDCSTR02 shard_chain depth {} exceeds max {}",
                self.shard_chain.len(),
                MAX_SHARD_CHAIN_DEPTH
            ));
        }
        let valid_bits = CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN;
        if (self.completed_mask & !valid_bits) != 0 {
            return Err(format!(
                "invalid QDCSTR02 completed_mask=0x{:02x} (reserved bits set)",
                self.completed_mask
            ));
        }
        match self.resolved_sector {
            1 => {
                if self.completed_mask != 0 {
                    return Err(format!(
                        "invalid QDCSTR02 V checkpoint: completed_mask must be 0 (got 0x{:02x})",
                        self.completed_mask
                    ));
                }
            }
            2 => {
                if (self.completed_mask & !CLEANSTRIP_DONE_V) != 0 {
                    return Err(format!(
                        "invalid QDCSTR02 H checkpoint: completed_mask=0x{:02x} cannot have HThin bit set",
                        self.completed_mask
                    ));
                }
            }
            3 => {
                if !self.has_thin_split {
                    return Err(
                        "invalid QDCSTR02 HThin checkpoint: has_thin_split must be true".into(),
                    );
                }
                if (self.completed_mask & !CLEANSTRIP_DONE_V) != 0 {
                    return Err(format!(
                        "invalid QDCSTR02 HThin checkpoint: completed_mask=0x{:02x} marks HThin already completed",
                        self.completed_mask
                    ));
                }
            }
            4 => {
                if !self.has_thin_split {
                    return Err(
                        "invalid QDCSTR02 HRem checkpoint: has_thin_split must be true".into(),
                    );
                }
                if self.completed_mask != 0
                    && self.completed_mask != (CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN)
                {
                    return Err(format!(
                        "invalid QDCSTR02 HRem checkpoint: completed_mask=0x{:02x} must be 0 or V|HThin (0x03)",
                        self.completed_mask
                    ));
                }
            }
            _ => unreachable!(),
        }
        if self.completed_mask == 0 && self.completed_stats.is_some() {
            return Err(
                "invalid QDCSTR02 checkpoint: completed_stats present while completed_mask=0"
                    .into(),
            );
        }
        Ok(())
    }

    fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate_invariants()?;
        let stats_json = match &self.completed_stats {
            Some(st) => serde_json::to_vec(st)
                .map_err(|e| format!("failed to serialize completed_stats: {e}"))?,
            None => Vec::new(),
        };
        let proto_bytes = self.protocol_token.as_bytes();
        let mut out = Vec::with_capacity(
            184 + self.shard_chain.len() * 8 + proto_bytes.len() + stats_json.len(),
        );
        out.extend_from_slice(&self.format_version.to_le_bytes());
        out.push(self.resolved_sector);
        out.push(u8::from(self.has_thin_split));
        out.push(self.css_side);
        out.extend_from_slice(&self.task_index.to_le_bytes());
        out.extend_from_slice(&self.anchor_site.to_le_bytes());
        out.extend_from_slice(&self.cutoff.to_le_bytes());
        out.extend_from_slice(&self.parent_shard_index.to_le_bytes());
        out.extend_from_slice(&self.parent_shard_total.to_le_bytes());
        out.extend_from_slice(&(self.shard_chain.len() as u32).to_le_bytes());
        for &(si, st) in &self.shard_chain {
            out.extend_from_slice(&si.to_le_bytes());
            out.extend_from_slice(&st.to_le_bytes());
        }
        out.extend_from_slice(&self.plan_sha256);
        out.extend_from_slice(&self.csr_sha256);
        out.extend_from_slice(&self.catalog_digest);
        out.extend_from_slice(&self.options_sha256);
        out.extend_from_slice(&(proto_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(proto_bytes);
        out.push(self.completed_mask);
        out.extend_from_slice(&(stats_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&stats_json);
        Ok(out)
    }

    fn decode_canonical(buf: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let read_exact = |p: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = p
                .checked_add(n)
                .ok_or_else(|| "QDCSTR02 identity offset overflow".to_string())?;
            if end > buf.len() {
                return Err("QDCSTR02 identity truncated".into());
            }
            let s = &buf[*p..end];
            *p = end;
            Ok(s)
        };
        let format_version = u16::from_le_bytes(read_exact(&mut pos, 2)?.try_into().unwrap());
        let resolved_sector = read_exact(&mut pos, 1)?[0];
        let has_thin_split_b = read_exact(&mut pos, 1)?[0];
        if has_thin_split_b > 1 {
            return Err(format!("invalid QDCSTR02 has_thin_split flag {has_thin_split_b}"));
        }
        let has_thin_split = has_thin_split_b != 0;
        let css_side = read_exact(&mut pos, 1)?[0];
        let task_index = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
        let anchor_site = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
        let cutoff = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
        let parent_shard_index = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
        let parent_shard_total = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
        let chain_len = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap()) as usize;
        if chain_len > MAX_SHARD_CHAIN_DEPTH {
            return Err(format!("QDCSTR02 shard_chain depth {chain_len} exceeds max"));
        }
        let mut shard_chain = Vec::with_capacity(chain_len);
        for _ in 0..chain_len {
            let si = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
            let st = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap());
            if st == 0 || si >= st {
                return Err(format!("invalid QDCSTR02 shard_chain entry {si}/{st}"));
            }
            shard_chain.push((si, st));
        }
        let mut plan_sha256 = [0u8; 32];
        plan_sha256.copy_from_slice(read_exact(&mut pos, 32)?);
        let mut csr_sha256 = [0u8; 32];
        csr_sha256.copy_from_slice(read_exact(&mut pos, 32)?);
        let mut catalog_digest = [0u8; 32];
        catalog_digest.copy_from_slice(read_exact(&mut pos, 32)?);
        let mut options_sha256 = [0u8; 32];
        options_sha256.copy_from_slice(read_exact(&mut pos, 32)?);
        let proto_len = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap()) as usize;
        let proto_bytes = read_exact(&mut pos, proto_len)?;
        let protocol_token = std::str::from_utf8(proto_bytes)
            .map_err(|_| "QDCSTR02 protocol_token is not valid UTF-8".to_string())?
            .to_string();
        let completed_mask = read_exact(&mut pos, 1)?[0];
        let stats_len = u32::from_le_bytes(read_exact(&mut pos, 4)?.try_into().unwrap()) as usize;
        let stats_bytes = read_exact(&mut pos, stats_len)?;
        let completed_stats = if stats_bytes.is_empty() {
            None
        } else {
            Some(
                serde_json::from_slice::<SolverStats>(stats_bytes)
                    .map_err(|e| format!("invalid QDCSTR02 completed_stats JSON: {e}"))?,
            )
        };
        if pos != buf.len() {
            return Err(format!(
                "QDCSTR02 identity has {} trailing unparsed bytes",
                buf.len() - pos
            ));
        }
        let out = Self {
            format_version,
            resolved_sector,
            has_thin_split,
            task_index,
            css_side,
            anchor_site,
            cutoff,
            shard_chain,
            parent_shard_index,
            parent_shard_total,
            plan_sha256,
            csr_sha256,
            catalog_digest,
            options_sha256,
            protocol_token,
            completed_mask,
            completed_stats,
        };
        out.validate_invariants()?;
        Ok(out)
    }

    /// Validate that this loaded checkpoint identity matches the current invocation.
    /// When `expected_sector` is `Some(s)`, enforces exact sector match (`1=V, 2=H, 3=HThin, 4=HRem`).
    /// When `expected_parent_shard` is `Some((si, st))`, enforces exact shard coordinate match.
    pub fn verify_compatible(
        &self,
        expected: &Self,
        expected_sector: Option<u8>,
        expected_parent_shard: Option<(u32, u32)>,
    ) -> Result<(), String> {
        if self.format_version != expected.format_version {
            return Err(format!(
                "QDCSTR02 format_version mismatch: file={} expected={}",
                self.format_version, expected.format_version
            ));
        }
        if self.has_thin_split != expected.has_thin_split {
            return Err(format!(
                "QDCSTR02 has_thin_split mismatch: file={} expected={}",
                self.has_thin_split, expected.has_thin_split
            ));
        }
        if let Some(sec) = expected_sector {
            if self.resolved_sector != sec {
                return Err(format!(
                    "QDCSTR02 sector mismatch: checkpoint sector={} vs requested sector={}",
                    self.resolved_sector, sec
                ));
            }
        }
        if self.task_index != expected.task_index {
            return Err(format!(
                "QDCSTR02 task_index mismatch: file={} expected={}",
                self.task_index, expected.task_index
            ));
        }
        if self.css_side != expected.css_side {
            return Err(format!(
                "QDCSTR02 css_side mismatch: file={} expected={}",
                self.css_side, expected.css_side
            ));
        }
        if self.anchor_site != expected.anchor_site {
            return Err(format!(
                "QDCSTR02 anchor_site mismatch: file={} expected={}",
                self.anchor_site, expected.anchor_site
            ));
        }
        if self.cutoff != expected.cutoff {
            return Err(format!(
                "QDCSTR02 cutoff mismatch: file W={} vs expected W={}",
                self.cutoff, expected.cutoff
            ));
        }
        if self.plan_sha256 != expected.plan_sha256 {
            return Err("QDCSTR02 subtask plan SHA-256 mismatch".into());
        }
        if self.csr_sha256 != expected.csr_sha256 {
            return Err("QDCSTR02 CSR matrix/coordinate fingerprint mismatch".into());
        }
        if self.catalog_digest != expected.catalog_digest {
            return Err("QDCSTR02 CleanStrip catalog identity digest mismatch".into());
        }
        if self.options_sha256 != expected.options_sha256 {
            return Err("QDCSTR02 solver options fingerprint mismatch".into());
        }
        if self.protocol_token != expected.protocol_token {
            return Err(format!(
                "QDCSTR02 protocol mismatch: file='{}' expected='{}'",
                self.protocol_token, expected.protocol_token
            ));
        }
        if let Some((exp_si, exp_st)) = expected_parent_shard {
            if self.parent_shard_index != exp_si || self.parent_shard_total != exp_st {
                return Err(format!(
                    "QDCSTR02 shard coordinate mismatch: file={}/{} expected={}/{}",
                    self.parent_shard_index, self.parent_shard_total, exp_si, exp_st
                ));
            }
        }
        Ok(())
    }
}

/// Verified in-memory `QDCSTR02` CleanStrip sector checkpoint bundle.
#[derive(Clone, Debug)]
pub struct CleanStripCheckpointBundle {
    pub identity: CleanStripCkptIdentity,
    pub inner: FrontierCheckpointV2,
    pub bundle_sha256_hex: String,
}

fn verify_identity_matches_inner(
    id: &CleanStripCkptIdentity,
    inner: &FrontierCheckpointV2,
) -> Result<(), String> {
    if inner.binding.csr_sha256 != id.csr_sha256 {
        return Err("QDCSTR02 outer identity csr_sha256 disagrees with inner QDFRNT02".into());
    }
    if inner.binding.cutoff != id.cutoff {
        return Err("QDCSTR02 outer identity cutoff disagrees with inner QDFRNT02".into());
    }
    if inner.binding.task_index != id.task_index {
        return Err("QDCSTR02 outer identity task_index disagrees with inner QDFRNT02".into());
    }
    if inner.binding.shard_chain != id.shard_chain
        || inner.binding.parent_shard_index != id.parent_shard_index
        || inner.binding.parent_shard_total != id.parent_shard_total
    {
        return Err("QDCSTR02 outer identity shard metadata disagrees with inner QDFRNT02".into());
    }
    Ok(())
}

/// Atomically wrap a completed `QDFRNT02` payload in an authenticated `QDCSTR02` sector bundle.
///
/// Layout: `QDCSTR02 (8B)` | `identity_len (u64 LE)` | `identity_bytes` | `payload_len (u64 LE)` |
/// `raw_qdfrnt02_payload` | `bundle_sha256 (32B)`.
pub fn write_cleanstrip_checkpoint_bundle_atomic(
    out_path: &Path,
    identity: &CleanStripCkptIdentity,
    raw_qdfrnt02_payload: &[u8],
) -> Result<String, String> {
    if raw_qdfrnt02_payload.len() > MAX_CLEANSTRIP_PAYLOAD_BYTES {
        return Err(format!(
            "QDCSTR02 payload_len {} exceeds maximum allowed size {}",
            raw_qdfrnt02_payload.len(),
            MAX_CLEANSTRIP_PAYLOAD_BYTES
        ));
    }
    let inner = parse_frontier_checkpoint_v2_verified(raw_qdfrnt02_payload, "staging QDFRNT02")?;
    verify_identity_matches_inner(identity, &inner)?;
    let id_bytes = identity.encode_canonical()?;
    if id_bytes.len() > MAX_CLEANSTRIP_IDENTITY_BYTES {
        return Err("QDCSTR02 identity exceeds maximum allowed size".into());
    }
    let id_len_le = (id_bytes.len() as u64).to_le_bytes();
    let payload_len_le = (raw_qdfrnt02_payload.len() as u64).to_le_bytes();

    let mut hasher = Sha256::new();
    hasher.update(&CLEANSTRIP_CKPT_MAGIC);
    hasher.update(&id_len_le);
    hasher.update(&id_bytes);
    hasher.update(&payload_len_le);
    hasher.update(raw_qdfrnt02_payload);
    let digest = hasher.finalize();

    static BUNDLE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = BUNDLE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp = out_path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{}.{seq}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("failed to create '{}': {e}", tmp.display()))?;
        f.write_all(&CLEANSTRIP_CKPT_MAGIC)
            .and_then(|_| f.write_all(&id_len_le))
            .and_then(|_| f.write_all(&id_bytes))
            .and_then(|_| f.write_all(&payload_len_le))
            .and_then(|_| f.write_all(raw_qdfrnt02_payload))
            .and_then(|_| f.write_all(&digest))
            .and_then(|_| f.sync_all())
            .map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("failed to write '{}': {e}", tmp.display())
            })?;
    }
    fs::rename(&tmp, out_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp.display(),
            out_path.display()
        )
    })?;
    let dir_path = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(dir_path)
        .and_then(|dir| dir.sync_all())
        .map_err(|e| format!("failed to sync directory '{}': {e}", dir_path.display()))?;
    Ok(hex_bytes(&digest))
}

/// Load and cryptographically verify a `QDCSTR02` CleanStrip sector checkpoint bundle ONCE in memory.
pub fn load_cleanstrip_checkpoint_bundle_verified(
    path: &Path,
) -> Result<CleanStripCheckpointBundle, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open QDCSTR02 checkpoint '{}': {e}", path.display()))?;
    let mut all = Vec::new();
    f.read_to_end(&mut all)
        .map_err(|e| format!("failed to read QDCSTR02 checkpoint '{}': {e}", path.display()))?;
    // Minimum size: 8B magic + 8B id_len + 8B payload_len + 32B sha256 = 56B.
    if all.len() < 56 {
        return Err(format!(
            "QDCSTR02 checkpoint '{}' truncated ({} < 56 bytes)",
            path.display(),
            all.len()
        ));
    }
    if all[0..8] != CLEANSTRIP_CKPT_MAGIC {
        return Err(format!(
            "invalid CleanStrip checkpoint magic in '{}' (expected QDCSTR02)",
            path.display()
        ));
    }
    let body_len = all.len() - 32;
    let computed = sha256_bytes(&all[..body_len]);
    if computed[..] != all[body_len..] {
        return Err(format!(
            "QDCSTR02 bundle SHA-256 verification failed for '{}'",
            path.display()
        ));
    }
    let id_len_u64 = u64::from_le_bytes(all[8..16].try_into().unwrap());
    let id_len = usize::try_from(id_len_u64)
        .map_err(|_| "QDCSTR02 identity_len overflow".to_string())?;
    if id_len > MAX_CLEANSTRIP_IDENTITY_BYTES {
        return Err(format!("QDCSTR02 identity_len {id_len} exceeds limit"));
    }
    let id_end = 16usize
        .checked_add(id_len)
        .ok_or_else(|| "QDCSTR02 identity end overflow".to_string())?;
    let payload_len_end = id_end
        .checked_add(8)
        .ok_or_else(|| "QDCSTR02 payload_len end overflow".to_string())?;
    if payload_len_end > body_len {
        return Err("QDCSTR02 truncated before payload_len".into());
    }
    let payload_len_u64 = u64::from_le_bytes(all[id_end..payload_len_end].try_into().unwrap());
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| "QDCSTR02 payload_len overflow".to_string())?;
    if payload_len > MAX_CLEANSTRIP_PAYLOAD_BYTES {
        return Err(format!("QDCSTR02 payload_len {payload_len} exceeds limit"));
    }
    let expected_body = payload_len_end
        .checked_add(payload_len)
        .ok_or_else(|| "QDCSTR02 body size overflow".to_string())?;
    if expected_body != body_len {
        return Err(format!(
            "QDCSTR02 length mismatch: body={body_len} expected={expected_body}"
        ));
    }
    let identity = CleanStripCkptIdentity::decode_canonical(&all[16..id_end])?;
    let payload = &all[payload_len_end..body_len];
    let inner = parse_frontier_checkpoint_v2_verified(payload, &path.display().to_string())?;
    verify_identity_matches_inner(&identity, &inner)?;
    Ok(CleanStripCheckpointBundle {
        identity,
        inner,
        bundle_sha256_hex: hex_bytes(&computed),
    })
}

/// Load, cryptographically verify, and check run-binding compatibility against `expected_binding`.
pub fn load_frontier_checkpoint_v2(
    path: &Path,
    expected_binding: &FrontierRunBinding,
) -> Result<FrontierCheckpointV2, String> {
    let ckpt = load_frontier_checkpoint_v2_verified(path)?;
    ckpt.binding.verify_compatible(expected_binding)?;
    Ok(ckpt)
}

fn hex_bytes(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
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

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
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

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            let rem = 64 - self.buf_len;
            self.update(&pad[..rem]);
        }
        let pad = [0u8; 56];
        let rem = 56 - self.buf_len;
        self.update(&pad[..rem]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_v2_roundtrip_digest_and_16way_disjoint_partition() {
        let binding = FrontierRunBinding {
            csr_sha256: [0x11; 32],
            profile_sha256: [0x22; 32],
            cutoff: 24,
            effective_w: 24,
            sector_tag: 2,
            task_index: 0,
            shard_chain: vec![(0, 2), (3, 16)],
            parent_shard_index: 3,
            parent_shard_total: 16,
        };
        let mut tasks = Vec::new();
        for i in 0..37u32 {
            tasks.push(WorkTask {
                selected: vec![i, i + 100],
                blocked: vec![0, 1, i],
                sibling_scan_start: 0,
                pending_options: (i % 2 == 0).then(|| {
                    vec![BranchOption {
                        site: i + 200,
                        score: 7,
                        impossible: i % 4 == 0,
                    }]
                }),
                root_effective_w: 24,
                frame_budget: (i % 3 == 0).then_some(20),
                frontier_id: u32::MAX,
                lp_price_ckpt: None,
                escalation_tier: (i % 3) as u8,
            });
        }
        canonicalize_tasks(&mut tasks);

        let mut p = std::env::temp_dir();
        p.push(format!("qedist_frv2_ut_{}.bin", std::process::id()));
        let mut st = SolverStats::default();
        st.nodes = 123_456;
        let hex = write_frontier_checkpoint_v2(&p, &binding, 123_456, &st, &tasks).unwrap();
        assert_eq!(hex.len(), 64);

        let loaded = load_frontier_checkpoint_v2(&p, &binding).unwrap();
        assert_eq!(loaded.artifact_sha256_hex, hex);
        assert_eq!(loaded.parent_nodes_done, 123_456);
        assert_eq!(loaded.remaining_tasks.len(), 37);

        // Verify exact 16-way disjoint coverage AND snake-LPT balance (`#207`/`#208`):
        // every task owned by exactly one child, and shallowest-first tasks pair heavy+light!
        let mut seen = vec![0usize; 37];
        for s in 0..16 {
            let child = slice_child_shard(loaded.remaining_tasks.clone(), s, 16);
            for t in child {
                let idx = t.selected[0] as usize;
                seen[idx] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        // Snake balance check on 32 tasks of monotonic depth wt=1..32 across 16 shards:
        // band 0 gives shard s depth (s+1), band 1 gives shard s depth (32-s) -> exact sum = 33 for EVERY shard!
        let mut skew_tasks: Vec<WorkTask> = (1usize..=32)
            .map(|wt| WorkTask {
                selected: (0..wt as u32).collect(),
                blocked: vec![],
                sibling_scan_start: 0,
                pending_options: None,
                root_effective_w: 36,
                frame_budget: None,
                frontier_id: u32::MAX,
                lp_price_ckpt: None,
                escalation_tier: 0,
            })
            .collect();
        canonicalize_tasks(&mut skew_tasks);
        for s in 0..16 {
            let ch = slice_child_shard(skew_tasks.clone(), s, 16);
            assert_eq!(ch.len(), 2);
            assert_eq!(
                ch[0].selected.len() + ch[1].selected.len(),
                33,
                "snake LPT must pair shallowest+deepest across all 16 shards (shard {s})"
            );
        }

        // Corrupt 1 byte -> must fail SHA-256 verification!
        let mut raw = fs::read(&p).unwrap();
        raw[100] ^= 0x01;
        fs::write(&p, &raw).unwrap();
        assert!(load_frontier_checkpoint_v2(&p, &binding).is_err());
        assert!(load_frontier_checkpoint_v2_verified(&p).is_err());

        // Truncated 16-byte header must fail verified load!
        fs::write(&p, &raw[..16]).unwrap();
        assert!(load_frontier_checkpoint_v2_verified(&p).is_err());

        let _ = fs::remove_file(&p);

        // `#61` CRITICAL #1 regression test: un-checkpointed parent `1/2` PLUS 16 children
        // `c/16` of checkpointed parent `0/2` MUST form a 100% disjoint exact cover of all 32
        // items (zero gaps, zero duplicates)!
        let mut all32 = Vec::new();
        for i in 0..32u32 {
            all32.push(WorkTask {
                selected: vec![i],
                blocked: vec![],
                sibling_scan_start: 0,
                pending_options: None,
                root_effective_w: 10,
                frame_budget: None,
                frontier_id: u32::MAX,
                lp_price_ckpt: None,
                escalation_tier: 0,
            });
        }
        let mut owned = vec![0usize; 32];
        for t in slice_shard_chain(all32.clone(), &[(1, 2)]) {
            owned[t.selected[0] as usize] += 1;
        }
        for c in 0..16usize {
            for t in slice_shard_chain(all32.clone(), &[(0, 2), (c, 16)]) {
                owned[t.selected[0] as usize] += 1;
            }
        }
        assert!(owned.iter().all(|&cnt| cnt == 1));
    }

    #[test]
    fn split_pending_options_and_end_to_end_16way_resume_parity() {
        // 1. Algebraic pending_options splitter preserves exact option order & sibling blocking.
        let mut tasks = vec![WorkTask {
            selected: vec![1],
            blocked: vec![0, 1],
            sibling_scan_start: 0,
            pending_options: Some(
                (2u32..10)
                    .map(|s| BranchOption {
                        site: s,
                        score: 0,
                        impossible: false,
                    })
                    .collect(),
            ),
            root_effective_w: 6,
            frame_budget: Some(5),
            frontier_id: u32::MAX,
            lp_price_ckpt: None,
            escalation_tier: 1,
        }];
        split_pending_options_to_target(&mut tasks, 8);
        assert_eq!(tasks.len(), 8);
        for (i, t) in tasks.iter().enumerate() {
            let opts = t.pending_options.as_ref().unwrap();
            assert_eq!(opts.len(), 1);
            assert_eq!(opts[0].site, (2 + i) as u32);
            assert_eq!(t.escalation_tier, 1);
            for prev in 2..(2 + i) {
                assert!(t.blocked.contains(&(prev as u32)));
            }
        }

        // 2. End-to-end parent checkpoint -> 16-way child shard resume parity on Steane [[7,1,3]]
        //    (both W=2 Excluded and W=3 Witness!).
        let hx = vec![
            vec![0, 2, 4, 6],
            vec![1, 2, 5, 6],
            vec![3, 4, 5, 6],
        ];
        let code = qedist_core::CSSCode::from_sparse(
            Some("steane_7_1_3".into()),
            7,
            &hx,
            &hx,
            1,
            Vec::new(),
            None,
            &[],
            &[],
            None,
        )
        .unwrap();
        let prob = qedist_core::lp::SectorProblem::whole(&code, qedist_core::Sector::Z, false);
        let csr = CsrCode::from_sector_problem(&prob).unwrap();

        for (cutoff, expect_witness) in [(2usize, false), (3usize, true)] {
            let binding =
                FrontierRunBinding::from_run(&csr, "0:Z", "P0", cutoff, cutoff, [0u8; 32], &[])
                    .unwrap();
            let mut root_tasks = Vec::new();
            for &v in &csr.root_reps {
                let blocked: Vec<u32> = (csr.anchor_site..=v).map(|s| s as u32).collect();
                root_tasks.push(WorkTask {
                    selected: vec![v as u32],
                    blocked,
                    sibling_scan_start: 0,
                    pending_options: None,
                    root_effective_w: cutoff,
                    frame_budget: None,
                    frontier_id: u32::MAX,
                    lp_price_ckpt: None,
                    escalation_tier: 0,
                });
            }
            canonicalize_tasks(&mut root_tasks);
            let mut ckpt_path = std::env::temp_dir();
            ckpt_path.push(format!(
                "qedist_e2e_frv2_{}_{}.bin",
                std::process::id(),
                cutoff
            ));
            let _ = write_frontier_checkpoint_v2(
                &ckpt_path,
                &binding,
                0,
                &SolverStats::default(),
                &root_tasks,
            )
            .unwrap();
            let loaded_once = std::sync::Arc::new(load_frontier_checkpoint_v2_verified(&ckpt_path).unwrap());
            assert_eq!(loaded_once.binding.task_index, 0);

            let mut any_witness = false;
            for s in 0..16usize {
                let mut cfg = crate::state::SolverConfig::default();
                cfg.cutoff = cutoff;
                cfg.threads = 1;
                cfg.shard_index = Some(s);
                cfg.shard_total = Some(16);
                cfg.resume_frontier_loaded = Some(std::sync::Arc::clone(&loaded_once));
                cfg.frontier_sector_key = "0:Z".into();
                cfg.frontier_protocol_token = "P0".into();
                let res =
                    crate::protocols::run_sector_problem_by_name("P0", &prob, &cfg).unwrap();
                match res.status {
                    crate::state::SearchStatus::Excluded => {}
                    crate::state::SearchStatus::Witness => {
                        let w = res.witness.unwrap();
                        assert!(code.verify_witness_support(&w.support, qedist_core::Sector::Z));
                        assert_eq!(w.weight, 3);
                        any_witness = true;
                    }
                    other => panic!("unexpected child status {other:?}"),
                }
            }
            assert_eq!(any_witness, expect_witness);
            let _ = fs::remove_file(&ckpt_path);
        }
    }

    #[test]
    fn cleanstrip_qdcstr02_bundle_roundtrip_and_rejection_matrix() {
        let binding = FrontierRunBinding {
            csr_sha256: [0x33; 32],
            profile_sha256: [0x44; 32],
            cutoff: 36,
            effective_w: 36,
            sector_tag: 2,
            task_index: 1,
            shard_chain: vec![(2, 16)],
            parent_shard_index: 2,
            parent_shard_total: 16,
        };
        let pid = std::process::id();
        let stage = std::env::temp_dir().join(format!("qedist_qdcstr2_stage_{pid}.bin"));
        let out_v = std::env::temp_dir().join(format!("qedist_qdcstr2_v_{pid}.bin"));
        let out_hthin = std::env::temp_dir().join(format!("qedist_qdcstr2_hthin_{pid}.bin"));
        let out_hrem = std::env::temp_dir().join(format!("qedist_qdcstr2_hrem_{pid}.bin"));

        // Even with ZERO pending tasks, V, HThin, and HRem bundles must remain distinguishable!
        write_frontier_checkpoint_v2(&stage, &binding, 500, &SolverStats::default(), &[]).unwrap();
        let raw_payload = fs::read(&stage).unwrap();

        let id_v = CleanStripCkptIdentity {
            format_version: CLEANSTRIP_CKPT_VERSION,
            resolved_sector: 1,
            has_thin_split: true,
            task_index: 1,
            css_side: 0,
            anchor_site: 1440,
            cutoff: 36,
            shard_chain: vec![(2, 16)],
            parent_shard_index: 2,
            parent_shard_total: 16,
            plan_sha256: [0x55; 32],
            csr_sha256: [0x33; 32],
            catalog_digest: [0x77; 32],
            options_sha256: [0x88; 32],
            protocol_token: "w30-auto+w35cleanstrip".into(),
            completed_mask: 0,
            completed_stats: None,
        };
        let mut v_stats = SolverStats::default();
        v_stats.nodes = 9_999;
        let mut id_hthin = id_v.clone();
        id_hthin.resolved_sector = 3;
        id_hthin.completed_mask = CLEANSTRIP_DONE_V;
        id_hthin.completed_stats = Some(v_stats);

        let mut vh_stats = v_stats;
        vh_stats.nodes += 4_444;
        let mut id_hrem = id_v.clone();
        id_hrem.resolved_sector = 4;
        id_hrem.completed_mask = CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN;
        id_hrem.completed_stats = Some(vh_stats);

        let hex_v = write_cleanstrip_checkpoint_bundle_atomic(&out_v, &id_v, &raw_payload).unwrap();
        let hex_hthin =
            write_cleanstrip_checkpoint_bundle_atomic(&out_hthin, &id_hthin, &raw_payload).unwrap();
        let hex_hrem =
            write_cleanstrip_checkpoint_bundle_atomic(&out_hrem, &id_hrem, &raw_payload).unwrap();
        assert_ne!(hex_v, hex_hthin);
        assert_ne!(hex_hthin, hex_hrem);
        assert_eq!(peek_checkpoint_magic(&out_v).unwrap(), CLEANSTRIP_CKPT_MAGIC);
        assert_eq!(peek_checkpoint_magic(&stage).unwrap(), FRONTIER_V2_MAGIC);

        // Unbound raw QDFRNT02 must be rejected by QDCSTR02 loader!
        assert!(load_cleanstrip_checkpoint_bundle_verified(&stage).is_err());

        let loaded_v = load_cleanstrip_checkpoint_bundle_verified(&out_v).unwrap();
        assert_eq!(loaded_v.bundle_sha256_hex, hex_v);
        assert!(loaded_v
            .identity
            .verify_compatible(&id_v, Some(1), Some((2, 16)))
            .is_ok());
        // Reject V file presented as HThin/HRem, or changed W/catalog/shard/has_thin_split!
        assert!(loaded_v
            .identity
            .verify_compatible(&id_hthin, Some(3), Some((2, 16)))
            .is_err());
        let mut wrong_w = id_v.clone();
        wrong_w.cutoff = 38;
        assert!(loaded_v.identity.verify_compatible(&wrong_w, Some(1), None).is_err());
        let mut wrong_cat = id_v.clone();
        wrong_cat.catalog_digest = [0x99; 32];
        assert!(loaded_v.identity.verify_compatible(&wrong_cat, Some(1), None).is_err());
        let mut wrong_sub = id_v.clone();
        wrong_sub.has_thin_split = false;
        assert!(loaded_v.identity.verify_compatible(&wrong_sub, Some(1), None).is_err());
        assert!(loaded_v.identity.verify_compatible(&id_v, Some(1), Some((2, 32))).is_err());

        // Verify HThin & HRem bundles preserve completed_mask + completed_stats!
        let loaded_hthin = load_cleanstrip_checkpoint_bundle_verified(&out_hthin).unwrap();
        assert_eq!(loaded_hthin.identity.completed_mask, CLEANSTRIP_DONE_V);
        assert_eq!(loaded_hthin.identity.completed_stats.as_ref().unwrap().nodes, 9_999);

        let loaded_hrem = load_cleanstrip_checkpoint_bundle_verified(&out_hrem).unwrap();
        assert_eq!(
            loaded_hrem.identity.completed_mask,
            CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN
        );
        assert_eq!(loaded_hrem.identity.completed_stats.as_ref().unwrap().nodes, 14_443);

        // Bit-flip tamper inside payload or identity must fail bundle SHA-256!
        let mut tampered = fs::read(&out_v).unwrap();
        tampered[20] ^= 0x80;
        fs::write(&out_v, &tampered).unwrap();
        assert!(load_cleanstrip_checkpoint_bundle_verified(&out_v).is_err());

        // Unconditionally reject invalid completed_mask / sector / has_thin_split / stats combos!
        let mut bad_v_done = id_v.clone();
        bad_v_done.completed_mask = CLEANSTRIP_DONE_V;
        assert!(write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_v_done, &raw_payload).is_err());

        let mut bad_hthin_self_done = id_hthin.clone();
        bad_hthin_self_done.completed_mask = CLEANSTRIP_DONE_V | CLEANSTRIP_DONE_HTHIN;
        assert!(
            write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_hthin_self_done, &raw_payload)
                .is_err()
        );

        let mut bad_hrem_partial = id_hrem.clone();
        bad_hrem_partial.completed_mask = CLEANSTRIP_DONE_V; // missing HThin!
        assert!(
            write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_hrem_partial, &raw_payload)
                .is_err()
        );

        let mut bad_hrem_no_sub = id_hrem.clone();
        bad_hrem_no_sub.has_thin_split = false;
        assert!(
            write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_hrem_no_sub, &raw_payload)
                .is_err()
        );

        let mut bad_stats_no_mask = id_hrem.clone();
        bad_stats_no_mask.completed_mask = 0;
        assert!(
            write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_stats_no_mask, &raw_payload)
                .is_err()
        );

        let mut bad_reserved_bit = id_hrem.clone();
        bad_reserved_bit.completed_mask = 0b111;
        assert!(
            write_cleanstrip_checkpoint_bundle_atomic(&out_v, &bad_reserved_bit, &raw_payload)
                .is_err()
        );

        let _ = fs::remove_file(&stage);
        let _ = fs::remove_file(&out_v);
        let _ = fs::remove_file(&out_hthin);
        let _ = fs::remove_file(&out_hrem);
    }

    #[test]
    fn frontier_v2_rejects_malformed_task_coordinates() {
        let base = WorkTask {
            selected: vec![1, 3],
            blocked: vec![0, 1, 2],
            sibling_scan_start: 1,
            pending_options: Some(vec![BranchOption {
                site: 4,
                score: 0,
                impossible: false,
            }]),
            root_effective_w: 5,
            frame_budget: Some(5),
            frontier_id: u32::MAX,
            lp_price_ckpt: None,
            escalation_tier: 0,
        };
        assert!(validate_frontier_tasks(&[base.clone()], 8).is_ok());

        let mut bad_sel = base.clone();
        bad_sel.selected.push(8);
        assert!(validate_frontier_tasks(&[bad_sel], 8).is_err());

        let mut dup_sel = base.clone();
        dup_sel.selected.push(1);
        assert!(validate_frontier_tasks(&[dup_sel], 8).is_err());

        let mut bad_blk = base.clone();
        bad_blk.blocked.push(99);
        assert!(validate_frontier_tasks(&[bad_blk], 8).is_err());

        let mut bad_mark = base.clone();
        bad_mark.sibling_scan_start = bad_mark.blocked.len() + 1;
        assert!(validate_frontier_tasks(&[bad_mark], 8).is_err());

        let mut bad_opt = base.clone();
        bad_opt.pending_options = Some(vec![BranchOption {
            site: 8,
            score: 0,
            impossible: false,
        }]);
        assert!(validate_frontier_tasks(&[bad_opt], 8).is_err());
    }
}
