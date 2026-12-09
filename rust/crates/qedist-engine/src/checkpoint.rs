//! Crash-atomic per-frontier-task `--checkpoint` / `--resume` engine (`Addendum 17b` & `Theorem W27-Ckpt.1`).
//!
//! Guarantees:
//! - POSIX same-directory atomic swap (`<path>.tmp.<pid>` -> `write_all` -> `sync_all` -> `rename` -> dir `sync_all`).
//! - Canonical `BindKey` binding `(n, m, ordered CSR check/stabilizer matrices, sector, protocol, cutoff,
//!   effective_w, shard, target_min, T, ordered post-shard frontier descriptors, policy + seed_stats)`.
//! - Sticky exhaustion conjunction (`Root<SolverStats>`): a frontier root is committed as `Excluded`
//!   iff EVERY donated piece finishes without witness, timeout, node-cap, `global_stop`, or `SIGTERM` eviction.
//! - Dedicated `serve(...)` coordinator thread flushing every `>= 15s` and immediately on Linux `SIGTERM`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::csr::CsrCode;
use crate::parallel::WorkTask;
use crate::state::SolverStats;

/// `(sector_key, effective_target_min, total_frontier_tasks, manifest_sha256_hex, exact_manifest)`.
pub type BindKey = (String, u64, u32, String, Value);
pub type SectorCheckpoint = (BindKey, BTreeMap<u32, Value>);
type Sectors = BTreeMap<String, SectorCheckpoint>;

pub fn bad(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

/// Zero-dependency FIPS 180-4 SHA-256 returning lowercase 64-hex-char digest for cryptographic
/// collision-free `BindKey` manifest integrity (`sol-review` Blocker #1).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    buf.extend_from_slice(data);
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in buf.chunks_exact(64) {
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
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

/// Canonical byte encoding of `CsrCode`'s search-relevant check & stabilizer matrices,
/// root reps, initial free mask, parity, and ordered symmetry generators (`QEDIST-CSR-V2`).
pub fn encode_csr_matrices(code: &CsrCode) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        64 + (code.hr_off.len() + code.hr_cols.len() + code.gr_off.len() + code.gr_cols.len()) * 4
            + code.generators.len() * (8 + code.n * 8),
    );
    out.extend_from_slice(b"QEDIST-CSR-V2");
    out.extend_from_slice(&(code.n as u64).to_le_bytes());
    out.extend_from_slice(&(code.m as u64).to_le_bytes());
    out.extend_from_slice(&(code.g as u64).to_le_bytes());
    out.extend_from_slice(&(code.anchor_site as u64).to_le_bytes());
    out.push(u8::from(code.parity.even));
    out.push(u8::from(code.is_anchor_subproblem));
    out.extend_from_slice(&(code.hr_off.len() as u64).to_le_bytes());
    for &x in &code.hr_off {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(code.hr_cols.len() as u64).to_le_bytes());
    for &x in &code.hr_cols {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(code.gr_off.len() as u64).to_le_bytes());
    for &x in &code.gr_off {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(code.gr_cols.len() as u64).to_le_bytes());
    for &x in &code.gr_cols {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(code.root_reps.len() as u64).to_le_bytes());
    for &r in &code.root_reps {
        out.extend_from_slice(&(r as u64).to_le_bytes());
    }
    out.extend_from_slice(&(code.initial_free_mask.len() as u64).to_le_bytes());
    for &w in &code.initial_free_mask {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&(code.generators.len() as u64).to_le_bytes());
    for generator in &code.generators {
        out.extend_from_slice(&(generator.len() as u64).to_le_bytes());
        for &image in generator {
            out.extend_from_slice(&(image as u64).to_le_bytes());
        }
    }
    out
}

/// Canonical byte encoding of the ordered post-shard frontier `WorkTask` descriptors.
pub fn encode_frontier_tasks(tasks: &[WorkTask]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + tasks.len() * 64);
    out.extend_from_slice(b"QEDIST-FR-V1");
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
        out.extend_from_slice(&(t.selected.len() as u64).to_le_bytes());
        for &s in &t.selected {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&(t.blocked.len() as u64).to_le_bytes());
        for &b in &t.blocked {
            out.extend_from_slice(&b.to_le_bytes());
        }
        match &t.pending_options {
            Some(opts) => {
                out.push(1);
                out.extend_from_slice(&(opts.len() as u64).to_le_bytes());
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

#[allow(clippy::too_many_arguments)]
pub fn bind(
    n: u64,
    m: u64,
    matrices: &[u8],
    sector: &str,
    protocol: &str,
    cutoff: i64,
    effective_w: u64,
    shard: Option<(u64, u64)>,
    target_min: u64,
    total: u32,
    frontier: &[u8],
    policy: &Value,
) -> io::Result<BindKey> {
    let m_hash = sha256_hex(matrices);
    let f_hash = sha256_hex(frontier);
    let manifest = json!([
        n,
        m,
        m_hash,
        matrices.len(),
        protocol,
        cutoff,
        effective_w,
        shard,
        f_hash,
        frontier.len(),
        policy
    ]);
    let bytes = serde_json::to_vec(&(sector, target_min, total, &manifest)).map_err(bad)?;
    Ok((sector.to_owned(), target_min, total, sha256_hex(&bytes), manifest))
}

pub struct Checkpoint {
    path: PathBuf,
    sectors: Sectors,
    last: Instant,
    dirty: bool,
    existed_on_open: bool,
}

fn temporary(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp.{}", std::process::id()));
    name.into()
}

impl Checkpoint {
    pub fn open(path: &Path, require_existing: bool) -> io::Result<Self> {
        let (sectors, existed_on_open) = match File::open(path) {
            Ok(file) => {
                let (version, map): (u32, Sectors) =
                    serde_json::from_reader(BufReader::new(file)).map_err(bad)?;
                if version != 1
                    || map.iter().any(|(name, (key, done))| {
                        name != &key.0 || done.keys().any(|&fid| fid >= key.2)
                    })
                {
                    return Err(bad("invalid checkpoint version, sector, or frontier ID"));
                }
                (map, true)
            }
            Err(e) if !require_existing && e.kind() == io::ErrorKind::NotFound => {
                (BTreeMap::new(), false)
            }
            Err(e) => return Err(e),
        };
        Ok(Self {
            path: path.into(),
            sectors,
            last: Instant::now(),
            dirty: !existed_on_open,
            existed_on_open,
        })
    }

    pub fn existed_on_open(&self) -> bool {
        self.existed_on_open
    }

    pub fn saved_target(&self, sector: &str) -> Option<u64> {
        self.sectors.get(sector).map(|(key, _)| key.1)
    }

    pub fn attach<S>(
        &mut self,
        key: &BindKey,
        decode: impl Fn(&Value) -> io::Result<S>,
    ) -> io::Result<BTreeMap<u32, S>> {
        if !self.sectors.contains_key(&key.0) {
            self.sectors
                .insert(key.0.clone(), (key.clone(), BTreeMap::new()));
            self.dirty = true;
        }
        let (saved, done) = &self.sectors[&key.0];
        if saved != key {
            return Err(bad(format!("checkpoint bind mismatch for sector {}", key.0)));
        }
        done.iter().map(|(&fid, v)| Ok((fid, decode(v)?))).collect()
    }

    pub fn commit(&mut self, sector: &str, fid: u32, stats: Value) -> io::Result<()> {
        let (key, done) = self
            .sectors
            .get_mut(sector)
            .ok_or_else(|| bad("unknown checkpoint sector"))?;
        if fid >= key.2 || done.contains_key(&fid) {
            return Err(bad("out-of-range or duplicate frontier completion"));
        }
        done.insert(fid, stats);
        self.dirty = true;
        Ok(())
    }

    pub fn flush(&mut self, force: bool) -> io::Result<()> {
        if !force && (!self.dirty || self.last.elapsed() < Duration::from_secs(15)) {
            return Ok(());
        }
        let bytes = serde_json::to_vec(&(1u32, &self.sectors)).map_err(bad)?;
        let tmp = temporary(&self.path);
        if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(&tmp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &self.path)?;
        let dir = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(dir)?.sync_all()?;
        self.dirty = false;
        self.last = Instant::now();
        Ok(())
    }
}

/// Shared handle passed through `SolverConfig` without adding lifetime parameters.
#[derive(Clone)]
pub struct CheckpointHandle {
    pub db: Arc<Mutex<Checkpoint>>,
    pub sector_key: String,
    pub protocol_token: String,
}

impl fmt::Debug for CheckpointHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheckpointHandle")
            .field("sector_key", &self.sector_key)
            .field("protocol_token", &self.protocol_token)
            .finish()
    }
}

/// Sticky-exhaustion frontier root reference counter (`Theorem W27-Ckpt.1`).
/// `release` returns `Some(total_stats)` iff the last live reference exits AND every donated piece
/// exhausted its local remainder with zero witness, timeout, node-cap, cancellation, or eviction!
pub struct Root<S> {
    live: AtomicUsize,
    parts: Mutex<(S, bool)>,
}

impl<S: Default> Root<S> {
    pub fn new(pending: bool) -> Self {
        Self {
            live: AtomicUsize::new(if pending { 1 } else { 0 }),
            parts: Mutex::new((S::default(), true)),
        }
    }

    /// Called by a live owner strictly BEFORE a donated `WorkTask` becomes visible in `injector`.
    pub fn reserve_child(&self) {
        self.live
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if n == 0 {
                    None
                } else {
                    n.checked_add(1)
                }
            })
            .expect("frontier reference overflow or donation after completion");
    }

    /// Returns `Some(total)` as the unique permission to commit this `fid` to the checkpoint.
    pub fn release(&self, part: S, exhausted: bool, merge: impl FnOnce(&mut S, S)) -> Option<S> {
        let mut acc = self.parts.lock().expect("frontier accumulator poisoned");
        merge(&mut acc.0, part);
        acc.1 &= exhausted;
        let old = self.live.fetch_sub(1, Ordering::AcqRel);
        assert!(old > 0, "duplicate frontier reference release");
        if old == 1 && acc.1 {
            Some(std::mem::take(&mut acc.0))
        } else {
            None
        }
    }
}

/// Async-signal-safe Linux x86_64 `SIGTERM` flag handler (`Cond W27-Ckpt-5`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod eviction {
    use std::ffi::c_void;
    use std::io;
    use std::sync::atomic::{AtomicBool, Ordering};

    static REQUESTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn mark(_: i32) {
        REQUESTED.store(true, Ordering::Relaxed);
    }

    extern "C" {
        #[link_name = "signal"]
        fn c_signal(sig: i32, handler: extern "C" fn(i32)) -> *mut c_void;
    }

    pub fn install() -> io::Result<()> {
        // Linux/x86_64 SIGTERM = 15, SIG_ERR = (handler pointer) -1.
        if unsafe { c_signal(15, mark) } as usize == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    #[inline(always)]
    pub fn requested() -> bool {
        REQUESTED.load(Ordering::Relaxed)
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub mod eviction {
    use std::io;

    pub fn install() -> io::Result<()> {
        Ok(())
    }

    #[inline(always)]
    pub fn requested() -> bool {
        false
    }
}

pub type Completion = (String, u32, Value);

/// Dedicated background coordinator loop draining completed frontier roots and flushing every
/// `>= 15s` or immediately on `term()` (`SIGTERM` eviction) without waiting for long `WorkTask`s.
pub fn serve(
    db: &mut Checkpoint,
    rx: mpsc::Receiver<Completion>,
    term: impl Fn() -> bool,
    cancel: impl Fn(),
    committed: impl Fn(&str),
) -> io::Result<bool> {
    let mut interrupted = false;
    loop {
        if term() && !interrupted {
            interrupted = true;
            cancel();
            while let Ok((sector, fid, stats)) = rx.try_recv() {
                db.commit(&sector, fid, stats)?;
                committed(&sector);
            }
            db.flush(true)?;
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok((sector, fid, stats)) => {
                db.commit(&sector, fid, stats)?;
                committed(&sector);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        db.flush(false)?;
    }
    db.flush(true)?;
    Ok(interrupted || term())
}

/// Helper to decode a checkpoint `SolverStats` JSON payload cleanly.
pub fn decode_solver_stats(v: &Value) -> io::Result<SolverStats> {
    serde_json::from_value(v.clone()).map_err(bad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            static SERIAL: AtomicUsize = AtomicUsize::new(0);
            loop {
                let id = SERIAL.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir()
                    .join(format!("w27-ckpt-{}-{id}", std::process::id()));
                match fs::create_dir(&p) {
                    Ok(()) => return Self(p),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn key(sector: &str, cutoff: i64, target_min: u64) -> BindKey {
        bind(
            8,
            2,
            b"ordered matrices",
            sector,
            "w25d-final",
            cutoff,
            4,
            None,
            target_min,
            3,
            b"ordered roots A B C",
            &json!(["fixture-v1", 7]),
        )
        .unwrap()
    }

    fn count(v: &Value) -> io::Result<u64> {
        v.as_u64().ok_or_else(|| bad("invalid node counter"))
    }

    fn add(sum: &mut u64, n: u64) {
        *sum = sum.checked_add(n).unwrap();
    }

    #[test]
    fn ckpt_evict_resume_zero_double_count_and_bind_mismatch() {
        let dir = TempDir::new();
        let path = dir.0.join("ckpt.json");

        // Attempt 1: commit fid 0, evict mid-fid 1 (partial piece discarded), flush.
        let mut db = Checkpoint::open(&path, false).unwrap();
        let k = key("X", 4, 64);
        let mut done = db.attach(&k, count).unwrap();
        assert!(done.is_empty());

        let r0 = Root::<u64>::new(true);
        r0.reserve_child();
        let out = thread::scope(|s| {
            let h1 = s.spawn(|| r0.release(10, true, add));
            let h2 = s.spawn(|| r0.release(20, true, add));
            [h1.join().unwrap(), h2.join().unwrap()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
        });
        assert_eq!(out, vec![30]);
        db.commit("X", 0, json!(30)).unwrap();
        done.insert(0, 30);

        // Partial fid 1 evicted (`exhausted = false` on second piece -> NEVER committed!).
        let r1 = Root::<u64>::new(true);
        r1.reserve_child();
        assert!(r1.release(11, true, add).is_none());
        assert!(r1.release(5, false, add).is_none());
        db.flush(true).unwrap();

        // Leave an orphan `.tmp` file to verify Cond W27-Ckpt-4 crash atomicity.
        fs::write(dir.0.join("ckpt.json.tmp.999999"), b"{corrupt").unwrap();

        // Attempt 2: reopen with require_existing=true, verify bind mismatch rejected.
        let mut db2 = Checkpoint::open(&path, true).unwrap();
        assert_eq!(db2.saved_target("X"), Some(64));
        assert!(db2.attach(&key("X", 5, 64), count).is_err());

        let done2 = db2.attach(&k, count).unwrap();
        assert_eq!(done2.len(), 1);
        assert_eq!(done2[&0], 30);

        // Replay fid 1 and fid 2 to completion.
        let r1b = Root::<u64>::new(true);
        assert_eq!(r1b.release(24, true, add), Some(24));
        db2.commit("X", 1, json!(24)).unwrap();
        let r2 = Root::<u64>::new(true);
        assert_eq!(r2.release(13, true, add), Some(13));
        db2.commit("X", 2, json!(13)).unwrap();
        db2.flush(true).unwrap();

        let mut db3 = Checkpoint::open(&path, true).unwrap();
        let done3 = db3.attach(&k, count).unwrap();
        let total: u64 = done3.values().sum();
        assert_eq!(total, 67);
    }

    #[test]
    fn ckpt_one_task_witness_never_commits_excluded() {
        let r = Root::<u64>::new(true);
        // Single task finds witness -> exhausted = false -> release MUST return None!
        assert!(r.release(42, false, add).is_none());
    }
}
