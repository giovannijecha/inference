//! Lazy disk-backed Per-Layer Embedding (PLE) n-gram hash table (`pread` /
//! `seek_read`, bounded direct-mapped row cache, and parallel NVMe miss fetch)
//! plus rollback-capable token history.

use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
};

use super::config::PleConfig;
use crate::{
    Error, Result,
    cpu::{math::f32_at, projection::iq::dequantize_iq4_nl_row},
    format::gguf::lazy::LazyTensor,
    ops::WeightType,
};

/// Direct-mapped hot PLE row cache (`65,536` slots × `144 B` ≈ `9.4 MiB`, lazily allocated).
const PLE_CACHE_SLOTS: usize = 65_536;
const PLE_IO_WORKERS: usize = 8;

/// Sliding token history for causal n-gram hashing (`_shift_right_ignore_eos`).
#[derive(Clone, Debug)]
pub(crate) struct PleTokenHistory {
    eos: u32,
    prev: [u32; 2],
    len: usize,
}

impl PleTokenHistory {
    pub(crate) fn new(eos: u32) -> Self {
        Self {
            eos,
            prev: [eos, eos],
            len: 0,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn reset(&mut self) {
        self.prev = [self.eos, self.eos];
        self.len = 0;
    }

    #[allow(dead_code)]
    pub(crate) fn snapshot(&self) -> ([u32; 2], usize) {
        (self.prev, self.len)
    }

    #[allow(dead_code)]
    pub(crate) fn restore(&mut self, snap: ([u32; 2], usize)) {
        self.prev = snap.0;
        self.len = snap.1;
    }

    /// Computes `[t_curr, t_prev1, t_prev2]` for each token in `tokens`,
    /// resetting previous positions to `eos` across sequence boundaries or any `eos` token.
    pub(crate) fn advance_ngrams(&mut self, tokens: &[u32]) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let p1 = if self.len >= 1 && self.prev[0] != self.eos {
                self.prev[0]
            } else {
                self.eos
            };
            let p2 = if self.len >= 2 && p1 != self.eos && self.prev[1] != self.eos {
                self.prev[1]
            } else {
                self.eos
            };
            out.push([tok, p1, p2]);
            if tok == self.eos {
                self.prev = [self.eos, self.eos];
            } else {
                self.prev = [tok, p1];
            }
            self.len += 1;
        }
        out
    }
}

struct PleRowCache {
    tags: Vec<u32>,
    data: Vec<u8>,
    row_bytes: usize,
}

impl PleRowCache {
    fn new(row_bytes: usize) -> Self {
        Self {
            tags: vec![u32::MAX; PLE_CACHE_SLOTS],
            data: vec![0_u8; PLE_CACHE_SLOTS * row_bytes],
            row_bytes,
        }
    }

    #[inline]
    fn slot(row: usize) -> usize {
        let x = (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((x ^ (x >> 32)) as usize) & (PLE_CACHE_SLOTS - 1)
    }

    #[inline]
    fn get(&self, row: usize) -> Option<&[u8]> {
        let s = Self::slot(row);
        if self.tags[s] == row as u32 {
            let off = s * self.row_bytes;
            Some(&self.data[off..off + self.row_bytes])
        } else {
            None
        }
    }

    #[inline]
    fn insert(&mut self, row: usize, raw: &[u8]) {
        let s = Self::slot(row);
        self.tags[s] = row as u32;
        let off = s * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(raw);
    }
}

struct IoJob {
    rows: Vec<usize>,
    out: Vec<u8>,
    results: Vec<Result<()>>,
    remaining: usize,
    epoch: u64,
    shutdown: bool,
}

struct PleIoPool {
    shared: Arc<(Mutex<IoJob>, Condvar, Condvar)>,
    handles: Vec<JoinHandle<()>>,
}

impl PleIoPool {
    fn new(storage: LazyTensor, row_bytes: usize, workers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(IoJob {
                rows: Vec::new(),
                out: Vec::new(),
                results: Vec::new(),
                remaining: 0,
                epoch: 0,
                shutdown: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(workers);
        for wid in 0..workers {
            let st = storage.reopen_random_access();
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("ple-io-{wid}"))
                .spawn(move || {
                    let mut seen_epoch = 0_u64;
                    let mut local_buf = vec![0_u8; row_bytes];
                    loop {
                        let my_rows: Vec<(usize, usize)> = {
                            let (lock, start_cv, _) = &*sh;
                            let mut job = lock.lock().expect("ple io lock");
                            while !job.shutdown && job.epoch == seen_epoch {
                                job = start_cv.wait(job).expect("ple io wait");
                            }
                            if job.shutdown {
                                break;
                            }
                            seen_epoch = job.epoch;
                            let n = job.rows.len();
                            let chunk = n.div_ceil(workers);
                            let lo = (wid * chunk).min(n);
                            let hi = (lo + chunk).min(n);
                            (lo..hi).map(|i| (i, job.rows[i])).collect()
                        };
                        let mut fetched: Vec<(usize, Vec<u8>)> = Vec::with_capacity(my_rows.len());
                        let mut err: Result<()> = Ok(());
                        for (idx, row) in my_rows {
                            if let Err(e) = st.read_row_bytes(row, &mut local_buf) {
                                err = Err(e);
                                break;
                            }
                            fetched.push((idx, local_buf.clone()));
                        }
                        let (lock, _, done_cv) = &*sh;
                        let mut job = lock.lock().expect("ple io lock");
                        if err.is_ok() {
                            for (idx, bytes) in fetched {
                                let off = idx * row_bytes;
                                job.out[off..off + row_bytes].copy_from_slice(&bytes);
                            }
                        } else {
                            job.results[wid] = err;
                        }
                        job.remaining -= 1;
                        if job.remaining == 0 {
                            done_cv.notify_one();
                        }
                    }
                })
                .ok();
            if let Some(handle) = h {
                handles.push(handle);
            }
        }
        Self { shared, handles }
    }

    fn fetch_rows(&self, rows: &[usize], row_bytes: usize) -> Result<Vec<u8>> {
        let workers = self.handles.len();
        let (lock, start_cv, done_cv) = &*self.shared;
        let mut job = lock.lock().expect("ple io lock");
        job.rows.clear();
        job.rows.extend_from_slice(rows);
        job.out.resize(rows.len() * row_bytes, 0);
        job.results = (0..workers).map(|_| Ok(())).collect();
        job.remaining = workers;
        job.epoch += 1;
        start_cv.notify_all();
        while job.remaining > 0 {
            job = done_cv.wait(job).expect("ple io done wait");
        }
        for r in std::mem::take(&mut job.results) {
            r?;
        }
        Ok(std::mem::take(&mut job.out))
    }
}

impl Drop for PleIoPool {
    fn drop(&mut self) {
        {
            let (lock, start_cv, _) = &*self.shared;
            if let Ok(mut job) = lock.lock() {
                job.shutdown = true;
                start_cv.notify_all();
            }
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

struct PleRuntime {
    cache: PleRowCache,
    pool: Option<PleIoPool>,
}

/// Disk-backed PLE embedding table (`pread`/`seek_read`, bounded direct-mapped
/// RAM row cache + parallel NVMe miss fetch).
pub(crate) struct PleTable {
    pub(crate) config: PleConfig,
    storage: LazyTensor,
    row_bytes: usize,
    runtime: Mutex<Option<PleRuntime>>,
}

impl PleTable {
    pub(crate) fn from_lazy(config: PleConfig, tensor: LazyTensor) -> Result<Self> {
        let kind = tensor.kind();
        if !matches!(kind, WeightType::Iq4Nl | WeightType::F32) {
            return Err(Error::unsupported(format!(
                "unsupported PLE embedding table type {kind:?}"
            )));
        }
        let row_bytes = kind
            .row_bytes(config.head_dim)
            .ok_or_else(|| Error::invalid("invalid PLE row width"))?;
        Ok(Self {
            config,
            storage: tensor,
            row_bytes,
            runtime: Mutex::new(None),
        })
    }

    /// Reads and dequantizes the `total_heads` hashed n-gram embeddings for every
    /// token in `tokens` into `dst` (`[tokens.len(), config.embed_width()]`).
    pub(crate) fn lookup_batch(
        &self,
        history: &mut PleTokenHistory,
        tokens: &[u32],
        dst: &mut [f32],
    ) -> Result<()> {
        let cfg = &self.config;
        let width = cfg.embed_width();
        let hd = cfg.head_dim;
        if dst.len() < tokens.len() * width {
            return Err(Error::invalid("PLE output buffer too small"));
        }
        let ngrams = history.advance_ngrams(tokens);
        let total_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let m0 = cfg.multipliers[0];
        let m1 = cfg.multipliers[1];
        let m2 = cfg.multipliers[2];

        let mut row_ids = Vec::with_capacity(ngrams.len() * total_heads);
        for &[t0, t1, t2] in &ngrams {
            let mix2 = (u64::from(t0).wrapping_mul(m0)) ^ (u64::from(t1).wrapping_mul(m1));
            let mix3 = mix2 ^ (u64::from(t2).wrapping_mul(m2));
            for n in 2..=cfg.ngram_size {
                let mixed = if n == 2 { mix2 } else { mix3 };
                for h in 0..cfg.heads_per_ngram {
                    let head_idx = (n - 2) * cfg.heads_per_ngram + h;
                    let vocab_sz = cfg.head_vocab_sizes[head_idx];
                    let row_idx = ((mixed % vocab_sz) + cfg.head_offsets[head_idx]) as usize;
                    row_ids.push(row_idx);
                }
            }
        }

        let mut rt_guard = self
            .runtime
            .lock()
            .map_err(|_| Error::invalid("PLE runtime cache lock poisoned"))?;
        let rt = rt_guard.get_or_insert_with(|| PleRuntime {
            cache: PleRowCache::new(self.row_bytes),
            pool: None,
        });

        let kind = self.storage.kind();
        let mut miss_index: HashMap<usize, usize> = HashMap::new();
        let mut unique_misses: Vec<usize> = Vec::new();
        let mut miss_slots: Vec<(usize, usize)> = Vec::new();
        for (slot_i, &row_idx) in row_ids.iter().enumerate() {
            if let Some(hit) = rt.cache.get(row_idx) {
                let t = slot_i / total_heads;
                let head_idx = slot_i % total_heads;
                let slice = &mut dst[t * width + head_idx * hd..t * width + (head_idx + 1) * hd];
                decode_ple_row(kind, hit, slice)?;
            } else {
                let mi = *miss_index.entry(row_idx).or_insert_with(|| {
                    let idx = unique_misses.len();
                    unique_misses.push(row_idx);
                    idx
                });
                miss_slots.push((slot_i, mi));
            }
        }

        if unique_misses.is_empty() {
            return Ok(());
        }

        let miss_bytes = if unique_misses.len() == 1 {
            let mut raw = vec![0_u8; self.row_bytes];
            self.storage.read_row_bytes(unique_misses[0], &mut raw)?;
            raw
        } else {
            let pool = rt.pool.get_or_insert_with(|| {
                PleIoPool::new(self.storage.clone(), self.row_bytes, PLE_IO_WORKERS)
            });
            if pool.handles.is_empty() {
                let mut raw = vec![0_u8; unique_misses.len() * self.row_bytes];
                for (i, &row) in unique_misses.iter().enumerate() {
                    let off = i * self.row_bytes;
                    self.storage
                        .read_row_bytes(row, &mut raw[off..off + self.row_bytes])?;
                }
                raw
            } else {
                pool.fetch_rows(&unique_misses, self.row_bytes)?
            }
        };

        for (slot_i, mi) in miss_slots {
            let t = slot_i / total_heads;
            let head_idx = slot_i % total_heads;
            let slice = &mut dst[t * width + head_idx * hd..t * width + (head_idx + 1) * hd];
            let raw = &miss_bytes[mi * self.row_bytes..(mi + 1) * self.row_bytes];
            decode_ple_row(kind, raw, slice)?;
        }
        for (i, &row_idx) in unique_misses.iter().enumerate() {
            let off = i * self.row_bytes;
            rt.cache
                .insert(row_idx, &miss_bytes[off..off + self.row_bytes]);
        }
        Ok(())
    }
}

fn decode_ple_row(kind: WeightType, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    match kind {
        WeightType::Iq4Nl => dequantize_iq4_nl_row(raw, dst),
        WeightType::F32 => {
            for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *out = f32_at(chunk);
            }
        }
        _ => return Err(Error::unsupported("unsupported PLE embedding dtype")),
    }
    Ok(())
}
