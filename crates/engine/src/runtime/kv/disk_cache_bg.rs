//! Bounded streaming background writer for the persistent SSD prefix cache.
//!
//! Ensures disk hashing, `write_all`, `sync_data`, page-cache eviction, atomic
//! rename, and LRU eviction never block token generation or TTFT.

use super::{
    disk_cache::{CacheState, IndexedEntry, evict_to_budget},
    disk_cache_format::KvSliceSpec,
    disk_cache_io::{ActiveJob, BulkExtentWriter, FinishedEntry, IO_BUF_BYTES, OwnedWriteMeta},
};
use crate::Result;
use std::{
    fs, io,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
    },
    thread::{self, JoinHandle},
};

/// Maximum number of `IO_BUF_BYTES` (`8 MiB`) chunks buffered between producer
/// and background disk thread (`32 MiB` hard RAM ceiling).
pub(crate) const BG_CHANNEL_CHUNKS: usize = 4;

enum BgMsg {
    Start {
        id: [u8; 16],
        tmp_path: PathBuf,
        final_path: PathBuf,
        meta: Box<OwnedWriteMeta>,
    },
    Chunk(Vec<u8>),
    Commit,
    Abort,
    #[cfg(test)]
    Wait(mpsc::Sender<()>),
    Shutdown,
}

/// Dedicated single-thread background writer with bounded in-flight count (`1`)
/// and bounded channel buffer (`BG_CHANNEL_CHUNKS × 8 MiB`).
pub(crate) struct BackgroundWriter {
    tx: Option<SyncSender<BgMsg>>,
    handle: Option<JoinHandle<()>>,
    in_flight: Arc<AtomicBool>,
    state: Arc<Mutex<CacheState>>,
}

impl BackgroundWriter {
    pub(crate) fn start(state: Arc<Mutex<CacheState>>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<BgMsg>(BG_CHANNEL_CHUNKS);
        let in_flight = Arc::new(AtomicBool::new(false));
        let worker_state = Arc::clone(&state);
        let worker_flag = Arc::clone(&in_flight);
        let handle = thread::Builder::new()
            .name("inference-disk-cache".to_owned())
            .spawn(move || worker_loop(rx, worker_state, worker_flag))
            .ok();
        let tx = if handle.is_some() { Some(tx) } else { None };
        Self {
            tx,
            handle,
            in_flight,
            state,
        }
    }

    /// Tries to claim the single in-flight save slot without blocking.
    /// Returns `None` if a save is already running or the worker is unavailable.
    pub(crate) fn try_begin(
        &self,
        id: [u8; 16],
        tmp_path: PathBuf,
        final_path: PathBuf,
        meta: OwnedWriteMeta,
    ) -> Option<BgSaveSession> {
        let tx = self.tx.as_ref()?;
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            if let Ok(mut s) = self.state.lock() {
                s.stats.dropped_saves += 1;
            }
            return None;
        }
        if let Ok(mut s) = self.state.lock() {
            s.stats.pending_saves += 1;
        }
        if tx
            .send(BgMsg::Start {
                id,
                tmp_path,
                final_path,
                meta: Box::new(meta),
            })
            .is_err()
        {
            self.in_flight.store(false, Ordering::Release);
            if let Ok(mut s) = self.state.lock() {
                s.stats.pending_saves = s.stats.pending_saves.saturating_sub(1);
                s.stats.save_errors += 1;
            }
            return None;
        }
        Some(BgSaveSession {
            tx: tx.clone(),
            buf: Vec::with_capacity(IO_BUF_BYTES),
            finished: false,
        })
    }

    /// Blocks until any in-flight background save has completed.
    #[cfg(test)]
    pub(crate) fn wait_idle(&self) {
        if let Some(tx) = &self.tx {
            let (done_tx, done_rx) = mpsc::channel();
            if tx.send(BgMsg::Wait(done_tx)).is_ok() {
                let _ = done_rx.recv();
            }
        }
    }
}

impl Drop for BackgroundWriter {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(BgMsg::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Producer handle that batches writes into `IO_BUF_BYTES` chunks for the
/// background thread and commits or aborts cleanly.
pub(crate) struct BgSaveSession {
    tx: SyncSender<BgMsg>,
    buf: Vec<u8>,
    finished: bool,
}

impl BgSaveSession {
    pub(crate) fn push_bytes(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let room = IO_BUF_BYTES.saturating_sub(self.buf.len());
            if room == 0 {
                self.flush_buf()?;
                continue;
            }
            let take = room.min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.buf.len() >= IO_BUF_BYTES {
                self.flush_buf()?;
            }
        }
        Ok(())
    }

    fn flush_buf(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let chunk = std::mem::replace(&mut self.buf, Vec::with_capacity(IO_BUF_BYTES));
        self.tx
            .send(BgMsg::Chunk(chunk))
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "disk cache worker stopped"))
    }

    pub(crate) fn commit(mut self) -> io::Result<()> {
        self.flush_buf()?;
        self.finished = true;
        self.tx
            .send(BgMsg::Commit)
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "disk cache worker stopped"))
    }

    pub(crate) fn abort(mut self) {
        self.finished = true;
        self.buf.clear();
        let _ = self.tx.send(BgMsg::Abort);
    }
}

impl Drop for BgSaveSession {
    fn drop(&mut self) {
        if !self.finished {
            self.buf.clear();
            let _ = self.tx.send(BgMsg::Abort);
        }
    }
}

fn worker_loop(
    rx: mpsc::Receiver<BgMsg>,
    state: Arc<Mutex<CacheState>>,
    in_flight: Arc<AtomicBool>,
) {
    let mut active: Option<ActiveJob> = None;
    let mut job_failed = false;

    while let Ok(msg) = rx.recv() {
        match msg {
            BgMsg::Start {
                id,
                tmp_path,
                final_path,
                meta,
            } => {
                if let Some(prev) = active.take() {
                    let _ = fs::remove_file(&prev.tmp_path);
                }
                match ActiveJob::open(id, tmp_path.clone(), final_path, meta) {
                    Ok(job) => {
                        active = Some(job);
                        job_failed = false;
                    }
                    Err(err) => {
                        let _ = fs::remove_file(&tmp_path);
                        record_bg_error(&state, &err.to_string());
                        job_failed = true;
                    }
                }
            }
            BgMsg::Chunk(data) => {
                if let Some(job) = active.as_mut()
                    && let Err(err) = job.write_chunk(&data)
                {
                    let tmp = job.tmp_path.clone();
                    active = None;
                    let _ = fs::remove_file(&tmp);
                    record_bg_error(&state, &err.to_string());
                    job_failed = true;
                }
            }
            BgMsg::Commit => {
                if let Some(job) = active.take() {
                    let tmp = job.tmp_path.clone();
                    match job.finish() {
                        Ok(done) => commit_to_state(&state, done),
                        Err(err) => {
                            let _ = fs::remove_file(&tmp);
                            record_bg_error(&state, &err.to_string());
                        }
                    }
                } else if !job_failed {
                    record_bg_error(&state, "commit received without active job");
                }
                finish_in_flight(&state, &in_flight);
                job_failed = false;
            }
            BgMsg::Abort => {
                if let Some(job) = active.take() {
                    let _ = fs::remove_file(&job.tmp_path);
                }
                finish_in_flight(&state, &in_flight);
                job_failed = false;
            }
            #[cfg(test)]
            BgMsg::Wait(reply) => {
                let _ = reply.send(());
            }
            BgMsg::Shutdown => {
                if let Some(job) = active.take() {
                    let _ = fs::remove_file(&job.tmp_path);
                    finish_in_flight(&state, &in_flight);
                }
                break;
            }
        }
    }
}

fn commit_to_state(state: &Arc<Mutex<CacheState>>, done: FinishedEntry) {
    let Ok(mut s) = state.lock() else { return };
    s.clock += 1;
    let last_used = s.clock;
    if let Some(old) = s.entries.insert(
        done.id,
        IndexedEntry {
            id: done.id,
            path: done.path,
            bytes: done.bytes,
            last_used,
            header: done.header,
        },
    ) {
        s.total_bytes = s.total_bytes.saturating_sub(old.bytes);
    }
    s.total_bytes = s.total_bytes.saturating_add(done.bytes);
    s.stats.saves += 1;
    evict_to_budget(&mut s);
    s.stats.entries = s.entries.len();
    s.stats.total_bytes = s.total_bytes;
}

fn record_bg_error(state: &Arc<Mutex<CacheState>>, msg: &str) {
    if let Ok(mut s) = state.lock() {
        s.stats.save_errors += 1;
    }
    eprintln!("inference: background disk prefix cache save failed: {msg}");
}

fn finish_in_flight(state: &Arc<Mutex<CacheState>>, in_flight: &Arc<AtomicBool>) {
    if let Ok(mut s) = state.lock() {
        s.stats.pending_saves = s.stats.pending_saves.saturating_sub(1);
    }
    in_flight.store(false, Ordering::Release);
}

/// Runs `write_slices` into a bounded `BgSaveSession`, validating slice lengths
/// before committing asynchronously on the background thread.
pub(crate) fn stream_slices_to_bg(
    mut session: BgSaveSession,
    slices: &[KvSliceSpec],
    write_slices: impl FnOnce(&mut BulkExtentWriter<'_>) -> Result<()>,
) -> Result<bool> {
    let res = {
        let mut writer = BulkExtentWriter::new_bg(&mut session, slices);
        write_slices(&mut writer)?;
        writer.finish_bg()
    };
    match res {
        Ok(()) => Ok(session.commit().is_ok()),
        Err(err) => {
            session.abort();
            Err(err.into())
        }
    }
}
