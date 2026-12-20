//! Persistent SSD prefix cache snapshot & restore for `inkling2_loop` on CUDA.

use super::{
    cuda_pool::{
        expected_conv_bytes, expected_window_kv_bytes, restore_conv_bytes, restore_window_kv_bytes,
        snapshot_conv_bytes, snapshot_window_kv_bytes,
    },
    weights::Network,
    workspace::CudaWorkspace,
};

use super::cuda_pool::SharedInklingPool;
use crate::{Error, cuda::kv_disk::CheckpointReader, ops::Ops};
use crate::{
    Result,
    cuda::{
        Cuda,
        attention::paged::PagedKvArena,
        kv_disk::{PageLayout, Paged},
    },
    runtime::kv::{KvPrecision, disk_prefix::DiskPrefixState},
};
use std::sync::Mutex;
impl Network<Cuda> {
    pub(crate) fn snapshot_disk_checkpoint(&self, work: &CudaWorkspace) -> Result<Vec<u8>> {
        if work.poisoned {
            return Err(Error::invalid(
                "cannot snapshot poisoned inkling CUDA workspace to disk cache",
            ));
        }
        let _guard = self.device.enter()?;
        let conv = snapshot_conv_bytes(work)?;
        let pool = work
            .pool
            .lock()
            .map_err(|_| Error::invalid("inkling pool lock"))?;
        let win = snapshot_window_kv_bytes(&pool.window.arenas, &work.window_blocks)?;
        let mut payload = Vec::with_capacity(8 + conv.len() + win.len());
        payload.extend_from_slice(&(conv.len() as u64).to_le_bytes());
        payload.extend_from_slice(&conv);
        payload.extend_from_slice(&win);
        Ok(payload)
    }

    pub(crate) fn disk_state<'a>(
        &'a self,
        work: &'a mut CudaWorkspace,
    ) -> impl DiskPrefixState + 'a {
        Paged(InklingDisk { net: self, work })
    }
}

struct InklingDisk<'a> {
    net: &'a Network<Cuda>,
    work: &'a mut CudaWorkspace,
}

impl PageLayout for InklingDisk<'_> {
    const TAG: u32 = 6;
    type Pool = SharedInklingPool;
    fn context(&self) -> usize {
        self.work.context
    }
    fn storage(&self) -> (&Mutex<Self::Pool>, &[u32]) {
        (&self.work.pool, &self.work.global_blocks)
    }
    fn arenas(pool: &Self::Pool) -> (&[PagedKvArena], KvPrecision) {
        (&pool.global.arenas, pool.global.precision)
    }
    fn snapshot(&self) -> Result<Vec<u8>> {
        self.net.snapshot_disk_checkpoint(self.work)
    }
    fn prepare(&mut self, pos: usize) -> Result<()> {
        self.work.release_graphs();
        if self.work.position > 0 || self.work.poisoned {
            self.work.reset();
        }
        self.work.ensure_global_blocks(pos)
    }
    fn restore(&mut self, payload: &[u8]) -> Result<bool> {
        let mut reader = CheckpointReader::new(payload);
        let Some(conv_len) = reader.u64().and_then(|n| usize::try_from(n).ok()) else {
            return Ok(false);
        };
        let Some(conv) = reader.bytes(conv_len) else {
            return Ok(false);
        };
        if conv.len() != expected_conv_bytes(self.work) {
            return Ok(false);
        }
        let win_bytes = reader.remaining();
        {
            let mut pool = self
                .work
                .pool
                .lock()
                .map_err(|_| Error::invalid("inkling pool lock"))?;
            if win_bytes.len()
                != expected_window_kv_bytes(&pool.window.arenas, &self.work.window_blocks)
            {
                return Ok(false);
            }
            restore_window_kv_bytes(&mut pool.window.arenas, &self.work.window_blocks, win_bytes)?;
        }
        restore_conv_bytes(self.work, conv)?;
        Ok(true)
    }

    fn complete(&mut self, pos: usize, tokens: &[u32]) {
        self.work.position = pos;
        self.work.tokens.extend_from_slice(&tokens[..pos]);
        self.work.last_disk_checkpoint = pos;
    }

    fn invalidate(&mut self) {
        self.work.reset();
    }
}
