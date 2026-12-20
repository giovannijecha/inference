//! Persistent slices for a block-mapped global attention stack.
//! The adapter provides its arena view and any synchronized non-global tail.
use super::{
    disk_key, push_paged_arenas_specs, read_paged_arena_blocks, write_paged_arenas_blocks,
};
use crate::{
    ComputeProfile, Error, Result,
    cuda::attention::paged::PagedKvArena,
    runtime::kv::{
        BLOCK_TOKENS, KvPrecision,
        disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceEntry, KvSliceSpec},
        disk_cache_io::{BulkExtentWriter, VerifiedExtentReader},
        disk_prefix::DiskPrefixState,
    },
};
use std::sync::Mutex;

pub(crate) trait PageLayout {
    const TAG: u32;
    type Pool;
    fn context(&self) -> usize;
    fn storage(&self) -> (&Mutex<Self::Pool>, &[u32]);
    fn arenas(pool: &Self::Pool) -> (&[PagedKvArena], KvPrecision);
    fn can_probe(&self) -> bool {
        true
    }
    fn prepare(&mut self, position: usize) -> Result<()>;
    fn snapshot(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn restore(&mut self, _data: &[u8]) -> Result<bool> {
        Ok(true)
    }
    fn complete(&mut self, _position: usize, _tokens: &[u32]) {}
    fn invalidate(&mut self) {}
}

pub(crate) struct Paged<T>(pub T);
impl<T: PageLayout> Paged<T> {
    fn access<R>(
        &self,
        op: impl FnOnce(&[PagedKvArena], KvPrecision, &[u32]) -> Result<R>,
    ) -> Result<R> {
        let (pool, blocks) = self.0.storage();
        let guard = pool
            .lock()
            .map_err(|_| Error::invalid("paged prefix pool lock"))?;
        let (arenas, precision) = T::arenas(&guard);
        op(arenas, precision, blocks)
    }
}

impl<T: PageLayout> DiskPrefixState for Paged<T> {
    fn key(&self, fingerprint: [u8; 32], profile: ComputeProfile) -> Result<DiskPrefixKey> {
        self.access(|_, precision, _| Ok(disk_key(fingerprint, T::TAG, precision, profile)))
    }
    fn context(&self) -> usize {
        self.0.context()
    }
    fn can_probe(&self) -> bool {
        self.0.can_probe()
    }
    fn describe(&self, tokens: usize) -> Result<Option<Vec<KvSliceSpec>>> {
        self.access(|arenas, _, blocks| {
            let count = tokens / BLOCK_TOKENS;
            if blocks.len() < count {
                return Ok(None);
            }
            let mut out = Vec::new();
            push_paged_arenas_specs(arenas, count, &mut out);
            Ok(Some(out))
        })
    }
    fn fallback_checkpoint(&self, pos: usize) -> Result<Option<CheckpointRecord>> {
        Ok(Some(CheckpointRecord {
            token_pos: pos as u32,
            payload: self.0.snapshot()?,
        }))
    }
    fn write_slices(
        &self,
        tokens: usize,
        writer: &mut BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()> {
        self.access(|arenas, _, blocks| {
            let range = blocks
                .get(..tokens / BLOCK_TOKENS)
                .ok_or_else(|| Error::invalid("incomplete page map"))?;
            write_paged_arenas_blocks(arenas, range, writer, bounce)
        })
    }
    fn prepare_restore(&mut self, pos: usize) -> Result<bool> {
        self.0.prepare(pos)?;
        Ok(true)
    }
    fn read_slice(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        self.access(|arenas, _, blocks| {
            let Some(arena) = arenas.get(slice.spec.layer as usize) else {
                return Ok(false);
            };
            read_paged_arena_blocks(arena, blocks, slice, prefix_bytes, reader)
        })
    }
    fn apply_checkpoint(&mut self, _pos: usize, payload: &[u8]) -> Result<bool> {
        self.0.restore(payload)
    }
    fn complete_restore(&mut self, pos: usize, tokens: &[u32]) {
        self.0.complete(pos, tokens)
    }
    fn invalidate_restore(&mut self) {
        self.0.invalidate()
    }
}
