//! Persistent SSD prefix cache snapshot & restore for Qwen4 (`qwen4exp`) on CUDA.

use super::{
    ops_cuda::CudaSparseKvStore,
    weights::Network,
    workspace::{LayerState, Workspace},
};
use crate::{
    ComputeProfile, Result,
    cuda::{
        Cuda,
        kv_disk::{
            CheckpointReader, append_device_buf, disk_key, push_paged_arena_specs,
            read_paged_arena_slice, write_paged_arena,
        },
    },
    ops::Ops,
    runtime::kv::{
        BLOCK_TOKENS, SparseKvTier,
        disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceEntry, KvSliceSpec},
        disk_cache_io::{BulkExtentWriter, VerifiedExtentReader},
        disk_prefix::DiskPrefixState,
    },
};

const TAG_TIERED_KV: u32 = 30;
const TAG_INDEXER_COMP_K: u32 = 31;
const MTP_SLICE_LAYER: u32 = 1000;

const ARCH_TAG: u32 = 4;

impl Network<Cuda> {
    pub(super) fn disk_key(
        &self,
        fingerprint: [u8; 32],
        profile: ComputeProfile,
        has_mtp: bool,
    ) -> DiskPrefixKey {
        let tier_off = match self.kv_tier() {
            SparseKvTier::Vram => 0,
            SparseKvTier::PinnedHost | SparseKvTier::SsdBacked => 100,
        };
        let mtp_off = if has_mtp { 200 } else { 0 };
        let mut namespace = crate::runtime::kv::sha256::Sha256::new();
        namespace.update(&fingerprint);
        namespace.update(&self.cuda_meta.execution_key);
        disk_key(
            namespace.finalize(),
            ARCH_TAG + tier_off + mtp_off,
            self.kv_precision(),
            profile,
        )
    }

    /// Captures compact recurrent/indexer-tail/PLE/MTP state at `pos` for partial suffix reuse.
    pub(crate) fn capture_disk_checkpoint(
        &self,
        work: &Workspace<Cuda>,
        pos: usize,
    ) -> Result<Option<CheckpointRecord>> {
        if pos == 0 || !pos.is_multiple_of(BLOCK_TOKENS) {
            return Ok(None);
        }
        let _guard = self.device.enter()?;
        let mut payload = Vec::new();
        for state in &work.states {
            match state {
                LayerState::DeltaNet(d) => {
                    append_device_buf(d.conv_buf(), &mut payload)?;
                    append_device_buf(d.recurrent_buf(), &mut payload)?;
                }
                LayerState::FullSparseGqa(s) => {
                    payload.extend_from_slice(&(s.indexer.len as u32).to_le_bytes());
                    append_device_buf(&s.indexer.tail_k, &mut payload)?;
                }
            }
        }
        for buf in work.ple_conv_states.iter().flatten() {
            append_device_buf(buf, &mut payload)?;
        }
        if let Some(hist) = &work.ple_history {
            let (prev, len) = hist.snapshot();
            payload.extend_from_slice(&prev[0].to_le_bytes());
            payload.extend_from_slice(&prev[1].to_le_bytes());
            payload.extend_from_slice(&(len as u64).to_le_bytes());
        }
        if let Some(ms) = &work.mtp {
            let (position, synced) = ms.progress.cursor();
            payload.extend_from_slice(&(position as u64).to_le_bytes());
            payload.push(u8::from(synced));
            payload.extend_from_slice(&(ms.attn_state.indexer.len as u32).to_le_bytes());
            append_device_buf(&ms.attn_state.indexer.tail_k, &mut payload)?;
            append_device_buf(&ms.last_trunk_hyper, &mut payload)?;
        }
        Ok(Some(CheckpointRecord {
            token_pos: pos as u32,
            payload,
        }))
    }

    fn apply_disk_checkpoint(
        &self,
        work: &mut Workspace<Cuda>,
        pos: usize,
        payload: &[u8],
    ) -> Result<bool> {
        let mut reader = CheckpointReader::new(payload);
        for state in &mut work.states {
            match state {
                LayerState::DeltaNet(d) => {
                    if !reader.device(d.conv_buf())? || !reader.device(d.recurrent_buf())? {
                        return Ok(false);
                    }
                }
                LayerState::FullSparseGqa(s) => {
                    let Some(len) = reader.u32() else {
                        return Ok(false);
                    };
                    if len as usize != pos || !reader.device(&s.indexer.tail_k)? {
                        return Ok(false);
                    }
                    s.indexer.len = len as usize;
                }
            }
        }
        for opt in &mut work.ple_conv_states {
            if let Some(buf) = opt
                && !reader.device(buf)?
            {
                return Ok(false);
            }
        }
        if let Some(hist) = &mut work.ple_history {
            let (Some(p0), Some(p1), Some(len)) = (reader.u32(), reader.u32(), reader.u64()) else {
                return Ok(false);
            };
            if len as usize != pos {
                return Ok(false);
            }
            hist.restore(([p0, p1], len as usize));
        }
        if let Some(ms) = &mut work.mtp {
            let (Some(mtp_pos), Some(synced), Some(idx_len)) =
                (reader.u64(), reader.bytes(1), reader.u32())
            else {
                return Ok(false);
            };
            if !reader.device(&ms.attn_state.indexer.tail_k)?
                || !reader.device(&ms.last_trunk_hyper)?
            {
                return Ok(false);
            }
            ms.progress.resume(mtp_pos as usize, synced[0] != 0);
            ms.attn_state.indexer.len = idx_len as usize;
        }
        Ok(reader.finished())
    }

    pub(crate) fn disk_state<'a>(
        &'a self,
        work: &'a mut Workspace<Cuda>,
    ) -> impl DiskPrefixState + 'a {
        QwenDisk { net: self, work }
    }
}

struct QwenDisk<'a> {
    net: &'a Network<Cuda>,
    work: &'a mut Workspace<Cuda>,
}

fn push_sparse_specs(
    layer: u32,
    state: &super::ops_cuda::CudaSparseAttnState,
    blocks: usize,
    tokens: usize,
    out: &mut Vec<KvSliceSpec>,
) {
    match &state.store {
        CudaSparseKvStore::Vram { arena, .. } => push_paged_arena_specs(arena, layer, blocks, out),
        CudaSparseKvStore::Tiered(t) => out.push(KvSliceSpec {
            tag: TAG_TIERED_KV,
            layer,
            unit_bytes: t.block_bytes() as u64,
            units_total: blocks as u32,
        }),
    }
    let cr = state.indexer.config.compress_ratio;
    let elem_bytes = if state.indexer.comp_k_f16 { 2u64 } else { 4u64 };
    out.push(KvSliceSpec {
        tag: TAG_INDEXER_COMP_K,
        layer,
        unit_bytes: state.indexer.config.head_dim as u64 * elem_bytes,
        units_total: (tokens / cr) as u32,
    });
}

fn write_sparse(
    state: &super::ops_cuda::CudaSparseAttnState,
    blocks: usize,
    tokens: usize,
    writer: &mut BulkExtentWriter<'_>,
    bounce: &mut [u8],
) -> Result<()> {
    match &state.store {
        CudaSparseKvStore::Vram { arena, .. } => write_paged_arena(arena, blocks, writer, bounce)?,
        CudaSparseKvStore::Tiered(t) => t.stream_blocks_to_writer(blocks, writer, bounce)?,
    }
    let cr = state.indexer.config.compress_ratio;
    let elem_bytes = if state.indexer.comp_k_f16 { 2 } else { 4 };
    let comp_bytes = (tokens / cr) * state.indexer.config.head_dim * elem_bytes;
    state
        .indexer
        .comp_k
        .stream_to_writer(comp_bytes, writer, bounce)
}

impl DiskPrefixState for QwenDisk<'_> {
    fn key(&self, fingerprint: [u8; 32], profile: ComputeProfile) -> Result<DiskPrefixKey> {
        Ok(self
            .net
            .disk_key(fingerprint, profile, self.work.mtp.is_some()))
    }

    fn context(&self) -> usize {
        self.work.context
    }

    fn describe(&self, tokens: usize) -> Result<Option<Vec<KvSliceSpec>>> {
        let blocks = tokens / BLOCK_TOKENS;
        let mut specs = Vec::new();
        for (layer, state) in self.work.states.iter().enumerate() {
            if let LayerState::FullSparseGqa(s) = state {
                push_sparse_specs(layer as u32, s, blocks, tokens, &mut specs);
            }
        }
        if let Some(ms) = &self.work.mtp {
            push_sparse_specs(MTP_SLICE_LAYER, &ms.attn_state, blocks, tokens, &mut specs);
        }
        Ok(Some(specs))
    }

    fn write_slices(
        &self,
        tokens: usize,
        writer: &mut BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()> {
        let blocks = tokens / BLOCK_TOKENS;
        for state in &self.work.states {
            if let LayerState::FullSparseGqa(s) = state {
                write_sparse(s, blocks, tokens, writer, bounce)?;
            }
        }
        if let Some(ms) = &self.work.mtp {
            write_sparse(&ms.attn_state, blocks, tokens, writer, bounce)?;
        }
        Ok(())
    }

    fn read_slice(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        let state = if slice.spec.layer == MTP_SLICE_LAYER {
            let Some(ms) = self.work.mtp.as_mut() else {
                return Ok(false);
            };
            &mut ms.attn_state
        } else {
            let Some(LayerState::FullSparseGqa(s)) =
                self.work.states.get_mut(slice.spec.layer as usize)
            else {
                return Ok(false);
            };
            s
        };
        if slice.spec.tag == TAG_INDEXER_COMP_K {
            state
                .indexer
                .comp_k
                .stream_from_reader(slice, prefix_bytes, reader)
        } else {
            match &mut state.store {
                CudaSparseKvStore::Vram { arena, .. } => {
                    read_paged_arena_slice(arena, slice, prefix_bytes, reader)
                }
                CudaSparseKvStore::Tiered(t) if slice.spec.tag == TAG_TIERED_KV => {
                    t.stream_blocks_from_reader(slice, prefix_bytes, reader)
                }
                _ => Ok(false),
            }
        }
    }

    fn apply_checkpoint(&mut self, pos: usize, payload: &[u8]) -> Result<bool> {
        self.net.apply_disk_checkpoint(self.work, pos, payload)
    }

    fn invalidate_restore(&mut self) {
        let _ = self.net.reset_workspace(self.work);
    }
}
