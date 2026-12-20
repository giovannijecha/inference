//! Persistent SSD prefix cache snapshot & restore for LFM3 on CUDA.

use super::{Network, Workspace, mixer::State};
use crate::{
    ComputeProfile, Result,
    cuda::{
        Cuda,
        kv_disk::{
            append_device_buf, disk_key, load_device_buf, push_kv_specs, read_kv_slice, write_kv,
        },
    },
    ops::Ops,
    runtime::kv::{
        BLOCK_TOKENS, KvPrecision,
        disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceEntry, KvSliceSpec},
        disk_cache_io::{BulkExtentWriter, VerifiedExtentReader},
        disk_prefix::DiskPrefixState,
    },
};

const ARCH_TAG: u32 = 1;

impl Network<Cuda> {
    fn disk_key(
        &self,
        fingerprint: [u8; 32],
        profile: ComputeProfile,
        work: &Workspace<Cuda>,
    ) -> DiskPrefixKey {
        let prec = work
            .memories_ref()
            .iter()
            .find_map(|m| match m {
                State::Attention(kv) => Some(if kv.is_f16() {
                    KvPrecision::F16
                } else {
                    KvPrecision::F32
                }),
                State::Conv(_) => None,
            })
            .unwrap_or(KvPrecision::F16);
        disk_key(fingerprint, ARCH_TAG, prec, profile)
    }

    /// Captures ShortConv + sliding-window attention state at `pos`.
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
        for state in work.memories_ref() {
            match state {
                State::Conv(c) => append_device_buf(c.history_buf(), &mut payload)?,
                State::Attention(kv) if !kv.is_full() => {
                    append_device_buf(kv.keys_buf(), &mut payload)?;
                    append_device_buf(kv.values_buf(), &mut payload)?;
                }
                State::Attention(_) => {}
            }
        }
        Ok(Some(CheckpointRecord {
            token_pos: pos as u32,
            payload,
        }))
    }

    fn apply_disk_checkpoint(&self, work: &mut Workspace<Cuda>, payload: &[u8]) -> Result<bool> {
        let mut cursor = 0usize;
        for state in work.memories_mut() {
            match state {
                State::Conv(c) => {
                    if !load_device_buf(c.history_buf(), payload, &mut cursor)? {
                        return Ok(false);
                    }
                }
                State::Attention(kv) if !kv.is_full() => {
                    if !load_device_buf(kv.keys_buf(), payload, &mut cursor)?
                        || !load_device_buf(kv.values_buf(), payload, &mut cursor)?
                    {
                        return Ok(false);
                    }
                }
                State::Attention(_) => {}
            }
        }
        Ok(cursor == payload.len())
    }

    pub(crate) fn disk_state<'a>(
        &'a self,
        work: &'a mut Workspace<Cuda>,
    ) -> impl DiskPrefixState + 'a {
        LfmDisk { net: self, work }
    }
}

struct LfmDisk<'a> {
    net: &'a Network<Cuda>,
    work: &'a mut Workspace<Cuda>,
}

impl DiskPrefixState for LfmDisk<'_> {
    fn key(&self, fingerprint: [u8; 32], profile: ComputeProfile) -> Result<DiskPrefixKey> {
        Ok(self.net.disk_key(fingerprint, profile, self.work))
    }

    fn context(&self) -> usize {
        self.work.context_len()
    }

    fn describe(&self, tokens: usize) -> Result<Option<Vec<KvSliceSpec>>> {
        let mut specs = Vec::new();
        for (layer, state) in self.work.memories_ref().iter().enumerate() {
            if let State::Attention(kv) = state
                && kv.is_full()
            {
                push_kv_specs(kv, layer as u32, tokens, &mut specs);
            }
        }
        Ok(Some(specs))
    }

    fn write_slices(
        &self,
        tokens: usize,
        writer: &mut BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()> {
        for state in self.work.memories_ref() {
            if let State::Attention(kv) = state
                && kv.is_full()
            {
                write_kv(kv, tokens, writer, bounce)?;
            }
        }
        Ok(())
    }

    fn read_slice(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        let Some(State::Attention(kv)) = self.work.memories_ref().get(slice.spec.layer as usize)
        else {
            return Ok(false);
        };
        if !kv.is_full() {
            return Ok(false);
        }
        read_kv_slice(kv, slice, prefix_bytes, reader)
    }

    fn apply_checkpoint(&mut self, _pos: usize, payload: &[u8]) -> Result<bool> {
        self.net.apply_disk_checkpoint(self.work, payload)
    }

    fn invalidate_restore(&mut self) {
        for state in self.work.memories_mut() {
            if let State::Conv(history) = state {
                let _ = self.net.device.reset_conv(history);
            }
        }
    }
}
