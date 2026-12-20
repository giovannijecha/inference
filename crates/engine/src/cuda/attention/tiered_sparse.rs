//! Shared VRAM + pinned-host staging workspace for indexer-driven tiered sparse KV.
//! Keeps the compressed indexer (`comp_k`) resident in VRAM and gathers only the
//! indexer-selected block union into a compact shared VRAM staging arena (`~18 MiB`).

use std::{ffi::c_void, ptr, sync::Arc};

use super::tiered_store::BlockPlaneLayout;
pub(crate) use super::tiered_store::TieredSparseKv;

use crate::{
    Error, Result,
    cuda::{
        Cuda,
        attention::{paged::PagedKvArena, sparse_indexer::PagedSparseAttnArgs},
        device::{buffer::Buffer, context::Context},
        moe::transfer::PinnedBuffer,
    },
    ops::Heads,
    runtime::kv::{BLOCK_TOKENS, KvPrecision},
};

const CU_EVENT_DISABLE_TIMING: u32 = 2;

/// Fixed VRAM staging arena capacity in `B = 16`-token blocks (`8,192` blocks = `131,072`
/// tokens = `72 MiB` for Q4_0), shared across all sparse layers in a session.
pub(crate) const TIERED_STAGING_BLOCKS: usize = 8192;
/// Maximum prefill write span supported per `write_tokens` call (`256` blocks = `4,096` tok).
const MAX_WRITE_BLOCKS: usize = 256;

/// Shared VRAM + pinned-host staging workspace reused across all tiered sparse
/// layers in one session (`~18 MiB` VRAM total for Q4_0).
pub(crate) struct TieredStaging {
    context: Arc<Context>,
    heads: Heads,
    precision: KvPrecision,
    pub(super) layout: BlockPlaneLayout,
    pub(super) arena: PagedKvArena,
    pub(super) host_buf: PinnedBuffer,
    pub(super) meta_host: PinnedBuffer,
    pub(super) sel_host: PinnedBuffer,
    pub(super) sel_host_cap: usize,
    pub(super) dma_done: *mut c_void,
    pub(super) dma_armed: bool,
    pub(super) plane_host_off: [usize; 4],
    block_table: Buffer,
    orig_ids_dev: Buffer,
    write_pos_dev: Buffer,
    write_seq_dev: Buffer,
    write_bt_dev: Buffer,
    host_write_pos: Vec<u32>,
    pub(super) host_sel_blocks: Vec<u32>,
    pub(super) host_sel_counts: Vec<u32>,
    seen_mark: Vec<u32>,
    seen_epoch: u32,
    union_blocks: Vec<u32>,
    scratch_block: Vec<u8>,
}

// SAFETY: `dma_done` is a CUDA event handle owned exclusively by `TieredStaging`.
unsafe impl Send for TieredStaging {}

impl Drop for TieredStaging {
    fn drop(&mut self) {
        if !self.dma_done.is_null() {
            // SAFETY: event was created with `event_create` on `self.context`.
            let _ = unsafe { (self.context.api.event_destroy)(self.dma_done) };
        }
    }
}

impl TieredStaging {
    pub(crate) fn allocate(cuda: &Cuda, heads: Heads, precision: KvPrecision) -> Result<Self> {
        let layout = BlockPlaneLayout::new(heads, precision)?;
        let arena = PagedKvArena::allocate(cuda, TIERED_STAGING_BLOCKS, heads, precision)?;
        let mut plane_host_off = [0_usize; 4];
        let mut cursor = 0_usize;
        for (p, off) in plane_host_off
            .iter_mut()
            .enumerate()
            .take(layout.num_planes)
        {
            *off = cursor;
            cursor += TIERED_STAGING_BLOCKS * layout.planes[p];
        }
        let host_buf = PinnedBuffer::new(&cuda.context, cursor)?;
        let meta_host = PinnedBuffer::new(&cuda.context, TIERED_STAGING_BLOCKS * 4)?;
        let sel_host_cap = 65_536;
        let sel_host = PinnedBuffer::new(&cuda.context, sel_host_cap)?;
        let mut dma_done: *mut c_void = ptr::null_mut();
        // SAFETY: active context; creates timing-disabled event for async staging reuse.
        cuda.context.api.check(
            unsafe { (cuda.context.api.event_create)(&mut dma_done, CU_EVENT_DISABLE_TIMING) },
            "create tiered staging DMA event",
        )?;
        let block_table = cuda.allocate(TIERED_STAGING_BLOCKS, false)?;
        let orig_ids_dev = cuda.allocate(TIERED_STAGING_BLOCKS, false)?;
        let write_pos_dev = cuda.allocate(MAX_WRITE_BLOCKS * BLOCK_TOKENS, false)?;
        let write_seq_dev = cuda.allocate(MAX_WRITE_BLOCKS * BLOCK_TOKENS, true)?;
        let write_bt_dev = cuda.allocate(MAX_WRITE_BLOCKS, false)?;
        let id_bt: Vec<u32> = (0..MAX_WRITE_BLOCKS as u32).collect();
        write_bt_dev.upload_ids(&id_bt)?;
        Ok(Self {
            context: Arc::clone(&cuda.context),
            heads,
            precision,
            layout,
            arena,
            host_buf,
            meta_host,
            sel_host,
            sel_host_cap,
            dma_done,
            dma_armed: false,
            plane_host_off,
            block_table,
            orig_ids_dev,
            write_pos_dev,
            write_seq_dev,
            write_bt_dev,
            host_write_pos: Vec::with_capacity(2048),
            host_sel_blocks: Vec::new(),
            host_sel_counts: Vec::new(),
            seen_mark: Vec::new(),
            seen_epoch: 0,
            union_blocks: Vec::with_capacity(TIERED_STAGING_BLOCKS),
            scratch_block: vec![0_u8; layout.block_bytes],
        })
    }

    pub(crate) fn matches(&self, heads: Heads, precision: KvPrecision) -> bool {
        self.heads.query == heads.query
            && self.heads.kv == heads.kv
            && self.heads.width == heads.width
            && self.precision == precision
    }

    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        cuda: &Cuda,
        heads: Heads,
        precision: KvPrecision,
    ) -> Result<&'a mut Self> {
        if slot.as_ref().is_none_or(|s| !s.matches(heads, precision)) {
            *slot = Some(Self::allocate(cuda, heads, precision)?);
        }
        Ok(slot.as_mut().expect("tiered staging initialized"))
    }

    /// Ensures shared staging exists, writes `count` new K/V rows, and runs
    /// indexer-selected sparse attention with a single stream synchronization
    /// (coalescing write-plane D2H and indexer selection D2H before host gather,
    /// and submitting all H2D plane/index uploads asynchronously).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_write_and_attend(
        slot: &mut Option<Self>,
        cuda: &Cuda,
        kv: &mut TieredSparseKv,
        k_in: &Buffer,
        v_in: &Buffer,
        q: &Buffer,
        gate: Option<&Buffer>,
        output: &mut Buffer,
        selected_blocks: &Buffer,
        selected_counts: &Buffer,
        start_pos: usize,
        count: usize,
        top_blocks: usize,
        compress_ratio: usize,
        split_partials: Option<&mut Buffer>,
    ) -> Result<()> {
        let staging = Self::ensure(slot, cuda, kv.heads, kv.precision)?;
        let (b0, n_blk) = staging.queue_write_tokens(cuda, kv, k_in, v_in, start_pos, count)?;
        let sel_len = count * top_blocks;
        staging.queue_download_selected(cuda, selected_blocks, selected_counts, sel_len, count)?;
        staging.sync_stream(cuda)?;
        staging.commit_written_blocks(kv, b0, n_blk)?;
        staging.read_downloaded_selected(sel_len, count);
        staging.attend_from_host_selection(
            cuda,
            kv,
            q,
            gate,
            output,
            selected_blocks,
            selected_counts,
            start_pos,
            count,
            top_blocks,
            compress_ratio,
            split_partials,
        )
    }

    fn queue_write_tokens(
        &mut self,
        cuda: &Cuda,
        kv: &TieredSparseKv,
        k_in: &Buffer,
        v_in: &Buffer,
        start_pos: usize,
        count: usize,
    ) -> Result<(usize, usize)> {
        let b0 = start_pos / BLOCK_TOKENS;
        let b1 = (start_pos + count - 1) / BLOCK_TOKENS + 1;
        let n_blk = b1 - b0;
        if b1 > kv.num_blocks || n_blk > MAX_WRITE_BLOCKS {
            return Err(Error::invalid("tiered KV write exceeds block capacity"));
        }
        self.wait_host_free(cuda)?;
        if !start_pos.is_multiple_of(BLOCK_TOKENS) {
            kv.read_block(b0, &mut self.scratch_block)?;
            let mut src_off = 0_usize;
            for p in 0..self.layout.num_planes {
                let pb = self.layout.planes[p];
                self.host_buf
                    .as_mut_slice(self.plane_host_off[p], pb)
                    .copy_from_slice(&self.scratch_block[src_off..src_off + pb]);
                src_off += pb;
            }
            self.upload_staged_planes_async(cuda, 1)?;
        }
        let base_tok = b0 * BLOCK_TOKENS;
        self.host_write_pos.clear();
        self.host_write_pos
            .extend((start_pos..start_pos + count).map(|p| (p - base_tok) as u32));
        let write_pos_ptr = self.write_pos_dev.pointer();
        let wpos = std::mem::take(&mut self.host_write_pos);
        let up_res = self.upload_meta_u32_async(cuda, write_pos_ptr, &wpos);
        self.host_write_pos = wpos;
        up_res?;
        cuda.run_paged_kv_write(
            &mut self.arena,
            k_in,
            v_in,
            &self.write_seq_dev,
            &self.write_pos_dev,
            &self.write_bt_dev,
            MAX_WRITE_BLOCKS,
            count,
        )?;
        self.download_staged_planes_async(cuda, n_blk)?;
        Ok((b0, n_blk))
    }

    fn commit_written_blocks(
        &mut self,
        kv: &mut TieredSparseKv,
        b0: usize,
        n_blk: usize,
    ) -> Result<()> {
        for i in 0..n_blk {
            let mut dst_off = 0_usize;
            for p in 0..self.layout.num_planes {
                let pb = self.layout.planes[p];
                let h_off = self.plane_host_off[p] + i * pb;
                self.scratch_block[dst_off..dst_off + pb]
                    .copy_from_slice(self.host_buf.as_slice(h_off, pb));
                dst_off += pb;
            }
            kv.write_block(b0 + i, &self.scratch_block)?;
        }
        Ok(())
    }

    /// Writes `count` K/V rows at `start_pos..start_pos + count` into `kv` via
    /// the VRAM staging arena, preserving partial head blocks when unaligned.
    #[cfg(test)]
    pub(crate) fn write_tokens(
        &mut self,
        cuda: &Cuda,
        kv: &mut TieredSparseKv,
        k_in: &Buffer,
        v_in: &Buffer,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        let (b0, n_blk) = self.queue_write_tokens(cuda, kv, k_in, v_in, start_pos, count)?;
        self.sync_stream(cuda)?;
        self.commit_written_blocks(kv, b0, n_blk)
    }

    /// Gathers only the indexer-selected block union from `kv` into VRAM staging
    /// and executes exact sparse attention across `count` queries.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_selected(
        &mut self,
        cuda: &Cuda,
        kv: &TieredSparseKv,
        q: &Buffer,
        gate: Option<&Buffer>,
        output: &mut Buffer,
        selected_blocks: &Buffer,
        selected_counts: &Buffer,
        start_pos: usize,
        count: usize,
        top_blocks: usize,
        compress_ratio: usize,
        split_partials: Option<&mut Buffer>,
    ) -> Result<()> {
        let sel_len = count * top_blocks;
        self.queue_download_selected(cuda, selected_blocks, selected_counts, sel_len, count)?;
        self.sync_stream(cuda)?;
        self.read_downloaded_selected(sel_len, count);
        self.attend_from_host_selection(
            cuda,
            kv,
            q,
            gate,
            output,
            selected_blocks,
            selected_counts,
            start_pos,
            count,
            top_blocks,
            compress_ratio,
            split_partials,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_from_host_selection(
        &mut self,
        cuda: &Cuda,
        kv: &TieredSparseKv,
        q: &Buffer,
        gate: Option<&Buffer>,
        output: &mut Buffer,
        selected_blocks: &Buffer,
        selected_counts: &Buffer,
        start_pos: usize,
        count: usize,
        top_blocks: usize,
        compress_ratio: usize,
        mut split_partials: Option<&mut Buffer>,
    ) -> Result<()> {
        if self.block_table.len() < kv.num_blocks {
            self.block_table = cuda.allocate(kv.num_blocks, false)?;
        }
        if self.seen_mark.len() < kv.num_blocks {
            self.seen_mark.resize(kv.num_blocks, 0);
        }

        let qw = kv.heads.query_width();
        let mut off = 0_usize;
        while off < count {
            if off > 0 {
                self.wait_host_free(cuda)?;
            }
            let max_sub = if count == 1 {
                1
            } else {
                (count - off).min(256)
            };
            let sub =
                self.collect_union_greedy(off, max_sub, start_pos, top_blocks, compress_ratio)?;
            kv.gather_to_planes(
                &self.union_blocks,
                &mut self.host_buf,
                self.plane_host_off,
                &mut self.scratch_block,
            )?;
            let n_union = self.union_blocks.len();
            self.upload_staged_planes_async(cuda, n_union)?;
            let orig_ptr = self.orig_ids_dev.pointer();
            let ublks = std::mem::take(&mut self.union_blocks);
            let up_orig = self.upload_meta_u32_async(cuda, orig_ptr, &ublks);
            self.union_blocks = ublks;
            up_orig?;
            self.mark_host_busy(cuda)?;
            cuda.scatter_block_table(&mut self.block_table, &self.orig_ids_dev, n_union)?;

            let q_sub = q.slice_words(off * qw, sub * qw)?;
            let gate_sub = match gate {
                Some(g) => Some(g.slice_words(off * qw, sub * qw)?),
                None => None,
            };
            let mut out_sub = output.slice_words(off * qw, sub * qw)?;
            let sb_sub = selected_blocks.slice_words(off * top_blocks, sub * top_blocks)?;
            let sc_sub = selected_counts.slice_words(off, sub)?;
            cuda.run_paged_sparse_attention(
                &self.arena,
                PagedSparseAttnArgs {
                    q: &q_sub,
                    gate: gate_sub.as_ref(),
                    output: &mut out_sub,
                    block_table: &self.block_table,
                    selected_blocks: &sb_sub,
                    selected_counts: &sc_sub,
                    start_pos: start_pos + off,
                    count: sub,
                    top_blocks,
                    compress_ratio,
                    split_partials: split_partials.as_deref_mut(),
                },
            )?;
            off += sub;
        }
        Ok(())
    }

    fn collect_union_greedy(
        &mut self,
        off: usize,
        max_sub: usize,
        start_pos: usize,
        top_blocks: usize,
        compress_ratio: usize,
    ) -> Result<usize> {
        self.seen_epoch = self.seen_epoch.wrapping_add(1);
        if self.seen_epoch == 0 {
            self.seen_mark.fill(0);
            self.seen_epoch = 1;
        }
        let epoch = self.seen_epoch;
        self.union_blocks.clear();
        let sub_block_div =
            if compress_ratio <= BLOCK_TOKENS && BLOCK_TOKENS.is_multiple_of(compress_ratio) {
                Some(BLOCK_TOKENS / compress_ratio)
            } else {
                None
            };
        let mut accepted = 0_usize;
        for t in off..off + max_sub {
            let prev_len = self.union_blocks.len();
            let n_sel = self.host_sel_counts[t] as usize;
            let row = &self.host_sel_blocks[t * top_blocks..t * top_blocks + n_sel];
            if let Some(div) = sub_block_div {
                for &g in row {
                    let b = (g as usize) / div;
                    if self.seen_mark[b] != epoch {
                        self.seen_mark[b] = epoch;
                        self.union_blocks.push(b as u32);
                    }
                }
            } else {
                for &g in row {
                    let tok0 = g as usize * compress_ratio;
                    let tok1 = tok0 + compress_ratio - 1;
                    for b in (tok0 / BLOCK_TOKENS)..=(tok1 / BLOCK_TOKENS) {
                        if self.seen_mark[b] != epoch {
                            self.seen_mark[b] = epoch;
                            self.union_blocks.push(b as u32);
                        }
                    }
                }
            }
            let q_pos = start_pos + t;
            let tail_start = ((q_pos + 1) / compress_ratio) * compress_ratio;
            if tail_start <= q_pos {
                for b in (tail_start / BLOCK_TOKENS)..=(q_pos / BLOCK_TOKENS) {
                    if self.seen_mark[b] != epoch {
                        self.seen_mark[b] = epoch;
                        self.union_blocks.push(b as u32);
                    }
                }
            }
            if self.union_blocks.len() > TIERED_STAGING_BLOCKS {
                if accepted == 0 {
                    return Err(Error::unsupported(
                        "single query selected block count exceeds tiered staging capacity",
                    ));
                }
                self.union_blocks.truncate(prev_len);
                break;
            }
            accepted += 1;
        }
        Ok(accepted)
    }
}
