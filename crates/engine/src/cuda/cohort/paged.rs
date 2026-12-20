//! Validate and stage independent decode lanes. Adapter-specific tables
//! are allocated after the global map and share its lane capacity.
use super::{
    buffers::{DecodeBuffers, MAX_PAGED_BATCH},
    upload_block_table, upload_positions,
};
use crate::{
    DecodeMode, Error, Result,
    cuda::{
        Cuda,
        device::{buffer::Buffer, graph::Graph},
    },
    ops::{Heads, Ops},
};
use std::collections::HashMap;

pub(crate) struct DecodeShape {
    count: usize,
    pub blocks: usize,
    pub longest: usize,
}

impl DecodeShape {
    pub fn prepare<W>(
        tokens: &[u32],
        modes: &[DecodeMode],
        outputs: &[&mut [f32]],
        lanes: &mut [&mut W],
        minimum: usize,
        mut prepare: impl FnMut(usize, &mut W) -> Result<(usize, usize)>,
    ) -> Result<Self> {
        let count = tokens.len();
        if !(minimum..=MAX_PAGED_BATCH).contains(&count)
            || lanes.len() != count
            || outputs.len() != count
            || modes.len() != count
        {
            return Err(Error::invalid("invalid paged decode shape"));
        }
        let mut shape = Self {
            count,
            blocks: 1,
            longest: 1,
        };
        for (index, lane) in lanes.iter_mut().enumerate() {
            let (len, blocks) = prepare(index, lane)?;
            shape.blocks = shape.blocks.max(blocks);
            shape.longest = shape.longest.max(len);
        }
        Ok(shape)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct BatchGraphKey {
    pub(crate) count: usize,
    pub(crate) splits: usize,
    pub(crate) max_blocks: usize,
    pub(crate) greedy: bool,
    pub(crate) scratch_id: u64,
    pub(crate) pool_id: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct BatchGraphStats {
    pub(crate) captures: u64,
    pub(crate) replays: u64,
}

pub(crate) struct PagedBatch<T> {
    // Declared first so captured executables drop strictly before `shared` and `block_tables`.
    graphs: HashMap<BatchGraphKey, Option<Graph>>,
    pub(crate) graph_stats: BatchGraphStats,
    pub max_batch: usize,
    pub max_blocks: usize,
    pub shared: DecodeBuffers,
    pub block_tables: Buffer,
    pub extra: T,
}

impl<T> PagedBatch<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn acquire<'a>(
        slot: &'a mut Option<Self>,
        device: &Cuda,
        heads: Heads,
        vocab: usize,
        shape: &DecodeShape,
        floor: (usize, usize),
        fits: impl FnOnce(&T) -> bool,
        extra: impl FnOnce(usize) -> Result<T>,
    ) -> Result<&'a mut Self> {
        if slot.as_ref().is_none_or(|a| {
            a.max_batch < shape.count || a.max_blocks < shape.blocks || !fits(&a.extra)
        }) {
            let max_batch = shape.count.max(floor.0);
            let max_blocks = shape.blocks.next_power_of_two().max(floor.1);
            let (shared, (block_tables, extra)) =
                DecodeBuffers::new_with(device, max_batch, heads, vocab, || {
                    let blocks = device.allocate(max_batch * max_blocks, true)?;
                    Ok((blocks, extra(max_batch)?))
                })?;
            *slot = Some(Self {
                graphs: HashMap::new(),
                graph_stats: BatchGraphStats::default(),
                max_batch,
                max_blocks,
                shared,
                block_tables,
                extra,
            });
        }
        Ok(slot.as_mut().expect("allocated decode buffers"))
    }

    pub fn stage<'a>(
        &self,
        positions: impl Iterator<Item = usize>,
        blocks: impl ExactSizeIterator<Item = &'a [u32]>,
    ) -> Result<()> {
        upload_positions(
            positions,
            &self.shared.seq_ids,
            &self.shared.positions,
            &self.shared.seq_lens,
        )?;
        upload_block_table(blocks, self.max_blocks, &self.block_tables)
    }

    /// Greedy reduction belongs inside a captured graph. Host readout and
    /// sampled selection run on every call, including replays.
    pub fn execute(
        &mut self,
        device: &Cuda,
        modes: &[DecodeMode],
        outputs: &mut [&mut [f32]],
        capture: Option<(usize, u64, u64)>,
        forward: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Vec<Option<u32>>> {
        let count = modes.len();
        let greedy = modes.iter().all(|m| *m == DecodeMode::Greedy);
        let run = |batch: &mut Self| {
            forward(batch)?;
            if greedy {
                batch.shared.output.select(device, count)?;
            }
            Ok(())
        };
        if let Some((splits, scratch_id, pool_id)) = capture {
            // Drop any graphs captured against a previously replaced KV pool immediately.
            self.graphs.retain(|k, _| k.pool_id == pool_id);
            let key = BatchGraphKey {
                count,
                splits,
                max_blocks: self.max_blocks,
                greedy,
                scratch_id,
                pool_id,
            };
            let mut graph = self.graphs.remove(&key).flatten();
            let was_ready = graph.is_some();
            let result = device.execute_schedule(&mut graph, || run(self));
            if result.is_ok()
                && let Some(g) = graph
            {
                if was_ready {
                    self.graph_stats.replays += 1;
                } else {
                    self.graph_stats.captures += 1;
                }
                self.graphs.insert(key, Some(g));
            }
            result?;
        } else {
            run(self)?;
        }
        self.shared.output.finish(device, modes, outputs)
    }

    #[cfg(test)]
    pub(crate) fn graph_count(&self) -> usize {
        self.graphs.values().filter(|g| g.is_some()).count()
    }
}
