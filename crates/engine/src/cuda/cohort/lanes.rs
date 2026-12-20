//! Shared cohort marshaling and output staging.
use crate::{
    DecodeMode, Result,
    cuda::{Cuda, device::buffer::Buffer},
    ops::Ops,
};

pub(crate) struct Lanes<'a, W> {
    pub works: Vec<&'a mut W>,
    pub tokens: Vec<u32>,
    pub positions: Vec<usize>,
    pub modes: Vec<DecodeMode>,
    pub outputs: Vec<&'a mut [f32]>,
}
impl<'a, W> Lanes<'a, W> {
    pub fn new(count: usize) -> Self {
        Self {
            works: Vec::with_capacity(count),
            tokens: Vec::with_capacity(count),
            positions: Vec::with_capacity(count),
            modes: Vec::with_capacity(count),
            outputs: Vec::with_capacity(count),
        }
    }
    pub fn push(
        &mut self,
        work: &'a mut W,
        token: u32,
        position: usize,
        mode: DecodeMode,
        output: &'a mut [f32],
    ) {
        self.works.push(work);
        self.tokens.push(token);
        self.positions.push(position);
        self.modes.push(mode);
        self.outputs.push(output);
    }
}

pub(crate) fn upload_positions(
    positions: impl Iterator<Item = usize>,
    ids: &Buffer,
    pos: &Buffer,
    lengths: &Buffer,
) -> Result<()> {
    let starts: Vec<_> = positions.map(|v| v as u32).collect();
    ids.upload_ids(&(0..starts.len() as u32).collect::<Vec<_>>())?;
    pos.upload_ids(&starts)?;
    lengths.upload_ids(&starts.iter().map(|&v| v + 1).collect::<Vec<_>>())
}

pub(crate) fn upload_block_table<'a>(
    lanes: impl ExactSizeIterator<Item = &'a [u32]>,
    stride: usize,
    target: &Buffer,
) -> Result<()> {
    let mut table = vec![0; lanes.len() * stride];
    for (row, blocks) in table.chunks_exact_mut(stride).zip(lanes) {
        row[..blocks.len()].copy_from_slice(blocks);
    }
    target.upload_ids(&table)
}

pub(crate) struct BatchOutput {
    pub logits: Buffer,
    partials: Buffer,
    selected: Buffer,
    row: <Cuda as Ops>::Logits,
    vocab: usize,
}
impl BatchOutput {
    pub fn new(cuda: &Cuda, max_batch: usize, vocab: usize) -> Result<Self> {
        let groups = vocab.div_ceil(512).max(1);
        Ok(Self {
            logits: cuda.allocate(max_batch * vocab, false)?,
            partials: cuda.allocate(max_batch * groups * 2, false)?,
            selected: cuda.allocate(max_batch * 2, false)?,
            row: cuda.logits_buffer(vocab)?,
            vocab,
        })
    }

    pub fn select(&mut self, device: &Cuda, count: usize) -> Result<()> {
        device.launch_batched_greedy(
            &self.logits,
            self.vocab,
            count,
            &mut self.partials,
            &mut self.selected,
        )
    }

    pub fn finish(
        &mut self,
        device: &Cuda,
        modes: &[DecodeMode],
        outputs: &mut [&mut [f32]],
    ) -> Result<Vec<Option<u32>>> {
        if modes.iter().all(|m| *m == DecodeMode::Greedy) {
            return device.read_batched_greedy(&self.selected, self.vocab, modes.len());
        }
        modes
            .iter()
            .zip(outputs)
            .enumerate()
            .map(|(lane, (&mode, out))| {
                device.finish_batched_logits_row(
                    &self.logits,
                    lane,
                    self.vocab,
                    &mut self.row,
                    out,
                    mode,
                )
            })
            .collect()
    }
}
