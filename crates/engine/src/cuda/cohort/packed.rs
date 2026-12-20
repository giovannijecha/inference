//! Ragged prefill lanes packed in token order with independent positions.
use crate::{
    DecodeMode, Error, Result,
    cuda::{Cuda, device::buffer::Buffer},
    ops::{Batch, Ops},
};
pub(crate) struct Packed<'a, W> {
    pub tokens: Vec<u32>,
    pub lanes: Vec<u32>,
    pub positions: Vec<u32>,
    pub lengths: Vec<usize>,
    pub starts: Vec<usize>,
    pub works: Vec<&'a mut W>,
    pub finish: Vec<bool>,
    pub outputs: Vec<&'a mut [f32]>,
    pub modes: Vec<DecodeMode>,
}
impl<'a, W> Packed<'a, W> {
    pub fn new(count: usize) -> Self {
        Self {
            tokens: Vec::new(),
            lanes: Vec::new(),
            positions: Vec::new(),
            lengths: Vec::with_capacity(count),
            starts: Vec::with_capacity(count),
            works: Vec::with_capacity(count),
            finish: Vec::with_capacity(count),
            outputs: Vec::with_capacity(count),
            modes: Vec::with_capacity(count),
        }
    }

    pub fn push(
        &mut self,
        tokens: &[u32],
        start: usize,
        work: &'a mut W,
        finish: bool,
        output: &'a mut [f32],
        mode: DecodeMode,
    ) {
        let lane = self.works.len() as u32;
        self.tokens.extend_from_slice(tokens);
        self.lanes.extend(std::iter::repeat_n(lane, tokens.len()));
        self.positions
            .extend((start..start + tokens.len()).map(|p| p as u32));
        self.lengths.push(tokens.len());
        self.starts.push(start);
        self.works.push(work);
        self.finish.push(finish);
        self.outputs.push(output);
        self.modes.push(mode);
    }
}

impl<W> Packed<'_, W> {
    pub fn prepare(
        &mut self,
        mut ensure: impl FnMut(&mut W, usize) -> Result<usize>,
    ) -> Result<usize> {
        if self.works.len() < 2 || self.tokens.is_empty() || self.lengths.contains(&0) {
            return Err(Error::invalid("invalid packed prefill"));
        }
        let mut stride = 1;
        for (i, work) in self.works.iter_mut().enumerate() {
            stride = stride.max(ensure(work, self.starts[i] + self.lengths[i])?);
        }
        Ok(stride)
    }

    /// The caller discards the leased scratch on failure. Clear sequence
    /// IDs before any successful return to the single-sequence layout.
    pub fn execute<S>(
        &mut self,
        device: &Cuda,
        scratch: &mut S,
        stride: usize,
        controls: impl Fn(&mut S) -> (&mut Buffer, &Buffer, &Buffer),
        pages: impl Fn(&W) -> &[u32],
        forward: impl FnOnce(&mut Self, &mut S, &Buffer) -> Result<Vec<Option<u32>>>,
    ) -> Result<Vec<Option<u32>>> {
        let (ids, seq, positions) = controls(scratch);
        let batch = Batch {
            start: 0,
            count: self.tokens.len(),
        };
        device.prepare_batch(batch, &self.tokens, ids)?;
        seq.upload_ids(&self.lanes)?;
        positions.upload_ids(&self.positions)?;
        let table = device.allocate(self.works.len() * stride, true)?;
        super::upload_block_table(self.works.iter().map(|w| pages(w)), stride, &table)?;
        let result = forward(self, scratch, &table);
        controls(scratch).1.clear()?;
        result
    }

    pub fn spans(&self) -> impl Iterator<Item = (usize, usize, usize, &W)> {
        let mut offset = 0;
        self.works.iter().enumerate().map(move |(lane, work)| {
            let begin = offset;
            offset += self.lengths[lane];
            (begin, self.lengths[lane], self.starts[lane], &**work)
        })
    }

    pub fn finish_rows(
        &mut self,
        device: &Cuda,
        logits: &mut <Cuda as Ops>::Logits,
        mut project: impl FnMut(usize, &mut <Cuda as Ops>::Logits, &mut [f32]) -> Result<()>,
    ) -> Result<Vec<Option<u32>>> {
        let mut selected = Vec::with_capacity(self.works.len());
        for (lane, last) in last_token_indices(&self.lengths).enumerate() {
            if !self.finish[lane] {
                selected.push(None);
                continue;
            }
            let out = &mut *self.outputs[lane];
            project(last, logits, out)?;
            let mode = self.modes[lane];
            let sample = match mode {
                DecodeMode::Sampled(opts, draw) => Some((opts, draw)),
                _ => None,
            };
            selected.push(device.read_output(logits, out, mode == DecodeMode::Greedy, sample)?);
        }
        Ok(selected)
    }
}

/// Flat token offsets of the last token in each packed lane.
fn last_token_indices(lengths: &[usize]) -> impl Iterator<Item = usize> + '_ {
    lengths.iter().scan(0usize, |offset, &length| {
        let last = *offset + length - 1;
        *offset += length;
        Some(last)
    })
}

#[test]
fn ragged_lanes_preserve_start_and_partial_status() {
    let (mut a, mut b) = ((), ());
    let mut batch = Packed::new(2);
    batch.push(&[7], 20, &mut a, false, &mut [], DecodeMode::Greedy);
    batch.push(&[8, 9], 13, &mut b, true, &mut [], DecodeMode::Logits);
    assert_eq!(batch.tokens, [7, 8, 9]);
    assert_eq!(batch.positions, [20, 13, 14]);
    assert_eq!(batch.lanes, [0, 1, 1]);
    assert_eq!(batch.finish, [false, true]);
    assert_eq!(
        last_token_indices(&batch.lengths).collect::<Vec<_>>(),
        [0, 2]
    );
}
