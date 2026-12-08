//! Reversible eight-row blocks of original signed Q8_0 bytes and scales.

#[cfg(target_arch = "x86_64")]
mod transpose;

use crate::{
    Error, Result,
    cpu::{Q8_BYTES, Q8_VALUES, half},
};

pub(super) const LANES: usize = 8;
pub(super) const PAIR_GROUPS: usize = Q8_VALUES / 2;

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Pairs,
    Columns,
}

impl Layout {
    fn group_columns(self) -> usize {
        match self {
            Self::Pairs => 2,
            Self::Columns => 1,
        }
    }
}

#[repr(align(32))]
pub(super) struct WeightBlock(pub(super) [u8; LANES * Q8_VALUES]);

pub(crate) struct Packed {
    pub(super) rows: usize,
    pub(super) blocks: usize,
    pub(super) scales: Vec<[u16; LANES]>,
    pub(super) weights: Vec<WeightBlock>,
    pub(super) exact_only: bool,
    layout: Layout,
}

impl Packed {
    pub(super) fn new(raw: &[u8], row_bytes: usize, layout: Layout) -> Result<Self> {
        match layout {
            Layout::Pairs => Self::build::<2>(raw, row_bytes, layout),
            Layout::Columns => Self::build::<1>(raw, row_bytes, layout),
        }
    }

    fn build<const GROUP: usize>(raw: &[u8], row_bytes: usize, layout: Layout) -> Result<Self> {
        let rows = raw.len() / row_bytes;
        let blocks = row_bytes / Q8_BYTES;
        let total = rows
            .div_ceil(LANES)
            .checked_mul(blocks)
            .ok_or_else(|| Error::invalid("packed Q8_0 block count overflow"))?;
        let mut scales = Vec::new();
        scales
            .try_reserve_exact(total)
            .map_err(|_| Error::invalid("could not allocate packed Q8_0 scales"))?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(total)
            .map_err(|_| Error::invalid("could not allocate packed Q8_0 weights"))?;
        let mut max_scale = 0_u16;
        for first in (0..rows).step_by(LANES) {
            for block in 0..blocks {
                // Padding rows represent zero weights and zero scales.
                let mut packed = WeightBlock([0; LANES * Q8_VALUES]);
                let mut factors = [0; LANES];
                let start = first * row_bytes + block * Q8_BYTES;
                let valid = (rows - first).min(LANES);
                pack_block::<GROUP>(&raw[start..], row_bytes, valid, &mut packed, &mut factors);
                max_scale = factors.iter().fold(max_scale, |m, s| m.max(s & 0x7fff));
                scales.push(factors);
                weights.push(packed);
            }
        }
        // Magnitudes of positive finite binary16 values are ordered by bits.
        // Large and non-finite factors use exact scalar arithmetic instead.
        let exact_only = max_scale > 0x3c00;
        Ok(Self {
            rows,
            blocks,
            scales,
            weights,
            exact_only,
            layout,
        })
    }

    pub(super) fn columns(&self) -> usize {
        self.blocks * Q8_VALUES
    }

    fn group_index(&self, row: usize) -> usize {
        (row / LANES) * self.blocks
    }

    pub(crate) fn read_row(&self, row: usize, output: &mut [f32]) {
        let lane = row % LANES;
        let first = self.group_index(row);
        let group_cols = self.layout.group_columns();
        for (block, values) in output.chunks_exact_mut(Q8_VALUES).enumerate() {
            let index = first + block;
            let scale = half(self.scales[index][lane]);
            for (group, values) in values.chunks_exact_mut(group_cols).enumerate() {
                let start = (group * LANES + lane) * group_cols;
                let weights = &self.weights[index].0[start..start + group_cols];
                for (value, &weight) in values.iter_mut().zip(weights) {
                    *value = scale * weight as i8 as f32;
                }
            }
        }
    }

    // Exceptional activation exponents use the original F32 block arithmetic.
    // Non-finite inputs are not silently quantized or replaced by zero.
    pub(super) fn project_scalar(&self, input: &[f32], output: &mut [f32]) {
        let group_cols = self.layout.group_columns();
        for (row, value) in output.iter_mut().enumerate() {
            let lane = row % LANES;
            let first = self.group_index(row);
            let mut sum = 0.0;
            for (block, values) in input.chunks_exact(Q8_VALUES).enumerate() {
                let index = first + block;
                let scale = half(self.scales[index][lane]);
                let mut dot = 0.0;
                for (group, values) in values.chunks_exact(group_cols).enumerate() {
                    let start = (group * LANES + lane) * group_cols;
                    let weights = &self.weights[index].0[start..start + group_cols];
                    for (&weight, &value) in weights.iter().zip(values) {
                        dot += weight as i8 as f32 * value;
                    }
                }
                sum += scale * dot;
            }
            *value = sum;
        }
    }
}

fn pack_block<const GROUP: usize>(
    bytes: &[u8],
    stride: usize,
    valid: usize,
    output: &mut WeightBlock,
    scales: &mut [u16; LANES],
) {
    #[cfg(target_arch = "x86_64")]
    if GROUP == 1 && valid == LANES {
        let rows: [&[u8; Q8_BYTES]; LANES] = std::array::from_fn(|r| {
            bytes[r * stride..][..Q8_BYTES]
                .try_into()
                .expect("complete block")
        });
        *scales = rows.map(|r| u16::from_le_bytes([r[0], r[1]]));
        transpose::columns(rows, output);
        return;
    }
    for (lane, factor) in scales[..valid].iter_mut().enumerate() {
        let row = &bytes[lane * stride..][..Q8_BYTES];
        *factor = u16::from_le_bytes([row[0], row[1]]);
        for (out, src) in output
            .0
            .chunks_exact_mut(LANES * GROUP)
            .zip(row[2..].chunks_exact(GROUP))
        {
            out[lane * GROUP..(lane + 1) * GROUP].copy_from_slice(src);
        }
    }
}
