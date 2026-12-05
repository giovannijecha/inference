//! A bounded arena shared only by disjoint layer scratch lifetimes.

use super::Cuda;
use crate::{
    Result,
    ops::{Heads, LayerScratch},
};

fn layout<const N: usize>(lengths: [usize; N]) -> ([usize; N], usize) {
    let mut end = 0;
    let offsets = std::array::from_fn(|i| {
        let start = end;
        // Every F32 view can be used by aligned vector projection loads.
        end += lengths[i].next_multiple_of(4);
        start
    });
    (offsets, end)
}

impl Cuda {
    pub(super) fn layer_buffers(
        &self,
        width: usize,
        hidden: usize,
        heads: Heads,
        count: usize,
    ) -> Result<LayerScratch<Self>> {
        let conv = [3 * width * count, width * count];
        let attention = [
            heads.query_width() * count,
            heads.kv_width() * count,
            heads.kv_width() * count,
            heads.query * count,
            heads.query_width() * count,
        ];
        // Fused Q8 projections never materialize the second full panel.
        // Non-fused/F32 shapes reuse a bounded panel in token chunks.
        let ffn = [hidden * count, hidden * count.min(32)];
        let (c, conv_end) = layout(conv);
        let (a, attention_end) = layout(attention);
        let (f, ffn_end) = layout(ffn);
        let arena = self
            .allocate(conv_end.max(attention_end).max(ffn_end), false)?
            .with_quant_batch_encoding(
                width
                    .max(hidden)
                    .max(heads.query_width())
                    .next_multiple_of(32),
                count,
                self.quant_planes(),
            )?;
        Ok(LayerScratch {
            conv_in: arena.view(c[0], conv[0])?,
            conv_out: {
                let out = arena.view(c[1], conv[1])?;
                if count == 1 && width.is_multiple_of(32) {
                    out.for_encoded_producer()
                } else {
                    out
                }
            },
            q: arena.view(a[0], attention[0])?,
            k: arena.view(a[1], attention[1])?,
            v: arena.view(a[2], attention[2])?,
            gates: arena.view(a[3], attention[3])?,
            attended: {
                let out = arena.view(a[4], attention[4])?;
                if count == 1 && heads.width.is_multiple_of(32) {
                    out.for_encoded_producer()
                } else {
                    out
                }
            },
            gate: arena.view(f[0], ffn[0])?,
            up: arena.view(f[1], ffn[1])?,
        })
    }
}
