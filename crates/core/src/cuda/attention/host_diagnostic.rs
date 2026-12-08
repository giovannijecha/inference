//! Test-only ordered host reduction used to establish the long-attention oracle.

use super::CPU_ORDER_ATTENTION_STATS;
use crate::{
    Result,
    cpu::{dot, softmax},
    cuda::{Cuda, Kv, buffer::Buffer},
    ops::{Batch, Heads},
};

impl Cuda {
    pub(super) fn cpu_order_long_attention(
        &self,
        cache: &Kv,
        batch: Batch,
        heads: Heads,
        query: &Buffer,
        gates: Option<&Buffer>,
        output: &Buffer,
    ) -> Result<()> {
        let positions = batch.start + batch.count;
        let width = heads.width;
        let stride = heads.kv_width();
        let group = heads.query / heads.kv;
        let scale = (width as f32).sqrt().recip();
        let (keys, values) = self.probe_kv_prefix(cache, positions, heads)?;
        let rows = batch.count * heads.query;
        let mut queries = vec![0.0; rows * width];
        self.probe_download(&query.view(0, queries.len())?, &mut queries)?;
        let mut gate_values = vec![0.0; rows];
        if let Some(gates) = gates {
            self.probe_download(&gates.view(0, rows)?, &mut gate_values)?;
        }
        let mut result = vec![0.0; queries.len()];
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(24)
            .min(rows);
        let chunk_rows = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (chunk, block) in result.chunks_mut(chunk_rows * width).enumerate() {
                let queries = &queries;
                let keys = &keys;
                let values = &values;
                let gate_values = &gate_values;
                let gated = gates.is_some();
                scope.spawn(move || {
                    let mut scores = vec![0.0; positions];
                    for (offset, row) in block.chunks_exact_mut(width).enumerate() {
                        let index = chunk * chunk_rows + offset;
                        let token = index / heads.query;
                        let head = index % heads.query;
                        let position = batch.start + token;
                        let query = &queries[index * width..(index + 1) * width];
                        let kv_head = head / group;
                        let live = &mut scores[..=position];
                        for (time, score) in live.iter_mut().enumerate() {
                            let begin = time * stride + kv_head * width;
                            *score = dot(query, &keys[begin..begin + width]) * scale;
                        }
                        softmax(live);
                        for (time, &probability) in live.iter().enumerate() {
                            let begin = time * stride + kv_head * width;
                            for (dst, &value) in row.iter_mut().zip(&values[begin..begin + width]) {
                                *dst += probability * value;
                            }
                        }
                        if gated {
                            let gate = (1.0 + (-gate_values[index]).exp()).recip();
                            for value in row {
                                *value *= gate;
                            }
                        }
                    }
                });
            }
        });
        CPU_ORDER_ATTENTION_STATS.with(|stats| {
            let (calls, tokens, maximum) = stats.get();
            stats.set((calls + 1, tokens + batch.count, maximum.max(positions - 1)));
        });
        if batch.start.is_multiple_of(1024) || batch.count == 1 {
            eprintln!(
                "strict_global_attention start={} count={} heads={} workers={workers}",
                batch.start, batch.count, heads.query
            );
        }
        output.upload_f32(&result)
    }
}
