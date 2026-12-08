//! Causal attention over already normalized Q/K, shared by dense and routed models.

use super::Cpu;
use crate::{
    Error, Result,
    cpu::{
        KvCache,
        attention::{History, Tail, gate},
    },
    ops::{Batch, Heads},
};

#[cfg(test)]
mod tests;

pub(crate) struct Prepared<'a> {
    pub(crate) batch: Batch,
    pub(crate) heads: Heads,
    pub(crate) window: Option<usize>,
    pub(crate) query: &'a [f32],
    pub(crate) key: &'a [f32],
    pub(crate) value: &'a [f32],
    pub(crate) gates: Option<&'a [f32]>,
    pub(crate) scores: &'a mut [f32],
    pub(crate) output: &'a mut [f32],
}

impl Cpu {
    pub(crate) fn attend_prepared(&self, cache: &mut KvCache, a: Prepared<'_>) -> Result<()> {
        let Batch { start, count } = a.batch;
        let h = a.heads;
        let end = start
            .checked_add(count)
            .ok_or_else(|| Error::invalid("CPU attention position overflow"))?;
        if count == 0
            || h.query == 0
            || h.kv == 0
            || h.width == 0
            || !h.query.is_multiple_of(h.kv)
            || a.window == Some(0)
        {
            return Err(Error::invalid("CPU attention head shape mismatch"));
        }
        let stride = h.kv_width();
        let capacity = cache.capacity(stride);
        let max_history = end.min(a.window.unwrap_or(end));
        let q = count
            .checked_mul(h.query_width())
            .ok_or_else(|| Error::invalid("CPU query size overflow"))?;
        let kv = count
            .checked_mul(stride)
            .ok_or_else(|| Error::invalid("CPU KV size overflow"))?;
        let gates = count * h.query;
        if max_history > capacity
            || a.scores.len() < max_history
            || a.query.len() < q
            || a.output.len() < q
            || a.key.len() < kv
            || a.value.len() < kv
            || a.gates.is_some_and(|g| g.len() < gates)
        {
            return Err(Error::invalid("CPU prepared attention shape mismatch"));
        }
        let key = &a.key[..kv];
        let value = &a.value[..kv];
        let commit = |cache: &mut KvCache| {
            for (i, (k, v)) in key
                .chunks_exact(stride)
                .zip(value.chunks_exact(stride))
                .enumerate()
            {
                cache.store(start + i, k, v);
            }
        };
        let first = a.window.map_or(0, |w| (start + 1).saturating_sub(w));
        let staged = end.saturating_sub(capacity) > first;
        if !staged {
            commit(cache);
        }
        let history = History {
            cache,
            tail: staged.then_some(Tail {
                start,
                keys: key,
                values: value,
            }),
        };
        self.attend_queries(
            history,
            &a.query[..q],
            a.gates.map(|g| &g[..gates]),
            &mut a.output[..q],
            a.scores,
            a.batch,
            h,
            a.window,
        )?;
        if staged {
            commit(cache);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_queries(
        &self,
        history: History<'_>,
        query: &[f32],
        gates: Option<&[f32]>,
        output: &mut [f32],
        scores: &mut [f32],
        batch: Batch,
        heads: Heads,
        window: Option<usize>,
    ) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if let Some(team) = &self.team
            && team.should_attend(batch.start, batch.count, heads)
        {
            return team.attend(
                history,
                heads,
                batch.start,
                batch.count,
                window,
                query,
                gates,
                output,
            );
        }
        for (i, (q, out)) in query
            .chunks_exact(heads.width)
            .zip(output.chunks_exact_mut(heads.width))
            .enumerate()
        {
            let position = batch.start + i / heads.query;
            let first = window.map_or(0, |w| (position + 1).saturating_sub(w));
            heads.attend_head(
                history,
                first,
                i % heads.query,
                q,
                &mut scores[..position + 1 - first],
                out,
            );
            if let Some(gates) = gates {
                gate(out, gates[i]);
            }
        }
        Ok(())
    }
}
