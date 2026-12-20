//! Lossless adaptive n-gram speculative verification (`K = 1..=3`) for `nanbeige` on CUDA.

use std::time::Instant;

use super::{weights::Network, workspace::CudaWorkspace};
use crate::{
    Result, Tokenizer,
    cuda::Cuda,
    ops::Ops,
    runtime::{
        sampling::Sampler,
        speculative::{
            adaptive::{AdaptiveSpeculator, DraftSource},
            verify::{verification_tokens, verify},
        },
    },
};

impl Network<Cuda> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_ngram_drafts(
        &self,
        tok: u32,
        drafts: &[u32],
        position: usize,
        work: &mut CudaWorkspace,
        host: &mut [f32],
        sampler: &mut Sampler,
        tokenizer: &Tokenizer,
        spec: &mut AdaptiveSpeculator,
    ) -> Result<(u32, Vec<(u32, u32)>)> {
        let t0 = Instant::now();
        let _guard = self.device.enter()?;
        let n = 1 + drafts.len();
        let verify_tokens = verification_tokens(tok, drafts);
        work.ensure_blocks(position + n)?;

        struct VerifyOutcome {
            first: u32,
            pending: Vec<(u32, u32)>,
            accepted: usize,
        }
        let res = self.with_scratch(n, |scratch| {
            self.run_cuda_chunk(&verify_tokens, position, work, scratch)?;
            let cfg = &self.config;
            let mut score = |i: usize, host: &mut [f32], greedy: bool| -> Result<Option<u32>> {
                self.device.norm(
                    &scratch.hidden,
                    i..i + 1,
                    &self.output_norm,
                    cfg.epsilon,
                    &mut scratch.normed,
                )?;
                self.device
                    .logits(&self.output, &scratch.normed, &mut scratch.logits, host)?;
                self.device.read_output(&scratch.logits, host, greedy, None)
            };
            let result = verify(
                drafts,
                None,
                host,
                sampler,
                |id| tokenizer.is_stop(id),
                &mut score,
            )?;
            let accepted = result.count;
            let (first, pending) = result.complete(drafts, host, sampler, score)?;
            Ok(VerifyOutcome {
                first,
                pending,
                accepted,
            })
        });
        let VerifyOutcome {
            first,
            pending,
            accepted,
        } = res?;
        // No KV rollback copy needed: unaccepted slots live in unsealed blocks
        // owned by this workspace and are overwritten on the next step.
        spec.controller.record_step(
            DraftSource::Ngram,
            drafts.len(),
            accepted,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok((first, pending))
    }
}
