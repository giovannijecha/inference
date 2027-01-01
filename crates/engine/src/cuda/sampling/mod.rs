//! Device-side deterministic token sampling (softmax, top-k, top-p) on CUDA.

use crate::{
    Error, Result, SamplingOptions,
    cuda::{
        Cuda, Logits,
        device::dispatch::{dim, launch, require},
    },
};

pub(in crate::cuda) const SAMPLE_BUF_BYTES: usize = 12_320;
const OFF_HIST_COUNTS: u64 = 2048;
const OFF_HIST_MASSES: u64 = 3072;
const OFF_TOTAL_MASS: u64 = 4096;
const OFF_META: u64 = 4112;
const OFF_CAND_IDS: u64 = 4128;
const OFF_CAND_SCORES: u64 = 8224;

impl Cuda {
    /// Samples a token directly from device-resident F32 logits using the
    /// caller's deterministic `draw` in `[0, 1)`. Returns `Ok(None)` only in
    /// the rare case where more than 1024 candidates survive nucleus filtering
    /// (signaling the caller to fall back to host sampling with the same draw).
    pub(in crate::cuda) fn sample_logits_device(
        &self,
        scratch: &Logits,
        options: SamplingOptions,
        draw: f64,
    ) -> Result<Option<u32>> {
        let vocab = scratch.values.len();
        options.validate(vocab)?;
        if options.temperature == 0.0 || options.top_k == 1 {
            let mut result = [0u32; 3];
            scratch.selected.download_ids(&mut result)?;
            if result[1] != 0 {
                return Err(Error::invalid("model produced non-finite logits"));
            }
            require((result[0] as usize) < vocab)?;
            return Ok(Some(result[0]));
        }

        let base = scratch.sample_buf.pointer();
        let block_sums = base;
        let hist_counts = base + OFF_HIST_COUNTS;
        let hist_masses = base + OFF_HIST_MASSES;
        let total_mass = base + OFF_TOTAL_MASS;
        let meta = base + OFF_META;
        let cand_ids = base + OFF_CAND_IDS;
        let cand_scores = base + OFF_CAND_SCORES;
        let out_ptr = scratch.sample_out.pointer();
        let blocks = dim(scratch.blocks);
        let vocab_u32 = dim(vocab);
        let inv_temp = 1.0_f64 / options.temperature;

        if options.top_k == 0 && options.top_p >= 1.0 {
            launch!(self, SampleSoftmaxBlocks, [blocks, 1, 1], 256;
                scratch.values.pointer(), vocab_u32, scratch.selected.pointer(),
                block_sums, inv_temp)?;
            launch!(self, SampleSoftmaxDraw, [1, 1, 1], 256;
                scratch.values.pointer(), vocab_u32, blocks,
                scratch.selected.pointer(), block_sums, inv_temp, draw, out_ptr)?;
        } else {
            if options.top_k == 0 && options.top_p < 1.0 {
                launch!(self, SampleSoftmaxBlocks, [blocks, 1, 1], 256;
                    scratch.values.pointer(), vocab_u32, scratch.selected.pointer(),
                    block_sums, inv_temp)?;
            }
            launch!(self, SampleNucleusZero, [1, 1, 1], 256;
                hist_counts, hist_masses, total_mass, meta)?;
            launch!(self, SampleNucleusHist, [blocks, 1, 1], 256;
                scratch.values.pointer(), vocab_u32, scratch.selected.pointer(),
                inv_temp as f32, hist_counts, hist_masses, total_mass)?;
            launch!(self, SampleNucleusCutoff, [1, 1, 1], 1;
                scratch.selected.pointer(), hist_counts, hist_masses, total_mass,
                dim(options.top_k), options.top_p as f32, options.temperature as f32, meta)?;
            launch!(self, SampleNucleusCollect, [blocks, 1, 1], 256;
                scratch.values.pointer(), vocab_u32, scratch.selected.pointer(),
                meta, cand_ids, cand_scores)?;
            launch!(self, SampleNucleusFinalize, [1, 1, 1], 256;
                scratch.selected.pointer(), meta, cand_ids, cand_scores,
                block_sums, total_mass, blocks, dim(options.top_k), options.top_p,
                inv_temp, draw, out_ptr)?;
        }

        let mut out = [0u32; 3];
        scratch.sample_out.download_ids(&mut out)?;
        if out[1] != 0 {
            return Err(Error::invalid("model produced non-finite logits"));
        }
        if out[2] != 0 {
            return Ok(None);
        }
        require((out[0] as usize) < vocab)?;
        Ok(Some(out[0]))
    }

    /// Projects `count` (`1..=4`) hidden rows through `matrix` (`output.weight`) in
    /// one batched projection (reading the output head once) and returns each row's
    /// exact greedy token ID via a single device-to-host transfer.
    pub(crate) fn batch_greedy_logits(
        &self,
        matrix: &crate::cuda::Matrix,
        input: &crate::cuda::device::buffer::Buffer,
        batch_values: &mut crate::cuda::device::buffer::Buffer,
        batch_selected: &mut crate::cuda::device::buffer::Buffer,
        scratch: &Logits,
        count: usize,
    ) -> Result<Vec<u32>> {
        use crate::ops::Ops;
        let vocab = matrix.rows;
        require(
            (1..=4).contains(&count)
                && batch_values.len() >= count * vocab
                && batch_selected.len() >= count * 3
                && scratch.values.len() == vocab,
        )?;
        self.project(matrix, input, batch_values, count)?;
        let blocks = dim(scratch.blocks);
        for row in 0..count {
            let v_ptr = batch_values.pointer() + (row * vocab * 4) as u64;
            let s_ptr = batch_selected.pointer() + (row * 3 * 4) as u64;
            launch!(self, SelectPartial, [blocks, 1, 1], 256;
                v_ptr, dim(vocab), scratch.partials.pointer())?;
            launch!(self, SelectFinal, [1, 1, 1], 256;
                scratch.partials.pointer(), blocks, s_ptr)?;
        }
        let mut raw = [0u32; 12];
        batch_selected.download_ids(&mut raw[..count * 3])?;
        let mut out = Vec::with_capacity(count);
        for row in 0..count {
            let id = raw[row * 3];
            let non_finite = raw[row * 3 + 1];
            if non_finite != 0 {
                return Err(Error::invalid("model produced non-finite batched logits"));
            }
            require((id as usize) < vocab)?;
            out.push(id);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::{CudaCompute, SamplingOptions, cuda::Cuda, execution::sampling::Sampler, ops::Ops};

    #[test]
    #[ignore = "requires a CUDA device"]
    fn gpu_sampler_matches_cpu_across_modes_and_rejects_nonfinite() {
        for compute in [CudaCompute::F32, CudaCompute::Balanced] {
            verify_gpu_sampler_profile(compute);
        }
    }

    fn verify_gpu_sampler_profile(compute: CudaCompute) {
        let cuda = Cuda::open(0, compute).unwrap();
        let _guard = cuda.enter().unwrap();
        let vocab = 16_384usize;
        let mut host = vec![0.0f32; vocab];
        for (i, slot) in host.iter_mut().enumerate() {
            // Peaked realistic distribution with a few competitive top tokens.
            let base = -12.0 + (((i as u32).wrapping_mul(2654435761) >> 24) as f32) * (6.0 / 255.0);
            *slot = base;
        }
        host[42] = 4.5;
        host[1024] = 4.2;
        host[7777] = 3.9;
        host[12000] = 3.1;
        host[15999] = 2.5;

        let logits = cuda.logits_buffer(vocab).unwrap();
        logits.values.upload_f32(&host).unwrap();
        cuda.select_logits(&logits).unwrap();

        let configs = [
            SamplingOptions {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 7,
            },
            SamplingOptions {
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                seed: 11,
            },
            SamplingOptions {
                temperature: 0.7,
                top_k: 5,
                top_p: 1.0,
                seed: 19,
            },
            SamplingOptions {
                temperature: 0.7,
                top_k: 0,
                top_p: 0.9,
                seed: 23,
            },
            SamplingOptions {
                temperature: 0.9,
                top_k: 40,
                top_p: 0.95,
                seed: 31,
            },
        ];
        for cfg in configs {
            let mut cpu_sampler = Sampler::new(cfg, vocab).unwrap();
            let mut gpu_rng = Sampler::new(cfg, vocab).unwrap();
            for _ in 0..8 {
                let draw = gpu_rng.draw_unit();
                let gpu_id = cuda
                    .sample_logits_device(&logits, cfg, draw)
                    .unwrap()
                    .expect("expected GPU sampling without fallback");
                let cpu_id = cpu_sampler.sample(&host).unwrap();
                assert_eq!(gpu_id, cpu_id, "mismatch for {cfg:?}");
            }
        }

        // Sharp 248K-vocab distribution: top_k=40 + top_p=0.95 must stay on GPU.
        {
            let large_vocab = 248_320usize;
            let mut sharp = vec![-10.0f32; large_vocab];
            for (i, slot) in sharp.iter_mut().enumerate() {
                *slot = -9.5 + ((i as u32).wrapping_mul(1664525) >> 24) as f32 * (0.4 / 255.0);
            }
            sharp[100] = 6.0;
            sharp[200] = 4.2;
            sharp[300] = 2.8;
            let large_logits = cuda.logits_buffer(large_vocab).unwrap();
            large_logits.values.upload_f32(&sharp).unwrap();
            cuda.select_logits(&large_logits).unwrap();
            let cfg = SamplingOptions {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                seed: 99,
            };
            let mut cpu_sampler = Sampler::new(cfg, large_vocab).unwrap();
            let mut gpu_rng = Sampler::new(cfg, large_vocab).unwrap();
            for _ in 0..8 {
                let draw = gpu_rng.draw_unit();
                let gpu_id = cuda
                    .sample_logits_device(&large_logits, cfg, draw)
                    .unwrap()
                    .expect("expected GPU sampling without fallback on sharp 248K vocab");
                let cpu_id = cpu_sampler.sample(&sharp).unwrap();
                assert_eq!(gpu_id, cpu_id);
            }
        }

        // Non-finite logit must be rejected explicitly on GPU.
        host[5000] = f32::NAN;
        logits.values.upload_f32(&host).unwrap();
        cuda.select_logits(&logits).unwrap();
        assert!(
            cuda.sample_logits_device(
                &logits,
                SamplingOptions {
                    temperature: 0.7,
                    top_k: 40,
                    top_p: 0.95,
                    seed: 1
                },
                0.5,
            )
            .is_err()
        );
    }
}
