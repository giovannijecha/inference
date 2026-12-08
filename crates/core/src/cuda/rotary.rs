//! Test-only canonical CPU coefficients shared by equal rotary frequency sets.

use super::{Cuda, buffer::Buffer};
use crate::{Error, Result, limits::MAX_CONTEXT_TOKENS, ops::Ops};

thread_local! {
    static CANONICAL_ROTATIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct Table {
    frequencies: Vec<f32>,
    buffer: Buffer,
    sources: Vec<u64>,
}

impl Cuda {
    pub(crate) fn set_canonical_rotations(enabled: bool) {
        CANONICAL_ROTATIONS.with(|flag| flag.set(enabled));
    }

    pub(super) fn register_rotary_frequencies(&self, frequencies: Vec<f32>) -> Result<Buffer> {
        let source = self.vector(frequencies.clone())?;
        if !CANONICAL_ROTATIONS.with(std::cell::Cell::get) {
            return Ok(source);
        }
        let pairs = frequencies.len();
        let len = MAX_CONTEXT_TOKENS
            .checked_mul(pairs)
            .and_then(|len| len.checked_mul(2))
            .filter(|&len| pairs > 0 && len <= 16_777_216)
            .ok_or_else(|| Error::invalid("rotary coefficient table exceeds budget"))?;
        let mut tables = self
            .rotary_tables
            .lock()
            .map_err(|_| Error::device("CUDA rotary coefficient lock"))?;
        if let Some(table) = tables
            .iter_mut()
            .find(|table| table.frequencies == frequencies)
        {
            table.sources.push(source.pointer());
            return Ok(source);
        }
        let mut host = Vec::new();
        host.try_reserve_exact(len)
            .map_err(|_| Error::invalid("could not reserve rotary coefficient table"))?;
        for position in 0..MAX_CONTEXT_TOKENS {
            for &frequency in &frequencies {
                let (sin, cos) = crate::cpu::rotary_pair(position as f32 * frequency);
                host.extend_from_slice(&[sin, cos]);
            }
        }
        let buffer = self.allocate(len, false)?;
        buffer.upload_f32(&host)?;
        tables.push(Table {
            frequencies,
            buffer,
            sources: vec![source.pointer()],
        });
        Ok(source)
    }

    pub(super) fn rotary_table(&self, source: &Buffer) -> Result<Option<u64>> {
        if !CANONICAL_ROTATIONS.with(std::cell::Cell::get) {
            return Ok(None);
        }
        Ok(self
            .rotary_tables
            .lock()
            .map_err(|_| Error::device("CUDA rotary coefficient lock"))?
            .iter()
            .find_map(|table| {
                table
                    .sources
                    .contains(&source.pointer())
                    .then(|| table.buffer.pointer())
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::Cuda;
    use crate::{
        CudaCompute,
        ops::{Batch, Ops, Sequence},
    };

    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            Cuda::set_canonical_rotations(false);
        }
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn canonical_table_matches_host_at_real_positions() {
        Cuda::set_canonical_rotations(true);
        let _restore = Restore;
        let gpu = Cuda::open(0, CudaCompute::F32).unwrap();
        let _guard = gpu.enter().unwrap();
        let frequencies: Vec<f32> = (0..64)
            .map(|pair| 10_000.0_f32.powf(-(2 * pair) as f32 / 128.0))
            .collect();
        let source = gpu.rotary_frequencies(frequencies.clone()).unwrap();
        let duplicate = gpu.rotary_frequencies(frequencies.clone()).unwrap();
        assert_eq!(
            gpu.rotary_table(&source).unwrap(),
            gpu.rotary_table(&duplicate).unwrap()
        );
        assert!(gpu.rotary_table(&source).unwrap().is_some());
        assert_eq!(gpu.rotary_tables.lock().unwrap().len(), 1);
        let mut ids = gpu.ids(1).unwrap();
        let mut output = gpu.rotation_buffer(64).unwrap();
        for position in [0, 1, 1024, 16_319, 32_767, 65_535] {
            let batch = Batch {
                start: position,
                count: 1,
            };
            gpu.prepare_batch(batch, &[0], &mut ids).unwrap();
            gpu.rotations(&source, Sequence { batch, ids: &ids }, &mut output)
                .unwrap();
            let mut actual = vec![0.0; 128];
            gpu.probe_download(&output, &mut actual).unwrap();
            for (pair, &frequency) in frequencies.iter().enumerate() {
                let (sin, cos) = (position as f32 * frequency).sin_cos();
                assert_eq!(actual[2 * pair].to_bits(), sin.to_bits());
                assert_eq!(actual[2 * pair + 1].to_bits(), cos.to_bits());
            }
        }
    }
}
