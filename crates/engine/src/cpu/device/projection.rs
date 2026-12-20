use super::{Cpu, Matrix};
use crate::Result;

/// One complete token-major input and its independent output matrix.
pub(crate) struct Projection<'a> {
    pub(crate) matrix: &'a Matrix,
    pub(crate) input: &'a [f32],
    pub(crate) output: &'a mut [f32],
    pub(crate) count: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Cpu {
    pub(crate) fn project_varied(&self, jobs: &mut [Projection<'_>]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if let Some(team) = &self.team {
            return team.project_varied(jobs);
        }
        for job in jobs {
            job.matrix
                .project_checked(job.input, job.output, job.count)?;
        }
        Ok(())
    }

    /// One dispatch for independent decode matrices, each with its own input row.
    pub(crate) fn project_independent<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        inputs: [&[f32]; N],
        outputs: [&mut [f32]; N],
    ) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if let Some(team) = &self.team {
            return team.project_group(matrices, inputs, outputs, 1);
        }
        for ((matrix, input), output) in matrices.into_iter().zip(inputs).zip(outputs) {
            matrix.project_checked(input, output, 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CpuConfig, CpuKernel,
        ops::{Ops, WeightType},
    };

    #[test]
    fn expert_prefill_preserves_unequal_counts_panels_and_row_tails() {
        if !CpuKernel::Avx2Packed.is_available()
            || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
        {
            return;
        }
        let d = Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 2,
            affinity: None,
        })
        .unwrap();
        let rows = [19, 57, 8, 41, 61, 93];
        let counts = [5, 5, 1, 13, 3, 8];
        let matrices = rows.map(|r| {
            let mut raw = Vec::new();
            for i in 0..r * 2 {
                raw.extend(0x3200_u16.to_le_bytes());
                raw.extend((0..32).map(|k| ((i * 13 + k * 5 + r) % 253) as u8));
            }
            d.matrix(WeightType::Q8_0, 64, r, raw).unwrap()
        });
        let data = std::array::from_fn::<_, 6, _>(|i| {
            (0..counts[i] * 64)
                .map(|j| ((j * 17 + i * 5) % 101) as f32 * 0.0013)
                .collect::<Vec<_>>()
        });
        let source = [0, 0, 2, 3, 4, 5];
        let mut actual = std::array::from_fn::<_, 6, _>(|i| vec![0.0; rows[i] * counts[i]]);
        let mut expected = actual.clone();
        for i in 0..rows.len() {
            matrices[i].project_serial(&data[source[i]], &mut expected[i], counts[i]);
        }
        let mut jobs: Vec<_> = actual
            .iter_mut()
            .enumerate()
            .map(|(i, output)| Projection {
                matrix: &matrices[i],
                input: &data[source[i]],
                output,
                count: counts[i],
            })
            .collect();
        d.project_varied(&mut jobs).unwrap();
        for (a, e) in actual.iter().zip(&expected) {
            assert!(a.iter().zip(e).all(|(a, e)| a.to_bits() == e.to_bits()));
        }
    }

    #[test]
    fn independent_projection_workers_use_each_experts_own_input() {
        if !CpuKernel::Avx2Packed.is_available()
            || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
        {
            return;
        }
        let d = Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 2,
            affinity: None,
        })
        .unwrap();
        let matrices = [19, 57, 38, 61].map(|rows| {
            let mut raw = Vec::new();
            for r in 0..rows {
                raw.extend(0x3400_u16.to_le_bytes());
                raw.extend((0..32).map(|k| ((r * 7 + k * 19 + rows) % 251) as u8));
            }
            d.matrix(WeightType::Q8_0, 32, rows, raw).unwrap()
        });
        let inputs = [3, 7, 13, 19].map(|k| {
            (0..32)
                .map(|j| (j * k % 53) as f32 * 0.013)
                .collect::<Vec<_>>()
        });
        let inputs = inputs.each_ref().map(Vec::as_slice);
        let mut actual = matrices.each_ref().map(|m| vec![0.0; m.rows()]);
        let mut golden = actual.clone();
        for ((m, x), y) in matrices.iter().zip(inputs).zip(&mut golden) {
            m.project_serial(x, y, 1);
        }
        d.project_independent(
            matrices.each_ref(),
            inputs,
            actual.each_mut().map(Vec::as_mut_slice),
        )
        .unwrap();
        for (a, b) in actual.iter().zip(&golden) {
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
