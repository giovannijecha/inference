//! Share a prepared input panel and one worker dispatch across independent projections.

use super::{Command, Dispatch, Team};
use crate::{
    Error, Result,
    cpu::{
        CpuKernel, Matrix, Projection, Q8_VALUES, Storage,
        projection::{
            avx2_packed,
            packed::LANES,
            vnni_balanced::{self, Q8ActBlock},
        },
    },
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Clone, Copy, Default)]
struct Piece {
    matrix: *const Matrix,
    input: *const f32,
    input_len: usize,
    output: *mut f32,
    count: usize,
    panel_offset: usize,
    first: usize,
    end: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Job {
    pieces: *const Piece,
    matrices: usize,
    panel: *const [f32; LANES],
    panel_len: usize,
    q8_panel: *const Q8ActBlock,
    q8_panel_len: usize,
    next: *const AtomicUsize,
    grain: usize,
    end: usize,
}

// SAFETY: project_group holds the pieces and all borrowed storage alive until
// every worker acknowledges its disjoint range, including after a worker panic.
unsafe impl Send for Job {}

impl Job {
    pub(super) unsafe fn run(self, scratch: &mut Vec<[f32; LANES]>) {
        // Faster cores can take more blocks without changing any cell's
        // reduction order. Only the range index is shared between workers.
        let next = unsafe { &*self.next };
        loop {
            let first = next.fetch_add(self.grain, Ordering::Relaxed);
            if first >= self.end {
                break;
            }
            let end = (first + self.grain).min(self.end);
            unsafe { self.rows(first, end, scratch) };
        }
    }

    unsafe fn rows(self, begin: usize, limit: usize, scratch: &mut Vec<[f32; LANES]>) {
        // SAFETY: all buffers and bounds are validated before dispatch. Pieces
        // are immutable; the worker writes only its own groups of output rows.
        let pieces = unsafe { std::slice::from_raw_parts(self.pieces, self.matrices) };
        let start = pieces.partition_point(|p| p.end <= begin);
        for piece in pieces[start..].iter().take_while(|p| p.first < limit) {
            let first = begin.max(piece.first);
            let end = limit.min(piece.end);
            if first >= end {
                continue;
            }
            let range = (first - piece.first)..(end - piece.first);
            let matrix = unsafe { &*piece.matrix };
            let input = unsafe { std::slice::from_raw_parts(piece.input, piece.input_len) };
            match &matrix.storage {
                Storage::Packed(p) if matrix.kernel == CpuKernel::AvxVnni => unsafe {
                    let q8 = std::slice::from_raw_parts(self.q8_panel, self.q8_panel_len);
                    vnni_balanced::project_groups(
                        p,
                        &q8[piece.panel_offset..],
                        piece.count,
                        piece.output,
                        range.start,
                        range.end,
                    )
                },
                Storage::Packed(p) if piece.count == 1 => unsafe {
                    avx2_packed::project_decode_groups(
                        p,
                        input,
                        piece.output,
                        range.start,
                        range.end,
                    )
                },
                Storage::Packed(p) if piece.count <= 4 => unsafe {
                    avx2_packed::short_groups(p, input, piece.output, range.start, range.end)
                },
                Storage::Packed(p) => unsafe {
                    let panel = std::slice::from_raw_parts(self.panel, self.panel_len);
                    avx2_packed::project_prefill_groups(
                        p,
                        &panel[piece.panel_offset..],
                        piece.count,
                        piece.output,
                        range.start,
                        range.end,
                        scratch,
                    )
                },
                Storage::Quant(p) => unsafe {
                    p.project_groups(input, piece.output, range.start, range.end)
                },
                Storage::Encoded(_) => unreachable!("unsplittable rows run on the caller"),
            }
        }
    }
}

impl Team {
    pub(in crate::cpu) fn project_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        inputs: [&[f32]; N],
        outputs: [&mut [f32]; N],
        count: usize,
    ) -> Result<()> {
        let mut outputs = outputs.into_iter();
        let mut jobs: [Projection<'_>; N] = std::array::from_fn(|i| Projection {
            matrix: matrices[i],
            input: inputs[i],
            output: outputs.next().expect("one output per matrix"),
            count,
        });
        self.project_rows(&mut jobs, &mut [Piece::default(); N])
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::cpu) fn project_varied(&self, jobs: &mut [Projection<'_>]) -> Result<()> {
        let mut pieces = vec![Piece::default(); jobs.len()];
        self.project_rows(jobs, &mut pieces)
    }

    fn project_rows(&self, jobs: &mut [Projection<'_>], pieces: &mut [Piece]) -> Result<()> {
        let mut total = 0;
        for (job, p) in jobs.iter_mut().zip(pieces.iter_mut()) {
            let m = job.matrix;
            if job.count == 0
                || job.count.checked_mul(m.columns()) != Some(job.input.len())
                || job
                    .count
                    .checked_mul(m.rows())
                    .is_none_or(|len| len > job.output.len())
            {
                return Err(Error::invalid("CPU grouped projection shape mismatch"));
            }
            let split = matches!(m.kernel, CpuKernel::Avx2Packed | CpuKernel::AvxVnni)
                && match &m.storage {
                    Storage::Packed(packed) => !packed.exact_only,
                    Storage::Quant(_) => true,
                    Storage::Encoded(_) => false,
                };
            let first = total;
            if split {
                total += m.rows().div_ceil(LANES);
            }
            *p = Piece {
                matrix: m,
                input: job.input.as_ptr(),
                input_len: job.input.len(),
                output: job.output.as_mut_ptr(),
                count: job.count,
                first,
                end: total,
                panel_offset: 0,
            };
        }
        let mut state = self
            .dispatch
            .lock()
            .map_err(|_| Error::invalid("CPU team lock poisoned"))?;
        if state.failed {
            return Err(Error::invalid("CPU team failed in an earlier operation"));
        }
        if total < self.threads * 4 {
            for j in jobs {
                j.matrix.project_serial(
                    j.input,
                    &mut j.output[..j.count * j.matrix.rows()],
                    j.count,
                );
            }
            return Ok(());
        }
        #[cfg(feature = "cpu-timing")]
        let _timer = jobs
            .iter()
            .any(|j| matches!(j.matrix.storage, Storage::Packed(_)))
            .then(|| crate::cpu_timing::ProjectionTimer::start(true));
        let mut previous = None;
        let mut previous_q8 = None;
        let mut used = 0;
        let mut used_q8 = 0;
        for (j, p) in jobs.iter_mut().zip(pieces.iter_mut()) {
            if p.first == p.end {
                j.matrix.project_serial(
                    j.input,
                    &mut j.output[..j.count * j.matrix.rows()],
                    j.count,
                );
            } else if j.matrix.kernel == CpuKernel::AvxVnni
                && matches!(j.matrix.storage, Storage::Packed(_))
            {
                let key = (j.input.as_ptr(), j.input.len(), j.matrix.columns());
                if let Some((old, offset)) = previous_q8
                    && old == key
                {
                    p.panel_offset = offset;
                } else {
                    let blocks = j.count * (j.matrix.columns() / Q8_VALUES);
                    let end = used_q8 + blocks;
                    if state.q8_panel.len() < end {
                        state.q8_panel.resize(end, Q8ActBlock::default());
                    }
                    #[cfg(feature = "cpu-timing")]
                    let started = std::time::Instant::now();
                    // SAFETY: `CpuKernel::AvxVnni` validated AVX2 + AVX-VNNI.
                    unsafe {
                        vnni_balanced::prepare_q8_1(
                            j.input,
                            j.matrix.columns(),
                            &mut state.q8_panel[used_q8..end],
                        )
                    };
                    #[cfg(feature = "cpu-timing")]
                    crate::cpu_timing::record_activation_preparation(started.elapsed());
                    p.panel_offset = used_q8;
                    previous_q8 = Some((key, used_q8));
                    used_q8 = end;
                }
            } else if j.count > 4 && matches!(j.matrix.storage, Storage::Packed(_)) {
                // Consecutive projections of the same rows (including expert
                // gate and up) share one panel. Offsets survive Vec growth.
                let key = (j.input.as_ptr(), j.input.len(), j.matrix.columns());
                if let Some((old, offset)) = previous
                    && old == key
                {
                    p.panel_offset = offset;
                } else {
                    #[cfg(feature = "cpu-timing")]
                    let started = std::time::Instant::now();
                    let end = used + j.count.div_ceil(LANES) * j.matrix.columns();
                    if state.panel.len() < end {
                        state.panel.resize(end, [0.0; LANES]);
                    }
                    avx2_packed::prepare(j.input, j.matrix.columns(), &mut state.panel[used..end]);
                    #[cfg(feature = "cpu-timing")]
                    crate::cpu_timing::record_activation_preparation(started.elapsed());
                    p.panel_offset = used;
                    previous = Some((key, used));
                    used = end;
                }
            }
        }
        let next = AtomicUsize::new(0);
        let job = Job {
            pieces: pieces.as_ptr(),
            matrices: pieces.len(),
            panel: state.panel.as_ptr(),
            panel_len: used,
            q8_panel: state.q8_panel.as_ptr(),
            q8_panel_len: used_q8,
            next: &next,
            grain: total.div_ceil(self.threads * 8).next_multiple_of(4),
            end: total,
        };
        dispatch(&mut state, job)
    }
}

fn dispatch(state: &mut Dispatch, job: Job) -> Result<()> {
    state.pool.publish(Command::Project(job));
    let caller_err =
        catch_unwind(AssertUnwindSafe(|| unsafe { job.run(&mut state.scratch) })).is_err();
    let worker_err = state.pool.wait_workers();
    if caller_err || worker_err {
        state.failed = true;
        return Err(Error::invalid("CPU worker projection failed"));
    }
    Ok(())
}
