//! Tile traversal and output policy shared by all execution recipes.
#[cfg(feature = "cuda")]
use crate::SamplingOptions;
pub(crate) mod looped;
pub(crate) mod sampling;
pub(crate) mod speculative;
pub(crate) mod workspace;
use crate::ops::Batch;

/// A decode lane may request on-device greedy selection, on-device sampling,
/// or full F32 logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecodeMode {
    Greedy,
    Sampled(crate::SamplingOptions, f64),
    Logits,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Output {
    State,
    Logits,
    Greedy,
    Sampled(crate::SamplingOptions, f64),
}

#[cfg(feature = "cuda")]
pub(crate) enum CudaOut<'a> {
    State,
    Logits(&'a mut [f32]),
    Greedy(&'a mut [f32]),
    Sampled(&'a mut [f32], SamplingOptions, f64),
}

#[cfg(feature = "cuda")]
impl<'a> CudaOut<'a> {
    pub(crate) fn target(self) -> Option<(&'a mut [f32], Output)> {
        match self {
            Self::State => None,
            Self::Logits(host) => Some((host, Output::Logits)),
            Self::Greedy(host) => Some((host, Output::Greedy)),
            Self::Sampled(host, options, draw) => Some((host, Output::Sampled(options, draw))),
        }
    }
}

impl Output {
    pub(crate) fn sample(self) -> Option<(crate::SamplingOptions, f64)> {
        match self {
            Self::Sampled(options, draw) => Some((options, draw)),
            _ => None,
        }
    }
}

pub(crate) struct Request<'a> {
    pub tokens: &'a [u32],
    pub start: usize,
    pub output: Output,
    pub logits: &'a mut [f32],
}

impl<'a> Request<'a> {
    #[cfg(feature = "cuda")]
    pub(crate) fn destination(self) -> CudaOut<'a> {
        match self.output {
            Output::State => CudaOut::State,
            Output::Logits => CudaOut::Logits(self.logits),
            Output::Greedy => CudaOut::Greedy(self.logits),
            Output::Sampled(opts, draw) => CudaOut::Sampled(self.logits, opts, draw),
        }
    }

    pub(crate) fn host(self) -> Option<&'a mut [f32]> {
        (self.output != Output::State).then_some(self.logits)
    }
}

/// Preserve scalar tails for backends that require full tiles.
pub(crate) fn tiles(
    tokens: &[u32],
    start: usize,
    capacity: usize,
    partial: bool,
) -> impl Iterator<Item = (Batch, &[u32])> {
    assert_ne!(capacity, 0);
    let mut offset = 0;
    std::iter::from_fn(move || {
        let remaining = tokens.len() - offset;
        if remaining == 0 {
            return None;
        }
        let count = if partial || remaining >= capacity {
            remaining.min(capacity)
        } else {
            1
        };
        let batch = Batch {
            start: start + offset,
            count,
        };
        let chunk = &tokens[offset..offset + count];
        offset += count;
        Some((batch, chunk))
    })
}

/// Bind physical weights once per logical step, including repeated passes.
pub(crate) fn layers<'a, T>(
    schedule: &'a crate::execution::looped::LoopSpec,
    weights: &'a [T],
) -> impl Iterator<Item = (crate::execution::looped::LogicalStep, &'a T)> {
    schedule
        .steps()
        .map(move |step| (step, &weights[step.physical_layer]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tile_offsets_preserve_scalar_and_partial_tails() {
        let ids = [1, 2, 3, 4, 5, 6, 7];
        for (partial, expected) in [
            (true, vec![(9, 4), (13, 3)]),
            (false, vec![(9, 4), (13, 1), (14, 1), (15, 1)]),
        ] {
            let got = tiles(&ids, 9, 4, partial)
                .map(|(b, t)| {
                    assert_eq!(t, &ids[b.start - 9..b.start - 9 + b.count]);
                    (b.start, b.count)
                })
                .collect::<Vec<_>>();
            assert_eq!(got, expected);
        }
    }
}
