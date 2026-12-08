//! Incremental depthwise convolution with one causal history per channel.

#[cfg_attr(test, derive(Clone))]
pub(crate) struct ShortConv {
    history: Vec<f32>,
    taps: usize,
}

impl ShortConv {
    pub(crate) fn new(channels: usize, taps: usize) -> Self {
        Self {
            history: vec![0.0; channels * taps],
            taps,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.history.fill(0.0);
    }

    /// Causal cross-correlation with the stored GGUF order (oldest tap first).
    /// A time slot at the current position replaces the oldest history slot.
    pub(crate) fn step(
        &mut self,
        position: usize,
        input: &[f32],
        filters: &[f32],
        dst: &mut [f32],
    ) {
        let width = input.len();
        let slot = (position % self.taps) * width;
        self.history[slot..slot + width].copy_from_slice(input);
        for (channel, (weights, out)) in filters.chunks_exact(self.taps).zip(dst).enumerate() {
            *out = weights.iter().enumerate().fold(0.0, |sum, (tap, w)| {
                let time = (position + 1 + tap) % self.taps;
                sum + *w * self.history[time * width + channel]
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_starts_zero_and_evicts_old_positions_without_mixing_channels() {
        let mut conv = ShortConv::new(2, 3);
        let mut out = [0.0; 2];
        let kernel = [1.0, 2.0, 4.0, -1.0, 3.0, 2.0];
        for (t, (input, expected)) in [
            ([1.0, -1.0], [4.0, -2.0]),
            ([2.0, -2.0], [10.0, -7.0]),
            ([3.0, -3.0], [17.0, -11.0]),
            ([4.0, -4.0], [24.0, -15.0]),
        ]
        .into_iter()
        .enumerate()
        {
            conv.step(t, &input, &kernel, &mut out);
            assert_eq!(out, expected);
        }
    }
}
