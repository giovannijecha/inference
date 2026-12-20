//! Generic causal depthwise dilated 1D convolution with SiLU activation and
//! residual addition (used by per-layer embedding mixers).

use crate::{Error, Result};

/// Persistent causal history for a depthwise dilated 1D convolution.
/// Stores the last `state_len = (kernel_size - 1) * dilation` token vectors
/// in chronological order (`[oldest .. newest]`).
#[derive(Clone, Debug)]
pub(crate) struct DilatedConvState {
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    state_len: usize,
    history: Vec<f32>,
}

#[allow(dead_code)] // Optional device operation.
impl DilatedConvState {
    pub(crate) fn new(channels: usize, kernel_size: usize, dilation: usize) -> Result<Self> {
        if channels == 0 || kernel_size == 0 || dilation == 0 {
            return Err(Error::invalid("dilated conv parameters must be positive"));
        }
        let state_len = (kernel_size - 1)
            .checked_mul(dilation)
            .ok_or_else(|| Error::invalid("dilated conv state length overflow"))?;
        let total = state_len
            .checked_mul(channels)
            .ok_or_else(|| Error::invalid("dilated conv state size overflow"))?;
        Ok(Self {
            channels,
            kernel_size,
            dilation,
            state_len,
            history: vec![0.0_f32; total],
        })
    }

    pub(crate) fn reset(&mut self) {
        self.history.fill(0.0);
    }

    pub(crate) fn snapshot(&self) -> Vec<f32> {
        self.history.clone()
    }

    pub(crate) fn restore(&mut self, saved: &[f32]) -> Result<()> {
        if saved.len() != self.history.len() {
            return Err(Error::invalid("dilated conv snapshot size mismatch"));
        }
        self.history.copy_from_slice(saved);
        Ok(())
    }

    /// Evaluates `output[t, c] = residual[t, c] + silu(sum_{k=0..K} w[k, c] * seq[t - (K-1-k)*D, c])`
    /// where `weight` is stored in GGUF layout `[kernel_size, channels]` (contiguous per channel:
    /// channel `c` has taps `weight[c * kernel_size + k]`, matching `[K, C]` in column-major GGUF).
    pub(crate) fn step_silu_add(
        &mut self,
        input: &[f32],
        residual: &[f32],
        weight: &[f32],
        output: &mut [f32],
        count: usize,
    ) -> Result<()> {
        let c = self.channels;
        let k = self.kernel_size;
        let d = self.dilation;
        let sl = self.state_len;
        if input.len() < count * c
            || residual.len() < count * c
            || output.len() < count * c
            || weight.len() != k * c
        {
            return Err(Error::invalid("dilated conv buffer dimension mismatch"));
        }
        for t in 0..count {
            let out_row = &mut output[t * c..(t + 1) * c];
            let res_row = &residual[t * c..(t + 1) * c];
            for ch in 0..c {
                let mut acc = 0.0_f32;
                let w_base = ch * k;
                for tap in 0..k {
                    let lag = (k - 1 - tap) * d;
                    let sample = if lag == 0 {
                        input[t * c + ch]
                    } else if t >= lag {
                        input[(t - lag) * c + ch]
                    } else {
                        let hist_idx = sl + t - lag;
                        self.history[hist_idx * c + ch]
                    };
                    acc += weight[w_base + tap] * sample;
                }
                let act = acc / (1.0 + (-acc).exp());
                out_row[ch] = res_row[ch] + act;
            }
        }
        if sl > 0 {
            if count >= sl {
                let start = (count - sl) * c;
                self.history.copy_from_slice(&input[start..start + sl * c]);
            } else {
                let keep = sl - count;
                self.history.copy_within(count * c..sl * c, 0);
                self.history[keep * c..sl * c].copy_from_slice(&input[..count * c]);
            }
        }
        Ok(())
    }
}
