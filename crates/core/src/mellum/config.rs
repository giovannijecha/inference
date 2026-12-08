use crate::{Error, Result, gguf::Gguf, ops::Heads};

pub(super) const WIDTH: usize = 2304;
pub(super) const INNER: usize = 896;
pub(super) const EXPERTS: usize = 64;
pub(super) const ACTIVE: usize = 8;
pub(super) const LAYERS: usize = 28;
pub(super) const WINDOW: usize = 1024;
pub(super) const VOCAB: usize = 98_304;
pub(super) const HEADS: Heads = Heads {
    query: 32,
    kv: 4,
    width: 128,
};

pub(super) struct Config {
    pub(super) sliding: Vec<bool>,
    pub(super) epsilon: f32,
    pub(super) amplitude: f32,
    pub(super) full_freqs: Vec<f32>,
    pub(super) local_freqs: Vec<f32>,
    pub(super) file_type: u32,
}

impl Config {
    pub(super) fn read(gguf: &Gguf, vocab: usize) -> Result<Self> {
        Self::read_profile(gguf, vocab, false)
    }

    pub(super) fn read_draft(gguf: &Gguf, vocab: usize) -> Result<Self> {
        Self::read_profile(gguf, vocab, true)
    }

    fn read_profile(gguf: &Gguf, vocab: usize, draft: bool) -> Result<Self> {
        let layers = if draft { LAYERS + 1 } else { LAYERS };
        let dims = [
            ("mellum.block_count", layers),
            ("mellum.embedding_length", WIDTH),
            ("mellum.feed_forward_length", INNER * ACTIVE),
            ("mellum.expert_feed_forward_length", INNER),
            ("mellum.expert_count", EXPERTS),
            ("mellum.expert_used_count", ACTIVE),
            ("mellum.attention.head_count", HEADS.query),
            ("mellum.attention.head_count_kv", HEADS.kv),
            ("mellum.attention.key_length", HEADS.width),
            ("mellum.attention.value_length", HEADS.width),
            ("mellum.attention.sliding_window", WINDOW),
            ("mellum.context_length", 131_072),
            ("mellum.rope.scaling.original_context_length", 8192),
        ];
        let scalars = [
            ("mellum.attention.layer_norm_rms_epsilon", 1.0e-6_f32),
            ("mellum.rope.freq_base", 500_000.0),
            ("mellum.rope.freq_base_swa", 500_000.0),
            ("mellum.rope.scaling.factor", 16.0),
            ("mellum.rope.scaling.yarn_beta_fast", 32.0),
            ("mellum.rope.scaling.yarn_beta_slow", 1.0),
            ("mellum.rope.scaling.yarn_attn_factor", 1.2772589),
        ];
        let rope = "mellum.rope.scaling.type";
        let pattern = "mellum.attention.sliding_window_pattern";
        for key in gguf.keys().filter(|key| key.starts_with("mellum.")) {
            if key != rope
                && key != pattern
                && !(draft && key == "mellum.nextn_predict_layers")
                && key != "mellum.expert_weights_norm"
                && key != "mellum.expert_gating_func"
                && !dims.iter().any(|&(k, _)| k == key)
                && !scalars.iter().any(|&(k, _)| k == key)
            {
                return Err(Error::unsupported(format!("Mellum metadata {key}")));
            }
        }
        for (key, value) in dims {
            if gguf.u32(key)? as usize != value {
                return Err(Error::unsupported(format!(
                    "Mellum profile requires {key} = {value}"
                )));
            }
        }
        for (key, value) in scalars {
            if gguf.f32(key)? != value {
                return Err(Error::unsupported(format!(
                    "Mellum profile requires {key} = {value}"
                )));
            }
        }
        if (gguf.contains_key("mellum.expert_weights_norm")
            && !gguf.flag("mellum.expert_weights_norm")?)
            || (gguf.contains_key("mellum.expert_gating_func")
                && gguf.u32("mellum.expert_gating_func")? != 1)
        {
            return Err(Error::unsupported("Mellum expert routing metadata"));
        }
        let sliding = gguf.bool_array(pattern)?;
        if sliding.len() != layers
            || sliding
                .iter()
                .enumerate()
                .any(|(i, &local)| local == (i % 4 == 3))
            || gguf.text(rope)? != "yarn"
            || vocab != VOCAB
        {
            return Err(Error::unsupported(
                "Mellum attention, rotary or vocabulary profile",
            ));
        }
        let file_type = gguf.u32("general.file_type")?;
        if (draft && (file_type != 32 || gguf.u32("mellum.nextn_predict_layers")? != 1))
            || (!draft && !matches!(file_type, 7 | 15 | 18))
        {
            return Err(Error::unsupported(format!(
                "Mellum profile file type {file_type}"
            )));
        }
        let theta = gguf.f32("mellum.rope.freq_base")?;
        let local_freqs: Vec<_> = (0..HEADS.width / 2)
            .map(|pair| theta.powf(-((2 * pair) as f32) / HEADS.width as f32))
            .collect();
        let full_freqs = yarn(&local_freqs, theta, 8192.0, 16.0, 32.0, 1.0);
        Ok(Self {
            sliding: sliding.to_vec(),
            epsilon: gguf.f32("mellum.attention.layer_norm_rms_epsilon")?,
            amplitude: gguf.f32("mellum.rope.scaling.yarn_attn_factor")?,
            local_freqs,
            full_freqs,
            file_type,
        })
    }
}

/// Interpolate the slow rotary frequencies and retain fast frequencies that
/// completed enough full cycles during the original training context.
fn yarn(base: &[f32], theta: f32, original: f32, factor: f32, fast: f32, slow: f32) -> Vec<f32> {
    let cutoff = |rotations: f32| {
        base.len() as f32 * (original / (std::f32::consts::TAU * rotations)).ln() / theta.ln()
    };
    let first = cutoff(fast).floor();
    let last = cutoff(slow).ceil();
    base.iter()
        .enumerate()
        .map(|(i, &frequency)| {
            let ramp = ((i as f32 - first) / (last - first)).clamp(0.0, 1.0);
            frequency * (1.0 - ramp) + (frequency / factor) * ramp
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_requires_every_prior_key_for_the_next_local_query() {
        use crate::mellum::retained_prefix;
        assert_eq!(retained_prefix(200, 80, 512), 80);
        assert_eq!(retained_prefix(1024, 600, 4096), 600);
        assert_eq!(retained_prefix(1025, 600, 4096), 0);
        assert_eq!(retained_prefix(1400, 1399, 4096), 1399);
        assert_eq!(retained_prefix(1400, 1398, 4096), 0);
        assert_eq!(retained_prefix(1400, 1400, 4096), 1400);
    }

    #[test]
    fn yarn_preserves_fast_pairs_and_interpolates_slow_pairs() {
        let base = [1.0; 64];
        let freq = yarn(&base, 500_000.0, 8192.0, 16.0, 32.0, 1.0);
        assert_eq!(freq[17], 1.0);
        assert_eq!(freq[35], 1.0 / 16.0);
        assert!(freq[24] > freq[25] && freq[25] > freq[26]);
        assert!((freq[26] - 0.5588235).abs() < 1e-6);
    }
}
