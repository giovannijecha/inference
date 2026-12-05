//! Dense Qwen3: pre-norm attention with Q/K RMSNorm, full RoPE and SwiGLU.

use crate::{
    Error, Result,
    cpu::{self, Heads, KvCache, Matrix},
    gguf::Gguf,
};

const MAX_CONTEXT: usize = 1024;
const MAX_KV_BYTES: usize = 256 << 20;

struct Config {
    width: usize,
    hidden: usize,
    layers: usize,
    context: usize,
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
    epsilon: f32,
    theta: f32,
}

impl Config {
    fn read(gguf: &Gguf) -> Result<Self> {
        let supported = [
            "qwen3.embedding_length",
            "qwen3.feed_forward_length",
            "qwen3.block_count",
            "qwen3.context_length",
            "qwen3.attention.head_count",
            "qwen3.attention.head_count_kv",
            "qwen3.attention.key_length",
            "qwen3.attention.value_length",
            "qwen3.attention.layer_norm_rms_epsilon",
            "qwen3.rope.freq_base",
            "qwen3.rope.dimension_count",
        ];
        if let Some(key) = gguf
            .keys()
            .find(|key| key.starts_with("qwen3.") && !supported.contains(key))
        {
            return Err(Error::unsupported(format!("Qwen3 metadata {key}")));
        }
        let config = Self {
            width: dimension(gguf, "qwen3.embedding_length", 4096)?,
            hidden: dimension(gguf, "qwen3.feed_forward_length", 16_384)?,
            layers: dimension(gguf, "qwen3.block_count", 64)?,
            context: dimension(gguf, "qwen3.context_length", 1 << 20)?,
            query_heads: dimension(gguf, "qwen3.attention.head_count", 64)?,
            kv_heads: dimension(gguf, "qwen3.attention.head_count_kv", 64)?,
            head_width: dimension(gguf, "qwen3.attention.key_length", 512)?,
            epsilon: gguf.f32("qwen3.attention.layer_norm_rms_epsilon")?,
            theta: gguf.f32("qwen3.rope.freq_base")?,
        };
        if !config.query_heads.is_multiple_of(config.kv_heads)
            || !config.head_width.is_multiple_of(2)
        {
            return Err(Error::invalid(
                "Qwen3 requires whole query groups and an even head width",
            ));
        }
        if dimension(gguf, "qwen3.attention.value_length", 512)? != config.head_width
            || (gguf.contains_key("qwen3.rope.dimension_count")
                && gguf.u32("qwen3.rope.dimension_count")? as usize != config.head_width)
        {
            return Err(Error::unsupported(
                "Qwen3 requires equal key/value widths and full-head RoPE",
            ));
        }
        if !config.epsilon.is_finite()
            || config.epsilon <= 0.0
            || !config.theta.is_finite()
            || config.theta < 1.0
        {
            return Err(Error::invalid("invalid Qwen3 RMSNorm epsilon or RoPE base"));
        }
        Ok(config)
    }

    fn heads(&self) -> Heads {
        Heads {
            query: self.query_heads,
            kv: self.kv_heads,
            width: self.head_width,
        }
    }

    fn query_width(&self) -> usize {
        self.heads().query_width()
    }

    fn kv_width(&self) -> usize {
        self.heads().kv_width()
    }

    fn context_limit(&self) -> usize {
        let kv_bytes_per_token = 2 * self.layers * self.kv_width() * size_of::<f32>();
        self.context
            .min(MAX_CONTEXT)
            .min(MAX_KV_BYTES / kv_bytes_per_token)
    }
}

fn dimension(gguf: &Gguf, key: &str, limit: usize) -> Result<usize> {
    gguf.dimension(key, limit)
}

struct Layer {
    attention_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    attention_out: Matrix,
    ffn_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

pub(crate) struct Network {
    config: Config,
    embedding: Matrix,
    output_norm: Vec<f32>,
    output: Option<Matrix>,
    layers: Vec<Layer>,
    rope_frequencies: Vec<f32>,
}

impl Network {
    pub(crate) fn load(mut gguf: Gguf, vocab: usize) -> Result<Self> {
        let config = Config::read(&gguf)?;
        let (width, hidden) = (config.width, config.hidden);
        let embedding = matrix(&mut gguf, "token_embd.weight", width, vocab)?;
        let output_norm = vector(&mut gguf, "output_norm.weight", width)?;
        let output = if gguf.has_tensor("output.weight") {
            Some(matrix(&mut gguf, "output.weight", width, vocab)?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let name = |suffix: &str| format!("blk.{i}.{suffix}.weight");
            layers.push(Layer {
                attention_norm: vector(&mut gguf, &name("attn_norm"), width)?,
                query: matrix(&mut gguf, &name("attn_q"), width, config.query_width())?,
                key: matrix(&mut gguf, &name("attn_k"), width, config.kv_width())?,
                value: matrix(&mut gguf, &name("attn_v"), width, config.kv_width())?,
                query_norm: vector(&mut gguf, &name("attn_q_norm"), config.head_width)?,
                key_norm: vector(&mut gguf, &name("attn_k_norm"), config.head_width)?,
                attention_out: matrix(
                    &mut gguf,
                    &name("attn_output"),
                    config.query_width(),
                    width,
                )?,
                ffn_norm: vector(&mut gguf, &name("ffn_norm"), width)?,
                gate: matrix(&mut gguf, &name("ffn_gate"), width, hidden)?,
                up: matrix(&mut gguf, &name("ffn_up"), width, hidden)?,
                down: matrix(&mut gguf, &name("ffn_down"), hidden, width)?,
            });
        }
        gguf.finish()?;
        let rope_frequencies = (0..config.head_width / 2)
            .map(|pair| {
                config
                    .theta
                    .powf(-((2 * pair) as f32) / config.head_width as f32)
            })
            .collect();
        Ok(Self {
            config,
            embedding,
            output_norm,
            output,
            layers,
            rope_frequencies,
        })
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config.context_limit()
    }

    pub(crate) fn workspace(&self, context: usize) -> Result<Workspace> {
        let config = &self.config;
        let limit = self.context_limit();
        if !(1..=limit).contains(&context) {
            return Err(Error::invalid(format!("context must be in 1..={limit}")));
        }
        let mut cache = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            cache.push(KvCache::new(context, config.heads())?);
        }
        Ok(Workspace {
            cache,
            x: vec![0.0; config.width],
            normalized: vec![0.0; config.width],
            branch: vec![0.0; config.width],
            q: vec![0.0; config.query_width()],
            k: vec![0.0; config.kv_width()],
            v: vec![0.0; config.kv_width()],
            attention: vec![0.0; config.query_width()],
            scores: vec![0.0; context],
            gate: vec![0.0; config.hidden],
            up: vec![0.0; config.hidden],
            rotations: vec![(0.0, 0.0); config.head_width / 2],
        })
    }

    pub(crate) fn forward(
        &self,
        token: u32,
        position: usize,
        work: &mut Workspace,
        logits: Option<&mut [f32]>,
    ) {
        let config = &self.config;
        for (rotation, &frequency) in work.rotations.iter_mut().zip(&self.rope_frequencies) {
            *rotation = (position as f32 * frequency).sin_cos();
        }
        self.embedding.read_row(token as usize, &mut work.x);
        for (layer, cache) in self.layers.iter().zip(&mut work.cache) {
            cpu::rms_norm(
                &work.x,
                &layer.attention_norm,
                config.epsilon,
                &mut work.normalized,
            );
            layer.query.project(&work.normalized, &mut work.q);
            layer.key.project(&work.normalized, &mut work.k);
            layer.value.project(&work.normalized, &mut work.v);
            cpu::rms_norm_heads(&mut work.q, &layer.query_norm, config.epsilon);
            cpu::rms_norm_heads(&mut work.k, &layer.key_norm, config.epsilon);
            cpu::rope(&mut work.q, &work.rotations);
            cpu::rope(&mut work.k, &work.rotations);
            cache.store(position, &work.k, &work.v);
            config.heads().attend(
                cache,
                0,
                &work.q,
                &mut work.scores[..=position],
                &mut work.attention,
            );
            layer
                .attention_out
                .project(&work.attention, &mut work.branch);
            cpu::add_in_place(&mut work.x, &work.branch);

            cpu::rms_norm(
                &work.x,
                &layer.ffn_norm,
                config.epsilon,
                &mut work.normalized,
            );
            layer.gate.project(&work.normalized, &mut work.gate);
            layer.up.project(&work.normalized, &mut work.up);
            cpu::swiglu(&mut work.gate, &work.up);
            layer.down.project(&work.gate, &mut work.branch);
            cpu::add_in_place(&mut work.x, &work.branch);
        }
        if let Some(logits) = logits {
            cpu::rms_norm(
                &work.x,
                &self.output_norm,
                config.epsilon,
                &mut work.normalized,
            );
            self.output
                .as_ref()
                .unwrap_or(&self.embedding)
                .project(&work.normalized, logits);
        }
    }
}

pub(crate) struct Workspace {
    cache: Vec<KvCache>,
    x: Vec<f32>,
    normalized: Vec<f32>,
    branch: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    rotations: Vec<(f32, f32)>,
}

fn matrix(gguf: &mut Gguf, name: &str, columns: usize, rows: usize) -> Result<Matrix> {
    gguf.matrix(name, columns, rows)
}

fn vector(gguf: &mut Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    gguf.floats(name, &[len])
}
