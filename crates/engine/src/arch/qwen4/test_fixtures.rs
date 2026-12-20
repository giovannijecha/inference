//! Synthetic Qwen4 network builders shared by CPU and CUDA parity tests.

use std::{io::Write, sync::Arc};

use super::super::{
    config::{Config, LayerKind, PleConfig},
    ops::Qwen4Ops,
    ple::PleTable,
    weights::{
        CpuLayerExperts, DeltaWeights, ExpertStore, FullAttnWeights, HcWeights, Layer,
        MixerWeights, Network, PleLayerWeights, SharedExpertWeights,
    },
};
use crate::{
    CpuKernel,
    cpu::{Cpu, attention::sparse_indexer::SparseIndexConfig},
    format::gguf::lazy::LazyTensor,
    ops::{Heads, Ops, WeightType},
    runtime::kv::KvPrecision,
};

pub(super) fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for block in vals.chunks_exact(32) {
        let max_abs = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let d = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        for &v in block {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

pub(in super::super) fn tiny_config() -> Config {
    let rotary_dim = 16;
    let rotary_freqs = (0..rotary_dim / 2)
        .map(|i| (10_000.0_f64).powf(-(2.0 * i as f64) / rotary_dim as f64) as f32)
        .collect();
    Config {
        main_layers: 3,
        nextn_layers: 0,
        vocab: 24,
        width: 32,
        context_limit: 64,
        epsilon: 1e-6,
        heads: Heads {
            query: 4,
            kv: 2,
            width: 32,
        },
        rotary_dim,
        rotary_freqs,
        hc_count: 4,
        hc_low_rank: 8,
        expert_count: 8,
        expert_used_count: 2,
        expert_ffn: 32,
        shared_ffn: 32,
        ssm_conv_kernel: 4,
        ssm_key_head_dim: 8,
        ssm_value_head_dim: 8,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 4,
        indexer: SparseIndexConfig {
            num_q_heads: 2,
            head_dim: 32,
            rotary_dim,
            compress_ratio: 2,
            top_k_tokens: 4,
        },
        layers: vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::FullSparseGqa { compress_ratio: 2 },
        ],
        ple: Some(PleConfig {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            conv_dilation: 3,
            eos_token_id: 23,
            head_dim: 8,
            multipliers: vec![1_315_423_911, 2_654_435_761, 4_050_313_137],
            head_offsets: vec![0, 11, 24, 41],
            head_vocab_sizes: vec![11, 13, 17, 19],
        }),
    }
}

pub(super) fn create_unique_ple_file_at(
    dir: &std::path::Path,
    total_rows: usize,
    start_seq: u64,
    payload: &[u8],
) -> std::io::Result<(std::fs::File, std::path::PathBuf)> {
    for attempt in 0..64u64 {
        let seq = start_seq.wrapping_add(attempt);
        let path = dir.join(format!(
            "inference_qwen4_ple_test_{}_{}_{}.bin",
            std::process::id(),
            total_rows,
            seq
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            opts.custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
        }
        match opts.open(&path) {
            Ok(mut f) => {
                #[cfg(not(windows))]
                std::fs::remove_file(&path)?;
                f.write_all(payload)?;
                return Ok((f, path));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "exhausted unique Qwen4 PLE fixture paths",
    ))
}

pub(super) fn make_ple_table_with_seed(cfg: &Config, seed: u64) -> (PleTable, std::path::PathBuf) {
    static NEXT_PLE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pcfg = cfg.ple.as_ref().unwrap().clone();
    let total_rows = pcfg.total_rows();
    let vals = det_f32(seed, total_rows * pcfg.head_dim, 0.25);
    let seq = NEXT_PLE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (f, path) =
        create_unique_ple_file_at(&std::env::temp_dir(), total_rows, seq, &f32_bytes(&vals))
            .unwrap();
    let lazy = LazyTensor::from_test_file(Arc::new(f), WeightType::F32, pcfg.head_dim, total_rows)
        .unwrap();
    (PleTable::from_lazy(pcfg, lazy).unwrap(), path)
}

fn make_ple_table(cfg: &Config) -> PleTable {
    make_ple_table_with_seed(cfg, 9901).0
}

struct RawExperts {
    gate: Vec<Vec<u8>>,
    up: Vec<Vec<u8>>,
    down: Vec<Vec<u8>>,
}

struct SharedWeights<D: Qwen4Ops> {
    embedding: D::Matrix,
    output_hc_norm: D::Vector,
    output_hc_down: D::Matrix,
    output_hc_up: D::Matrix,
    output: D::Matrix,
    layers: Vec<Layer<D>>,
    raw_exps: Vec<RawExperts>,
}

fn build_shared_and_raw<D: Qwen4Ops>(device: &D, cfg: &Config) -> SharedWeights<D> {
    let w = cfg.width;
    let sw = cfg.stream_width();
    let lr = cfg.hc_low_rank;
    let inj = lr + cfg.hc_count;
    let mat_f32 = |seed: u64, cols: usize, rows: usize, sc: f32| -> D::Matrix {
        device
            .matrix(
                WeightType::F32,
                cols,
                rows,
                f32_bytes(&det_f32(seed, cols * rows, sc)),
            )
            .unwrap()
    };
    let vec_norm = |seed: u64, len: usize| -> D::Vector {
        let v: Vec<f32> = det_f32(seed, len, 0.1)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect();
        device.vector(v).unwrap()
    };

    let embedding = mat_f32(101, w, cfg.vocab, 0.25);
    let output_hc_norm = vec_norm(102, sw);
    let output_hc_down = mat_f32(103, sw, lr, 0.12);
    let output_hc_up = mat_f32(104, lr, sw, 0.12);
    let output = mat_f32(105, w, cfg.vocab, 0.18);

    let mut layers = Vec::with_capacity(cfg.main_layers);
    let mut raw_exps = Vec::with_capacity(cfg.main_layers);
    for l in 0..cfg.main_layers {
        let base = 1000 + (l as u64) * 100;
        let hc_attn = HcWeights {
            norm: vec_norm(base + 1, sw),
            down_inject: mat_f32(base + 2, sw, inj, 0.12),
            up: mat_f32(base + 3, lr, sw, 0.12),
        };
        let mixer = match cfg.layers[l] {
            LayerKind::DeltaNet => MixerWeights::DeltaNet(DeltaWeights {
                qkv_gate: mat_f32(base + 10, w, cfg.ssm_qkv_gate_dim(), 0.15),
                beta_alpha: mat_f32(base + 11, w, 2 * cfg.ssm_num_v_heads, 0.15),
                conv1d: device
                    .vector(det_f32(
                        base + 12,
                        cfg.ssm_conv_kernel * cfg.ssm_qkv_dim(),
                        0.2,
                    ))
                    .unwrap(),
                ssm_a: device
                    .vector(
                        det_f32(base + 13, cfg.ssm_num_v_heads, 0.5)
                            .into_iter()
                            .map(|v| -(v.exp()))
                            .collect(),
                    )
                    .unwrap(),
                dt_bias: device
                    .vector(det_f32(base + 14, cfg.ssm_num_v_heads, 0.4))
                    .unwrap(),
                norm: vec_norm(base + 15, cfg.ssm_value_head_dim),
                out: mat_f32(base + 16, cfg.ssm_value_dim(), w, 0.15),
            }),
            LayerKind::FullSparseGqa { .. } => MixerWeights::FullSparseGqa(FullAttnWeights {
                q: mat_f32(base + 20, w, 2 * cfg.heads.query_width(), 0.15),
                k: mat_f32(base + 21, w, cfg.heads.kv_width(), 0.15),
                v: mat_f32(base + 22, w, cfg.heads.kv_width(), 0.15),
                q_norm: vec_norm(base + 23, cfg.heads.width),
                k_norm: vec_norm(base + 24, cfg.heads.width),
                output: mat_f32(base + 25, cfg.heads.query_width(), w, 0.15),
                idx_q_proj: mat_f32(
                    base + 26,
                    w,
                    cfg.indexer.num_q_heads * cfg.indexer.head_dim,
                    0.15,
                ),
                idx_k_proj: mat_f32(base + 27, w, cfg.indexer.head_dim, 0.15),
                idx_q_norm: vec_norm(base + 28, cfg.indexer.head_dim),
                idx_k_norm: vec_norm(base + 29, cfg.indexer.head_dim),
            }),
        };
        let ple = if l == 1 {
            Some(PleLayerWeights {
                key: mat_f32(base + 30, w, sw, 0.15),
                value: mat_f32(base + 31, w, w, 0.15),
                norm_key: vec_norm(base + 32, sw),
                norm_query: vec_norm(base + 33, sw),
                norm_conv: vec_norm(base + 34, sw),
                conv1d: device.vector(det_f32(base + 35, 4 * sw, 0.2)).unwrap(),
            })
        } else {
            None
        };
        let hc_ffn = HcWeights {
            norm: vec_norm(base + 40, sw),
            down_inject: mat_f32(base + 41, sw, inj, 0.12),
            up: mat_f32(base + 42, lr, sw, 0.12),
        };
        let router = mat_f32(base + 50, w, cfg.expert_count, 0.2);
        let shared = SharedExpertWeights {
            gate_inp: mat_f32(base + 51, w, 1, 0.2),
            gate: mat_f32(base + 52, w, cfg.shared_ffn, 0.15),
            up: mat_f32(base + 53, w, cfg.shared_ffn, 0.15),
            down: mat_f32(base + 54, cfg.shared_ffn, w, 0.15),
        };
        layers.push(Layer {
            hc_attn,
            mixer,
            ple,
            hc_ffn,
            router,
            shared,
        });

        let mut g_exps = Vec::with_capacity(cfg.expert_count);
        let mut u_exps = Vec::with_capacity(cfg.expert_count);
        let mut d_exps = Vec::with_capacity(cfg.expert_count);
        for e in 0..cfg.expert_count {
            let eb = base + 60 + (e as u64) * 3;
            g_exps.push(encode_q8_0(&det_f32(eb, w * cfg.expert_ffn, 0.15)));
            u_exps.push(encode_q8_0(&det_f32(eb + 1, w * cfg.expert_ffn, 0.15)));
            d_exps.push(encode_q8_0(&det_f32(eb + 2, cfg.expert_ffn * w, 0.15)));
        }
        raw_exps.push(RawExperts {
            gate: g_exps,
            up: u_exps,
            down: d_exps,
        });
    }
    SharedWeights {
        embedding,
        output_hc_norm,
        output_hc_down,
        output_hc_up,
        output,
        layers,
        raw_exps,
    }
}

pub(super) fn build_cpu_network(cfg: Config) -> Network<Cpu> {
    let device = Cpu::serial(CpuKernel::Scalar);
    let sw = build_shared_and_raw(&device, &cfg);
    let cpu_exps = sw
        .raw_exps
        .into_iter()
        .map(|re| CpuLayerExperts {
            gate: re
                .gate
                .into_iter()
                .map(|b| {
                    device
                        .matrix(WeightType::Q8_0, cfg.width, cfg.expert_ffn, b)
                        .unwrap()
                })
                .collect(),
            up: re
                .up
                .into_iter()
                .map(|b| {
                    device
                        .matrix(WeightType::Q8_0, cfg.width, cfg.expert_ffn, b)
                        .unwrap()
                })
                .collect(),
            down: re
                .down
                .into_iter()
                .map(|b| {
                    device
                        .matrix(WeightType::Q8_0, cfg.expert_ffn, cfg.width, b)
                        .unwrap()
                })
                .collect(),
        })
        .collect();
    let rotary_freqs = device.rotary_frequencies(cfg.rotary_freqs.clone()).unwrap();
    let ple_table = Some(make_ple_table(&cfg));
    Network {
        device,
        config: cfg,
        kv_precision: KvPrecision::F32,
        kv_tier: crate::runtime::kv::SparseKvTier::Vram,
        placement_summary: None,
        #[cfg(feature = "cuda")]
        cuda_meta: super::super::admission::CudaMeta::empty(),
        rotary_freqs,
        embedding: sw.embedding,
        ple_table,
        layers: sw.layers,
        mtp: None,
        mtp_draft_depth: 0,
        experts: ExpertStore::Cpu(cpu_exps),
        output_hc_norm: sw.output_hc_norm,
        output_hc_down: sw.output_hc_down,
        output_hc_up: sw.output_hc_up,
        output: sw.output,
    }
}

#[cfg(feature = "cuda")]
pub(in super::super) fn build_cuda_network(
    cfg: Config,
    compute: crate::CudaCompute,
) -> Network<crate::cuda::Cuda> {
    use super::super::weights::CudaMoeInner;
    use crate::cuda::{
        Cuda,
        moe::cache::{DisjointExpertCache, LayerExpertSpec},
    };
    use std::sync::Mutex;

    let device = Cuda::open(0, compute).unwrap();
    let guard = device.enter().unwrap();
    device.begin_weights().unwrap();
    let sw = build_shared_and_raw(&device, &cfg);
    device.finish_weights().unwrap();

    let specs: Vec<LayerExpertSpec> = (0..cfg.main_layers)
        .map(|_| {
            LayerExpertSpec::new(
                cfg.expert_count,
                cfg.width,
                cfg.expert_ffn,
                WeightType::Q8_0,
                WeightType::Q8_0,
                WeightType::Q8_0,
            )
            .unwrap()
        })
        .collect();
    let gpu_slots = vec![4_usize; cfg.main_layers];
    let ram_slots = vec![4_usize; cfg.main_layers];
    let backings: Vec<Option<crate::cuda::moe::cache::LayerDiskBacking>> =
        (0..cfg.main_layers).map(|_| None).collect();
    let cache = DisjointExpertCache::build(
        &device,
        &specs,
        &gpu_slots,
        &ram_slots,
        backings,
        |l, e, g, u, d| {
            g.copy_from_slice(&sw.raw_exps[l].gate[e]);
            u.copy_from_slice(&sw.raw_exps[l].up[e]);
            d.copy_from_slice(&sw.raw_exps[l].down[e]);
            Ok(())
        },
    )
    .unwrap();
    let moe_inner = CudaMoeInner { cache };
    let kv_precision = if device.is_balanced() {
        KvPrecision::Q4_0
    } else {
        KvPrecision::F32
    };
    let rotary_freqs = device.rotary_frequencies(cfg.rotary_freqs.clone()).unwrap();
    let ple_table = Some(make_ple_table(&cfg));
    drop(guard);
    Network {
        device,
        config: cfg,
        kv_precision,
        kv_tier: crate::runtime::kv::SparseKvTier::Vram,
        placement_summary: Some("synthetic".to_string()),
        #[cfg(feature = "cuda")]
        cuda_meta: super::super::admission::CudaMeta::empty(),
        rotary_freqs,
        embedding: sw.embedding,
        ple_table,
        layers: sw.layers,
        mtp: None,
        mtp_draft_depth: 0,
        experts: ExpertStore::Cuda(Box::new(Mutex::new(moe_inner))),
        output_hc_norm: sw.output_hc_norm,
        output_hc_down: sw.output_hc_down,
        output_hc_up: sw.output_hc_up,
        output: sw.output,
    }
}
