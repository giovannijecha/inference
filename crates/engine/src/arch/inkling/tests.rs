//! End-to-end synthetic & real-checkpoint tests for `inkling2_loop`.

use super::test_fixtures::build_synthetic_inkling_gguf;
use crate::{CpuKernel, Device, Model, test_support::FileFixture};

#[test]
fn inkling_rejects_varying_loop_and_vision_tensors() {
    let vary = FileFixture::write(&build_synthetic_inkling_gguf(true, false));
    let err = Model::load_on(vary.path(), Device::Cpu(CpuKernel::Scalar))
        .err()
        .expect("loop.varying=true must be rejected");
    assert!(err.to_string().contains("varying"), "unexpected err: {err}");

    let vis = FileFixture::write(&build_synthetic_inkling_gguf(false, true));
    let err = Model::load_on(vis.path(), Device::Cpu(CpuKernel::Scalar))
        .err()
        .expect("vision tensor must be rejected");
    assert!(err.to_string().contains("vision"), "unexpected err: {err}");
}

#[test]
fn inkling_cpu_prefill_matches_step_by_step() {
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let model = Model::load_on(f.path(), Device::Cpu(CpuKernel::Scalar)).unwrap();
    let prompt: Vec<u32> = (1..22).collect(); // > swa=16 to exercise ring wrap + log_scale_floor=4!

    let mut s_all = model.session(64).unwrap();
    let l_all = s_all.prefill(&prompt).unwrap().to_vec();

    let mut s_step = model.session(64).unwrap();
    let mut l_step = Vec::new();
    for &t in &prompt {
        l_step = s_step.prefill(&[t]).unwrap().to_vec();
    }
    let max_d = l_all
        .iter()
        .zip(&l_step)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-5, "CPU prefill vs step max_d={max_d}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn inkling_cuda_strict_balanced_radix_and_batch_match_cpu_scalar() {
    use crate::{CudaCompute, DecodeMode, DecodeStep, KvPrecision, LoadOptions};

    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let cpu_model = Model::load_on(f.path(), Device::Cpu(CpuKernel::Scalar)).unwrap();
    let prompt: Vec<u32> = (1..22).collect();
    let mut cpu_s = cpu_model.session(64).unwrap();
    let ref_logits = cpu_s.prefill(&prompt).unwrap().to_vec();
    let ref_next = cpu_s.prefill(&[5]).unwrap().to_vec();

    // 1. CUDA strict (F32 KV) exact parity vs CPU scalar
    let strict_m = Model::load_on(
        f.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        },
    )
    .unwrap();
    let mut s = strict_m.session(64).unwrap();
    let got = s.prefill(&prompt).unwrap().to_vec();
    let max_d = got
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 2e-4, "CUDA strict prefill max_d={max_d}");
    let got_next = s.prefill(&[5]).unwrap().to_vec();
    let max_d2 = got_next
        .iter()
        .zip(&ref_next)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d2 < 2e-4, "CUDA strict decode max_d={max_d2}");

    // 2. CUDA balanced across F16, Q8_0, Q4_0 + Radix prefix cache + C=2 continuous batching
    for (prec, tol) in [
        (KvPrecision::F16, 0.08_f32),
        (KvPrecision::Q8_0, 0.10),
        (KvPrecision::Q4_0, 0.60),
    ] {
        let bal_m = Model::load_on_configured(
            f.path(),
            Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::Balanced,
            },
            LoadOptions {
                kv_precision: Some(prec),
                ..Default::default()
            },
        )
        .unwrap();
        let mut s1 = bal_m.session(64).unwrap();
        let l1 = s1.prefill(&prompt[..16]).unwrap().to_vec();
        let _ = l1;
        s1.save_prefix(&prompt[..16]).unwrap();
        let l1_end = s1.prefill(&prompt[16..]).unwrap().to_vec();
        let max_b = l1_end
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_b < tol, "CUDA balanced prec={prec:?} max_b={max_b}");

        // Radix hit on second session sharing prompt[..16]
        let mut s2 = bal_m.session(64).unwrap();
        let hit = s2.prefill_cached(&prompt).unwrap();
        assert_eq!(hit, 16, "expected 16-token Radix hit");
        let l2_end = s2.prefill(&prompt[hit..]).unwrap().to_vec();
        let radix_d = l1_end
            .iter()
            .zip(&l2_end)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            radix_d < 1e-4,
            "Radix hit mismatch prec={prec:?} d={radix_d}"
        );

        // C=2 continuous batching vs serial decode
        let serial = s1.prefill(&[5]).unwrap().to_vec();
        let mut s3 = bal_m.session(64).unwrap();
        let _ = s3.prefill(&prompt).unwrap();
        let mut steps = [
            DecodeStep::new(&mut s2, 5, DecodeMode::Logits),
            DecodeStep::new(&mut s3, 7, DecodeMode::Logits),
        ];
        bal_m.decode_batch(&mut steps).unwrap();
        let batch_l0 = steps[0].scores().unwrap();
        let bd = serial
            .iter()
            .zip(batch_l0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bd < 2e-3, "C=2 batch mismatch prec={prec:?} bd={bd}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires INFERENCE_TEST_INKLING_GGUF on WSL ext4"]
fn real_inkling_gguf_logits_match_reference() {
    use crate::{CudaCompute, KvPrecision, LoadOptions};

    let path = std::env::var("INFERENCE_TEST_INKLING_GGUF")
        .expect("set INFERENCE_TEST_INKLING_GGUF to Inkling-2-Mini-NVFP4.gguf");
    let compute = match std::env::var("INFERENCE_TEST_PROFILE").as_deref() {
        Ok("strict") => CudaCompute::F32,
        _ => CudaCompute::Balanced,
    };
    let kv = if compute == CudaCompute::F32 {
        Some(KvPrecision::F32)
    } else {
        Some(KvPrecision::F16)
    };
    let model = Model::load_on_configured(
        &path,
        Device::Cuda {
            ordinal: 0,
            compute,
        },
        LoadOptions {
            context: Some(2048),
            kv_precision: kv,
            ..Default::default()
        },
    )
    .unwrap();
    let prompt_ids = model.tokenizer().encode("The capital of Italy is").unwrap();
    assert_eq!(prompt_ids, vec![371, 151451, 149879, 165985, 149884]);
    let mut sess = model.session(2048).unwrap();
    let logits = sess.prefill(&prompt_ids).unwrap().to_vec();

    // Compute log_softmax top-5
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx + logits.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v - lse))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("INKLING TOP-5 ({compute:?}): {:?}", &indexed[..5]);
    assert_eq!(
        indexed[0].0,
        169305,
        "expected top-1 ' Rome' (169305), got {:?}",
        &indexed[..5]
    );

    // Greedy 12-token continuation
    let mut generated = vec![indexed[0].0 as u32];
    for _ in 0..11 {
        let next = sess
            .prefill(&[*generated.last().unwrap()])
            .unwrap()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        generated.push(next);
    }
    let text = model.tokenizer().decode(&generated).unwrap();
    eprintln!("INKLING GREEDY 12: {text:?}");
    assert!(
        text.starts_with(" Rome"),
        "unexpected continuation: {text:?}"
    );
}
