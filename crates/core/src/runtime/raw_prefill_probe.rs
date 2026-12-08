//! Exercise candidate prefill and decode through shared one-shot generation.

use super::{Model, Network};
use crate::{CudaCompute, Device, GenerationEvent, StopReason, cuda::Cuda};
use std::{env, fs, path::PathBuf, sync::atomic::Ordering, time::Instant};

#[test]
#[ignore = "requires pinned Q4 GGUF and an exclusive CUDA slot"]
fn measure_trained_raw_generation() {
    let selected = |key| env::var(key).as_deref() == Ok("1");
    let strict_rows = selected("INFERENCE_RAW_STRICT_ROWS");
    let math_mode: u8 = env::var("INFERENCE_RAW_MATH_MODE").map_or(5, |v| v.parse().unwrap());
    assert!(math_mode <= 5);
    if strict_rows {
        assert!(
            !selected("INFERENCE_ORDINARY_MMA")
                && !selected("INFERENCE_AFFINE_ROUTED")
                && !selected("INFERENCE_DOWN_MMA")
                && !selected("INFERENCE_ROUTE_WARP")
        );
        crate::cpu::LIBM_PROBE.store(math_mode, Ordering::Relaxed);
        Cuda::set_canonical_rotations(true);
    }
    let source = fs::read_to_string(env::var("INFERENCE_RAW_MANIFEST").unwrap()).unwrap();
    let mut fields = source.trim_end().split('\t');
    let name = fields.next().unwrap();
    let budget: usize = fields.next().unwrap().parse().unwrap();
    let ids: Vec<u32> = fields
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let capacity: usize = env::var("INFERENCE_RAW_CONTEXT").unwrap().parse().unwrap();
    let tile: usize = env::var("INFERENCE_RAW_TILE").unwrap().parse().unwrap();
    assert!(
        matches!(tile, 32 | 128 | 256 | 512 | 1024)
            && budget == 64
            && ids.len() + budget <= capacity
            && fields.next().is_none()
    );
    let dir = PathBuf::from(env::var("INFERENCE_RAW_OUTPUT").unwrap());
    fs::create_dir(&dir).unwrap();
    Cuda::set_q4_panel_probe(strict_rows || selected("INFERENCE_AFFINE_PANELS"));
    let load = Instant::now();
    let model = Model::load_on(
        env::var("INFERENCE_Q4_MODEL").unwrap(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        },
    )
    .unwrap();
    let load_ms = load.elapsed().as_millis();
    Cuda::set_q4_panel_probe(false);
    let Network::MellumCuda(net) = &model.network else {
        panic!("expected a resident Mellum model")
    };
    net.device()
        .routed_probe_tile
        .store(tile, Ordering::Relaxed);
    net.device()
        .set_warp_route_probe(selected("INFERENCE_ROUTE_WARP"));
    Cuda::set_q4_affine_probe(selected("INFERENCE_ORDINARY_MMA"));
    Cuda::set_routed_affine_probe(selected("INFERENCE_AFFINE_ROUTED"));
    Cuda::set_q4_masked_residual_probe(selected("INFERENCE_Q4_MASKED_RESIDUAL"));
    Cuda::set_routed_reuse_probe(selected("INFERENCE_ROUTE_REUSE"));
    Cuda::set_routed_down_mma_probe(selected("INFERENCE_DOWN_MMA"));
    if strict_rows {
        Cuda::reset_parallel_route_plan();
    } else {
        Cuda::set_parallel_route_plan(selected("INFERENCE_PARALLEL_PLAN"));
    }
    Cuda::set_attention_pair_probe(selected("INFERENCE_ATTENTION_PAIR"));
    if strict_rows {
        Cuda::set_encoded_diagnostic_sum(5, 0xff);
        Cuda::set_gpu_score_mode(4);
        Cuda::set_gpu_parallel_exp(true);
        Cuda::set_gpu_certified_sum(true);
        Cuda::set_gpu_order_long_attention(true);
    }
    #[cfg(feature = "cuda-timing")]
    let transfer_load = crate::cuda_timing::take_transfers();
    #[cfg(feature = "cuda-timing")]
    crate::cuda_timing::take();
    #[cfg(feature = "cuda-timing")]
    let mut prefill_profile = None;
    let mut prefill = None;
    let mut observed = Vec::new();
    let start = Instant::now();
    let result = model
        .generate_ids(&ids, budget, capacity, |event| match event {
            GenerationEvent::PrefillFinished => {
                prefill = Some(start.elapsed().as_micros());
                #[cfg(feature = "cuda-timing")]
                {
                    prefill_profile = Some((
                        crate::cuda_timing::take(),
                        crate::cuda_timing::take_transfers(),
                    ));
                }
            }
            GenerationEvent::Token(token) => observed.push((token, start.elapsed().as_micros())),
            GenerationEvent::PrefillStarted => {}
        })
        .unwrap();
    let wall = start.elapsed().as_micros();
    #[cfg(feature = "cuda-timing")]
    {
        use std::fmt::Write;
        let (kernels, transfers) = prefill_profile.unwrap();
        let decode = (
            crate::cuda_timing::take(),
            crate::cuda_timing::take_transfers(),
        );
        let mut profile = String::from("phase,kernel,calls,device_ms,wall_ms\n");
        let mut copies =
            String::from("phase,upload_calls,upload_bytes,download_calls,download_bytes\n");
        let mut write_transfers = |phase, t: crate::cuda_timing::Transfers| {
            writeln!(
                copies,
                "{phase},{},{},{},{}",
                t.upload_calls, t.upload_bytes, t.download_calls, t.download_bytes
            )
            .unwrap();
        };
        write_transfers("load", transfer_load);
        for (phase, (stats, t)) in [("prefill", (kernels, transfers)), ("decode", decode)] {
            write_transfers(phase, t);
            for k in stats {
                writeln!(
                    profile,
                    "{phase},{},{},{},{}",
                    k.name, k.calls, k.device_ms, k.wall_ms
                )
                .unwrap();
            }
        }
        fs::write(dir.join("KERNELS.csv"), profile).unwrap();
        fs::write(dir.join("TRANSFERS.csv"), copies).unwrap();
    }
    let ordinary_calls = Cuda::set_q4_affine_probe(false);
    let routed_calls = Cuda::set_routed_affine_probe(false);
    let down_calls = Cuda::set_routed_down_mma_probe(false);
    Cuda::set_q4_masked_residual_probe(false);
    Cuda::reset_routed_reuse_probe();
    Cuda::reset_parallel_route_plan();
    Cuda::reset_attention_pair_probe();
    let strict_attention_rows = if strict_rows {
        let stats = Cuda::gpu_order_attention_stats();
        assert!(stats.1 >= ids.len() * 28 && stats.2 >= ids.len() - 1);
        Cuda::set_gpu_order_long_attention(false);
        Cuda::set_gpu_score_mode(0);
        Cuda::set_gpu_parallel_exp(false);
        Cuda::set_gpu_certified_sum(false);
        Cuda::set_encoded_diagnostic_sum(0, 0xff);
        Cuda::set_canonical_rotations(false);
        crate::cpu::LIBM_PROBE.store(0, Ordering::Relaxed);
        stats.1
    } else {
        0
    };
    assert_eq!(
        observed.iter().map(|v| v.0).collect::<Vec<_>>(),
        result.tokens
    );
    assert_eq!(result.input_tokens, ids.len());
    let stop = match result.stop_reason {
        StopReason::EndOfSequence => "eos",
        StopReason::TokenLimit => "limit",
    };
    fs::write(dir.join("TEXT.utf8"), result.text.as_bytes()).unwrap();
    let tokens = result
        .tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(dir.join("IDS.txt"), tokens).unwrap();
    let first = observed
        .first()
        .map_or_else(|| "null".to_owned(), |v| v.1.to_string());
    let steady = if observed.len() >= 2 {
        (observed.last().unwrap().1 - observed[0].1).to_string()
    } else {
        "null".to_owned()
    };
    let timings = format!(
        "case\tinput\tcapacity\toutput\tstop\tload_ms\tprefill_us\tfirst_id_us\tsteady_interval_us\trequest_us\tordinary_calls\trouted_calls\tdown_calls\tstrict_attention_rows\n{name}\t{}\t{capacity}\t{}\t{stop}\t{load_ms}\t{}\t{first}\t{steady}\t{wall}\t{ordinary_calls}\t{routed_calls}\t{down_calls}\t{strict_attention_rows}\n",
        ids.len(),
        result.tokens.len(),
        prefill.unwrap()
    );
    fs::write(dir.join("RESULT.tsv"), &timings).unwrap();
    print!("{timings}");
}
