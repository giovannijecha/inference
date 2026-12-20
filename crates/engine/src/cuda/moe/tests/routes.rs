use super::*;
use crate::{
    CudaCompute,
    cpu::{self, KvCache},
    ops::{Batch, Heads, Ops},
};

fn device() -> Cuda {
    Cuda::open(0, CudaCompute::F32).unwrap()
}

fn download(buffer: &Buffer) -> Vec<f32> {
    let mut values = vec![0.0; buffer.len()];
    buffer.download_f32(&mut values).unwrap();
    values
}

fn near(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.0),
            "element {i}: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn moe_device_routes_and_weighted_accumulation() {
    let d = device();
    let _guard = d.enter().unwrap();
    let mut equal = d.vector(vec![0.0; 64]).unwrap();
    assert_eq!(
        d.moe_routes(&mut equal).unwrap(),
        std::array::from_fn(|i| (i, 0.125))
    );
    let mut logits = vec![-1000.0; 64];
    logits[41] = 100.0;
    logits[63] = 100.0;
    let mut tied = d.vector(logits).unwrap();
    let routes = d.moe_routes(&mut tied).unwrap();
    assert_eq!(&routes[..2], &[(41, 0.5), (63, 0.5)]);
    assert_eq!(routes[2], (0, 0.0));
    let mut invalid = vec![0.0; 64];
    invalid[3] = f32::NAN;
    assert!(d.moe_routes(&mut d.vector(invalid).unwrap()).is_err());

    let values: Vec<_> = (0..2304).map(|i| (i as f32 % 31.0 - 15.0) / 17.0).collect();
    let source = d.vector(values.clone()).unwrap();
    let mut result = d.scratch(values.len()).unwrap();
    d.weighted_accumulate(&mut result, &source, 0.25, true, values.len())
        .unwrap();
    d.weighted_accumulate(&mut result, &source, -0.125, false, values.len())
        .unwrap();
    let expected: Vec<_> = values
        .into_iter()
        .map(|v| (v * 0.25) + (v * -0.125))
        .collect();
    near(&download(&result), &expected, 0.0);
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn mtp_concat_and_initial_zero_stay_on_device() {
    let d = device();
    let _guard = d.enter().unwrap();
    let embedding: Vec<_> = (0..2304).map(|i| i as f32 * 0.125).collect();
    let hidden: Vec<_> = (0..2304).map(|i| -(i as f32) * 0.25).collect();
    let e = d.vector(embedding.clone()).unwrap();
    let h = d.vector(hidden.clone()).unwrap();
    let mut combined = d.scratch(4608).unwrap();
    d.concat_hidden(&e, &h, &mut combined).unwrap();
    assert_eq!(&download(&combined)[..2304], &embedding);
    assert_eq!(&download(&combined)[2304..], &hidden);
    d.zero_buffer(&mut combined).unwrap();
    assert!(download(&combined).iter().all(|&x| x == 0.0));
}

fn attention_case(window: Option<usize>, amplitude: f32, context: usize, steps: usize) {
    let d = device();
    let _guard = d.enter().unwrap();
    let heads = Heads {
        query: 32,
        kv: 4,
        width: 128,
    };
    let capacity = window.map_or(context, |size| context.min(size));
    let mut cache = d.kv_state_window(context, heads, window).unwrap();
    let mut oracle = KvCache::new(capacity, heads).unwrap();
    let q_weights: Vec<_> = (0..128).map(|i| 1.0 + (i % 5) as f32 / 16.0).collect();
    let k_weights: Vec<_> = (0..128).map(|i| 0.75 + (i % 7) as f32 / 32.0).collect();
    let q_norm = d.vector(q_weights.clone()).unwrap();
    let k_norm = d.vector(k_weights.clone()).unwrap();
    let mut ids = d.ids(1).unwrap();
    let mut scores = d.attention_scratch(context, heads).unwrap();
    let mut output = d.scratch(heads.query_width()).unwrap();
    for position in 0..steps {
        let q: Vec<_> = (0..heads.query_width())
            .map(|i| ((i * 13 + position * 7) % 47) as f32 / 29.0 - 0.8)
            .collect();
        let k: Vec<_> = (0..heads.kv_width())
            .map(|i| ((i * 17 + position * 11) % 53) as f32 / 31.0 - 0.9)
            .collect();
        let v: Vec<_> = (0..heads.kv_width())
            .map(|i| ((i * 19 + position * 5) % 43) as f32 / 37.0 - 0.5)
            .collect();
        let pairs: Vec<_> = (0..heads.width / 2)
            .map(|pair| {
                let angle = position as f32 * (pair + 1) as f32 * 0.0007;
                angle.sin_cos()
            })
            .collect();
        let rotation = d
            .vector(pairs.iter().flat_map(|&(s, c)| [s, c]).collect())
            .unwrap();
        let mut query = d.vector(q.clone()).unwrap();
        let mut key = d.vector(k.clone()).unwrap();
        let value = d.vector(v.clone()).unwrap();
        d.prepare_batch(
            Batch {
                start: position,
                count: 1,
            },
            &[0],
            &mut ids,
        )
        .unwrap();
        d.amplitude_attention(
            &mut cache,
            heads,
            Batch {
                start: position,
                count: 1,
            },
            window,
            1e-6,
            amplitude,
            &q_norm,
            &k_norm,
            &rotation,
            &ids,
            &mut query,
            &mut key,
            &value,
            &mut scores,
            &mut output,
        )
        .unwrap();
        let mut q_expected = q;
        let mut k_expected = k;
        cpu::rms_norm_heads(&mut q_expected, &q_weights, 1e-6);
        cpu::rms_norm_heads(&mut k_expected, &k_weights, 1e-6);
        let scaled: Vec<_> = pairs
            .iter()
            .map(|&(s, c)| (s * amplitude, c * amplitude))
            .collect();
        cpu::rope(&mut q_expected, &scaled);
        cpu::rope(&mut k_expected, &scaled);
        near(&download(&query), &q_expected, 1e-5);
        near(&download(&key), &k_expected, 1e-5);
        oracle.store(position, &k_expected, &v);
        let first = window.map_or(0, |size| (position + 1).saturating_sub(size));
        let mut expected = vec![0.0; heads.query_width()];
        heads.attend(
            &oracle,
            first,
            &q_expected,
            &mut vec![0.0; position + 1 - first],
            &mut expected,
        );
        near(&download(&output), &expected, 2e-4);
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn amplitude_ungated_gqa_matches_cpu_global_and_wrapped_local_cache() {
    attention_case(None, 1.2772589, 4, 4);
    attention_case(Some(2), 1.0, 4, 4);
    attention_case(None, 1.2772589, 128, 1);
}
#[path = "warp_routes.rs"]
mod warp_routes;
