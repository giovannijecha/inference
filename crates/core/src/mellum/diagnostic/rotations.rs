//! Compare actual Mellum inverse frequencies and rotary pairs on identical input.

use super::*;
use crate::mellum::config::Config;
use crate::ops::{Batch, Sequence};

#[test]
#[ignore = "requires verified Q4 GGUF and a CUDA device"]
fn q4_inverse_frequencies_and_rotations() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let gguf = Gguf::open(Path::new(&path)).unwrap();
    let config = Config::read(&gguf, VOCAB).unwrap();
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    for (profile, frequencies) in [("local", config.local_freqs), ("full", config.full_freqs)] {
        let device_frequencies = d.vector(frequencies.clone()).unwrap();
        let mut readback = vec![0.0; frequencies.len()];
        d.probe_download(&device_frequencies, &mut readback)
            .unwrap();
        let differing = frequencies
            .iter()
            .zip(&readback)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "inverse frequencies changed on upload");
        for position in [0, 1, 13, 15, 16, 17, 127, 1024, 8192] {
            let batch = Batch {
                start: position,
                count: 1,
            };
            let mut ids = d.ids(1).unwrap();
            d.prepare_batch(batch, &[23], &mut ids).unwrap();
            let mut rotations = d.rotation_buffer(frequencies.len()).unwrap();
            d.rotations(
                &device_frequencies,
                Sequence { batch, ids: &ids },
                &mut rotations,
            )
            .unwrap();
            let mut actual = vec![0.0; 2 * frequencies.len()];
            d.probe_download(&rotations, &mut actual).unwrap();
            let expected: Vec<f32> = frequencies
                .iter()
                .flat_map(|&f| {
                    let (sin, cos) = ((position as f32) * f).sin_cos();
                    [sin, cos]
                })
                .collect();
            let (max, at, above) = difference(&actual, &expected);
            println!(
                "{profile}\tposition={position}\tmax_abs={max}\tindex={at}\tabove_1e-4={above}"
            );
        }
    }
}
