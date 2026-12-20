//! Exercise scratch reuse across scheduler layouts against the real dense checkpoint.
use crate::{DecodeMode, DecodeStep, Device, LoadOptions, Model, Result};

const CONTEXT: usize = 4608;

fn single_then_batch(model: &Model, input: &[u32]) -> Result<Vec<Vec<u32>>> {
    let mut sessions = Vec::new();
    let mut rows = Vec::new();
    for prompt in input.chunks_exact(256).take(4) {
        let mut session = model.session(CONTEXT)?;
        let logits = session.prefill(prompt)?;
        rows.push(logits.iter().map(|x| x.to_bits()).collect());
        sessions.push(session);
    }
    let mut steps: Vec<_> = sessions
        .iter_mut()
        .zip(input[1024..].iter())
        .map(|(session, &id)| DecodeStep::new(session, id, DecodeMode::Logits))
        .collect();
    model.decode_batch(&mut steps)?;
    for step in steps {
        rows.push(step.scores().unwrap().iter().map(|x| x.to_bits()).collect());
    }
    Ok(rows)
}

#[test]
#[ignore = "requires a CUDA device and INFERENCE_TEST_DENSE_GGUF on ext4"]
fn packed_to_single_to_batch_reuses_clean_lane_state() -> Result<()> {
    let model = Model::load_on_configured(
        std::env::var("INFERENCE_TEST_DENSE_GGUF").expect("dense Q4_K_M checkpoint"),
        Device::cuda(0),
        LoadOptions {
            context: Some(CONTEXT),
            disk_cache_mib: Some(0),
            ..Default::default()
        },
    )?;
    let text: String = (0..256)
        .map(|i| {
            format!(
                "Record {i}: station {} received {} packets and forwarded {}.\n",
                i * 19 % 113,
                i * 31 % 107 + 40,
                i * 13 % 37
            )
        })
        .collect();
    let input = model.tokenizer().encode(&text)?;
    // Grow scratch to the steady-state prefill tile before switching layouts.
    model.session(CONTEXT)?.prefill(&input[..4096])?;
    let clean = single_then_batch(&model, &input)?;
    for _ in 0..2 {
        let mut turns = Vec::new();
        for slice in input.chunks_exact(256).take(4) {
            turns.push(model.start_constrained_turn(
                slice[..120].to_vec(),
                Default::default(),
                CONTEXT,
                None,
                Vec::new(),
            )?);
        }
        let mut lanes: Vec<_> = turns.iter_mut().collect();
        for result in model.prefill_constrained_batch(&mut lanes, 512, |_, _| Ok(()))? {
            result?;
        }
        for turn in &mut turns {
            turn.cancel();
        }
        drop(turns);
        let actual = single_then_batch(&model, &input)?;
        for (index, (got, expected)) in actual.iter().zip(&clean).enumerate() {
            assert!(got == expected, "changed full logits in row {index}");
        }
    }
    Ok(())
}
