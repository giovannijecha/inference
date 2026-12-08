use super::*;
use crate::{CpuConfig, CpuKernel, sampling::argmax};

/// A separate ignored test keeps the 12B checkpoint out of ordinary unit runs.
#[test]
#[ignore = "requires the verified Mellum Q8 GGUF and an exclusive model slot"]
fn real_mellum_reframed_cache_matches_full_replay() {
    let path = std::env::var("INFERENCE_MELLUM_Q8_GGUF").expect("real Q8 model path");
    let model = Model::load_cpu(
        path,
        CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        },
    )
    .unwrap();
    let tokenizer = model.tokenizer();
    let mut conversation = model.conversation(256, None).unwrap();
    let answer = "<think>x</think>A";
    assert_eq!(conversation.template.historical_assistant(answer), "A");
    let mut old = conversation.template.turn(tokenizer, "U").unwrap();
    old.extend(tokenizer.encode(answer).unwrap());
    old.extend(conversation.closing.iter().copied());
    conversation.session.as_mut().unwrap().retain(&old).unwrap();
    conversation.history = old.clone();
    conversation.turns.push(("U".into(), answer.into()));

    let mut canonical = conversation.template.turn(tokenizer, "U").unwrap();
    canonical.extend(tokenizer.encode("A").unwrap());
    canonical.extend(conversation.closing.iter().copied());
    canonical.extend(conversation.template.turn(tokenizer, "V").unwrap());
    let common = old
        .iter()
        .zip(&canonical)
        .take_while(|(a, b)| a == b)
        .count();
    conversation
        .start_turn(
            &[],
            "V",
            GenerationOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(common > 0 && common < old.len());
    assert_eq!(conversation.turn_cached_tokens(), common);
    assert_eq!(conversation.session.as_ref().unwrap().position(), common);
    assert_eq!(conversation.history(), old);
    let mut fresh = model.session(256).unwrap();
    let expected_first = argmax(fresh.prefill(&canonical).unwrap());
    let result = loop {
        if let Some(result) = conversation.advance_turn(usize::MAX, |_| Ok(())).unwrap() {
            break result;
        }
    };
    assert_eq!(result.input_tokens, canonical.len() - common);
    assert_eq!(result.tokens, [expected_first]);
    let mut tail = result.tokens.clone();
    tail.extend(conversation.closing.iter().copied());
    let mut expected = canonical.clone();
    expected.extend_from_slice(&tail);
    assert_eq!(conversation.history(), expected);
    assert_eq!(conversation.position(), expected.len());
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        expected.len()
    );

    fresh.retain(&tail).unwrap();
    assert_eq!(fresh.position(), expected.len());
    let replay = fresh.step(50).unwrap().to_vec();
    let cached = conversation
        .session
        .as_mut()
        .unwrap()
        .step(50)
        .unwrap()
        .to_vec();
    let final_position = expected.len() + 1;
    assert_eq!(fresh.position(), final_position);
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        final_position
    );
    assert_eq!(replay.len(), 98_304);
    assert_eq!(cached.len(), replay.len());
    let mismatches = replay
        .iter()
        .zip(cached.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let max_error = replay
        .iter()
        .zip(cached.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "real_cache id={expected_first} cached={common} position={final_position} logits={} mismatches={mismatches} max_error={max_error}",
        replay.len()
    );
    assert_eq!(mismatches, 0, "reframed cache differs from full replay");
}
