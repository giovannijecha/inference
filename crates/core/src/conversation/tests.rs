use super::*;
use crate::{
    GenerationEvent, SamplingOptions,
    test_support::{Encoding, FileFixture, chat},
};

fn load(force: Option<u32>) -> (FileFixture, Model) {
    let file = FileFixture::write(&chat::checkpoint(Encoding::F32, force).bytes());
    let model = Model::load(file.path()).unwrap();
    (file, model)
}

fn options(max_new_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens,
        ..Default::default()
    }
}

fn synthetic<'a>(model: &'a Model, template: &'a ChatTemplate) -> Conversation<'a> {
    Conversation::new(model, template, 256, Some("Guide")).unwrap()
}

#[test]
fn completed_turns_keep_exact_cached_state_and_stream_content() {
    let (_file, model) = load(None);
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let mut expected = template.initial(model.tokenizer(), Some("Guide")).unwrap();
    for (turn, user) in ["A", "B", "C"].into_iter().enumerate() {
        let mut ids = Vec::new();
        let mut chunks = String::new();
        let reply = conversation
            .reply(user, options(2), |event| {
                match event {
                    StreamEvent::Generation(GenerationEvent::Token(id)) => ids.push(id),
                    StreamEvent::Text(chunk) => chunks.push_str(chunk),
                    _ => (),
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(ids, reply.tokens);
        assert_eq!(chunks, reply.text);
        let prompt = template.turn(model.tokenizer(), user).unwrap();
        if turn == 0 {
            assert_eq!(reply.input_tokens, expected.len() + prompt.len());
        } else {
            assert_eq!(reply.input_tokens, prompt.len());
        }
        expected.extend(prompt);
        expected.extend_from_slice(&reply.tokens);
        expected.extend(template.finish(model.tokenizer()).unwrap());
        assert_eq!(conversation.history(), expected);
        assert_eq!(conversation.position(), expected.len());
    }
    let mut fresh = model.session(256).unwrap();
    fresh.prefill(&expected).unwrap();
    let next = u32::from(b'Z');
    let replay = fresh.step(next).unwrap();
    let cached = conversation.session.as_mut().unwrap().step(next).unwrap();
    assert_eq!(cached, replay);
}

#[test]
fn capped_reply_retains_last_emitted_id_and_closing_before_next_turn() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let reply = conversation.reply("A", options(1), |_| Ok(())).unwrap();
    assert_eq!(reply.stop_reason, StopReason::TokenLimit);
    assert_eq!(reply.tokens, [u32::from(b'!')]);
    let mut suffix = reply.tokens.clone();
    suffix.extend(template.finish(model.tokenizer()).unwrap());
    assert!(conversation.history().ends_with(&suffix));
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        conversation.position()
    );
    assert!(conversation.reply("B", options(1), |_| Ok(())).is_ok());
}

#[test]
fn generated_eos_is_excluded_but_closing_frame_is_retained() {
    let (_file, model) = load(Some(256));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let reply = conversation.reply("A", options(3), |_| Ok(())).unwrap();
    assert_eq!(reply.stop_reason, StopReason::EndOfSequence);
    assert!(reply.tokens.is_empty());
    assert!(reply.text.is_empty());
    let mut expected = template.initial(model.tokenizer(), Some("Guide")).unwrap();
    expected.extend(template.turn(model.tokenizer(), "A").unwrap());
    expected.extend(template.finish(model.tokenizer()).unwrap());
    assert_eq!(conversation.history(), expected);
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        expected.len()
    );
}

#[test]
fn invalid_requests_leave_a_live_conversation_unchanged() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    conversation.reply("A", options(1), |_| Ok(())).unwrap();
    let history = conversation.history().to_vec();
    let mut callbacks = 0;
    let overbudget = options(256);
    assert!(
        conversation
            .reply("B", overbudget, |_| {
                callbacks += 1;
                Ok(())
            })
            .is_err()
    );
    let invalid = GenerationOptions {
        sampling: SamplingOptions {
            temperature: f64::NAN,
            ..Default::default()
        },
        ..options(1)
    };
    assert!(
        conversation
            .reply("B", invalid, |_| {
                callbacks += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(callbacks, 0);
    assert_eq!(conversation.history(), history);
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        history.len()
    );
    assert!(conversation.reply("B", options(1), |_| Ok(())).is_ok());
}

#[test]
fn observer_failure_invalidates_until_reset() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let error = conversation.reply("A", options(1), |event| {
        if matches!(event, StreamEvent::Generation(GenerationEvent::Token(_))) {
            return Err(Error::invalid("observer failed"));
        }
        Ok(())
    });
    assert!(error.unwrap_err().to_string().contains("observer failed"));
    assert!(conversation.history().is_empty());
    assert!(
        conversation
            .reply("B", options(1), |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("cannot be reused")
    );
    conversation.reset().unwrap();
    assert!(conversation.reply("A", options(1), |_| Ok(())).is_ok());
}

#[test]
fn unexpected_role_control_is_rejected_before_observer_sees_it() {
    let (_file, model) = load(Some(chat::IM_START));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let mut seen = Vec::new();
    let error = conversation
        .reply("A", options(1), |event| {
            if let StreamEvent::Generation(GenerationEvent::Token(id)) = event {
                seen.push(id);
            }
            Ok(())
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains(&format!("non-text token id {}", chat::IM_START))
    );
    assert!(seen.is_empty());
    assert!(conversation.history().is_empty());
    assert!(conversation.reply("B", options(1), |_| Ok(())).is_err());
    conversation.reset().unwrap();
    assert!(conversation.history().is_empty());
}

#[test]
fn reset_replays_the_same_seed_and_system_frame() {
    let (_file, model) = load(None);
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let sampled = GenerationOptions {
        sampling: SamplingOptions {
            temperature: 0.8,
            top_k: 5,
            seed: 7,
            ..Default::default()
        },
        ..options(3)
    };
    let first = conversation.reply("A", sampled, |_| Ok(())).unwrap();
    let history = conversation.history().to_vec();
    conversation.reset().unwrap();
    assert!(conversation.history().is_empty());
    assert_eq!(conversation.position(), 0);
    let second = conversation.reply("A", sampled, |_| Ok(())).unwrap();
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.text, second.text);
    assert_eq!(first.stop_reason, second.stop_reason);
    assert_eq!(conversation.history(), history);
}

#[test]
fn synthetic_template_is_rejected_by_public_model_api() {
    let (_file, model) = load(None);
    assert!(!model.supports_chat());
    assert!(
        model
            .conversation(256, None)
            .err()
            .unwrap()
            .to_string()
            .contains("no verified text chat template")
    );
}
