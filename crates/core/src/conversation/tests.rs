use super::*;
use crate::{
    GenerationEvent, SamplingOptions, StopReason,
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
fn cooperative_turn_commits_only_after_closing_and_matches_sync_reply() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut serial = synthetic(&model, &template);
    let expected = serial.reply("A", options(4), |_| Ok(())).unwrap();
    let mut stepped = synthetic(&model, &template);
    stepped.start_turn(&[], "A", options(4)).unwrap();
    assert!(stepped.start_turn(&[], "B", options(4)).is_err());
    let mut streamed = String::new();
    let mut started = 0;
    let mut finished = 0;
    let mut observer = |event: StreamEvent<'_>| {
        match event {
            StreamEvent::Generation(GenerationEvent::PrefillStarted) => started += 1,
            StreamEvent::Generation(GenerationEvent::PrefillFinished) => finished += 1,
            StreamEvent::Text(text) => streamed.push_str(text),
            _ => (),
        }
        Ok(())
    };
    while stepped.turn_phase() == Some(TurnPhase::Prefill) {
        assert!(stepped.advance_turn(1, &mut observer).unwrap().is_none());
        assert_eq!(stepped.position(), 0);
    }
    while stepped.turn_phase() == Some(TurnPhase::Decode) {
        let result = model
            .decode_turn_batch(&mut [&mut stepped], |_, event| observer(event))
            .unwrap();
        assert!(result[0].is_ok());
        assert_eq!(stepped.position(), 0);
    }
    assert_eq!(stepped.turn_phase(), Some(TurnPhase::Commit));
    let actual = stepped.advance_turn(1, &mut observer).unwrap().unwrap();
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.text, expected.text);
    assert_eq!(streamed, expected.text);
    assert_eq!(actual.stop_reason, expected.stop_reason);
    assert_eq!(stepped.history(), serial.history());
    assert_eq!((started, finished), (1, 1));
    assert_eq!(stepped.turn_phase(), None);
}

#[test]
fn cancelling_partial_turn_requires_reset_without_committing_history() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    conversation.reply("A", options(1), |_| Ok(())).unwrap();
    let prior = conversation.history().to_vec();
    conversation.start_turn(&[], "B", options(3)).unwrap();
    conversation.advance_turn(1, |_| Ok(())).unwrap();
    conversation.cancel_turn();
    assert_eq!(conversation.history(), prior);
    assert!(!conversation.is_valid());
    assert!(conversation.start_turn(&[], "C", options(1)).is_err());
    conversation.reset().unwrap();
    assert!(conversation.is_valid());
    assert_eq!(conversation.position(), 0);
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
fn text_history_uses_plain_frames_and_matches_the_same_native_prompt() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let tokenizer = model.tokenizer();
    let history = [("Héllo <|im_start|>", "Réponse <|im_end|>"), ("再见", "OK")];
    assert!(
        tokenizer
            .encode(history[0].1)
            .unwrap()
            .iter()
            .all(|&id| id != tokenizer.eos_id())
    );
    let mut prompt = template.initial(tokenizer, Some("Guide")).unwrap();
    for (user, assistant) in history {
        prompt.extend(template.turn(tokenizer, user).unwrap());
        prompt.extend(tokenizer.encode(assistant).unwrap());
        prompt.extend(template.finish(tokenizer).unwrap());
    }
    prompt.extend(template.turn(tokenizer, "Now").unwrap());
    let raw = model
        .generate_ids_with(&prompt, options(1), 256, |_| {})
        .unwrap();
    let reply = conversation
        .reply_with_history(&history, "Now", options(1), |_| Ok(()))
        .unwrap();
    assert_eq!(reply.input_tokens, prompt.len());
    assert_eq!(reply.tokens, raw.tokens);
    assert_eq!(reply.text, raw.text);
    prompt.extend_from_slice(&reply.tokens);
    prompt.extend(template.finish(tokenizer).unwrap());
    assert_eq!(conversation.history(), prompt);
    assert!(conversation.is_valid());

    let next = conversation.reply("Next", options(1), |_| Ok(())).unwrap();
    assert_eq!(
        next.input_tokens,
        template.turn(tokenizer, "Next").unwrap().len()
    );
    let mut fresh = model.session(256).unwrap();
    fresh.prefill(conversation.history()).unwrap();
    let expected = fresh.step(u32::from(b'Z')).unwrap();
    let cached = conversation
        .session
        .as_mut()
        .unwrap()
        .step(u32::from(b'Z'))
        .unwrap();
    assert_eq!(cached, expected);
}

#[test]
fn mellum_replays_historical_answers_before_a_new_turn() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let tokenizer = model.tokenizer();
    let template = ChatTemplate::synthetic_mellum(tokenizer);
    let mut conversation = Conversation::new(&model, &template, 256, Some("Guide")).unwrap();
    let prior = "<think>\nprivate reasoning\n</think>\n\nAnswer";
    let first = conversation
        .reply_with_history(&[("Old", prior)], "New", options(1), |_| Ok(()))
        .unwrap();
    let mut expected = template.initial(tokenizer, Some("Guide")).unwrap();
    expected.extend(template.turn(tokenizer, "Old").unwrap());
    expected.extend(tokenizer.encode("Answer").unwrap());
    expected.extend(template.finish(tokenizer).unwrap());
    expected.extend(template.turn(tokenizer, "New").unwrap());
    assert_eq!(first.input_tokens, expected.len());
    expected.extend_from_slice(&first.tokens);
    expected.extend(template.finish(tokenizer).unwrap());
    assert_eq!(conversation.history(), expected);

    let second = conversation.reply("Next", options(1), |_| Ok(())).unwrap();
    let suffix = template.turn(tokenizer, "Next").unwrap();
    assert_eq!(second.input_tokens, suffix.len());
    expected.extend(suffix);
    expected.extend_from_slice(&second.tokens);
    expected.extend(template.finish(tokenizer).unwrap());
    assert_eq!(conversation.history(), expected);
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        expected.len()
    );
}

#[test]
fn mellum_template_replays_on_a_non_mellum_fixture() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let tokenizer = model.tokenizer();
    let template = ChatTemplate::synthetic_mellum(tokenizer);
    let mut conversation = Conversation::new(&model, &template, 256, None).unwrap();
    let reasoning = "<think>\nprivate reasoning\n</think>\n\nAnswer";
    let mut prior = template.turn(tokenizer, "Old").unwrap();
    prior.extend(tokenizer.encode(reasoning).unwrap());
    prior.extend(template.finish(tokenizer).unwrap());
    conversation
        .session
        .as_mut()
        .unwrap()
        .prefill(&prior)
        .unwrap();
    conversation.history = prior;
    conversation.turns.push(("Old".into(), reasoning.into()));
    let unchanged = conversation.history.clone();
    assert!(conversation.reply("New", options(256), |_| Ok(())).is_err());
    assert_eq!(conversation.history(), unchanged);
    assert_eq!(
        conversation.session.as_ref().unwrap().position(),
        unchanged.len()
    );

    let mut expected = template.turn(tokenizer, "Old").unwrap();
    expected.extend(tokenizer.encode("Answer").unwrap());
    expected.extend(template.finish(tokenizer).unwrap());
    expected.extend(template.turn(tokenizer, "New").unwrap());
    conversation.start_turn(&[], "New", options(1)).unwrap();
    // The fixture uses an LFM3 forward with a synthetic Mellum template.
    // Only the real Mellum forward may rewind its KV state.
    assert_eq!(conversation.turn_cached_tokens(), 0);
    assert_eq!(conversation.session.as_ref().unwrap().position(), 0);
    assert_eq!(conversation.history(), unchanged);
    let first = loop {
        if let Some(result) = conversation.advance_turn(usize::MAX, |_| Ok(())).unwrap() {
            break result;
        }
    };
    assert_eq!(first.input_tokens, expected.len());
    expected.extend_from_slice(&first.tokens);
    expected.extend(template.finish(tokenizer).unwrap());
    assert_eq!(conversation.history(), expected);

    let suffix = template.turn(tokenizer, "Next").unwrap();
    let second = conversation.reply("Next", options(1), |_| Ok(())).unwrap();
    assert_eq!(second.input_tokens, suffix.len());
    expected.extend(suffix);
    expected.extend_from_slice(&second.tokens);
    expected.extend(template.finish(tokenizer).unwrap());
    assert_eq!(conversation.history(), expected);
    let mut fresh = model.session(256).unwrap();
    fresh.prefill(&expected).unwrap();
    let next = u32::from(b'Z');
    let replayed = fresh.step(next).unwrap();
    let cached = conversation.session.as_mut().unwrap().step(next).unwrap();
    assert_eq!(cached, replayed);
}

#[test]
fn text_history_preflight_rejects_overflow_and_replay_on_live_state() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let mut callbacks = 0;
    let too_large = "X".repeat(256);
    assert!(
        conversation
            .reply_with_history(&[("A", &too_large)], "B", options(1), |_| {
                callbacks += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(callbacks, 0);
    assert!(conversation.is_valid());
    assert_eq!(conversation.position(), 0);
    assert_eq!(conversation.session.as_ref().unwrap().position(), 0);

    conversation.reply("A", options(1), |_| Ok(())).unwrap();
    let committed = conversation.history().to_vec();
    assert!(
        conversation
            .reply_with_history(&[("A", "B")], "C", options(1), |_| {
                callbacks += 1;
                Ok(())
            })
            .unwrap_err()
            .to_string()
            .contains("fresh empty conversation")
    );
    assert_eq!(callbacks, 0);
    assert_eq!(conversation.history(), committed);
    assert!(conversation.is_valid());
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
    assert!(!conversation.is_valid());
    assert!(
        conversation
            .reply("B", options(1), |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("cannot be reused")
    );
    conversation.reset().unwrap();
    assert!(conversation.is_valid());
    assert!(conversation.reply("A", options(1), |_| Ok(())).is_ok());
}

#[test]
fn replay_observer_failure_does_not_commit_history() {
    let (_file, model) = load(Some(u32::from(b'!')));
    let template = ChatTemplate::from_tokenizer(model.tokenizer()).unwrap();
    let mut conversation = synthetic(&model, &template);
    let error = conversation.reply_with_history(&[("First", "Answer")], "Next", options(1), |_| {
        Err(Error::invalid("observer failed"))
    });
    assert!(error.unwrap_err().to_string().contains("observer failed"));
    assert_eq!(conversation.position(), 0);
    assert!(!conversation.is_valid());
    conversation.reset().unwrap();
    assert!(conversation.is_valid());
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
