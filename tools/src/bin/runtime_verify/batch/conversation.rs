use inference_engine::{
    Conversation, Error, Generation, GenerationEvent, GenerationOptions, Model, SamplingOptions,
    StopReason, StreamEvent, TurnPhase,
};

use super::{VerifyResult, require};

struct Plan {
    user: &'static str,
    budget: usize,
    seed: Option<u64>,
}

const PLANS: [Plan; 5] = [
    Plan {
        user: "Explain why the sky appears blue in one sentence.",
        budget: 3,
        seed: None,
    },
    Plan {
        user: "Name three coastal plants in a short list.",
        budget: 9,
        seed: Some(41),
    },
    Plan {
        user: "Continue this sentence: a careful engineer",
        budget: 6,
        seed: None,
    },
    Plan {
        user: "Write a brief greeting in Italian.",
        budget: 12,
        seed: Some(73),
    },
    Plan {
        user: "Describe a small moonlit garden.",
        budget: 5,
        seed: Some(97),
    },
];

fn options(plan: &Plan) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens: plan.budget,
        sampling: plan
            .seed
            .map_or(SamplingOptions::default(), |seed| SamplingOptions {
                temperature: 0.7,
                top_k: 32,
                top_p: 0.9,
                seed,
            }),
    }
}

#[derive(Default)]
struct Events {
    ids: Vec<u32>,
    text: String,
}

impl Events {
    fn observe(&mut self, event: StreamEvent<'_>) -> inference_engine::Result<()> {
        match event {
            StreamEvent::Generation(GenerationEvent::Token(id)) => self.ids.push(id),
            StreamEvent::Text(chunk) => self.text.push_str(chunk),
            _ => {}
        }
        Ok(())
    }
}

struct Outcome {
    ids: Vec<u32>,
    text: String,
    stop: StopReason,
    history: Vec<u32>,
}

fn outcome(result: Generation, conversation: &Conversation<'_>) -> Outcome {
    Outcome {
        ids: result.tokens,
        text: result.text,
        stop: result.stop_reason,
        history: conversation.history().to_vec(),
    }
}

fn reference(model: &Model) -> VerifyResult<Vec<Outcome>> {
    let mut outcomes = Vec::with_capacity(PLANS.len());
    for plan in &PLANS {
        let mut conversation = model.conversation(512, Some("Be concise."))?;
        let result = conversation.reply(plan.user, options(plan), |_| Ok(()))?;
        outcomes.push(outcome(result, &conversation));
    }
    Ok(outcomes)
}

fn assert_equal(
    expected: &[Outcome],
    observed: &[Option<Outcome>],
    events: &[Events],
) -> VerifyResult<()> {
    for (lane, ((expected, observed), events)) in
        expected.iter().zip(observed).zip(events).enumerate()
    {
        let observed = observed.as_ref().ok_or("conversation did not commit")?;
        require(
            expected.ids == observed.ids,
            format!("conversation IDs differ lane={lane}"),
        )?;
        require(
            expected.text == observed.text,
            format!("conversation text differs lane={lane}"),
        )?;
        require(
            expected.stop == observed.stop,
            format!("conversation stop differs lane={lane}"),
        )?;
        require(
            expected.history == observed.history,
            format!("conversation history differs lane={lane}"),
        )?;
        require(
            events.ids == observed.ids && events.text == observed.text,
            format!("conversation observer differs lane={lane}"),
        )?;
        println!(
            "batch_verify conversation_lane={lane} seed={:?} ids={:?} history_len={} stop={:?}",
            PLANS[lane].seed,
            observed.ids,
            observed.history.len(),
            observed.stop
        );
    }
    Ok(())
}

fn scheduler(model: &Model, expected: &[Outcome]) -> VerifyResult<()> {
    let mut conversations = (0..PLANS.len())
        .map(|_| model.conversation(512, Some("Be concise.")))
        .collect::<inference_engine::Result<Vec<_>>>()?;
    for (conversation, plan) in conversations.iter_mut().zip(&PLANS).take(4) {
        conversation.start_turn(&[], plan.user, options(plan))?;
    }
    let mut joined = false;
    let mut outcomes: Vec<Option<Outcome>> = (0..PLANS.len()).map(|_| None).collect();
    let mut events: Vec<Events> = (0..PLANS.len()).map(|_| Events::default()).collect();
    let mut batches = 0;
    for round in 0..100 {
        if !joined && (outcomes[0].is_some() || round >= 3) {
            conversations[4].start_turn(&[], PLANS[4].user, options(&PLANS[4]))?;
            joined = true;
        }
        for (lane, conversation) in conversations.iter_mut().enumerate() {
            if let Some(TurnPhase::Prefill | TurnPhase::Commit) = conversation.turn_phase()
                && let Some(result) =
                    conversation.advance_turn(usize::MAX, |event| events[lane].observe(event))?
            {
                outcomes[lane] = Some(outcome(result, conversation));
            }
        }
        let ready = conversations
            .iter()
            .enumerate()
            .filter_map(|(index, conversation)| {
                (conversation.turn_phase() == Some(TurnPhase::Decode)).then_some(index)
            })
            .collect::<Vec<_>>();
        match ready.as_slice() {
            [] => {}
            [lane] => {
                if let Some(result) = conversations[*lane]
                    .advance_turn(usize::MAX, |event| events[*lane].observe(event))?
                {
                    outcomes[*lane] = Some(outcome(result, &conversations[*lane]));
                }
            }
            _ => {
                let mut lanes = conversations
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(index, conversation)| {
                        ready.contains(&index).then_some(conversation)
                    })
                    .collect::<Vec<_>>();
                let results = model.decode_turn_batch(&mut lanes, |lane, event| {
                    events[ready[lane]].observe(event)
                })?;
                require(
                    results.into_iter().all(|result| result.is_ok()),
                    "healthy conversation cohort lane failed",
                )?;
                batches += 1;
            }
        }
        if joined && outcomes.iter().all(Option::is_some) {
            require(batches > 0, "conversation verification never used a cohort")?;
            assert_equal(expected, &outcomes, &events)?;
            println!("batch_verify conversation_join_leave=true cohort_steps={batches}");
            return Ok(());
        }
    }
    Err("conversation cohort exceeded bounded steps".into())
}

fn observer_and_cancel(model: &Model) -> VerifyResult<()> {
    let mut first = model.conversation(512, None)?;
    let mut second = model.conversation(512, None)?;
    let mut cancelled = model.conversation(512, None)?;
    for (conversation, plan) in [
        (&mut first, &PLANS[0]),
        (&mut second, &PLANS[1]),
        (&mut cancelled, &PLANS[2]),
    ] {
        conversation.start_turn(&[], plan.user, options(plan))?;
        while conversation.turn_phase() == Some(TurnPhase::Prefill) {
            conversation.advance_turn(usize::MAX, |_| Ok(()))?;
        }
    }
    require(
        first.turn_phase() == Some(TurnPhase::Decode)
            && second.turn_phase() == Some(TurnPhase::Decode),
        "observer verification needs two ready decode turns",
    )?;
    cancelled.cancel_turn();
    require(
        !cancelled.is_valid() && cancelled.history().is_empty(),
        "cancelled lane kept mutable state or committed history",
    )?;
    let results = model.decode_turn_batch(&mut [&mut first, &mut second], |lane, _| {
        if lane == 1 {
            Err(Error::Invalid("injected observer failure".into()))
        } else {
            Ok(())
        }
    })?;
    require(
        results[0].is_ok() && results[1].is_err(),
        "observer failure did not remain lane-local",
    )?;
    require(
        first.is_valid() && !second.is_valid(),
        "observer failure crossed lane boundary",
    )?;
    require(
        first.history().is_empty() && second.history().is_empty(),
        "uncommitted turn changed retained transcript",
    )?;
    while first.turn_phase().is_some() {
        first.advance_turn(usize::MAX, |_| Ok(()))?;
    }
    require(
        first.is_valid() && !first.history().is_empty(),
        "healthy lane failed to commit after neighbor cancellation",
    )?;
    second.reset()?;
    cancelled.reset()?;
    require(
        second.is_valid() && cancelled.is_valid(),
        "failed lanes did not reset",
    )?;
    println!("batch_verify observer_isolation=true cancellation=true reset=true");
    Ok(())
}

pub(super) fn run(model: &Model) -> VerifyResult<()> {
    require(
        model.supports_chat(),
        "checkpoint has no recognized chat template",
    )?;
    let expected = reference(model)?;
    scheduler(model, &expected)?;
    observer_and_cancel(model)
}
