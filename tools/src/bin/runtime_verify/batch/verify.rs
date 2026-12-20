use inference_engine::{DecodeMode, DecodeStep, Model};

use super::{VerifyResult, input, require, winner};

fn compare_logits(
    label: &str,
    expected: &[f32],
    actual: &[f32],
    tolerance: f32,
    lane: usize,
) -> VerifyResult<f32> {
    require(
        expected.len() == actual.len(),
        format!("{label}: vocabulary size changed"),
    )?;
    let mut worst = 0.0_f32;
    for (id, (&left, &right)) in expected.iter().zip(actual).enumerate() {
        require(
            left.is_finite() && right.is_finite(),
            format!("{label}: non-finite logit lane={lane} id={id}"),
        )?;
        let delta = (left - right).abs();
        if delta > tolerance {
            return Err(format!(
                "{label}: logit delta lane={lane} id={id} delta={delta} limit={tolerance}"
            )
            .into());
        }
        worst = worst.max(delta);
    }
    require(
        winner(expected) == winner(actual),
        format!("{label}: winner differs lane={lane}"),
    )?;
    Ok(worst)
}

fn case(
    model: &Model,
    label: &str,
    capacities: &[usize],
    positions: &[usize],
    round: usize,
    tolerance: f32,
) -> VerifyResult<()> {
    let count = capacities.len();
    require(
        (2..=8).contains(&count) && positions.len() == count,
        "invalid verification case",
    )?;
    let prompts = positions
        .iter()
        .enumerate()
        .map(|(lane, &position)| input(model.tokenizer(), position, lane + 8 * round))
        .collect::<VerifyResult<Vec<_>>>()?;
    let mut isolated = capacities
        .iter()
        .map(|&capacity| model.session(capacity))
        .collect::<inference_engine::Result<Vec<_>>>()?;
    let mut cohort = capacities
        .iter()
        .map(|&capacity| model.session(capacity))
        .collect::<inference_engine::Result<Vec<_>>>()?;
    let mut tokens = Vec::with_capacity(count);
    for (lane, ((single, batched), prompt)) in isolated
        .iter_mut()
        .zip(cohort.iter_mut())
        .zip(&prompts)
        .enumerate()
    {
        let lone = winner(single.prefill(prompt)?);
        let batched = winner(batched.prefill(prompt)?);
        require(
            lone == batched,
            format!("{label}: prefill winner differs lane={lane}"),
        )?;
        tokens.push(lone);
    }
    let mut expected = Vec::with_capacity(count);
    for (lane, (&token, session)) in tokens.iter().zip(isolated.iter_mut()).enumerate() {
        let mut step = [DecodeStep::new(&mut *session, token, DecodeMode::Logits)];
        model.decode_batch(&mut step)?;
        expected.push(step[0].scores().ok_or("missing isolated logits")?.to_vec());
        require(
            session.position() == positions[lane] + 1,
            format!("{label}: isolated position differs lane={lane}"),
        )?;
    }
    let mut steps = cohort
        .iter_mut()
        .zip(&tokens)
        .map(|(session, &token)| DecodeStep::new(session, token, DecodeMode::Logits))
        .collect::<Vec<_>>();
    model.decode_batch(&mut steps)?;
    let mut worst = 0.0_f32;
    let mut winners = Vec::with_capacity(count);
    for (lane, step) in steps.iter().enumerate() {
        let actual = step.scores().ok_or("missing cohort logits")?;
        worst = worst.max(compare_logits(
            label,
            &expected[lane],
            actual,
            tolerance,
            lane,
        )?);
        winners.push(winner(actual));
    }
    drop(steps);
    require(
        cohort
            .iter()
            .zip(positions)
            .all(|(session, &position)| session.position() == position + 1),
        format!("{label}: cohort position differs"),
    )?;
    println!(
        "batch_verify case={label} round={round} lanes={count} worst_logit_delta={worst:.8} winners={winners:?}"
    );
    Ok(())
}

fn ceiling(model: &Model) -> VerifyResult<()> {
    let positions = [4032, 384];
    let capacities = [4096, 512];
    let mut sessions = capacities
        .iter()
        .map(|&capacity| model.session(capacity))
        .collect::<inference_engine::Result<Vec<_>>>()?;
    let mut tokens = Vec::new();
    for (lane, session) in sessions.iter_mut().enumerate() {
        let prompt = input(model.tokenizer(), positions[lane], lane + 30)?;
        tokens.push(winner(session.prefill(&prompt)?));
    }
    for _ in 0..64 {
        let mut steps = sessions
            .iter_mut()
            .zip(&tokens)
            .map(|(session, &token)| DecodeStep::new(session, token, DecodeMode::Greedy))
            .collect::<Vec<_>>();
        model.decode_batch(&mut steps)?;
        tokens = steps
            .iter()
            .map(|step| step.selected().expect("greedy ID"))
            .collect();
    }
    require(
        sessions[0].position() == 4096 && sessions[1].position() == 448,
        "ceiling setup did not reach expected positions",
    )?;
    let before = sessions
        .iter()
        .map(|session| session.position())
        .collect::<Vec<_>>();
    let mut steps = sessions
        .iter_mut()
        .zip(&tokens)
        .map(|(session, &token)| DecodeStep::new(session, token, DecodeMode::Greedy))
        .collect::<Vec<_>>();
    require(
        model.decode_batch(&mut steps).is_err(),
        "4096 ceiling was accepted",
    )?;
    drop(steps);
    require(
        sessions
            .iter()
            .zip(before)
            .all(|(session, position)| session.position() == position),
        "rejected cohort mutated session position",
    )?;
    println!("batch_verify case=4096-ceiling rejected=true positions=[4096,448]");
    Ok(())
}

pub(super) fn run(model: &Model, tolerance: f32) -> VerifyResult<()> {
    case(
        model,
        "short-mixed-positions",
        &[512, 512],
        &[128, 384],
        0,
        tolerance,
    )?;
    case(
        model,
        "long-sliding-wrap",
        &[4096, 4096],
        &[3072, 4032],
        0,
        tolerance,
    )?;
    for round in 0..2 {
        case(
            model,
            "mixed-capacity-graph-reload",
            &[512, 4096, 512, 4096],
            &[128, 3072, 384, 4032],
            round,
            tolerance,
        )?;
    }
    case(
        model,
        "eight-short",
        &[512; 8],
        &[128, 384, 128, 384, 128, 384, 128, 384],
        0,
        tolerance,
    )?;
    case(
        model,
        "eight-long",
        &[4096; 8],
        &[3072, 4032, 3072, 4032, 3072, 4032, 3072, 4032],
        0,
        tolerance,
    )?;
    ceiling(model)
}
