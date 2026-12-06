use std::path::Path;

use inference_core::{Generation, GenerationOptions, Model, StopReason, WorkspaceMemory};

use super::super::{Profile, VerifyResult, require};

pub(super) struct Expected {
    pub ids: Vec<u32>,
    pub text: String,
    pub input: usize,
    pub cached: usize,
    pub position: usize,
    pub stop: &'static str,
}

impl Expected {
    fn new(generation: Generation, cached: usize, position: usize) -> Self {
        Self {
            ids: generation.tokens,
            text: generation.text,
            input: generation.input_tokens,
            cached,
            position,
            stop: match generation.stop_reason {
                StopReason::EndOfSequence => "end_of_sequence",
                StopReason::TokenLimit => "token_limit",
            },
        }
    }
}

pub(super) struct Lane {
    pub prelude: String,
    pub main: String,
    pub followup: String,
    pub transient_prompt: String,
    pub options: GenerationOptions,
    pub first: Expected,
    pub expected: Expected,
    pub next: Expected,
    pub transient: Expected,
}

pub(super) struct Oracle {
    pub lanes: Vec<Lane>,
    pub shared: WorkspaceMemory,
    pub session: WorkspaceMemory,
}

fn options(index: usize) -> GenerationOptions {
    let mut options = GenerationOptions {
        max_new_tokens: 8,
        ..Default::default()
    };
    if index == 1 || index == 2 {
        options.sampling.temperature = 0.8;
        options.sampling.top_k = 20;
        options.sampling.top_p = 0.95;
        options.sampling.seed = 17 + index as u64;
    }
    options
}

pub(super) fn prepare(
    model_path: &Path,
    profile: Profile,
    context: usize,
    batch: usize,
) -> VerifyResult<Oracle> {
    let model = Model::load_on(model_path, profile.device())?;
    require(
        model.supports_chat() && model.context_limit() >= context,
        "oracle model lacks text context",
    )?;
    let shared = model.shared_memory(context, batch)?;
    let session = model.session_memory(context)?;
    let mut lanes = Vec::new();
    for index in 0..4 {
        let prelude = format!(
            "Remember this lane number: {}. {}",
            index + 1,
            "A short context sentence. ".repeat(index + 1)
        );
        let main = format!(
            "Continue the numbered list for lane {} with one short word per line. Start with 1:",
            index + 1
        );
        let followup = format!(
            "Continue lane {} from the next number, one short word per line.",
            index + 1
        );
        let transient_prompt = format!(
            "List a few short words for independent request {}:",
            index + 1
        );
        let mut conversation = model.conversation(context, None)?;
        let first = turn(
            &mut conversation,
            &prelude,
            GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
        )?;
        let settings = options(index);
        let expected = turn(&mut conversation, &main, settings)?;
        let next = turn(
            &mut conversation,
            &followup,
            GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
        )?;
        let mut transient = model.conversation(context, None)?;
        let mut transient_settings = settings;
        transient_settings.sampling.top_k = 0;
        transient_settings.sampling.seed = 0;
        let transient = turn(&mut transient, &transient_prompt, transient_settings)?;
        lanes.push(Lane {
            prelude,
            main,
            followup,
            transient_prompt,
            options: settings,
            first,
            expected,
            next,
            transient,
        });
    }
    Ok(Oracle {
        lanes,
        shared,
        session,
    })
}

fn turn(
    conversation: &mut inference_core::Conversation<'_>,
    user: &str,
    options: GenerationOptions,
) -> VerifyResult<Expected> {
    let cached = conversation.position();
    let generation = conversation.reply(user, options, |_| Ok(()))?;
    Ok(Expected::new(generation, cached, conversation.position()))
}
