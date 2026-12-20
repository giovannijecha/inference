//! Four simultaneous Responses requests compared with independent direct calls.

#[path = "concurrent/process.rs"]
mod process;

use super::{Profile, VerifyResult, http, require};
use inference_engine::{GenerationOptions, Model, json};
use process::start;
use std::path::Path;

pub(super) fn run(model_path: &Path, binary: &Path, profile: Profile) -> VerifyResult<()> {
    let context = if matches!(profile, Profile::CpuPacked) {
        512
    } else {
        4096
    };
    let expected = {
        let model = Model::load_on(model_path, profile.device())?;
        require(
            model.supports_chat() && model.context_limit() >= context,
            "oracle lacks chat context",
        )?;
        (0..4)
            .map(|index| {
                let prompt = prompt(index);
                let mut conversation = model.conversation(context, None)?;
                let result = conversation.reply(
                    &prompt,
                    GenerationOptions {
                        max_new_tokens: 8,
                        ..Default::default()
                    },
                    |_| Ok(()),
                )?;
                Ok::<_, Box<dyn std::error::Error>>(result.text)
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let server = start(binary, model_path, profile, context)?;
    let port = server.port;
    let actual = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|index| {
                scope.spawn(move || request(port, index).map_err(|error| error.to_string()))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join())
            .collect::<Vec<_>>()
    });
    for (index, result) in actual.into_iter().enumerate() {
        let text = result
            .map_err(|_| "concurrent client panicked")?
            .map_err(std::io::Error::other)?;
        require(
            text == expected[index],
            format!("concurrent lane {index} differs from direct output"),
        )?;
    }
    let health = http::finish(http::prepare(server.port, "GET", "/health", None)?)?;
    require(health.status == 200, "concurrent health failed")?;
    Ok(())
}

fn prompt(index: usize) -> String {
    format!(
        "Continue the numbered list for lane {} with one short word per line. Start with 1:",
        index + 1
    )
}

fn request(port: u16, index: usize) -> VerifyResult<String> {
    let body = format!(
        "{{\"model\":\"api-concurrent\",\"input\":{},\"max_output_tokens\":8}}",
        json::quote(&prompt(index))
    );
    let response = http::finish(http::prepare(port, "POST", "/v1/responses", Some(&body))?)?;
    require(
        response.status == 200,
        format!("concurrent lane {index} returned {}", response.status),
    )?;
    require(
        response.queue_wait_us.is_some(),
        "missing concurrent queue timing",
    )?;
    let value = response.json()?;
    let json::Value::Array(output) = value.field("output")? else {
        return Err("missing output".into());
    };
    let json::Value::Array(content) = output.first().ok_or("empty output")?.field("content")?
    else {
        return Err("missing content".into());
    };
    Ok(http::string(content.first().ok_or("empty content")?.field("text")?)?.to_owned())
}
