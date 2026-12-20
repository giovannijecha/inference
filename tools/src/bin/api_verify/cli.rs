use super::{Profile, VerifyResult, http, require};
use inference_engine::json;
use inference_tools::service::Launch;
use std::path::Path;
pub(super) fn readiness(binary: &Path, model: &Path, profile: Profile) -> VerifyResult<()> {
    let service = Launch {
        binary,
        model,
        id: "api-verify",
        device: profile.device(),
        context: 256,
        output: 4,
        options: &[("--max-active".into(), "1".into())],
    }
    .start()?;
    let port = service.port;
    let health = http::finish(http::prepare(port, "GET", "/health", None)?)?;
    require(health.status == 200, "control health request failed")?;
    let status = service.admin(&["status", "--json"])?;
    require(
        http::string(json::parse(&status)?.field("model")?)? == "api-verify",
        "control model ID mismatch",
    )?;
    let body = format!(
        "{{\"model\":\"api-verify\",\"input\":[{{\"role\":\"user\",\"content\":{}}}],\"max_output_tokens\":4}}",
        json::quote("Hi"),
    );
    let response = http::finish(http::prepare(port, "POST", "/v1/responses", Some(&body))?)?;
    require(
        response.status == 200,
        format!("control Responses returned {}", response.status),
    )?;
    require(
        response.json()?.field("usage").is_ok(),
        "control Responses usage missing",
    )?;
    let removed = http::finish(http::prepare(port, "POST", "/v1/sessions", Some("{}"))?)?;
    require(removed.status == 404, "control retained session route")?;
    Ok(())
}
