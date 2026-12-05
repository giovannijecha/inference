//! A lost reply must make retained state explicitly uncertain until reset.

use std::net::{Shutdown, TcpListener};

use inference_cli::server::Server;
use inference_core::Model;

use super::{VerifyResult, http, options, require};

pub(super) fn run(
    model: &Model,
    server: &mut Server<'_>,
    listener: &TcpListener,
) -> VerifyResult<()> {
    let created = http::served(
        server,
        listener,
        "POST",
        "/v1/sessions",
        Some(r#"{"model":"api-verify","context":256}"#),
    )?;
    require(
        created.status == 201,
        "output-failure session creation failed",
    )?;
    let id = http::string(created.json()?.field("id")?)?.to_owned();
    let metadata_path = format!("/v1/sessions/{id}");
    let turns_path = format!("{metadata_path}/turns");
    let body = r#"{"user":"Hi","max_output_tokens":4}"#;

    // The full request reaches the server. Only its response path is broken.
    let client = http::prepare(
        listener.local_addr()?.port(),
        "POST",
        &turns_path,
        Some(body),
    )?;
    let (peer, _) = listener.accept()?;
    peer.shutdown(Shutdown::Write)?;
    let failure = server.serve_connection(peer);
    drop(client);
    require(
        failure.is_err(),
        "closed server write half unexpectedly delivered a reply",
    )?;

    let metadata = http::served(server, listener, "GET", &metadata_path, None)?;
    require(
        metadata.status == 200,
        "uncertain session metadata unavailable",
    )?;
    let metadata = metadata.json()?;
    require(
        !metadata.field("valid")?.boolean()?,
        "uncertain session remains valid",
    )?;
    require(
        http::number(metadata.field("position")?)? > 0,
        "generation did not commit before output failure",
    )?;
    let blocked = http::served(server, listener, "POST", &turns_path, Some(body))?;
    require(
        blocked.status == 409,
        "uncertain session accepted another turn",
    )?;
    require(
        http::string(blocked.json()?.field("error")?.field("code")?)? == "session_invalid",
        "wrong uncertain-session error",
    )?;

    let reset = http::served(
        server,
        listener,
        "POST",
        &format!("{metadata_path}/reset"),
        Some("{}"),
    )?;
    require(reset.status == 200, "uncertain session reset failed")?;
    let reset = reset.json()?;
    require(
        reset.field("valid")?.boolean()? && http::number(reset.field("position")?)? == 0,
        "reset did not restore validity",
    )?;
    let mut direct = model.conversation(256, None)?;
    let expected = direct.reply("Hi", options(4), |_| Ok(()))?;
    let resumed = http::served(server, listener, "POST", &turns_path, Some(body))?;
    require(resumed.status == 200, "reset session cannot generate")?;
    require(
        resumed.json()?.field("token_ids")?.ids()? == expected.tokens,
        "reset session IDs differ",
    )?;
    let deleted = http::served(server, listener, "DELETE", &metadata_path, None)?;
    require(deleted.status == 200, "uncertain-session cleanup failed")?;
    Ok(())
}
