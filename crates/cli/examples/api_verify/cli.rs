use std::{
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use inference_wire::json;

use super::{Profile, VerifyResult, http, require};

const CONTEXT: &str = "256";
const MAX_OUTPUT: &str = "4";
const PROMPTS: [&str; 2] = ["Hi", "Città 東京"];

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Reply {
    text: String,
    position: usize,
    stop: String,
}

fn placement(command: &mut Command, profile: Profile) {
    match profile {
        Profile::CpuPacked => {
            command.args(["--device", "cpu", "--kernel", "avx2-packed"]);
        }
        Profile::CudaF32 => {
            command.args(["--device", "cuda", "--cuda-compute", "f32"]);
        }
        Profile::CudaQ16 => {
            command.args(["--device", "cuda", "--cuda-compute", "q16"]);
        }
    }
}

fn request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> VerifyResult<http::Response> {
    http::finish(http::prepare(port, method, path, body)?)
}

fn api_reply(port: u16, path: &str, prompt: &str) -> VerifyResult<Reply> {
    let body = format!(
        "{{\"user\":{},\"max_output_tokens\":4}}",
        json::quote(prompt)
    );
    let response = request(port, "POST", path, Some(&body))?;
    require(response.status == 200, "CLI server native turn failed")?;
    let value = response.json()?;
    Ok(Reply {
        text: http::string(value.field("text")?)?.into(),
        position: http::number(value.field("position")?)?,
        stop: http::string(value.field("stop_reason")?)?.into(),
    })
}

fn chat_transcript(
    binary: &Path,
    model: &Path,
    profile: Profile,
    replies: &[Reply; 2],
) -> VerifyResult<()> {
    let mut command = Command::new(binary);
    command
        .arg("chat")
        .arg(model)
        .args(["--context", CONTEXT, "--max-new-tokens", MAX_OUTPUT])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    placement(&mut command, profile);
    let mut child = ChildGuard(command.spawn()?);
    {
        let mut input = child.0.stdin.take().ok_or("missing chat stdin")?;
        writeln!(input, "{}\n{}\n/exit", PROMPTS[0], PROMPTS[1])?;
    }
    let deadline = Instant::now() + Duration::from_secs(90);
    let status = loop {
        if let Some(status) = child.0.try_wait()? {
            break status;
        }
        require(
            Instant::now() < deadline,
            "CLI chat exceeded 90-second deadline",
        )?;
        thread::sleep(Duration::from_millis(50));
    };
    let mut stdout = String::new();
    let mut stderr = String::new();
    child
        .0
        .stdout
        .take()
        .ok_or("missing chat stdout")?
        .read_to_string(&mut stdout)?;
    child
        .0
        .stderr
        .take()
        .ok_or("missing chat stderr")?
        .read_to_string(&mut stderr)?;
    require(status.success(), format!("CLI chat failed: {stderr}"))?;
    let stop = |reason: &str| match reason {
        "end_of_sequence" => Ok("end of sequence"),
        "token_limit" => Ok("output limit"),
        _ => Err("unknown API stop reason"),
    };
    let expected = format!(
        "Chat ready (256 context tokens). Type /reset or /exit.\n\
         You> Assistant> {}\n[{} / 256 context tokens; {}]\n\
         You> Assistant> {}\n[{} / 256 context tokens; {}]\nYou> \n",
        replies[0].text,
        replies[0].position,
        stop(&replies[0].stop)?,
        replies[1].text,
        replies[1].position,
        stop(&replies[1].stop)?,
    );
    require(
        stdout.replace("\r\n", "\n") == expected.replace("\r\n", "\n"),
        format!(
            "CLI chat transcript differs from API replies\nactual: {stdout:?}\nexpected: {expected:?}"
        ),
    )?;
    Ok(())
}

pub(super) fn readiness(binary: &Path, model: &Path, profile: Profile) -> VerifyResult<()> {
    let mut command = Command::new(binary);
    command
        .arg("serve")
        .arg(model)
        .args([
            "--port",
            "0",
            "--context",
            CONTEXT,
            "--max-new-tokens",
            MAX_OUTPUT,
            "--model-id",
            "api-verify",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    placement(&mut command, profile);
    let mut child = ChildGuard(command.spawn()?);
    let stdout = child.0.stdout.take().ok_or("missing CLI stdout")?;
    let (sender, receiver) = mpsc::sync_channel(1);
    let reader = thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
        let _ = sender.send(result);
    });
    let line = receiver.recv_timeout(Duration::from_secs(90))??;
    reader.join().map_err(|_| "CLI readiness reader panicked")?;
    let port: u16 = line
        .trim()
        .strip_prefix("Inference ready at http://127.0.0.1:")
        .ok_or("unexpected CLI readiness address")?
        .parse()?;
    require(port != 0, "CLI did not publish its assigned port")?;
    let health = request(port, "GET", "/health", None)?;
    require(health.status == 200, "CLI health request failed")?;
    require(
        http::string(health.json()?.field("model")?)? == "api-verify",
        "CLI model ID mismatch",
    )?;
    let created = request(
        port,
        "POST",
        "/v1/sessions",
        Some(r#"{"model":"api-verify","context":256}"#),
    )?;
    require(created.status == 201, "CLI session creation failed")?;
    let id = http::string(created.json()?.field("id")?)?.to_owned();
    let path = format!("/v1/sessions/{id}/turns");
    let replies = [
        api_reply(port, &path, PROMPTS[0])?,
        api_reply(port, &path, PROMPTS[1])?,
    ];
    require(
        replies[0].position > 0 && replies[1].position > replies[0].position,
        "CLI server did not retain both turns",
    )?;
    let deleted = request(port, "DELETE", &format!("/v1/sessions/{id}"), None)?;
    require(deleted.status == 200, "CLI session deletion failed")?;
    drop(child);
    chat_transcript(binary, model, profile, &replies)
}
