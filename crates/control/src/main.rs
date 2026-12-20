mod admin;
mod artifacts;
mod client;
mod credentials;
mod install;
mod jsonc;
mod persist;
mod serve;
mod settings;
mod settings_path;
#[cfg(windows)]
mod windows_security;

use std::{
    env,
    ffi::OsString,
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

use inference_engine::{Device, json};
use settings::Settings;

const HELP: &str = "Inference native model service

Usage: inference [--config FILE] COMMAND
       inference --help | --version

Commands:
  config init|check [--json]
  serve
  models list [--json]
  models add ID PATH [--context N]
  models remove ID
  models load ID
  models unload ID
  models verify ID [--json]
  models pull ID REPO --revision COMMIT --file NAME[=SHA256]... [--context N]
  status [--model ID] [--json]
  cache status [--model ID] [--json]
  cache limit MIB
  cache clear (--model ID | --all) --yes
  profile [--device cpu|cuda:N] [--json]
  install --user

Service commands accept --endpoint http://HOST:PORT and --token-file FILE.
Token values are never accepted as command arguments. Run config init first.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(if error.kind() == io::ErrorKind::InvalidInput {
                2
            } else {
                1
            })
        }
    }
}

fn run() -> io::Result<()> {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    let mut out = io::stdout().lock();
    if args.is_empty() || args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        return writeln!(out, "{HELP}");
    }
    if args.len() == 1 && (args[0] == "--version" || args[0] == "-V") {
        return writeln!(out, "inference {}", inference_engine::VERSION);
    }
    let (raw_path, start) = if args.first().is_some_and(|s| s == "--config") {
        if args.len() < 3 {
            return Err(invalid("--config requires a file and command"));
        }
        (PathBuf::from(&args[1]), 2)
    } else {
        (settings_path::default_path()?, 0)
    };
    let path = settings_path::resolve(&raw_path)?;
    let words = args[start..]
        .iter()
        .map(|s| {
            s.to_str()
                .ok_or_else(|| invalid("command arguments must be UTF-8"))
        })
        .collect::<io::Result<Vec<_>>>()?;
    match words.as_slice() {
        ["config", "init"] => {
            credentials::init(&path)?;
            writeln!(out, "Created {}", path.display())
        }
        ["config", "check"] | ["config", "check", "--json"] => {
            Settings::load(&path)?;
            if words.last() == Some(&"--json") {
                writeln!(out, "{{\"valid\":true}}")
            } else {
                writeln!(out, "Configuration valid: {}", path.display())
            }
        }
        ["serve"] => serve::run(Settings::load(&path)?, &mut out),
        ["profile", rest @ ..] => profile(&path, rest, &mut out),
        ["install", "--user"] => install::user(&path, &mut out),
        ["models", action, rest @ ..] => service(&path, "models", action, rest, &mut out),
        ["cache", action, rest @ ..] => service(&path, "cache", action, rest, &mut out),
        ["status", rest @ ..] => service(&path, "", "status", rest, &mut out),
        _ => Err(invalid(
            "unknown or incomplete command; run inference --help",
        )),
    }
}

fn profile(path: &std::path::Path, args: &[&str], out: &mut impl Write) -> io::Result<()> {
    let settings = Settings::load(path)?;
    let mut device = settings.device;
    let mut json_flag = false;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--device" => {
                let raw = *args
                    .get(i + 1)
                    .ok_or_else(|| invalid("--device requires cpu or cuda:N"))?;
                device = if raw == "cpu" {
                    Device::default()
                } else {
                    Device::cuda(
                        raw.strip_prefix("cuda:")
                            .ok_or_else(|| invalid("device must be cpu or cuda:N"))?
                            .parse()
                            .map_err(|_| invalid("invalid CUDA device ordinal"))?,
                    )
                };
                i += 2;
            }
            "--json" if !json_flag => {
                json_flag = true;
                i += 1;
            }
            _ => return Err(invalid("unknown profile option")),
        }
    }
    let dir = settings
        .cache_path
        .unwrap_or_else(|| settings_path::parent_dir(path).join("data/prefix"));
    let result = inference_engine::machine_profile(device, &dir).map_err(io::Error::other)?;
    writeln!(out, "{result}")
}

fn service(
    path: &std::path::Path,
    group: &str,
    action: &str,
    args: &[&str],
    out: &mut impl Write,
) -> io::Result<()> {
    let settings = Settings::load(path)?;
    let mut endpoint = format!("http://127.0.0.1:{}", settings.listen.port());
    let mut token_file = settings.admin_token_file.clone();
    let mut json_flag = false;
    let mut context = None;
    let mut revision = None;
    let mut files = Vec::new();
    let mut model = None;
    let mut all = false;
    let mut yes = false;
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--endpoint" => {
                endpoint = next(args, i, "--endpoint")?.into();
                i += 2;
            }
            "--token-file" => {
                token_file = PathBuf::from(next(args, i, "--token-file")?);
                i += 2;
            }
            "--json" if !json_flag => {
                json_flag = true;
                i += 1;
            }
            "--context" => {
                context = Some(positive(next(args, i, "--context")?, "context")?);
                i += 2;
            }
            "--revision" => {
                revision = Some(next(args, i, "--revision")?);
                i += 2;
            }
            "--file" => {
                files.push(next(args, i, "--file")?);
                i += 2;
            }
            "--model" => {
                model = Some(next(args, i, "--model")?);
                i += 2;
            }
            "--all" if !all => {
                all = true;
                i += 1;
            }
            "--yes" if !yes => {
                yes = true;
                i += 1;
            }
            word if !word.starts_with('-') => {
                positional.push(word);
                i += 1;
            }
            _ => return Err(invalid("unknown or duplicate command option")),
        }
    }
    let route = if group.is_empty() {
        action.to_owned()
    } else {
        format!("{group}/{action}")
    };
    if json_flag
        && !matches!(
            route.as_str(),
            "models/list" | "models/verify" | "status" | "cache/status"
        )
        || context.is_some() && !matches!(route.as_str(), "models/add" | "models/pull")
        || revision.is_some() && route != "models/pull"
        || !files.is_empty() && route != "models/pull"
        || model.is_some() && !matches!(route.as_str(), "status" | "cache/status" | "cache/clear")
        || (all || yes) && route != "cache/clear"
    {
        return Err(invalid("option is not valid for this command"));
    }
    let body = match route.as_str() {
        "models/list" | "cache/status" | "status" => {
            if !positional.is_empty() || (route == "models/list" && model.is_some()) {
                return Err(invalid("unexpected positional argument"));
            }
            model
                .map(|id| format!("{{\"model\":{}}}", json::quote(id)))
                .unwrap_or_else(|| "{}".into())
        }
        "models/add" => {
            if positional.len() != 2 {
                return Err(invalid("models add requires ID PATH [--context N]"));
            }
            format!(
                "{{\"model\":{},\"path\":{}{} }}",
                json::quote(positional[0]),
                json::quote(positional[1]),
                context
                    .map(|v| format!(",\"context\":{v}"))
                    .unwrap_or_default()
            )
        }
        "models/pull" => {
            if positional.len() != 2 || revision.is_none() || files.is_empty() {
                return Err(invalid(
                    "models pull requires ID REPO --revision COMMIT and --file NAME[=SHA256]",
                ));
            }
            let list = files
                .iter()
                .map(|s| {
                    let (name, sha) = s.split_once('=').unwrap_or((s, ""));
                    if name.is_empty()
                        || s.contains('=') && sha.is_empty()
                        || !sha.is_empty()
                            && (sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()))
                    {
                        return Err(invalid("--file requires NAME or NAME=64-hex-SHA256"));
                    }
                    Ok(format!(
                        "{{\"name\":{},\"sha256\":{}}}",
                        json::quote(name),
                        json::quote(sha)
                    ))
                })
                .collect::<io::Result<Vec<_>>>()?
                .join(",");
            format!(
                "{{\"model\":{},\"repo\":{},\"revision\":{},\"files\":[{list}]{} }}",
                json::quote(positional[0]),
                json::quote(positional[1]),
                json::quote(revision.unwrap()),
                context
                    .map(|v| format!(",\"context\":{v}"))
                    .unwrap_or_default()
            )
        }
        "models/remove" | "models/load" | "models/unload" | "models/verify" => {
            if positional.len() != 1 || model.is_some() {
                return Err(invalid("model command requires ID"));
            }
            format!("{{\"model\":{}}}", json::quote(positional[0]))
        }
        "cache/limit" => {
            if positional.len() != 1 {
                return Err(invalid("cache limit requires MIB"));
            }
            format!(
                "{{\"limit_mib\":{}}}",
                positional[0]
                    .parse::<usize>()
                    .map_err(|_| invalid("cache limit must be a nonnegative integer"))?
            )
        }
        "cache/clear" => {
            if !positional.is_empty() || !yes || all == model.is_some() {
                return Err(invalid(
                    "cache clear requires --yes and exactly one of --model ID or --all",
                ));
            }
            if all {
                "{\"all\":true}".into()
            } else {
                format!("{{\"model\":{}}}", json::quote(model.unwrap()))
            }
        }
        _ => return Err(invalid("unknown service command")),
    };
    let token = credentials::read_token(&token_file)?;
    let response = client::request(&endpoint, settings.allow_lan, &token, &route, &body)?;
    if json_flag || !response.is_empty() {
        writeln!(out, "{response}")
    } else {
        Ok(())
    }
}

fn next<'a>(args: &'a [&str], i: usize, option: &str) -> io::Result<&'a str> {
    args.get(i + 1)
        .copied()
        .filter(|s| !s.starts_with("--"))
        .ok_or_else(|| invalid(format!("{option} needs a value")))
}
fn positive(raw: &str, name: &str) -> io::Result<usize> {
    raw.parse::<usize>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid(format!("{name} must be positive")))
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
