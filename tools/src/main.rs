//! Development command dispatcher. Build the workspace before invoking a sibling tool.

use std::{
    env,
    ffi::OsStr,
    path::PathBuf,
    process::{Command, ExitCode},
};

const COMMANDS: &[(&str, &str)] = &[
    ("campaign", "campaign"),
    ("microbench", "microbench"),
    ("run", "run"),
    ("tokenize", "tokenize"),
    ("cpu-bench", "cpu_bench"),
    ("cpu-verify", "cpu_verify"),
    ("runtime-verify", "runtime_verify"),
    ("api-bench", "api_bench"),
    ("api-verify", "api_verify"),
];

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        eprintln!(
            "Usage: inference-tools <campaign|microbench|run|tokenize|cpu-bench|cpu-verify|runtime-verify|api-bench|api-verify> [arguments]"
        );
        return ExitCode::from(2);
    };
    let Some((_, binary)) = COMMANDS
        .iter()
        .find(|(name, _)| OsStr::new(name) == command)
    else {
        eprintln!("Unknown tools command: {}", command.to_string_lossy());
        return ExitCode::from(2);
    };
    let mut path = match env::current_exe() {
        Ok(path) => path,
        Err(error) => {
            eprintln!("Cannot locate tools executable: {error}");
            return ExitCode::FAILURE;
        }
    };
    path.set_file_name(PathBuf::from(*binary));
    if cfg!(windows) {
        path.set_extension("exe");
    }
    match Command::new(&path).args(args).status() {
        Ok(status) => ExitCode::from(
            status
                .code()
                .and_then(|code| u8::try_from(code).ok())
                .unwrap_or(1),
        ),
        Err(error) => {
            eprintln!(
                "Cannot launch {}: {error}. Build the workspace first.",
                path.display()
            );
            ExitCode::FAILURE
        }
    }
}
