use std::{
    env,
    ffi::{OsStr, OsString},
    io::{self, Write},
    process::ExitCode,
};

use inference_core::{CpuKernel, Model, Tokenizer};

const DEFAULT_NEW_TOKENS: usize = 8;
const DEFAULT_CONTEXT: usize = 256;

const HELP: &str = "inference — original local inference engine

Usage:
  inference [--help | --version]
  inference tokenize <model.gguf> <prompt>
  inference run <model.gguf> <prompt> [--max-new-tokens N] [--context N]
    [--kernel scalar|avx2|avx2-batch|avx2-wide|vnni-precise|avx2-packed]

Run a supported Qwen3 or LFM3 GGUF v3 model on the CPU (scalar by default).
Prompts are raw text, without a chat template. Run writes only the continuation.
Defaults: 8 new tokens, context of 256 (or the model's limit, if lower).";

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Usage(message)) => {
            eprintln!("{message} Run inference --help.");
            ExitCode::from(2)
        }
        Err(CliError::Model(error)) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
        Err(CliError::Output(error)) => {
            eprintln!("output I/O: {error}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[OsString]) -> Result<(), CliError> {
    let mut stdout = io::stdout().lock();
    match args {
        [] => writeln!(stdout, "{HELP}")?,
        [arg] if arg == "--help" || arg == "-h" => writeln!(stdout, "{HELP}")?,
        [arg] if arg == "--version" || arg == "-V" => {
            writeln!(stdout, "inference {}", inference_core::VERSION)?;
        }
        [arg, model, input] if arg == "tokenize" => {
            let input = prompt(input)?;
            let tokens = Tokenizer::from_gguf(model)?.encode(input)?;
            writeln!(stdout, "{tokens:?}")?;
        }
        [arg, model, input, options @ ..] if arg == "run" => {
            let input = prompt(input)?;
            let (new_tokens, context, kernel) = run_options(options)?;
            let model = Model::load_with_kernel(model, kernel)?;
            let context = context.unwrap_or_else(|| DEFAULT_CONTEXT.min(model.context_limit()));
            let result = model.generate(input, new_tokens, context)?;
            stdout.write_all(result.text.as_bytes())?;
        }
        _ => return Err(CliError::Usage("Unknown or incomplete arguments.")),
    }
    stdout.flush()?;
    Ok(())
}

fn prompt(input: &OsStr) -> Result<&str, CliError> {
    input
        .to_str()
        .ok_or(CliError::Usage("The prompt must be UTF-8."))
}

fn run_options(options: &[OsString]) -> Result<(usize, Option<usize>, CpuKernel), CliError> {
    let mut new_tokens = None;
    let mut context = None;
    let mut kernel = None;
    let mut pairs = options.chunks_exact(2);
    for pair in &mut pairs {
        if pair[0] == "--kernel" {
            let value = pair[1]
                .to_str()
                .unwrap_or("")
                .parse()
                .map_err(CliError::Usage)?;
            if kernel.replace(value).is_some() {
                return Err(CliError::Usage("Duplicate run option."));
            }
            continue;
        }
        let destination = match pair[0].to_str() {
            Some("--max-new-tokens") => &mut new_tokens,
            Some("--context") => &mut context,
            _ => return Err(CliError::Usage("Unknown run option.")),
        };
        let value = pair[1]
            .to_str()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value != 0)
            .ok_or(CliError::Usage("Run options require a positive integer."))?;
        if destination.replace(value).is_some() {
            return Err(CliError::Usage("Duplicate run option."));
        }
    }
    if !pairs.remainder().is_empty() {
        return Err(CliError::Usage("Missing value for run option."));
    }
    Ok((
        new_tokens.unwrap_or(DEFAULT_NEW_TOKENS),
        context,
        kernel.unwrap_or_default(),
    ))
}

enum CliError {
    Usage(&'static str),
    Model(inference_core::Error),
    Output(io::Error),
}

impl From<inference_core::Error> for CliError {
    fn from(error: inference_core::Error) -> Self {
        Self::Model(error)
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::Output(error)
    }
}
