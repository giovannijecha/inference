mod chat;
mod options;

use std::{
    env,
    ffi::{OsStr, OsString},
    io::{self, Write},
    process::ExitCode,
};

use inference_cli::server::{self, Server, ServerConfig};
use inference_core::{Model, Tokenizer};
use options::{Mode, Options};

const HELP: &str = "inference — original local inference engine

Usage:
  inference [--help | --version]
  inference tokenize <model.gguf> <prompt>
  inference run <model.gguf> <prompt> [options]
  inference chat <model.gguf> [options] [--system TEXT]
  inference serve <model.gguf> [options] [--port N] [--model-id ID]

Options for run, chat and serve:
  --max-new-tokens N   Output budget per request or turn
  --context N          Session token capacity
  --temperature T      Zero selects greedy generation (default 0)
  --top-k K            Highest scoring tokens; zero disables (default 0)
  --top-p P            Nucleus probability in (0, 1] (default 1)
  --seed N             Deterministic sampling seed per request (default 0)
  --device cpu|cuda[:index]
  --gpu-layers N       Place the final N Mellum layers and output head on CUDA
  --draft FILE         Attach the matching BF16 Mellum MTP head for greedy generation
  --cuda-compute f32|q16
  --kernel scalar|avx2|avx2-batch|avx2-wide|vnni-precise|avx2-packed
  --threads N          Explicit CPU compute budget, including the caller
  --affinity A,B,...   Distinct logical CPU indices, one per thread

Serve scheduling options (explicit, default serial):
  --max-active N      Concurrent generations (1..8, default 1)
  --max-batch N       Independent decode lanes (profile-dependent, default 1)
  --max-retained N    Retained native sessions (1..8, default 2)
  --max-pending N     Queued work (0..16, default 16 in concurrent mode)
  --workspace-mib N   Host/device workspace reservation (default 4096 MiB)
  --prefill-quantum N Maximum input IDs before yielding (concurrent mode)
  --timing true|false Concurrent numeric-only phase telemetry (default false)

Run uses raw text, without a chat template, and writes only the continuation.
Chat uses the verified plain text template; enter messages, /reset or /exit.
Serve loads one text model and listens on 127.0.0.1 (default port 8080).
It exposes a bounded text-only Responses API and explicit native sessions.
Defaults: run 8 new tokens and context 256; chat 256 new tokens and the model's
verified context limit. Placement defaults to scalar CPU. CUDA requires a
CUDA-enabled build and supported device. F32 is the default CUDA compute
profile; q16 explicitly selects scaled 16-bit fixed-point projection inputs.";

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
        Err(CliError::Io(error)) => {
            eprintln!("terminal I/O: {error}");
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
            writeln!(stdout, "inference {}", inference_core::VERSION)?
        }
        [arg, model, input] if arg == "tokenize" => {
            let tokens = Tokenizer::from_gguf(model)?.encode(prompt(input)?)?;
            writeln!(stdout, "{tokens:?}")?;
        }
        [arg, model, input, options @ ..] if arg == "run" => {
            let input = prompt(input)?;
            let opts = Options::parse(options, Mode::Run)?;
            let model = load_model(model, &opts)?;
            let context = opts
                .context
                .unwrap_or_else(|| 256.min(model.context_limit()));
            let result = model.generate_with(input, opts.generation, context)?;
            stdout.write_all(result.text.as_bytes())?;
        }
        [arg, model, options @ ..] if arg == "chat" => {
            let opts = Options::parse(options, Mode::Chat)?;
            let model = load_model(model, &opts)?;
            let context = opts.context.unwrap_or_else(|| model.context_limit());
            chat::run(
                &model,
                context,
                opts.system,
                opts.generation,
                io::stdin().lock(),
                &mut stdout,
            )?;
        }
        [arg, model, options @ ..] if arg == "serve" => {
            let opts = Options::parse(options, Mode::Serve)?;
            let model = load_model(model, &opts)?;
            let context = opts.context.unwrap_or_else(|| model.context_limit());
            let mut service = Server::with_scheduling(
                &model,
                ServerConfig {
                    model_id: opts.model_id.unwrap_or(model.default_id()).to_owned(),
                    context,
                    generation: opts.generation,
                },
                opts.scheduling,
            )?;
            let listener = server::bind(opts.port)?;
            writeln!(
                stdout,
                "Inference ready at http://{}",
                listener.local_addr()?
            )?;
            stdout.flush()?;
            service.run(&listener)?;
        }
        _ => return Err(CliError::Usage("Unknown or incomplete arguments.")),
    }
    stdout.flush()?;
    Ok(())
}

fn load_model(path: &OsString, options: &Options<'_>) -> Result<Model, CliError> {
    let model = match (&options.cpu_config, options.gpu_layers, options.device) {
        (Some(config), Some(layers), inference_core::Device::Cuda { ordinal, .. }) => {
            Model::load_mixed(path, config.clone(), ordinal, layers)?
        }
        (Some(config), None, _) => Model::load_cpu(path, config.clone())?,
        (None, None, device) => Model::load_on(path, device)?,
        _ => return Err(CliError::Usage("Invalid mixed placement.")),
    };
    let model = if let Some(path) = options.draft {
        model.with_draft_head(path)?
    } else {
        model
    };
    if model.default_id().starts_with("mellum") {
        eprintln!("{} on {}", model.default_id(), model.placement());
    }
    Ok(model)
}

fn prompt(input: &OsStr) -> Result<&str, CliError> {
    input
        .to_str()
        .ok_or(CliError::Usage("The prompt must be UTF-8."))
}

enum CliError {
    Usage(&'static str),
    Model(inference_core::Error),
    Io(io::Error),
}

impl From<inference_core::Error> for CliError {
    fn from(error: inference_core::Error) -> Self {
        Self::Model(error)
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
