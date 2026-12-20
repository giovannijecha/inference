//! Print raw tokenizer IDs without a chat template.

use inference_engine::Tokenizer;
use std::{
    env,
    io::{self, Write},
    process::ExitCode,
};

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let (Some(model), Some(text), None) = (args.next(), args.next(), args.next()) else {
        eprintln!("Usage: inference-tools tokenize MODEL.gguf PROMPT");
        return ExitCode::from(2);
    };
    let Some(text) = text.to_str() else {
        eprintln!("Prompt must be UTF-8");
        return ExitCode::from(2);
    };
    match Tokenizer::from_gguf(std::path::PathBuf::from(model))
        .and_then(|tokenizer| tokenizer.encode(text))
    {
        Ok(ids) => match writeln!(io::stdout().lock(), "{ids:?}") {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
