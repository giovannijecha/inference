//! Fixed-workload comparison settings.

use inference_core::CpuKernel;
use std::{ffi::OsString, io, path::PathBuf};

pub(super) const USAGE: &str = "Usage: cpu_bench <model.gguf> [--cpu N] [--context N]\n  [--prompts N,N] [--new-tokens N] [--repeat N] [--kernel scalar|avx2|avx2-batch|avx2-wide|vnni-precise|avx2-packed]\n  [--reference /path/to/llama-server]\nDefaults: CPU 0, context 512, prompt lengths 32,128, 8 new tokens, 3 repetitions, scalar kernel.";

pub(super) struct Args {
    pub model: PathBuf,
    pub cpu: usize,
    pub context: usize,
    pub prompts: Vec<usize>,
    pub new_tokens: usize,
    pub repeat: usize,
    pub kernel: CpuKernel,
    pub reference: Option<PathBuf>,
}

impl Args {
    pub(super) fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<Option<Self>> {
        let Some(model) = args.next() else {
            return Ok(None);
        };
        if model == "--help" || model == "-h" {
            return Ok(None);
        }
        let mut parsed = Self {
            model: model.into(),
            cpu: 0,
            context: 512,
            prompts: vec![32, 128],
            new_tokens: 8,
            repeat: 3,
            kernel: CpuKernel::Scalar,
            reference: None,
        };
        while let Some(flag) = args.next() {
            let value = args.next().ok_or_else(|| invalid("option needs a value"))?;
            if flag == "--reference" {
                if parsed.reference.replace(value.into()).is_some() {
                    return Err(invalid("duplicate reference executable"));
                }
                continue;
            }
            let value = value
                .to_str()
                .ok_or_else(|| invalid("expected UTF-8 argument"))?;
            let parse = |s: &str| {
                s.parse::<usize>()
                    .map_err(|_| invalid("expected an unsigned integer"))
            };
            match flag.to_str() {
                Some("--cpu") => parsed.cpu = parse(value)?,
                Some("--context") => parsed.context = parse(value)?,
                Some("--prompts") => {
                    parsed.prompts = value.split(',').map(parse).collect::<io::Result<_>>()?
                }
                Some("--new-tokens") => parsed.new_tokens = parse(value)?,
                Some("--repeat") => parsed.repeat = parse(value)?,
                Some("--kernel") => parsed.kernel = value.parse().map_err(invalid)?,
                _ => return Err(invalid("unknown cpu_bench option")),
            }
        }
        if !(2..=128).contains(&parsed.new_tokens)
            || !(1..=12).contains(&parsed.repeat)
            || !(3..=1024).contains(&parsed.context)
            || !(1..=8).contains(&parsed.prompts.len())
            || parsed
                .prompts
                .iter()
                .any(|&count| count < 8 || count.saturating_add(parsed.new_tokens) > parsed.context)
        {
            return Err(invalid(
                "need 1..=12 repetitions, 2..=128 new tokens and 1..=8 prompt lengths >= 8 that fit the context (max 1024)",
            ));
        }
        Ok(Some(parsed))
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_real_prompt_plus_generation_against_capacity() {
        let parse = |count| {
            Args::parse(
                ["x.gguf", "--context", "40", "--prompts", count]
                    .into_iter()
                    .map(OsString::from),
            )
        };
        assert_eq!(parse("16,32").unwrap().unwrap().prompts, [16, 32]);
        assert!(parse("16,33").is_err());
        assert!(parse("0").is_err());
    }
}
