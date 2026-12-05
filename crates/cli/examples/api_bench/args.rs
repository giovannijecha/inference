use std::{error::Error, path::PathBuf};

use inference_core::{CpuKernel, CudaCompute, Device, Model};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Responses,
    Session,
    Cached,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::Session => "session",
            Self::Cached => "cached",
        }
    }
}

#[derive(Clone, Copy)]
pub enum Profile {
    Avx2Packed,
    CudaF32,
    CudaQ16,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Avx2Packed => "avx2-packed",
            Self::CudaF32 => "cuda-f32",
            Self::CudaQ16 => "cuda-q16",
        }
    }

    pub fn device(self) -> Device {
        match self {
            Self::Avx2Packed => Device::Cpu(CpuKernel::Avx2Packed),
            Self::CudaF32 => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            },
            Self::CudaQ16 => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::Q16,
            },
        }
    }
}

pub struct Args {
    pub model: PathBuf,
    pub profile: Profile,
    pub mode: Mode,
    pub context: usize,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub warmups: usize,
    pub pairs: usize,
}

const USAGE: &str = "Usage: api_bench MODEL.gguf --profile avx2-packed|cuda-f32|cuda-q16 --mode responses|session|cached --context N --prompt-tokens N --output-tokens N [--warmups N>=3] [--pairs N]";

impl Args {
    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let args: Vec<_> = args.collect();
        if args.is_empty() || args.len() % 2 != 1 {
            return Err(USAGE.into());
        }
        let model = PathBuf::from(&args[0]);
        let mut profile = None;
        let mut mode = None;
        let mut context = None;
        let mut prompt_tokens = None;
        let mut output_tokens = None;
        let mut warmups = 3;
        let mut pairs = 9;
        for pair in args[1..].chunks_exact(2) {
            match pair[0].as_str() {
                "--profile" if profile.is_none() => {
                    profile = Some(match pair[1].as_str() {
                        "avx2-packed" => Profile::Avx2Packed,
                        "cuda-f32" => Profile::CudaF32,
                        "cuda-q16" => Profile::CudaQ16,
                        _ => return Err(USAGE.into()),
                    });
                }
                "--mode" if mode.is_none() => {
                    mode = Some(match pair[1].as_str() {
                        "responses" => Mode::Responses,
                        "session" => Mode::Session,
                        "cached" => Mode::Cached,
                        _ => return Err(USAGE.into()),
                    });
                }
                "--context" if context.is_none() => context = Some(pair[1].parse()?),
                "--prompt-tokens" if prompt_tokens.is_none() => {
                    prompt_tokens = Some(pair[1].parse()?)
                }
                "--output-tokens" if output_tokens.is_none() => {
                    output_tokens = Some(pair[1].parse()?)
                }
                "--warmups" => warmups = pair[1].parse()?,
                "--pairs" => pairs = pair[1].parse()?,
                _ => return Err(USAGE.into()),
            }
        }
        let (Some(profile), Some(mode), Some(context), Some(prompt_tokens), Some(output_tokens)) =
            (profile, mode, context, prompt_tokens, output_tokens)
        else {
            return Err(USAGE.into());
        };
        if context == 0 || prompt_tokens == 0 || output_tokens < 8 || warmups < 3 || pairs == 0 {
            return Err("context and prompt tokens must be positive; output tokens >=8; warmups >=3; pairs >=1".into());
        }
        Ok(Self {
            model,
            profile,
            mode,
            context,
            prompt_tokens,
            output_tokens,
            warmups,
            pairs,
        })
    }

    pub fn prompt(&self, model: &Model) -> Result<String, Box<dyn Error>> {
        const DIRECTIVE: &str = "Write the numbers from 1 to 200, each on a separate line with one short word after the number. Do not stop early. Begin with 1:";
        const FILLER: &str = "The list is a simple counting exercise with short words. ";
        let mut prefix = String::new();
        let mut prompt = DIRECTIVE.to_owned();
        if model.tokenizer().encode(&prompt)?.len() > self.prompt_tokens {
            return Err("prompt-token target is shorter than the fixed counting prompt".into());
        }
        while model.tokenizer().encode(&prompt)?.len() < self.prompt_tokens {
            prefix.push_str(FILLER);
            prompt = format!("{prefix}\n{DIRECTIVE}");
            if prefix.len() > self.context * 32 {
                return Err("prompt-token target cannot fit context".into());
            }
        }
        let actual = model.tokenizer().encode(&prompt)?.len();
        if actual + self.output_tokens + 16 > self.context {
            return Err(format!(
                "actual prompt {actual} plus output budget and framing exceeds context {}",
                self.context
            )
            .into());
        }
        Ok(prompt)
    }
}
