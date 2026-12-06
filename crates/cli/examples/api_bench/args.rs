use std::{error::Error, path::PathBuf};

use inference_core::{CpuKernel, CudaCompute, Device, Model, Tokenizer};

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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arrival {
    Staggered,
    Simultaneous,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OracleMode {
    Paired,
    Once,
}

impl OracleMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Paired => "paired",
            Self::Once => "once",
        }
    }
}

impl Arrival {
    pub fn name(self) -> &'static str {
        match self {
            Self::Staggered => "staggered",
            Self::Simultaneous => "simultaneous",
        }
    }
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
    pub concurrent: bool,
    pub binary: Option<PathBuf>,
    pub bursts: usize,
    pub warmup_bursts: usize,
    pub parallel: usize,
    pub serve_options: Vec<(String, String)>,
    pub arrival: Arrival,
    pub oracle: OracleMode,
}

const USAGE: &str = "Usage: api_bench MODEL.gguf --profile avx2-packed|cuda-f32|cuda-q16 --mode responses|session|cached --context N --prompt-tokens N --output-tokens N [--warmups N>=3] [--pairs N]\nConcurrent: api_bench MODEL.gguf --concurrent --binary PATH --profile avx2-packed|cuda-f32|cuda-q16 --mode responses|session|cached --context 512|4096 [--parallel 2|4|8] [--bursts N] [--warmup-bursts N] [--arrival staggered|simultaneous] [--oracle paired|once] [--serve-option --name=value]";

impl Args {
    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let args: Vec<_> = args.collect();
        if args.is_empty() {
            return Err(USAGE.into());
        }
        let model = PathBuf::from(&args[0]);
        let concurrent = args[1..].iter().any(|arg| arg == "--concurrent");
        let options: Vec<_> = args[1..]
            .iter()
            .filter(|arg| *arg != "--concurrent")
            .collect();
        if options.len() % 2 != 0 {
            return Err(USAGE.into());
        }
        let mut profile = None;
        let mut mode = None;
        let mut context = None;
        let mut prompt_tokens = None;
        let mut output_tokens = None;
        let mut warmups = 3;
        let mut pairs = 9;
        let mut binary = None;
        let mut bursts = 50;
        let mut warmup_bursts = 1;
        let mut parallel = 4;
        let mut serve_options = Vec::new();
        let mut arrival = Arrival::Staggered;
        let mut oracle = OracleMode::Paired;
        for pair in options.chunks_exact(2) {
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
                "--binary" if concurrent && binary.is_none() => {
                    binary = Some(PathBuf::from(pair[1]))
                }
                "--bursts" if concurrent => bursts = pair[1].parse()?,
                "--warmup-bursts" if concurrent => warmup_bursts = pair[1].parse()?,
                "--parallel" if concurrent => parallel = pair[1].parse()?,
                "--arrival" if concurrent => {
                    arrival = match pair[1].as_str() {
                        "staggered" => Arrival::Staggered,
                        "simultaneous" => Arrival::Simultaneous,
                        _ => return Err("arrival must be staggered or simultaneous".into()),
                    }
                }
                "--oracle" if concurrent => {
                    oracle = match pair[1].as_str() {
                        "paired" => OracleMode::Paired,
                        "once" => OracleMode::Once,
                        _ => return Err("oracle must be paired or once".into()),
                    }
                }
                "--serve-option" if concurrent => {
                    let (key, value) = pair[1]
                        .split_once('=')
                        .ok_or("--serve-option requires --name=value")?;
                    if !key.starts_with("--")
                        || [
                            "--port",
                            "--model-id",
                            "--context",
                            "--max-new-tokens",
                            "--device",
                            "--kernel",
                            "--cuda-compute",
                        ]
                        .contains(&key)
                        || value.is_empty()
                    {
                        return Err("invalid or reserved --serve-option".into());
                    }
                    serve_options.push((key.to_owned(), value.to_owned()));
                }
                _ => return Err(USAGE.into()),
            }
        }
        let (Some(profile), Some(mode), Some(context)) = (profile, mode, context) else {
            return Err(USAGE.into());
        };
        if concurrent && (prompt_tokens.is_some() || output_tokens.is_some()) {
            return Err("concurrent mode uses fixed long/short prompt and output budgets".into());
        }
        let prompt_tokens = prompt_tokens.unwrap_or(if concurrent { 64 } else { 0 });
        let output_tokens = output_tokens.unwrap_or(if concurrent { 8 } else { 0 });
        if context == 0 || prompt_tokens == 0 || output_tokens < 8 || warmups < 3 || pairs == 0 {
            return Err("context and prompt tokens must be positive; output tokens >=8; warmups >=3; pairs >=1".into());
        }
        if concurrent && (binary.is_none() || bursts == 0 || ![2, 4, 8].contains(&parallel)) {
            return Err(
                "concurrent mode requires --binary PATH, --bursts >=1 and --parallel 2|4|8".into(),
            );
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
            concurrent,
            binary,
            bursts,
            warmup_bursts,
            parallel,
            serve_options,
            arrival,
            oracle,
        })
    }

    pub fn prompt(&self, model: &Model) -> Result<String, Box<dyn Error>> {
        self.prompt_for(model.tokenizer(), self.prompt_tokens, self.output_tokens)
    }

    pub fn prompt_for(
        &self,
        tokenizer: &Tokenizer,
        target: usize,
        budget: usize,
    ) -> Result<String, Box<dyn Error>> {
        const DIRECTIVE: &str = "Write the numbers from 1 to 200, each on a separate line with one short word after the number. Do not stop early. Begin with 1:";
        const FILLER: &str = "The list is a simple counting exercise with short words. ";
        let mut prefix = String::new();
        let mut prompt = DIRECTIVE.to_owned();
        if tokenizer.encode(&prompt)?.len() > target {
            return Err("prompt-token target is shorter than the fixed counting prompt".into());
        }
        while tokenizer.encode(&prompt)?.len() < target {
            prefix.push_str(FILLER);
            prompt = format!("{prefix}\n{DIRECTIVE}");
            if prefix.len() > self.context * 32 {
                return Err("prompt-token target cannot fit context".into());
            }
        }
        let actual = tokenizer.encode(&prompt)?.len();
        if actual + budget + 16 > self.context {
            return Err(format!(
                "actual prompt {actual} plus output budget and framing exceeds context {}",
                self.context
            )
            .into());
        }
        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(options: &[&str]) -> Result<Args, Box<dyn Error>> {
        Args::parse(options.iter().map(|value| (*value).to_owned()))
    }

    #[test]
    fn keeps_sequential_arguments() {
        let args = parse(&[
            "model.gguf",
            "--profile",
            "avx2-packed",
            "--mode",
            "responses",
            "--context",
            "512",
            "--prompt-tokens",
            "64",
            "--output-tokens",
            "8",
        ])
        .unwrap();
        assert!(!args.concurrent);
        assert_eq!(args.warmups, 3);
        assert_eq!(args.pairs, 9);
    }

    #[test]
    fn concurrent_options_are_separate_cli_arguments() {
        let args = parse(&[
            "model.gguf",
            "--concurrent",
            "--binary",
            "inference.exe",
            "--profile",
            "cuda-q16",
            "--mode",
            "cached",
            "--context",
            "4096",
            "--parallel",
            "8",
            "--serve-option",
            "--threads=16",
        ])
        .unwrap();
        assert!(args.concurrent);
        assert_eq!(args.parallel, 8);
        assert_eq!(args.arrival.name(), "staggered");
        assert_eq!(args.serve_options, [("--threads".into(), "16".into())]);
        assert!(
            parse(&[
                "model.gguf",
                "--concurrent",
                "--binary",
                "inference.exe",
                "--profile",
                "cuda-q16",
                "--mode",
                "cached",
                "--context",
                "4096",
                "--serve-option",
                "--device=cpu"
            ])
            .is_err()
        );
        let simultaneous = parse(&[
            "model.gguf",
            "--concurrent",
            "--binary",
            "inference.exe",
            "--profile",
            "cuda-q16",
            "--mode",
            "responses",
            "--context",
            "4096",
            "--arrival",
            "simultaneous",
            "--oracle",
            "once",
        ])
        .unwrap();
        assert_eq!(simultaneous.arrival.name(), "simultaneous");
        assert_eq!(simultaneous.oracle.name(), "once");
    }
}
