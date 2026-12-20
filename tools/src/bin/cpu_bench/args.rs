//! Fixed-workload comparison settings.

use inference_engine::{CpuConfig, CpuKernel, CudaCompute, Device};
use std::{ffi::OsString, io, path::PathBuf};

pub(super) const USAGE: &str = "Usage: cpu_bench <model.gguf> [--device cpu|cuda|cuda:N] [--cuda-compute f32|balanced] [--cpu N|all] [--context N]\n  [--workload short|sliding | --prompts N,N --new-tokens N] [--repeat N]\n  [--cuda-warmups N] [--cuda-idle-ms N] [--kernel scalar|avx2-packed|avx-vnni]\n  [--threads N] [--affinity A,B,...] [--reference /path/to/llama-server]\nDefaults: CPU 0, context 512, short (32,128 + 8), 3 repetitions, scalar kernel.\nSliding: 256,384 + 64 at context 512. CUDA requires the cuda feature.\nEach engine runs one 5+2-token warmup; CUDA also warms each full shape N times (default 1, range 1..=32).\n--cuda-idle-ms adds the same untimed idle interval before each engine load and each shape warmup (default 0, max 60000).\n--cpu all leaves host process affinity unchanged for both engines. Multicore implies --cpu all.";

pub(super) struct Args {
    pub model: PathBuf,
    pub cpu: Option<usize>,
    pub context: usize,
    pub prompts: Vec<usize>,
    pub new_tokens: usize,
    pub repeat: usize,
    pub cuda_warmups: usize,
    pub cuda_idle_ms: usize,
    pub kernel: CpuKernel,
    pub threads: Option<usize>,
    pub affinity: Option<Vec<usize>>,
    pub cuda: Option<u32>,
    pub compute: CudaCompute,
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
            cpu: Some(0),
            context: 512,
            prompts: vec![32, 128],
            new_tokens: 8,
            repeat: 3,
            cuda_warmups: 1,
            cuda_idle_ms: 0,
            kernel: CpuKernel::Scalar,
            threads: None,
            affinity: None,
            cuda: None,
            compute: CudaCompute::default(),
            reference: None,
        };
        let mut explicit_kernel = false;
        let mut explicit_cpu = false;
        let mut explicit_compute = false;
        let mut explicit_warmups = false;
        let mut explicit_idle = false;
        let mut explicit_prompts = false;
        let mut explicit_new = false;
        let mut workload = None;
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
                Some("--device") => {
                    parsed.cuda = match value {
                        "cpu" => None,
                        "cuda" => Some(0),
                        _ => Some(
                            value
                                .strip_prefix("cuda:")
                                .and_then(|index| index.parse::<u32>().ok())
                                .ok_or_else(|| invalid("device must be cpu, cuda, or cuda:N"))?,
                        ),
                    }
                }
                Some("--cpu") => {
                    explicit_cpu = true;
                    parsed.cpu = if value == "all" {
                        None
                    } else {
                        Some(parse(value)?)
                    }
                }
                Some("--cuda-compute") => {
                    if explicit_compute {
                        return Err(invalid("duplicate CUDA compute option"));
                    }
                    explicit_compute = true;
                    parsed.compute = value.parse().map_err(invalid)?;
                }
                Some("--context") => parsed.context = parse(value)?,
                Some("--prompts") => {
                    explicit_prompts = true;
                    parsed.prompts = value.split(',').map(parse).collect::<io::Result<_>>()?
                }
                Some("--new-tokens") => {
                    explicit_new = true;
                    parsed.new_tokens = parse(value)?
                }
                Some("--repeat") => parsed.repeat = parse(value)?,
                Some("--cuda-warmups") => {
                    if explicit_warmups {
                        return Err(invalid("duplicate CUDA warmup option"));
                    }
                    explicit_warmups = true;
                    parsed.cuda_warmups = parse(value)?;
                }
                Some("--cuda-idle-ms") => {
                    if explicit_idle {
                        return Err(invalid("duplicate CUDA idle option"));
                    }
                    explicit_idle = true;
                    parsed.cuda_idle_ms = parse(value)?;
                }
                Some("--kernel") => {
                    explicit_kernel = true;
                    parsed.kernel = value.parse().map_err(invalid)?
                }
                Some("--threads") => parsed.threads = Some(parse(value)?),
                Some("--affinity") => {
                    parsed.affinity = Some(value.split(',').map(parse).collect::<io::Result<_>>()?)
                }
                Some("--workload") => workload = Some(value.to_owned()),
                _ => return Err(invalid("unknown cpu_bench option")),
            }
        }
        if parsed.cuda.is_some() && explicit_kernel {
            return Err(invalid("--kernel applies only to CPU placement"));
        }
        if parsed.cuda.is_some() && (parsed.threads.is_some() || parsed.affinity.is_some()) {
            return Err(invalid("CPU threads and affinity require CPU placement"));
        }
        if parsed.affinity.is_some() && parsed.threads.is_none() {
            return Err(invalid("--affinity requires --threads"));
        }
        if parsed.threads == Some(0) {
            return Err(invalid("CPU threads must be positive"));
        }
        if parsed.threads.is_some_and(|count| count > 1) {
            if !matches!(parsed.kernel, CpuKernel::Avx2Packed | CpuKernel::AvxVnni) {
                return Err(invalid(
                    "multicore CPU requires --kernel avx2-packed or --kernel avx-vnni",
                ));
            }
            if explicit_cpu && parsed.cpu.is_some() {
                return Err(invalid("multicore CPU requires --cpu all"));
            }
            parsed.cpu = None;
        }
        if parsed.cuda.is_none() && explicit_compute {
            return Err(invalid("--cuda-compute applies only to CUDA placement"));
        }
        if (parsed.cuda.is_none() && explicit_warmups) || !(1..=32).contains(&parsed.cuda_warmups) {
            return Err(invalid(
                "--cuda-warmups requires CUDA placement and 1..=32 warmups",
            ));
        }
        if (parsed.cuda.is_none() && explicit_idle) || parsed.cuda_idle_ms > 60_000 {
            return Err(invalid(
                "--cuda-idle-ms requires CUDA placement and 0..=60000 ms",
            ));
        }
        if let Some(workload) = workload {
            if explicit_prompts || explicit_new {
                return Err(invalid(
                    "--workload cannot be combined with prompt overrides",
                ));
            }
            match workload.as_str() {
                "short" => (),
                "sliding" => {
                    parsed.prompts = vec![256, 384];
                    parsed.new_tokens = 64;
                }
                _ => return Err(invalid("workload must be short or sliding")),
            }
        }
        if !(2..=128).contains(&parsed.new_tokens)
            || !(1..=12).contains(&parsed.repeat)
            || parsed.context < 3
            || !(1..=8).contains(&parsed.prompts.len())
            || parsed
                .prompts
                .iter()
                .any(|&count| count < 8 || count.saturating_add(parsed.new_tokens) > parsed.context)
        {
            return Err(invalid(
                "need 1..=12 repetitions, 2..=128 new tokens and 1..=8 prompt lengths >= 8 that fit the context; the model limit is checked on load",
            ));
        }
        Ok(Some(parsed))
    }

    pub(super) fn device(&self) -> Device {
        self.cuda
            .map_or(Device::Cpu(self.kernel), |ordinal| Device::Cuda {
                ordinal,
                compute: self.compute,
            })
    }

    pub(super) fn cpu_config(&self) -> Option<CpuConfig> {
        self.threads.map(|threads| CpuConfig {
            kernel: self.kernel,
            threads,
            affinity: self.affinity.clone(),
        })
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multicore_keeps_legacy_cpu_pin_separate() {
        let parse = |values: &[&str]| Args::parse(values.iter().map(OsString::from));
        let args = parse(&[
            "x.gguf",
            "--kernel",
            "avx2-packed",
            "--threads",
            "4",
            "--affinity",
            "2,4,6,8",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(args.cpu, None);
        assert_eq!(args.cpu_config().unwrap().affinity, Some(vec![2, 4, 6, 8]));
        assert!(parse(&["x.gguf", "--threads", "4", "--cpu", "0"]).is_err());
        assert!(parse(&["x.gguf", "--affinity", "0,1"]).is_err());
        assert!(parse(&["x.gguf", "--device", "cuda", "--threads", "2"]).is_err());
    }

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

    #[test]
    fn accepts_populated_long_context_workload() {
        let args = Args::parse(
            [
                "x.gguf",
                "--context",
                "4096",
                "--prompts",
                "1024,4032",
                "--new-tokens",
                "64",
            ]
            .into_iter()
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.context, 4096);
        assert_eq!(args.prompts, [1024, 4032]);
    }

    #[test]
    fn selects_fixed_sliding_workloads_and_rejects_ambiguous_cuda_options() {
        let parse = |values: &[&str]| {
            Args::parse(values.iter().map(OsString::from))
                .unwrap()
                .unwrap()
        };
        let selected = parse(&["x.gguf", "--device", "cuda", "--workload", "sliding"]);
        assert_eq!(selected.device(), Device::cuda(0));
        assert_eq!(selected.prompts, [256, 384]);
        assert_eq!(selected.new_tokens, 64);
        assert_eq!(selected.cuda_warmups, 1);
        assert_eq!(selected.cuda_idle_ms, 0);
        let warmed = parse(&["x.gguf", "--device", "cuda", "--cuda-warmups", "8"]);
        assert_eq!(warmed.cuda_warmups, 8);
        let cooled = parse(&["x.gguf", "--device", "cuda", "--cuda-idle-ms", "20000"]);
        assert_eq!(cooled.cuda_idle_ms, 20_000);
        for invalid_args in [
            &["x.gguf", "--cuda-warmups", "8"][..],
            &["x.gguf", "--device", "cuda", "--cuda-warmups", "0"][..],
            &["x.gguf", "--device", "cuda", "--cuda-warmups", "33"][..],
            &["x.gguf", "--cuda-idle-ms", "20000"][..],
            &["x.gguf", "--device", "cuda", "--cuda-idle-ms", "60001"][..],
        ] {
            assert!(Args::parse(invalid_args.iter().map(OsString::from)).is_err());
        }
        assert!(
            Args::parse(
                ["x.gguf", "--device", "cuda", "--kernel", "scalar"]
                    .into_iter()
                    .map(OsString::from)
            )
            .is_err()
        );
    }
}
