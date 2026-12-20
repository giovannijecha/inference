//! Checked checkpoint selection and weight binding. No runtime policy here.
use super::{Network, inkling, lfm3, nanbeige, qwen4};
#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::json;
use crate::{
    ComputeProfile, CpuKernel, CudaCompute, Device, Error, LoadOptions, Result, Tokenizer,
    cpu::Cpu,
    format::{gguf::Gguf, loader::Checkpoint, safetensors::SafeTensors},
    prompt::template::ChatTemplate,
};
use std::{fs, path::Path};

pub(crate) struct Loaded {
    pub network: Network,
    pub tokenizer: Tokenizer,
    pub chat_template: Option<ChatTemplate>,
    pub default_id: &'static str,
    pub placement: String,
    pub profile: ComputeProfile,
    pub speculation: crate::SpeculationMode,
}

pub(crate) fn check_architecture(gguf: &Gguf) -> Result<&'static str> {
    if gguf.contains_key("general.type") && gguf.text("general.type")? != "model" {
        return Err(Error::unsupported(
            "expected a GGUF model, not an adapter or vocabulary",
        ));
    }
    match gguf.text("general.architecture")? {
        "lfm3" => Ok("lfm3"),
        "qwen4exp" => Ok("qwen4exp"),
        "nanbeige" => Ok("nanbeige"),
        "inkling2_loop" => Ok("inkling2_loop"),
        name => Err(Error::unsupported(format!("architecture {name:?}"))),
    }
}

fn compute_profile(device: Device) -> ComputeProfile {
    match device {
        Device::Cpu(CpuKernel::AvxVnni)
        | Device::Cuda {
            compute: CudaCompute::Balanced,
            ..
        } => ComputeProfile::Balanced,
        Device::Cpu(_) | Device::Cuda { .. } => ComputeProfile::Strict,
    }
}

fn format_placement(device: Device) -> String {
    match device {
        Device::Cpu(kernel) => format!("CPU {kernel:?}"),
        Device::Cuda { ordinal, compute } => {
            format!("CUDA:{ordinal} {}, all layers", compute.name())
        }
    }
}

impl Loaded {
    pub(crate) fn bind(
        checkpoint: Checkpoint,
        device: Device,
        cpu: Option<Cpu>,
        options: LoadOptions,
    ) -> Result<Self> {
        match checkpoint {
            Checkpoint::Gguf(gguf) => Self::load_gguf_model(gguf, device, cpu, options),
            Checkpoint::Safetensors { dir, tensors } => {
                Self::load_safetensors_model(&dir, &tensors, device, cpu, options)
            }
        }
    }

    fn load_safetensors_model(
        dir: &Path,
        tensors: &SafeTensors,
        device: Device,
        cpu: Option<Cpu>,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] options: LoadOptions,
    ) -> Result<Self> {
        let cfg_raw = fs::read(dir.join("config.json"))?;
        let cfg_text = std::str::from_utf8(&cfg_raw)
            .map_err(|_| Error::invalid("config.json is not valid UTF-8"))?;
        let cfg_doc = json::parse(cfg_text)
            .map_err(|e| Error::invalid(format!("invalid config.json: {e}")))?;
        let tokenizer = Tokenizer::from_hf_dir(dir)?;
        let vocab = tokenizer.vocab_size();
        let placement = format_placement(device);
        let profile = compute_profile(device);
        let chat_template =
            ChatTemplate::recognize_for(super::profiles::Framing::TextThinking, &tokenizer, None);
        let speculation = options.speculation.unwrap_or_default();
        let (network, default_id) = match device {
            Device::Cpu(kernel) => {
                let net = nanbeige::Network::load_safetensors(
                    tensors,
                    &cfg_doc,
                    vocab,
                    cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                )?
                .with_load_options(options);
                (Network::NanbeigeCpu(Box::new(net)), "nanbeige4.3-3b")
            }
            #[cfg(feature = "cuda")]
            Device::Cuda { ordinal, compute } => {
                if !matches!(compute, CudaCompute::F32 | CudaCompute::Balanced) {
                    return Err(Error::unsupported(
                        "nanbeige Safetensors CUDA requires f32 or balanced compute",
                    ));
                }
                let net = nanbeige::Network::load_safetensors(
                    tensors,
                    &cfg_doc,
                    vocab,
                    Cuda::open(ordinal, compute)?,
                )?
                .configure_load_options(options)?;
                (Network::NanbeigeCuda(Box::new(net)), "nanbeige4.3-3b")
            }
            #[cfg(not(feature = "cuda"))]
            Device::Cuda { .. } => {
                return Err(Error::unsupported("this build has no CUDA feature"));
            }
        };
        Ok(Self {
            network,
            tokenizer,
            chat_template,
            default_id,
            placement,
            profile,
            speculation,
        })
    }

    fn load_gguf_model(
        mut gguf: Gguf,
        device: Device,
        cpu: Option<Cpu>,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] options: LoadOptions,
    ) -> Result<Self> {
        let architecture = check_architecture(&gguf)?;
        let raw_tokenizer = crate::tokenizer::extract_gguf_tokenizer(&mut gguf, architecture)?;
        let chat_template_raw = gguf.text("tokenizer.chat_template").ok().map(str::to_owned);
        let vocab = raw_tokenizer.vocab_size();
        let default_id = match architecture {
            "qwen4exp" => "qwen4-35b-a3b",
            "nanbeige" => "nanbeige4.3-3b",
            "inkling2_loop" => "inkling-2-mini",
            "lfm3" => "lfm3-1.7b-q8_0",
            _ => return Err(Error::unsupported("unregistered architecture")),
        };
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut placement = format_placement(device);
        let profile = compute_profile(device);
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut speculation = options.speculation.unwrap_or_default();
        // Build the tokenizer hash tables concurrently with device init and weight loading.
        let tok_thread = std::thread::spawn(move || raw_tokenizer.build());
        let network_res = (|| -> Result<Network> {
            let network = match (architecture, device) {
                ("lfm3", Device::Cpu(kernel)) => Network::Cpu(Box::new(lfm3::Network::load(
                    gguf,
                    vocab,
                    cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                )?)),
                ("qwen4exp", Device::Cpu(kernel)) => {
                    Network::Qwen4Cpu(Box::new(qwen4::Network::load_cpu(
                        gguf,
                        vocab,
                        cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                    )?))
                }
                ("nanbeige", Device::Cpu(kernel)) => Network::NanbeigeCpu(Box::new(
                    nanbeige::Network::load_gguf(
                        gguf,
                        vocab,
                        cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                    )?
                    .with_load_options(options),
                )),
                ("inkling2_loop", Device::Cpu(kernel)) => {
                    Network::InklingCpu(Box::new(inkling::Network::load_cpu(
                        gguf,
                        vocab,
                        cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                    )?))
                }
                #[cfg(feature = "cuda")]
                ("qwen4exp", Device::Cuda { ordinal, compute }) => {
                    if !matches!(compute, CudaCompute::F32 | CudaCompute::Balanced) {
                        return Err(Error::unsupported(
                            "qwen4exp CUDA requires f32 or balanced compute",
                        ));
                    }
                    let net = qwen4::Network::load_cuda(
                        gguf,
                        vocab,
                        Cuda::open(ordinal, compute)?,
                        options,
                    )?;
                    if let Some(detail) = net.placement_summary() {
                        placement = format!("CUDA:{ordinal} {}, {detail}", compute.name());
                    }
                    speculation = net.speculation_mode();
                    Network::Qwen4Cuda(Box::new(net))
                }
                #[cfg(feature = "cuda")]
                ("lfm3", Device::Cuda { ordinal, compute }) => Network::Cuda(Box::new(
                    lfm3::Network::load(gguf, vocab, Cuda::open(ordinal, compute)?)?,
                )),
                #[cfg(feature = "cuda")]
                ("nanbeige", Device::Cuda { ordinal, compute }) => Network::NanbeigeCuda(Box::new(
                    nanbeige::Network::load_gguf(gguf, vocab, Cuda::open(ordinal, compute)?)?
                        .configure_load_options(options)?,
                )),
                #[cfg(feature = "cuda")]
                ("inkling2_loop", Device::Cuda { ordinal, compute }) => {
                    let net = inkling::Network::load_cuda(
                        gguf,
                        vocab,
                        Cuda::open(ordinal, compute)?,
                        options,
                    )?;
                    placement = format!(
                        "CUDA:{ordinal} {}, MoE LRU {} MiB GPU + {} MiB RAM",
                        compute.name(),
                        net.gpu_moe_bytes() >> 20,
                        net.host_moe_bytes() >> 20
                    );
                    Network::InklingCuda(Box::new(net))
                }
                _ => {
                    return Err(Error::unsupported(format!(
                        "{architecture} on selected device"
                    )));
                }
            };
            Ok(network)
        })();
        let tokenizer_res = tok_thread
            .join()
            .map_err(|_| Error::invalid("tokenizer builder thread panicked"))?;
        // Preserve tokenizer validation errors before device errors (matches prior order).
        let tokenizer = tokenizer_res?;
        let network = network_res?;
        let chat_template = ChatTemplate::recognize_for(
            super::profiles::framing(architecture)
                .ok_or_else(|| Error::unsupported("unregistered template profile"))?,
            &tokenizer,
            chat_template_raw.as_deref(),
        );
        Ok(Self {
            network,
            tokenizer,
            chat_template,
            default_id,
            placement,
            profile,
            speculation,
        })
    }
}
