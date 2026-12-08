//! Validate a model and bind its tokenizer, architecture and explicit placement.

use super::{Model, Network};
#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{
    CpuConfig, CpuKernel, Device, Error, Result, Tokenizer, chat_template::ChatTemplate, cpu::Cpu,
    gguf::Gguf, lfm3, mellum,
};
use std::path::Path;

fn check_architecture(gguf: &Gguf) -> Result<&'static str> {
    if gguf.contains_key("general.type") && gguf.text("general.type")? != "model" {
        return Err(Error::unsupported(
            "expected a GGUF model, not an adapter or vocabulary",
        ));
    }
    match gguf.text("general.architecture")? {
        "lfm3" => Ok("lfm3"),
        "mellum" => Ok("mellum"),
        name => Err(Error::unsupported(format!("architecture {name:?}"))),
    }
}

impl Model {
    /// Loads a supported local GGUF v3 checkpoint with the scalar reference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_kernel(path, CpuKernel::Scalar)
    }

    /// Loads a supported checkpoint with an explicit CPU projection kernel.
    pub fn load_with_kernel(path: impl AsRef<Path>, kernel: CpuKernel) -> Result<Self> {
        Self::load_on(path, Device::Cpu(kernel))
    }

    /// Loads a CPU model with an explicit bounded compute team.
    pub fn load_cpu(path: impl AsRef<Path>, config: CpuConfig) -> Result<Self> {
        let cpu = Cpu::configured(config)?;
        Self::load_impl(path, Device::Cpu(cpu.kernel()), Some(cpu), None)
    }

    /// Loads a CPU prefix and a CUDA suffix. The count excludes the output
    /// head, which resides on CUDA. The token embedding resides on the CPU.
    pub fn load_mixed(
        path: impl AsRef<Path>,
        cpu: CpuConfig,
        ordinal: u32,
        gpu_layers: usize,
    ) -> Result<Self> {
        let cpu = Cpu::configured(cpu)?;
        Self::load_impl(path, Device::cuda(ordinal), Some(cpu), Some(gpu_layers))
    }

    /// Loads on the selected device. Placement never falls back implicitly.
    pub fn load_on(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_impl(path, device, None, None)
    }

    fn load_impl(
        path: impl AsRef<Path>,
        device: Device,
        cpu: Option<Cpu>,
        gpu_layers: Option<usize>,
    ) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        if matches!(device, Device::Cuda { .. }) {
            return Err(Error::unsupported("this build has no CUDA feature"));
        }
        let mut gguf = Gguf::open(path.as_ref())?;
        let architecture = check_architecture(&gguf)?;
        if let Device::Cpu(kernel) = device
            && !kernel.is_available()
        {
            return Err(Error::unsupported(format!(
                "CPU kernel {kernel:?} on this CPU"
            )));
        }
        let tokenizer = crate::tokenizer::read_tokenizer(&mut gguf, architecture)?;
        let chat_template = ChatTemplate::recognize_for(
            architecture,
            &tokenizer,
            gguf.text("tokenizer.chat_template").ok(),
        );
        let vocab = tokenizer.vocab_size();
        let default_id = match architecture {
            "mellum" => match gguf.u32("general.file_type")? {
                7 => "mellum2.1-12b-a2.5b-thinking-q8_0",
                18 => "mellum2.1-12b-a2.5b-thinking-q6_k",
                15 => "mellum2.1-12b-a2.5b-thinking-q4_k_m",
                code => {
                    return Err(Error::unsupported(format!(
                        "Mellum target file type {code}"
                    )));
                }
            },
            _ => "lfm3-1.7b-q8_0",
        };
        let placement = match (device, gpu_layers) {
            (Device::Cpu(kernel), _) => format!("CPU {kernel:?}"),
            (Device::Cuda { ordinal, compute }, None) => {
                format!("CUDA:{ordinal} {}, all layers", compute.name())
            }
            (Device::Cuda { ordinal, .. }, Some(layers)) => format!(
                "CPU {:?} prefix, CUDA:{ordinal} F32 final {layers} layers and output",
                cpu.as_ref().map(Cpu::kernel).unwrap_or_default()
            ),
        };
        let network = match (architecture, device, gpu_layers) {
            ("mellum", Device::Cpu(kernel), None) => {
                if !matches!(kernel, CpuKernel::Scalar | CpuKernel::Avx2Packed) {
                    return Err(Error::unsupported("selected Mellum CPU projection profile"));
                }
                Network::MellumCpu(Box::new(mellum::Network::load(
                    gguf,
                    vocab,
                    cpu.unwrap_or_else(|| Cpu::serial(kernel)),
                )?))
            }
            ("lfm3", Device::Cpu(kernel), None) => Network::Cpu(Box::new(lfm3::Network::load(
                gguf,
                vocab,
                cpu.unwrap_or_else(|| Cpu::serial(kernel)),
            )?)),
            #[cfg(feature = "cuda")]
            ("lfm3", Device::Cuda { ordinal, compute }, None) => Network::Cuda(Box::new(
                lfm3::Network::load(gguf, vocab, Cuda::open(ordinal, compute)?)?,
            )),
            #[cfg(feature = "cuda")]
            ("mellum", Device::Cuda { ordinal, compute }, None) => {
                if gguf.u32("general.file_type")? != 15 || compute != crate::CudaCompute::F32 {
                    return Err(Error::unsupported(
                        "resident Mellum CUDA requires Q4_K_M and F32 compute",
                    ));
                }
                Network::MellumCuda(Box::new(mellum::Network::load(
                    gguf,
                    vocab,
                    Cuda::open(ordinal, compute)?,
                )?))
            }
            #[cfg(feature = "cuda")]
            ("mellum", Device::Cuda { ordinal, compute }, Some(layers)) => {
                let cpu = cpu.ok_or_else(|| Error::invalid("missing mixed CPU configuration"))?;
                if !matches!(cpu.kernel(), CpuKernel::Scalar | CpuKernel::Avx2Packed) {
                    return Err(Error::unsupported(
                        "selected mixed Mellum CPU projection profile",
                    ));
                }
                Network::Mixed(Box::new(mellum::Hybrid::load(
                    gguf,
                    vocab,
                    cpu,
                    Cuda::open(ordinal, compute)?,
                    layers,
                )?))
            }
            _ => {
                return Err(Error::unsupported(format!(
                    "{architecture} on selected device"
                )));
            }
        };
        Ok(Self {
            network,
            tokenizer,
            chat_template,
            default_id,
            placement,
            draft: None,
        })
    }
}

impl Tokenizer {
    /// Reads a supported tokenizer and checks GGUF framing without loading
    /// weight payloads. Raw text does not recognize control tokens.
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let mut gguf = Gguf::open(path.as_ref())?;
        let architecture = check_architecture(&gguf)?;
        crate::tokenizer::read_tokenizer(&mut gguf, architecture)
    }
}
