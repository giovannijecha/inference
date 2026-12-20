//! The architecture registry is closed over verified device bindings.
use super::{inkling, lfm3, nanbeige, qwen4};
#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{DeviceMemory, PrefixCacheStats, Result, cpu::Cpu};

// Register the exact weight/workspace pairing in one place. A workspace can
// only be returned to its original typed network.
macro_rules! bind {
    ($( $(#[$attr:meta])* $variant:ident => $network:ty, $workspace:ty; )+) => {
        pub(crate) enum Network {
            $($(#[$attr])* $variant(Box<$network>),)+
        }
        pub(crate) enum Forward<'a> {
            $($(#[$attr])* $variant(&'a $network, Option<Box<$workspace>>),)+
        }
        impl Network {
            pub(crate) fn context_limit(&self) -> usize {
                match self { $($(#[$attr])* Self::$variant(net) => net.context_limit(),)+ }
            }
            pub(crate) fn start(&self, context: usize) -> Result<Forward<'_>> {
                Ok(match self {
                    $($(#[$attr])* Self::$variant(net) =>
                        Forward::$variant(net, Some(net.workspace(context)?)),)+
                })
            }
        }
        impl Forward<'_> {
            pub(crate) fn execute(&mut self, request: crate::runtime::execution::Request<'_>) -> Result<Option<u32>> {
                match self {
                    $($(#[$attr])* Self::$variant(net, work) =>
                        net.execute(request, work.as_deref_mut().expect("live workspace")),)+
                }
            }

            pub(crate) fn tile_capacity(&self) -> usize {
                match self {
                    $($(#[$attr])* Self::$variant(_, work) =>
                        work.as_deref().expect("live workspace").tile_capacity(),)+
                }
            }
        }
    };
}

bind! {
    Cpu => lfm3::Network<Cpu>, lfm3::Workspace<Cpu>;
    Qwen4Cpu => qwen4::Network<Cpu>, qwen4::Workspace<Cpu>;
    NanbeigeCpu => nanbeige::Network<Cpu>, nanbeige::CpuWorkspace;
    InklingCpu => inkling::Network<Cpu>, inkling::CpuWorkspace;
    #[cfg(feature = "cuda")]
    Cuda => lfm3::Network<Cuda>, lfm3::Workspace<Cuda>;
    #[cfg(feature = "cuda")]
    Qwen4Cuda => qwen4::Network<Cuda>, qwen4::Workspace<Cuda>;
    #[cfg(feature = "cuda")]
    NanbeigeCuda => nanbeige::Network<Cuda>, nanbeige::CudaWorkspace;
    #[cfg(feature = "cuda")]
    InklingCuda => inkling::Network<Cuda>, inkling::CudaWorkspace;
}

impl Forward<'_> {
    pub(crate) fn recycle(&mut self) {
        match self {
            Self::Cpu(net, work) => {
                if let Some(work) = work.take() {
                    net.recycle(work);
                }
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(net, work) => {
                if let Some(work) = work.take() {
                    net.recycle(work);
                }
            }
            _ => {}
        }
    }
}

impl Network {
    pub(crate) fn device_memory(&self) -> Result<Option<DeviceMemory>> {
        match self {
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => net.device().memory().map(Some),
            #[cfg(feature = "cuda")]
            Network::Qwen4Cuda(net) => net.device().memory().map(Some),
            #[cfg(feature = "cuda")]
            Network::NanbeigeCuda(net) => net.device().memory().map(Some),
            #[cfg(feature = "cuda")]
            Network::InklingCuda(net) => net.device().memory().map(Some),
            _ => Ok(None),
        }
    }

    /// Live Radix prefix-cache and KV-block pool statistics.
    pub(crate) fn prefix_cache_stats(&self) -> PrefixCacheStats {
        match self {
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => net.prefix_cache_stats(),
            #[cfg(feature = "cuda")]
            Network::NanbeigeCuda(net) => net.prefix_cache_stats(),
            #[cfg(feature = "cuda")]
            Network::InklingCuda(net) => net.prefix_cache_stats(),
            _ => PrefixCacheStats::default(),
        }
    }

    pub(crate) fn max_decode_batch(&self) -> usize {
        match self {
            Network::Cpu(net) if net.cpu_cohort_supported() => 2,
            Network::Cpu(_)
            | Network::Qwen4Cpu(_)
            | Network::NanbeigeCpu(_)
            | Network::InklingCpu(_) => 1,
            #[cfg(feature = "cuda")]
            Network::Cuda(_) => 8,
            #[cfg(feature = "cuda")]
            Network::NanbeigeCuda(_) => 16,
            #[cfg(feature = "cuda")]
            Network::InklingCuda(net) => net.options.max_batch.unwrap_or(16),
            #[cfg(feature = "cuda")]
            Network::Qwen4Cuda(_) => 1,
        }
    }

    pub(crate) fn supports_batched_prefill(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self, Network::NanbeigeCuda(_))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

#[cfg(feature = "cuda")]
impl Forward<'_> {
    pub(crate) fn disk_checkpoint(
        &self,
        pos: usize,
    ) -> Result<Option<crate::runtime::kv::disk_cache_format::CheckpointRecord>> {
        use crate::runtime::kv::disk_cache_format::CheckpointRecord;
        match self {
            Self::Qwen4Cuda(net, work) => {
                net.capture_disk_checkpoint(work.as_deref().expect("live"), pos)
            }
            Self::Cuda(net, work) => {
                net.capture_disk_checkpoint(work.as_deref().expect("live"), pos)
            }
            Self::NanbeigeCuda(_, _) => Ok(Some(CheckpointRecord {
                token_pos: pos as u32,
                payload: Vec::new(),
            })),
            Self::InklingCuda(net, work) => Ok(Some(CheckpointRecord {
                token_pos: pos as u32,
                payload: net.snapshot_disk_checkpoint(work.as_deref().expect("live"))?,
            })),
            _ => Ok(None),
        }
    }
}

#[cfg(feature = "cuda")]
impl Forward<'_> {
    pub(crate) fn with_disk_state<T: Default>(
        &mut self,
        run: impl FnOnce(&mut dyn crate::runtime::kv::disk_prefix::DiskPrefixState) -> Result<T>,
    ) -> Result<T> {
        use crate::ops::Ops;
        macro_rules! visit {
            ($($variant:ident),+) => {
                match self {
                    $(Self::$variant(net,work)=>{
                        let _guard=net.device().enter()?;
                        run(&mut net.disk_state(work.as_deref_mut().expect("live workspace")))
                    })+
                    _=>Ok(T::default()),
                }
            };
        }
        visit!(Cuda, NanbeigeCuda, InklingCuda, Qwen4Cuda)
    }
}

#[cfg(feature = "cuda")]
impl Forward<'_> {
    pub(crate) fn restore_prefix(&mut self, tokens: &[u32]) -> Result<usize> {
        let matched = match self {
            Forward::Cuda(net, work) => {
                net.restore_prefix(tokens, work.as_deref_mut().expect("live workspace"))?
            }
            Forward::NanbeigeCuda(net, work) => {
                net.restore_prefix(tokens, work.as_deref_mut().expect("live workspace"))?
            }
            Forward::InklingCuda(net, work) => {
                net.try_match_radix_prefix(work.as_deref_mut().expect("live workspace"), tokens)?
            }
            _ => 0,
        };

        Ok(matched)
    }
    pub(crate) fn publish_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        match self {
            Forward::Cuda(net, work) => {
                net.save_prefix(tokens, work.as_deref().expect("live workspace"))?;
            }
            Forward::NanbeigeCuda(net, work) => {
                net.save_prefix(tokens, work.as_deref_mut().expect("live workspace"))?;
            }
            Forward::InklingCuda(net, work) => {
                net.publish_radix_prefix(work.as_deref_mut().expect("live workspace"))?;
            }
            _ => {}
        }

        Ok(())
    }
}
