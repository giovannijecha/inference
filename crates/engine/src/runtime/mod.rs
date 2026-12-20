//! Local model loading and checked, incremental execution sessions.

mod batch;
mod conversation;
pub use conversation::{Conversation, TurnPhase};
mod disk_prefix;
pub(crate) mod execution;
pub mod file_hash;
#[cfg(all(test, target_os = "linux"))]
mod file_hash_linux_tests;
#[cfg(test)]
mod file_hash_tests;
pub mod generation;
pub mod kv;
mod load;
mod memory;
pub(crate) mod page_cache;
pub(crate) mod placement;
pub(crate) mod prefill_batch;
pub mod sampling;
mod session;
pub(crate) mod speculative;
pub(crate) mod stream;
mod turn;
pub(crate) mod workspace;
pub use batch::{DecodeMode, DecodeStep};
pub use kv::{DiskCacheStats, KvPrecision, PagedKvPool, PrefixCacheStats};
pub use load::LoadOptions;
pub use memory::WorkspaceMemory;
pub use session::Session;
pub use speculative::SpeculationMode;
pub use turn::{BatchLane, ConstrainedTurn};

use crate::{
    ComputeProfile, DeviceMemory, Error, Result, Tokenizer,
    arch::{Forward, Network},
    prompt::template::ChatTemplate,
};

/// Loaded immutable weights, tokenizer and a verified optional chat profile.
/// Each session owns its sequence state and shares the loaded model.
pub struct Model {
    network: Network,
    tokenizer: Tokenizer,
    chat_template: Option<ChatTemplate>,
    default_id: &'static str,
    placement: String,
    profile: ComputeProfile,
    model_fingerprint: [u8; 32],
    disk_cache: Option<kv::disk_cache::DiskPrefixCache>,
    speculation: SpeculationMode,
    logits_pool: std::sync::Mutex<Vec<Vec<f32>>>,
}

impl Model {
    /// Default identifier advertised by the local API for this checkpoint profile.
    pub fn default_id(&self) -> &'static str {
        self.default_id
    }

    /// Selected execution devices and layer split.
    pub fn placement(&self) -> &str {
        &self.placement
    }

    /// Active numerical compute profile (`balanced` by default on supported backends).
    pub fn profile(&self) -> ComputeProfile {
        self.profile
    }

    /// The byte-BPE tokenizer associated with the loaded weights.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Largest verified session for this checkpoint, subject to the KV budget.
    pub fn context_limit(&self) -> usize {
        self.network.context_limit()
    }

    /// Whether the checkpoint has a recognized text-only chat template.
    pub fn supports_chat(&self) -> bool {
        self.chat_template.is_some()
    }

    pub(crate) fn chat_template(&self) -> Result<&ChatTemplate> {
        self.chat_template
            .as_ref()
            .ok_or_else(|| Error::unsupported("checkpoint has no verified text chat template"))
    }

    /// Native accelerator allocation accounting, when using CUDA.
    pub fn device_memory(&self) -> Result<Option<DeviceMemory>> {
        self.network.device_memory()
    }

    /// Live Radix prefix-cache and KV-block pool statistics.
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.network.prefix_cache_stats()
    }

    /// Live persistent SSD prefix-cache telemetry exposed in `/health`.
    pub fn disk_cache_stats(&self) -> DiskCacheStats {
        self.disk_cache.as_ref().map_or_else(
            DiskCacheStats::default,
            kv::disk_cache::DiskPrefixCache::stats,
        )
    }

    /// Apply a new SSD ceiling to resident entries and in-flight saves.
    pub fn set_disk_cache_limit(&self, bytes: u64) -> crate::Result<()> {
        if let Some(cache) = &self.disk_cache {
            cache.set_limit(bytes)?;
        }
        Ok(())
    }

    pub(crate) fn has_disk_cache(&self) -> bool {
        self.disk_cache.is_some()
    }

    /// Active speculative decoding mode (`auto`, `off`, `ngram`, or `mtp`).
    pub fn speculation_mode(&self) -> SpeculationMode {
        self.speculation
    }

    /// Starts an empty, independent session with a fixed token capacity.
    pub fn session(&self, context: usize) -> Result<Session<'_>> {
        let forward = self.network.start(context)?;
        let vocab = self.tokenizer.vocab_size();
        let logits = self
            .logits_pool
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .filter(|buf| buf.len() == vocab)
            .unwrap_or_else(|| vec![0.0; vocab]);
        Ok(Session {
            model: self,
            disk_cache: self.disk_cache.as_ref(),
            model_fingerprint: self.model_fingerprint,
            profile: self.profile,
            disk_checkpoints: Vec::new(),
            speculator: speculative::adaptive::AdaptiveSpeculator::new(self.speculation),
            spec_pending: std::collections::VecDeque::new(),
            spec_remaining: usize::MAX,
            forward,
            position: 0,
            context,
            failed: false,
            logits,
        })
    }
}

use execution::Output;
impl Drop for Session<'_> {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.model.logits_pool.lock()
            && pool.len() < 8
        {
            pool.push(std::mem::take(&mut self.logits));
        }
        if self.failed {
            return;
        }
        self.forward.recycle();
    }
}

impl Tokenizer {
    /// Reads a supported tokenizer from either a GGUF file or a HuggingFace
    /// checkpoint directory.
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            Self::from_hf_dir(path)
        } else {
            Self::from_gguf(path)
        }
    }

    /// Reads a supported tokenizer and checks GGUF framing without loading
    /// weight payloads. Raw text does not recognize control tokens.
    pub fn from_gguf(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let mut gguf = match crate::format::loader::Checkpoint::open(path.as_ref())? {
            crate::format::loader::Checkpoint::Gguf(gguf) => gguf,
            crate::format::loader::Checkpoint::Safetensors { dir, .. } => {
                return Self::from_hf_dir(&dir);
            }
        };
        let architecture = crate::arch::load::check_architecture(&gguf)?;
        crate::tokenizer::read_tokenizer(&mut gguf, architecture)
    }
}
