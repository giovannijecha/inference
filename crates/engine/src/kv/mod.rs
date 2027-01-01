//! Block-paged KV cache (`B = 16`), heterogeneous layer pools, and Radix prefix cache.

pub(crate) mod disk_cache;
pub(crate) mod disk_cache_bg;
pub(crate) mod disk_cache_format;
pub(crate) mod disk_cache_io;
#[cfg(test)]
mod disk_cache_tests;
pub(crate) mod disk_prefix;
mod pool;
mod prefix;
pub(crate) mod sha256;
#[cfg(test)]
mod tests;

pub use disk_cache::{
    DEFAULT_DISK_CACHE_MIB, DiskCacheConfig, DiskCacheStats, default_disk_cache_dir,
};
pub use pool::{BlockId, PagedKvPool, PrefixMatch, RecurrentSlotId};
pub use prefix::{PrefixCacheStats, ROOT_HASH, chain_block_hash};

/// Fixed number of logical tokens stored in each physical KV block.
pub const BLOCK_TOKENS: usize = 16;

/// Storage tier for main sparse-attention KV blocks (`comp_k` stays in VRAM).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum SparseKvTier {
    #[default]
    Vram,
    PinnedHost,
    SsdBacked,
}

impl SparseKvTier {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Vram => "Vram",
            Self::PinnedHost => "PinnedHost",
            Self::SsdBacked => "SsdBacked",
        }
    }
}

/// Explicit KV cache storage precision tier (`METHOD.md §4.1`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvPrecision {
    /// Strict F32 KV cache.
    F32,
    /// Certified balanced F16 KV cache (default for `balanced`).
    #[default]
    F16,
    /// Certified fast Q8_0 block-quantized KV cache (high concurrency / long context).
    Q8_0,
    /// Block-quantized Q4_0 KV cache (ultra-long context 131K–524K within 12 GiB VRAM).
    Q4_0,
}

impl KvPrecision {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Bytes stored per token per `(key + value)` row of `kv_width` elements.
    pub const fn bytes_per_token(self, kv_width: usize) -> usize {
        match self {
            Self::F32 => 2 * kv_width * 4,
            Self::F16 => 2 * kv_width * 2,
            // Q8_0: 34 bytes per 32 elements (2-byte f16 scale + 32 i8 values).
            Self::Q8_0 => 2 * kv_width.div_ceil(32) * 34,
            // Q4_0: 18 bytes per 32 elements (2-byte f16 scale + 16 packed nibble bytes).
            Self::Q4_0 => 2 * kv_width.div_ceil(32) * 18,
        }
    }
}

impl std::str::FromStr for KvPrecision {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            _ => Err("KV precision must be f32, f16, q8_0, or q4_0"),
        }
    }
}

/// Declarative per-layer memory pool kind for heterogeneous hybrid models.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerPoolKind {
    FullGqa {
        kv_heads: usize,
        head_dim: usize,
        precision: KvPrecision,
    },
    SlidingGqa {
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        precision: KvPrecision,
    },
    ShortConv {
        width: usize,
        taps: usize,
    },
    GatedDeltaNet {
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    },
}

impl LayerPoolKind {
    /// Bytes required per `B = 16`-token physical KV block (0 for recurrent-only layers).
    pub const fn kv_block_bytes(self) -> usize {
        match self {
            Self::FullGqa {
                kv_heads,
                head_dim,
                precision,
            }
            | Self::SlidingGqa {
                kv_heads,
                head_dim,
                precision,
                ..
            } => BLOCK_TOKENS * precision.bytes_per_token(kv_heads * head_dim),
            Self::ShortConv { .. } | Self::GatedDeltaNet { .. } => 0,
        }
    }

    /// Bytes required per recurrent state checkpoint slot (0 for pure attention layers).
    pub const fn recurrent_slot_bytes(self) -> usize {
        match self {
            Self::FullGqa { .. } | Self::SlidingGqa { .. } => 0,
            Self::ShortConv { width, taps } => width * taps * 4,
            Self::GatedDeltaNet {
                conv_dim,
                conv_kernel,
                num_v_heads,
                key_head_dim,
                value_head_dim,
            } => {
                let conv = conv_dim * conv_kernel.saturating_sub(1);
                let state = num_v_heads * key_head_dim * value_head_dim;
                (conv + state) * 4
            }
        }
    }

    /// Bounded ring block capacity for sliding-window layers (`ceil(window / B) + 1`).
    pub const fn sliding_ring_blocks(self) -> Option<usize> {
        match self {
            Self::SlidingGqa { window, .. } => Some(window.div_ceil(BLOCK_TOKENS) + 1),
            _ => None,
        }
    }
}

/// Aggregate memory footprint of one heterogeneous model architecture's KV & recurrent pools.
#[derive(Clone, Debug)]
pub struct PoolGeometry {
    pub full_kv_layers: usize,
    pub sliding_kv_layers: usize,
    pub recurrent_layers: usize,
    pub kv_block_bytes_total: usize,
    pub recurrent_slot_bytes_total: usize,
}

impl PoolGeometry {
    pub fn from_layers(layers: &[LayerPoolKind]) -> Self {
        let mut full_kv_layers = 0;
        let mut sliding_kv_layers = 0;
        let mut recurrent_layers = 0;
        let mut kv_block_bytes_total = 0;
        let mut recurrent_slot_bytes_total = 0;
        for &layer in layers {
            match layer {
                LayerPoolKind::FullGqa { .. } => full_kv_layers += 1,
                LayerPoolKind::SlidingGqa { .. } => sliding_kv_layers += 1,
                LayerPoolKind::ShortConv { .. } | LayerPoolKind::GatedDeltaNet { .. } => {
                    recurrent_layers += 1
                }
            }
            kv_block_bytes_total += layer.kv_block_bytes();
            recurrent_slot_bytes_total += layer.recurrent_slot_bytes();
        }
        Self {
            full_kv_layers,
            sliding_kv_layers,
            recurrent_layers,
            kv_block_bytes_total,
            recurrent_slot_bytes_total,
        }
    }
}
