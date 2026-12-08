//! CPU primitives for validated, block-aligned weights.

mod affinity;
mod attention;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_packed;
mod config;
mod device;
mod encoded;
mod math;
#[cfg(target_arch = "x86_64")]
mod packed;
#[cfg(target_arch = "x86_64")]
mod quant_packed;
mod short_conv;
#[cfg(target_arch = "x86_64")]
mod team;
#[cfg(target_arch = "x86_64")]
mod vnni;

pub(crate) use crate::ops::WeightType;
pub(crate) use attention::KvCache;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use attention::set_pair_probe;
pub use config::CpuConfig;
pub(crate) use device::{Cpu, Prepared, Projection};
#[cfg(all(test, feature = "cuda"))]
pub(crate) use math::LIBM_PROBE;
use math::half;
pub(crate) use math::{add_in_place, dot, f32_at, rms_norm, rms_norm_heads, rope, softmax, swiglu};
#[cfg(all(test, feature = "cuda"))]
pub(crate) use math::{portable, rotary_pair};
pub(crate) use short_conv::ShortConv;

/// Explicit selection of the Q8_0 CPU projection. F32 weights always use the
/// same scalar projection; no selection adds worker threads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CpuKernel {
    #[default]
    Scalar,
    Avx2,
    /// Use AVX2 and share Q8_0 weight expansion across four tokens in a tile.
    Avx2Batch,
    /// Share the same Q8_0 products across eight tokens in a tile.
    Avx2Wide,
    /// High-precision activation approximation with AVX-VNNI.
    VnniPrecise,
    /// Packed Q8_0 weights with scalar-order SIMD products on F32 activations.
    Avx2Packed,
}

impl std::str::FromStr for CpuKernel {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx2-batch" => Ok(Self::Avx2Batch),
            "avx2-wide" => Ok(Self::Avx2Wide),
            "vnni-precise" => Ok(Self::VnniPrecise),
            "avx2-packed" => Ok(Self::Avx2Packed),
            _ => Err(
                "CPU kernel must be scalar, avx2, avx2-batch, avx2-wide, vnni-precise, or avx2-packed",
            ),
        }
    }
}

impl CpuKernel {
    pub fn is_available(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Avx2 | Self::Avx2Batch | Self::Avx2Wide => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
            Self::VnniPrecise => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("avxvnni")
                        && std::is_x86_feature_detected!("f16c")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
            Self::Avx2Packed => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
        }
    }

    pub(crate) fn tile_size(self) -> Option<usize> {
        match self {
            Self::Avx2Batch => Some(PREFILL_TILE),
            Self::Avx2Wide => Some(WIDE_TILE),
            Self::VnniPrecise => Some(VNNI_TILE),
            Self::Avx2Packed => Some(AVX2_PACKED_TILE),
            _ => None,
        }
    }

    pub(crate) fn partial_tiles(self) -> bool {
        matches!(self, Self::VnniPrecise | Self::Avx2Packed)
    }
}

pub(crate) const PREFILL_TILE: usize = 4;
const WIDE_TILE: usize = 8;
const VNNI_TILE: usize = 64;
const AVX2_PACKED_TILE: usize = 128;

const Q8_VALUES: usize = 32;
const Q8_BYTES: usize = 2 + Q8_VALUES;

pub(crate) struct Matrix {
    kind: WeightType,
    kernel: CpuKernel,
    columns: usize,
    row_bytes: usize,
    rows: usize,
    storage: Storage,
    #[cfg(target_arch = "x86_64")]
    team: Option<std::sync::Arc<team::Team>>,
}

enum Storage {
    Encoded(Vec<u8>),
    #[cfg(target_arch = "x86_64")]
    Packed(Box<packed::Packed>),
    #[cfg(target_arch = "x86_64")]
    Quant(Box<quant_packed::PackedQuant>),
}

impl Matrix {
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    /// Constructs a matrix whose byte length and row shape were checked on load.
    #[cfg(test)]
    pub(crate) fn new(
        kind: WeightType,
        columns: usize,
        bytes: Vec<u8>,
        kernel: CpuKernel,
    ) -> crate::Result<Self> {
        Self::new_with_team(kind, columns, bytes, kernel, None)
    }

    fn new_with_team(
        kind: WeightType,
        columns: usize,
        bytes: Vec<u8>,
        kernel: CpuKernel,
        #[cfg(target_arch = "x86_64")] team: Option<std::sync::Arc<team::Team>>,
        #[cfg(not(target_arch = "x86_64"))] _team: Option<()>,
    ) -> crate::Result<Self> {
        debug_assert!(kernel.is_available());
        let row_bytes = kind
            .row_bytes(columns)
            .filter(|&n| n != 0)
            .ok_or_else(|| crate::Error::invalid("CPU matrix row width"))?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(row_bytes) {
            return Err(crate::Error::invalid("CPU matrix byte count"));
        }
        if !matches!(kind, WeightType::F32 | WeightType::Q8_0) {
            kind.validate(&bytes)?;
        }
        let rows = bytes.len() / row_bytes;
        #[cfg(target_arch = "x86_64")]
        let storage = if kind == WeightType::Q8_0
            && matches!(kernel, CpuKernel::VnniPrecise | CpuKernel::Avx2Packed)
        {
            let layout = if kernel == CpuKernel::VnniPrecise {
                packed::Layout::Pairs
            } else {
                packed::Layout::Columns
            };
            Storage::Packed(Box::new(packed::Packed::new(&bytes, row_bytes, layout)?))
        } else if kernel == CpuKernel::Avx2Packed
            && matches!(
                kind,
                WeightType::Bf16 | WeightType::Q5_0 | WeightType::Q4K | WeightType::Q6K
            )
        {
            Storage::Quant(Box::new(quant_packed::PackedQuant::new(
                kind, columns, rows, &bytes,
            )?))
        } else {
            Storage::Encoded(bytes)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let storage = Storage::Encoded(bytes);
        Ok(Self {
            kind,
            kernel,
            columns,
            row_bytes,
            rows,
            storage,
            #[cfg(target_arch = "x86_64")]
            team,
        })
    }

    pub(crate) fn read_row(&self, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(Some(self.row_bytes), self.kind.row_bytes(dst.len()));
        debug_assert!(row < self.rows);
        let bytes = match &self.storage {
            Storage::Encoded(bytes) => bytes,
            #[cfg(target_arch = "x86_64")]
            Storage::Packed(packed) => return packed.read_row(row, dst),
            #[cfg(target_arch = "x86_64")]
            Storage::Quant(packed) => return packed.read_row(row, dst),
        };
        let start = row * self.row_bytes;
        let row = &bytes[start..start + self.row_bytes];
        match self.kind {
            WeightType::F32 => {
                for (value, raw) in dst.iter_mut().zip(row.chunks_exact(4)) {
                    *value = f32_at(raw);
                }
            }
            WeightType::Q8_0 => {
                for (values, raw) in dst
                    .chunks_exact_mut(Q8_VALUES)
                    .zip(row.chunks_exact(Q8_BYTES))
                {
                    let scale = half(u16::from_le_bytes([raw[0], raw[1]]));
                    for (value, &weight) in values.iter_mut().zip(&raw[2..]) {
                        *value = scale * weight as i8 as f32;
                    }
                }
            }
            kind => encoded::read(kind, row, dst),
        }
    }

    pub(crate) fn project(&self, x: &[f32], dst: &mut [f32]) {
        #[cfg(feature = "cpu-timing")]
        let _timer = crate::cpu_timing::ProjectionTimer::start(self.kind == WeightType::Q8_0);
        debug_assert_eq!(dst.len(), self.rows);
        debug_assert_eq!(Some(self.row_bytes), self.kind.row_bytes(x.len()));
        let bytes = match &self.storage {
            Storage::Encoded(bytes) => bytes,
            #[cfg(target_arch = "x86_64")]
            // SAFETY: this layout is constructed only for detected AVX2/F16C.
            Storage::Quant(packed) => return unsafe { packed.project(x, dst) },
            #[cfg(target_arch = "x86_64")]
            Storage::Packed(packed) => {
                // SAFETY: packing is selected only after feature detection.
                unsafe {
                    match self.kernel {
                        CpuKernel::VnniPrecise => vnni::project(packed, x, dst),
                        CpuKernel::Avx2Packed => avx2_packed::project(packed, x, dst),
                        _ => unreachable!(),
                    }
                };
                return;
            }
        };
        if self.kind == WeightType::Q8_0
            && matches!(
                self.kernel,
                CpuKernel::Avx2 | CpuKernel::Avx2Batch | CpuKernel::Avx2Wide
            )
        {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: Model::load_with_kernel checks AVX2 before constructing
            // matrices. The CPU primitive reads only complete blocks.
            unsafe {
                avx2::project(bytes, self.row_bytes, x, dst)
            };
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("AVX2 was rejected on this target at load time");
            #[cfg(target_arch = "x86_64")]
            return;
        }
        for (row, value) in bytes.chunks_exact(self.row_bytes).zip(dst) {
            *value = match self.kind {
                WeightType::F32 => row
                    .chunks_exact(4)
                    .zip(x)
                    .fold(0.0, |sum, (w, &v)| sum + f32_at(w) * v),
                WeightType::Q8_0 => row
                    .chunks_exact(Q8_BYTES)
                    .zip(x.chunks_exact(Q8_VALUES))
                    .fold(0.0, |sum, (block, x)| {
                        let scale = half(u16::from_le_bytes([block[0], block[1]]));
                        let dot = block[2..]
                            .iter()
                            .zip(x)
                            .fold(0.0, |sum, (&w, &v)| sum + w as i8 as f32 * v);
                        sum + scale * dot
                    }),
                kind => encoded::project(kind, row, x),
            };
        }
    }

    /// Projects a complete or supported partial tile in token-major order.
    /// Each input token has the matrix's column count and each output token
    /// has its row count. Neither buffer needs SIMD alignment.
    pub(crate) fn project_tile(&self, input: &[f32], output: &mut [f32]) {
        let rows = self.rows;
        let max = self.kernel.tile_size().unwrap_or(PREFILL_TILE);
        let tile = if self.kernel.partial_tiles() {
            output.len().checked_div(rows).unwrap_or(0)
        } else {
            max
        };
        let columns = input.len().checked_div(tile).unwrap_or(0);
        assert!(
            (1..=max).contains(&tile)
                && input.len().is_multiple_of(tile)
                && self.kind.row_bytes(columns) == Some(self.row_bytes),
            "tile input must contain {tile} tokens at the matrix column width"
        );
        assert_eq!(
            output.len(),
            rows * tile,
            "tile output must contain {tile} tokens at the matrix row count"
        );

        let bytes = match &self.storage {
            Storage::Encoded(bytes) => bytes,
            #[cfg(target_arch = "x86_64")]
            // SAFETY: tile shapes and AVX2/F16C support were checked.
            Storage::Quant(packed) => return unsafe { packed.project(input, output) },
            #[cfg(target_arch = "x86_64")]
            Storage::Packed(packed) => {
                #[cfg(feature = "cpu-timing")]
                let _timer = crate::cpu_timing::ProjectionTimer::start(true);
                // SAFETY: packing follows feature detection and shapes were checked above.
                unsafe {
                    match self.kernel {
                        CpuKernel::VnniPrecise => vnni::project(packed, input, output),
                        CpuKernel::Avx2Packed => avx2_packed::project(packed, input, output),
                        _ => unreachable!(),
                    }
                };
                return;
            }
        };
        if self.kind == WeightType::Q8_0 && self.kernel.tile_size().is_some() {
            #[cfg(target_arch = "x86_64")]
            {
                #[cfg(feature = "cpu-timing")]
                let _timer = crate::cpu_timing::ProjectionTimer::start(true);
                // SAFETY: Model loading checks AVX2. The shape checks above
                // match each 34-byte weight block to 32 floats in every token.
                unsafe {
                    match self.kernel {
                        CpuKernel::Avx2Batch => {
                            avx2::project_tile::<PREFILL_TILE>(bytes, self.row_bytes, input, output)
                        }
                        CpuKernel::Avx2Wide => {
                            avx2::project_tile::<WIDE_TILE>(bytes, self.row_bytes, input, output)
                        }
                        _ => unreachable!(),
                    }
                };
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("AVX2 was rejected on this target at load time");
        } else {
            for token in 0..tile {
                self.project(
                    &input[token * columns..(token + 1) * columns],
                    &mut output[token * rows..(token + 1) * rows],
                );
            }
        }
    }

    pub(crate) fn project_checked(
        &self,
        input: &[f32],
        output: &mut [f32],
        count: usize,
    ) -> crate::Result<()> {
        if count == 0
            || count.checked_mul(self.columns()) != Some(input.len())
            || count.checked_mul(self.rows()) != Some(output.len())
        {
            return Err(crate::Error::invalid("CPU projection shape mismatch"));
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(team) = &self.team {
            return team.project_group([self], [input], [output], count);
        }
        self.project_serial(input, output, count);
        Ok(())
    }

    fn project_serial(&self, input: &[f32], output: &mut [f32], count: usize) {
        if count == 1 {
            self.project(input, output);
        } else {
            self.project_tile(input, output);
        }
    }
}

#[cfg(test)]
mod tests;
