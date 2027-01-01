//! Bounded, memory-mapped reader for single-file and sharded Safetensors checkpoints.
//!
//! Validates untrusted headers, tensor shapes, data types, byte lengths, and
//! non-overlapping offsets before exposing zero-copy tensor byte slices.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use crate::json::{self, Value as JsonValue};

use crate::{
    Error, Result,
    format::{mmap::MappedFile, weights::WeightType},
};

const MAX_HEADER_BYTES: u64 = 64 << 20;
const MAX_TENSORS: usize = 16_384;
const MAX_TENSOR_DIM: usize = 1 << 24;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SafeDtype {
    F32,
    Bf16,
    F16,
}

impl SafeDtype {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            other => Err(Error::unsupported(format!("safetensors dtype {other}"))),
        }
    }

    pub(crate) const fn elem_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }

    #[allow(dead_code)] // Used by architecture adapter weight loading.
    pub(crate) fn weight_type(self) -> Result<WeightType> {
        match self {
            Self::F32 => Ok(WeightType::F32),
            Self::Bf16 => Ok(WeightType::Bf16),
            Self::F16 => Ok(WeightType::F16),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SafeTensorInfo {
    pub(crate) shard: usize,
    pub(crate) dtype: SafeDtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

/// Collection of one or more memory-mapped `.safetensors` shard files.
pub(crate) struct SafeTensors {
    shards: Vec<MappedFile>,
    tensors: HashMap<String, SafeTensorInfo>,
}

impl SafeTensors {
    /// Opens either a single `.safetensors` file or a HuggingFace checkpoint
    /// directory containing `model.safetensors` or `model.safetensors.index.json`.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let shard_paths = resolve_shards(path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();
        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let mapped = MappedFile::open(shard_path)?;
            parse_shard_header(&mapped, shard_idx, &mut tensors)?;
            shards.push(mapped);
        }
        Ok(Self { shards, tensors })
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(crate) fn info(&self, name: &str) -> Result<&SafeTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing safetensors tensor {name}")))
    }

    #[allow(dead_code)] // Used by architecture adapter weight loading.
    pub(crate) fn tensor_bytes(&self, name: &str) -> Result<(&SafeTensorInfo, &[u8])> {
        let info = self.info(name)?;
        let bytes = self.shards[info.shard].slice(info.offset, info.bytes)?;
        Ok((info, bytes))
    }

    /// Reads a 1D/ND tensor as finite `f32` values (converting BF16/F16 to F32).
    #[allow(dead_code)] // Consumed by the upcoming Safetensors architecture adapter.
    pub(crate) fn tensor_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let (info, bytes) = self.tensor_bytes(name)?;
        if info.shape != expected_shape {
            return Err(Error::invalid(format!(
                "safetensors tensor {name}: expected shape {expected_shape:?}, found {:?}",
                info.shape
            )));
        }
        let values = decode_to_f32(info.dtype, bytes)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(format!(
                "non-finite value in safetensors tensor {name}"
            )));
        }
        Ok(values)
    }

    /// Validates a 2D `[rows, cols]` matrix and returns its `WeightType` and zero-copy bytes.
    #[allow(dead_code)] // Consumed by the upcoming Safetensors architecture adapter.
    pub(crate) fn matrix_bytes(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<(WeightType, &[u8])> {
        let (info, bytes) = self.tensor_bytes(name)?;
        if info.shape != [rows, cols] {
            return Err(Error::invalid(format!(
                "safetensors matrix {name}: expected shape [{rows}, {cols}], found {:?}",
                info.shape
            )));
        }
        let kind = info.dtype.weight_type()?;
        kind.validate(bytes)?;
        Ok((kind, bytes))
    }
}

fn resolve_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(Error::invalid(
            "safetensors path must be a file or directory",
        ));
    }
    let single = path.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index_path = path.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Err(Error::invalid(
            "directory contains neither model.safetensors nor model.safetensors.index.json",
        ));
    }
    let raw = fs::read(&index_path)?;
    let text = std::str::from_utf8(&raw)
        .map_err(|_| Error::invalid("safetensors index is not valid UTF-8"))?;
    let doc = json::parse(text)
        .map_err(|e| Error::invalid(format!("invalid safetensors index JSON: {e}")))?;
    let weight_map = doc
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| Error::invalid("safetensors index missing weight_map object"))?;
    let mut shard_names: Vec<String> = Vec::new();
    for val in weight_map.values() {
        let name = val
            .as_str()
            .ok_or_else(|| Error::invalid("safetensors weight_map value must be a filename"))?;
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.contains(':')
        {
            return Err(Error::invalid("unsafe shard filename in safetensors index"));
        }
        if !shard_names.iter().any(|existing| existing == name) {
            shard_names.push(name.to_owned());
        }
    }
    shard_names.sort();
    if shard_names.is_empty() {
        return Err(Error::invalid("safetensors index lists zero shards"));
    }
    Ok(shard_names
        .into_iter()
        .map(|name| path.join(name))
        .collect())
}

fn parse_shard_header(
    mapped: &MappedFile,
    shard_idx: usize,
    out: &mut HashMap<String, SafeTensorInfo>,
) -> Result<()> {
    let len_bytes = mapped
        .slice(0, 8)
        .map_err(|_| Error::invalid("truncated safetensors header length"))?;
    let header_len = u64::from_le_bytes(len_bytes.try_into().unwrap());
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(Error::invalid("invalid safetensors header length"));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Error::invalid("safetensors header offset overflow"))?;
    let header_slice = mapped.slice(8, header_len)?;
    let header_text = std::str::from_utf8(header_slice)
        .map_err(|_| Error::invalid("safetensors header is not valid UTF-8"))?;
    let doc = json::parse(header_text)
        .map_err(|e| Error::invalid(format!("invalid safetensors header JSON: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| Error::invalid("safetensors header must be a JSON object"))?;

    let file_len = mapped.len() as u64;
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(obj.len());
    for (name, entry) in obj {
        if name == "__metadata__" {
            continue;
        }
        if out.len() >= MAX_TENSORS {
            return Err(Error::unsupported(
                "safetensors exceeds maximum tensor count",
            ));
        }
        let dtype_str = entry
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid(format!("tensor {name} missing dtype")))?;
        let dtype = SafeDtype::parse(dtype_str)?;
        let shape_arr = entry
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| Error::invalid(format!("tensor {name} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elems: u64 = 1;
        for dim_val in shape_arr {
            let dim = dim_val
                .as_usize()
                .ok_or_else(|| Error::invalid(format!("tensor {name} invalid dimension")))?;
            if dim == 0 || dim > MAX_TENSOR_DIM {
                return Err(Error::invalid(format!(
                    "tensor {name} dimension out of range"
                )));
            }
            elems = elems
                .checked_mul(dim as u64)
                .ok_or_else(|| Error::invalid(format!("tensor {name} element count overflow")))?;
            shape.push(dim);
        }
        let expected_bytes = elems
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| Error::invalid(format!("tensor {name} byte size overflow")))?;
        let offsets = entry
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .filter(|arr| arr.len() == 2)
            .ok_or_else(|| Error::invalid(format!("tensor {name} invalid data_offsets")))?;
        let rel_start = offsets[0]
            .as_u64()
            .ok_or_else(|| Error::invalid(format!("tensor {name} invalid start offset")))?;
        let rel_end = offsets[1]
            .as_u64()
            .ok_or_else(|| Error::invalid(format!("tensor {name} invalid end offset")))?;
        if rel_end < rel_start || rel_end - rel_start != expected_bytes {
            return Err(Error::invalid(format!(
                "tensor {name} byte range does not match shape/dtype"
            )));
        }
        let abs_start = data_start
            .checked_add(rel_start)
            .ok_or_else(|| Error::invalid("safetensors offset overflow"))?;
        let abs_end = data_start
            .checked_add(rel_end)
            .ok_or_else(|| Error::invalid("safetensors end overflow"))?;
        if abs_end > file_len {
            return Err(Error::invalid(format!(
                "tensor {name} exceeds shard file size"
            )));
        }
        ranges.push((abs_start, abs_end));
        let info = SafeTensorInfo {
            shard: shard_idx,
            dtype,
            shape,
            offset: abs_start,
            bytes: expected_bytes,
        };
        if out.insert(name.clone(), info).is_some() {
            return Err(Error::invalid(format!(
                "duplicate safetensors tensor {name}"
            )));
        }
    }
    ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in ranges.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(Error::invalid("overlapping safetensors tensor data"));
        }
    }
    Ok(())
}

pub(crate) fn decode_to_f32(dtype: SafeDtype, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        SafeDtype::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        SafeDtype::Bf16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        SafeDtype::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| crate::format::decode::half(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
    }
}

#[cfg(test)]
mod tests;
