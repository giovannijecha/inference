//! Bounded reader for the supported GGUF v3 subset.

mod cache;
#[cfg(test)]
mod cache_tests;
mod catalog;
pub(crate) mod lazy;
mod metadata;
mod series;
mod split;
mod tensor;
#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    Error, Result,
    format::{decode, mmap::MappedFile},
};
pub(crate) use lazy::LazyTensor;
use series::{read_allocated, read_expert_series, read_expert_series_prefetched};
use split::resolve_gguf_shards;
pub(crate) use tensor::{GgmlType, GgufTensor};

const MAX_FILE_BYTES: u64 = 64 << 30;
const MAX_HEADER_BYTES: u64 = 16 << 20;
const MAX_RECORDS: u64 = 8192;
const MAX_ARRAY_ITEMS: u64 = 1 << 20;
const MAX_STRING_BYTES: u64 = 1 << 20;
const MAX_TENSOR_DIM: u64 = 1 << 29;
const MAX_READ_BYTES: u64 = 4 << 30;

#[derive(Debug)]
enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(String),
    Texts(Vec<String>),
    I32s(Vec<i32>),
    U32s(Vec<u32>),
    F32s(Vec<f32>),
    U64s(Vec<u64>),
    Bools(Vec<bool>),
    Ignored,
}

#[derive(Debug)]
struct Catalog {
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, GgufTensor>,
}

pub(crate) struct Gguf {
    files: Vec<File>,
    shard_lens: Vec<u64>,
    paths: Vec<PathBuf>,
    mapped: Vec<MappedFile>,
    catalog: Catalog,
    read_ranges: cache::ReadRanges,
    prefetch_experts: bool,
}

impl Gguf {
    #[cfg(test)]
    pub(crate) fn open(path: &Path) -> Result<Self> {
        Self::open_internal(path, false)
    }

    pub(crate) fn open_mapped(path: &Path) -> Result<Self> {
        Self::open_internal(path, true)
    }

    fn open_internal(path: &Path, use_mmap: bool) -> Result<Self> {
        let file = File::open(path)?;
        let info = file.metadata()?;
        if !info.is_file() {
            return Err(Error::invalid("expected a regular GGUF file"));
        }
        let mut reader = BufReader::new(file);
        let mut catalog = Catalog::read(&mut reader, info.len())?;
        let first_file = reader.into_inner();
        let split_count = match catalog.metadata.get("split.count") {
            Some(Value::U32(n)) => *n,
            None => 1,
            _ => return Err(Error::invalid("metadata split.count must be u32")),
        };
        let split_no = match catalog.metadata.get("split.no") {
            Some(Value::U32(n)) => *n,
            None => 0,
            _ => return Err(Error::invalid("metadata split.no must be u32")),
        };
        let shard_paths = resolve_gguf_shards(path, split_no, split_count)?;
        let mut files = Vec::with_capacity(shard_paths.len());
        let mut shard_lens = Vec::with_capacity(shard_paths.len());
        files.push(first_file);
        shard_lens.push(info.len());
        for (shard_idx, shard_path) in shard_paths.iter().enumerate().skip(1) {
            let shard_file = File::open(shard_path)?;
            let shard_info = shard_file.metadata()?;
            if !shard_info.is_file() {
                return Err(Error::invalid("expected a regular GGUF shard file"));
            }
            let mut shard_reader = BufReader::new(shard_file);
            let shard_catalog = Catalog::read(&mut shard_reader, shard_info.len())?;
            for (name, mut tensor) in shard_catalog.tensors {
                tensor.shard = shard_idx;
                if catalog.tensors.insert(name.clone(), tensor).is_some() {
                    return Err(Error::invalid(format!(
                        "duplicate tensor {name} across GGUF shards"
                    )));
                }
            }
            files.push(shard_reader.into_inner());
            shard_lens.push(shard_info.len());
        }
        let mut mapped = Vec::new();
        if use_mmap {
            for shard_path in &shard_paths {
                mapped.push(MappedFile::open(shard_path)?);
            }
        }
        Ok(Self {
            files,
            shard_lens,
            paths: shard_paths,
            mapped,
            catalog,
            read_ranges: cache::ReadRanges::default(),
            prefetch_experts: match std::env::var("INFERENCE_EXPERIMENT_GGUF_READAHEAD").as_deref()
            {
                Ok("1") => true,
                Ok("0") => false,
                _ => cfg!(windows),
            },
        })
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &str> {
        self.catalog.metadata.keys().map(String::as_str)
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn tensor_sizes(&self) -> impl Iterator<Item = (&str, u64)> {
        self.catalog
            .tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.bytes))
    }

    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.catalog.metadata.contains_key(key)
    }

    pub(crate) fn u32(&self, key: &str) -> Result<u32> {
        match self.catalog.metadata.get(key) {
            Some(Value::U32(number)) => Ok(*number),
            _ => Err(metadata::bad_key(key, "u32")),
        }
    }

    pub(crate) fn f32(&self, key: &str) -> Result<f32> {
        match self.catalog.metadata.get(key) {
            Some(Value::F32(number)) => Ok(*number),
            _ => Err(metadata::bad_key(key, "f32")),
        }
    }

    pub(crate) fn flag(&self, key: &str) -> Result<bool> {
        match self.catalog.metadata.get(key) {
            Some(Value::Bool(flag)) => Ok(*flag),
            None => Ok(false),
            _ => Err(metadata::bad_key(key, "bool")),
        }
    }

    pub(crate) fn text(&self, key: &str) -> Result<&str> {
        match self.catalog.metadata.get(key) {
            Some(Value::Text(text)) => Ok(text),
            _ => Err(metadata::bad_key(key, "string")),
        }
    }

    pub(crate) fn take_texts(&mut self, key: &str) -> Result<Vec<String>> {
        match self.catalog.metadata.remove(key) {
            Some(Value::Texts(texts)) => Ok(texts),
            _ => Err(metadata::bad_key(key, "string array")),
        }
    }

    pub(crate) fn take_i32s(&mut self, key: &str) -> Result<Vec<i32>> {
        match self.catalog.metadata.remove(key) {
            Some(Value::I32s(numbers)) => Ok(numbers),
            _ => Err(metadata::bad_key(key, "i32 array")),
        }
    }

    pub(crate) fn take_f32s(&mut self, key: &str) -> Result<Vec<f32>> {
        match self.catalog.metadata.remove(key) {
            Some(Value::F32s(numbers)) => Ok(numbers),
            _ => Err(metadata::bad_key(key, "f32 array")),
        }
    }

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        self.catalog.tensors.contains_key(name)
    }

    pub(crate) fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.catalog.tensors.get(name).map(|t| t.shape.as_slice())
    }

    pub(crate) fn discard_prefix(&mut self, prefix: &str) {
        self.catalog
            .tensors
            .retain(|name, _| !name.starts_with(prefix));
    }

    #[cfg(test)]
    pub(crate) fn matrix_data(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<(crate::ops::WeightType, Vec<u8>)> {
        let tensor = self.take_matrix(name, columns, rows)?;
        let kind = match tensor.kind {
            GgmlType::F32 | GgmlType::Q8_0 => tensor.kind,
            kind => {
                return Err(Error::unsupported(format!(
                    "GGUF tensor type {kind:?} has no legacy execution kernel"
                )));
            }
        };
        Ok((kind, self.read_matrix(&tensor)?))
    }

    pub(crate) fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.take_tensor(name, shape)?;
        if tensor.kind != GgmlType::F32 {
            return Err(Error::unsupported(format!("tensor {name} must be F32")));
        }
        let bytes = self.read_bytes_shard(tensor.shard, tensor.offset, tensor.bytes)?;
        let values: Vec<_> = bytes.chunks_exact(4).map(decode::f32_at).collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(format!(
                "non-finite weight in tensor {name}"
            )));
        }
        self.read_ranges
            .record(tensor.shard, tensor.offset, tensor.bytes);
        Ok(values)
    }

    pub(crate) fn floats_or_f16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.take_tensor(name, shape)?;
        let bytes = self.read_bytes_shard(tensor.shard, tensor.offset, tensor.bytes)?;
        let values: Vec<f32> = match tensor.kind {
            GgmlType::F32 => bytes.chunks_exact(4).map(decode::f32_at).collect(),
            GgmlType::F16 => bytes
                .chunks_exact(2)
                .map(|b| decode::half(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            _ => {
                return Err(Error::unsupported(format!(
                    "tensor {name} must be F32 or F16"
                )));
            }
        };
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(format!(
                "non-finite weight in tensor {name}"
            )));
        }
        self.read_ranges
            .record(tensor.shard, tensor.offset, tensor.bytes);
        Ok(values)
    }

    pub(crate) fn take_matrix(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<GgufTensor> {
        self.take_tensor(name, &[columns, rows])
    }

    pub(crate) fn take_experts(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
        experts: usize,
    ) -> Result<GgufTensor> {
        self.take_tensor(name, &[columns, rows, experts])
    }

    #[allow(dead_code)] // Used by lazy PLE / beyond-memory MoE loaders in Phase 3.
    pub(crate) fn take_lazy_matrix(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<LazyTensor> {
        let tensor = self.take_matrix(name, columns, rows)?;
        let file = Arc::new(self.files[tensor.shard].try_clone()?);
        let path = self.paths.get(tensor.shard).cloned();
        LazyTensor::from_matrix(file, path, tensor)
    }

    #[allow(dead_code)] // Used by beyond-memory MoE expert store loaders in Phase 3.
    pub(crate) fn take_lazy_experts(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
        experts: usize,
    ) -> Result<LazyTensor> {
        let tensor = self.take_experts(name, columns, rows, experts)?;
        let file = Arc::new(self.files[tensor.shard].try_clone()?);
        LazyTensor::from_experts(file, tensor)
    }

    fn take_tensor(&mut self, name: &str, shape: &[usize]) -> Result<GgufTensor> {
        let tensor = self
            .catalog
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing tensor {name}")))?;
        if tensor.shape != shape {
            return Err(Error::invalid(format!(
                "tensor {name}: expected shape {shape:?}, found {:?}",
                tensor.shape
            )));
        }
        Ok(self
            .catalog
            .tensors
            .remove(name)
            .expect("validated tensor exists"))
    }

    pub(crate) fn with_matrix_slice<T>(
        &mut self,
        tensor: &GgufTensor,
        visit: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        if tensor.shape.len() != 2 {
            return Err(Error::invalid("expected a rank-two GGUF tensor"));
        }
        let out = if let Some(map) = self.mapped.get(tensor.shard) {
            visit(map.slice(tensor.offset, tensor.bytes)?)?
        } else {
            let bytes = self.read_bytes_shard(tensor.shard, tensor.offset, tensor.bytes)?;
            visit(&bytes)?
        };
        self.read_ranges
            .record(tensor.shard, tensor.offset, tensor.bytes);
        Ok(out)
    }

    pub(crate) fn for_each_expert_slice(
        &mut self,
        tensor: &GgufTensor,
        mut visit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let count = tensor.shape.last().copied().unwrap_or(0);
        if let Some(map) = self.mapped.get(tensor.shard) {
            let slab = tensor.expert_bytes()?;
            for i in 0..count {
                let off = tensor
                    .offset
                    .checked_add(
                        slab.checked_mul(i as u64)
                            .ok_or_else(|| Error::invalid("GGUF expert offset overflow"))?,
                    )
                    .ok_or_else(|| Error::invalid("GGUF expert offset overflow"))?;
                visit(map.slice(off, slab)?)?;
            }
            return Ok(());
        }
        self.for_each_expert(tensor, |bytes| visit(&bytes))
    }

    #[cfg(test)]
    pub(crate) fn read_matrix(&mut self, tensor: &GgufTensor) -> Result<Vec<u8>> {
        if tensor.shape.len() != 2 {
            return Err(Error::invalid("expected a rank-two GGUF tensor"));
        }
        let bytes = self.read_bytes_shard(tensor.shard, tensor.offset, tensor.bytes)?;
        self.read_ranges
            .record(tensor.shard, tensor.offset, tensor.bytes);
        Ok(bytes)
    }

    /// Reads expert slabs in file order using one seek and one bounded buffer
    /// per callback. A range of one reads a selected expert without other slabs.
    pub(crate) fn for_each_expert(
        &mut self,
        tensor: &GgufTensor,
        visit: impl FnMut(Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        self.for_each_expert_range(tensor, 0, tensor.shape.last().copied().unwrap_or(0), visit)
    }

    pub(crate) fn for_each_expert_range(
        &mut self,
        tensor: &GgufTensor,
        start: usize,
        count: usize,
        visit: impl FnMut(Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        let slab_bytes = tensor.expert_bytes()?;
        if count == 0
            || start
                .checked_add(count)
                .is_none_or(|end| end > tensor.shape[2])
        {
            return Err(Error::invalid("invalid GGUF expert range"));
        }
        let relative = slab_bytes
            .checked_mul(start as u64)
            .ok_or_else(|| Error::invalid("GGUF expert offset overflow"))?;
        let offset = tensor
            .offset
            .checked_add(relative)
            .ok_or_else(|| Error::invalid("GGUF expert offset overflow"))?;
        let length = checked_read_length(slab_bytes)?;
        let file = &mut self.files[tensor.shard];
        if self.prefetch_experts && count >= 3 && length <= 8 << 20 {
            read_expert_series_prefetched(file, offset, length, count, visit)
        } else {
            read_expert_series(file, offset, length, count, visit)
        }
    }

    #[cfg(test)]
    fn read_bytes(&mut self, offset: u64, length: u64) -> Result<Vec<u8>> {
        self.read_bytes_shard(0, offset, length)
    }

    fn read_bytes_shard(&mut self, shard: usize, offset: u64, length: u64) -> Result<Vec<u8>> {
        let length_usize = checked_read_length(length)?;
        if let Some(map) = self.mapped.get(shard) {
            return Ok(map.slice(offset, length)?.to_vec());
        }
        let file = &mut self.files[shard];
        file.seek(SeekFrom::Start(offset))?;
        read_allocated(file, length_usize)
    }

    pub(crate) fn validate_catalog(&self) -> Result<()> {
        if let Some(name) = self.catalog.tensors.keys().min() {
            return Err(Error::unsupported(format!("unexpected tensor {name}")));
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<()> {
        self.validate_catalog()
    }

    /// Validates catalog consumption, unmaps read-only shard mappings, and
    /// asks Linux to release clean page-cache pages strictly interior to dense
    /// tensors already read through this handle (preserving lazy, untouched,
    /// and shared boundary pages).
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub(crate) fn finish_release_read_cache(self) -> Result<()> {
        let _ = self.finish_release_read_cache_stats()?;
        Ok(())
    }

    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub(crate) fn finish_release_read_cache_stats(mut self) -> Result<cache::AdviceStats> {
        self.validate_catalog()?;
        // Unmap before advising: Linux skips POSIX_FADV_DONTNEED on mapped pages.
        self.mapped.clear();
        Ok(cache::advise_dontneed_ranges(
            &self.files,
            &self.shard_lens,
            &self.read_ranges,
        ))
    }
}

fn checked_read_length(length: u64) -> Result<usize> {
    if length > MAX_READ_BYTES {
        return Err(Error::unsupported("GGUF tensor read exceeds 4 GiB"));
    }
    usize::try_from(length)
        .map_err(|_| Error::unsupported("GGUF tensor read exceeds platform address space"))
}
