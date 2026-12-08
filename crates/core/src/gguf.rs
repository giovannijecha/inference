//! Bounded reader for the supported GGUF v3 subset.

mod metadata;
mod series;
mod tensor;
#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use crate::{Error, Result, cpu, ops::WeightType};
use metadata::Reader;
use series::{read_allocated, read_expert_series, read_expert_series_prefetched};
use tensor::ggml_type;
pub(crate) use tensor::{GgmlType, GgufTensor};

const MAX_FILE_BYTES: u64 = 32 << 30;
const MAX_HEADER_BYTES: u64 = 16 << 20;
const MAX_RECORDS: u64 = 4096;
const MAX_ARRAY_ITEMS: u64 = 1 << 20;
const MAX_STRING_BYTES: u64 = 1 << 20;
const MAX_TENSOR_DIM: u64 = 1 << 24;
const MAX_READ_BYTES: u64 = 1 << 30;

#[derive(Debug)]
enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(String),
    Texts(Vec<String>),
    I32s(Vec<i32>),
    Bools(Vec<bool>),
    Ignored,
}

#[derive(Debug)]
struct Catalog {
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, GgufTensor>,
}

pub(crate) struct Gguf {
    file: File,
    catalog: Catalog,
    prefetch_experts: bool,
}

impl Gguf {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let info = file.metadata()?;
        if !info.is_file() {
            return Err(Error::invalid("expected a regular GGUF file"));
        }
        let mut reader = BufReader::new(file);
        let catalog = Catalog::read(&mut reader, info.len())?;
        Ok(Self {
            file: reader.into_inner(),
            catalog,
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

    #[cfg(feature = "cuda")]
    pub(crate) fn tensor_sizes(&self) -> impl Iterator<Item = (&str, u64)> {
        self.catalog
            .tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.bytes))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn tensor_kinds(&self) -> impl Iterator<Item = (&str, WeightType)> {
        self.catalog
            .tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.kind()))
    }

    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.catalog.metadata.contains_key(key)
    }

    pub(crate) fn u32(&self, key: &str) -> Result<u32> {
        match self.catalog.metadata.get(key) {
            Some(Value::U32(number)) => Ok(*number),
            _ => Err(bad_key(key, "u32")),
        }
    }

    pub(crate) fn f32(&self, key: &str) -> Result<f32> {
        match self.catalog.metadata.get(key) {
            Some(Value::F32(number)) => Ok(*number),
            _ => Err(bad_key(key, "f32")),
        }
    }

    pub(crate) fn flag(&self, key: &str) -> Result<bool> {
        match self.catalog.metadata.get(key) {
            Some(Value::Bool(flag)) => Ok(*flag),
            None => Ok(false),
            _ => Err(bad_key(key, "bool")),
        }
    }

    pub(crate) fn text(&self, key: &str) -> Result<&str> {
        match self.catalog.metadata.get(key) {
            Some(Value::Text(text)) => Ok(text),
            _ => Err(bad_key(key, "string")),
        }
    }

    pub(crate) fn take_texts(&mut self, key: &str) -> Result<Vec<String>> {
        match self.catalog.metadata.remove(key) {
            Some(Value::Texts(texts)) => Ok(texts),
            _ => Err(bad_key(key, "string array")),
        }
    }

    pub(crate) fn take_i32s(&mut self, key: &str) -> Result<Vec<i32>> {
        match self.catalog.metadata.remove(key) {
            Some(Value::I32s(numbers)) => Ok(numbers),
            _ => Err(bad_key(key, "i32 array")),
        }
    }

    pub(crate) fn i32_array(&self, key: &str) -> Result<&[i32]> {
        match self.catalog.metadata.get(key) {
            Some(Value::I32s(values)) => Ok(values),
            _ => Err(bad_key(key, "i32 array")),
        }
    }

    pub(crate) fn bool_array(&self, key: &str) -> Result<&[bool]> {
        match self.catalog.metadata.get(key) {
            Some(Value::Bools(values)) => Ok(values),
            _ => Err(bad_key(key, "bool array")),
        }
    }

    pub(crate) fn dimension(&self, key: &str, limit: usize) -> Result<usize> {
        let value = self.u32(key)? as usize;
        if !(1..=limit).contains(&value) {
            return Err(Error::invalid(format!(
                "metadata {key} must be in 1..={limit}"
            )));
        }
        Ok(value)
    }

    pub(crate) fn matrix_data(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<(WeightType, Vec<u8>)> {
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
        let bytes = self.read_bytes(tensor.offset, tensor.bytes)?;
        let values: Vec<_> = bytes.chunks_exact(4).map(cpu::f32_at).collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(format!(
                "non-finite weight in tensor {name}"
            )));
        }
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

    pub(crate) fn read_matrix(&mut self, tensor: &GgufTensor) -> Result<Vec<u8>> {
        if tensor.shape.len() != 2 {
            return Err(Error::invalid("expected a rank-two GGUF tensor"));
        }
        self.read_bytes(tensor.offset, tensor.bytes)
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
        if self.prefetch_experts && count >= 3 && length <= 8 << 20 {
            read_expert_series_prefetched(&mut self.file, offset, length, count, visit)
        } else {
            read_expert_series(&mut self.file, offset, length, count, visit)
        }
    }

    fn read_bytes(&mut self, offset: u64, length: u64) -> Result<Vec<u8>> {
        let length = checked_read_length(length)?;
        self.file.seek(SeekFrom::Start(offset))?;
        read_allocated(&mut self.file, length)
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
}

fn checked_read_length(length: u64) -> Result<usize> {
    if length > MAX_READ_BYTES {
        return Err(Error::unsupported("GGUF tensor read exceeds 1 GiB"));
    }
    usize::try_from(length)
        .map_err(|_| Error::unsupported("GGUF tensor read exceeds platform address space"))
}

fn bad_key(key: &str, kind: &str) -> Error {
    Error::invalid(format!("metadata {key} must be a {kind}"))
}

impl Catalog {
    fn read(source: impl Read, file_bytes: u64) -> Result<Self> {
        if file_bytes > MAX_FILE_BYTES {
            return Err(Error::unsupported("GGUF files larger than 32 GiB"));
        }
        let limit = file_bytes.min(MAX_HEADER_BYTES);
        let mut reader = Reader(source.take(limit));
        if reader.bytes()? != *b"GGUF" || reader.u32()? != 3 {
            return Err(Error::unsupported("expected little-endian GGUF v3"));
        }
        let tensor_count = reader.count(MAX_RECORDS, "tensor count")?;
        let record_count = reader.count(MAX_RECORDS, "metadata count")?;
        let mut metadata = HashMap::with_capacity(record_count);
        for _ in 0..record_count {
            let key = reader.text()?;
            if key.starts_with("split.") {
                return Err(Error::unsupported("split GGUF"));
            }
            let kind = reader.u32()?;
            let value = reader.value(kind, &key)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(Error::invalid(format!("duplicate metadata {key}")));
            }
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::U32(n)) if *n > 0 && n.is_multiple_of(8) => u64::from(*n),
            _ => {
                return Err(Error::invalid(
                    "GGUF alignment must be a positive multiple of 8",
                ));
            }
        };
        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = reader.text()?;
            let rank = reader.u32()? as usize;
            if !(1..=4).contains(&rank) || name.is_empty() || name.len() > 64 {
                return Err(Error::invalid("invalid GGUF tensor name or rank"));
            }
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                let size = reader.count(MAX_TENSOR_DIM, "tensor dimension")?;
                if size == 0 {
                    return Err(Error::invalid(format!("zero dimension in tensor {name}")));
                }
                shape.push(size);
            }
            let kind = ggml_type(reader.u32()?)?;
            let bytes = kind
                .row_bytes_u64(shape[0] as u64)
                .and_then(|row_bytes| {
                    shape[1..]
                        .iter()
                        .try_fold(row_bytes, |total, size| total.checked_mul(*size as u64))
                })
                .ok_or_else(|| Error::invalid(format!("invalid byte size for tensor {name}")))?;
            let offset = reader.u64()?;
            if offset % alignment != 0 {
                return Err(Error::invalid(format!("unaligned tensor {name}")));
            }
            let tensor = GgufTensor {
                shape,
                kind,
                offset,
                bytes,
            };
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(Error::invalid(format!("duplicate tensor {name}")));
            }
        }
        let header_bytes = limit - reader.0.limit();
        let data_start = header_bytes
            .checked_add(alignment - 1)
            .map(|n| n / alignment * alignment)
            .ok_or_else(|| Error::invalid("GGUF header alignment overflow"))?;
        if data_start > file_bytes {
            return Err(Error::invalid("truncated GGUF header padding"));
        }
        let mut ranges: Vec<_> = tensors.values_mut().collect();
        ranges.sort_unstable_by_key(|tensor| tensor.offset);
        let mut previous_end = data_start;
        for tensor in ranges {
            tensor.offset = data_start
                .checked_add(tensor.offset)
                .ok_or_else(|| Error::invalid("tensor offset overflow"))?;
            let end = tensor
                .offset
                .checked_add(tensor.bytes)
                .ok_or_else(|| Error::invalid("tensor size overflow"))?;
            if tensor.offset < previous_end || end > file_bytes {
                return Err(Error::invalid("overlapping or truncated GGUF tensor data"));
            }
            previous_end = end;
        }
        Ok(Self { metadata, tensors })
    }
}
