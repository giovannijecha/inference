//! Bounded reader for the GGUF v3 subset used by the CPU implementation.

#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use crate::{
    Error, Result,
    cpu::{self, CpuKernel, Matrix},
    ops::WeightType,
};

const MAX_FILE_BYTES: u64 = 2 << 30;
const MAX_HEADER_BYTES: u64 = 16 << 20;
const MAX_RECORDS: u64 = 4096;
const MAX_ARRAY_ITEMS: u64 = 1 << 20;
const MAX_STRING_BYTES: u64 = 1 << 20;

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
struct Tensor {
    shape: Vec<usize>,
    kind: WeightType,
    offset: u64,
    bytes: usize,
}

#[derive(Debug)]
struct Catalog {
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, Tensor>,
}

pub(crate) struct Gguf {
    file: File,
    catalog: Catalog,
    kernel: CpuKernel,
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
            kernel: CpuKernel::Scalar,
        })
    }

    pub(crate) fn set_kernel(&mut self, kernel: CpuKernel) {
        self.kernel = kernel;
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &str> {
        self.catalog.metadata.keys().map(String::as_str)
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

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        self.catalog.tensors.contains_key(name)
    }

    pub(crate) fn matrix(&mut self, name: &str, columns: usize, rows: usize) -> Result<Matrix> {
        let (kind, bytes) = self.matrix_data(name, columns, rows)?;
        Matrix::new(kind, columns, bytes, self.kernel)
    }

    pub(crate) fn matrix_data(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<(WeightType, Vec<u8>)> {
        self.tensor(name, &[columns, rows], false)
    }

    pub(crate) fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (_, bytes) = self.tensor(name, shape, true)?;
        let values: Vec<_> = bytes.chunks_exact(4).map(cpu::f32_at).collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(format!(
                "non-finite weight in tensor {name}"
            )));
        }
        Ok(values)
    }

    fn tensor(
        &mut self,
        name: &str,
        shape: &[usize],
        require_f32: bool,
    ) -> Result<(WeightType, Vec<u8>)> {
        let tensor = self
            .catalog
            .tensors
            .remove(name)
            .ok_or_else(|| Error::invalid(format!("missing tensor {name}")))?;
        if tensor.shape != shape {
            return Err(Error::invalid(format!(
                "tensor {name}: expected shape {shape:?}, found {:?}",
                tensor.shape
            )));
        }
        if require_f32 && tensor.kind != WeightType::F32 {
            return Err(Error::unsupported(format!("tensor {name} must be F32")));
        }
        self.file.seek(SeekFrom::Start(tensor.offset))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(tensor.bytes)
            .map_err(|_| Error::invalid(format!("could not allocate tensor {name}")))?;
        bytes.resize(tensor.bytes, 0);
        self.file.read_exact(&mut bytes)?;
        Ok((tensor.kind, bytes))
    }

    pub(crate) fn finish(self) -> Result<()> {
        if let Some(name) = self.catalog.tensors.keys().min() {
            return Err(Error::unsupported(format!("unexpected tensor {name}")));
        }
        Ok(())
    }
}

fn bad_key(key: &str, kind: &str) -> Error {
    Error::invalid(format!("metadata {key} must be a {kind}"))
}

impl Catalog {
    fn read(source: impl Read, file_bytes: u64) -> Result<Self> {
        if file_bytes > MAX_FILE_BYTES {
            return Err(Error::unsupported("GGUF files larger than 2 GiB"));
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
                let size = reader.count(MAX_FILE_BYTES, "tensor dimension")?;
                if size == 0 {
                    return Err(Error::invalid(format!("zero dimension in tensor {name}")));
                }
                shape.push(size);
            }
            let kind = match reader.u32()? {
                0 => WeightType::F32,
                8 => WeightType::Q8_0,
                id => {
                    return Err(Error::unsupported(format!(
                        "tensor {name} has GGUF type {id}"
                    )));
                }
            };
            let bytes = kind
                .row_bytes(shape[0])
                .and_then(|row_bytes| {
                    shape[1..]
                        .iter()
                        .try_fold(row_bytes, |total, size| total.checked_mul(*size))
                })
                .ok_or_else(|| Error::invalid(format!("invalid byte size for tensor {name}")))?;
            let offset = reader.u64()?;
            if offset % alignment != 0 {
                return Err(Error::invalid(format!("unaligned tensor {name}")));
            }
            let tensor = Tensor {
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
        let data_start = header_bytes.div_ceil(alignment) * alignment;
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
                .checked_add(tensor.bytes as u64)
                .ok_or_else(|| Error::invalid("tensor size overflow"))?;
            if tensor.offset < previous_end || end > file_bytes {
                return Err(Error::invalid("overlapping or truncated GGUF tensor data"));
            }
            previous_end = end;
        }
        Ok(Self { metadata, tensors })
    }
}

struct Reader<R>(std::io::Take<R>);

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn count(&mut self, limit: u64, label: &str) -> Result<usize> {
        let count = self.u64()?;
        if count > limit {
            return Err(Error::invalid(format!("{label} exceeds the reader limit")));
        }
        Ok(count as usize)
    }

    fn text(&mut self) -> Result<String> {
        let len = self.count(MAX_STRING_BYTES, "string length")?;
        if len as u64 > self.0.limit() {
            return Err(Error::invalid("truncated GGUF string"));
        }
        let mut bytes = vec![0; len];
        self.0.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| Error::invalid("GGUF string is not UTF-8"))
    }

    fn skip(&mut self, bytes: usize) -> Result<()> {
        if std::io::copy(&mut (&mut self.0).take(bytes as u64), &mut std::io::sink())?
            != bytes as u64
        {
            return Err(Error::invalid("truncated GGUF metadata"));
        }
        Ok(())
    }

    fn value(&mut self, kind: u32, key: &str) -> Result<Value> {
        Ok(match kind {
            4 => Value::U32(self.u32()?),
            6 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            7 => Value::Bool(self.boolean()?),
            8 => Value::Text(self.text()?),
            9 => self.array(key)?,
            id => {
                self.skip(scalar_bytes(id)?)?;
                Value::Ignored
            }
        })
    }

    fn boolean(&mut self) -> Result<bool> {
        match self.bytes::<1>()?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::invalid("GGUF bool must be 0 or 1")),
        }
    }

    fn array(&mut self, key: &str) -> Result<Value> {
        let kind = self.u32()?;
        let count = self.count(MAX_ARRAY_ITEMS, "metadata array length")?;
        if kind == 8 {
            if (count as u64) * 8 > self.0.limit() {
                return Err(Error::invalid("truncated GGUF string array"));
            }
            if matches!(key, "tokenizer.ggml.tokens" | "tokenizer.ggml.merges") {
                let mut texts = Vec::with_capacity(count);
                for _ in 0..count {
                    texts.push(self.text()?);
                }
                return Ok(Value::Texts(texts));
            }
            for _ in 0..count {
                let len = self.count(MAX_STRING_BYTES, "string length")?;
                self.skip(len)?;
            }
        } else {
            let len = count * scalar_bytes(kind)?;
            if len as u64 > self.0.limit() {
                return Err(Error::invalid("truncated GGUF scalar array"));
            }
            match (kind, key) {
                (5, "tokenizer.ggml.token_type" | "lfm3.attention.head_count_kv") => {
                    let values = (0..count)
                        .map(|_| Ok(i32::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_>>()?;
                    return Ok(Value::I32s(values));
                }
                (7, "lfm3.attention.sliding_window_pattern") => {
                    let values = (0..count).map(|_| self.boolean()).collect::<Result<_>>()?;
                    return Ok(Value::Bools(values));
                }
                _ => {}
            }
            self.skip(len)?;
        }
        Ok(Value::Ignored)
    }
}

fn scalar_bytes(kind: u32) -> Result<usize> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(Error::unsupported(format!(
            "GGUF metadata element type {kind}"
        ))),
    }
}
