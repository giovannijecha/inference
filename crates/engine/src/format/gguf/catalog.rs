//! Bounded GGUF v3 header and tensor catalog parser.

use std::{collections::HashMap, io::Read};

use super::{
    Catalog, GgufTensor, MAX_FILE_BYTES, MAX_HEADER_BYTES, MAX_RECORDS, MAX_TENSOR_DIM, Value,
    metadata::Reader, tensor::ggml_type,
};
use crate::{Error, Result};

impl Catalog {
    pub(super) fn read(source: impl Read, file_bytes: u64) -> Result<Self> {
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
                shard: 0,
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
