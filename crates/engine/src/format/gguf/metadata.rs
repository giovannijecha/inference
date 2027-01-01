//! Bounded decoding for GGUF scalar and array metadata.

use std::io::{Read, Take};

use super::{MAX_ARRAY_ITEMS, MAX_STRING_BYTES, Value};
use crate::{Error, Result};

pub(super) struct Reader<R>(pub(super) Take<R>);

impl<R: Read> Reader<R> {
    pub(super) fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    pub(super) fn count(&mut self, limit: u64, label: &str) -> Result<usize> {
        let count = self.u64()?;
        if count > limit {
            return Err(Error::invalid(format!("{label} exceeds the reader limit")));
        }
        Ok(count as usize)
    }

    pub(super) fn text(&mut self) -> Result<String> {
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

    pub(super) fn value(&mut self, kind: u32, key: &str) -> Result<Value> {
        Ok(match kind {
            2 => Value::U32(u32::from(u16::from_le_bytes(self.bytes()?))),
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
                (4, _) if array_key(kind, key) => {
                    let values = (0..count)
                        .map(|_| Ok(u32::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_>>()?;
                    return Ok(Value::U32s(values));
                }
                (5, _) if array_key(kind, key) => {
                    let values = (0..count)
                        .map(|_| Ok(i32::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_>>()?;
                    return Ok(Value::I32s(values));
                }
                (6, "tokenizer.ggml.scores") => {
                    let values = (0..count)
                        .map(|_| Ok(f32::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_>>()?;
                    return Ok(Value::F32s(values));
                }
                (7, _) if array_key(kind, key) => {
                    let values = (0..count).map(|_| self.boolean()).collect::<Result<_>>()?;
                    return Ok(Value::Bools(values));
                }
                (10, _) if array_key(kind, key) => {
                    let values = (0..count)
                        .map(|_| Ok(u64::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_>>()?;
                    return Ok(Value::U64s(values));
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

pub(super) fn bad_key(key: &str, kind: &str) -> Error {
    Error::invalid(format!("metadata {key} must be a {kind}"))
}

impl super::Gguf {
    pub(crate) fn u32_or_uniform(&self, key: &str, len: usize) -> Result<u32> {
        match self.catalog.metadata.get(key) {
            Some(Value::U32(v)) => Ok(*v),
            Some(Value::U32s(vs))
                if !vs.is_empty() && vs.len() == len && vs.iter().all(|&x| x == vs[0]) =>
            {
                Ok(vs[0])
            }
            Some(Value::I32s(vs))
                if !vs.is_empty()
                    && vs.len() == len
                    && vs[0] >= 0
                    && vs.iter().all(|&x| x == vs[0]) =>
            {
                Ok(vs[0] as u32)
            }
            _ => Err(bad_key(key, "u32 or uniform u32 array")),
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

    #[allow(dead_code)] // Per-layer embedding metadata.
    pub(crate) fn u64_array(&self, key: &str) -> Result<&[u64]> {
        match self.catalog.metadata.get(key) {
            Some(Value::U64s(values)) => Ok(values),
            _ => Err(bad_key(key, "u64 array")),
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
}

fn array_key(kind: u32, key: &str) -> bool {
    matches!(
        (kind, key),
        (
            4,
            "inkling2_loop.attention.head_count" | "inkling2_loop.attention.head_count_kv",
        ) | (
            5,
            "tokenizer.ggml.token_type"
                | "lfm3.attention.head_count_kv"
                | "inkling2_loop.attention.head_count"
                | "inkling2_loop.attention.head_count_kv"
                | "qwen4exp.attention.compress_ratios"
                | "qwen4exp.ple.layers"
                | "qwen4exp.rope.dimension_sections",
        ) | (
            7,
            "lfm3.attention.sliding_window_pattern"
                | "inkling2_loop.attention.sliding_window_pattern"
                | "qwen4exp.attention.recurrent_layers",
        ) | (
            10,
            "qwen4exp.ple.layer_multipliers"
                | "qwen4exp.ple.head_offsets"
                | "qwen4exp.ple.head_vocab_sizes",
        )
    )
}
