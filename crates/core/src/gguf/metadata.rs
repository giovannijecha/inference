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
                (
                    7,
                    "lfm3.attention.sliding_window_pattern"
                    | "mellum.attention.sliding_window_pattern",
                ) => {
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
