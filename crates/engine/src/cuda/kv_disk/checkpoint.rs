//! Bounded reader for architecture-owned CUDA checkpoint payloads.

use crate::{Result, cuda::device::buffer::Buffer};

pub(crate) struct CheckpointReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> CheckpointReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    pub(crate) fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.cursor.checked_add(len)?;
        let part = self.bytes.get(self.cursor..end)?;
        self.cursor = end;
        Some(part)
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(8)?.try_into().ok()?))
    }

    pub(crate) fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.cursor..]
    }

    pub(crate) fn device(&mut self, buf: &Buffer) -> Result<bool> {
        super::load_device_buf(buf, self.bytes, &mut self.cursor)
    }

    pub(crate) fn finished(&self) -> bool {
        self.cursor == self.bytes.len()
    }
}
