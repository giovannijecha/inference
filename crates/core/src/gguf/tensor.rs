pub(crate) use crate::weights::WeightType as GgmlType;
use crate::{Error, Result};

pub(super) fn ggml_type(id: u32) -> Result<GgmlType> {
    match id {
        0 => Ok(GgmlType::F32),
        8 => Ok(GgmlType::Q8_0),
        6 => Ok(GgmlType::Q5_0),
        12 => Ok(GgmlType::Q4K),
        14 => Ok(GgmlType::Q6K),
        30 => Ok(GgmlType::Bf16),
        _ => Err(Error::unsupported(format!("GGUF tensor type {id}"))),
    }
}

#[derive(Debug)]
pub(crate) struct GgufTensor {
    pub(super) shape: Vec<usize>,
    pub(super) kind: GgmlType,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

impl GgufTensor {
    pub(crate) fn kind(&self) -> GgmlType {
        self.kind
    }

    pub(super) fn expert_bytes(&self) -> Result<u64> {
        if self.shape.len() != 3 {
            return Err(Error::invalid("expected a rank-three GGUF expert tensor"));
        }
        self.kind
            .row_bytes_u64(self.shape[0] as u64)
            .and_then(|row| row.checked_mul(self.shape[1] as u64))
            .ok_or_else(|| Error::invalid("GGUF expert slice size overflow"))
    }
}
