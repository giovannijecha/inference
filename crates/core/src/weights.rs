//! Encoded weight geometry shared by catalog validation and native devices.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WeightType {
    F32,
    Bf16,
    Q8_0,
    Q5_0,
    Q4K,
    Q6K,
}

impl WeightType {
    /// Validate stored values and block scales before device-specific packing.
    pub(crate) fn validate(self, bytes: &[u8]) -> crate::Result<()> {
        let (_, size) = self.block();
        let mut blocks = bytes.chunks_exact(size);
        let half_finite = |b: &[u8], at: usize| b[at + 1] & 0x7c != 0x7c;
        if !blocks.remainder().is_empty()
            || !blocks.all(|b| match self {
                Self::F32 => {
                    f32::from_le_bytes(b.try_into().expect("four-byte F32 block")).is_finite()
                }
                Self::Bf16 => u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80,
                Self::Q8_0 | Self::Q5_0 => half_finite(b, 0),
                Self::Q4K => half_finite(b, 0) && half_finite(b, 2),
                Self::Q6K => half_finite(b, 208),
            })
        {
            return Err(crate::Error::invalid(format!(
                "invalid {self:?} weight block"
            )));
        }
        Ok(())
    }

    /// Number of coefficients and number of stored bytes in one whole block.
    pub(crate) const fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q5_0 => (32, 22),
            Self::Q4K => (256, 144),
            Self::Q6K => (256, 210),
        }
    }

    pub(crate) fn row_bytes_u64(self, columns: u64) -> Option<u64> {
        let (values, bytes) = self.block();
        columns
            .is_multiple_of(values as u64)
            .then(|| columns / values as u64)?
            .checked_mul(bytes as u64)
    }

    pub(crate) fn row_bytes(self, columns: usize) -> Option<usize> {
        usize::try_from(self.row_bytes_u64(columns as u64)?).ok()
    }
}
