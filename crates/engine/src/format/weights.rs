//! Encoded weight geometry shared by catalog validation and native devices.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WeightType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q5_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
    Iq3Xxs,
    Iq3S,
    Nvfp4,
}

impl WeightType {
    /// Validate stored values and block scales before device-specific packing.
    pub(crate) fn validate(self, bytes: &[u8]) -> crate::Result<()> {
        let (_, size) = self.block();
        if !bytes.len().is_multiple_of(size) {
            return Err(crate::Error::invalid(format!(
                "invalid {self:?} weight block"
            )));
        }
        let ok = match self {
            Self::Bf16 => all_swar_u16_finite(bytes, 0x7f80_7f80_7f80_7f80, 0x0080_0080_0080_0080),
            Self::F16 => all_swar_u16_finite(bytes, 0x7c00_7c00_7c00_7c00, 0x0400_0400_0400_0400),
            _ => {
                let half_finite = |b: &[u8], at: usize| b[at + 1] & 0x7c != 0x7c;
                bytes.chunks_exact(size).all(|b| match self {
                    Self::F32 => {
                        f32::from_le_bytes(b.try_into().expect("four-byte F32 block")).is_finite()
                    }
                    Self::Q8_0 | Self::Q5_0 => half_finite(b, 0),
                    Self::Q4K | Self::Q5K => half_finite(b, 0) && half_finite(b, 2),
                    Self::Q6K => half_finite(b, 208),
                    Self::Iq4Nl | Self::Iq4Xs | Self::Iq3Xxs | Self::Iq3S => half_finite(b, 0),
                    Self::Nvfp4 => b[0..4].iter().all(|&scale| scale < 0x7f),
                    Self::Bf16 | Self::F16 => unreachable!(),
                })
            }
        };
        if !ok {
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
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q5_0 => (32, 22),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq4Nl => (32, 18),
            Self::Iq4Xs => (256, 136),
            Self::Iq3Xxs => (256, 98),
            Self::Iq3S => (256, 110),
            Self::Nvfp4 => (64, 36),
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

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn matrix_bytes(self, columns: usize, rows: usize) -> crate::Result<usize> {
        self.row_bytes(columns)
            .and_then(|row| row.checked_mul(rows))
            .ok_or_else(|| crate::Error::invalid("matrix byte size overflow or misaligned columns"))
    }
}

/// SWAR finiteness check for packed little-endian 16-bit floats (BF16 or F16).
/// Every 16-bit lane checks `(lane & exp_mask) != exp_mask` via `(lane & exp_mask) + lsb`
/// carrying into bit 15 if and only if all exponent bits are 1.
fn all_swar_u16_finite(bytes: &[u8], exp_mask: u64, exp_lsb: u64) -> bool {
    const SIGN_BITS: u64 = 0x8000_8000_8000_8000;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
        if (((w & exp_mask) + exp_lsb) & SIGN_BITS) != 0 {
            return false;
        }
    }
    let lane_mask = exp_mask as u16;
    chunks
        .remainder()
        .chunks_exact(2)
        .all(|b| u16::from_le_bytes([b[0], b[1]]) & lane_mask != lane_mask)
}

#[cfg(test)]
mod tests {
    use super::WeightType;

    #[test]
    fn swar_bf16_and_f16_validation_matches_lane_checks() {
        let valid_bf16: Vec<u8> = [0x0000_u16, 0x3f80, 0xbf80, 0x7f7f, 0xff7f]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(WeightType::Bf16.validate(&valid_bf16).is_ok());
        for bad in [0x7f80_u16, 0xff80, 0x7fc0, 0xffff] {
            for pos in 0..5 {
                let mut buf = valid_bf16.clone();
                buf[pos * 2..pos * 2 + 2].copy_from_slice(&bad.to_le_bytes());
                assert!(WeightType::Bf16.validate(&buf).is_err());
            }
        }
        let valid_f16: Vec<u8> = [0x0000_u16, 0x3c00, 0x7bff, 0xfbff, 0x8000]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(WeightType::F16.validate(&valid_f16).is_ok());
        for bad in [0x7c00_u16, 0xfc00, 0x7e00, 0xffff] {
            let mut buf = valid_f16.clone();
            buf[2..4].copy_from_slice(&bad.to_le_bytes());
            assert!(WeightType::F16.validate(&buf).is_err());
        }
    }

    #[test]
    fn iq_weight_validation_rejects_truncation_and_non_finite_scales() {
        for (kind, elems, size) in [
            (WeightType::Iq4Nl, 32, 18),
            (WeightType::Iq4Xs, 256, 136),
            (WeightType::Iq3Xxs, 256, 98),
            (WeightType::Iq3S, 256, 110),
        ] {
            assert_eq!(kind.block(), (elems, size));
            assert_eq!(kind.row_bytes(elems), Some(size));
            assert_eq!(kind.row_bytes(elems - 1), None);
            let mut block = vec![0_u8; size];
            block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            assert!(kind.validate(&block).is_ok());
            assert!(kind.validate(&block[..size - 1]).is_err());
            for bad in [0x7c00_u16, 0xfc00, 0x7e00, 0xffff] {
                let mut corrupted = block.clone();
                corrupted[0..2].copy_from_slice(&bad.to_le_bytes());
                assert!(kind.validate(&corrupted).is_err());
            }
        }
    }

    #[test]
    fn nvfp4_validation_rejects_truncation_misalignment_and_invalid_ue4m3_scales() {
        let kind = WeightType::Nvfp4;
        assert_eq!(kind.block(), (64, 36));
        assert_eq!(kind.row_bytes(64), Some(36));
        assert_eq!(kind.row_bytes(128), Some(72));
        assert_eq!(kind.row_bytes(63), None);
        assert_eq!(kind.row_bytes(32), None);
        assert!(kind.matrix_bytes(64, usize::MAX).is_err());

        let mut valid = vec![0_u8; 36];
        valid[0..4].copy_from_slice(&[0x00, 0x38, 0x60, 0x7e]);
        assert!(kind.validate(&valid).is_ok());
        assert!(kind.validate(&valid[..35]).is_err());
        assert!(kind.validate(&valid[..1]).is_err());

        for bad_scale in [0x7f_u8, 0x80, 0xbf, 0xff] {
            for pos in 0..4 {
                let mut corrupted = valid.clone();
                corrupted[pos] = bad_scale;
                assert!(
                    kind.validate(&corrupted).is_err(),
                    "expected rejection for scale {bad_scale:#x} at sub-block {pos}"
                );
            }
        }
    }
}
