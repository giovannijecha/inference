//! Scalar decoder for `GGML_TYPE_NVFP4` (type 40).
//!
//! Each 36-byte block encodes 64 values across 4 sub-blocks of 16 elements:
//! - `block[0..4]`: 4 unsigned E4M3FN (`UE4M3`) sub-block scales `d[s]`.
//! - `block[4..36]`: 32 packed FP4 E2M1 nibble bytes (`8` bytes per sub-block `s`).
//!   Within sub-block `s` (`0..4`), byte `qs[s * 8 + j]` (`j = 0..8`) stores:
//!   - low nibble (`& 0x0f`): element `s * 16 + j`
//!   - high nibble (`>> 4`): element `s * 16 + 8 + j`

/// Exact 16-entry FP4 E2M1 value table.
pub(crate) const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes one `UE4M3` scale byte into `f32`, matching GGML `block_nvfp4`.
#[inline]
pub(crate) fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = u32::from((x >> 3) & 0x0f);
    let m = u32::from(x & 0x07);
    if e == 0 {
        (m as f32) * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// Emits all 64 coefficients of one `NVFP4` block in ascending column order.
pub(crate) fn decode_block(block: &[u8], emit: &mut impl FnMut(f32)) {
    let qs = &block[4..36];
    for sub in 0..4 {
        let d = ue4m3_to_f32(block[sub]);
        let sub_qs = &qs[sub * 8..sub * 8 + 8];
        for &byte in sub_qs {
            emit(d * FP4_E2M1[usize::from(byte & 0x0f)]);
        }
        for &byte in sub_qs {
            emit(d * FP4_E2M1[usize::from(byte >> 4)]);
        }
    }
}
