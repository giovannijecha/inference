//! Scalar decoding of validated weight rows in storage order.

pub(crate) mod iq;
pub(crate) mod nvfp4;

use super::weights::WeightType;

pub(crate) fn f32_at(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes.try_into().expect("four bytes per F32 value"))
}

pub(crate) fn half(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exponent = (u32::from(bits) >> 10) & 31;
    let mantissa = u32::from(bits) & 1023;
    match exponent {
        0 if mantissa != 0 => {
            let value = mantissa as f32 * (1.0 / 16_777_216.0);
            f32::from_bits(sign | value.to_bits())
        }
        0 => f32::from_bits(sign),
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

#[inline]
fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn bfloat(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(word(bytes, 0)) << 16)
}

fn q5(block: &[u8], emit: &mut impl FnMut(f32)) {
    let scale = half(word(block, 0));
    let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
    for i in 0..32 {
        let low = (block[6 + i % 16] >> (4 * (i / 16))) & 15;
        let code = u32::from(low) | (((high >> i) & 1) << 4);
        emit(scale * (code as i32 - 16) as f32);
    }
}

fn q4k(block: &[u8], emit: &mut impl FnMut(f32)) {
    let unit = half(word(block, 0));
    let offset_unit = half(word(block, 2));
    let factors = &block[4..16];
    for g in 0..8 {
        let lane = g % 4;
        let (slope, offset) = if g < 4 {
            (factors[lane] & 63, factors[4 + lane] & 63)
        } else {
            let extra = factors[8 + lane];
            (
                ((factors[lane] >> 6) << 4) | (extra & 15),
                ((factors[4 + lane] >> 6) << 4) | (extra >> 4),
            )
        };
        let scale = unit * f32::from(slope);
        let min = offset_unit * f32::from(offset);
        let start = 16 + (g / 2) * 32;
        for &pair in &block[start..start + 32] {
            let code = (pair >> (4 * (g % 2))) & 15;
            emit(scale * f32::from(code) - min);
        }
    }
}

fn q5k(block: &[u8], emit: &mut impl FnMut(f32)) {
    let unit = half(word(block, 0));
    let offset_unit = half(word(block, 2));
    let factors = &block[4..16];
    let qh = &block[16..48];
    for g in 0..8 {
        let lane = g % 4;
        let (slope, offset) = if g < 4 {
            (factors[lane] & 63, factors[4 + lane] & 63)
        } else {
            let extra = factors[8 + lane];
            (
                ((factors[lane] >> 6) << 4) | (extra & 15),
                ((factors[4 + lane] >> 6) << 4) | (extra >> 4),
            )
        };
        let scale = unit * f32::from(slope);
        let min = offset_unit * f32::from(offset);
        let start = 48 + (g / 2) * 32;
        for (j, &pair) in block[start..start + 32].iter().enumerate() {
            let low = (pair >> (4 * (g % 2))) & 15;
            let high = (qh[j] >> g) & 1;
            let code = low | (high << 4);
            emit(scale * f32::from(code) - min);
        }
    }
}

fn q6k(block: &[u8], emit: &mut impl FnMut(f32)) {
    let unit = half(word(block, 208));
    for group in 0..8 {
        let plane = group % 4;
        let low_start = (group / 4) * 64 + (plane % 2) * 32;
        let high_start = 128 + (group / 4) * 32;
        for part in 0..2 {
            let scale = unit * f32::from(block[192 + group * 2 + part] as i8);
            for j in part * 16..(part + 1) * 16 {
                let low = (block[low_start + j] >> (4 * (plane / 2))) & 15;
                let high = (block[high_start + j] >> (2 * plane)) & 3;
                let signed = (low | (high << 4)) as i32 - 32;
                emit(scale * signed as f32);
            }
        }
    }
}

pub(crate) fn visit(kind: WeightType, row: &[u8], mut emit: impl FnMut(f32)) {
    match kind {
        WeightType::F16 => row.chunks_exact(2).for_each(|b| emit(half(word(b, 0)))),
        WeightType::Bf16 => row.chunks_exact(2).for_each(|b| emit(bfloat(b))),
        WeightType::Q5_0 => row.chunks_exact(22).for_each(|b| q5(b, &mut emit)),
        WeightType::Q4K => row.chunks_exact(144).for_each(|b| q4k(b, &mut emit)),
        WeightType::Q5K => row.chunks_exact(176).for_each(|b| q5k(b, &mut emit)),
        WeightType::Q6K => row.chunks_exact(210).for_each(|b| q6k(b, &mut emit)),
        WeightType::Iq4Nl => row.chunks_exact(18).for_each(|b| iq::iq4_nl(b, &mut emit)),
        WeightType::Iq4Xs => row.chunks_exact(136).for_each(|b| iq::iq4_xs(b, &mut emit)),
        WeightType::Iq3Xxs => row.chunks_exact(98).for_each(|b| iq::iq3_xxs(b, &mut emit)),
        WeightType::Iq3S => row.chunks_exact(110).for_each(|b| iq::iq3_s(b, &mut emit)),
        WeightType::Nvfp4 => row
            .chunks_exact(36)
            .for_each(|b| nvfp4::decode_block(b, &mut emit)),
        _ => unreachable!(),
    }
}

pub(crate) fn read_row(kind: WeightType, raw: &[u8], dst: &mut [f32]) {
    match kind {
        WeightType::F32 => {
            for (d, b) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32_at(b);
            }
        }
        WeightType::Q8_0 => {
            for (vals, blk) in dst.chunks_exact_mut(32).zip(raw.chunks_exact(34)) {
                let scale = half(u16::from_le_bytes([blk[0], blk[1]]));
                for (d, &w) in vals.iter_mut().zip(&blk[2..]) {
                    *d = scale * f32::from(w as i8);
                }
            }
        }
        other => {
            let mut dst = dst.iter_mut();
            visit(other, raw, |w| {
                *dst.next().expect("validated row width") = w
            });
        }
    }
}
