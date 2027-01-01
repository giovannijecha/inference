//! Eight output rows share each activation broadcast. The original block
//! bytes are transposed across rows, so K encodings retain their bit width.

use super::packed::LANES;
use crate::{Error, Result, ops::WeightType};
use std::arch::x86_64::*;

pub(in crate::cpu) struct PackedQuant {
    kind: WeightType,
    pub(in crate::cpu) rows: usize,
    pub(in crate::cpu) columns: usize,
    row_bytes: usize,
    data: Vec<u8>,
}

impl PackedQuant {
    pub(in crate::cpu) fn new(
        kind: WeightType,
        columns: usize,
        rows: usize,
        raw: &[u8],
    ) -> Result<Self> {
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("quantized row width"))?;
        let len = rows
            .div_ceil(LANES)
            .checked_mul(LANES)
            .and_then(|n| n.checked_mul(row_bytes))
            .ok_or_else(|| Error::invalid("quantized packing size"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| Error::invalid("could not reserve packed quantized weights"))?;
        data.resize(len, 0);
        for (group, packed) in data.chunks_exact_mut(row_bytes * LANES).enumerate() {
            let first = group * LANES;
            let lanes = (rows - first).min(LANES);
            for (lane, row) in raw[first * row_bytes..][..lanes * row_bytes]
                .chunks_exact(row_bytes)
                .enumerate()
            {
                for (tile, &byte) in packed.chunks_exact_mut(LANES).zip(row) {
                    tile[lane] = byte;
                }
            }
        }
        Ok(Self {
            kind,
            rows,
            columns,
            row_bytes,
            data,
        })
    }

    pub(in crate::cpu) fn read_row(&self, row: usize, dst: &mut [f32]) {
        let (values, size) = self.kind.block();
        let start = (row / LANES) * self.row_bytes * LANES;
        let group = &self.data[start..start + self.row_bytes * LANES];
        let mut raw = [0; 210];
        for (block, out) in group
            .chunks_exact(size * LANES)
            .zip(dst.chunks_exact_mut(values))
        {
            let raw = &mut raw[..size];
            for (byte, field) in raw.iter_mut().zip(block.chunks_exact(LANES)) {
                *byte = field[row % LANES];
            }
            crate::format::decode::read_row(self.kind, raw, out);
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(in crate::cpu) unsafe fn project(&self, input: &[f32], output: &mut [f32]) {
        // SAFETY: the calling Matrix validated both complete token-major spans.
        unsafe { self.project_groups(input, output.as_mut_ptr(), 0, self.rows.div_ceil(LANES)) };
    }

    /// Each worker owns a disjoint interval of row groups in every output token.
    #[target_feature(enable = "avx2,f16c")]
    pub(in crate::cpu) unsafe fn project_groups(
        &self,
        input: &[f32],
        out: *mut f32,
        first: usize,
        end: usize,
    ) {
        let count = input.len() / self.columns;
        for g in first..end {
            let offset = g * LANES * self.row_bytes;
            let encoded = &self.data[offset..offset + LANES * self.row_bytes];
            let mut first_token = 0;
            while first_token + 8 <= count {
                unsafe { self.tile::<8>(encoded, g, input, out, first_token) };
                first_token += 8;
            }
            if first_token + 4 <= count {
                unsafe { self.tile::<4>(encoded, g, input, out, first_token) };
                first_token += 4;
            }
            if first_token + 2 <= count {
                unsafe { self.tile::<2>(encoded, g, input, out, first_token) };
                first_token += 2;
            }
            if first_token < count {
                unsafe { self.tile::<1>(encoded, g, input, out, first_token) };
            }
        }
    }

    /// Keep a register accumulator for each real token. Every original weight
    /// is decoded once for the tile, including signed scales and packed minima.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn tile<const N: usize>(
        &self,
        encoded: &[u8],
        group: usize,
        input: &[f32],
        out: *mut f32,
        first: usize,
    ) {
        let (values, size) = self.kind.block();
        let mut sums = [_mm256_setzero_ps(); N];
        for (index, block) in encoded.chunks_exact(size * LANES).enumerate() {
            let x: [&[f32]; N] = std::array::from_fn(|t| {
                let start = (first + t) * self.columns + index * values;
                &input[start..start + values]
            });
            match self.kind {
                WeightType::F16 => add_product(&mut sums, &x, 0, scale(block, 0)),
                WeightType::Bf16 => {
                    let words = _mm_unpacklo_epi8(field(block, 0), field(block, 1));
                    let bits = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words));
                    add_product(&mut sums, &x, 0, _mm256_castsi256_ps(bits));
                }
                WeightType::Q5_0 => q5(block, &x, &mut sums),
                WeightType::Q4K => q4(block, &x, &mut sums),
                WeightType::Q5K => q5k(block, &x, &mut sums),
                WeightType::Q6K => q6(block, &x, &mut sums),
                _ => unreachable!("unsupported packed CPU encoding"),
            }
        }
        let n = (self.rows - group * LANES).min(LANES);
        for (t, sum) in sums.into_iter().enumerate() {
            // SAFETY: this worker owns the group's valid output rows for every token.
            let target = unsafe { out.add((first + t) * self.rows + group * LANES) };
            if n == LANES {
                unsafe { _mm256_storeu_ps(target, sum) };
            } else {
                let mut tail = [0.0; LANES];
                unsafe {
                    _mm256_storeu_ps(tail.as_mut_ptr(), sum);
                    std::ptr::copy_nonoverlapping(tail.as_ptr(), target, n);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn field(block: &[u8], index: usize) -> __m128i {
    let bytes = &block[index * LANES..][..LANES];
    // SAFETY: each transposed field contains exactly eight unaligned bytes.
    unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn bits(block: &[u8], index: usize, shift: usize, mask: i32) -> __m256i {
    let a = _mm256_cvtepu8_epi32(field(block, index));
    _mm256_and_si256(
        _mm256_srl_epi32(a, _mm_cvtsi32_si128(shift as i32)),
        _mm256_set1_epi32(mask),
    )
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn scale(block: &[u8], index: usize) -> __m256 {
    let halves = _mm_unpacklo_epi8(field(block, index), field(block, index + 1));
    _mm256_cvtph_ps(halves)
}

#[inline]
#[target_feature(enable = "avx2")]
fn extend(low: __m256i, high: __m256i) -> __m256i {
    _mm256_or_si256(low, _mm256_slli_epi32::<4>(high))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q5<const N: usize>(b: &[u8], x: &[&[f32]; N], sums: &mut [__m256; N]) {
    let d = scale(b, 0);
    for i in 0..32 {
        let low = bits(b, 6 + i % 16, 4 * (i / 16), 15);
        let high = bits(b, 2 + i / 8, i % 8, 1);
        let code = _mm256_sub_epi32(extend(low, high), _mm256_set1_epi32(16));
        let weight = _mm256_mul_ps(d, _mm256_cvtepi32_ps(code));
        add_product(sums, x, i, weight);
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q4<const N: usize>(b: &[u8], x: &[&[f32]; N], sums: &mut [__m256; N]) {
    let d = scale(b, 0);
    let m = scale(b, 2);
    for g in 0..8 {
        let k = g % 4;
        let (slope, offset) = if g < 4 {
            (bits(b, 4 + k, 0, 63), bits(b, 8 + k, 0, 63))
        } else {
            (
                extend(bits(b, 12 + k, 0, 15), bits(b, 4 + k, 6, 3)),
                extend(bits(b, 12 + k, 4, 15), bits(b, 8 + k, 6, 3)),
            )
        };
        let a = _mm256_mul_ps(d, _mm256_cvtepi32_ps(slope));
        let z = _mm256_mul_ps(m, _mm256_cvtepi32_ps(offset));
        for j in 0..32 {
            let q = bits(b, 16 + 32 * (g / 2) + j, 4 * (g % 2), 15);
            let w = _mm256_sub_ps(_mm256_mul_ps(a, _mm256_cvtepi32_ps(q)), z);
            add_product(sums, x, g * 32 + j, w);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q5k<const N: usize>(b: &[u8], x: &[&[f32]; N], sums: &mut [__m256; N]) {
    let d = scale(b, 0);
    let m = scale(b, 2);
    for g in 0..8 {
        let k = g % 4;
        let (slope, offset) = if g < 4 {
            (bits(b, 4 + k, 0, 63), bits(b, 8 + k, 0, 63))
        } else {
            (
                extend(bits(b, 12 + k, 0, 15), bits(b, 4 + k, 6, 3)),
                extend(bits(b, 12 + k, 4, 15), bits(b, 8 + k, 6, 3)),
            )
        };
        let a = _mm256_mul_ps(d, _mm256_cvtepi32_ps(slope));
        let z = _mm256_mul_ps(m, _mm256_cvtepi32_ps(offset));
        for j in 0..32 {
            let low = bits(b, 48 + 32 * (g / 2) + j, 4 * (g % 2), 15);
            let high = bits(b, 16 + j, g, 1);
            let q = extend(low, high);
            let w = _mm256_sub_ps(_mm256_mul_ps(a, _mm256_cvtepi32_ps(q)), z);
            add_product(sums, x, g * 32 + j, w);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q6<const N: usize>(b: &[u8], x: &[&[f32]; N], sums: &mut [__m256; N]) {
    let d = scale(b, 208);
    for sub in 0..16 {
        let g = sub / 2;
        let plane = g % 4;
        let s = _mm256_cvtepi8_epi32(field(b, 192 + sub));
        let a = _mm256_mul_ps(d, _mm256_cvtepi32_ps(s));
        for i in 0..16 {
            let j = i + 16 * (sub % 2);
            let low = bits(b, 64 * (g / 4) + (plane % 2) * 32 + j, 4 * (plane / 2), 15);
            let high = bits(b, 128 + 32 * (g / 4) + j, 2 * plane, 3);
            let q = _mm256_sub_epi32(extend(low, high), _mm256_set1_epi32(32));
            let w = _mm256_mul_ps(a, _mm256_cvtepi32_ps(q));
            add_product(sums, x, sub * 16 + i, w);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn add_product<const N: usize>(
    sums: &mut [__m256; N],
    rows: &[&[f32]; N],
    i: usize,
    weight: __m256,
) {
    for (sum, row) in sums.iter_mut().zip(rows) {
        *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weight, _mm256_set1_ps(row[i])));
    }
}
