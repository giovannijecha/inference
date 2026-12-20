//! Pack eight original Q8_0 rows into adjacent columns at load time.

use super::{LANES, Q8_BYTES, WeightBlock};
use std::arch::x86_64::*;

/// SSE2 is a baseline feature on x86-64. The two scale bytes precede
/// the 32 signed coefficients in each source row.
pub(super) fn columns(rows: [&[u8; Q8_BYTES]; LANES], output: &mut WeightBlock) {
    for half in 0..2 {
        // SAFETY: each complete block has 16 bytes at offset 2 or 18. The
        // resulting eight pairs of columns occupy exactly 128 output bytes.
        unsafe {
            let r = rows.map(|row| _mm_loadu_si128(row.as_ptr().add(2 + half * 16).cast()));
            let low = std::array::from_fn(|i| _mm_unpacklo_epi8(r[i * 2], r[i * 2 + 1]));
            let high = std::array::from_fn(|i| _mm_unpackhi_epi8(r[i * 2], r[i * 2 + 1]));
            let out = output.0.as_mut_ptr().add(half * 128);
            eight_columns(low, out);
            eight_columns(high, out.add(64));
        }
    }
}

#[inline]
unsafe fn eight_columns(pairs: [__m128i; 4], out: *mut u8) {
    // SAFETY: caller provides a distinct 64-byte region. Interleave row
    // pairs into groups of four and then complete eight-row columns.
    unsafe {
        let a = _mm_unpacklo_epi16(pairs[0], pairs[1]);
        let b = _mm_unpacklo_epi16(pairs[2], pairs[3]);
        let c = _mm_unpackhi_epi16(pairs[0], pairs[1]);
        let d = _mm_unpackhi_epi16(pairs[2], pairs[3]);
        _mm_storeu_si128(out.cast(), _mm_unpacklo_epi32(a, b));
        _mm_storeu_si128(out.add(16).cast(), _mm_unpackhi_epi32(a, b));
        _mm_storeu_si128(out.add(32).cast(), _mm_unpacklo_epi32(c, d));
        _mm_storeu_si128(out.add(48).cast(), _mm_unpackhi_epi32(c, d));
    }
}
