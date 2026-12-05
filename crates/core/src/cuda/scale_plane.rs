//! Lossless Q8_0 scale plane for 16-row CUDA weight tiles.

use crate::{Error, Result};

const ROWS_PER_TILE: usize = 16;
const Q8_BLOCK_BYTES: usize = 34;
const HEADER_BYTES: usize = 16;
const DICTIONARY_LIMIT: usize = 1024;

/// Encodes one row-major GGUF Q8_0 matrix without changing any F16 scale bits.
/// Tiles run in row-group order, then 32-column block order, then 16 row lanes.
/// The first u32 selects raw F16 (0) or 10-bit dictionary indices (1); the
/// remaining 12 header bytes are zero. Each index tile has 16 low bytes and
/// one u32 of high two-bit fields. The dictionary follows all index tiles.
pub(super) fn encode_scales(encoded: &[u8], columns: usize, rows: usize) -> Result<Vec<u8>> {
    if columns == 0 || !columns.is_multiple_of(32) || rows == 0 {
        return Err(Error::invalid("Q8_0 scale plane shape"));
    }
    let blocks = columns / 32;
    let expected = rows
        .checked_mul(blocks)
        .and_then(|count| count.checked_mul(Q8_BLOCK_BYTES))
        .ok_or_else(|| Error::invalid("Q8_0 scale plane size overflow"))?;
    if encoded.len() != expected {
        return Err(Error::invalid("Q8_0 scale plane byte count"));
    }
    let row_groups = rows.div_ceil(ROWS_PER_TILE);
    let tiles = row_groups
        .checked_mul(blocks)
        .ok_or_else(|| Error::invalid("Q8_0 scale plane tile overflow"))?;

    // Encounter order is the original row-major block order, followed by
    // padding zero if needed. A direct half-bit table avoids hashing every
    // one of the millions of scales during model load.
    let mut codes = vec![u16::MAX; 1 << 16];
    let mut dictionary = Vec::<u16>::new();
    for block in encoded.chunks_exact(Q8_BLOCK_BYTES) {
        if !insert_scale(
            u16::from_le_bytes([block[0], block[1]]),
            &mut codes,
            &mut dictionary,
        ) {
            break;
        }
    }
    if dictionary.len() <= DICTIONARY_LIMIT
        && !rows.is_multiple_of(ROWS_PER_TILE)
        && !insert_scale(0, &mut codes, &mut dictionary)
    {
        return raw_plane(encoded, rows, blocks, tiles);
    }
    if dictionary.len() > DICTIONARY_LIMIT {
        return raw_plane(encoded, rows, blocks, tiles);
    }

    let index_bytes = tiles
        .checked_mul(20)
        .ok_or_else(|| Error::invalid("Q8_0 index plane overflow"))?;
    let dictionary_bytes = dictionary
        .len()
        .checked_mul(2)
        .and_then(|len| len.checked_add(3))
        .map(|len| len & !3)
        .ok_or_else(|| Error::invalid("Q8_0 dictionary overflow"))?;
    let total = HEADER_BYTES
        .checked_add(index_bytes)
        .and_then(|len| len.checked_add(dictionary_bytes))
        .ok_or_else(|| Error::invalid("Q8_0 scale plane overflow"))?;
    let mut plane = zeroed(total)?;
    plane[..4].copy_from_slice(&1_u32.to_le_bytes());
    for group in 0..row_groups {
        for block in 0..blocks {
            let tile = group * blocks + block;
            let start = HEADER_BYTES + tile * 20;
            let mut high = 0_u32;
            for lane in 0..ROWS_PER_TILE {
                let row = group * ROWS_PER_TILE + lane;
                let scale = if row < rows {
                    scale_at(encoded, row, block, blocks)
                } else {
                    0
                };
                let code = u32::from(codes[scale as usize]);
                plane[start + lane] = code as u8;
                high |= (code >> 8) << (lane * 2);
            }
            plane[start + 16..start + 20].copy_from_slice(&high.to_le_bytes());
        }
    }
    for (index, scale) in dictionary.into_iter().enumerate() {
        let start = HEADER_BYTES + index_bytes + index * 2;
        plane[start..start + 2].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(plane)
}

fn insert_scale(scale: u16, codes: &mut [u16], dictionary: &mut Vec<u16>) -> bool {
    if codes[scale as usize] != u16::MAX {
        return true;
    }
    if dictionary.len() == DICTIONARY_LIMIT {
        // The extra entry marks raw fallback without constructing a huge map.
        dictionary.push(scale);
        return false;
    }
    let code = dictionary.len() as u16;
    dictionary.push(scale);
    codes[scale as usize] = code;
    true
}

fn raw_plane(encoded: &[u8], rows: usize, blocks: usize, tiles: usize) -> Result<Vec<u8>> {
    let total = tiles
        .checked_mul(32)
        .and_then(|len| len.checked_add(HEADER_BYTES))
        .ok_or_else(|| Error::invalid("Q8_0 raw scale plane overflow"))?;
    let mut plane = zeroed(total)?;
    for tile in 0..tiles {
        let group = tile / blocks;
        let block = tile % blocks;
        for lane in 0..ROWS_PER_TILE {
            let row = group * ROWS_PER_TILE + lane;
            let scale = if row < rows {
                scale_at(encoded, row, block, blocks)
            } else {
                0
            };
            let start = HEADER_BYTES + tile * 32 + lane * 2;
            plane[start..start + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    Ok(plane)
}

fn scale_at(encoded: &[u8], row: usize, block: usize, blocks: usize) -> u16 {
    let start = (row * blocks + block) * Q8_BLOCK_BYTES;
    u16::from_le_bytes([encoded[start], encoded[start + 1]])
}

fn zeroed(len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::invalid("could not allocate Q8_0 scale plane"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(columns: usize, rows: usize, mut scale: impl FnMut(usize, usize) -> u16) -> Vec<u8> {
        let blocks = columns / 32;
        let mut bytes = vec![0_u8; rows * blocks * Q8_BLOCK_BYTES];
        for row in 0..rows {
            for block in 0..blocks {
                let start = (row * blocks + block) * Q8_BLOCK_BYTES;
                bytes[start..start + 2].copy_from_slice(&scale(row, block).to_le_bytes());
            }
        }
        bytes
    }

    fn decoded(plane: &[u8], columns: usize, rows: usize) -> Vec<u16> {
        let blocks = columns / 32;
        let tiles = rows.div_ceil(16) * blocks;
        assert_eq!(&plane[4..16], &[0; 12]);
        let kind = u32::from_le_bytes(plane[..4].try_into().unwrap());
        let tile_bytes = if kind == 0 { 32 } else { 20 };
        let mut scales = Vec::new();
        for tile in 0..tiles {
            let start = HEADER_BYTES + tile * tile_bytes;
            for lane in 0..16 {
                let bits = if kind == 0 {
                    u16::from_le_bytes(
                        plane[start + lane * 2..start + lane * 2 + 2]
                            .try_into()
                            .unwrap(),
                    )
                } else {
                    let high =
                        u32::from_le_bytes(plane[start + 16..start + 20].try_into().unwrap());
                    let code = u32::from(plane[start + lane]) | (((high >> (lane * 2)) & 3) << 8);
                    let offset = HEADER_BYTES + tiles * 20 + code as usize * 2;
                    u16::from_le_bytes(plane[offset..offset + 2].try_into().unwrap())
                };
                scales.push(bits);
            }
        }
        scales
    }

    #[test]
    fn dictionary_roundtrips_all_half_patterns_and_padding() {
        let patterns = [0, 0x8000, 0x7e01, 0xfe01, 0x7c00, 0xfc00, 0xffff, 0x3555];
        let input = encoded(64, 17, |row, block| {
            patterns[(row * 2 + block) % patterns.len()]
        });
        let plane = encode_scales(&input, 64, 17).unwrap();
        assert_eq!(u32::from_le_bytes(plane[..4].try_into().unwrap()), 1);
        assert_eq!(plane, encode_scales(&input, 64, 17).unwrap());
        let output = decoded(&plane, 64, 17);
        for group in 0..2 {
            for block in 0..2 {
                for lane in 0..16 {
                    let row = group * 16 + lane;
                    let actual = output[(group * 2 + block) * 16 + lane];
                    let expected = if row < 17 {
                        scale_at(&input, row, block, 2)
                    } else {
                        0
                    };
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn raw_fallback_roundtrips_more_than_1024_distinct_scales() {
        let input = encoded(32, 1025, |row, _| (row + 1) as u16);
        let plane = encode_scales(&input, 32, 1025).unwrap();
        assert_eq!(u32::from_le_bytes(plane[..4].try_into().unwrap()), 0);
        assert_eq!(plane.len(), HEADER_BYTES + 1025_usize.div_ceil(16) * 32);
        let output = decoded(&plane, 32, 1025);
        for row in 0..1025 {
            assert_eq!(output[row / 16 * 16 + row % 16], (row + 1) as u16);
        }
        assert_eq!(*output.last().unwrap(), 0);
    }

    #[test]
    fn highest_dictionary_code_and_padding_overflow_are_checked() {
        let input = encoded(32, 1024, |row, _| (row + 1) as u16);
        let plane = encode_scales(&input, 32, 1024).unwrap();
        assert_eq!(u32::from_le_bytes(plane[..4].try_into().unwrap()), 1);
        for (row, &scale) in decoded(&plane, 32, 1024).iter().enumerate() {
            assert_eq!(scale, (row + 1) as u16);
        }
        let input = encoded(32, 1025, |row, _| (row % 1024 + 1) as u16);
        let plane = encode_scales(&input, 32, 1025).unwrap();
        // The extra padded rows need a zero dictionary entry.
        assert_eq!(u32::from_le_bytes(plane[..4].try_into().unwrap()), 0);
    }

    #[test]
    fn rejects_bad_shapes_lengths_and_overflow() {
        let input = encoded(32, 1, |_, _| 3);
        for (columns, rows, bytes) in [
            (0, 1, input.as_slice()),
            (31, 1, input.as_slice()),
            (32, 0, input.as_slice()),
            (64, 1, input.as_slice()),
            (usize::MAX - 31, 2, input.as_slice()),
        ] {
            assert!(encode_scales(bytes, columns, rows).is_err());
        }
    }
}
