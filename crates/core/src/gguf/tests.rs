use super::*;

fn file(tensors: &[(&str, u64, u32, u64)], data_bytes: usize) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    for (name, columns, kind, offset) in tensors {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend(columns.to_le_bytes());
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32) + data_bytes, 0);
    bytes
}

fn read(bytes: &[u8]) -> Result<Catalog> {
    Catalog::read(bytes, bytes.len() as u64)
}

#[test]
fn tensor_offsets_are_relative_to_the_aligned_data_start() {
    let bytes = file(&[("a", 32, 0, 0), ("b", 32, 8, 128)], 162);
    let catalog = read(&bytes).unwrap();
    assert_eq!(catalog.tensors["a"].offset, bytes.len() as u64 - 162);
    assert_eq!(catalog.tensors["b"].offset, bytes.len() as u64 - 34);
}

#[test]
fn tensor_ranges_cannot_overlap_or_overflow() {
    for (tensors, message) in [
        ([("a", 32, 0, 0), ("b", 32, 0, 32)], "overlapping"),
        ([("a", 32, 0, 0), ("b", 32, 0, u64::MAX - 31)], "overflow"),
        ([("a", 32, 0, 0), ("b", 32, 0, 129)], "unaligned"),
    ] {
        let error = read(&file(&tensors, 512)).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn tensor_encodings_and_row_widths_are_checked_before_loading() {
    let bad_block = read(&file(&[("a", 33, 8, 0)], 128)).unwrap_err();
    assert!(bad_block.to_string().contains("invalid byte size"));
    let unknown = read(&file(&[("a", 32, 15, 0)], 128)).unwrap_err();
    assert!(matches!(unknown, Error::Unsupported(_)));
}
