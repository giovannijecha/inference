use super::*;
use std::{
    fs::{self, File},
    io::{Cursor, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct SparseFile(PathBuf);

impl SparseFile {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "inference-gguf-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        Self(path)
    }
}

impl Drop for SparseFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct CountedCursor {
    inner: Cursor<Vec<u8>>,
    reads: usize,
    seeks: usize,
}

impl Read for CountedCursor {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads += 1;
        self.inner.read(buf)
    }
}

impl Seek for CountedCursor {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.seeks += 1;
        self.inner.seek(pos)
    }
}

#[cfg(windows)]
fn mark_sparse(file: &File) {
    use std::{ffi::c_void, os::windows::io::AsRawHandle};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            device: *mut c_void,
            control: u32,
            input: *mut c_void,
            input_size: u32,
            output: *mut c_void,
            output_size: u32,
            returned: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
    }
    let mut returned = 0;
    let success = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            0x900c4, // FSCTL_SET_SPARSE
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(success, 0, "{}", std::io::Error::last_os_error());
}

#[cfg(not(windows))]
fn mark_sparse(_: &File) {}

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

#[test]
fn catalog_accepts_selected_storage_formats_with_exact_block_sizes() {
    for (kind, columns, bytes) in [
        (0, 256, 1024),
        (30, 256, 512),
        (8, 256, 272),
        (6, 256, 176),
        (12, 256, 144),
        (14, 256, 210),
    ] {
        let catalog = read(&file(&[("a", columns, kind, 0)], bytes)).unwrap();
        assert_eq!(catalog.tensors["a"].bytes, bytes as u64);
        if kind != 0 && kind != 30 {
            let bad = read(&file(&[("a", columns - 1, kind, 0)], bytes)).unwrap_err();
            assert!(bad.to_string().contains("invalid byte size"));
        }
    }
}

#[test]
fn dimensions_and_total_sizes_are_bounded_independently_of_file_length() {
    let oversized_file = Catalog::read(&b"GGUF"[..], MAX_FILE_BYTES + 1).unwrap_err();
    assert!(matches!(oversized_file, Error::Unsupported(_)));
    let bad_dim = read(&file(&[("a", MAX_TENSOR_DIM + 1, 0, 0)], 128)).unwrap_err();
    assert!(bad_dim.to_string().contains("tensor dimension"));

    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(1_u64.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.extend(1_u64.to_le_bytes());
    bytes.push(b'a');
    bytes.extend(4_u32.to_le_bytes());
    for _ in 0..4 {
        bytes.extend(MAX_TENSOR_DIM.to_le_bytes());
    }
    bytes.extend(0_u32.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.resize(bytes.len().next_multiple_of(32) + 32, 0);
    let bad_size = read(&bytes).unwrap_err();
    assert!(bad_size.to_string().contains("invalid byte size"));
}

fn expert_header(offset: u64) -> Vec<u8> {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(1_u64.to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    header.extend(7_u64.to_le_bytes());
    header.extend(b"experts");
    header.extend(3_u32.to_le_bytes());
    for dim in [32_u64, 2, 3] {
        header.extend(dim.to_le_bytes());
    }
    header.extend(8_u32.to_le_bytes());
    header.extend(offset.to_le_bytes());
    header.resize(header.len().next_multiple_of(32), 0);
    header
}

fn overlapping_header(offset: u64) -> Vec<u8> {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(2_u64.to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    for (name, tensor_offset) in [(b'a', offset), (b'b', offset + 32)] {
        header.extend(1_u64.to_le_bytes());
        header.push(name);
        header.extend(1_u32.to_le_bytes());
        header.extend(64_u64.to_le_bytes());
        header.extend(0_u32.to_le_bytes());
        header.extend(tensor_offset.to_le_bytes());
    }
    header
}

#[test]
fn real_sparse_expert_slices_cross_large_offset_boundaries() {
    for boundary_gib in [2_u64, 4, 8, 16] {
        let data_start = expert_header(0).len() as u64;
        let offset = (boundary_gib << 30) - data_start - 32;
        let header = expert_header(offset);
        assert_eq!(header.len() as u64, data_start);
        let path = SparseFile::new();
        let mut file = File::create(&path.0).unwrap();
        mark_sparse(&file);
        file.write_all(&header).unwrap();
        file.set_len(data_start + offset + 204).unwrap();
        for index in 0..3_u64 {
            file.seek(SeekFrom::Start(data_start + offset + index * 68))
                .unwrap();
            file.write_all(&[index as u8 + 1; 68]).unwrap();
        }
        file.flush().unwrap();
        drop(file);

        let mut gguf = Gguf::open(&path.0).unwrap();
        gguf.prefetch_experts = true;
        let tensor = gguf.take_experts("experts", 32, 2, 3).unwrap();
        assert_eq!(tensor.kind(), GgmlType::Q8_0);
        gguf.validate_catalog().unwrap();
        for index in [2, 0, 1, 2] {
            let mut selected = None;
            gguf.for_each_expert_range(&tensor, index, 1, |bytes| {
                selected = Some(bytes);
                Ok(())
            })
            .unwrap();
            assert_eq!(selected.unwrap(), vec![index as u8 + 1; 68]);
        }
        let mut sequential = 0;
        gguf.for_each_expert(&tensor, |bytes| {
            assert_eq!(bytes, vec![sequential + 1; 68]);
            sequential += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(sequential, 3);
        assert!(
            gguf.for_each_expert_range(&tensor, 3, 1, |_| Ok(()))
                .is_err()
        );
        assert!(
            gguf.for_each_expert_range(&tensor, 2, 2, |_| Ok(()))
                .is_err()
        );

        let file = File::options().write(true).open(&path.0).unwrap();
        file.set_len(data_start + offset + 203).unwrap();
        assert!(gguf.for_each_expert(&tensor, |_| Ok(())).is_err());
        gguf.finish().unwrap();
        assert!(Gguf::open(&path.0).is_err());

        let overlap = overlapping_header(offset);
        let error = Catalog::read(overlap.as_slice(), data_start + offset + 256).unwrap_err();
        assert!(error.to_string().contains("overlapping"));
    }
}

#[test]
fn sequential_series_uses_one_seek_and_stops_after_callback_error() {
    let mut source = CountedCursor {
        inner: Cursor::new((0_u8..16).collect()),
        reads: 0,
        seeks: 0,
    };
    let mut slabs = Vec::new();
    read_expert_series(&mut source, 2, 3, 3, |bytes| {
        slabs.push(bytes);
        Ok(())
    })
    .unwrap();
    assert_eq!(slabs, [vec![2, 3, 4], vec![5, 6, 7], vec![8, 9, 10]]);
    assert_eq!((source.seeks, source.reads), (1, 3));

    source.reads = 0;
    source.seeks = 0;
    let mut seen = 0;
    let error = read_expert_series(&mut source, 2, 3, 3, |_| {
        seen += 1;
        if seen == 2 {
            Err(Error::invalid("stop after two slabs"))
        } else {
            Ok(())
        }
    })
    .unwrap_err();
    assert!(error.to_string().contains("stop after two"));
    assert_eq!((source.seeks, source.reads), (1, 2));
}

#[test]
fn prefetched_series_cancels_with_at_most_one_future_slab_and_detects_truncation() {
    let mut source = CountedCursor {
        inner: Cursor::new((0_u8..16).collect()),
        reads: 0,
        seeks: 0,
    };
    let mut seen = 0;
    let error = read_expert_series_prefetched(&mut source, 2, 3, 4, |_| {
        seen += 1;
        Err(Error::invalid("cancel after first slab"))
    })
    .unwrap_err();
    assert!(error.to_string().contains("cancel after first"));
    assert_eq!(seen, 1);
    assert_eq!(source.seeks, 1);
    assert!(source.reads <= 2, "prefetched beyond the next slab");

    let mut short = CountedCursor {
        inner: Cursor::new((0_u8..8).collect()),
        reads: 0,
        seeks: 0,
    };
    let mut complete = 0;
    assert!(
        read_expert_series_prefetched(&mut short, 0, 3, 3, |_| {
            complete += 1;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(complete, 2);
    assert_eq!(short.seeks, 1);
}

#[test]
fn bound_matrix_reads_without_enabling_new_execution_formats() {
    let path = SparseFile::new();
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(1_u64.to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    header.extend(6_u64.to_le_bytes());
    header.extend(b"matrix");
    header.extend(2_u32.to_le_bytes());
    header.extend(32_u64.to_le_bytes());
    header.extend(2_u64.to_le_bytes());
    header.extend(6_u32.to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend([7_u8; 44]);
    fs::write(&path.0, header).unwrap();
    let mut gguf = Gguf::open(&path.0).unwrap();
    assert!(gguf.take_matrix("matrix", 32, 3).is_err());
    assert!(gguf.validate_catalog().is_err());
    assert!(matches!(
        gguf.read_bytes(0, MAX_READ_BYTES + 1),
        Err(Error::Unsupported(_))
    ));
    let tensor = gguf.take_matrix("matrix", 32, 2).unwrap();
    assert_eq!(tensor.kind(), GgmlType::Q5_0);
    gguf.validate_catalog().unwrap();
    assert_eq!(gguf.read_matrix(&tensor).unwrap(), vec![7; 44]);
    gguf.finish().unwrap();

    let mut gguf = Gguf::open(&path.0).unwrap();
    let error = gguf.matrix_data("matrix", 32, 2).unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)));
}
