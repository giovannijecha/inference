//! Streaming SHA-256 for pinned local artifacts and benchmark receipts.

use inference_engine::{Sha256, sha256_file_hex, sha256_hex, sha256_large_file_hex};
use std::{io, path::Path};

/// Exact streaming SHA-256 without page-cache eviction advice. Used for
/// executables, manifests, settings, prompts, traces, and receipts.
pub fn file(path: &Path) -> io::Result<String> {
    sha256_file_hex(path)
}

/// Exact streaming SHA-256 for large immutable local model artifacts, using
/// bounded-window Linux page-cache release on eligible regular files.
pub fn artifact(path: &Path) -> io::Result<String> {
    sha256_large_file_hex(path)
}

pub fn bytes(data: &[u8]) -> String {
    sha256_hex(&Sha256::digest(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn file_and_artifact_match_across_edge_sizes_and_corruption() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inference-tools-hash-{}-{id}.bin",
            std::process::id()
        ));
        for payload in [b"".as_slice(), b"abc", &[0x5au8; 65_537]] {
            fs::write(&path, payload).unwrap();
            let expected = bytes(payload);
            assert_eq!(file(&path).unwrap(), expected);
            assert_eq!(artifact(&path).unwrap(), expected);
        }
        let orig = artifact(&path).unwrap();
        let mut bad = vec![0x5au8; 65_537];
        bad[32_768] ^= 0x80;
        fs::write(&path, &bad).unwrap();
        assert_ne!(artifact(&path).unwrap(), orig);
        let _ = fs::remove_file(&path);
    }
}
