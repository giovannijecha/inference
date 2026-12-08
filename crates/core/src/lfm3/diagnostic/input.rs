//! Deterministic populated long-context IDs and frozen fingerprints.

pub(super) fn ids(tokenizer: &crate::Tokenizer) -> Vec<u32> {
    let mut ids = full_ids(tokenizer);
    ids.truncate(16_320);
    ids
}

pub(super) fn full_ids(tokenizer: &crate::Tokenizer) -> Vec<u32> {
    ids_for(tokenizer, 16_384)
}

pub(super) fn ids_for(tokenizer: &crate::Tokenizer, capacity: usize) -> Vec<u32> {
    let expected = match capacity {
        8192 => 0x7153_8000_07a3_a93b,
        16_384 => 0xdadb_175a_d927_290b,
        32_768 => 0xe7bb_6729_8dc1_0bfe,
        65_536 => 0x1c39_17fa_d8ab_4a39,
        _ => panic!("unsupported diagnostic context"),
    };
    let ids = generate(tokenizer, capacity);
    assert_eq!(fingerprint(&ids), expected);
    ids
}

fn generate(tokenizer: &crate::Tokenizer, capacity: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut record = 0;
    while ids.len() < capacity {
        let line = format!(
            "Archive record {record}: shelf {}, route {}, seal {}; a separate entry follows.\n",
            record % 37,
            record % 11,
            record % 29
        );
        ids.extend(tokenizer.encode(&line).unwrap());
        record += 1;
    }
    ids.truncate(capacity);
    ids
}

pub(super) fn fingerprint(ids: &[u32]) -> u64 {
    ids.iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[test]
#[ignore = "requires pinned LFM3 tokenizer GGUF; no weights loaded"]
fn materialize_64k_fingerprint() {
    let model = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let tokenizer = crate::Tokenizer::from_gguf(std::path::Path::new(&model)).unwrap();
    let ids = generate(&tokenizer, 65_536);
    eprintln!(
        "populated_tokens={} input_fingerprint={:016x}",
        ids.len(),
        fingerprint(&ids)
    );
}
