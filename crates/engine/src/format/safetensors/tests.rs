use super::SafeTensors;
use std::{
    env, fs, process,
    sync::atomic::{AtomicU64, Ordering},
};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("inference-st-{}-{}-{tag}", process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_st(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = (header_json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header_json.as_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn loads_sharded_bf16_and_rejects_overlap() {
    let dir = temp_dir("sharded");
    let s1 = make_st(
        r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#,
        &[0x80, 0x3F, 0x00, 0x40],
    );
    let s2 = make_st(
        r#"{"b":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#,
        &[1.0_f32.to_le_bytes(), (-3.5_f32).to_le_bytes()].concat(),
    );
    fs::write(dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
    fs::write(dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();

    let st = SafeTensors::open(&dir).unwrap();
    assert_eq!(st.tensor_f32("a", &[2]).unwrap(), vec![1.0, 2.0]);
    assert_eq!(st.tensor_f32("b", &[1, 2]).unwrap(), vec![1.0, -3.5]);
    let (kind, raw) = st.matrix_bytes("b", 1, 2).unwrap();
    assert_eq!(kind, crate::format::weights::WeightType::F32);
    assert_eq!(raw.len(), 8);

    let bad_file = dir.join("overlap.safetensors");
    let bad = make_st(
        r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        &[0u8; 8],
    );
    fs::write(&bad_file, bad).unwrap();
    assert!(SafeTensors::open(&bad_file).is_err());

    drop(st);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_truncated_headers_and_bad_offsets_dtypes_shapes() {
    let dir = temp_dir("untrusted");
    let cases: &[(&str, Vec<u8>)] = &[
        ("short_len", vec![1, 2, 3]),
        ("zero_len", 0u64.to_le_bytes().to_vec()),
        ("huge_len", (128u64 << 20).to_le_bytes().to_vec()),
        ("header_past_eof", {
            let mut v = 100u64.to_le_bytes().to_vec();
            v.extend_from_slice(b"{}");
            v
        }),
        ("bad_utf8_header", {
            let mut v = 4u64.to_le_bytes().to_vec();
            v.extend_from_slice(&[0xff, 0xfe, 0xfd, 0xfc]);
            v
        }),
        (
            "deep_json",
            make_st(
                &format!(
                    r#"{{"__metadata__":{}{}{}}}"#,
                    "[".repeat(40),
                    "0",
                    "]".repeat(40)
                ),
                &[],
            ),
        ),
        (
            "offset_past_eof",
            make_st(
                r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
                &[0u8; 4],
            ),
        ),
        (
            "inverted_offsets",
            make_st(
                r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
                &[0u8; 8],
            ),
        ),
        (
            "byte_len_mismatch",
            make_st(
                r#"{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
                &[0u8; 8],
            ),
        ),
        (
            "unsupported_dtype",
            make_st(
                r#"{"w":{"dtype":"I8","shape":[4],"data_offsets":[0,4]}}"#,
                &[0u8; 4],
            ),
        ),
        (
            "zero_dim",
            make_st(
                r#"{"w":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]}}"#,
                &[],
            ),
        ),
        (
            "shape_overflow",
            make_st(
                r#"{"w":{"dtype":"F32","shape":[16777216,16777216,16777216],"data_offsets":[0,4]}}"#,
                &[0u8; 4],
            ),
        ),
    ];

    for (name, bytes) in cases {
        let path = dir.join(format!("{name}.safetensors"));
        fs::write(&path, bytes).unwrap();
        assert!(
            SafeTensors::open(&path).is_err(),
            "expected untrusted safetensors case {name} to be rejected"
        );
    }

    // Non-finite payload rejected on decode and matrix validation.
    let nan_path = dir.join("nan.safetensors");
    fs::write(
        &nan_path,
        make_st(
            r#"{"w":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}"#,
            &f32::NAN.to_le_bytes(),
        ),
    )
    .unwrap();
    let st = SafeTensors::open(&nan_path).unwrap();
    assert!(st.tensor_f32("w", &[1, 1]).is_err());
    assert!(st.matrix_bytes("w", 1, 1).is_err());
    assert!(st.tensor_f32("w", &[2]).is_err());
    drop(st);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_missing_shards_traversal_and_cross_shard_duplicates() {
    let dir = temp_dir("index_bad");

    // Path traversal in weight_map
    for bad_name in [
        "../escape.safetensors",
        "sub/a.safetensors",
        "C:a.safetensors",
        "",
    ] {
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"weight_map":{{"a":"{bad_name}"}}}}"#),
        )
        .unwrap();
        assert!(
            SafeTensors::open(&dir).is_err(),
            "expected unsafe shard name {bad_name:?} to fail"
        );
    }

    // Missing shard referenced by index
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"missing-00001-of-00001.safetensors"}}"#,
    )
    .unwrap();
    assert!(SafeTensors::open(&dir).is_err());

    // Duplicate tensor across two shards
    let s = make_st(
        r#"{"dup":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &1.0_f32.to_le_bytes(),
    );
    fs::write(dir.join("s1.safetensors"), &s).unwrap();
    fs::write(dir.join("s2.safetensors"), &s).unwrap();
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"dup":"s1.safetensors","other":"s2.safetensors"}}"#,
    )
    .unwrap();
    assert!(SafeTensors::open(&dir).is_err());

    let _ = fs::remove_dir_all(&dir);
}
