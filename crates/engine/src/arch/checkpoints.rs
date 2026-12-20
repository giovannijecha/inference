//! Real checkpoint checks. The bindings are the only owners of artifact names.
use crate::ops::WeightType;
#[test]
#[ignore = "requires Inkling-2-Mini-NVFP4.gguf on WSL ext4"]
fn real_inkling_gguf_tokenizer_parity() {
    let path = std::env::var_os("INFERENCE_INKLING_GGUF").expect("pinned windowed MoE GGUF");
    let mut gguf = crate::format::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let tok = crate::tokenizer::read_tokenizer(&mut gguf, "inkling2_loop").unwrap();
    assert_eq!(tok.vocab_size(), 200_058);
    assert_eq!(tok.eos_id(), 200_006);

    let known: &[(&str, &[u32])] = &[
        (
            "The capital of Italy is",
            &[371, 151451, 149879, 165985, 149884],
        ),
        (
            "  leading spaces and   multiple  spaces\nnewline\ttab",
            &[
                220, 154384, 156465, 149880, 149859, 151389, 220, 156465, 198, 959, 909, 197, 4338,
            ],
        ),
        (
            "fn fib(n: u32) -> u64 { return n + 123456; }",
            &[
                3446, 172281, 7, 77, 25, 150021, 68341, 8, 197005, 150021, 68346, 196983, 150583,
                149934, 196986, 220, 70904, 81554, 26, 196991,
            ],
        ),
        (
            "Ciao Giovanni! Perché città più café € 100%",
            &[
                34, 33667, 178307, 0, 220, 142642, 160005, 150952, 162389, 151091, 220, 68189, 4,
            ],
        ),
    ];
    for &(text, expected) in known {
        let got = tok.encode(text).unwrap();
        assert_eq!(got, expected, "mismatch on {text:?}");
    }

    // If reference sweep JSON is present, assert 0 mismatches across all 84 strings.
    let ref_path = std::env::var_os("INFERENCE_TOKENIZER_CASES");
    if let Some(ref_path) = ref_path {
        let raw = std::fs::read_to_string(ref_path).unwrap();
        let doc = crate::json::parse(&raw).unwrap();
        let cases = doc.get("cases").unwrap().as_array().unwrap();
        let mut total_tokens = 0usize;
        for c in cases {
            let text = c.get("text").unwrap().as_str().unwrap();
            let exp: Vec<u32> = c
                .get("tokens")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let got = tok.encode(text).unwrap();
            let idx = c.get("idx").and_then(|v| v.as_u64());
            assert_eq!(got, exp, "ref sweep mismatch on idx {idx:?}");
            total_tokens += got.len();
        }
        eprintln!(
            "real_inkling_gguf_tokenizer_parity: 0 mismatches across {} strings / {} tokens",
            cases.len(),
            total_tokens
        );
    }
}

#[test]
#[ignore = "requires INFERENCE_TEST_DENSE_GGUF"]
fn real_nanbeige_gguf_tokenizer_parity() {
    let file = std::env::var_os("INFERENCE_TEST_DENSE_GGUF")
        .expect("set INFERENCE_TEST_DENSE_GGUF to a verified Nanbeige GGUF");
    let path = std::path::Path::new(&file);
    let mut gguf = crate::format::gguf::Gguf::open(path).unwrap();
    let tok = crate::tokenizer::read_tokenizer(&mut gguf, "nanbeige").unwrap();
    assert_eq!(tok.vocab_size(), 166_144);
    assert_eq!(tok.bos_id(), Some(166_100));
    assert_eq!(tok.eos_id(), 166_101);
    assert_eq!(tok.end_of_text_id(), Some(166_102));
    assert!(tok.add_bos());

    // Exact token IDs verified against llama.cpp b13075
    assert_eq!(
        tok.encode("The capital of Italy is").unwrap(),
        [363, 5463, 290, 11736, 322]
    );
    assert_eq!(
        tok.encode("  leading spaces and   multiple  spaces\nnewline\ttab")
            .unwrap(),
        [
            259, 24141, 8347, 297, 259, 2940, 259, 36506, 13, 79514, 12, 8502
        ]
    );
    assert_eq!(
        tok.encode("fn fib(n: u32) -> u64 { return n + 123456; }")
            .unwrap(),
        [
            17560, 4182, 152374, 152349, 152382, 1486, 152385, 152375, 152373, 4229, 1486, 152408,
            152395, 500, 926, 311, 670, 152343, 152367, 152375, 152385, 152395, 152394, 152408,
            152397, 603
        ]
    );
    // Structured framing: after <|im_start|>, no leading space prefix
    assert_eq!(
        tok.encode_after_special("user\nHello").unwrap(),
        [2714, 13, 17782]
    );
    assert_eq!(
        tok.encode_after_special("assistant\n<think>\n\n</think>\n\n")
            .unwrap(),
        [66354, 13, 166103, 13, 13, 166104, 13, 13]
    );
}

#[test]
#[ignore = "requires INFERENCE_TEST_QWEN4_GGUF pointing to the verified Qwen4-35B-A3B IQ3 shard 1"]
fn pinned_qwen4_opens_two_shards_and_reads_lazy_ple_without_ram_load() {
    let path = std::env::var("INFERENCE_TEST_QWEN4_GGUF")
        .expect("set INFERENCE_TEST_QWEN4_GGUF to Qwen4-35B-A3B shard 1");
    let mut gguf = crate::format::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    assert_eq!(gguf.text("general.architecture").unwrap(), "qwen4exp");
    assert_eq!(
        gguf.u64_array("qwen4exp.ple.head_offsets").unwrap().len(),
        16
    );
    assert_eq!(
        gguf.u64_array("qwen4exp.ple.head_vocab_sizes")
            .unwrap()
            .len(),
        16
    );
    assert_eq!(
        gguf.u64_array("qwen4exp.ple.layer_multipliers")
            .unwrap()
            .len(),
        3
    );
    let ple = gguf
        .take_lazy_matrix("per_layer_token_embd.weight", 128, 160_003_584)
        .unwrap();
    assert_eq!(ple.kind(), WeightType::Iq4Nl);
    assert_eq!(ple.row_bytes(), 72);
    let mut scratch = vec![0_u8; 72];
    let mut out = vec![0.0_f32; 128];
    for row in [0, 10_000_019, 160_003_583] {
        ple.read_row_f32(row, &mut scratch, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
    }
    let tok = crate::tokenizer::read_tokenizer(&mut gguf, "qwen4exp").unwrap();
    assert_eq!(tok.vocab_size(), 248_320);
    let ids = tok.encode("Hello Qwen4-35B-A3B!").unwrap();
    assert!(!ids.is_empty());
}
