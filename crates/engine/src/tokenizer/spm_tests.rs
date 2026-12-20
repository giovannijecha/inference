use super::{
    BYTE, CONTROL, END_OF_TEXT, NORMAL, Tokenizer, UNKNOWN, UNUSED, USER_DEFINED,
    spm::{PrependScheme, SpmConfig},
};
use crate::{Error, Result};

const BOS: u32 = 1;
const EOS: u32 = 2;

fn spm_fixture(
    extra: &[(&str, i32, f32)],
    scheme: PrependScheme,
    add_space_prefix: bool,
) -> Result<Tokenizer> {
    let mut tokens = vec!["<unk>".into(), "<|im_start|>".into(), "<|im_end|>".into()];
    let mut types = vec![UNKNOWN, CONTROL, CONTROL];
    let mut scores = vec![-1000.0, -1000.0, -1000.0];
    for byte in 0..=255u8 {
        tokens.push(format!("<0x{byte:02X}>"));
        types.push(BYTE);
        scores.push(0.0);
    }
    for &(piece, kind, score) in extra {
        tokens.push(piece.into());
        types.push(kind);
        scores.push(score);
    }
    Tokenizer::new_spm(
        tokens,
        types,
        scores,
        SpmConfig {
            eos: EOS,
            bos: Some(BOS),
            add_bos: true,
            add_space_prefix,
            prepend_scheme: scheme,
        },
    )
}

#[test]
fn spm_metaspace_first_merges_and_byte_fallback() {
    let tok = spm_fixture(
        &[
            ("\u{2581}", NORMAL, -100.0),
            ("\u{2581}\u{2581}", NORMAL, -0.0),
            ("a", NORMAL, -50.0),
            ("b", NORMAL, -51.0),
            ("\u{2581}a", NORMAL, -2.0),
            ("\u{2581}b", NORMAL, -29.0),
            ("\u{2581}\u{2581}\u{2581}", NORMAL, -424.0),
            ("<think>", USER_DEFINED, -1000.0),
            ("</think>", USER_DEFINED, -1000.0),
            (END_OF_TEXT, CONTROL, -1000.0),
            ("[PAD]", UNUSED, -10000.0),
        ],
        PrependScheme::First,
        true,
    )
    .unwrap();

    // Base IDs: 0=<unk>, 1=BOS, 2=EOS, 3..=258=<0x00>..<0xFF>
    // Extra: 259=▁, 260=▁▁, 261=a, 262=b, 263=▁a, 264=▁b, 265=▁▁▁, 266=<think>, 267=</think>, 268=EOT
    assert_eq!(tok.encode("").unwrap(), []);
    assert_eq!(tok.encode(" ").unwrap(), [259]);
    assert_eq!(tok.encode("  ").unwrap(), [260]);
    assert_eq!(tok.encode(" a").unwrap(), [263]);
    assert_eq!(tok.encode("a").unwrap(), [263]);
    assert_eq!(tok.encode("  a").unwrap(), [260, 261]);
    // "a   b" -> ▁a + ▁▁ (score 0) + ▁b (score -29 > -424 for ▁▁▁)
    assert_eq!(tok.encode("a   b").unwrap(), [263, 260, 264]);
    // Leading newline still prepends ▁ under First
    assert_eq!(tok.encode("\na").unwrap(), [259, 3 + 0x0A, 261]);
    // After a control token, no leading ▁ is prepended
    assert_eq!(tok.encode_after_special("a").unwrap(), [261]);
    assert_eq!(tok.encode_after_special("\n").unwrap(), [3 + 0x0A]);
    // Leading user-defined piece suppresses leading ▁ on following segment
    assert_eq!(
        tok.encode("<think>a</think>b").unwrap(),
        [266, 261, 267, 262]
    );
    assert_eq!(tok.encode("a<think>b").unwrap(), [263, 266, 262]);
    // Multi-byte UTF-8 fallback when char is missing from normal vocab
    let bulb = "💡";
    let expected_bytes: Vec<u32> = std::iter::once(259)
        .chain(bulb.as_bytes().iter().map(|&b| 3 + u32::from(b)))
        .collect();
    assert_eq!(tok.encode(bulb).unwrap(), expected_bytes);
    assert_eq!(tok.decode(&expected_bytes).unwrap(), " 💡");
    assert!(tok.is_stop(EOS));
    assert!(tok.is_stop(268));
    assert_eq!(tok.bos_id(), Some(BOS));
    assert!(tok.add_bos());
}

#[test]
fn spm_tie_breaks_leftmost_on_equal_score() {
    let tok = spm_fixture(
        &[("a", NORMAL, -10.0), ("aa", NORMAL, -5.0)],
        PrependScheme::Never,
        false,
    )
    .unwrap();
    // "aaa" has two adjacent "aa" candidates with identical score -5.0; left wins.
    assert_eq!(tok.encode("aaa").unwrap(), [260, 259]);
}

#[test]
fn spm_rejects_untrusted_vocabulary_inputs() {
    // Missing byte fallback token
    let err = Tokenizer::new_spm(
        vec!["<unk>".into(), "<|im_end|>".into(), "a".into()],
        vec![UNKNOWN, CONTROL, NORMAL],
        vec![-1.0, -1.0, -1.0],
        SpmConfig {
            eos: 1,
            bos: None,
            add_bos: false,
            add_space_prefix: false,
            prepend_scheme: PrependScheme::Never,
        },
    );
    assert!(matches!(err, Err(Error::Invalid(_))));

    // Non-finite score
    assert!(matches!(
        spm_fixture(&[("a", NORMAL, f32::NAN)], PrependScheme::First, true),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        spm_fixture(&[("a", NORMAL, f32::INFINITY)], PrependScheme::First, true),
        Err(Error::Invalid(_))
    ));
    // Duplicate normal piece
    assert!(matches!(
        spm_fixture(
            &[("a", NORMAL, -1.0), ("a", NORMAL, -2.0)],
            PrependScheme::First,
            true
        ),
        Err(Error::Invalid(_))
    ));
    // Malformed byte token
    assert!(matches!(
        spm_fixture(&[("<0xGG>", BYTE, 0.0)], PrependScheme::First, true),
        Err(Error::Invalid(_))
    ));
    // Duplicate byte token
    assert!(matches!(
        spm_fixture(&[("<0x41>", BYTE, 0.0)], PrependScheme::First, true),
        Err(Error::Invalid(_))
    ));
    // Mismatched scores length
    let err = Tokenizer::new_spm(
        vec!["<|im_end|>".into()],
        vec![CONTROL],
        vec![],
        SpmConfig {
            eos: 0,
            bos: None,
            add_bos: false,
            add_space_prefix: false,
            prepend_scheme: PrependScheme::Never,
        },
    );
    assert!(matches!(err, Err(Error::Invalid(_))));
    // add_bos without bos_token_id
    let err = Tokenizer::new_spm(
        vec!["<|im_end|>".into()],
        vec![CONTROL],
        vec![0.0],
        SpmConfig {
            eos: 0,
            bos: None,
            add_bos: true,
            add_space_prefix: false,
            prepend_scheme: PrependScheme::Never,
        },
    );
    assert!(matches!(err, Err(Error::Invalid(_))));
}
