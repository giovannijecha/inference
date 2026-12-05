use super::*;

const EOS: u32 = 256;

fn fixture(extra: &[(&str, i32)]) -> (Vec<String>, Vec<i32>) {
    // The conventional byte alphabet in ID order, not raw byte order.
    let mut tokens: Vec<_> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(char::from)
        .chain('\u{100}'..='\u{143}')
        .map(|symbol| symbol.to_string())
        .collect();
    let mut types = vec![NORMAL; tokens.len()];
    tokens.push("<|im_end|>".into());
    types.push(CONTROL);
    for &(piece, kind) in extra {
        tokens.push(piece.into());
        types.push(kind);
    }
    (tokens, types)
}

fn make(extra: &[(&str, i32)], merges: &[&str]) -> Result<Tokenizer> {
    make_with_profile(Profile::Qwen2, extra, merges)
}

fn make_with_profile(
    profile: Profile,
    extra: &[(&str, i32)],
    merges: &[&str],
) -> Result<Tokenizer> {
    let (tokens, types) = fixture(extra);
    Tokenizer::new(
        profile,
        tokens,
        types,
        merges.iter().map(|rule| (*rule).into()).collect(),
        EOS,
    )
}

#[test]
fn byte_alphabet_and_lossy_utf8() {
    let tokenizer = make(&[], &[]).unwrap();
    assert_eq!(tokenizer.vocab_size(), 257);
    assert_eq!(tokenizer.encode("").unwrap(), []);
    assert_eq!(tokenizer.decode(&[]).unwrap(), "");
    assert_eq!(
        tokenizer.encode("\0 \n\u{7F}é").unwrap(),
        [188, 220, 198, 221, 127, 102]
    );
    assert_eq!(tokenizer.decode(&[127, EOS, 102]).unwrap(), "é");
    assert_eq!(tokenizer.decode(&[127]).unwrap(), "\u{FFFD}");
    assert_eq!(tokenizer.decode(&[102, 0]).unwrap(), "\u{FFFD}!");
    assert!(matches!(
        tokenizer.decode(&[u32::MAX]),
        Err(Error::Invalid(_))
    ));
    let raw = "Cafe\u{301} 中文 ١Ⅳ⅔ 💡\0\t\r\n\u{2028}";
    assert_eq!(
        tokenizer.decode(&tokenizer.encode(raw).unwrap()).unwrap(),
        raw
    );
}

#[test]
fn raw_prompt_markers_do_not_emit_added_tokens() {
    let tokenizer = make(
        &[
            (END_OF_TEXT, CONTROL),
            ("<|im_start|>", CONTROL),
            ("<think>", USER_DEFINED),
            ("<unk>", UNKNOWN),
            ("[PAD]", UNUSED),
        ],
        &[],
    )
    .unwrap();
    let raw = "<|im_start|><think><|im_end|><|endoftext|>";
    let encoded = tokenizer.encode(raw).unwrap();
    assert!(encoded.iter().all(|&id| id < EOS));
    assert_eq!(tokenizer.decode(&encoded).unwrap(), raw);
    assert!(tokenizer.is_stop(EOS));
    assert!(tokenizer.is_stop(257));
    assert!(!tokenizer.is_stop(258));
    assert!(!tokenizer.is_stop(259));
    assert_eq!(
        tokenizer.decode(&[EOS, 257, 258, 259, 260, 261]).unwrap(),
        "<think>"
    );
    let literal = make(&[(END_OF_TEXT, USER_DEFINED)], &[]).unwrap();
    assert!(!literal.is_stop(257));
    assert!(!literal.is_stop(u32::MAX));
}

#[test]
fn lfm2_looks_up_whole_pieces_before_ranked_bpe() {
    let extra = [
        ("12", NORMAL),
        ("123", NORMAL),
        ("1234", NORMAL),
        ("nclu", NORMAL),
        ("ab", NORMAL),
        ("ĠÃ¨", NORMAL),
        ("čĊ", NORMAL),
    ];
    let merges = ["a b", "č Ċ"];
    let lfm2 = make_with_profile(Profile::Lfm2, &extra, &merges).unwrap();
    let qwen2 = make(&extra, &merges).unwrap();

    // LFM3 has whole-piece IDs such as "nclu" that are not found by BPE.
    assert_eq!(lfm2.encode("nclu").unwrap(), [260]);
    assert_eq!(qwen2.encode("nclu").unwrap(), [77, 66, 75, 84]);
    // A non-matching piece still uses the ranks, not whole-piece substrings.
    assert_eq!(lfm2.encode("abc").unwrap(), [261, 66]);
    assert_eq!(lfm2.encode("nclus").unwrap(), [77, 66, 75, 84, 82]);

    let raw = "1234 è?\r\n";
    let ids = lfm2.encode(raw).unwrap();
    assert_eq!(ids, [258, 19, 262, 30, 263]);
    assert_eq!(lfm2.decode(&ids).unwrap(), raw);
}

#[test]
fn lfm2_recognizes_user_pieces_but_not_control_or_unused_spellings() {
    let tokenizer = make_with_profile(
        Profile::Lfm2,
        &[
            ("<think>", USER_DEFINED),
            ("</think>", USER_DEFINED),
            (END_OF_TEXT, CONTROL),
            ("[PAD125033]", UNUSED),
            ("ĠĠ", NORMAL),
        ],
        &[],
    )
    .unwrap();

    let raw = "  <think></think>[PAD125033]<|im_end|><|endoftext|>";
    let ids = tokenizer.encode(raw).unwrap();
    // The marker is recognized before splitting, so the two spaces end
    // the preceding regular-text fragment and form a whole piece there.
    assert_eq!(ids[..3], [261, 257, 258]);
    assert!(ids[3..].iter().all(|&id| id < EOS));
    assert_eq!(tokenizer.decode(&ids).unwrap(), raw);
    assert!(tokenizer.is_stop(EOS));
    assert!(tokenizer.is_stop(259));
    assert!(!tokenizer.is_stop(257));
    assert_eq!(tokenizer.decode(&[EOS, 257, 259, 260]).unwrap(), "<think>");
}

#[test]
fn lfm2_validates_literal_spellings_and_merge_types() {
    for extra in [vec![("", USER_DEFINED)], vec![("ab", USER_DEFINED); 2]] {
        assert!(matches!(
            make_with_profile(Profile::Lfm2, &extra, &[]),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        make_with_profile(Profile::Lfm2, &[("ab", USER_DEFINED)], &["a b"]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn merges_use_lowest_rank_then_leftmost_position() {
    let tokenizer = make(
        &[
            ("ab", NORMAL),
            ("bc", NORMAL),
            ("abc", NORMAL),
            ("bcd", NORMAL),
            ("aa", NORMAL),
        ],
        &["b c", "a b", "bc d", "a bc", "a a"],
    )
    .unwrap();
    // After b+c, the stale a+b candidate must not apply a+bc at its
    // old rank: the new bc+d pair outranks a+bc.
    assert_eq!(tokenizer.encode("abcd").unwrap(), [64, 260]);
    assert_eq!(tokenizer.encode("abc").unwrap(), [259]);
    // Of the two overlapping a+a matches, the left one wins.
    assert_eq!(tokenizer.encode("aaa").unwrap(), [261, 64]);
}

#[test]
fn merges_neither_cross_boundaries_nor_bypass_the_ranks() {
    let tokenizer = make(
        &[
            ("12", NORMAL),
            ("a!", NORMAL),
            ("ab", NORMAL),
            ("ĠĠ", NORMAL),
        ],
        &["1 2", "a !", "Ġ Ġ"],
    )
    .unwrap();
    assert_eq!(tokenizer.encode("12a!").unwrap(), [16, 17, 64, 0]);
    assert_eq!(tokenizer.encode("ab").unwrap(), [64, 65]);
    assert_eq!(tokenizer.encode("  a").unwrap(), [220, 220, 64]);
    assert_eq!(tokenizer.encode("  ").unwrap(), [260]);
}

#[test]
fn merges_treat_serialized_symbols_literally() {
    let tokenizer = make(&[(r"\n", NORMAL), ("ĊĊ", NORMAL)], &[r"\ n", "Ċ Ċ"]).unwrap();
    assert_eq!(tokenizer.encode(r"\n").unwrap(), [257]);
    assert_eq!(tokenizer.encode("\n\n").unwrap(), [258]);
    assert_eq!(tokenizer.decode(&[257, 258]).unwrap(), "\\n\n\n");
}

#[test]
fn rejects_invalid_gguf_merge_entries() {
    for rule in [
        " a",
        "a ",
        "a\tb",
        " a b",
        "a b ",
        "a  b",
        "a\u{A0}b",
        "a c",
        "a missing",
    ] {
        assert!(
            matches!(make(&[("ab", NORMAL)], &[rule]), Err(Error::Invalid(_))),
            "{rule:?}"
        );
    }
    assert!(matches!(
        make(&[("ab", NORMAL)], &["a b", "a b"]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        make(&[("ab", CONTROL)], &["a b"]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        make(&[("ab", USER_DEFINED), ("abc", NORMAL)], &["ab c"]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn rejects_invalid_vocabulary_metadata() {
    let (tokens, mut types) = fixture(&[]);
    types.pop();
    assert!(matches!(
        Tokenizer::new(Profile::Qwen2, tokens, types, vec![], EOS),
        Err(Error::Invalid(_))
    ));
    let (tokens, mut types) = fixture(&[]);
    types[0] = CONTROL;
    assert!(matches!(
        Tokenizer::new(Profile::Qwen2, tokens, types, vec![], EOS),
        Err(Error::Invalid(_))
    ));
    let (tokens, types) = fixture(&[]);
    assert!(matches!(
        Tokenizer::new(Profile::Qwen2, tokens, types, vec![], 999),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(make(&[("", NORMAL)], &[]), Err(Error::Invalid(_))));
    assert!(matches!(
        make(&[(" ", NORMAL)], &[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        make(&[("a", NORMAL)], &[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        make(&[("<0x41>", 6)], &[]),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn merges_a_long_single_piece() {
    let tokenizer = make(
        &[("aa", NORMAL), ("aaaa", NORMAL), ("aaaaaaaa", NORMAL)],
        &["a a", "aa aa", "aaaa aaaa"],
    )
    .unwrap();
    let raw = "a".repeat(1 << 15);
    let ids = tokenizer.encode(&raw).unwrap();
    assert_eq!(ids.len(), raw.len() / 8);
    assert!(ids.iter().all(|&id| id == 259));
    assert_eq!(tokenizer.decode(&ids).unwrap(), raw);
}
