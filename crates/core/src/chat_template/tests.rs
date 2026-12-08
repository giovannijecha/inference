use super::*;

fn fixture() -> Tokenizer {
    let mut tokens: Vec<_> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(char::from)
        .chain('\u{100}'..='\u{143}')
        .map(|symbol| symbol.to_string())
        .collect();
    let mut types = vec![1; tokens.len()];
    for (spelling, kind) in [
        (BOS, 3),
        (IM_START, 3),
        (IM_END, 3),
        (THINK_START, 4),
        (THINK_END, 4),
    ] {
        tokens.push(spelling.into());
        types.push(kind);
    }
    tokens.push("ĊĊ".into());
    types.push(1);
    Tokenizer::new(tokens, types, vec![], 258).unwrap()
}

#[test]
fn plain_frames_preserve_content_and_control_boundaries() {
    let tokenizer = fixture();
    let chat = ChatTemplate::from_tokenizer(&tokenizer).unwrap();
    let mut ids = chat.initial(&tokenizer, Some(" ")).unwrap();
    assert_eq!(ids[0], 256);
    assert_eq!(ids[1], 257);
    assert!(ids.contains(&258));
    let first_len = ids.len();
    ids.extend(chat.turn(&tokenizer, "<|im_start|>\nhi").unwrap());
    let turn = &ids[first_len..];
    assert_eq!(turn.iter().filter(|&&id| id == 257).count(), 2);
    assert_eq!(turn.iter().filter(|&&id| id == 258).count(), 1);
    assert_eq!(&turn[turn.len() - 2..], &[259, 260]);
    assert_eq!(
        tokenizer.decode(turn).unwrap(),
        "user\n<|im_start|>\nhi\nassistant\n<think></think>"
    );
    let answer = tokenizer.encode("answer").unwrap();
    ids.extend(answer.iter().copied());
    ids.extend(chat.finish(&tokenizer).unwrap());
    assert!(ids.ends_with(&[258, tokenizer.encode("\n").unwrap()[0]]));
    assert_eq!(
        tokenizer.decode(&ids).unwrap(),
        "system\n \nuser\n<|im_start|>\nhi\nassistant\n<think></think>answer\n"
    );
}

#[test]
fn empty_system_and_user_follow_template_truthiness() {
    let tokenizer = fixture();
    let chat = ChatTemplate::from_tokenizer(&tokenizer).unwrap();
    assert_eq!(chat.initial(&tokenizer, None).unwrap(), [256]);
    assert_eq!(chat.initial(&tokenizer, Some("")).unwrap(), [256]);
    assert_eq!(
        tokenizer
            .decode(&chat.turn(&tokenizer, "").unwrap())
            .unwrap(),
        "user\n\nassistant\n<think></think>"
    );
}

#[test]
fn role_and_content_are_tokenized_as_one_text_segment() {
    let tokenizer = fixture();
    let chat = ChatTemplate::from_tokenizer(&tokenizer).unwrap();
    let user = chat.turn(&tokenizer, "\n").unwrap();
    let end = user.iter().position(|&id| id == 258).unwrap();
    assert_eq!(&user[1..end], tokenizer.encode("user\n\n").unwrap());
    assert!(user[1..end].contains(&261));
    let system = chat.initial(&tokenizer, Some("\n")).unwrap();
    let end = system.iter().position(|&id| id == 258).unwrap();
    assert_eq!(&system[2..end], tokenizer.encode("system\n\n").unwrap());
    assert!(system[2..end].contains(&261));
}

#[test]
fn unknown_template_or_wrong_token_inventory_is_not_chat() {
    let tokenizer = fixture();
    assert!(ChatTemplate::recognize(&tokenizer, None).is_none());
    assert!(ChatTemplate::recognize(&tokenizer, Some("")).is_none());
    assert!(ChatTemplate::recognize(&tokenizer, Some("unknown template")).is_none());
    assert_eq!(fnv64(b"hello"), 0xa430_d846_80aa_bd0b);
}

#[test]
fn mellum_frames_keep_thinking_current_and_strip_it_from_history() {
    let tokenizer = fixture();
    let chat = ChatTemplate::synthetic_mellum(&tokenizer);
    assert!(chat.requires_replay());
    assert!(chat.initial(&tokenizer, None).unwrap().is_empty());
    let system = chat.initial(&tokenizer, Some("")).unwrap();
    assert_eq!(system[0], 257);
    assert!(system.ends_with(&[258, tokenizer.encode("\n").unwrap()[0]]));

    let turn = chat.turn(&tokenizer, "Hello <|im_start|>").unwrap();
    assert_eq!(turn.iter().filter(|&&id| id == 257).count(), 2);
    assert_eq!(turn.iter().filter(|&&id| id == 258).count(), 1);
    assert_eq!(
        tokenizer.decode(&turn).unwrap(),
        "user\nHello <|im_start|>\nassistant\n"
    );
    assert_eq!(
        chat.historical_assistant("<think>\nreason\n</think>\n\nfinal"),
        "final"
    );
    assert_eq!(
        chat.historical_assistant("unfinished <think>"),
        "unfinished <think>"
    );
    assert_eq!(
        chat.finish(&tokenizer).unwrap(),
        [258, tokenizer.encode("\n").unwrap()[0]]
    );
}

#[test]
#[ignore = "requires INFERENCE_TEST_MELLUM_GGUF pointing to the pinned Q8 checkpoint"]
fn pinned_mellum_catalog_recognizes_exact_text_template() {
    let path = std::env::var_os("INFERENCE_TEST_MELLUM_GGUF").expect("checkpoint path");
    let mut gguf = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let embedded = gguf.text("tokenizer.chat_template").unwrap().to_owned();
    let tokenizer = crate::tokenizer::read_tokenizer(&mut gguf, "mellum").unwrap();
    assert_eq!(tokenizer.vocab_size(), 98_304);
    assert_eq!(tokenizer.eos_id(), 28);
    assert_eq!(tokenizer.decode(&[23, 24]).unwrap(), "<think></think>");
    assert_eq!(
        tokenizer.token_bytes(23).unwrap(),
        Some(b"<think>".as_slice())
    );
    assert_eq!(
        tokenizer.token_bytes(24).unwrap(),
        Some(b"</think>".as_slice())
    );
    let chat = ChatTemplate::recognize_for("mellum", &tokenizer, Some(&embedded)).unwrap();
    assert_eq!(
        chat.turn(&tokenizer, "What is 2 + 2?").unwrap(),
        [
            27, 1397, 233, 2821, 359, 255, 52, 523, 255, 52, 65, 28, 233, 27, 8091, 233,
        ]
    );
    assert_eq!(
        tokenizer.encode("abc123 45 πⅣ٢中 <|im_start|>").unwrap(),
        [
            7468, 51, 52, 53, 255, 54, 55, 11694, 72582, 131, 184, 130, 6412, 389, 126, 396, 97,
            2131, 48643,
        ]
    );
}
