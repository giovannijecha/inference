use super::*;

#[test]
fn parses_and_quotes_unicode() {
    let value = parse(r#"{"text":"a\ud83e\udd80\u0000","ids":[1,2],"ok":true}"#).unwrap();
    assert!(matches!(value.get("text"), Some(Value::String(text)) if text == "a🦀\0"));
    assert_eq!(value.field("ids").unwrap().ids().unwrap(), [1, 2]);
    assert!(value.field("ok").unwrap().boolean().unwrap());
    assert_eq!(quote("a\n\"🦀"), "\"a\\n\\\"🦀\"");
}

#[test]
fn rejects_invalid_json_and_structure_limits() {
    for text in [
        r#"{"x":1,"x":2}"#,
        "[1,]",
        r#""\ud800""#,
        "01",
        "true false",
    ] {
        assert!(parse(text).is_err(), "{text}");
    }
    assert!(
        parse(&format!(
            "{}0{}",
            "[".repeat(MAX_DEPTH + 1),
            "]".repeat(MAX_DEPTH + 1)
        ))
        .is_err()
    );
    assert!(parse("[1.2]").unwrap().ids().is_err());
}
