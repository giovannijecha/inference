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
    assert!(parse_with_limits("[[1]]", 1, 100).is_err());
    assert!(parse_with_limits("[1,2,3]", 8, 2).is_err());

    let obj = parse(r#"{"u":42,"neg":-5,"f":1.5,"s":"ok","b":false,"a":[1]}"#).unwrap();
    assert_eq!(obj.get("u").and_then(Value::as_u64), Some(42));
    assert_eq!(obj.get("u").and_then(Value::as_usize), Some(42));
    assert_eq!(obj.get("neg").and_then(Value::as_u64), None);
    assert_eq!(obj.get("f").and_then(Value::as_f64), Some(1.5));
    assert_eq!(obj.get("s").and_then(Value::as_str), Some("ok"));
    assert_eq!(obj.get("b").and_then(Value::as_bool), Some(false));
    assert_eq!(
        obj.get("a").and_then(Value::as_array).map(<[_]>::len),
        Some(1)
    );
    assert!(obj.as_object().is_some());
}
