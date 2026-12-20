use super::{CompiledSchema, JsonConstraint, state::GrammarState};
use crate::Tokenizer;

fn accepts_full(schema: &CompiledSchema, text: &str) -> bool {
    let mut state = GrammarState::new(schema);
    state.advance_bytes(schema, text.as_bytes()) && state.is_complete()
}

#[test]
fn validates_object_schema_required_types_enum_and_additional_properties() {
    let schema = CompiledSchema::from_json_str(
        r#"{
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "role": {"enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "active": {"type": "boolean"}
          },
          "required": ["name", "age"],
          "additionalProperties": false
        }"#,
    )
    .unwrap();

    assert!(accepts_full(
        &schema,
        r#"{"name":"Ada","age":36,"role":"admin","tags":["rust","cuda"],"active":true}"#
    ));
    assert!(accepts_full(&schema, r#"{"age":0,"name":"B"}"#));
    // Missing required field
    assert!(!accepts_full(&schema, r#"{"name":"Ada"}"#));
    // Float rejected for integer
    assert!(!accepts_full(&schema, r#"{"name":"Ada","age":3.5}"#));
    // Unknown key rejected when additionalProperties: false
    assert!(!accepts_full(
        &schema,
        r#"{"name":"Ada","age":1,"extra":true}"#
    ));
    // Duplicate key rejected
    assert!(!accepts_full(
        &schema,
        r#"{"name":"Ada","name":"Bob","age":1}"#
    ));
    // Invalid enum value rejected
    assert!(!accepts_full(
        &schema,
        r#"{"name":"Ada","age":1,"role":"guest"}"#
    ));
    // Trailing comma rejected
    assert!(!accepts_full(&schema, r#"{"name":"Ada","age":1,}"#));
}

#[test]
fn validates_any_of_nested_objects_and_json_object_mode() {
    let union = CompiledSchema::from_json_str(
        r#"{
          "type": "object",
          "properties": {
            "value": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "nested": {
              "type": "object",
              "properties": {"ok": {"const": true}},
              "required": ["ok"],
              "additionalProperties": false
            }
          },
          "required": ["value", "nested"],
          "additionalProperties": false
        }"#,
    )
    .unwrap();

    assert!(accepts_full(&union, r#"{"value":42,"nested":{"ok":true}}"#));
    assert!(accepts_full(
        &union,
        r#"{"value":null,"nested":{"ok":true}}"#
    ));
    assert!(!accepts_full(
        &union,
        r#"{"value":"nope","nested":{"ok":true}}"#
    ));
    assert!(!accepts_full(
        &union,
        r#"{"value":1,"nested":{"ok":false}}"#
    ));

    let any_obj = CompiledSchema::any_json_object();
    assert!(accepts_full(
        &any_obj,
        r#"{"a":[1,true,null,"hi",{"b":-2.5e3}]}"#
    ));
    assert!(!accepts_full(&any_obj, r#"[1,2,3]"#));
}

#[test]
fn rejects_untrusted_and_malformed_schemas() {
    let deep = format!(
        "{}{}{}",
        r#"{"type":"array","items":"#.repeat(20),
        r#"{"type":"string"}"#,
        "}".repeat(20)
    );
    assert!(CompiledSchema::from_json_str(&deep).is_err());
    assert!(CompiledSchema::from_json_str("false").is_err());
    assert!(CompiledSchema::from_json_str(r#"{"type":"bogus"}"#).is_err());
    assert!(CompiledSchema::from_json_str(r#"{"enum":[]}"#).is_err());
    assert!(CompiledSchema::from_json_str(r#"{"type":"object","required":["missing"]}"#).is_err());
    assert!(CompiledSchema::from_json_str(r##"{"$ref":"#/$defs/missing"}"##).is_err());
}

#[test]
fn token_constraint_masks_disallowed_tokens_and_allows_eos_only_when_complete() {
    let mut tokens = Vec::with_capacity(257);
    let mut types = Vec::with_capacity(257);
    let mut special = 0x100u32;
    for byte in 0u16..=255 {
        let b = byte as u8;
        let printable = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let ch = char::from_u32(if printable { u32::from(b) } else { special }).unwrap();
        if !printable {
            special += 1;
        }
        tokens.push(ch.to_string());
        types.push(1);
    }
    tokens.push("<|im_end|>".to_string());
    types.push(3);
    let tok = Tokenizer::new(tokens, types, Vec::new(), 256).unwrap();

    let schema = CompiledSchema::from_json_str(
        r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#,
    )
    .unwrap();
    let mut constraint = JsonConstraint::new(schema, &tok).unwrap();

    // At start, only whitespace and '{' are allowed; EOS must be masked.
    let mut logits = vec![1.0_f32; tok.vocab_size()];
    constraint.apply_mask(&mut logits, &tok).unwrap();
    assert!(logits[b'{' as usize].is_finite());
    assert!(logits[b'[' as usize].is_infinite());
    assert!(logits[256].is_infinite());

    // Walk through `{"n":7}` byte-by-byte and verify EOS becomes allowed only at the end.
    for &b in br#"{"n":7}"# {
        let mut step_logits = vec![0.0_f32; tok.vocab_size()];
        constraint.apply_mask(&mut step_logits, &tok).unwrap();
        assert!(
            step_logits[b as usize].is_finite(),
            "byte {} masked",
            b as char
        );
        assert!(step_logits[256].is_infinite());
        constraint.advance_token(u32::from(b), &tok).unwrap();
    }
    assert!(constraint.is_complete());
    let mut end_logits = vec![0.0_f32; tok.vocab_size()];
    constraint.apply_mask(&mut end_logits, &tok).unwrap();
    assert!(end_logits[256].is_finite());
}
