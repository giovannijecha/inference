use super::*;

#[test]
fn parses_xml_and_json_tool_calls_with_thinking_and_typed_params() {
    let tools = vec![ToolDefinition {
        name: "read_file".into(),
        description: "Reads a file".into(),
        parameters_json:
            r#"{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"recursive":{"type":"boolean"}}}"#
                .into(),
    }];

    let xml = "<think>\nNeed to inspect main.rs\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n50\n</parameter>\n<parameter=recursive>\nfalse\n</parameter>\n</function>\n</tool_call>";
    let parsed = parse_assistant_output(xml, &tools);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Need to inspect main.rs")
    );
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "read_file");
    let args = json::parse(&parsed.tool_calls[0].arguments_json).unwrap();
    assert_eq!(
        args.get("path").and_then(Value::as_str),
        Some("src/main.rs")
    );
    assert_eq!(args.get("limit").and_then(Value::as_u64), Some(50));
    assert_eq!(args.get("recursive").and_then(Value::as_bool), Some(false));

    let json_style = r#"Checking now.<tool_call>{"name":"read_file","arguments":{"path":"Cargo.toml","limit":10}}</tool_call>"#;
    let parsed2 = parse_assistant_output(json_style, &tools);
    assert_eq!(parsed2.content, "Checking now.");
    assert_eq!(parsed2.tool_calls.len(), 1);
    assert_eq!(parsed2.tool_calls[0].name, "read_file");
}

#[test]
fn parses_message_thinking_text_and_tool_calls() {
    let raw = concat!(
        "<|message_model|><|content_thinking|>Need weather in Rome.<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        r#"{"name":"get_weather","args":{"city":"Rome","units":"metric"}}"#,
        "<|end_message|>"
    );
    let parsed = parse_assistant_output(raw, &[]);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Need weather in Rome.")
    );
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(
        parsed.tool_calls[0].arguments_json,
        r#"{"city":"Rome","units":"metric"}"#
    );

    let plain = "<|message_model|><|content_text|>Rome is sunny.<|end_message|>";
    let parsed2 = parse_assistant_output(plain, &[]);
    assert_eq!(parsed2.reasoning_content, None);
    assert_eq!(parsed2.content, "Rome is sunny.");
    assert!(parsed2.tool_calls.is_empty());

    // Output starting right after prefilled `<|message_model|><|content_text|>`
    let prefilled = "OK<|end_message|>";
    let parsed3 = parse_assistant_output(prefilled, &[]);
    assert_eq!(parsed3.content, "OK");
    assert!(parsed3.tool_calls.is_empty());
}

#[test]
fn formats_message_chat_prompt_with_tools_and_effort() {
    use crate::Tokenizer;
    use crate::prompt::template::ChatTemplate;
    let mut tokens: Vec<String> = (0..256)
        .map(|b| {
            let cp = match b {
                0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => b as u32,
                0x00..=0x20 => 0x100 + b as u32,
                0x7F..=0xA0 => 0x121 + (b - 0x7F) as u32,
                0xAD => 0x143,
                _ => unreachable!(),
            };
            char::from_u32(cp).unwrap().to_string()
        })
        .collect();
    let mut types = vec![1_i32; 256];
    for ctrl in [
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ] {
        tokens.push(ctrl.into());
        types.push(3);
    }
    let eos = (tokens.len() - 1) as u32;
    let tok = Tokenizer::new(tokens, types, vec![], eos).unwrap();
    assert!(
        ChatTemplate::recognize_for(crate::arch::profiles::Framing::Messages, &tok, None).is_some()
    );

    let ctrl = messages::MessageControls::from_tokenizer(&tok).unwrap();
    let tools = vec![ToolDefinition {
        name: "get_weather".into(),
        description: "Get weather".into(),
        parameters_json: r#"{"properties":{"city":{"type":"string"}},"type":"object"}"#.into(),
    }];
    let messages = vec![
        ChatMessage::text(ChatRole::System, "Be concise."),
        ChatMessage::text(ChatRole::User, "Weather in Rome?"),
        ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "get_weather".into(),
                arguments_json: r#"{"city":"Rome"}"#.into(),
            }],
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: "22C sunny".into(),
            tool_calls: vec![],
            tool_call_id: Some("call_1".into()),
            name: None,
        },
    ];
    let (ids, boundary) =
        messages::format_message_prompt(&tok, &ctrl, &messages, &tools, &ToolChoice::Auto, false)
            .unwrap();
    assert!(boundary > 0 && boundary < ids.len());
    assert_eq!(ids[0], ctrl.msg_system);
    assert!(ids.contains(&ctrl.content_xml));
    assert!(ids.contains(&ctrl.content_invoke_tool_json));
    assert!(ids.contains(&ctrl.msg_tool));
    assert_eq!(*ids.last().unwrap(), ctrl.msg_model);
    let decoded = tok.decode(&ids).unwrap();
    assert!(decoded.contains("tool_declare"));
    assert!(decoded.contains("Thinking effort level: 0"));
    assert!(decoded.contains(r#"{"name":"get_weather","args":{"city":"Rome"}}"#));
    assert!(decoded.contains("get_weather<|content_text|>22C sunny"));
}
