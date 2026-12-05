use super::*;

const MODEL: &str = "lfm3";

fn parse(body: &str) -> Result<Responses> {
    responses(body, MODEL, GenerationOptions::default())
}

#[test]
fn text_messages_preserve_order_and_explicit_turns() {
    let request = parse(r#"{"model":"lfm3","store":false,"stream":true,"instructions":"A",
        "input":[{"role":"developer","type":"message","content":[{"type":"input_text","text":"B"}]},
        {"role":"system","content":"C"},{"role":"user","content":"D"},
        {"role":"user","type":"message","content":[{"type":"input_text","text":"E"}]},
        {"role":"assistant","type":"message","id":"msg_1","status":"completed","content":[{"type":"output_text","text":"F"}]},
        {"role":"user","content":"G"}],"tools":[],"tool_choice":"auto","parallel_tool_calls":true,
        "reasoning":{"effort":"none"},"include":["reasoning.encrypted_content"],
        "prompt_cache_key":"affinity","client_metadata":{"a":"b"}}"#).ok().unwrap();
    assert_eq!(request.system.as_deref(), Some("A\n\nB\n\nC"));
    assert_eq!(request.history, vec![("D\n\nE".into(), "F".into())]);
    assert_eq!(request.turn.user, "G");
    assert!(request.turn.stream);
}

#[test]
fn rejects_non_text_or_unfinished_history_and_unsupported_options() {
    for body in [
        r#"{"model":"lfm3","input":"Hi","tools":[{"type":"function"}]}"#,
        r#"{"model":"lfm3","input":"Hi","store":true}"#,
        r#"{"model":"lfm3","input":"Hi","previous_response_id":"resp_1"}"#,
        r#"{"model":"lfm3","input":"Hi","reasoning":{"effort":"high"}}"#,
        r#"{"model":"lfm3","input":[{"role":"user","content":[{"type":"input_image","image_url":"local"}]}]}"#,
        r#"{"model":"lfm3","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}"#,
        r#"{"model":"lfm3","input":[{"role":"user","content":"first"},{"role":"developer","content":"late"},{"role":"user","content":"last"}]}"#,
        r#"{"model":"lfm3","input":"Hi","max_output_tokens":0}"#,
        r#"{"model":"lfm3","input":"Hi","temperature":1e500}"#,
        r#"{"model":"lfm3","input":"Hi","top_p":0}"#,
    ] {
        assert!(parse(body).is_err(), "accepted: {body}");
    }
    let missing = parse(r#"{"model":"wrong","input":"Hi"}"#).err().unwrap();
    assert_eq!(missing.status, 404);
}

#[test]
fn native_parameters_and_context_are_explicit() {
    let turn = turn(r#"{"user":"hello","stream":false,"max_output_tokens":8,"temperature":0.7,"top_k":7,"top_p":0.9,"seed":14}"#, GenerationOptions::default()).ok().unwrap();
    assert_eq!(turn.options.max_new_tokens, 8);
    assert_eq!(turn.options.sampling.top_k, 7);
    assert_eq!(turn.options.sampling.seed, 14);
    assert_eq!(turn.options.sampling.temperature, 0.7);
    assert!(create_session(r#"{"model":"lfm3","context":4097}"#, MODEL, 4096).is_err());
    assert!(create_session(r#"{"model":"lfm3","context":0}"#, MODEL, 4096).is_err());
    assert!(empty(r#"{"unknown":null}"#).is_err());
}
