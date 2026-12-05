use super::*;

fn event(name: &str, data: &str, ms: u64) -> TimedEvent {
    TimedEvent {
        name: name.into(),
        data: data.into(),
        at: Duration::from_millis(ms),
    }
}

#[test]
fn collects_responses_text_and_usage() {
    let response = ClientResponse {
        status: 200,
        body: String::new(),
        events: vec![
            event("response.output_text.delta", r#"{"delta":"Hi"}"#, 12),
            event("response.output_text.delta", r#"{"delta":"!"}"#, 18),
            event(
                "response.incomplete",
                r#"{"response":{"status":"incomplete","output":[{"content":[{"text":"Hi!"}]}],"usage":{"input_tokens":15,"output_tokens":8,"input_tokens_details":{"cached_tokens":0}}}}"#,
                30,
            ),
        ],
        elapsed: Duration::from_millis(31),
    };
    let result = ApiResult::from_response(response, Mode::Responses).unwrap();
    assert_eq!(result.sample.text, "Hi!");
    assert_eq!(result.sample.terminal, "token_limit");
    assert_eq!(result.sample.output_tokens, 8);
    assert_eq!(result.sample.ttft, Duration::from_millis(12));
    assert_eq!(
        result.sample.decode_interval(),
        Some(Duration::from_millis(6))
    );
}

#[test]
fn collects_native_ids_and_cached_usage() {
    let response = ClientResponse {
        status: 200,
        body: String::new(),
        events: vec![
            event("text.delta", r#"{"delta":"a"}"#, 10),
            event(
                "session.completed",
                r#"{"result":{"text":"a","token_ids":[4,7],"input_tokens":11,"output_tokens":2,"cached_tokens":25,"stop_reason":"end_of_sequence"}}"#,
                20,
            ),
        ],
        elapsed: Duration::from_millis(21),
    };
    let result = ApiResult::from_response(response, Mode::Cached).unwrap();
    assert_eq!(result.sample.ids.as_deref().unwrap(), [4, 7]);
    assert_eq!(result.sample.cached_tokens, 25);
    assert_eq!(result.sample.terminal, "end_of_sequence");
    assert!(result.sample.decode_interval().is_none());
}
