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
        queue_wait: None,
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

fn history_response(input: usize) -> ClientResponse {
    ClientResponse {
        status: 200,
        body: String::new(),
        events: vec![
            event("response.output_text.delta", r#"{"delta":"a"}"#, 10),
            event(
                "response.completed",
                &r#"{"response":{"status":"completed","output":[{"content":[{"text":"a"}]}],"usage":{"input_tokens":INPUT,"output_tokens":2,"input_tokens_details":{"cached_tokens":25}}}}"#
                    .replace("INPUT", &input.to_string()),
                20,
            ),
        ],
        elapsed: Duration::from_millis(21),
        queue_wait: None,
    }
}

#[test]
fn rejects_cached_usage_above_total_input() {
    let error = ApiResult::from_response(history_response(11), Mode::History)
        .err()
        .expect("impossible usage must fail");
    assert_eq!(error.to_string(), "cached tokens exceed input");
}

#[test]
fn collects_history_response_cached_usage() {
    let result = ApiResult::from_response(history_response(36), Mode::History).unwrap();
    assert_eq!(result.sample.input_tokens, 11);
    assert!(result.sample.ids.is_none());
    assert_eq!(result.sample.cached_tokens, 25);
    assert_eq!(result.sample.terminal, "end_of_sequence");
    assert!(result.sample.decode_interval().is_none());
}

#[test]
fn remote_client_reads_optional_queue_wait_header() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(&mut socket);
        let mut line = String::new();
        loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
        }
        drop(reader);
        socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-Inference-Queue-Wait-Us: 1250\r\n\r\nevent: response.completed\ndata: {}\r\n\r\n").unwrap();
    });
    let response = connect(port, "GET", "/health", None, true).unwrap();
    assert_eq!(response.queue_wait, Some(Duration::from_micros(1250)));
    server.join().unwrap();
}

#[test]
fn history_body_contains_complete_turns() {
    let body = responses_body(&[("a", "b")], "c", 8);
    let parsed = json::parse(&body).unwrap();
    assert_eq!(
        parsed.field("max_output_tokens").unwrap().number().unwrap(),
        "8"
    );
    let Value::Array(input) = parsed.field("input").unwrap() else {
        panic!("missing messages")
    };
    assert_eq!(input.len(), 3);
}
