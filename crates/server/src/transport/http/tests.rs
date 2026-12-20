use super::*;
use std::net::{Ipv4Addr, TcpListener};
use std::thread;

fn receive(request: String) -> Result<Request, HttpError> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        read_request(&mut socket, port)
    });
    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    client
        .write_all(request.replace("{port}", &port.to_string()).as_bytes())
        .unwrap();
    drop(client);
    server.join().unwrap()
}

#[test]
fn reads_json_and_bodyless_requests() {
    let body = r#"{"prompt":"café"}"#;
    let post = receive(format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost:{{port}}\r\nAccept: application/json\r\nUser-Agent: test\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ))
    .unwrap();
    assert_eq!(post.method, "POST");
    assert_eq!(post.path, "/v1/responses");
    assert_eq!(post.body, body);
    for method in ["GET", "DELETE"] {
        let request = receive(format!(
            "{method} /v1/models/1 HTTP/1.1\r\nHost: 127.0.0.1:{{port}}\r\n\r\n"
        ))
        .unwrap();
        assert_eq!(request.method, method);
        assert!(request.body.is_empty());
    }
}

#[test]
fn rejects_invalid_framing_and_media() {
    let base = "POST / HTTP/1.1\r\nHost: localhost:{port}\r\n";
    let cases = [
        ("Content-Type: application/json\r\n\r\n", 411),
        (
            "Content-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}",
            415,
        ),
        (
            "Content-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            400,
        ),
        (
            "Content-Type: application/json\r\nContent-Length: 16777217\r\n\r\n",
            413,
        ),
        ("Transfer-Encoding: chunked\r\n\r\n", 501),
        ("Origin: http://localhost\r\n\r\n", 403),
    ];
    for (suffix, status) in cases {
        let result = receive(format!("{base}{suffix}"));
        assert_eq!(result.err().unwrap().status, status, "{suffix}");
    }
    let wrong_host = receive("GET / HTTP/1.1\r\nHost: example.com\r\n\r\n".to_owned());
    assert_eq!(wrong_host.err().unwrap().status, 403);
    let oversized_headers = receive(format!(
        "GET / HTTP/1.1\r\nHost: localhost:{{port}}\r\nX-Fill: {}\r\n\r\n",
        "x".repeat(MAX_HEADERS)
    ));
    assert_eq!(oversized_headers.err().unwrap().status, 431);
    let extra = receive("GET / HTTP/1.1\r\nHost: localhost:{port}\r\n\r\nextra".to_owned());
    assert!(extra.unwrap().body.is_empty());
}

#[test]
fn writes_json_and_sse_with_connection_close() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let writer = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        write_json(&mut socket, 404, r#"{"error":"missing"}"#).unwrap();
    });
    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    writer.join().unwrap();
    assert!(response.starts_with("HTTP/1.1 404 Not Found\r\n"));
    assert!(response.contains("Content-Length: 19\r\n"));
    assert!(response.ends_with("\r\n\r\n{\"error\":\"missing\"}"));

    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let writer = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        start_sse(&mut socket).unwrap();
        write_sse(
            &mut socket,
            Some("response.output_text.delta"),
            r#"{"delta":"hi"}"#,
        )
        .unwrap();
        finish_sse(&mut socket).unwrap();
    });
    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    response.clear();
    client.read_to_string(&mut response).unwrap();
    writer.join().unwrap();
    assert!(response.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
    assert!(response.contains("Connection: close\r\n"));
    assert!(response.ends_with("event: response.output_text.delta\ndata: {\"delta\":\"hi\"}\n\n"));
}

#[test]
fn handles_expect_100_continue_and_rejects_unknown_expect() {
    // 1. Two-phase client (PowerShell / .NET style): waits for 100 Continue before sending body.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let req = read_request(&mut socket, port).unwrap();
        write_json(&mut socket, 200, r#"{"ok":true}"#).unwrap();
        req
    });
    let body = r#"{"model":"qwen","messages":[]}"#;
    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    client.write_all(headers.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut interim = [0u8; 25];
    client.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    client.write_all(body.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut final_resp = String::new();
    client.read_to_string(&mut final_resp).unwrap();
    let req = server.join().unwrap();
    assert_eq!(req.path, "/v1/chat/completions");
    assert_eq!(req.body, body);
    assert!(final_resp.starts_with("HTTP/1.1 200 OK\r\n"));

    // 2. Case-insensitive 100-CONTINUE when body already arrived: succeeds without blocking.
    let immediate = receive(format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{{port}}\r\nContent-Type: application/json\r\nExpect: 100-CONTINUE\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ))
    .unwrap();
    assert_eq!(immediate.body, body);

    // 3. Invalid header with Expect: 100-continue returns error without sending 100 Continue.
    let rejected_media = receive(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{port}\r\nContent-Type: text/plain\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n"
            .to_owned(),
    );
    assert_eq!(rejected_media.err().unwrap().status, 415);

    // 4. Unsupported Expect token fails explicitly with 417.
    let unsupported = receive(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{port}\r\nContent-Type: application/json\r\nExpect: custom-token\r\nContent-Length: 2\r\n\r\n{}"
            .to_owned(),
    );
    assert_eq!(unsupported.err().unwrap().status, 417);
}

#[test]
fn serves_multiple_keep_alive_requests_on_one_connection() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = Vec::new();
        let mut seen = Vec::new();
        loop {
            match read_request_buffered(&mut socket, port, &mut buf, !seen.is_empty()).unwrap() {
                None => break,
                Some(req) => {
                    let ka = req.keep_alive;
                    seen.push((req.path, req.body, ka));
                    write_json_response(
                        &mut socket,
                        200,
                        r#"{"ok":true}"#,
                        Some("balanced"),
                        None,
                        ka,
                    )
                    .unwrap();
                    if !ka {
                        break;
                    }
                }
            }
        }
        seen
    });

    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    let req1 =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\n\r\n");
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    );
    client.write_all(req1.as_bytes()).unwrap();
    client.write_all(req2.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut raw = String::new();
    client.read_to_string(&mut raw).unwrap();
    let seen = server.join().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], ("/health".into(), String::new(), true));
    assert_eq!(seen[1], ("/v1/chat/completions".into(), "{}".into(), false));
    assert!(raw.contains("Connection: keep-alive\r\n"));
    assert!(raw.contains("Connection: close\r\n"));
}

#[test]
fn rejects_ambiguous_credentials() {
    for headers in [
        "Authorization: Bearer a\r\nAuthorization: Bearer b",
        "x-api-key: a\r\nAuthorization: Bearer b",
        "X-Api-Key: a\r\nx-api-key: b",
    ] {
        let r = receive(format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost:{{port}}\r\n{headers}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
        ));
        assert_eq!(r.err().unwrap().status, 400);
    }
}
