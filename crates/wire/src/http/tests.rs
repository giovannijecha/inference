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
            "{method} /v1/sessions/1 HTTP/1.1\r\nHost: 127.0.0.1:{{port}}\r\n\r\n"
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
            "Content-Type: application/json\r\nContent-Length: 1048577\r\n\r\n",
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
