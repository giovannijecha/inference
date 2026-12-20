use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use super::*;

const FOOTER: &str = "data: {\"stop\":true,\"tokens\":[],\"timings\":{\"prompt_n\":7,\"prompt_ms\":12.5,\"cache_n\":0}}\n\n";
const TOKEN: &str = "data: {\"stop\":false,\"tokens\":[45]}\n\n";

#[test]
fn launcher_uses_local_cpu_options_and_private_scratch() {
    let scratch = Scratch::new().unwrap();
    let dir = scratch.0.clone();
    let model = Path::new("model.gguf");
    let cmd = server_command(
        Path::new("llama-server"),
        model,
        768,
        49152,
        &dir,
        Device::Cpu(inference_engine::CpuKernel::Scalar),
    );
    assert_eq!(cmd.get_current_dir(), Some(dir.as_path()));
    assert_eq!(cmd.get_program(), "llama-server");
    assert!(cmd.get_args().eq([
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        "49152",
        "--no-webui",
        "--no-warmup",
        "-m",
        "model.gguf",
        "-c",
        "768",
        "-lm",
        "none",
        "--device",
        "none",
        "-ngl",
        "0",
        "-np",
        "1",
        "-t",
        "1",
        "-tb",
        "1",
        "-ctk",
        "f32",
        "-ctv",
        "f32",
        "-fa",
        "off",
        "--no-repack",
        "--no-cache-prompt",
        "--cache-reuse",
        "0",
        "--cache-ram",
        "0",
    ]));
    fs::write(dir.join("temporary"), b"test").unwrap();
    drop(scratch);
    assert!(!dir.exists());
}

#[test]
fn launcher_uses_full_cuda_placement_and_f32_kv() {
    let scratch = Scratch::new().unwrap();
    let cmd = server_command(
        Path::new("llama-server"),
        Path::new("model.gguf"),
        512,
        49152,
        &scratch.0,
        Device::cuda(0),
    );
    let args: Vec<_> = cmd.get_args().map(|arg| arg.to_str().unwrap()).collect();
    let pair = |flag, value| args.windows(2).any(|items| items == [flag, value]);
    for (flag, value) in [
        ("--device", "CUDA0"),
        ("-ngl", "all"),
        ("--fit", "off"),
        ("-c", "512"),
        ("-ctk", "f32"),
        ("-ctv", "f32"),
        ("-fa", "on"),
        ("-b", "512"),
        ("-ub", "512"),
    ] {
        assert!(pair(flag, value), "missing {flag} {value}");
    }
    assert!(args.contains(&"--offline"));
    assert!(args.contains(&"--no-cache-prompt"));
    assert!(!args.contains(&"--no-repack"));
}

#[test]
fn rejects_remote_model_and_notices_early_child_exit() {
    let exe = env::current_exe().unwrap();
    assert_eq!(
        local_file(Path::new("https://example.invalid/model.gguf"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    #[cfg(windows)]
    assert_eq!(
        local_file(Path::new(r"\\example.invalid\models\model.gguf"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // The Rust test harness rejects the server's command-line options and exits.
    let Err(error) = Reference::start(
        &exe,
        &exe,
        256,
        Device::Cpu(inference_engine::CpuKernel::Scalar),
    ) else {
        panic!("a non-server executable became ready");
    };
    assert!(
        error.to_string().contains("exited during startup"),
        "{error}"
    );
}

#[test]
fn health_requires_ready_json_not_just_a_listening_socket() {
    for (status, json, expected) in [(503, "{}", false), (200, r#"{"status":"ok"}"#, true)] {
        exchange(
            |socket| {
                let (request, body) = read_request(socket);
                assert_eq!(request, "GET /health HTTP/1.1");
                assert!(body.is_empty());
                fixed(socket, status, "application/json", json);
            },
            |port| {
                assert_eq!(
                    health(port, Instant::now() + PROBE_TIMEOUT).unwrap(),
                    expected
                )
            },
        );
    }
    exchange(
        |socket| {
            read_request(socket);
            fixed(socket, 200, "application/json", r#"{"status":"loading"}"#);
        },
        |port| {
            assert_eq!(
                health(port, Instant::now() + PROBE_TIMEOUT)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidData
            )
        },
    );
}

#[test]
fn tokenizer_preserves_text_and_disables_special_tokens() {
    let text = "caffè 🦀 <|control|> \"\\\r\n\t\0";
    exchange(
        |socket| {
            let (request, body) = read_request(socket);
            assert_eq!(request, "POST /tokenize HTTP/1.1");
            let args = json::parse(&body).unwrap();
            assert!(
                matches!(args.field("content").unwrap(), json::Value::String(value) if value == text)
            );
            for field in ["add_special", "parse_special", "with_pieces"] {
                assert!(!args.field(field).unwrap().boolean().unwrap());
            }
            fixed(
                socket,
                200,
                "application/json; charset=utf-8",
                r#"{"tokens":[0,3,32000]}"#,
            );
        },
        |port| assert_eq!(tokenize(port, text).unwrap(), [0, 3, 32000]),
    );
}

#[test]
fn completion_uses_exact_ids_and_decodes_chunked_sse() {
    exchange(
        |socket| {
            let (request, body) = read_request(socket);
            assert_eq!(request, "POST /completion HTTP/1.1");
            let args = json::parse(&body).unwrap();
            assert_eq!(args.field("prompt").unwrap().ids().unwrap(), [11, 0, 2048]);
            for field in ["stream", "return_tokens"] {
                assert!(args.field(field).unwrap().boolean().unwrap());
            }
            assert!(!args.field("cache_prompt").unwrap().boolean().unwrap());
            for (field, value) in [
                ("n_predict", "3"),
                ("temperature", "-1"),
                ("n_cache_reuse", "0"),
                ("repeat_penalty", "1"),
                ("repeat_last_n", "0"),
                ("presence_penalty", "0"),
                ("frequency_penalty", "0"),
                ("dry_multiplier", "0"),
            ] {
                assert_eq!(args.field(field).unwrap().number().unwrap(), value);
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: Chunked\r\n\r\n").unwrap();
            let first = ": ping\r\n\r\ndata: {\"content\":\"è\",\r\ndata:\"tokens\":[50,51],\"stop\":false}\r\n\r\n";
            let split = first.find('è').unwrap() + 1;
            chunk(socket, &first.as_bytes()[..split]);
            chunk(socket, &first.as_bytes()[split..]);
            for data in [TOKEN, FOOTER, "data: [DONE]\n\n"] {
                chunk(socket, data.as_bytes());
            }
            socket.write_all(b"0\r\nX-Test: trailer\r\n\r\n").unwrap();
        },
        |port| {
            let m = run(port, &[11, 0, 2048], 3).unwrap();
            assert_eq!(m.ids, [50, 51, 45]);
            assert_eq!(m.prompt_tokens, 7); // Taken from the server, not the input array size.
            assert_eq!(m.prompt_ms, 12.5);
            assert!(m.ttft_ms.is_finite() && m.ttft_ms >= 0.0);
            assert!(m.decode_ms.is_finite() && m.decode_ms >= 0.0);
        },
    );
}

#[test]
fn wall_times_use_first_and_last_id_not_end_of_response() {
    struct Paced<'a, const N: usize>(std::array::IntoIter<&'a str, N>);
    impl<const N: usize> Read for Paced<'_, N> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let Some(data) = self.0.next() else {
                return Ok(0);
            };
            thread::sleep(Duration::from_millis(15));
            buf[..data.len()].copy_from_slice(data.as_bytes());
            Ok(data.len())
        }
    }
    let start = Instant::now();
    let m = stream::measure(Paced([TOKEN, TOKEN, FOOTER].into_iter()), start).unwrap();
    assert_eq!(m.ids, [45, 45]);
    assert!(m.ttft_ms >= 15.0 && m.decode_ms >= 15.0, "{m:?}");
    assert!(
        millis(start.elapsed()) - m.ttft_ms - m.decode_ms >= 14.0,
        "{m:?}"
    );
    let m = stream::measure(Paced([TOKEN, FOOTER].into_iter()), Instant::now()).unwrap();
    assert_eq!(m.decode_ms, 0.0);
}

#[test]
fn incomplete_or_invalid_stream_is_not_a_measurement() {
    for reply in [
        TOKEN.to_owned(),
        format!("{TOKEN}{}", FOOTER.trim_end()),
        FOOTER.to_owned(),
        format!("{TOKEN}{FOOTER}{TOKEN}"),
        format!("{TOKEN}data: [DONE]\n\n"),
        format!(
            "{TOKEN}data: {{\"stop\":true,\"timings\":{{\"prompt_n\":2,\"prompt_ms\":1e999}}}}\n\n"
        ),
        format!(
            "{TOKEN}data: {{\"stop\":true,\"timings\":{{\"prompt_n\":2,\"prompt_ms\":1,\"cache_n\":1}}}}\n\n"
        ),
        format!(
            "{TOKEN}data: {{\"stop\":true,\"truncated\":true,\"timings\":{{\"prompt_n\":2,\"prompt_ms\":1}}}}\n\n"
        ),
    ] {
        assert_eq!(
            stream::measure(reply.as_bytes(), Instant::now())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
    }
    let error = b"data: {\"error\":{\"message\":\"not for logs\"}}\n\n";
    let err = stream::measure(error.as_slice(), Instant::now()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Other);
    assert!(!err.to_string().contains("not for logs"));
}

#[test]
fn rejects_ambiguous_oversized_and_truncated_http_framing() {
    for headers in [
        "Content-Length: 1\r\nTransfer-Encoding: chunked",
        "Content-Length: 4294967296",
        "Transfer-Encoding: gzip, chunked",
        "Content-Length: 4\r\nContent-Length: 4",
    ] {
        exchange(
            |socket| {
                read_request(socket);
                write!(socket, "HTTP/1.1 200 OK\r\n{headers}\r\n\r\n").unwrap();
            },
            |port| {
                let result = http::request(port, "/health", None, Instant::now() + PROBE_TIMEOUT);
                assert!(matches!(result, Err(e) if e.kind() == ErrorKind::InvalidData));
            },
        );
    }
    for (framing, body) in [
        ("Content-Length: 10", "{}"),
        ("Transfer-Encoding: chunked", "2\r\n{}\r\n"),
    ] {
        exchange(
            |socket| {
                read_request(socket);
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{framing}\r\n\r\n{body}"
                )
                .unwrap();
            },
            |port| {
                let response =
                    http::request(port, "/health", None, Instant::now() + PROBE_TIMEOUT).unwrap();
                assert_eq!(
                    response.json_body("/health").unwrap_err().kind(),
                    ErrorKind::UnexpectedEof
                );
            },
        );
    }
}

#[test]
fn refuses_redirects_and_times_out_on_partial_headers() {
    exchange(
        |socket| {
            read_request(socket);
            socket.write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: https://example.invalid\r\nContent-Length: 0\r\n\r\n").unwrap();
        },
        |port| {
            assert!(
                tokenize(port, "x")
                    .unwrap_err()
                    .to_string()
                    .contains("HTTP 307")
            )
        },
    );
    exchange(
        |socket| {
            read_request(socket);
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\n");
            thread::sleep(Duration::from_millis(200));
        },
        |port| {
            let result = health(port, Instant::now() + Duration::from_millis(100));
            assert!(
                matches!(result, Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock))
            );
        },
    );
}

#[test]
fn json_validates_integer_ids_and_unicode() {
    let value = json::parse(r#"{"content":"a\ud83e\udd80\u0000"}"#).unwrap();
    assert!(matches!(value.get("content"), Some(json::Value::String(s)) if s == "a🦀\0"));
    for invalid in [
        r#"{"ids":[],"\u0069ds":[]}"#,
        r#""\ud800""#,
        r#"{"x":01}"#,
        "[1,]",
        "[] trailing",
    ] {
        assert!(json::parse(invalid).is_err());
    }
    for invalid in ["[-1]", "[4294967296]", "[1.0]", r#"["1"]"#] {
        assert!(json::parse(invalid).unwrap().ids().is_err());
    }
}

fn exchange<T>(server: impl FnOnce(&mut TcpStream) + Send, client: impl FnOnce(u16) -> T) -> T {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    thread::scope(|scope| {
        let handle = scope.spawn(move || {
            let end = Instant::now() + Duration::from_secs(3);
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e) if e.kind() == ErrorKind::WouldBlock && Instant::now() < end => {
                        thread::sleep(Duration::from_millis(1))
                    }
                    Err(e) => panic!("fake server accept: {e}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            server(&mut socket);
        });
        let result = client(port);
        handle.join().unwrap();
        result
    })
}

fn read_request(socket: &mut TcpStream) -> (String, String) {
    let mut reader = BufReader::new(socket);
    let mut request = String::new();
    assert!(reader.read_line(&mut request).unwrap() > 0);
    let mut length = 0;
    loop {
        let mut header = String::new();
        assert!(reader.read_line(&mut header).unwrap() > 0);
        if header == "\r\n" {
            break;
        }
        if let Some(value) = header.strip_prefix("Content-Length: ") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    (
        request.trim_end().to_owned(),
        String::from_utf8(body).unwrap(),
    )
}

fn fixed(socket: &mut TcpStream, status: u16, kind: &str, body: &str) {
    write!(
        socket,
        "HTTP/1.1 {status} Test\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
}

fn chunk(socket: &mut TcpStream, bytes: &[u8]) {
    write!(socket, "{:X};test=true\r\n", bytes.len()).unwrap();
    socket.write_all(bytes).unwrap();
    socket.write_all(b"\r\n").unwrap();
}
