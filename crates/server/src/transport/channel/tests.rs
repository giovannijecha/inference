use super::*;
use std::{io::Read, net::Ipv4Addr};

fn get(port: u16) -> TcpStream {
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    write!(
        stream,
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
    )
    .unwrap();
    stream
}

#[test]
fn delivers_only_after_terminal_frame_is_written() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 2).unwrap();
    let mut client = get(port);
    let Event::Request {
        id,
        request,
        mut sink,
        ..
    } = transport.recv().unwrap()
    else {
        panic!("expected request");
    };
    assert_eq!(request.path, "/health");
    assert!(matches!(transport.try_recv(), Err(TryRecvError::Empty)));
    sink.send(Frame::json(200, "{\"ok\":true}".into())).unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(response.contains("{\"ok\":true}"));
    let Event::Delivered {
        id: delivered,
        successful,
    } = transport.recv().unwrap()
    else {
        panic!("expected delivery");
    };
    assert_eq!(delivered, id);
    assert!(successful);
}

#[test]
fn dropping_sink_reports_uncertain_delivery() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 1).unwrap();
    let _client = get(port);
    let Event::Request { id, sink, .. } = transport.recv().unwrap() else {
        panic!("expected request");
    };
    drop(sink);
    let Event::Delivered {
        id: delivered,
        successful,
    } = transport.recv().unwrap()
    else {
        panic!("expected delivery");
    };
    assert_eq!(delivered, id);
    assert!(!successful);
}

#[test]
fn oversized_frame_fails_without_truncating_following_result() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 1).unwrap();
    let mut client = get(port);
    let Event::Request { mut sink, .. } = transport.recv().unwrap() else {
        panic!("expected request");
    };
    let error = sink
        .send(Frame::json(
            200,
            "x".repeat(QUEUED_BYTES_PER_CONNECTION + 1),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    sink.send(Frame::json(200, "{}".into())).unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.ends_with("{}"));
}

#[test]
fn full_socket_queue_returns_explicit_429() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 1).unwrap();
    let _active = get(port);
    let Event::Request { sink, .. } = transport.recv().unwrap() else {
        panic!("expected active request");
    };
    let clients = (0..6).map(|_| get(port)).collect::<Vec<_>>();
    thread::sleep(Duration::from_millis(50));
    let mut rejected = 0;
    for mut client in clients {
        client
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut response = String::new();
        let _ = client.read_to_string(&mut response);
        if response.starts_with("HTTP/1.1 429 Too Many Requests") {
            rejected += 1;
        }
    }
    assert!(rejected > 0);
    drop(sink);
}

#[test]
fn ingress_stages_eight_connections_while_worker_is_busy() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 8).unwrap();
    let mut first = get(port);
    let Event::Request { mut sink, .. } = transport.recv_timeout(Duration::from_secs(5)).unwrap()
    else {
        panic!("expected active request");
    };
    let clients = (0..8).map(|_| get(port)).collect::<Vec<_>>();
    // The worker cannot take another socket before the first terminal frame.
    // The bounded ingress must still stage the whole burst.
    thread::sleep(Duration::from_millis(50));
    sink.send(Frame::json(200, "{}".into())).unwrap();
    first
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut response = String::new();
    first.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200 OK"));
    // Reply to every staged request before reading the clients. The OS may
    // accept established connections in a different order than connect().
    for _ in &clients {
        loop {
            match transport.recv_timeout(Duration::from_secs(5)).unwrap() {
                Event::Request { mut sink, .. } => {
                    sink.send(Frame::json(200, "{}".into())).unwrap();
                    break;
                }
                Event::Delivered { successful, .. } => assert!(successful),
                Event::Fatal(error) => panic!("transport failure: {error}"),
            }
        }
    }
    for mut client in clients {
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200 OK"));
    }
}

#[test]
fn stalled_writer_hits_frame_and_byte_backpressure() {
    let (sender, receiver) = mpsc::sync_channel(FRAMES_PER_CONNECTION);
    let occupied = Arc::new(AtomicUsize::new(0));
    let mut sink = ChannelSink {
        messages: false,
        sender,
        occupied: Arc::clone(&occupied),
    };
    for _ in 0..FRAMES_PER_CONNECTION {
        sink.send(Frame::Event {
            name: Some("text.delta"),
            body: "x".into(),
        })
        .unwrap();
    }
    assert_eq!(
        sink.send(Frame::Finish).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    drop(receiver);
    assert_eq!(occupied.load(Ordering::Acquire), 0);

    let (sender, receiver) = mpsc::sync_channel(FRAMES_PER_CONNECTION);
    let occupied = Arc::new(AtomicUsize::new(0));
    let mut sink = ChannelSink {
        messages: false,
        sender,
        occupied: Arc::clone(&occupied),
    };
    sink.send(Frame::Event {
        name: Some("text.delta"),
        body: "x".repeat(QUEUED_BYTES_PER_CONNECTION),
    })
    .unwrap();
    assert_eq!(
        sink.send(Frame::Event {
            name: Some("text.delta"),
            body: "y".into()
        })
        .unwrap_err()
        .kind(),
        io::ErrorKind::WouldBlock
    );
    drop(receiver);
    assert_eq!(occupied.load(Ordering::Acquire), 0);
}

#[test]
fn unread_socket_backpressures_without_blocking_compute_owner() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 1, 1).unwrap();
    // The client deliberately consumes no response bytes. Eventually either
    // the frame or byte quota must refuse another frame, without a socket
    // write on the caller's thread.
    let client = get(port);
    let Event::Request { id, mut sink, .. } =
        transport.recv_timeout(Duration::from_secs(5)).unwrap()
    else {
        panic!("expected request");
    };
    sink.send(Frame::Start {
        profile: None,
        queue_wait_us: None,
    })
    .unwrap();
    let mut backpressure = false;
    for _ in 0..64 {
        match sink.send(Frame::Event {
            name: Some("text.delta"),
            body: "x".repeat(1024 * 1024),
        }) {
            Ok(()) => (),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                backpressure = true;
                break;
            }
            Err(error) => panic!("unexpected response error: {error}"),
        }
    }
    assert!(
        backpressure,
        "unread socket did not backpressure bounded queue"
    );
    client.shutdown(std::net::Shutdown::Both).unwrap();
    drop(client);
    drop(sink);
    let Event::Delivered {
        id: delivered,
        successful,
    } = transport.recv_timeout(Duration::from_secs(10)).unwrap()
    else {
        panic!("expected failed delivery");
    };
    assert_eq!(delivered, id);
    assert!(!successful);
}
