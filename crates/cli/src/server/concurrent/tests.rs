use super::*;
use std::{
    io::{Read, Write},
    net::{Ipv4Addr, TcpStream},
};

fn connection(port: u16) -> TcpStream {
    let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(
        client,
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
    )
    .unwrap();
    client
}

fn pending(transport: &Transport, received: Instant) -> Pending {
    let Event::Request { id, sink, .. } = transport.recv_timeout(Duration::from_secs(5)).unwrap()
    else {
        panic!("expected request");
    };
    Pending {
        id,
        action: Action::Native(
            "sess_test".into(),
            super::super::dispatch::NativeAction::Metadata,
        ),
        sink,
        received,
    }
}

#[test]
fn queue_expiry_rejects_only_expired_items_without_admission() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 2, 2).unwrap();
    let mut first = connection(port);
    let received = Instant::now();
    let expired = pending(&transport, received);
    let _second = connection(port);
    let fresh = pending(&transport, received + Duration::from_secs(1));
    let fresh_id = fresh.id;
    let mut queue = VecDeque::from([expired, fresh]);
    expire_pending(&mut queue, received + QUEUE_DEADLINE);
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].id, fresh_id);
    let mut response = String::new();
    first.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
    assert!(response.contains("\"queue_timeout\""));
}
