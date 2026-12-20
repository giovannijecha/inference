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
    let Event::Request {
        id, sink, request, ..
    } = transport.recv_timeout(Duration::from_secs(5)).unwrap()
    else {
        panic!("expected request");
    };
    Pending {
        id,
        target: "test".into(),
        awaiting_release: false,
        request,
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

#[path = "../../tests/support/registry.rs"]
mod fixture;

fn submit(
    port: u16,
    transport: &Transport,
    scheduler: &mut Scheduler<'_, '_>,
    path: &str,
    body: &str,
) -> (u64, TcpStream) {
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let header = if path.starts_with("/v1/models/") {
        format!("Authorization: Bearer {}\r\n", "a".repeat(64))
    } else {
        String::new()
    };
    write!(stream,"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    loop {
        let event = transport.recv_timeout(Duration::from_secs(5)).unwrap();
        let id = match &event {
            Event::Request { id, .. } => Some(*id),
            _ => None,
        };
        scheduler.handle(event).unwrap();
        if let Some(id) = id {
            return (id, stream);
        }
    }
}

fn reply(mut stream: TcpStream, status: u16) -> String {
    let mut data = String::new();
    stream.read_to_string(&mut data).unwrap();
    assert!(data.starts_with(&format!("HTTP/1.1 {status} ")), "{data}");
    data
}

#[test]
fn separate_model_queues_share_limits_pins_and_endpoints() {
    use crate::{ModelRegistry, ModelSpec, RegistryConfig, SchedulingConfig};
    use inference_engine::{GenerationOptions, Model};
    let paths = [
        fixture::build_tiny_model_dir("a", 123),
        fixture::build_tiny_model_dir("b", 456),
    ];
    let mut registry = ModelRegistry::new(
        RegistryConfig {
            generation: GenerationOptions {
                max_new_tokens: 4,
                ..Default::default()
            },
            ..Default::default()
        },
        |p| Model::load(p),
    );
    for (name, path) in ["a", "b"].into_iter().zip(&paths) {
        registry
            .register(ModelSpec {
                id: name.into(),
                path: path.clone(),
                context: Some(128),
            })
            .unwrap();
    }
    let config = SchedulingConfig {
        max_active: 3,
        max_batch: 3,
        max_pending: 1,
        prefill_quantum: Some(4),
        ..Default::default()
    };
    let mut server = Server::scheduled(registry, config)
        .unwrap()
        .with_access(crate::Access {
            admin_token: "a".repeat(64),
            inference_token: None,
            allow_lan: false,
            allow_remote_admin: false,
        })
        .unwrap();
    let owner = RefCell::new(&mut server);
    let listener = crate::bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 10, 8).unwrap();
    let mut scheduler = Scheduler {
        owner: &owner,
        config,
        groups: VecDeque::new(),
        pending: VecDeque::new(),
    };
    let chat = r#"{"model":"a","messages":[{"role":"user","content":"Test"}],"max_tokens":3}"#;
    let responses = r#"{"model":"b","input":"Hello","max_output_tokens":3}"#;
    let post = "/v1/chat/completions";
    let (_, a) = submit(port, &transport, &mut scheduler, post, chat);
    let (_, b) = submit(port, &transport, &mut scheduler, "/v1/responses", responses);
    let (cancel, aborted) = submit(port, &transport, &mut scheduler, post, chat);
    assert_eq!(scheduler.count(), 3);
    assert_eq!(scheduler.groups.len(), 2);
    assert_eq!(
        scheduler.groups.iter().find(|g| g.id == "a").unwrap().len(),
        2
    );
    let (_, queued) = submit(port, &transport, &mut scheduler, "/v1/responses", responses);
    assert_eq!(scheduler.pending.len(), 1);
    let (_, full) = submit(port, &transport, &mut scheduler, post, chat);
    assert!(reply(full, 429).contains("queue_full"));
    let (_, busy) = submit(
        port,
        &transport,
        &mut scheduler,
        "/v1/models/unload",
        r#"{"model":"a"}"#,
    );
    assert!(reply(busy, 409).contains("model_busy"));
    let before = owner.borrow().state.budget.used();
    scheduler
        .handle(Event::Delivered {
            id: cancel,
            successful: false,
        })
        .unwrap();
    drop(aborted);
    assert!(owner.borrow().state.budget.used() < before);
    scheduler.admit();
    assert_eq!(scheduler.count(), 3);
    assert!(scheduler.pending.is_empty());
    for _ in 0..500 {
        let Some(mut g) = scheduler.groups.pop_front() else {
            break;
        };
        g.send(Command::Step);
        scheduler.requeue(g);
    }
    assert_eq!(scheduler.count(), 0);
    assert!(reply(a, 200).contains(r#""model":"a""#));
    for client in [b, queued] {
        assert!(reply(client, 200).contains(r#""model":"b""#));
    }
    assert_eq!(owner.borrow().state.budget.sessions().total(), 0);
    for id in ["a", "b"] {
        assert!(owner.borrow_mut().registry.unload(id).unwrap());
    }
    for path in paths {
        std::fs::remove_dir_all(path).unwrap();
    }
}

#[test]
fn pending_load_retries_only_after_a_pin_is_released() {
    use crate::{ModelRegistry, ModelSpec, RegistryConfig, SchedulingConfig};
    use inference_engine::{GenerationOptions, Model};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let paths = [
        fixture::build_tiny_model_dir("pressure-a", 123),
        fixture::build_tiny_model_dir("pressure-b", 456),
    ];
    let weights: usize = std::fs::read_dir(&paths[0])
        .unwrap()
        .map(|f| f.unwrap().metadata().unwrap().len() as usize)
        .sum();
    let sample = Model::load(&paths[0]).unwrap();
    let one = weights
        + sample.session_memory(64).unwrap().host
        + sample.shared_memory(64, 1).unwrap().host;
    drop(sample);
    let attempts = Arc::new(AtomicUsize::new(0));
    let calls = attempts.clone();
    let mut registry = ModelRegistry::new(
        RegistryConfig {
            max_host_bytes: Some(one),
            generation: GenerationOptions {
                max_new_tokens: 4,
                ..Default::default()
            },
            ..Default::default()
        },
        move |p| {
            calls.fetch_add(1, Ordering::Relaxed);
            Model::load(p)
        },
    );
    for (name, path) in ["a", "b"].into_iter().zip(&paths) {
        registry
            .register(ModelSpec {
                id: name.into(),
                path: path.clone(),
                context: Some(64),
            })
            .unwrap();
    }
    let config = SchedulingConfig {
        max_active: 2,
        max_batch: 1,
        max_pending: 2,
        ..Default::default()
    };
    let mut server = Server::scheduled(registry, config).unwrap();
    let owner = RefCell::new(&mut server);
    let listener = crate::bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();
    let transport = Transport::start(&listener, 6, 4).unwrap();
    let mut scheduler = Scheduler {
        owner: &owner,
        config,
        groups: VecDeque::new(),
        pending: VecDeque::new(),
    };
    let route = "/v1/responses";
    let (a, aborted) = submit(
        port,
        &transport,
        &mut scheduler,
        route,
        r#"{"model":"a","input":"a","max_output_tokens":2}"#,
    );
    let (_, b) = submit(
        port,
        &transport,
        &mut scheduler,
        route,
        r#"{"model":"b","input":"b","max_output_tokens":2}"#,
    );
    assert_eq!(scheduler.count(), 1);
    assert_eq!(scheduler.pending.len(), 1);
    let blocked = attempts.load(Ordering::Relaxed);
    for _ in 0..10 {
        scheduler.admit();
    }
    assert_eq!(attempts.load(Ordering::Relaxed), blocked);
    scheduler
        .handle(Event::Delivered {
            id: a,
            successful: false,
        })
        .unwrap();
    drop(aborted);
    scheduler.admit();
    assert!(scheduler.pending.is_empty());
    assert_eq!(scheduler.groups[0].id, "b");
    assert!(owner.borrow().registry.loaded("a").is_none());
    for _ in 0..80 {
        let Some(g) = scheduler.groups.pop_front() else {
            break;
        };
        scheduler.advance(g, Command::Step);
    }
    assert!(reply(b, 200).contains(r#""model":"b""#));
    assert_eq!(owner.borrow().state.budget.sessions().total(), 0);
    owner.borrow_mut().registry.unload("b").unwrap();
    for path in paths {
        std::fs::remove_dir_all(path).unwrap();
    }
}
