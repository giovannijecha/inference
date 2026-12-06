//! The same response encoding can write synchronously or queue bounded I/O.

use inference_wire::http;
use std::{io, net::TcpStream};

pub(super) enum Frame {
    Json {
        status: u16,
        body: String,
        queue_wait_us: Option<u64>,
    },
    Start {
        queue_wait_us: Option<u64>,
    },
    Event {
        name: &'static str,
        body: String,
    },
    Finish,
}

impl Frame {
    pub(super) fn json(status: u16, body: String) -> Self {
        Self::Json {
            status,
            body,
            queue_wait_us: None,
        }
    }

    pub(super) fn terminal(&self) -> bool {
        matches!(self, Self::Json { .. } | Self::Finish)
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::Json { body, .. } | Self::Event { body, .. } => body.len(),
            Self::Start { .. } | Self::Finish => 0,
        }
    }

    pub(super) fn write(self, stream: &mut TcpStream) -> io::Result<()> {
        match self {
            Self::Json {
                status,
                body,
                queue_wait_us,
            } => http::write_json_queued(stream, status, &body, queue_wait_us),
            Self::Start { queue_wait_us } => http::start_sse_queued(stream, queue_wait_us),
            Self::Event { name, body } => http::write_sse(stream, Some(name), &body),
            Self::Finish => http::finish_sse(stream),
        }
    }
}

pub(super) trait Sink {
    fn send(&mut self, frame: Frame) -> io::Result<()>;
}

impl Sink for &mut TcpStream {
    fn send(&mut self, frame: Frame) -> io::Result<()> {
        frame.write(self)
    }
}
