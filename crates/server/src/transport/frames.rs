//! The same response encoding can write synchronously or queue bounded I/O.

use crate::transport::http;
use std::{io, net::TcpStream};

pub(crate) enum Frame {
    Metrics(String),
    Json {
        status: u16,
        body: String,
        profile: Option<&'static str>,
        queue_wait_us: Option<u64>,
    },
    Start {
        profile: Option<&'static str>,
        queue_wait_us: Option<u64>,
    },
    Event {
        name: Option<&'static str>,
        body: String,
    },
    Finish,
}

impl Frame {
    pub(crate) fn json(status: u16, body: String) -> Self {
        Self::Json {
            status,
            body,
            profile: None,
            queue_wait_us: None,
        }
    }

    pub(crate) fn json_profiled(status: u16, body: String, profile: &'static str) -> Self {
        Self::Json {
            status,
            body,
            profile: Some(profile),
            queue_wait_us: None,
        }
    }

    pub(crate) fn terminal(&self) -> bool {
        matches!(self, Self::Json { .. } | Self::Metrics(_) | Self::Finish)
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Metrics(body) | Self::Json { body, .. } | Self::Event { body, .. } => body.len(),
            Self::Start { .. } | Self::Finish => 0,
        }
    }

    pub(crate) fn write(self, stream: &mut TcpStream) -> io::Result<()> {
        self.write_with_keep_alive(stream, false)
    }

    pub(crate) fn write_with_keep_alive(
        self,
        stream: &mut TcpStream,
        keep_alive: bool,
    ) -> io::Result<()> {
        match self {
            Self::Metrics(body) => http::write_metrics(stream, &body, keep_alive),
            Self::Json {
                status,
                body,
                profile,
                queue_wait_us,
            } => {
                http::write_json_response(stream, status, &body, profile, queue_wait_us, keep_alive)
            }
            Self::Start {
                profile,
                queue_wait_us,
            } => http::start_sse_full(stream, profile, queue_wait_us),
            Self::Event {
                name: Some(name),
                body,
            } => http::write_sse(stream, Some(name), &body),
            Self::Event { name: None, body } => http::write_sse_data(stream, &body),
            Self::Finish => http::finish_sse(stream),
        }
    }
}

pub(crate) trait Sink {
    fn send(&mut self, frame: Frame) -> io::Result<()>;
}

impl Sink for &mut TcpStream {
    fn send(&mut self, frame: Frame) -> io::Result<()> {
        frame.write(self)
    }
}
