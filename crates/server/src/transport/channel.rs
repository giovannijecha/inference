//! Bounded loopback socket and response transport for the compute owner.

use std::{
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{
            self, Receiver, RecvError, RecvTimeoutError, SyncSender, TryRecvError, TrySendError,
        },
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::transport::http;

use super::super::{
    error::ApiError,
    frames::{Frame, Sink},
};

const FRAMES_PER_CONNECTION: usize = 32;
const QUEUED_BYTES_PER_CONNECTION: usize = 4 * 1024 * 1024;
const POLL: Duration = Duration::from_millis(10);
const ACCEPT_POLL: Duration = Duration::from_millis(1);

pub(crate) enum Event {
    Request {
        id: u64,
        request: http::Request,
        sink: ChannelSink,
        received: Instant,
    },
    Delivered {
        id: u64,
        successful: bool,
    },
    Fatal(io::Error),
}

struct Socket {
    id: u64,
    stream: TcpStream,
}

struct QueuedFrame {
    frame: Option<Frame>,
    bytes: usize,
    occupied: Arc<AtomicUsize>,
}

impl Drop for QueuedFrame {
    fn drop(&mut self) {
        self.occupied.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Up to 32 queued frames and 4 MiB of queued or currently writing payload.
/// Full queues reject the current frame; they never truncate an SSE stream.
pub(crate) struct ChannelSink {
    pub(crate) messages: bool,
    sender: SyncSender<QueuedFrame>,
    occupied: Arc<AtomicUsize>,
}

impl Sink for ChannelSink {
    fn send(&mut self, frame: Frame) -> io::Result<()> {
        let bytes = frame.bytes();
        if bytes > QUEUED_BYTES_PER_CONNECTION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "response frame exceeds 4 MiB",
            ));
        }
        let mut current = self.occupied.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return Err(io::Error::other("response queue byte count overflow"));
            };
            if next > QUEUED_BYTES_PER_CONNECTION {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "response byte queue full",
                ));
            }
            match self.occupied.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        let item = QueuedFrame {
            frame: Some(frame),
            bytes,
            occupied: Arc::clone(&self.occupied),
        };
        self.sender.try_send(item).map_err(|error| match error {
            TrySendError::Full(_) => {
                io::Error::new(io::ErrorKind::WouldBlock, "response frame queue full")
            }
            TrySendError::Disconnected(_) => {
                io::Error::new(io::ErrorKind::BrokenPipe, "response writer closed")
            }
        })
    }
}

pub(crate) struct Transport {
    events: Receiver<Event>,
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl Transport {
    pub(crate) fn start(
        listener: &TcpListener,
        workers: usize,
        socket_queue: usize,
    ) -> io::Result<Self> {
        if workers == 0 || socket_queue == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "transport counts must be positive",
            ));
        }
        let address = listener.local_addr()?;
        let port = address.port();
        let mut listeners = vec![listener.try_clone()?];
        if !address.ip().is_loopback() {
            listeners.push(crate::bind(port)?);
        }
        for socket in &listeners {
            socket.set_nonblocking(true)?;
        }
        let (sockets_tx, sockets_rx) = mpsc::sync_channel::<Socket>(socket_queue);
        let sockets_rx = Arc::new(Mutex::new(sockets_rx));
        let (events_tx, events_rx) =
            mpsc::sync_channel::<Event>(workers.saturating_mul(2).saturating_add(socket_queue));
        let stop = Arc::new(AtomicBool::new(false));
        let mut transport = Self {
            events: events_rx,
            stop: Arc::clone(&stop),
            handles: Vec::new(),
        };
        for index in 0..workers {
            let rx = Arc::clone(&sockets_rx);
            let tx = events_tx.clone();
            let stopped = Arc::clone(&stop);
            let handle = thread::Builder::new()
                .name(format!("inference-io-{index}"))
                .spawn(move || worker(rx, tx, stopped, port))?;
            transport.handles.push(handle);
        }
        let handle = thread::Builder::new()
            .name("inference-accept".into())
            .spawn(move || accept(listeners, sockets_tx, events_tx, stop))?;
        transport.handles.push(handle);
        Ok(transport)
    }

    pub(crate) fn recv(&self) -> Result<Event, RecvError> {
        self.events.recv()
    }

    pub(crate) fn recv_timeout(&self, duration: Duration) -> Result<Event, RecvTimeoutError> {
        self.events.recv_timeout(duration)
    }

    pub(crate) fn try_recv(&self) -> Result<Event, TryRecvError> {
        self.events.try_recv()
    }
}

impl Drop for Transport {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn accept(
    listeners: Vec<TcpListener>,
    sockets: SyncSender<Socket>,
    events: SyncSender<Event>,
    stop: Arc<AtomicBool>,
) {
    let mut next_id = 1_u64;
    // Share the ID sequence and bounded queues across LAN and loopback.
    let mut next = 0;
    while !stop.load(Ordering::Acquire) {
        let listener = &listeners[next];
        next = (next + 1) % listeners.len();
        match listener.accept() {
            Ok((stream, _)) => {
                if stream.set_nonblocking(false).is_err() {
                    continue;
                }
                let id = next_id;
                let Some(next) = next_id.checked_add(1) else {
                    send_event(
                        &events,
                        Event::Fatal(io::Error::other("transport ID sequence exhausted")),
                        &stop,
                    );
                    break;
                };
                next_id = next;
                match sockets.try_send(Socket { id, stream }) {
                    Ok(()) => (),
                    Err(TrySendError::Full(mut socket)) => reject_busy(&mut socket.stream),
                    Err(TrySendError::Disconnected(_)) => break,
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(ACCEPT_POLL),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(error) => {
                send_event(&events, Event::Fatal(error), &stop);
                break;
            }
        }
    }
}

fn reject_busy(stream: &mut TcpStream) {
    // Keep overload rejection off the compute owner; response is deliberately tiny.
    // Drain already available request bytes so Windows does not reset a small
    // rejected request when closing the socket with unread inbound data.
    if stream.set_nonblocking(true).is_ok() {
        let mut read = 0;
        let mut chunk = [0_u8; 1024];
        while read < 16 * 1024 {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(count) => read += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
                Err(_) => break,
            }
        }
        if stream.set_nonblocking(false).is_err() {
            return;
        }
    }
    let body = ApiError::new(429, "server_busy", "socket queue full").json();
    let header = format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
}

fn worker(
    sockets: Arc<Mutex<Receiver<Socket>>>,
    events: SyncSender<Event>,
    stop: Arc<AtomicBool>,
    port: u16,
) {
    while !stop.load(Ordering::Acquire) {
        let next = match sockets.lock() {
            Ok(receiver) => receiver.recv_timeout(POLL),
            Err(_) => return,
        };
        let socket = match next {
            Ok(socket) => socket,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        handle(socket, &events, &stop, port);
    }
}

fn handle(mut socket: Socket, events: &SyncSender<Event>, stop: &AtomicBool, port: u16) {
    let _ = socket.stream.set_nodelay(true);
    let request = match http::read_request(&mut socket.stream, port) {
        Ok(request) => request,
        Err(error) => {
            let error = ApiError::from(error);
            let _ = http::write_json(&mut socket.stream, error.status, &error.json());
            return;
        }
    };
    let received = Instant::now();
    let (sender, frames) = mpsc::sync_channel(FRAMES_PER_CONNECTION);
    let sink = ChannelSink {
        messages: request.path == "/v1/messages",
        sender,
        occupied: Arc::new(AtomicUsize::new(0)),
    };
    if !send_event(
        events,
        Event::Request {
            id: socket.id,
            request,
            sink,
            received,
        },
        stop,
    ) {
        return;
    }
    let successful = loop {
        if stop.load(Ordering::Acquire) {
            break false;
        }
        match frames.recv_timeout(POLL) {
            Ok(mut queued) => {
                let frame = queued.frame.take().expect("queued frame present");
                let terminal = frame.terminal();
                if frame.write(&mut socket.stream).is_err() {
                    break false;
                }
                if terminal {
                    break true;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                // SO_ERROR can expose an abortive close before the next write.
                // A clean FIN is not a full disconnect: clients may half-close
                // their request side while still reading the response.
                if socket.stream.take_error().ok().flatten().is_some() {
                    break false;
                }
            }
            Err(RecvTimeoutError::Disconnected) => break false,
        }
    };
    send_event(
        events,
        Event::Delivered {
            id: socket.id,
            successful,
        },
        stop,
    );
}

fn send_event(events: &SyncSender<Event>, mut event: Event, stop: &AtomicBool) -> bool {
    while !stop.load(Ordering::Acquire) {
        match events.try_send(event) {
            Ok(()) => return true,
            Err(TrySendError::Full(pending)) => {
                event = pending;
                thread::sleep(POLL);
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests;
