//! Synchronous HTTP frame delivery with explicit keep-alive policy.

use std::{io, net::TcpStream};

use crate::frames::{Frame, Sink};

pub(crate) struct KeepAliveSink<'a> {
    stream: &'a mut TcpStream,
    keep_alive: bool,
}

impl<'a> KeepAliveSink<'a> {
    pub(crate) fn new(stream: &'a mut TcpStream, keep_alive: bool) -> Self {
        Self { stream, keep_alive }
    }
}

impl Sink for KeepAliveSink<'_> {
    fn send(&mut self, frame: Frame) -> io::Result<()> {
        frame.write_with_keep_alive(self.stream, self.keep_alive)
    }
}
