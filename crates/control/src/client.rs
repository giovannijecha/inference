//! Small HTTP/1.1 administrative client. Redirects are never followed.

use std::{
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddrV4, TcpStream},
    time::Duration,
};

pub(crate) fn request(
    endpoint: &str,
    allow_lan: bool,
    token: &str,
    action: &str,
    body: &str,
) -> io::Result<String> {
    let authority = endpoint
        .strip_prefix("http://")
        .ok_or_else(|| invalid("endpoint must use http://"))?;
    let authority = authority.trim_end_matches('/');
    if authority.is_empty() || authority.contains(['/', '?', '#', '@', '\r', '\n']) {
        return Err(invalid("endpoint must contain only host and port"));
    }
    let (host, port) = authority
        .rsplit_once(':')
        .ok_or_else(|| invalid("endpoint needs a port"))?;
    let port = port
        .parse::<u16>()
        .map_err(|_| invalid("invalid endpoint port"))?;
    let address = host
        .parse::<Ipv4Addr>()
        .map_err(|_| invalid("endpoint host must be an IPv4 address"))?;
    if !(address.is_loopback() || allow_lan && address.is_private()) {
        return Err(invalid(
            "remote endpoint requires allow_lan and a private IPv4 address",
        ));
    }
    if action.is_empty()
        || !action
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-'))
    {
        return Err(invalid("invalid admin action"));
    }
    let mut stream = TcpStream::connect_timeout(
        &SocketAddrV4::new(address, port).into(),
        Duration::from_secs(10),
    )?;
    let timeout = if action == "models/pull" {
        600
    } else if matches!(action, "models/add" | "models/verify" | "models/load") {
        300
    } else {
        30
    };
    stream.set_read_timeout(Some(Duration::from_secs(timeout)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let head = format!(
        "POST /admin/v1/{action} HTTP/1.1\r\nHost: {authority}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    let mut response = Vec::new();
    stream.take(8 * 1024 * 1024).read_to_end(&mut response)?;
    let response = String::from_utf8(response).map_err(|_| invalid("non-UTF-8 response"))?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .ok_or_else(|| invalid("incomplete HTTP response"))?;
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| invalid("invalid HTTP response"))?;
    if !(200..300).contains(&status) {
        return Err(io::Error::other(format!("admin HTTP {status}: {body}")));
    }
    Ok(body.to_owned())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_admin_error_body_without_following_redirects() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut input = Vec::new();
            while !input.ends_with(b"}") || !input.windows(4).any(|w| w == b"\r\n\r\n") {
                let mut byte = [0u8; 1];
                stream.read_exact(&mut byte).unwrap();
                input.push(byte[0]);
            }
            stream.write_all(b"HTTP/1.1 409 Conflict\r\nContent-Length: 17\r\nConnection: close\r\n\r\n{\"error\":\"busy\"}").unwrap();
        });
        let error = request(
            &endpoint,
            false,
            &"a".repeat(64),
            "models/unload",
            "{\"model\":\"x\"}",
        )
        .unwrap_err();
        assert!(error.to_string().contains("admin HTTP 409"));
        assert!(error.to_string().contains("busy"));
        peer.join().unwrap();
    }

    #[test]
    fn refuses_public_or_unapproved_remote_endpoints_before_sending_tokens() {
        for (endpoint, allow_lan) in [
            ("http://8.8.8.8:8080", true),
            ("http://192.168.1.2:8080", false),
            ("http://example.com:8080", true),
        ] {
            let error = request(endpoint, allow_lan, &"a".repeat(64), "status", "{}").unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        }
    }
}
