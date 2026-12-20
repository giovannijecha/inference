//! Mask line comments outside JSON strings, preserving byte offsets.

use std::io;

pub(crate) fn strip_comments(raw: &str) -> io::Result<String> {
    let b = raw.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    let mut quoted = false;
    let mut escaped = false;
    while i < b.len() {
        if quoted {
            if escaped {
                escaped = false;
            } else if b[i] == b'\\' {
                escaped = true;
            } else if b[i] == b'"' {
                quoted = false;
            }
            i += 1;
        } else if b[i] == b'"' {
            quoted = true;
            i += 1;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "only // comments are supported",
            ));
        } else {
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "settings must be UTF-8"))
}
