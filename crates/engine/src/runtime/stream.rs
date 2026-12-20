//! Incremental UTF-8 decoding with the same replacement policy as raw decode.

#[derive(Default)]
pub(crate) struct Utf8Stream {
    pending: Vec<u8>,
    text: String,
}

impl Utf8Stream {
    /// Emits only newly completed text; an incomplete suffix stays pending.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> &str {
        let start = self.text.len();
        self.pending.extend_from_slice(bytes);
        let mut consumed = 0;
        while consumed < self.pending.len() {
            let input = &self.pending[consumed..];
            match std::str::from_utf8(input) {
                Ok(text) => {
                    self.text.push_str(text);
                    consumed += input.len();
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    self.text.push_str(
                        std::str::from_utf8(&input[..valid]).expect("validated UTF-8 prefix"),
                    );
                    consumed += valid;
                    if let Some(len) = error.error_len() {
                        self.text.push('\u{fffd}');
                        consumed += len;
                    } else {
                        break;
                    }
                }
            }
        }
        self.pending.drain(..consumed);
        &self.text[start..]
    }

    /// Any genuinely incomplete final character is replaced once.
    pub(crate) fn finish(&mut self) -> &str {
        let start = self.text.len();
        if !self.pending.is_empty() {
            self.text.push('\u{fffd}');
            self.pending.clear();
        }
        &self.text[start..]
    }

    pub(crate) fn into_text(self) -> String {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_characters_are_not_replaced_prematurely() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(&[b'a', 0xc3]), "a");
        assert_eq!(stream.push(&[0xa8, 0xf0, 0x9f]), "è");
        assert_eq!(stream.push(&[0x98]), "");
        assert_eq!(stream.push(&[0x80, b'!']), "😀!");
        assert_eq!(stream.finish(), "");
        assert_eq!(stream.into_text(), "aè😀!");
    }

    #[test]
    fn all_boundaries_match_joined_lossy_decode() {
        let cases: &[&[u8]] = &[
            "Città, 東京, 😀".as_bytes(),
            &[0xe2, 0x82, b'!', 0xff, 0xc3, 0xa8, 0xf0, 0x9f],
            &[0xed, 0xa0, 0x80, 0x80, 0xe2, 0x82, 0xac, 0xe2],
        ];
        for bytes in cases {
            for first in 0..=bytes.len() {
                for second in first..=bytes.len() {
                    let mut stream = Utf8Stream::default();
                    let mut emitted = String::new();
                    for part in [&bytes[..first], &bytes[first..second], &bytes[second..]] {
                        emitted.push_str(stream.push(part));
                    }
                    emitted.push_str(stream.finish());
                    assert_eq!(emitted, String::from_utf8_lossy(bytes));
                    assert_eq!(stream.into_text(), emitted);
                }
            }
        }
    }
}
