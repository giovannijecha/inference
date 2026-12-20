use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;

const MAX_DEPTH: usize = 32;
const MAX_VALUES: usize = 1_000_000;

pub enum Value<'a> {
    Object(BTreeMap<String, Self>),
    Array(Vec<Self>),
    String(String),
    Number(&'a str),
    Bool(bool),
    Null,
}

impl<'a> Value<'a> {
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(fields) => fields.get(key),
            _ => None,
        }
    }

    pub fn field(&self, key: &str) -> io::Result<&Self> {
        self.get(key)
            .ok_or_else(|| invalid(format!("JSON missing {key}")))
    }

    pub fn ids(&self) -> io::Result<Vec<u32>> {
        let Self::Array(ids) = self else {
            return Err(invalid("expected token ID array"));
        };
        ids.iter()
            .map(|id| {
                id.number()?
                    .parse()
                    .map_err(|_| invalid("invalid token ID"))
            })
            .collect()
    }

    pub fn number(&self) -> io::Result<&'a str> {
        match self {
            Self::Number(number) => Ok(number),
            _ => Err(invalid("expected JSON number")),
        }
    }

    pub fn boolean(&self) -> io::Result<bool> {
        match self {
            Self::Bool(value) => Ok(*value),
            _ => Err(invalid("expected JSON boolean")),
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Object(fields) => Some(fields),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(raw) => raw.parse::<u64>().ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }
}

pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", u32::from(c)).expect("writing to String"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn parse(text: &str) -> io::Result<Value<'_>> {
    parse_with_limits(text, MAX_DEPTH, MAX_VALUES)
}

/// Parses JSON with explicit nesting-depth and total-value limits.
pub fn parse_with_limits(text: &str, max_depth: usize, max_values: usize) -> io::Result<Value<'_>> {
    let mut p = Parser {
        text,
        at: 0,
        values: 0,
        max_depth,
        max_values,
    };
    let value = p.value(0)?;
    p.space();
    if p.at != text.len() {
        return Err(syntax());
    }
    Ok(value)
}

struct Parser<'a> {
    text: &'a str,
    at: usize,
    values: usize,
    max_depth: usize,
    max_values: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.at += 1;
        Some(b)
    }

    fn eat(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, b: u8) -> io::Result<()> {
        if self.eat(b) { Ok(()) } else { Err(syntax()) }
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.at += 1;
        }
    }

    fn value(&mut self, depth: usize) -> io::Result<Value<'a>> {
        self.values += 1;
        if depth > self.max_depth || self.values > self.max_values {
            return Err(invalid("JSON exceeds structure limits"));
        }
        self.space();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Value::String),
            Some(b'-' | b'0'..=b'9') => self.number().map(Value::Number),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'n') => self.literal("null", Value::Null),
            _ => Err(syntax()),
        }
    }

    fn literal(&mut self, text: &str, value: Value<'a>) -> io::Result<Value<'a>> {
        if self.text[self.at..].starts_with(text) {
            self.at += text.len();
            Ok(value)
        } else {
            Err(syntax())
        }
    }

    fn object(&mut self, depth: usize) -> io::Result<Value<'a>> {
        self.at += 1;
        let mut fields = BTreeMap::new();
        self.space();
        if !self.eat(b'}') {
            loop {
                self.space();
                let key = self.string()?;
                self.space();
                self.expect(b':')?;
                if fields.insert(key, self.value(depth + 1)?).is_some() {
                    return Err(invalid("duplicate field in JSON"));
                }
                self.space();
                if self.eat(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        Ok(Value::Object(fields))
    }

    fn array(&mut self, depth: usize) -> io::Result<Value<'a>> {
        self.at += 1;
        let mut items = Vec::new();
        self.space();
        if !self.eat(b']') {
            loop {
                items.push(self.value(depth + 1)?);
                self.space();
                if self.eat(b']') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        Ok(Value::Array(items))
    }

    fn string(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut start = self.at;
        while let Some(b) = self.next() {
            // Delimiters are ASCII; complete copied spans are valid UTF-8.
            match b {
                b'"' => {
                    out.push_str(&self.text[start..self.at - 1]);
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(&self.text[start..self.at - 1]);
                    out.push(self.escape()?);
                    start = self.at;
                }
                0..=0x1f => return Err(syntax()),
                _ => (),
            }
        }
        Err(syntax())
    }

    fn escape(&mut self) -> io::Result<char> {
        Ok(match self.next() {
            Some(b'"') => '"',
            Some(b'\\') => '\\',
            Some(b'/') => '/',
            Some(b'b') => '\u{8}',
            Some(b'f') => '\u{c}',
            Some(b'n') => '\n',
            Some(b'r') => '\r',
            Some(b't') => '\t',
            Some(b'u') => {
                let first = self.hex4()?;
                let code = if (0xd800..=0xdbff).contains(&first) {
                    self.expect(b'\\')?;
                    self.expect(b'u')?;
                    let second = self.hex4()?;
                    if !(0xdc00..=0xdfff).contains(&second) {
                        return Err(syntax());
                    }
                    0x10000 + ((first - 0xd800) << 10) + second - 0xdc00
                } else {
                    first
                };
                char::from_u32(code).ok_or_else(syntax)?
            }
            _ => return Err(syntax()),
        })
    }

    fn hex4(&mut self) -> io::Result<u32> {
        let digits = self
            .text
            .get(self.at..self.at + 4)
            .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(syntax)?;
        self.at += 4;
        u32::from_str_radix(digits, 16).map_err(|_| syntax())
    }

    fn number(&mut self) -> io::Result<&'a str> {
        let start = self.at;
        self.eat(b'-');
        if !self.eat(b'0') {
            self.digits()?;
        }
        if self.eat(b'.') {
            self.digits()?;
        }
        if self.eat(b'e') || self.eat(b'E') {
            if !self.eat(b'+') {
                self.eat(b'-');
            }
            self.digits()?;
        }
        Ok(&self.text[start..self.at])
    }

    fn digits(&mut self) -> io::Result<()> {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        if self.at == start {
            Err(syntax())
        } else {
            Ok(())
        }
    }
}

fn syntax() -> io::Error {
    invalid("invalid JSON")
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests;
