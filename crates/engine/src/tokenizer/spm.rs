//! SentencePiece (`tokenizer.ggml.model = "llama"`) score-ranked BPE tokenizer.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::{Error, Result};

use super::bpe::{UserPiece, find_user_piece, sort_user_pieces};
use super::{BYTE, CONTROL, END_OF_TEXT, NORMAL, UNKNOWN, UNUSED, USER_DEFINED};

const METASPACE: char = '\u{2581}';

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PrependScheme {
    Never,
    First,
    Always,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct SpmConfig {
    pub(super) eos: u32,
    pub(super) bos: Option<u32>,
    pub(super) add_bos: bool,
    pub(super) add_space_prefix: bool,
    pub(super) prepend_scheme: PrependScheme,
}

#[derive(Clone, Copy)]
struct NormalEntry {
    id: u32,
    score_bits: u32,
    score: f32,
}

impl PartialEq for NormalEntry {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score_bits == other.score_bits
    }
}
impl Eq for NormalEntry {}

#[derive(PartialEq, Eq)]
pub(super) struct SpmTokenizer {
    pieces: Vec<Option<Box<[u8]>>>,
    byte_ids: [u32; 256],
    normal_ids: HashMap<Box<str>, NormalEntry>,
    user_pieces: HashMap<char, Vec<UserPiece>>,
    user_defined_ids: HashMap<Box<str>, u32>,
    control_ids: HashMap<Box<str>, u32>,
    config: SpmConfig,
    end_of_text: Option<u32>,
}

struct SpmLink {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Copy)]
struct Candidate {
    score: f32,
    left: usize,
    right: usize,
    merged_len: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.left == other.left
            && self.right == other.right
            && self.merged_len == other.merged_len
    }
}
impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher score wins; ties break toward the leftmost symbol.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl SpmTokenizer {
    pub(super) fn new(
        tokens: Vec<String>,
        types: Vec<i32>,
        scores: Vec<f32>,
        config: SpmConfig,
    ) -> Result<Self> {
        if tokens.len() != types.len() || tokens.len() != scores.len() {
            return Err(Error::Invalid(
                "tokenizer token/type/score counts differ".into(),
            ));
        }
        if u32::try_from(tokens.len()).is_err() {
            return Err(Error::Unsupported(
                "tokenizer vocabulary exceeds u32".into(),
            ));
        }
        if types.get(config.eos as usize) != Some(&CONTROL) {
            return Err(Error::Invalid(
                "tokenizer EOS must be a control token".into(),
            ));
        }
        if let Some(bos) = config.bos
            && types.get(bos as usize) != Some(&CONTROL)
        {
            return Err(Error::Invalid(
                "tokenizer BOS must be a control token".into(),
            ));
        }
        if config.add_bos && config.bos.is_none() {
            return Err(Error::Invalid(
                "add_bos_token requires a valid bos_token_id".into(),
            ));
        }

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut normal_ids = HashMap::with_capacity(tokens.len());
        let mut user_pieces = HashMap::<char, Vec<UserPiece>>::new();
        let mut user_defined_ids = HashMap::new();
        let mut control_ids = HashMap::new();
        let mut base_ids = [None; 256];
        let mut end_of_text = None;

        for (index, ((piece, kind), raw_score)) in tokens.iter().zip(types).zip(scores).enumerate()
        {
            let id = index as u32;
            let bytes = match kind {
                NORMAL => {
                    if piece.is_empty() {
                        return Err(Error::Invalid(format!(
                            "empty normal tokenizer piece at ID {id}"
                        )));
                    }
                    if !raw_score.is_finite() {
                        return Err(Error::Invalid(format!(
                            "non-finite tokenizer score at ID {id}"
                        )));
                    }
                    let score = if raw_score == 0.0 { 0.0 } else { raw_score };
                    let entry = NormalEntry {
                        id,
                        score_bits: score.to_bits(),
                        score,
                    };
                    if normal_ids
                        .insert(Box::from(piece.as_str()), entry)
                        .is_some()
                    {
                        return Err(Error::Invalid(format!(
                            "duplicate normal tokenizer piece at ID {id}"
                        )));
                    }
                    let decoded = piece.replace(METASPACE, " ");
                    Some(decoded.into_bytes().into_boxed_slice())
                }
                BYTE => {
                    let byte = parse_byte_token(piece).ok_or_else(|| {
                        Error::Invalid(format!("malformed byte fallback token at ID {id}"))
                    })?;
                    if base_ids[usize::from(byte)].replace(id).is_some() {
                        return Err(Error::Invalid(format!(
                            "duplicate byte fallback token for 0x{byte:02X}"
                        )));
                    }
                    Some(Box::from([byte]))
                }
                USER_DEFINED => {
                    let first = piece.chars().next().ok_or_else(|| {
                        Error::Invalid(format!("empty user-defined tokenizer piece at ID {id}"))
                    })?;
                    if user_defined_ids
                        .insert(Box::from(piece.as_str()), id)
                        .is_some()
                    {
                        return Err(Error::Invalid(
                            "duplicate user-defined tokenizer piece".into(),
                        ));
                    }
                    user_pieces.entry(first).or_default().push(UserPiece {
                        text: Box::from(piece.as_str()),
                        id,
                    });
                    Some(Box::from(piece.as_bytes()))
                }
                CONTROL => {
                    if control_ids.insert(Box::from(piece.as_str()), id).is_some() {
                        return Err(Error::Invalid("duplicate control tokenizer piece".into()));
                    }
                    if piece == END_OF_TEXT && end_of_text.replace(id).is_some() {
                        return Err(Error::Invalid("duplicate end-of-text control token".into()));
                    }
                    super::control_decode_bytes(piece)
                }
                UNKNOWN | UNUSED => None,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "tokenizer token type {kind} at ID {id}"
                    )));
                }
            };
            pieces.push(bytes);
        }

        sort_user_pieces(&mut user_pieces);

        let mut byte_ids = [0; 256];
        for (byte, id) in base_ids.into_iter().enumerate() {
            byte_ids[byte] = id.ok_or_else(|| {
                Error::Invalid(format!("missing byte fallback token for byte 0x{byte:02X}"))
            })?;
        }

        Ok(Self {
            pieces,
            byte_ids,
            normal_ids,
            user_pieces,
            user_defined_ids,
            control_ids,
            config,
            end_of_text,
        })
    }

    pub(super) fn encode(&self, mut text: &str, allow_space_prefix: bool) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        let mut first_segment = allow_space_prefix;
        while let Some((offset, piece)) = find_user_piece(&self.user_pieces, text) {
            if offset > 0 {
                self.encode_segment(&text[..offset], first_segment, &mut output);
            }
            output.push(piece.id);
            first_segment = false;
            text = &text[offset + piece.text.len()..];
        }
        if !text.is_empty() {
            self.encode_segment(text, first_segment, &mut output);
        }
        Ok(output)
    }

    fn encode_segment(&self, text: &str, is_first_segment: bool, output: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let escaped = escape_metaspace(
            text,
            self.config.add_space_prefix && is_first_segment,
            self.config.prepend_scheme,
        );
        let mut links = Vec::with_capacity(escaped.len());
        let mut char_iter = escaped.char_indices().peekable();
        while let Some((start, _)) = char_iter.next() {
            let end = char_iter.peek().map_or(escaped.len(), |&(next, _)| next);
            let idx = links.len();
            links.push(SpmLink {
                start,
                end,
                prev: idx.checked_sub(1),
                next: None,
            });
            if idx > 0 {
                links[idx - 1].next = Some(idx);
            }
        }
        if links.is_empty() {
            return;
        }

        let mut heap = BinaryHeap::new();
        for left in 0..links.len().saturating_sub(1) {
            self.queue_pair(&escaped, &links, left, &mut heap);
        }

        while let Some(cand) = heap.pop() {
            if links[cand.left].next != Some(cand.right) {
                continue;
            }
            if links[cand.right].end - links[cand.left].start != cand.merged_len {
                continue;
            }
            links[cand.left].end = links[cand.right].end;
            let next = links[cand.right].next.take();
            links[cand.left].next = next;
            if let Some(next) = next {
                links[next].prev = Some(cand.left);
            }
            if let Some(prev) = links[cand.left].prev {
                self.queue_pair(&escaped, &links, prev, &mut heap);
            }
            self.queue_pair(&escaped, &links, cand.left, &mut heap);
        }

        let mut current = Some(0);
        while let Some(idx) = current {
            let link = &links[idx];
            let piece = &escaped[link.start..link.end];
            if let Some(entry) = self.normal_ids.get(piece) {
                output.push(entry.id);
            } else {
                output.extend(
                    piece
                        .as_bytes()
                        .iter()
                        .map(|&b| self.byte_ids[usize::from(b)]),
                );
            }
            current = link.next;
        }
    }

    fn queue_pair(
        &self,
        escaped: &str,
        links: &[SpmLink],
        left: usize,
        heap: &mut BinaryHeap<Candidate>,
    ) {
        if let Some(right) = links[left].next {
            let merged = &escaped[links[left].start..links[right].end];
            if let Some(entry) = self.normal_ids.get(merged) {
                heap.push(Candidate {
                    score: entry.score,
                    left,
                    right,
                    merged_len: merged.len(),
                });
            }
        }
    }

    pub(super) fn pieces(&self) -> &[Option<Box<[u8]>>] {
        &self.pieces
    }

    pub(super) fn control_id(&self, spelling: &str) -> Option<u32> {
        self.control_ids.get(spelling).copied()
    }

    pub(super) fn user_defined_id(&self, spelling: &str) -> Option<u32> {
        self.user_defined_ids.get(spelling).copied()
    }

    pub(super) fn eos_id(&self) -> u32 {
        self.config.eos
    }

    pub(super) fn bos_id(&self) -> Option<u32> {
        self.config.bos
    }

    pub(super) fn add_bos(&self) -> bool {
        self.config.add_bos
    }

    pub(super) fn end_of_text_id(&self) -> Option<u32> {
        self.end_of_text
    }
}

fn escape_metaspace(text: &str, apply_prefix: bool, scheme: PrependScheme) -> String {
    let mut out = String::with_capacity(text.len() + 4);
    let starts_with_space = text.starts_with(' ') || text.starts_with(METASPACE);
    if apply_prefix {
        match scheme {
            PrependScheme::Always => out.push(METASPACE),
            PrependScheme::First if !starts_with_space => out.push(METASPACE),
            PrependScheme::First | PrependScheme::Never => {}
        }
    }
    for ch in text.chars() {
        if ch == ' ' {
            out.push(METASPACE);
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || &bytes[..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hi = hex_nibble(bytes[3])?;
    let lo = hex_nibble(bytes[4])?;
    Some((hi << 4) | lo)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}
