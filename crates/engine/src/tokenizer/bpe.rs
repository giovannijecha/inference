//! GPT-2 byte-level BPE tokenizer backend.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::{Error, Result};

use super::pretokenizer::{o200k_piece_len, piece_len, single_digit_piece_len};
use super::{CONTROL, END_OF_TEXT, NORMAL, Pretokenizer, UNKNOWN, UNUSED, USER_DEFINED};

#[derive(PartialEq, Eq)]
pub(super) struct BpeTokenizer {
    pieces: Vec<Option<Box<[u8]>>>,
    byte_ids: [u32; 256],
    whole_piece_ids: HashMap<Box<[u8]>, u32>,
    user_pieces: HashMap<char, Vec<UserPiece>>,
    user_defined_ids: HashMap<Box<str>, u32>,
    control_ids: HashMap<Box<str>, u32>,
    merges: HashMap<(u32, u32), Merge>,
    eos: u32,
    end_of_text: Option<u32>,
    pretokenizer: Pretokenizer,
}

#[derive(PartialEq, Eq)]
pub(super) struct UserPiece {
    pub(super) text: Box<str>,
    pub(super) id: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Merge {
    rank: usize,
    token: u32,
}

struct Link {
    token: u32,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Default)]
struct Scratch {
    links: Vec<Link>,
    // Rank first, then original left position. Links never move or get reused.
    candidates: BinaryHeap<Reverse<(usize, usize, usize)>>,
}

impl BpeTokenizer {
    pub(super) fn new(
        tokens: Vec<String>,
        types: Vec<i32>,
        merges: Vec<String>,
        eos: u32,
        pretokenizer: Pretokenizer,
    ) -> Result<Self> {
        if tokens.len() != types.len() {
            return Err(Error::Invalid("tokenizer token/type counts differ".into()));
        }
        if u32::try_from(tokens.len()).is_err() {
            return Err(Error::Unsupported(
                "tokenizer vocabulary exceeds u32".into(),
            ));
        }
        if types.get(eos as usize) != Some(&CONTROL) {
            return Err(Error::Invalid(
                "tokenizer EOS must be a control token".into(),
            ));
        }

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut normal_ids = HashMap::with_capacity(tokens.len());
        let mut whole_piece_ids = HashMap::with_capacity(tokens.len());
        let mut user_pieces = HashMap::<char, Vec<UserPiece>>::new();
        let mut user_defined_ids = HashMap::new();
        let mut control_ids = HashMap::new();
        let mut base_ids = [None; 256];
        let mut end_of_text = None;
        for (index, (piece, kind)) in tokens.iter().zip(types).enumerate() {
            let id = index as u32;
            let bytes = match kind {
                NORMAL => {
                    if piece.is_empty() || normal_ids.insert(piece.as_str(), id).is_some() {
                        return Err(Error::Invalid(format!(
                            "empty or duplicate normal tokenizer piece at ID {id}"
                        )));
                    }
                    let bytes = piece
                        .chars()
                        .map(symbol_byte)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            Error::Invalid(format!("invalid byte symbol in token {id}"))
                        })?
                        .into_boxed_slice();
                    if let [byte] = bytes.as_ref() {
                        base_ids[usize::from(*byte)] = Some(id);
                    } else {
                        whole_piece_ids.insert(bytes.clone(), id);
                    }
                    Some(bytes)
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
                Error::Invalid(format!(
                    "missing normal tokenizer piece for byte 0x{byte:02X}"
                ))
            })?;
        }

        let mut ranked = HashMap::with_capacity(merges.len());
        let mut joined = String::with_capacity(64);
        for (rank, rule) in merges.into_iter().enumerate() {
            // Exactly one ASCII separator. Neither side is escaped or trimmed.
            let (left, right) = rule
                .split_once(' ')
                .filter(|(left, right)| {
                    !left.is_empty() && !right.is_empty() && !right.contains(' ')
                })
                .ok_or_else(|| {
                    Error::Invalid(format!("malformed tokenizer merge at rank {rank}"))
                })?;
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let (Some(&left_id), Some(&right_id), Some(&token)) = (
                normal_ids.get(left),
                normal_ids.get(right),
                normal_ids.get(joined.as_str()),
            ) else {
                return Err(Error::Invalid(format!(
                    "tokenizer merge at rank {rank} refers to a missing normal piece"
                )));
            };
            if ranked
                .insert((left_id, right_id), Merge { rank, token })
                .is_some()
            {
                return Err(Error::Invalid(format!(
                    "duplicate tokenizer merge at rank {rank}"
                )));
            }
        }

        Ok(Self {
            pieces,
            byte_ids,
            whole_piece_ids,
            user_pieces,
            user_defined_ids,
            control_ids,
            merges: ranked,
            eos,
            end_of_text,
            pretokenizer,
        })
    }

    pub(super) fn encode(&self, mut text: &str) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        let mut scratch = Scratch::default();
        while let Some((offset, piece)) = find_user_piece(&self.user_pieces, text) {
            self.encode_text(&text[..offset], &mut scratch, &mut output);
            output.push(piece.id);
            text = &text[offset + piece.text.len()..];
        }
        self.encode_text(text, &mut scratch, &mut output);
        Ok(output)
    }

    fn encode_text(&self, mut text: &str, scratch: &mut Scratch, output: &mut Vec<u32>) {
        while !text.is_empty() {
            let len = match self.pretokenizer {
                Pretokenizer::WholePiece => piece_len(text),
                Pretokenizer::SingleDigit => single_digit_piece_len(text),
                Pretokenizer::O200k => o200k_piece_len(text),
            };
            let (piece, rest) = text.split_at(len);
            let bytes = piece.as_bytes();
            if matches!(
                self.pretokenizer,
                Pretokenizer::WholePiece | Pretokenizer::SingleDigit | Pretokenizer::O200k
            ) && let Some(&id) = self.whole_piece_ids.get(bytes)
            {
                output.push(id);
            } else {
                self.encode_piece(bytes, scratch, output);
            }
            text = rest;
        }
    }

    fn encode_piece(&self, bytes: &[u8], scratch: &mut Scratch, output: &mut Vec<u32>) {
        if bytes.len() <= 1 || self.merges.is_empty() {
            output.extend(bytes.iter().map(|&byte| self.byte_ids[usize::from(byte)]));
            return;
        }
        scratch.links.clear();
        scratch
            .links
            .extend(bytes.iter().enumerate().map(|(i, &byte)| Link {
                token: self.byte_ids[usize::from(byte)],
                prev: i.checked_sub(1),
                next: (i + 1 < bytes.len()).then_some(i + 1),
            }));
        for left in 0..bytes.len() - 1 {
            self.queue_pair(left, scratch);
        }

        // Only two adjacencies can change per merge. The heap holds O(n)
        // candidates in total, so a piece takes O(n log n) time at worst.
        while let Some(Reverse((rank, left, right))) = scratch.candidates.pop() {
            if scratch.links[left].next != Some(right) {
                continue;
            }
            let pair = (scratch.links[left].token, scratch.links[right].token);
            let Some(merge) = self.merges.get(&pair).filter(|m| m.rank == rank) else {
                continue;
            };
            scratch.links[left].token = merge.token;
            let next = scratch.links[right].next.take();
            scratch.links[left].next = next;
            if let Some(next) = next {
                scratch.links[next].prev = Some(left);
            }
            if let Some(prev) = scratch.links[left].prev {
                self.queue_pair(prev, scratch);
            }
            self.queue_pair(left, scratch);
        }

        let mut current = Some(0);
        while let Some(index) = current {
            let link = &scratch.links[index];
            output.push(link.token);
            current = link.next;
        }
    }

    fn queue_pair(&self, left: usize, scratch: &mut Scratch) {
        if let Some(right) = scratch.links[left].next {
            let pair = (scratch.links[left].token, scratch.links[right].token);
            if let Some(merge) = self.merges.get(&pair) {
                scratch.candidates.push(Reverse((merge.rank, left, right)));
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
        self.eos
    }

    pub(super) fn end_of_text_id(&self) -> Option<u32> {
        self.end_of_text
    }
}

pub(super) fn sort_user_pieces(user_pieces: &mut HashMap<char, Vec<UserPiece>>) {
    for group in user_pieces.values_mut() {
        group.sort_unstable_by(|a, b| {
            b.text
                .len()
                .cmp(&a.text.len())
                .then_with(|| a.text.cmp(&b.text))
        });
    }
}

pub(super) fn find_user_piece<'a>(
    user_pieces: &'a HashMap<char, Vec<UserPiece>>,
    text: &str,
) -> Option<(usize, &'a UserPiece)> {
    if user_pieces.is_empty() {
        return None;
    }
    text.char_indices().find_map(|(offset, first)| {
        let piece = user_pieces
            .get(&first)?
            .iter()
            .find(|piece| text[offset..].starts_with(piece.text.as_ref()))?;
        Some((offset, piece))
    })
}

// Inverse of the GPT-2 byte alphabet: printable byte ranges keep their code
// points, and the remaining bytes map in byte order to U+0100..=U+0143.
fn symbol_byte(symbol: char) -> Option<u8> {
    let cp = symbol as u32;
    match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(cp as u8),
        0x100..=0x120 => Some((cp - 0x100) as u8),
        0x121..=0x142 => Some((cp - 0x121 + 0x7F) as u8),
        0x143 => Some(0xAD),
        _ => None,
    }
}
