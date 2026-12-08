//! Ordered pretokenization of raw UTF-8 for the pinned LFM3 tokenizer.

use super::unicode;

// LiquidAI/LFM3-1.7B tokenizer.json, revision f382538cba9c99c6706a608e91c567c7b530b751:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// There is no normalizer, extra byte-level regex, or leading space insertion.
pub(super) fn piece_len(text: &str) -> usize {
    let Some(first) = text.chars().next() else {
        return 0;
    };
    if let Some(len) = contraction_len(text) {
        return len;
    }

    let first_len = first.len_utf8();
    let rest = &text[first_len..];
    if is_letter(first) {
        return first_len + run_len(rest, is_letter);
    }
    if is_number(first) {
        return first_len
            + rest
                .chars()
                .take(2)
                .take_while(|&c| is_number(c))
                .map(char::len_utf8)
                .sum::<usize>();
    }
    // A letter run can take one leading scalar other than CR/LF, L, or N.
    if !is_line_break(first) {
        let letters = run_len(rest, is_letter);
        if letters != 0 {
            return first_len + letters;
        }
    }

    let prefix = usize::from(first == ' ');
    let symbols = run_len(&text[prefix..], |c| {
        !c.is_whitespace() && !is_letter(c) && !is_number(c)
    });
    if symbols != 0 {
        let end = prefix + symbols;
        return end + run_len(&text[end..], is_line_break);
    }

    let mut end = 0;
    let mut last_start = 0;
    let mut line_end = 0;
    for (offset, c) in text.char_indices().take_while(|(_, c)| c.is_whitespace()) {
        last_start = offset;
        end = offset + c.len_utf8();
        if is_line_break(c) {
            line_end = end;
        }
    }
    if line_end != 0 {
        // The greedy newline alternative stops at the last CR or LF.
        line_end
    } else if end != text.len() && last_start != 0 {
        // \s+(?!\S) backtracks one scalar before non-whitespace.
        last_start
    } else {
        end
    }
}

/// Mellum2 isolates every Unicode number before GPT-2 style word splitting.
pub(super) fn mellum_piece_len(text: &str) -> usize {
    let Some(first) = text.chars().next() else {
        return 0;
    };
    if is_number(first) {
        return first.len_utf8();
    }
    if let Some(len) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
        .into_iter()
        .find(|suffix| text.starts_with(suffix))
        .map(str::len)
    {
        return len;
    }

    let prefix = usize::from(first == ' ');
    let body = &text[prefix..];
    if let Some(next) = body.chars().next() {
        if is_letter(next) {
            return prefix + run_len(body, is_letter);
        }
        if !next.is_whitespace() && !is_number(next) {
            return prefix
                + run_len(body, |c| {
                    !c.is_whitespace() && !is_letter(c) && !is_number(c)
                });
        }
    }

    let whitespace = run_len(text, char::is_whitespace);
    if whitespace == text.len() {
        return whitespace;
    }
    // The trailing-space lookahead leaves one whitespace scalar to join
    // the following word or symbol when the run has multiple scalars.
    text[..whitespace]
        .char_indices()
        .last()
        .map_or(whitespace, |(last, _)| last.max(first.len_utf8()))
}

fn contraction_len(text: &str) -> Option<usize> {
    let mut chars = text.strip_prefix('\'')?.chars();
    let first = chars.next()?;
    let letters = match first {
        's' | 'S' | '\u{017F}' | 't' | 'T' | 'm' | 'M' | 'd' | 'D' => first.len_utf8(),
        'r' | 'R' | 'v' | 'V' if matches!(chars.next(), Some('e' | 'E')) => 2,
        'l' | 'L' if matches!(chars.next(), Some('l' | 'L')) => 2,
        _ => return None,
    };
    Some(1 + letters)
}

fn is_line_break(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

fn run_len(text: &str, accepts: impl Fn(char) -> bool) -> usize {
    text.char_indices()
        .find_map(|(offset, c)| (!accepts(c)).then_some(offset))
        .unwrap_or(text.len())
}

fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_ranges(c, unicode::LETTERS)
    }
}

fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(c, unicode::NUMBERS)
    }
}

fn in_ranges(c: char, ranges: &[(u32, u32)]) -> bool {
    let cp = c as u32;
    let i = ranges.partition_point(|&(start, _)| start <= cp);
    i > 0 && cp <= ranges[i - 1].1
}

#[cfg(test)]
mod tests {
    use super::{mellum_piece_len, piece_len};

    fn split(mut text: &str) -> Vec<&str> {
        let mut pieces = Vec::new();
        while !text.is_empty() {
            let len = piece_len(text);
            assert_ne!(len, 0);
            let (piece, rest) = text.split_at(len);
            pieces.push(piece);
            text = rest;
        }
        pieces
    }

    fn split_mellum(mut text: &str) -> Vec<&str> {
        let mut pieces = Vec::new();
        while !text.is_empty() {
            let len = mellum_piece_len(text);
            assert_ne!(len, 0);
            let (piece, rest) = text.split_at(len);
            pieces.push(piece);
            text = rest;
        }
        pieces
    }

    #[test]
    fn mellum_isolates_numbers_and_uses_gpt2_word_boundaries() {
        assert_eq!(
            split_mellum("abc123 45"),
            ["abc", "1", "2", "3", " ", "4", "5"]
        );
        assert_eq!(split_mellum("hi!there"), ["hi", "!", "there"]);
        assert_eq!(split_mellum("we're I'M"), ["we", "'re", " I", "'", "M"]);
        assert_eq!(split_mellum("  hi\n\n"), [" ", " hi", "\n\n"]);
        assert_eq!(split_mellum("πⅣ٢中"), ["π", "Ⅳ", "٢", "中"]);
    }

    #[test]
    fn split_prioritizes_contractions_and_unicode_categories() {
        assert_eq!(
            split("we'RE've'Ll'd'M'T'Sally"),
            ["we", "'RE", "'ve", "'Ll", "'d", "'M", "'T", "'S", "ally"]
        );
        assert_eq!(
            split("one'ſay I’ll 're"),
            ["one", "'ſ", "ay", " I", "’ll", " '", "re"]
        );
        // N includes Nd/Nl/No. U+0345 is Alphabetic but is a mark, not a
        // letter. U+2EBF0 is a CJK letter added in Unicode 15.1.
        assert_eq!(
            split("!π字Ⅳ٢²四\u{0345}α\u{2EBF0}"),
            ["!π字", "Ⅳ٢²", "四", "\u{0345}α\u{2EBF0}"]
        );
    }

    #[test]
    fn groups_up_to_three_unicode_numbers_from_the_left() {
        assert_eq!(
            split("à1234567 Ⅳ٢²⅔四!!\r\n"),
            ["à", "123", "456", "7", " ", "Ⅳ٢²", "⅔", "四", "!!\r\n"]
        );
    }

    #[test]
    fn split_respects_punctuation_newlines_and_whitespace_lookahead() {
        assert_eq!(split("a!?\r\n  b"), ["a", "!?\r\n", " ", " b"]);
        assert_eq!(split("\t\r\n \r \n  z"), ["\t\r\n \r \n", " ", " z"]);
        assert_eq!(split("\n \n\t"), ["\n \n", "\t"]);
        assert_eq!(split("  !  99  "), [" ", " !", " ", " ", "99", "  "]);
        assert_eq!(
            split("\u{A0}\u{85}a\u{2028}!\u{1C}b"),
            ["\u{A0}", "\u{85}a", "\u{2028}", "!\u{1C}", "b"]
        );
    }
}
