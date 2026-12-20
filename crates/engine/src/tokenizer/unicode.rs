//! Unicode 15.1.0 General_Category range exports for tokenizer pre-tokenization.
//!
//! The underlying range tables are generated data derived from Unicode 15.1.0
//! (Unicode License v3) and isolated in `unicode_generated.rs`.

#[path = "unicode_generated.rs"]
mod generated;

pub(super) use generated::{LETTERS, LOWER_LETTERS, MARKS, NUMBERS, UPPER_TITLE_LETTERS};
