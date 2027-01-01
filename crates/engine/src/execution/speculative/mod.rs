//! Adaptive lossless speculative decoding (native MTP and n-gram lookup).

pub(crate) mod adaptive;
#[cfg(test)]
mod adaptive_tests;
pub(crate) mod native;
pub(crate) mod ngram;
pub(crate) mod progress;
pub(crate) mod rejection;
pub(crate) mod verify;
pub use adaptive::SpeculationMode;
