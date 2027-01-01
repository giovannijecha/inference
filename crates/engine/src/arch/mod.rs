//! Unified device backend extensions and composable model architecture adapters.

mod binding;
#[cfg(test)]
mod checkpoints;
mod draft;
pub(crate) mod load;
pub(crate) mod profiles;
pub(crate) use binding::{Forward, Network};
pub(crate) mod inkling;
pub(crate) mod lfm3;
mod memory;
pub(crate) mod nanbeige;
pub(crate) mod qwen4;
