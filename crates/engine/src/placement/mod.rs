//! Generic device memory probing and placement planning.

pub(crate) mod machine;
mod options;
pub use options::LoadOptions;
pub(crate) mod planner;

#[cfg(feature = "cuda")]
pub(crate) mod window;
