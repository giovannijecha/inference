//! Generic device memory probing and placement planning.

pub(crate) mod machine;
pub(crate) mod planner;

#[cfg(feature = "cuda")]
pub(crate) mod window;
