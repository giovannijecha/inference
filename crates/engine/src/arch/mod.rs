//! Unified device backend extensions and composable model architecture adapters.

mod binding;
#[cfg(test)]
mod checkpoints;
mod cohort;
mod draft;
pub(crate) mod load;
pub(crate) mod profiles;
pub(crate) use binding::{Forward, Network};
pub(crate) mod inkling;
pub(crate) mod lfm3;
pub(crate) mod looped;
mod memory;
pub(crate) mod nanbeige;
pub(crate) mod qwen4;

/// Explicit numerical execution profile surfaced in API responses, `/health`,
/// and evaluation receipts. `Balanced` is the certified default; `Strict`
/// remains explicitly available for exact-F32 verification and baselines.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ComputeProfile {
    Strict,
    #[default]
    Balanced,
}

impl ComputeProfile {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Balanced => "balanced",
        }
    }
}

impl std::str::FromStr for ComputeProfile {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "strict" => Ok(Self::Strict),
            "balanced" => Ok(Self::Balanced),
            _ => Err("profile must be strict or balanced"),
        }
    }
}
