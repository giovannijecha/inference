//! Load-level speculation policy resolution for Qwen4 (`qwen4exp`) on CUDA.

use crate::{Error, Result, SpeculationMode};

/// Resolves the effective `(SpeculationMode, mtp_draft_depth)` for Qwen4 CUDA.
///
/// - On Qwen4 CUDA `balanced` (`is_balanced == true`):
///   - Truly implicit loads (`speculation: None`, `mtp_depth: None`) default to
///     target-only `(SpeculationMode::Off, 0)` so greedy generation is not
///     routed through wall-clock-driven adaptive MTP without explicit opt-in.
///   - Explicit `speculation` (`Auto`, `Off`, `Ngram`, `Mtp`) and explicit
///     `mtp_depth` are preserved without conflating depth with a fixed policy.
///   - Explicit contradictions (`Off`/`Ngram` with `mtp_depth > 0`, or `Mtp`
///     with `mtp_depth == 0`) fail before weight allocation.
/// - On Qwen4 CUDA `strict` (`is_balanced == false`): preserves stock behavior.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn resolve_cuda_speculation_policy(
    is_balanced: bool,
    has_mtp: bool,
    speculation: Option<SpeculationMode>,
    mtp_depth: Option<usize>,
) -> Result<(SpeculationMode, usize)> {
    if !is_balanced {
        let mode = speculation.unwrap_or_default();
        let depth = if has_mtp {
            mtp_depth
                .unwrap_or(if mode.uses_mtp() { 2 } else { 0 })
                .min(2)
        } else {
            0
        };
        return Ok((mode, depth));
    }
    let mode = match (speculation, mtp_depth) {
        (Some(explicit), _) => explicit,
        (None, None) => SpeculationMode::Off,
        (None, Some(_)) => SpeculationMode::default(),
    };
    if !mode.uses_mtp() && mtp_depth.is_some_and(|d| d > 0) {
        return Err(Error::invalid(format!(
            "speculation mode '{}' disables MTP and conflicts with mtp_depth",
            mode.name()
        )));
    }
    if mode == SpeculationMode::Mtp && mtp_depth == Some(0) {
        return Err(Error::invalid(
            "speculation mode 'mtp' conflicts with mtp_depth = 0",
        ));
    }
    let depth = if has_mtp && mode.uses_mtp() {
        mtp_depth.unwrap_or(2).min(2)
    } else {
        0
    };
    Ok((mode, depth))
}
