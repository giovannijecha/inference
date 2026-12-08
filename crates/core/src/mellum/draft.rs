//! Target verification for the optional one-token Mellum draft head.

use crate::{Error, Result};

mod head;
pub(crate) use head::{Draft, DraftOps, DraftWorkspace};

/// A provisional second row is reusable only when its input equals the
/// target decision after the first row and both fit the logical session.
pub(crate) fn confirmed(
    current: u32,
    candidate: u32,
    target_next: u32,
    remaining: usize,
    stop: impl Fn(u32) -> bool,
) -> Result<Option<u32>> {
    if remaining == 0 {
        return Err(Error::invalid("no context for speculative step"));
    }
    Ok((remaining > 1 && !stop(current) && candidate == target_next).then_some(candidate))
}

pub(crate) fn require_greedy(greedy: bool) -> Result<()> {
    if greedy {
        Ok(())
    } else {
        Err(Error::unsupported(
            "the Mellum MTP profile requires greedy sampling",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_target_confirmed_input_can_reuse_a_second_row() {
        let stop = |id| id == 28;
        assert_eq!(confirmed(7, 8, 8, 2, stop).unwrap(), Some(8));
        assert_eq!(confirmed(7, 9, 8, 2, stop).unwrap(), None);
        assert_eq!(confirmed(7, 28, 28, 2, stop).unwrap(), Some(28));
        assert_eq!(confirmed(28, 8, 8, 2, stop).unwrap(), None);
        assert_eq!(confirmed(7, 8, 8, 1, stop).unwrap(), None);
        assert!(confirmed(7, 8, 8, 0, stop).is_err());
        assert!(require_greedy(false).is_err());
    }
}
