//! Checked launch shapes and scalar argument ABI.

use crate::{Error, Result};

macro_rules! launch {
    ($device:expr, $kernel:ident, $grid:expr, $threads:expr; $($arg:expr),+ $(,)?) => {{
        launch!($device, ($crate::cuda::context::Kernel::$kernel), $grid, $threads; $($arg),+)
    }};
    ($device:expr, ($kernel:expr), $grid:expr, $threads:expr; $($arg:expr),+ $(,)?) => {{
        // SAFETY: the enclosing operation validates its shaped buffers; the
        // scalar arguments match the corresponding device entry point.
        unsafe {
            $device.context.launch(
                $kernel,
                $grid,
                [$threads, 1, 1],
                [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+],
            )
        }
    }};
}

pub(super) use launch;

pub(super) fn dim(n: usize) -> u32 {
    u32::try_from(n).expect("bounded model and session dimension")
}

pub(super) fn grid(n: usize, threads: u32) -> [u32; 3] {
    [dim(n).div_ceil(threads), 1, 1]
}

pub(super) fn require(condition: bool) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::invalid("CUDA operation shape mismatch"))
    }
}
