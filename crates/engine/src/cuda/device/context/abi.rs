//! Check test launch arity against the compiled device program before submitting work.

use super::{KERNEL_NAMES, Kernel, PROGRAM};
use crate::{Error, Result};
use std::{collections::HashMap, sync::OnceLock};

pub(super) fn check(kernel: Kernel, supplied: usize) -> Result<()> {
    static COUNTS: OnceLock<Vec<usize>> = OnceLock::new();
    let counts = COUNTS.get_or_init(|| {
        let ptx = std::str::from_utf8(PROGRAM).expect("CUDA compiler emitted PTX text");
        let signatures: HashMap<_, _> = ptx
            .split(".entry ")
            .skip(1)
            .map(|entry| {
                let (name, body) = entry.split_once('(').expect("PTX entry signature");
                let (args, _) = body.split_once(')').expect("closed PTX signature");
                (
                    name.trim(),
                    args.split_whitespace()
                        .filter(|&word| word == ".param")
                        .count(),
                )
            })
            .collect();
        KERNEL_NAMES
            .iter()
            .map(|name| signatures[name.to_str().expect("ASCII CUDA kernel name")])
            .collect()
    });
    let index = kernel as usize;
    let declared = counts[index];
    if declared != supplied {
        return Err(Error::device(format!(
            "CUDA kernel {} declares {declared} arguments, received {supplied}",
            KERNEL_NAMES[index].to_string_lossy()
        )));
    }
    Ok(())
}

#[test]
fn routed_launch_rejects_an_extra_pointer_before_driver_submission() {
    assert!(check(Kernel::RoutedProject, 9).is_ok());
    assert!(check(Kernel::RoutedProject, 10).is_err());
}
