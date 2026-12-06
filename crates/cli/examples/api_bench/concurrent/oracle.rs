use std::time::Instant;

use super::{Args, Outcome, Work, emit, run_one};

pub(super) fn collect(
    port: u16,
    args: &Args,
    works: &[Work],
    stage: &str,
    burst: usize,
) -> Vec<Outcome> {
    let epoch = Instant::now();
    works
        .iter()
        .map(|work| {
            let result = run_one(port, args.mode, work, epoch);
            emit(stage, burst, "serial", args, work, &result, None);
            result
        })
        .collect()
}
