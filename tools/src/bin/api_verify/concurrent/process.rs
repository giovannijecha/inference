use super::super::{Profile, VerifyResult};
use inference_tools::service::{Launch, Service};
use std::path::Path;

pub(super) fn start(
    binary: &Path,
    model: &Path,
    profile: Profile,
    context: usize,
) -> VerifyResult<Service> {
    let mut options = vec![
        ("--max-active".into(), "4".into()),
        ("--max-pending".into(), "4".into()),
        ("--workspace-mib".into(), "4096".into()),
    ];
    if matches!(profile, Profile::CpuPacked) {
        options.push(("--threads".into(), "4".into()));
        options.push(("--max-batch".into(), "1".into()));
    } else {
        options.push(("--max-batch".into(), "4".into()));
    }
    Launch {
        binary,
        model,
        id: "api-concurrent",
        device: profile.device(),
        context,
        output: 8,
        options: &options,
    }
    .start()
}
