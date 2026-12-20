use crate::args::{Args, Profile};
use inference_tools::service::{Launch, Service};
pub(super) fn start(args: &Args) -> Result<Service, Box<dyn std::error::Error>> {
    Launch {
        binary: args.binary.as_deref().ok_or("missing CLI binary")?,
        model: &args.model,
        id: "api-bench",
        device: args.profile.device(),
        context: args.context,
        output: if matches!(args.profile, Profile::Avx2Packed) {
            8
        } else {
            64
        },
        options: &args.serve_options,
    }
    .start()
}
