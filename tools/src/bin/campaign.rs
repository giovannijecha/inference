//! Deterministic ABBA scheduling for local Inference A/B receipts.

use inference_tools::{
    bench::{BenchError, Result},
    campaign::Campaign,
};
use std::{env, fs, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, manifest] if command == "plan" => {
            println!("{}", Campaign::read(Path::new(manifest))?.plan());
            Ok(())
        }
        [command, manifest, output] if command == "dry-run" => {
            let campaign = Campaign::read(Path::new(manifest))?;
            fs::create_dir(output)?;
            fs::write(Path::new(output).join("PLAN.tsv"), campaign.plan())?;
            Ok(())
        }
        [command, manifest, output] if command == "run" => {
            Campaign::read(Path::new(manifest))?.run(Path::new(output))
        }
        _ => Err(BenchError::invalid(
            "Usage: campaign plan MANIFEST | dry-run MANIFEST NEW_OUTPUT_DIR | run MANIFEST NEW_OUTPUT_DIR",
        )),
    }
}
