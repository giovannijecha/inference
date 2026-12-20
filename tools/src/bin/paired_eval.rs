//! One-process-at-a-time native/reference ABBA comparison over fixed token IDs.

#[path = "paired_eval/http.rs"]
mod http;
#[path = "paired_eval/manifest.rs"]
mod manifest;
#[path = "paired_eval/native.rs"]
mod native;
#[path = "paired_eval/receipt.rs"]
mod receipt;

use std::{env, fs, path::Path, time::Duration};

use inference_tools::bench::{BenchError, Result, hash};
use manifest::Work;

pub struct Lane {
    ids: Vec<u32>,
    token_times: Vec<Duration>,
    prompt_tokens: usize,
    cached_tokens: usize,
    prefill: Duration,
    first: Duration,
    decode: Duration,
    elapsed: Duration,
    stop: String,
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, path, capacity] if command == "capacity" => native::capacity(
            Path::new(path),
            capacity.parse().map_err(|_| invalid("invalid capacity"))?,
        ),
        [command, manifest] if command == "plan" => plan(Path::new(manifest)),
        [command, manifest, arm] if command == "prime" => prime(Path::new(manifest), arm),
        [command, manifest, output, arm] if command == "capture" => {
            capture(Path::new(manifest), Path::new(output), arm)
        }
        [command, manifest, output, arm] if command == "arm" => {
            run_arm(Path::new(manifest), Path::new(output), arm)
        }
        [command, manifest, root] if command == "verify" => {
            receipt::verify(Path::new(manifest), Path::new(root))
        }
        _ => Err(invalid(
            "Usage: paired_eval capacity MODEL CONTEXT | paired_eval plan MANIFEST | prime MANIFEST A|B | capture BOOTSTRAP_MANIFEST NEW_OUTPUT_DIR A|B | arm MANIFEST NEW_OUTPUT_DIR A|B | verify MANIFEST RESULTS_ROOT",
        )),
    }
}

fn plan(path: &Path) -> Result<()> {
    let work = Work::read(path)?;
    if !work.sealed {
        return Err(invalid("plan requires a sealed manifest"));
    }
    work.verify_hashes()?;
    println!(
        "model={} parallel={} context={} prompt={}..{} output={} cache={} clock={} manifest={}",
        work.model.display(),
        work.parallel,
        work.context,
        work.prompts.iter().map(Vec::len).min().unwrap_or(0),
        work.prompts.iter().map(Vec::len).max().unwrap_or(0),
        work.output_tokens,
        if work.cache == manifest::Cache::Cold {
            "cold"
        } else {
            "restored"
        },
        work.clock_class,
        work.manifest_hash
    );
    for (cycle, slot, arm) in receipt::order() {
        println!(
            "{cycle:02}-{slot}-{arm}\tpaired_eval arm {} RESULT_ROOT/{cycle:02}-{slot}-{arm} {arm}",
            path.display()
        );
    }
    println!(
        "20 sequential arms; reference process must run only for B, terminate before A; clock receipt required per arm"
    );
    Ok(())
}

fn prime(path: &Path, arm: &str) -> Result<()> {
    let work = Work::read(path)?;
    work.verify_hashes()?;
    match arm {
        "A" => native::prime(&work),
        "B" => http::prime(&work),
        _ => Err(invalid("arm must be A or B")),
    }
}

fn run_arm(path: &Path, output: &Path, arm: &str) -> Result<()> {
    if arm != "A" && arm != "B" {
        return Err(invalid("arm must be A or B"));
    }
    let work = Work::read(path)?;
    if !work.sealed {
        return Err(invalid("arm requires a sealed manifest"));
    }
    if hash::file(&work.settings)? != work.settings_hash {
        return Err(invalid("settings changed after plan"));
    }
    fs::create_dir(output)?;
    let measured = match arm {
        "A" => native::arm(&work, output),
        "B" => http::arm(&work, output)
            .map(|(lanes, burst, start, end)| (lanes, 0, Duration::ZERO, burst, start, end)),
        _ => unreachable!(),
    };
    let (lanes, disk_hits, load, burst, start, end) = measured?;
    receipt::write_arm(
        output,
        &work,
        arm,
        &lanes,
        receipt::ArmTiming {
            disk_hits,
            load,
            burst,
            start_epoch: start,
            end_epoch: end,
        },
    )?;
    println!(
        "{arm} {} lanes: {} generated IDs, burst {:.3}s",
        work.parallel,
        lanes.iter().map(|lane| lane.ids.len()).sum::<usize>(),
        burst.as_secs_f64()
    );
    Ok(())
}

fn capture(path: &Path, output: &Path, arm: &str) -> Result<()> {
    if arm != "A" && arm != "B" {
        return Err(invalid("arm must be A or B"));
    }
    let work = Work::read(path)?;
    if work.sealed {
        return Err(invalid("capture requires a bootstrap manifest"));
    }
    work.verify_hashes()?;
    fs::create_dir(output)?;
    let (lanes, burst) = if arm == "A" {
        let (lanes, _, _, burst, _, _) = native::arm(&work, output)?;
        (lanes, burst)
    } else {
        let (lanes, burst, _, _) = http::arm(&work, output)?;
        (lanes, burst)
    };
    let mut ids = String::from("inference-ids-v1\n");
    for (index, lane) in lanes.iter().enumerate() {
        ids.push_str(&format!(
            "{index}\t{}\n",
            lane.ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        ));
    }
    let path = output.join("IDS.tsv");
    fs::write(&path, ids)?;
    let digest = hash::file(&path)?;
    fs::write(
        output.join("CAPTURE.tsv"),
        format!(
            "inference-paired-capture-v1\narm\t{arm}\nmanifest-sha256\t{}\nids-sha256\t{digest}\nburst-us\t{}\n",
            work.manifest_hash,
            burst.as_micros()
        ),
    )?;
    println!(
        "captured arm {arm} IDs: {digest}; burst {:.3}s",
        burst.as_secs_f64()
    );
    Ok(())
}

fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::invalid(message)
}
