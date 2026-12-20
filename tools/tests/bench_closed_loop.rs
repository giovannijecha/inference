#[allow(dead_code)]
#[path = "../../crates/engine/tests/support/mod.rs"]
mod support;

use inference_tools::bench::hash;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use support::{Checkpoint, Encoding, FileFixture};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "inference-tools-test-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn capture_and_replay_full_rows_from_generated_checkpoint() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::F32, None).bytes());
    let scratch = Scratch::new();
    let binary = PathBuf::from(env!("CARGO_BIN_EXE_microbench"));
    let manifest = scratch.0.join("WORKLOAD.tsv");
    let data = format!(
        "inference-micro-v1\nmodel\t{}\nartifact\t{}\t{}\nexecutable-sha256\t{}\nprofile\tscalar\nclock-class\tsynthetic\ncontext\t8\nprompt-ids\t65 66\noutput-tokens\t2\nwarmups\t1\nrepetitions\t1\ncache\tcold\nseed\t0\n",
        file.path().display(),
        file.path().display(),
        hash::file(file.path()).unwrap(),
        hash::file(&binary).unwrap(),
    );
    fs::write(&manifest, data).unwrap();
    let capture = scratch.0.join("capture");
    let replay = scratch.0.join("replay");
    for args in [
        vec![
            "capture".to_owned(),
            manifest.display().to_string(),
            capture.display().to_string(),
        ],
        vec![
            "replay".to_owned(),
            manifest.display().to_string(),
            capture.display().to_string(),
            replay.display().to_string(),
        ],
    ] {
        let output = Command::new(&binary).args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let ids = fs::read(capture.join("REFERENCE.ids")).unwrap();
    let rows = fs::read(capture.join("REFERENCE.f32le")).unwrap();
    assert!(!ids.is_empty() && !rows.is_empty());
    assert!(
        fs::read_to_string(replay.join("RESULTS.tsv"))
            .unwrap()
            .contains("\texact\t")
    );
    let wrong = scratch.0.join("wrong-reference");
    fs::create_dir(&wrong).unwrap();
    fs::write(wrong.join("REFERENCE.ids"), &ids).unwrap();
    let mut changed = rows;
    changed[0] ^= 1;
    fs::write(wrong.join("REFERENCE.f32le"), changed).unwrap();
    let mismatch = scratch.0.join("mismatch");
    let failed = Command::new(&binary)
        .arg("replay")
        .arg(&manifest)
        .arg(&wrong)
        .arg(&mismatch)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(
        fs::read_to_string(mismatch.join("RESULTS.tsv"))
            .unwrap()
            .contains("\tmismatch\t")
    );
    // The first file exists and hashes correctly. The missing second part
    // must still prevent acceptance before loading any weights.
    let first = scratch.0.join("model-00001-of-00002.gguf");
    fs::copy(file.path(), &first).unwrap();
    let split = fs::read_to_string(&manifest)
        .unwrap()
        .replace(file.path().to_str().unwrap(), first.to_str().unwrap());
    let partial = scratch.0.join("SPLIT.tsv");
    fs::write(&partial, split).unwrap();
    let partial = inference_tools::bench::manifest::Manifest::read(&partial).unwrap();
    assert!(
        partial
            .verify_artifacts()
            .unwrap_err()
            .to_string()
            .contains("missing split artifact")
    );

    let campaign = scratch.0.join("CAMPAIGN.tsv");
    let binary_hash = hash::file(&binary).unwrap();
    fs::write(&campaign, format!(
        "inference-campaign-v1\narm-a\t{}\t{}\t{binary_hash}\narm-b\t{}\t{}\t{binary_hash}\ncycles\t3\n",
        binary.display(), manifest.display(), binary.display(), manifest.display(),
    )).unwrap();
    let unpaired = scratch.0.join("DIFFERENT.tsv");
    fs::write(
        &unpaired,
        fs::read_to_string(&manifest)
            .unwrap()
            .replace("65 66", "66 65"),
    )
    .unwrap();
    let changed = scratch.0.join("MISMATCH.tsv");
    let pair = fs::read_to_string(&campaign).unwrap().replacen(
        manifest.to_str().unwrap(),
        unpaired.to_str().unwrap(),
        1,
    );
    fs::write(&changed, pair).unwrap();
    assert!(inference_tools::campaign::Campaign::read(&changed).is_err());
    let plan = scratch.0.join("plan");
    let output = Command::new(env!("CARGO_BIN_EXE_campaign"))
        .args([
            "dry-run",
            &campaign.display().to_string(),
            &plan.display().to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan = fs::read_to_string(plan.join("PLAN.tsv")).unwrap();
    assert_eq!(plan.lines().count(), 12);
    assert!(plan.contains("cycle=1 slot=1 arm=A"));
    assert!(plan.contains("cycle=3 slot=4 arm=A"));
}
