use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::{ArtifactFile, add, hf, pull_with, verify};

const REVISION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("inference-artifact-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn file(name: &str, hash: &str) -> ArtifactFile {
    ArtifactFile {
        name: name.into(),
        sha256: hash.into(),
    }
}

#[test]
fn add_hashes_files_and_verify_detects_tampering() {
    let temp = Temp::new();
    let model = temp.0.join("model");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("a.gguf"), b"abc").unwrap();
    fs::write(model.join("config.json"), b"").unwrap();
    let record = add(&temp.0, Path::new("model")).unwrap();
    assert_eq!(
        record.files,
        vec![file("a.gguf", ABC), file("config.json", EMPTY)]
    );
    verify(&temp.0, &model, &record.files).unwrap();
    fs::write(model.join("a.gguf"), b"changed").unwrap();
    assert!(
        verify(&temp.0, &model, &record.files)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );
}

#[test]
fn local_paths_reject_traversal_and_links() {
    let temp = Temp::new();
    assert!(add(&temp.0, Path::new("../escape")).is_err());
    fs::write(temp.0.join("model.gguf"), b"abc").unwrap();
    let record = add(&temp.0, Path::new("model.gguf")).unwrap();
    assert_eq!(record.files, vec![file("model.gguf", ABC)]);
    assert!(
        verify(
            &temp.0,
            &temp.0.join("model.gguf"),
            &[file("../model.gguf", ABC)]
        )
        .is_err()
    );
}

#[cfg(unix)]
#[test]
fn local_add_rejects_symbolic_link() {
    use std::os::unix::fs::symlink;
    let temp = Temp::new();
    fs::write(temp.0.join("real.gguf"), b"abc").unwrap();
    symlink("real.gguf", temp.0.join("alias.gguf")).unwrap();
    assert!(
        add(&temp.0, Path::new("alias.gguf"))
            .unwrap_err()
            .contains("symbolic link")
    );
}

#[test]
fn pinned_metadata_and_manual_hash_priority() {
    let body = format!(
        r#"{{"sha":"{REVISION}","siblings":[{{"rfilename":"a.gguf","size":3,"lfs":{{"oid":"{ABC}"}}}}]}}"#
    );
    let metadata = hf::parse_metadata(&body, REVISION).unwrap();
    let selected = hf::select(&metadata, &[file("a.gguf", "")]).unwrap();
    assert_eq!(selected[0].sha256, ABC);
    let manual = hf::select(&metadata, &[file("a.gguf", EMPTY)]).unwrap();
    assert_eq!(manual[0].sha256, EMPTY);
    let sha_field = body.replace("oid", "sha256");
    let with_sha = hf::parse_metadata(&sha_field, REVISION).unwrap();
    assert_eq!(
        hf::select(&with_sha, &[file("a.gguf", "")]).unwrap()[0].sha256,
        ABC
    );
    let bad_oid = body.replace(ABC, "not-a-sha256");
    let metadata = hf::parse_metadata(&bad_oid, REVISION).unwrap();
    assert_eq!(
        hf::select(&metadata, &[file("a.gguf", EMPTY)]).unwrap()[0].sha256,
        EMPTY
    );
    assert!(hf::select(&metadata, &[file("a.gguf", "")]).is_err());
    assert!(hf::parse_metadata(&body, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").is_err());
}

#[test]
fn shards_must_all_be_selected() {
    let metadata = hf::fake_metadata(&[
        ("model-00001-of-00002.gguf", ABC, 3),
        ("model-00002-of-00002.gguf", ABC, 3),
    ]);
    let first = hf::select(&metadata, &[file("model-00001-of-00002.gguf", "")]).unwrap();
    assert!(
        hf::validate_shards(&first)
            .unwrap_err()
            .contains("missing shard")
    );
    let both = hf::select(
        &metadata,
        &[
            file("model-00001-of-00002.gguf", ""),
            file("model-00002-of-00002.gguf", ""),
        ],
    )
    .unwrap();
    hf::validate_shards(&both).unwrap();
}

struct Fake;

impl hf::Fetch for Fake {
    fn metadata(&self, _: &str, _: &str) -> Result<hf::Metadata, String> {
        Ok(hf::fake_metadata(&[("model.gguf", ABC, 3)]))
    }

    fn download(
        &self,
        _: &str,
        _: &str,
        stage: &Path,
        file: &hf::SelectedFile,
    ) -> Result<(), String> {
        let path = stage.join(&file.name);
        let old = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let mut output = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        output
            .write_all(&b"abc"[old as usize..])
            .map_err(|e| e.to_string())
    }
}

#[test]
fn pull_resumes_verified_staging_and_keeps_recorded_digest() {
    let temp = Temp::new();
    let stage = temp.0.join(".inference-staging/owner/repo").join(REVISION);
    fs::create_dir_all(&stage).unwrap();
    fs::write(stage.join("model.gguf"), b"a").unwrap();
    let record = pull_with(
        &temp.0,
        "owner/repo",
        REVISION,
        &[file("model.gguf", "")],
        3,
        &Fake,
    )
    .unwrap();
    assert_eq!(record.files, vec![file("model.gguf", ABC)]);
    assert_eq!(record.revision.as_deref(), Some(REVISION));
    verify(&temp.0, &temp.0.join(&record.path), &record.files).unwrap();
    assert_eq!(
        super::checkpoint(&temp.0, &temp.0.join(&record.path), &record.files)
            .unwrap()
            .file_name()
            .unwrap(),
        "model.gguf"
    );
    assert!(!stage.exists());
}

#[test]
fn pull_rejects_budget_before_writing() {
    let temp = Temp::new();
    let error = pull_with(
        &temp.0,
        "owner/repo",
        REVISION,
        &[file("model.gguf", "")],
        2,
        &Fake,
    )
    .unwrap_err();
    assert!(error.contains("disk budget"));
    assert!(!temp.0.join("owner").exists());
}

#[test]
fn adding_a_shard_records_the_whole_model() {
    let temp = Temp::new();
    let first = Path::new("tiny-00001-of-00002.gguf");
    let second = Path::new("tiny-00002-of-00002.gguf");
    fs::write(temp.0.join(first), b"a").unwrap();
    assert!(super::add(&temp.0, first).is_err());
    fs::write(temp.0.join(second), b"b").unwrap();
    let record = super::add(&temp.0, first).unwrap();
    let dir = temp.0.join(record.path);
    assert_eq!(record.files.len(), 2);
    assert!(
        super::checkpoint(&temp.0, &dir, &record.files)
            .unwrap()
            .ends_with(first)
    );
    verify(&temp.0, &dir, &record.files).unwrap();
    fs::write(temp.0.join(second), b"c").unwrap();
    assert!(verify(&temp.0, &dir, &record.files).is_err());
}

#[test]
fn add_and_verify_multi_shard_detects_truncation_and_single_bit_corruption() {
    let temp = Temp::new();
    let s1 = temp.0.join("model-00001-of-00002.gguf");
    let s2 = temp.0.join("model-00002-of-00002.gguf");
    let p1 = vec![0x11u8; 131_077];
    let p2 = vec![0x22u8; 70_003];
    fs::write(&s1, &p1).unwrap();
    fs::write(&s2, &p2).unwrap();

    let record = add(&temp.0, Path::new("model-00001-of-00002.gguf")).unwrap();
    assert_eq!(record.files.len(), 2);
    verify(&temp.0, &temp.0, &record.files).unwrap();

    // Truncation on second shard fails explicitly.
    fs::write(&s2, &p2[..p2.len() - 1]).unwrap();
    assert!(
        verify(&temp.0, &temp.0, &record.files)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );

    // Restore s2 and flip a single bit in s1.
    fs::write(&s2, &p2).unwrap();
    let mut bad1 = p1.clone();
    bad1[65_536] ^= 0x01;
    fs::write(&s1, &bad1).unwrap();
    assert!(
        verify(&temp.0, &temp.0, &record.files)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );
}

#[test]
fn root_and_volume_boundary_classification_keeps_relative_restrictions() {
    use super::paths::{EntryLocation, classify_under_root, relative_path};
    assert_eq!(
        classify_under_root(Path::new("/"), Path::new("/")).unwrap(),
        EntryLocation::Root
    );
    assert_eq!(
        classify_under_root(Path::new("/"), Path::new("/model.gguf")).unwrap(),
        EntryLocation::Child(PathBuf::from("model.gguf"))
    );
    assert_eq!(
        classify_under_root(Path::new("C:\\"), Path::new("C:\\")).unwrap(),
        EntryLocation::Root
    );
    assert_eq!(
        classify_under_root(Path::new("/my café weights"), Path::new("/my café weights")).unwrap(),
        EntryLocation::Root
    );
    assert_eq!(
        classify_under_root(
            Path::new("/my café weights"),
            Path::new("/my café weights/sub/m.gguf")
        )
        .unwrap(),
        EntryLocation::Child(PathBuf::from("sub/m.gguf"))
    );
    assert_eq!(
        classify_under_root(Path::new("/a/../weights"), Path::new("/a/../weights")).unwrap(),
        EntryLocation::Root
    );
    assert!(
        classify_under_root(
            Path::new("/a/../weights"),
            Path::new("/a/../weights/sub/..")
        )
        .is_err()
    );
    assert!(relative_path(Path::new("")).is_err());
    assert!(classify_under_root(Path::new(""), Path::new("a.gguf")).is_err());
    assert!(classify_under_root(Path::new("/my café weights"), Path::new("")).is_err());
    assert!(
        classify_under_root(Path::new("/my café weights"), Path::new("/other/m.gguf")).is_err()
    );
    assert!(
        classify_under_root(
            Path::new("/my café weights"),
            Path::new("/my café weights/bad name.gguf")
        )
        .is_err()
    );
    assert!(
        classify_under_root(
            Path::new("/my café weights"),
            Path::new("/my café weights/sub/../m.gguf")
        )
        .is_err()
    );
}

#[test]
fn root_level_split_gguf_verifies_in_space_and_non_ascii_root_while_rejecting_unsafe_members() {
    let temp = Temp::new();
    let root = temp.0.join("my café weights");
    fs::create_dir_all(&root).unwrap();
    let s1 = Path::new("m-00001-of-00002.gguf");
    let s2 = Path::new("m-00002-of-00002.gguf");
    fs::write(root.join(s1), b"abc").unwrap();
    fs::write(root.join(s2), b"abc").unwrap();

    let record = add(&root, s1).unwrap();
    assert_eq!(record.path, PathBuf::new());
    let entry_path = root.join(&record.path);
    verify(&root, &entry_path, &record.files).unwrap();
    assert!(
        super::checkpoint(&root, &entry_path, &record.files)
            .unwrap()
            .ends_with(s1)
    );
    // Unsafe artifact-relative member names and empty names remain rejected.
    assert!(verify(&root, &entry_path, &[file("bad name.gguf", ABC)]).is_err());
    assert!(verify(&root, &entry_path, &[file("", ABC)]).is_err());
    assert!(verify(&root, &entry_path, &[file("CON.gguf", ABC)]).is_err());
    assert!(add(&root, Path::new("")).is_err());
}

#[cfg(unix)]
#[test]
fn verify_and_checkpoint_reject_direct_and_intermediate_in_root_symlinks() {
    use std::os::unix::fs::symlink;
    let temp = Temp::new();
    let root = temp.0.join("weights dir");
    let sub = root.join("sub");
    let alt = root.join("alt");
    fs::create_dir_all(&sub).unwrap();
    fs::create_dir_all(&alt).unwrap();
    fs::write(sub.join("m.gguf"), b"abc").unwrap();
    fs::write(alt.join("m.gguf"), b"abc").unwrap();

    let rec = add(&root, Path::new("sub/m.gguf")).unwrap();
    let entry = root.join(&rec.path);
    verify(&root, &entry, &rec.files).unwrap();

    // Replace intermediate dir with in-root symlink holding identical bytes.
    fs::remove_dir_all(&sub).unwrap();
    symlink(&alt, &sub).unwrap();
    assert!(
        verify(&root, &entry, &rec.files)
            .unwrap_err()
            .contains("symbolic link")
    );
    assert!(super::checkpoint(&root, &entry, &rec.files).is_err());
}

#[cfg(windows)]
#[test]
fn verify_and_checkpoint_reject_windows_directory_junction_reparse_point() {
    let temp = Temp::new();
    let root = temp.0.join("weights dir");
    let sub = root.join("sub");
    let alt = root.join("alt");
    fs::create_dir_all(&sub).unwrap();
    fs::create_dir_all(&alt).unwrap();
    fs::write(sub.join("m.gguf"), b"abc").unwrap();
    fs::write(alt.join("m.gguf"), b"abc").unwrap();

    let rec = add(&root, Path::new("sub/m.gguf")).unwrap();
    let entry = root.join(&rec.path);
    verify(&root, &entry, &rec.files).unwrap();

    fs::remove_dir_all(&sub).unwrap();
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&sub)
        .arg(&alt)
        .output()
        .unwrap();
    assert!(status.status.success());
    assert!(
        verify(&root, &entry, &rec.files)
            .unwrap_err()
            .contains("symbolic link")
    );
    assert!(super::checkpoint(&root, &entry, &rec.files).is_err());
}
