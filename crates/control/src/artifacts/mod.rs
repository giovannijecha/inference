//! Local model artifact integrity and explicit Hugging Face pulls.

mod checkpoint;
mod hf;
pub use checkpoint::checkpoint;
mod paths;

use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
};

use inference_engine::{sha256_file_hex, sha256_large_file_hex};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactFile {
    pub name: String,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub struct ArtifactRecord {
    pub path: PathBuf,
    pub files: Vec<ArtifactFile>,
    pub revision: Option<String>,
}

pub fn add(root: &Path, relative: &Path) -> Result<ArtifactRecord, String> {
    let root = paths::root(root)?;
    let relative = paths::relative_path(relative)?;
    let path = paths::existing(&root, &relative)?;
    let mut files = Vec::new();
    if path.is_file()
        && let Some((prefix, index, total, suffix)) = relative
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(hf::shard_parts)
    {
        if index != 1 || !(1..=512).contains(&total) {
            return Err("select the first shard of a complete set".into());
        }
        let parent = relative.parent().unwrap_or(Path::new(""));
        for i in 1..=total {
            let name = format!("{prefix}-{i:05}-of-{total:05}{suffix}");
            let part = paths::existing(&root, &parent.join(&name))?;
            if !part.is_file() {
                return Err("shard is not a regular file".into());
            }
            files.push(ArtifactFile {
                name,
                sha256: hash_artifact_file(&part)?,
            });
        }
        return Ok(ArtifactRecord {
            path: parent.to_owned(),
            files,
            revision: None,
        });
    }
    if path.is_file() {
        files.push(ArtifactFile {
            name: path
                .file_name()
                .ok_or("model file has no name")?
                .to_string_lossy()
                .into_owned(),
            sha256: hash_artifact_file(&path)?,
        });
    } else if path.is_dir() {
        collect(&path, &path, &mut files, 0)?;
    } else {
        return Err("model path is not a regular file or directory".into());
    }
    if files.is_empty() {
        return Err("model directory contains no files".into());
    }
    Ok(ArtifactRecord {
        path: relative,
        files,
        revision: None,
    })
}

pub fn verify(root: &Path, path: &Path, files: &[ArtifactFile]) -> Result<(), String> {
    verify_files(root, path, files, true)
}

fn verify_files(
    root: &Path,
    path: &Path,
    files: &[ArtifactFile],
    bounded_cache: bool,
) -> Result<(), String> {
    if files.is_empty() {
        return Err("artifact has no recorded files".into());
    }
    let base = paths::resolve_existing_under_root(root, path)?;
    let base_is_file = fs::symlink_metadata(&base)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_file();
    let mut seen = BTreeSet::new();
    for file in files {
        let rel = paths::relative_path(Path::new(&file.name))?;
        if !seen.insert(rel.clone()) {
            return Err(format!("duplicate artifact file: {}", file.name));
        }
        let expected = checked_sha(&file.sha256)?;
        let candidate = if base_is_file {
            if rel != Path::new(base.file_name().ok_or("missing file name")?) {
                return Err(format!(
                    "artifact file does not match model path: {}",
                    file.name
                ));
            }
            base.clone()
        } else {
            paths::existing(&base, &rel)?
        };
        let meta = fs::symlink_metadata(&candidate).map_err(|e| e.to_string())?;
        if paths::is_link(&meta) || !meta.file_type().is_file() {
            return Err(format!("artifact is not a regular file: {}", file.name));
        }
        let actual = if bounded_cache {
            hash_artifact_file(&candidate)?
        } else {
            hash_file(&candidate)?
        };
        if actual != expected {
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected}, found {actual}",
                file.name
            ));
        }
    }
    Ok(())
}

pub fn pull(
    root: &Path,
    repo: &str,
    revision: &str,
    files: &[ArtifactFile],
    disk_budget_bytes: u64,
) -> Result<ArtifactRecord, String> {
    pull_with(root, repo, revision, files, disk_budget_bytes, &hf::Curl)
}

fn pull_with(
    root: &Path,
    repo: &str,
    revision: &str,
    files: &[ArtifactFile],
    disk_budget_bytes: u64,
    fetch: &impl hf::Fetch,
) -> Result<ArtifactRecord, String> {
    if files.is_empty() {
        return Err("models pull requires at least one --file".into());
    }
    paths::repo(repo)?;
    if revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("revision must be a full 40-character commit SHA".into());
    }
    let metadata = fetch.metadata(repo, revision)?;
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let root = paths::root(root)?;
    let selected = hf::select(&metadata, files)?;
    hf::validate_shards(&selected)?;
    let total = selected.iter().try_fold(0_u64, |sum, file| {
        sum.checked_add(file.size)
            .ok_or("artifact size overflow".to_owned())
    })?;
    if total > disk_budget_bytes {
        return Err(format!(
            "selected artifacts need {total} bytes, above disk budget {disk_budget_bytes}"
        ));
    }
    let repo_path = Path::new(repo);
    let target_rel = repo_path.join(revision);
    let target = root.join(&target_rel);
    if fs::symlink_metadata(&target).is_ok() {
        paths::existing(&root, &target_rel)?;
        let record = selected_record(target_rel, revision, &selected);
        verify(&root, &target, &record.files)?;
        return Ok(record);
    }
    let stage_rel = Path::new(".inference-staging")
        .join(repo_path)
        .join(revision);
    let stage = paths::ensure_directory(&root, &stage_rel)?;
    validate_stage(&stage, &selected)?;
    let mut outstanding = 0_u64;
    for file in &selected {
        let relative = paths::relative_path(Path::new(&file.name))?;
        let parent = relative.parent().unwrap_or(Path::new(""));
        if !parent.as_os_str().is_empty() {
            paths::ensure_directory(&stage, parent)?;
        }
        let partial = stage.join(relative);
        let existing = match fs::symlink_metadata(&partial) {
            Ok(meta) if !paths::is_link(&meta) && meta.file_type().is_file() => meta.len(),
            Ok(_) => return Err(format!("staging path is not a regular file: {}", file.name)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => 0,
            Err(error) => return Err(error.to_string()),
        };
        if existing > file.size {
            return Err(format!("staged file exceeds pinned size: {}", file.name));
        }
        let reusable = if existing == file.size && existing > 0 {
            if hash_file(&partial)? == file.sha256 {
                existing
            } else {
                0
            }
        } else {
            existing
        };
        outstanding = outstanding
            .checked_add(file.size - reusable)
            .ok_or("artifact size overflow")?;
    }
    let free = inference_server::disk_free_bytes(&stage).map_err(|e| e.to_string())?;
    if outstanding > free {
        return Err(format!(
            "selected artifacts need {outstanding} more bytes, only {free} free"
        ));
    }
    for file in &selected {
        fetch.download(repo, revision, &stage, file)?;
    }
    let record = selected_record(target_rel.clone(), revision, &selected);
    verify_files(&stage, &stage, &record.files, false)?;
    paths::ensure_directory(&root, repo_path)?;
    fs::rename(&stage, &target).map_err(|e| format!("cannot publish verified artifacts: {e}"))?;
    Ok(record)
}

fn validate_stage(stage: &Path, selected: &[hf::SelectedFile]) -> Result<(), String> {
    let allowed: BTreeSet<_> = selected.iter().map(|file| file.name.as_str()).collect();
    fn scan(base: &Path, dir: &Path, allowed: &BTreeSet<&str>, depth: usize) -> Result<(), String> {
        if depth > 16 {
            return Err("staging directory exceeds maximum depth".into());
        }
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
            if paths::is_link(&metadata) {
                return Err(format!("symbolic link in staging: {}", path.display()));
            }
            if metadata.is_dir() {
                let name = path
                    .strip_prefix(base)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .replace('\\', "/");
                let prefix = format!("{name}/");
                if !allowed.iter().any(|file| file.starts_with(prefix.as_str())) {
                    return Err(format!("unselected directory in staging: {name}"));
                }
                let canonical = fs::canonicalize(&path).map_err(|e| e.to_string())?;
                if !canonical.starts_with(base) {
                    return Err(format!("staging directory escapes root: {name}"));
                }
                scan(base, &path, allowed, depth + 1)?;
            } else if metadata.is_file() {
                let name = path
                    .strip_prefix(base)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .replace('\\', "/");
                if !allowed.contains(name.as_str()) {
                    return Err(format!("unselected file in staging: {name}"));
                }
            } else {
                return Err(format!("non-file entry in staging: {}", path.display()));
            }
        }
        Ok(())
    }
    scan(stage, stage, &allowed, 0)
}

fn selected_record(path: PathBuf, revision: &str, selected: &[hf::SelectedFile]) -> ArtifactRecord {
    ArtifactRecord {
        path,
        files: selected
            .iter()
            .map(|file| ArtifactFile {
                name: file.name.clone(),
                sha256: file.sha256.clone(),
            })
            .collect(),
        revision: Some(revision.to_owned()),
    }
}

fn collect(
    base: &Path,
    dir: &Path,
    files: &mut Vec<ArtifactFile>,
    depth: usize,
) -> Result<(), String> {
    if depth > 16 {
        return Err("model directory exceeds maximum depth".into());
    }
    if files.len() >= 512 {
        return Err("model directory exceeds 512 files".into());
    }
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if paths::is_link(&metadata) {
            return Err(format!(
                "model contains a symbolic link: {}",
                path.display()
            ));
        }
        if metadata.is_dir() {
            collect(base, &path, files, depth + 1)?;
        } else if metadata.is_file() {
            if files.len() >= 512 {
                return Err("model directory exceeds 512 files".into());
            }
            let name = path
                .strip_prefix(base)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            paths::relative_path(Path::new(&name))?;
            files.push(ArtifactFile {
                name,
                sha256: hash_artifact_file(&path)?,
            });
        } else {
            return Err(format!(
                "model contains a non-file entry: {}",
                path.display()
            ));
        }
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(())
}

fn checked_sha(value: &str) -> Result<String, String> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("SHA-256 must contain exactly 64 hexadecimal characters".into());
    }
    Ok(value.to_ascii_lowercase())
}

fn hash_file(path: &Path) -> Result<String, String> {
    sha256_file_hex(path).map_err(|e| e.to_string())
}

fn hash_artifact_file(path: &Path) -> Result<String, String> {
    sha256_large_file_hex(path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
