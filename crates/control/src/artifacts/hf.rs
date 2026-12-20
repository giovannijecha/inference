use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

use inference_engine::json::{self, Value};

use super::{ArtifactFile, checked_sha, paths};

pub(super) struct SelectedFile {
    pub name: String,
    pub sha256: String,
    pub size: u64,
}

pub(super) struct RemoteFile {
    pub sha256: Option<String>,
    pub size: u64,
}

pub(super) struct Metadata {
    pub files: BTreeMap<String, RemoteFile>,
}

pub(super) trait Fetch {
    fn metadata(&self, repo: &str, revision: &str) -> Result<Metadata, String>;
    fn download(
        &self,
        repo: &str,
        revision: &str,
        stage: &Path,
        file: &SelectedFile,
    ) -> Result<(), String>;
}

pub(super) struct Curl;

impl Fetch for Curl {
    fn metadata(&self, repo: &str, revision: &str) -> Result<Metadata, String> {
        let url =
            format!("https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true");
        let output = curl()
            .args(["--max-filesize", "8388608", "--output", "-", &url])
            .output()
            .map_err(curl_error)?;
        if !output.status.success() {
            return Err(format!(
                "Hugging Face metadata request failed (curl exit {})",
                output.status
            ));
        }
        if output.stdout.len() > 8 * 1024 * 1024 {
            return Err("Hugging Face metadata exceeds 8 MiB".into());
        }
        let body = std::str::from_utf8(&output.stdout).map_err(|e| e.to_string())?;
        parse_metadata(body, revision)
    }

    fn download(
        &self,
        repo: &str,
        revision: &str,
        stage: &Path,
        file: &SelectedFile,
    ) -> Result<(), String> {
        let relative = paths::relative_path(Path::new(&file.name))?;
        let parent = relative.parent().unwrap_or(Path::new(""));
        let directory = if parent.as_os_str().is_empty() {
            stage.to_path_buf()
        } else {
            paths::ensure_directory(stage, parent)?
        };
        let destination = directory.join(relative.file_name().ok_or("file has no name")?);
        if let Ok(meta) = fs::symlink_metadata(&destination) {
            if !meta.file_type().is_file() {
                return Err(format!("unsafe staging file: {}", destination.display()));
            }
            if meta.len() == file.size && super::hash_file(&destination)? == file.sha256 {
                return Ok(());
            }
            if meta.len() == file.size {
                fs::remove_file(&destination).map_err(|e| e.to_string())?;
            }
        }
        let url = format!(
            "https://huggingface.co/{repo}/resolve/{revision}/{}",
            file.name
        );
        let status = curl()
            .args([
                "--continue-at",
                "-",
                "--max-filesize",
                &file.size.max(1).to_string(),
                "--output",
            ])
            .arg(&destination)
            .arg(&url)
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(curl_error)?;
        if !status.success() {
            return Err(format!(
                "download failed for {} (curl exit {status}); partial file kept for resume",
                file.name
            ));
        }
        let size = fs::metadata(&destination).map_err(|e| e.to_string())?.len();
        if size != file.size {
            return Err(format!(
                "download size mismatch for {}: expected {}, found {size}",
                file.name, file.size
            ));
        }
        let actual = super::hash_file(&destination)?;
        if actual != file.sha256 {
            fs::remove_file(&destination).map_err(|e| e.to_string())?;
            return Err(format!(
                "SHA-256 mismatch for {}; invalid staged bytes removed",
                file.name
            ));
        }
        Ok(())
    }
}

fn curl() -> Command {
    #[cfg(windows)]
    let executable = std::path::PathBuf::from(
        std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into()),
    )
    .join("System32")
    .join("curl.exe");
    #[cfg(not(windows))]
    let executable = "/usr/bin/curl";
    let mut command = Command::new(executable);
    command.args([
        "--disable",
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "5",
        "--connect-timeout",
        "15",
        "--globoff",
    ]);
    command
}

fn curl_error(error: std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        "models pull requires the OS-provided curl executable; curl was not found".into()
    } else {
        format!("cannot start curl: {error}")
    }
}

pub(super) fn parse_metadata(body: &str, revision: &str) -> Result<Metadata, String> {
    let value = json::parse_with_limits(body, 16, 200_000).map_err(|e| e.to_string())?;
    let sha = value
        .field("sha")
        .map_err(|e| e.to_string())?
        .as_str()
        .ok_or("Hugging Face metadata has no commit SHA")?;
    if sha != revision {
        return Err("Hugging Face metadata does not match pinned revision".into());
    }
    let siblings = value
        .field("siblings")
        .map_err(|e| e.to_string())?
        .as_array()
        .ok_or("Hugging Face metadata has no siblings array")?;
    let mut files = BTreeMap::new();
    for sibling in siblings {
        let name = sibling
            .field("rfilename")
            .map_err(|e| e.to_string())?
            .as_str()
            .ok_or("Hugging Face filename is not a string")?;
        // Only selected names become paths or URLs. A repository can
        // contain other filenames that are not valid on this platform.
        if name.contains('\\') || paths::relative_path(Path::new(name)).is_err() {
            continue;
        }
        let size = sibling
            .field("size")
            .map_err(|e| e.to_string())?
            .as_u64()
            .ok_or("Hugging Face file size is unavailable")?;
        let sha256 = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256").or_else(|| lfs.get("oid")))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if files
            .insert(name.to_owned(), RemoteFile { sha256, size })
            .is_some()
        {
            return Err(format!("duplicate Hugging Face file: {name}"));
        }
    }
    Ok(Metadata { files })
}

pub(super) fn select(
    metadata: &Metadata,
    files: &[ArtifactFile],
) -> Result<Vec<SelectedFile>, String> {
    let mut selected = Vec::new();
    let mut names = BTreeSet::new();
    for file in files {
        if file.name.contains('\\') {
            return Err("selected filename must use forward slashes".into());
        }
        paths::relative_path(Path::new(&file.name))?;
        if !names.insert(&file.name) {
            return Err(format!("duplicate selected file: {}", file.name));
        }
        let remote = metadata
            .files
            .get(&file.name)
            .ok_or_else(|| format!("file absent from pinned revision: {}", file.name))?;
        let sha256 = if file.sha256.is_empty() {
            let oid = remote.sha256.as_deref().ok_or_else(|| {
                format!(
                    "{} has no LFS SHA-256; provide --file NAME=SHA256",
                    file.name
                )
            })?;
            checked_sha(oid)?
        } else {
            checked_sha(&file.sha256)?
        };
        selected.push(SelectedFile {
            name: file.name.clone(),
            sha256,
            size: remote.size,
        });
    }
    Ok(selected)
}

pub(super) fn validate_shards(files: &[SelectedFile]) -> Result<(), String> {
    let names: BTreeSet<_> = files.iter().map(|f| f.name.as_str()).collect();
    for file in files {
        let Some((prefix, index, total, suffix)) = shard_parts(&file.name) else {
            continue;
        };
        if total > 512 || index == 0 || index > total {
            return Err(format!("invalid shard number: {}", file.name));
        }
        for number in 1..=total {
            let name = format!("{prefix}-{number:05}-of-{total:05}{suffix}");
            if !names.contains(name.as_str()) {
                return Err(format!("missing shard {name}; select every shard"));
            }
        }
    }
    Ok(())
}

pub(super) fn shard_parts(name: &str) -> Option<(&str, u32, u32, &str)> {
    let (stem, suffix) = if let Some(stem) = name.strip_suffix(".gguf") {
        (stem, ".gguf")
    } else if let Some(stem) = name.strip_suffix(".safetensors") {
        (stem, ".safetensors")
    } else {
        return None;
    };
    let (start, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = start.rsplit_once('-')?;
    if index.len() != 5 || total.len() != 5 {
        return None;
    }
    Some((prefix, index.parse().ok()?, total.parse().ok()?, suffix))
}

#[cfg(test)]
pub(super) fn fake_metadata(files: &[(&str, &str, u64)]) -> Metadata {
    Metadata {
        files: files
            .iter()
            .map(|(name, hash, size)| {
                (
                    (*name).to_owned(),
                    RemoteFile {
                        sha256: Some((*hash).to_owned()),
                        size: *size,
                    },
                )
            })
            .collect(),
    }
}
