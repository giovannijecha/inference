//! Transactional catalog persistence behind authenticated server actions.

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use inference_engine::json::{self, Value};
use inference_server::{Admin, ModelSpec};

use crate::{
    artifacts::{self, ArtifactFile},
    persist,
    settings::{ModelEntry, Settings},
};

pub(crate) struct ControlAdmin {
    settings: Settings,
    cache_root: PathBuf,
    cache_limit: Arc<AtomicUsize>,
    disk_budget_mib: usize,
    staged: Option<Staged>,
    baseline: String,
}

struct Staged {
    text: String,
    settings: Settings,
    original: String,
}

impl ControlAdmin {
    pub(crate) fn new(
        settings: Settings,
        cache_root: PathBuf,
        cache_limit: Arc<AtomicUsize>,
        disk_budget_mib: usize,
    ) -> io::Result<Self> {
        let baseline = settings.source.clone();
        Ok(Self {
            settings,
            cache_root,
            cache_limit,
            disk_budget_mib,
            staged: None,
            baseline,
        })
    }

    fn stage(&mut self, text: String, original: String) -> io::Result<()> {
        let settings = Settings::parse(&self.settings.path, &text)?;
        self.staged = Some(Staged {
            text,
            settings,
            original,
        });
        Ok(())
    }

    fn raw(&self) -> io::Result<String> {
        if !fs::symlink_metadata(&self.settings.path)?
            .file_type()
            .is_file()
        {
            return Err(invalid("settings must be a regular file"));
        }
        let raw = fs::read_to_string(&self.settings.path)?;
        if raw != self.baseline {
            return Err(invalid(
                "settings changed outside the service; restart before admin edits",
            ));
        }
        Ok(raw)
    }
}

impl Admin for ControlAdmin {
    fn prepare(&mut self, action: &str, body: &str) -> io::Result<(Option<ModelSpec>, String)> {
        self.staged = None;
        let value = json::parse_with_limits(body, 8, 4096)?;
        let obj = value
            .as_object()
            .ok_or_else(|| invalid("admin body must be an object"))?;
        match action {
            "models/add" => {
                fields(obj, &["model", "path", "context"])?;
                let id = string(obj, "model")?;
                let relative = Path::new(string(obj, "path")?);
                let record =
                    artifacts::add(&self.settings.model_root, relative).map_err(invalid)?;
                let path = self.settings.model_root.join(&record.path);
                let checkpoint =
                    artifacts::checkpoint(&self.settings.model_root, &path, &record.files)?;
                let context = context(obj)?;
                let mut models = self.settings.models.clone();
                if models.iter().any(|m| m.id == id) {
                    return Err(invalid("model ID already exists"));
                }
                models.push(ModelEntry {
                    id: id.into(),
                    path: path.clone(),
                    context,
                    repo: None,
                    revision: None,
                    files: record.files.clone(),
                    generation: self.settings.generation,
                });
                let raw = self.raw()?;
                let config_dir = crate::settings_path::parent_dir(&self.settings.path);
                self.stage(persist::stage_models(&raw, config_dir, &models)?, raw)?;
                Ok((
                    Some(ModelSpec {
                        id: id.into(),
                        path: checkpoint,
                        context,
                    }),
                    record_json(&record),
                ))
            }
            "models/pull" => {
                fields(obj, &["model", "repo", "revision", "files", "context"])?;
                let id = string(obj, "model")?;
                let repo = string(obj, "repo")?;
                let revision = string(obj, "revision")?;
                if self.settings.models.iter().any(|m| m.id == id) {
                    return Err(invalid("model ID already exists"));
                }
                let files = files(obj)?;
                let budget = (self.disk_budget_mib as u64).saturating_mul(1024 * 1024);
                let record =
                    artifacts::pull(&self.settings.model_root, repo, revision, &files, budget)
                        .map_err(invalid)?;
                let path = self.settings.model_root.join(&record.path);
                let checkpoint =
                    artifacts::checkpoint(&self.settings.model_root, &path, &record.files)?;
                let context = context(obj)?;
                let mut models = self.settings.models.clone();
                models.push(ModelEntry {
                    id: id.into(),
                    path: path.clone(),
                    context,
                    repo: Some(repo.into()),
                    revision: record.revision.clone(),
                    files: record.files.clone(),
                    generation: self.settings.generation,
                });
                let raw = self.raw()?;
                let config_dir = crate::settings_path::parent_dir(&self.settings.path);
                self.stage(persist::stage_models(&raw, config_dir, &models)?, raw)?;
                Ok((
                    Some(ModelSpec {
                        id: id.into(),
                        path: checkpoint,
                        context,
                    }),
                    record_json(&record),
                ))
            }
            "models/remove" => {
                fields(obj, &["model"])?;
                let id = string(obj, "model")?;
                let mut models = self.settings.models.clone();
                let before = models.len();
                models.retain(|m| m.id != id);
                if models.len() == before {
                    return Err(invalid("unknown model ID"));
                }
                let raw = self.raw()?;
                let config_dir = crate::settings_path::parent_dir(&self.settings.path);
                self.stage(persist::stage_models(&raw, config_dir, &models)?, raw)?;
                Ok((
                    None,
                    format!("{{\"model\":{},\"status\":\"removed\"}}", json::quote(id)),
                ))
            }
            "models/verify" => {
                fields(obj, &["model"])?;
                let id = string(obj, "model")?;
                let entry = self
                    .settings
                    .models
                    .iter()
                    .find(|m| m.id == id)
                    .ok_or_else(|| invalid("unknown model ID"))?;
                artifacts::verify(&self.settings.model_root, &entry.path, &entry.files)
                    .map_err(invalid)?;
                Ok((
                    None,
                    format!("{{\"model\":{},\"status\":\"verified\"}}", json::quote(id)),
                ))
            }
            "cache/limit" => {
                fields(obj, &["limit_mib"])?;
                let limit = obj
                    .get("limit_mib")
                    .and_then(Value::as_usize)
                    .ok_or_else(|| invalid("limit_mib must be a nonnegative integer"))?;
                if limit > self.disk_budget_mib {
                    return Err(invalid("cache limit exceeds disk budget"));
                }
                let raw = self.raw()?;
                self.stage(persist::stage_cache_limit(&raw, limit)?, raw)?;
                Ok((None, format!("{{\"limit_mib\":{limit}}}")))
            }
            _ => Err(invalid("unsupported catalog action")),
        }
    }

    fn commit(&mut self) -> io::Result<()> {
        let staged = self
            .staged
            .take()
            .ok_or_else(|| invalid("no staged settings edit"))?;
        if !fs::symlink_metadata(&self.settings.path)?
            .file_type()
            .is_file()
        {
            return Err(invalid("settings must be a regular file"));
        }
        if fs::read_to_string(&self.settings.path)? != staged.original {
            return Err(invalid(
                "settings changed before commit; restart before admin edits",
            ));
        }
        persist::commit(&self.settings.path, &staged.text)?;
        self.cache_limit.store(
            staged
                .settings
                .cache_limit_mib
                .unwrap_or(self.cache_limit_mib()),
            Ordering::Release,
        );
        self.settings = staged.settings;
        self.baseline = staged.text;
        Ok(())
    }

    fn cache_root(&self) -> &Path {
        &self.cache_root
    }
    fn cache_limit_mib(&self) -> usize {
        self.cache_limit.load(Ordering::Acquire)
    }
}

fn fields(obj: &std::collections::BTreeMap<String, Value<'_>>, allowed: &[&str]) -> io::Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(format!("unknown admin field: {key}")));
        }
    }
    Ok(())
}
fn string<'a>(
    obj: &'a std::collections::BTreeMap<String, Value<'_>>,
    name: &str,
) -> io::Result<&'a str> {
    obj.get(name)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(format!("missing or invalid {name}")))
}
fn context(obj: &std::collections::BTreeMap<String, Value<'_>>) -> io::Result<Option<usize>> {
    let value = obj
        .get("context")
        .map(|v| {
            v.as_usize()
                .filter(|n| *n > 0)
                .ok_or_else(|| invalid("context must be positive"))
        })
        .transpose()?;
    Ok(value)
}
fn files(obj: &std::collections::BTreeMap<String, Value<'_>>) -> io::Result<Vec<ArtifactFile>> {
    let entries = obj
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("files must be an array"))?;
    if entries.is_empty() || entries.len() > 512 {
        return Err(invalid("files count must be within 1..=512"));
    }
    entries
        .iter()
        .map(|v| {
            let f = v
                .as_object()
                .ok_or_else(|| invalid("file must be an object"))?;
            fields(f, &["name", "sha256"])?;
            let sha256 = f
                .get("sha256")
                .map(|v| v.as_str().ok_or_else(|| invalid("sha256 must be a string")))
                .transpose()?
                .unwrap_or("");
            if !sha256.is_empty()
                && (sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err(invalid("sha256 must be 64 hexadecimal characters"));
            }
            Ok(ArtifactFile {
                name: string(f, "name")?.into(),
                sha256: sha256.into(),
            })
        })
        .collect()
}
fn record_json(record: &artifacts::ArtifactRecord) -> String {
    let files = record
        .files
        .iter()
        .map(|f| {
            format!(
                "{{\"name\":{},\"sha256\":{}}}",
                json::quote(&f.name),
                json::quote(&f.sha256)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"path\":{},\"revision\":{},\"files\":[{files}]}}",
        json::quote(&record.path.to_string_lossy()),
        record
            .revision
            .as_ref()
            .map(|s| json::quote(s))
            .unwrap_or_else(|| "null".into())
    )
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_edit_blocks_staged_commit() {
        let dir =
            std::env::temp_dir().join(format!("inference-admin-stale-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inference.jsonc");
        let original = "{\"version\":1,\"cache\":{\"limit_mib\":5}}";
        fs::write(&path, original).unwrap();
        let settings = Settings::load(&path).unwrap();
        let mut admin = ControlAdmin::new(
            settings,
            dir.join("cache"),
            Arc::new(AtomicUsize::new(5)),
            20,
        )
        .unwrap();
        admin.prepare("cache/limit", "{\"limit_mib\":7}").unwrap();
        let external = "{\"version\":1,\"cache\":{\"limit_mib\":6}}";
        fs::write(&path, external).unwrap();
        assert!(admin.commit().is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), external);
        fs::remove_dir_all(dir).unwrap();
    }
}
