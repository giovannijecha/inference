//! Bound all persistent namespaces, including entries left by removed models.
use super::{ApiError, Result, Server, cache_path, storage};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

fn hex(name: &str, len: usize) -> bool {
    name.len() == len && name.bytes().all(|c| c.is_ascii_hexdigit())
}

fn directory(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() && !meta.is_symlink() => Ok(true),
        Ok(_) => Err(ApiError::bad("expected a real cache directory")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(storage(e)),
    }
}

fn files(dir: &Path) -> Result<Vec<(SystemTime, PathBuf, u64)>> {
    let mut entries = Vec::new();
    if !directory(dir)? {
        return Ok(entries);
    }
    for entry in fs::read_dir(dir).map_err(storage)? {
        let f = entry.map_err(storage)?;
        if !f
            .file_name()
            .to_str()
            .and_then(|n| n.strip_suffix(".infcache"))
            .is_some_and(|s| hex(s, 32))
        {
            continue;
        }
        let m = fs::symlink_metadata(f.path()).map_err(storage)?;
        if m.is_file() && !m.is_symlink() {
            entries.push((m.modified().map_err(storage)?, f.path(), m.len()));
        }
    }
    Ok(entries)
}

fn trim(dir: &Path, bytes: u64) -> Result<()> {
    let mut entries = files(dir)?;
    let mut size: u64 = entries.iter().map(|e| e.2).sum();
    entries.sort_unstable();
    for (_, file, len) in entries {
        if size <= bytes {
            break;
        }
        fs::remove_file(file).map_err(storage)?;
        size -= len;
    }
    Ok(())
}

impl Server {
    fn namespaces(&self, id: Option<&str>) -> Result<(BTreeSet<PathBuf>, usize)> {
        let store = self
            .admin
            .as_ref()
            .ok_or_else(|| ApiError::unsupported("no settings store"))?;
        let root = store.cache_root();
        let mut dirs = BTreeSet::new();
        let exists = directory(root)?;
        if let Some(id) = id {
            dirs.insert(cache_path(root, id));
        } else {
            dirs.extend(self.registry.ids().map(|name| cache_path(root, name)));
            if exists {
                for entry in fs::read_dir(root).map_err(storage)? {
                    let e = entry.map_err(storage)?;
                    if e.file_name()
                        .to_str()
                        .and_then(|n| n.strip_prefix("model-"))
                        .is_some_and(|s| hex(s, 64))
                        && !dirs.contains(&e.path())
                        && !files(&e.path())?.is_empty()
                    {
                        dirs.insert(e.path());
                    }
                }
            }
        }
        Ok((dirs, store.cache_limit_mib()))
    }

    pub(crate) fn rebalance_cache(&mut self) -> Result<()> {
        let (mut dirs, mib) = self.namespaces(None)?;
        let share = (mib as u64).saturating_mul(1 << 20) / (dirs.len().max(1) as u64);
        self.registry.set_cache_share(share)?;
        let root = self.admin.as_ref().unwrap().cache_root();
        for name in self.registry.ids() {
            if self.registry.loaded(name).is_some() {
                dirs.remove(&cache_path(root, name));
            }
        }
        for dir in dirs {
            trim(&dir, share)?;
        }
        Ok(())
    }

    pub(super) fn require_idle(&self, id: Option<&str>) -> Result<()> {
        if let Some(id) = id {
            return self.registry.check_change(id, false);
        }
        for id in self.registry.ids() {
            self.registry.check_change(id, false)?;
        }
        Ok(())
    }
    pub(super) fn unload_idle(&mut self, id: Option<&str>) -> Result<()> {
        let ids = self
            .registry
            .ids()
            .filter(|name| id.is_none_or(|n| n == *name))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        for name in ids {
            self.registry.unload(&name)?;
        }
        Ok(())
    }
    pub(super) fn clear_cache(&mut self, id: Option<&str>) -> Result<String> {
        self.require_idle(id)?;
        let (dirs, _) = self.namespaces(id)?;
        self.unload_idle(id)?;
        for dir in dirs {
            trim(&dir, 0)?;
        }
        self.rebalance_cache()?;
        self.cache_status(id)
    }
    pub(super) fn cache_status(&self, id: Option<&str>) -> Result<String> {
        let (dirs, mib) = self.namespaces(id)?;
        let mut count = 0;
        let mut bytes = 0u64;
        for dir in dirs {
            let entries = files(&dir)?;
            count += entries.len();
            bytes += entries.iter().map(|e| e.2).sum::<u64>();
        }
        Ok(format!(
            r#"{{"entries":{count},"bytes":{bytes},"limit_mib":{mib}}}"#
        ))
    }
}
