use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

pub(super) fn root(path: &Path) -> Result<PathBuf, String> {
    let root = fs::canonicalize(path).map_err(|e| format!("model root: {e}"))?;
    if !root.is_dir() {
        return Err("model root is not a directory".into());
    }
    Ok(root)
}

pub(super) fn repo(value: &str) -> Result<(), String> {
    let segments: Vec<_> = value.split('/').collect();
    if segments.len() != 2
        || segments
            .iter()
            .any(|part| !valid_component(part) || part.starts_with('.'))
    {
        return Err("repository must be owner/name with safe path components".into());
    }
    Ok(())
}

pub(super) fn relative_path(path: &Path) -> Result<PathBuf, String> {
    let mut result = PathBuf::new();
    for component in path.components() {
        let Component::Normal(name) = component else {
            return Err("artifact path must be relative without traversal".into());
        };
        let name = name.to_str().ok_or("artifact path is not UTF-8")?;
        if !valid_component(name) {
            return Err(format!("unsafe artifact path component: {name}"));
        }
        result.push(name);
    }
    if result.as_os_str().is_empty() {
        return Err("artifact path is empty".into());
    }
    Ok(result)
}

fn valid_component(value: &str) -> bool {
    if value.is_empty() || value == "." || value == ".." || value.ends_with('.') {
        return false;
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return false;
    }
    let stem = value.split('.').next().unwrap_or("").to_ascii_uppercase();
    !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !(stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.as_bytes()[3].is_ascii_digit())
}

pub(super) fn is_link(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum EntryLocation {
    Root,
    Child(PathBuf),
}

pub(super) fn classify_under_root(root: &Path, entry: &Path) -> Result<EntryLocation, String> {
    if root.as_os_str().is_empty() {
        return Err("model root is empty".into());
    }
    if entry.as_os_str().is_empty() {
        return Err("artifact path is empty".into());
    }
    let stripped = entry
        .strip_prefix(root)
        .map_err(|_| "model path escapes model root".to_owned())?;
    if stripped.as_os_str().is_empty() {
        return Ok(EntryLocation::Root);
    }
    Ok(EntryLocation::Child(relative_path(stripped)?))
}

pub(super) fn resolve_existing_under_root(
    root_dir: &Path,
    entry: &Path,
) -> Result<PathBuf, String> {
    let canon_root = root(root_dir)?;
    let location = match classify_under_root(root_dir, entry) {
        Ok(loc) => loc,
        Err(_) => classify_under_root(&canon_root, entry)?,
    };
    match location {
        EntryLocation::Root => Ok(canon_root),
        EntryLocation::Child(rel) => existing(&canon_root, &rel),
    }
}

pub(super) fn existing(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    let rel = relative_path(relative)?;
    let mut current = root.to_path_buf();
    for part in rel.components() {
        current.push(part);
        let meta = fs::symlink_metadata(&current).map_err(|e| e.to_string())?;
        if is_link(&meta) {
            return Err(format!(
                "symbolic link in model path: {}",
                current.display()
            ));
        }
        let canonical = fs::canonicalize(&current).map_err(|e| e.to_string())?;
        if !canonical.starts_with(root) {
            return Err(format!("model path escapes root: {}", current.display()));
        }
    }
    Ok(current)
}

pub(super) fn ensure_directory(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    let rel = relative_path(relative)?;
    let mut current = root.to_path_buf();
    for part in rel.components() {
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(meta) if is_link(&meta) || !meta.is_dir() => {
                return Err(format!("unsafe model directory: {}", current.display()));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&current).map_err(|e| e.to_string())?;
            }
            Err(error) => return Err(error.to_string()),
        }
        let canonical = fs::canonicalize(&current).map_err(|e| e.to_string())?;
        if !canonical.starts_with(root) {
            return Err(format!(
                "model directory escapes root: {}",
                current.display()
            ));
        }
    }
    Ok(current)
}
