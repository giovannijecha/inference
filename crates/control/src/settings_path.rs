//! Platform-default configuration location and shared config path anchoring.

use std::{
    io,
    path::{Component, Path, PathBuf},
};

pub(crate) fn default_path() -> io::Result<PathBuf> {
    #[cfg(windows)]
    {
        let base =
            std::env::var_os("APPDATA").ok_or_else(|| io::Error::other("APPDATA is not set"))?;
        Ok(PathBuf::from(base).join("Inference/inference.jsonc"))
    }
    #[cfg(not(windows))]
    {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config")))
            .ok_or_else(|| io::Error::other("HOME and XDG_CONFIG_HOME are not set"))?;
        Ok(base.join("inference/inference.jsonc"))
    }
}

/// Anchor a CLI-selected settings path once against the caller's working
/// directory without requiring the file to exist or following symlinks.
pub(crate) fn resolve(raw: &Path) -> io::Result<PathBuf> {
    let bytes = raw.as_os_str().as_encoded_bytes();
    if bytes.is_empty() {
        return Err(invalid("settings path must not be empty"));
    }
    if ends_with_sep_or_dot(bytes)
        || !matches!(raw.components().next_back(), Some(Component::Normal(_)))
    {
        return Err(invalid("settings path must name a file"));
    }
    let resolved = std::path::absolute(raw)?;
    if resolved.file_name().is_none() {
        return Err(invalid("settings path must name a file"));
    }
    Ok(resolved)
}

/// Return the non-empty parent directory of a settings path (falling back to `.`
/// for bare basenames where `Path::parent` yields `Some("")`).
pub(crate) fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Format a resolved model path for persistence in settings so paths inside
/// `config_dir` remain anchored relative to the settings file across restarts.
pub(crate) fn persist_path<'a>(config_dir: &Path, path: &'a Path) -> &'a Path {
    if let Ok(rel) = path.strip_prefix(config_dir) {
        if rel.as_os_str().is_empty() {
            Path::new(".")
        } else {
            rel
        }
    } else {
        path
    }
}

fn ends_with_sep_or_dot(bytes: &[u8]) -> bool {
    if bytes.ends_with(b"/") || bytes == b"." || bytes.ends_with(b"/.") {
        return true;
    }
    #[cfg(windows)]
    if bytes.ends_with(b"\\") || bytes.ends_with(b"\\.") {
        return true;
    }
    false
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_rejects_empty_and_directory_like_paths() {
        for bad in ["", ".", "..", "sub/", "sub/.", "sub/.."] {
            let err = resolve(Path::new(bad)).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "bad={bad:?}");
        }
        #[cfg(windows)]
        for bad in ["sub\\", "sub\\."] {
            let err = resolve(Path::new(bad)).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "bad={bad:?}");
        }
    }

    #[test]
    fn resolve_anchors_relative_paths_without_requiring_existence() {
        let cwd = std::env::current_dir().unwrap();
        let bare = resolve(Path::new("nonexistent-inference.jsonc")).unwrap();
        assert_eq!(bare, cwd.join("nonexistent-inference.jsonc"));
        let nested = resolve(Path::new("sub dir/nonexistent.jsonc")).unwrap();
        assert_eq!(nested, cwd.join("sub dir/nonexistent.jsonc"));
        let dotted = resolve(Path::new("./nonexistent.jsonc")).unwrap();
        assert_eq!(dotted, cwd.join("nonexistent.jsonc"));
        #[cfg(windows)]
        {
            let root_rel = resolve(Path::new("\\nonexistent-sub\\inference.jsonc")).unwrap();
            assert!(root_rel.is_absolute());
            assert!(root_rel.ends_with("nonexistent-sub\\inference.jsonc"));
            let unc = resolve(Path::new("\\\\server\\share\\dir\\inference.jsonc")).unwrap();
            assert_eq!(unc, Path::new("\\\\server\\share\\dir\\inference.jsonc"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolve_does_not_follow_leaf_symlink() {
        let dir = std::env::temp_dir().join(format!("inference-cfglink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("real.jsonc");
        let link = dir.join("link.jsonc");
        std::fs::write(&target, b"{}").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let resolved = resolve(&link).unwrap();
        assert_eq!(resolved, link);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parent_dir_handles_bare_basename_and_nested_paths() {
        assert_eq!(parent_dir(Path::new("inference.jsonc")), Path::new("."));
        assert_eq!(
            parent_dir(Path::new("sub/inference.jsonc")),
            Path::new("sub")
        );
        assert_eq!(
            parent_dir(Path::new("/a/b/inference.jsonc")),
            Path::new("/a/b")
        );
    }

    #[test]
    fn persist_path_keeps_config_relative_and_external_absolute_paths() {
        let cfg_dir = Path::new("/work/sub café");
        assert_eq!(
            persist_path(cfg_dir, Path::new("/work/sub café/weights dir/m.gguf")),
            Path::new("weights dir/m.gguf")
        );
        assert_eq!(
            persist_path(cfg_dir, Path::new("/work/sub café/weights dir")),
            Path::new("weights dir")
        );
        assert_eq!(persist_path(cfg_dir, cfg_dir), Path::new("."));
        assert_eq!(
            persist_path(cfg_dir, Path::new("/external/weights/m.gguf")),
            Path::new("/external/weights/m.gguf")
        );
    }
}
