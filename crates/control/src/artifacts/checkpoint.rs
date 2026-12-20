//! Resolve one load target while retaining the whole verified artifact manifest.
use super::{ArtifactFile, paths};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub fn checkpoint(root: &Path, path: &Path, files: &[ArtifactFile]) -> io::Result<PathBuf> {
    if matches!(fs::symlink_metadata(path), Err(ref e) if e.kind() == io::ErrorKind::NotFound) {
        return Ok(path.to_owned());
    }
    let base = paths::resolve_existing_under_root(root, path).map_err(io::Error::other)?;
    if !base.is_dir() {
        return Ok(base);
    }
    let mut candidates = files.iter().filter(|f| f.name.ends_with(".gguf"));
    let Some(first) = candidates.next() else {
        return Ok(base);
    };
    let mut names = vec![first.name.as_str()];
    names.extend(candidates.map(|f| f.name.as_str()));
    names.sort_unstable();
    if names.len() > 1 {
        let prefix = names[0]
            .strip_suffix(&format!("-00001-of-{:05}.gguf", names.len()))
            .ok_or_else(|| io::Error::other("expected exactly one GGUF model or shard set"))?;
        for (i, name) in names.iter().enumerate() {
            if *name != format!("{prefix}-{:05}-of-{:05}.gguf", i + 1, names.len()) {
                return Err(io::Error::other("incomplete or mixed GGUF shard set"));
            }
        }
    }
    paths::existing(&base, Path::new(names[0])).map_err(io::Error::other)
}
