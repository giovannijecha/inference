//! OS-generated administrator secrets and private configuration files.

use std::{fs, io, path::Path};

pub(crate) fn init(path: &Path) -> io::Result<()> {
    if path.exists() || fs::symlink_metadata(path).is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "settings already exist",
        ));
    }
    let parent = crate::settings_path::parent_dir(path);
    if !parent.exists() {
        private_dir(parent)?;
    }
    private_dir(&parent.join("private"))?;
    let token_path = parent.join("private/admin.token");
    let inference_path = parent.join("private/inference.token");
    let mut secret = [0u8; 32];
    random(&mut secret)?;
    let mut token = String::with_capacity(65);
    for byte in secret {
        use std::fmt::Write;
        write!(token, "{byte:02x}").unwrap();
    }
    create_private(&token_path, format!("{token}\n").as_bytes())?;
    let admin_token = token.clone();
    loop {
        random(&mut secret)?;
        token.clear();
        for byte in secret {
            use std::fmt::Write;
            write!(token, "{byte:02x}").unwrap();
        }
        if token != admin_token {
            break;
        }
    }
    if let Err(error) = create_private(&inference_path, format!("{token}\n").as_bytes()) {
        let _ = fs::remove_file(&token_path);
        return Err(error);
    }
    let content = "{\n  \"version\": 1,\n  \"listen\": \"127.0.0.1:8080\",\n  \"admin_token_file\": \"private/admin.token\",\n  \"inference_token_file\": \"private/inference.token\",\n  \"model_root\": \"weights\",\n  \"device\": \"cpu\",\n  \"profile\": \"balanced\",\n  \"models\": []\n}\n";
    if let Err(error) = create_private(path, content.as_bytes()) {
        let _ = fs::remove_file(&token_path);
        let _ = fs::remove_file(&inference_path);
        return Err(error);
    }
    Ok(())
}

pub(crate) fn read_token(path: &Path) -> io::Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(invalid("token must be a regular file"));
    }
    check_private(path, &metadata)?;
    if metadata.len() > 65 {
        return Err(invalid("token file is too large"));
    }
    let token = fs::read_to_string(path)?;
    let token = token.trim();
    if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("token must contain a 32-byte hexadecimal secret"));
    }
    Ok(token.to_owned())
}

#[cfg(unix)]
fn private_dir(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if !path.exists() {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(path)?;
    }
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir() || metadata.permissions().mode() & 0o077 != 0 {
        return Err(invalid("configuration directory must be owner-only"));
    }
    Ok(())
}

#[cfg(windows)]
fn private_dir(path: &Path) -> io::Result<()> {
    crate::windows_security::private_dir(path)
}

#[cfg(unix)]
pub(crate) fn create_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(windows)]
pub(crate) fn create_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    crate::windows_security::create_private(path, bytes)
}

#[cfg(unix)]
fn check_private(_path: &Path, metadata: &fs::Metadata) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let uid = unsafe { getuid() };
    if metadata.uid() != uid || metadata.mode() & 0o077 != 0 {
        return Err(invalid(
            "token must be owned and readable only by the current user",
        ));
    }
    Ok(())
}

#[cfg(unix)]
unsafe extern "C" {
    fn getuid() -> u32;
}

#[cfg(windows)]
fn check_private(path: &Path, _metadata: &fs::Metadata) -> io::Result<()> {
    crate::windows_security::check_private(path)
}

#[cfg(unix)]
fn random(bytes: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    fs::File::open("/dev/urandom")?.read_exact(bytes)
}

#[cfg(windows)]
fn random(bytes: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            algorithm: *mut core::ffi::c_void,
            buffer: *mut u8,
            len: u32,
            flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 2;
    // SAFETY: the OS writes exactly the length of the live slice.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            bytes.as_mut_ptr(),
            bytes.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status < 0 {
        Err(io::Error::other(format!(
            "BCryptGenRandom failed: {status:#x}"
        )))
    } else {
        Ok(())
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_generated_tokens_are_private_and_distinct() {
        let dir = std::env::temp_dir().join(format!("inference-token-test-{}", std::process::id()));
        let path = dir.join("inference.jsonc");
        init(&path).unwrap();
        let admin = read_token(&dir.join("private/admin.token")).unwrap();
        let inference = read_token(&dir.join("private/inference.token")).unwrap();
        assert_ne!(admin, inference);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
