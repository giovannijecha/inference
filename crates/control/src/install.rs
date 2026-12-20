//! Write a per-user systemd unit; activation remains an explicit user step.

#[cfg(target_os = "linux")]
use std::fs;
use std::{
    io::{self, Write},
    path::Path,
};

pub(crate) fn user(config: &Path, out: &mut impl Write) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let config = config.canonicalize()?;
        let executable = std::env::current_exe()?.canonicalize()?;
        let home = std::env::var_os("HOME").ok_or_else(|| io::Error::other("HOME is not set"))?;
        let unit_dir = std::env::var_os("XDG_CONFIG_HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(home).join(".config"))
            .join("systemd/user");
        fs::create_dir_all(&unit_dir)?;
        let unit = unit_dir.join("inference.service");
        let content = format!(
            "[Unit]\nDescription=Inference native model service\n\n[Service]\nType=simple\nExecStart={} --config {} serve\nRestart=on-failure\n\n[Install]\nWantedBy=default.target\n",
            quote(&executable)?,
            quote(&config)?
        );
        fs::write(&unit, content)?;
        writeln!(
            out,
            "Installed {}\nRun: systemctl --user daemon-reload && systemctl --user enable --now inference.service",
            unit.display()
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (config, out);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "install --user is supported on Linux; run inference serve manually on Windows",
        ))
    }
}

#[cfg(target_os = "linux")]
fn quote(path: &Path) -> io::Result<String> {
    let text = path
        .to_str()
        .ok_or_else(|| io::Error::other("systemd paths must be UTF-8"))?;
    if text.contains(['\n', '\r', '\0']) {
        return Err(io::Error::other("invalid systemd path"));
    }
    Ok(format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('%', "%%")
    ))
}
