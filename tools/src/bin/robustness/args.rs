use std::{env, path::PathBuf};

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone)]
pub struct Args {
    pub config: PathBuf,
    pub executable: PathBuf,
    pub endpoint: String,
    pub token_file: PathBuf,
    pub cache_dir: PathBuf,
    pub out: PathBuf,
    pub blocks: Vec<u8>,
    pub resume: bool,
}

impl Args {
    pub fn parse() -> Result<Self> {
        Self::from_iter(env::args().skip(1))
    }

    fn from_iter(items: impl Iterator<Item = String>) -> Result<Self> {
        let mut config = None;
        let mut executable = None;
        let mut endpoint = None;
        let mut token_file = None;
        let mut cache_dir = None;
        let mut out = None;
        let mut block = None;
        let mut session = None;
        let mut resume = false;
        let mut iter = items;
        while let Some(flag) = iter.next() {
            let value = match flag.as_str() {
                "--resume" => {
                    resume = true;
                    continue;
                }
                "--help" | "-h" => return Err(usage()),
                "--config" | "--executable" | "--endpoint" | "--token-file" | "--cache-dir"
                | "--out" | "--block" | "--session" => iter.next().ok_or_else(usage)?,
                _ => return Err(format!("unknown argument {flag:?}\n{}", usage())),
            };
            match flag.as_str() {
                "--config" => set(&mut config, PathBuf::from(value), &flag)?,
                "--executable" => set(&mut executable, PathBuf::from(value), &flag)?,
                "--endpoint" => set(&mut endpoint, value, &flag)?,
                "--token-file" => set(&mut token_file, PathBuf::from(value), &flag)?,
                "--cache-dir" => set(&mut cache_dir, PathBuf::from(value), &flag)?,
                "--out" => set(&mut out, PathBuf::from(value), &flag)?,
                "--block" => set(
                    &mut block,
                    value
                        .parse::<u8>()
                        .map_err(|_| "invalid block".to_owned())?,
                    &flag,
                )?,
                "--session" => set(
                    &mut session,
                    value
                        .parse::<u8>()
                        .map_err(|_| "invalid session".to_owned())?,
                    &flag,
                )?,
                _ => unreachable!(),
            }
        }
        if block.is_some() && session.is_some() {
            return Err("choose --block or --session".into());
        }
        let blocks = match (block, session) {
            (Some(n @ 1..=12), None) => vec![n],
            (None, Some(1)) => (1..=6).collect(),
            (None, Some(2)) => (7..=12).collect(),
            (None, None) => (1..=12).collect(),
            _ => return Err("block must be 1..12 and session must be 1 or 2".into()),
        };
        let endpoint = endpoint.ok_or_else(usage)?;
        if !endpoint.starts_with("http://") || endpoint.contains(['?', '#', '@']) {
            return Err("endpoint must be an HTTP origin URL".into());
        }
        Ok(Self {
            config: config.ok_or_else(usage)?,
            executable: executable.ok_or_else(usage)?,
            endpoint,
            token_file: token_file.ok_or_else(usage)?,
            cache_dir: cache_dir.ok_or_else(usage)?,
            out: out.ok_or_else(usage)?,
            blocks,
            resume,
        })
    }
}

fn set<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<()> {
    if slot.replace(value).is_some() {
        Err(format!("duplicate {flag}"))
    } else {
        Ok(())
    }
}

fn usage() -> String {
    "usage: robustness --config FILE --executable FILE --endpoint http://127.0.0.1:PORT \
     --token-file FILE --cache-dir DIR --out DIR [--session 1|2 | --block 1..12] [--resume]"
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_and_single_block_selection() {
        let base = [
            "--config",
            "c",
            "--executable",
            "e",
            "--endpoint",
            "http://127.0.0.1:8080",
            "--token-file",
            "t",
            "--cache-dir",
            "cache",
            "--out",
            "o",
        ];
        let args = Args::from_iter(
            base.into_iter()
                .chain(["--session", "2"])
                .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(args.blocks, (7..=12).collect::<Vec<_>>());
        let args =
            Args::from_iter(base.into_iter().chain(["--block", "3"]).map(str::to_owned)).unwrap();
        assert_eq!(args.blocks, [3]);
    }
}
