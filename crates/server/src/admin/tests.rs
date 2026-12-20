use super::*;
#[test]
fn namespaced_paths_cannot_escape() {
    let root = Path::new("root");
    let path = cache_path(root, "../../a");
    assert_eq!(path.parent(), Some(root));
    assert_ne!(path, cache_path(root, "a"));
}

struct Store(PathBuf);
impl Admin for Store {
    fn prepare(&mut self, action: &str, _: &str) -> io::Result<(Option<ModelSpec>, String)> {
        assert_eq!(action, "models/add");
        Ok((
            Some(ModelSpec {
                id: "a".into(),
                path: self.0.join("weights"),
                context: None,
            }),
            "{}".into(),
        ))
    }
    fn commit(&mut self) -> io::Result<()> {
        Err(io::Error::other("write failed"))
    }
    fn cache_root(&self) -> &Path {
        &self.0
    }
    fn cache_limit_mib(&self) -> usize {
        1
    }
}

#[test]
fn management_rolls_back_registration_and_preserves_unrelated_files() {
    let root = std::env::temp_dir().join(format!(
        "inference-admin-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir(&root).unwrap();
    let dir = cache_path(&root, "a");
    std::fs::create_dir(&dir).unwrap();
    let weights = root.join("weights");
    std::fs::write(&weights, b"local").unwrap();
    let registry = crate::ModelRegistry::new(Default::default(), |_| unreachable!());
    let access = crate::Access {
        admin_token: "a".repeat(64),
        inference_token: None,
        allow_lan: false,
        allow_remote_admin: false,
    };
    let mut server = Server::managed(
        registry,
        Default::default(),
        access,
        Box::new(Store(root.clone())),
    )
    .unwrap();
    let e = server
        .dispatch_admin("models/add", r#"{"model":"a"}"#)
        .unwrap_err();
    assert_eq!(e.message, "write failed");
    assert!(!server.registry.has_model("a"));
    let entry = dir.join(format!("{}.infcache", "a".repeat(32)));
    std::fs::write(&entry, b"test").unwrap();
    let other = dir.join("mine.infcache");
    std::fs::write(&other, b"mine").unwrap();
    assert_eq!(
        json::parse(&server.dispatch_admin("cache/status", "{}").unwrap())
            .unwrap()
            .get("entries")
            .unwrap()
            .as_usize(),
        Some(1)
    );
    assert!(server.dispatch_admin("cache/clear", "{}").is_err());
    assert!(entry.exists());
    server
        .dispatch_admin("cache/clear", r#"{"all":true}"#)
        .unwrap();
    assert!(!entry.exists());
    assert_eq!(std::fs::read(&other).unwrap(), b"mine");
    std::fs::remove_file(other).unwrap();
    std::fs::remove_file(weights).unwrap();
    std::fs::remove_dir(dir).unwrap();
    std::fs::remove_dir(root).unwrap();
}
