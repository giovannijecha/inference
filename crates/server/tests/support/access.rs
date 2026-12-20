//! Synthetic credentials for local integration tests.
pub fn fixture() -> inference_server::Access {
    inference_server::Access {
        admin_token: "a".repeat(64),
        inference_token: None,
        allow_lan: false,
        allow_remote_admin: false,
    }
}
pub fn header(path: &str) -> String {
    if path.starts_with("/v1/models/") || path == "/health?detail=1" {
        format!("Authorization: Bearer {}\r\n", fixture().admin_token)
    } else {
        String::new()
    }
}
