//! Startup and binding checks that need no external model artifact.

#[allow(dead_code)] // The shared fixture also serves other core and CLI tests.
#[path = "../../core/tests/support/mod.rs"]
mod support;

use std::{net::Ipv4Addr, process::Command};

use inference_cli::server::{Server, ServerConfig, bind};
use inference_core::{GenerationOptions, Model};
use support::{Encoding, FileFixture, chat};

#[test]
fn api_binding_uses_ipv4_loopback() {
    let listener = bind(0).unwrap();
    let address = listener.local_addr().unwrap();
    assert_eq!(address.ip(), Ipv4Addr::LOCALHOST);
    assert_ne!(address.port(), 0);
}

#[test]
fn unverified_chat_template_cannot_start_library_or_cli_service() {
    let fixture = FileFixture::write(&chat::checkpoint(Encoding::F32, None).bytes());
    let model = Model::load(fixture.path()).unwrap();
    assert!(!model.supports_chat());
    let config = ServerConfig {
        model_id: "synthetic".into(),
        context: 128,
        generation: GenerationOptions {
            max_new_tokens: 1,
            ..Default::default()
        },
    };
    assert!(
        Server::new(&model, config)
            .err()
            .unwrap()
            .to_string()
            .contains("verified text chat profile")
    );

    let output = Command::new(env!("CARGO_BIN_EXE_inference"))
        .arg("serve")
        .arg(fixture.path())
        .args(["--context", "128", "--max-new-tokens", "1", "--port", "0"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("verified text chat profile"));
}
