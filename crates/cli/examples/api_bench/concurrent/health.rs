use std::error::Error;

use inference_wire::json;

use crate::client;

pub(super) fn snapshot(port: u16) -> Result<(), Box<dyn Error>> {
    let response = client::connect(port, "GET", "/health", None, false)?;
    if response.status != 200 {
        return Err(format!("final health HTTP {}: {}", response.status, response.body).into());
    }
    let value = json::parse(&response.body)?;
    let keys = [
        "context",
        "sessions",
        "session_limit",
        "active",
        "pending",
        "active_limit",
        "batch_limit",
        "pending_limit",
        "peak_active",
        "decode_batch_steps",
        "max_batch_used",
        "workspace_reserved_bytes",
        "workspace_limit_bytes",
        "device_owned_bytes",
        "device_peak_bytes",
    ];
    let mut fields = Vec::new();
    for key in keys {
        if let Ok(number) = value.field(key).and_then(|value| value.number()) {
            fields.push(format!("{key}={number}"));
        }
    }
    eprintln!("final_health {}", fields.join(" "));
    Ok(())
}
