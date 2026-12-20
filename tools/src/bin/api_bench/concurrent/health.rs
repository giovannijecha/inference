use std::error::Error;

use inference_engine::json;

pub(super) fn snapshot(server: &inference_tools::service::Service) -> Result<(), Box<dyn Error>> {
    let response = server.admin(&["status", "--json"])?;
    let value = json::parse(&response)?;
    let keys = [
        "context",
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
