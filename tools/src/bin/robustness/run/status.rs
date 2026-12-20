//! Administration status polling and drain checks.

use crate::robustness::{args::Result, http::Client, plan};
use inference_engine::json::{self, Value};
use std::{
    thread,
    time::{Duration, Instant},
};

pub(super) fn status(client: &Client, model: &str) -> Result<String> {
    client.expect_json(
        "POST",
        "/admin/v1/status",
        &format!(r#"{{"model":{}}}"#, json::quote(model)),
    )
}

pub(super) fn cache_status(client: &Client) -> Result<String> {
    let data = client.expect_json("POST", "/admin/v1/cache/status", "{}")?;
    if metric(&data, "bytes")? > metric(&data, "limit_mib")?.saturating_mul(1024 * 1024) {
        return Err("SSD cache exceeds configured limit".into());
    }
    Ok(data)
}

pub(super) fn metric(data: &str, key: &str) -> Result<u64> {
    let doc = json::parse(data).map_err(|e| e.to_string())?;
    doc.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing {key} in status"))
}

fn optional_metric(data: &str, key: &str) -> Result<Option<u64>> {
    let doc = json::parse(data).map_err(|e| e.to_string())?;
    Ok(doc.get(key).and_then(Value::as_u64))
}

pub(super) fn string_field(data: &str, key: &str) -> Result<String> {
    let doc = json::parse(data).map_err(|e| e.to_string())?;
    doc.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("missing {key} in status"))
}

pub(super) fn wait_save(client: &Client, model: &str, before: u64) -> Result<String> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let data = status(client, model)?;
        if metric(&data, "disk_cache_saves")? > before && metric(&data, "disk_cache_pending")? == 0
        {
            return Ok(data);
        }
        if Instant::now() >= deadline {
            return Err(format!("model {model} did not save its probe prefix"));
        }
        thread::sleep(Duration::from_millis(50));
    }
}

pub(super) fn drain(client: &Client) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let mut empty = true;
        for model in plan::MODELS {
            let data = status(client, model)?;
            empty &= metric(&data, "active")? == 0
                && metric(&data, "pending")? == 0
                && optional_metric(&data, "disk_cache_pending")?.unwrap_or(0) == 0;
        }
        if empty {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err("service did not drain".into());
        }
        thread::sleep(Duration::from_millis(50));
    }
}
