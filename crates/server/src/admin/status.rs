//! Report request-level speed and counters without retaining any prompt text.
use super::{Result, Server};
use crate::ModelView;
use inference_engine::{Generation, Sha256, json};
use std::{fmt::Write, time::Duration};

#[derive(Default)]
pub(crate) struct Usage {
    completed: u64,
    tokens: u64,
    last_rate: f64,
    last_hash: String,
}
impl ModelView<'_, '_> {
    pub(crate) fn record(&mut self, output: &Generation, elapsed: Duration) {
        let u = self
            .state
            .usage
            .entry(self.config.model_id.clone())
            .or_default();
        u.completed += 1;
        u.tokens += output.tokens.len() as u64;
        u.last_rate = output.tokens.len() as f64 / elapsed.as_secs_f64().max(1e-9);
        let mut digest = Sha256::default();
        for token in &output.tokens {
            digest.update(&token.to_le_bytes());
        }
        u.last_hash.clear();
        for b in digest.finalize() {
            write!(u.last_hash, "{b:02x}").unwrap();
        }
    }
}

impl Server {
    pub(crate) fn health(&self, selected: Option<&str>) -> Result<String> {
        let mut extra = String::new();
        write!(&mut extra,
                        ",\"active_limit\":{},\"batch_limit\":{},\"pending_limit\":{},\"workspace_reserved_bytes\":{},\"workspace_limit_bytes\":{},\"active\":{},\"pending\":{},\"peak_active\":{},\"decode_batch_steps\":{},\"max_batch_used\":{}",
                        self.scheduling.max_active, self.scheduling.max_batch,
                        self.scheduling.max_pending, self.state.budget.used(), self.state.budget.limit(),
                        self.state.stats.active, self.state.stats.pending, self.state.stats.peak_active,
                        self.state.stats.decode_batch_steps, self.state.stats.max_batch_used,
                    ).expect("write to String");

        let Some(id) = selected.or_else(|| self.registry.active_id()) else {
            return Ok(self.registry.health_json(&extra));
        };
        if let Some(u) = self.state.usage.get(id) {
            write!(&mut extra,r#","completed":{},"output_tokens":{},"tokens_per_second":{:.4},"last_ids_sha256":{}"#,u.completed,u.tokens,u.last_rate,json::quote(&u.last_hash)).unwrap();
        }
        let Some((model, context)) = self.registry.loaded(id) else {
            return Ok(self.registry.health_json(&extra));
        };
        let pfx = model.prefix_cache_stats();
        let disk = model.disk_cache_stats();
        write!(&mut extra,
            ",\"kv_blocks_used\":{},\"kv_blocks_total\":{},\"kv_utilization\":{:.4},\"prefix_cache_cached_tokens\":{},\"prefix_cache_hit_rate\":{:.4},\"prefix_cache_evictions\":{},\"disk_cache_entries\":{},\"disk_cache_bytes\":{},\"disk_cache_hits\":{},\"disk_cache_pending\":{},\"disk_cache_dropped\":{},\"disk_cache_errors\":{},\"speculation\":\"{}\",\"preemptions\":{}",
            pfx.active_blocks,
            pfx.total_blocks,
            pfx.kv_utilization(),
            pfx.cached_tokens_served,
            pfx.hit_rate(),
            pfx.evictions,
            disk.entries,
            disk.total_bytes,
            disk.hits,
            disk.pending_saves,
            disk.dropped_saves,
            disk.save_errors,
            model.speculation_mode().name(),
            self.state.stats.preemptions,
        ).unwrap();
        if let Some(memory) = model.device_memory()? {
            write!(
                &mut extra,
                ",\"device_owned_bytes\":{},\"device_peak_bytes\":{}",
                memory.allocated, memory.peak_allocated
            )
            .expect("write to String");
        }

        write!(
            &mut extra,
            ",\"model\":{},\"placement\":{},\"profile\":{},\"context\":{}",
            json::quote(id),
            json::quote(model.placement()),
            json::quote(model.profile().name()),
            context
        )
        .expect("write to string");

        write!(&mut extra, r#","disk_cache_saves":{}"#, disk.saves).unwrap();
        Ok(self.registry.health_json(&extra))
    }
    pub(crate) fn metrics(&self) -> String {
        let mut body = format!(
            "inference_active_requests {}\ninference_pending_requests {}\ninference_workspace_reserved_bytes {}\n",
            self.state.stats.active,
            self.state.stats.pending,
            self.state.budget.used()
        );
        for id in self.registry.ids() {
            let resident = self.registry.loaded(id);
            let label = format!("{{model={}}}", json::quote(id));
            writeln!(
                body,
                "inference_model_loaded{label} {}",
                u8::from(resident.is_some())
            )
            .unwrap();
            if let Some((model, _)) = resident {
                let disk = model.disk_cache_stats();
                writeln!(
                    body,
                    "inference_disk_cache_bytes{label} {}",
                    disk.total_bytes
                )
                .unwrap();
                writeln!(body, "inference_disk_cache_hits{label} {}", disk.hits).unwrap();
            }
            if let Some(u) = self.state.usage.get(id) {
                writeln!(body, "inference_completed_total{label} {}", u.completed).unwrap();
                writeln!(body, "inference_output_tokens_total{label} {}", u.tokens).unwrap();
                writeln!(
                    body,
                    "inference_last_tokens_per_second{label} {:.4}",
                    u.last_rate
                )
                .unwrap();
            }
        }
        body
    }
}
