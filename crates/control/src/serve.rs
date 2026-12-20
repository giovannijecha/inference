//! Settings-driven server wiring.

use std::{
    io::{self, Write},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use inference_engine::{LoadOptions, Model};
use inference_server::{self as server, Access, ModelRegistry, ModelSpec, RegistryConfig, Server};

use crate::{admin::ControlAdmin, artifacts, credentials, settings::Settings};

pub(crate) fn run(settings: Settings, stdout: &mut impl Write) -> io::Result<()> {
    let parent = crate::settings_path::parent_dir(&settings.path);
    let machine = server::machine_limits(settings.device, parent)?;
    let host_mib = settings
        .max_host_mib
        .unwrap_or(machine.host_mib)
        .min(machine.host_mib);
    let vram_mib = settings
        .max_vram_mib
        .unwrap_or(machine.vram_mib)
        .min(machine.vram_mib);
    let disk_mib = settings
        .disk_mib
        .unwrap_or(machine.disk_mib)
        .min(machine.disk_mib);
    let cache_limit_mib = settings
        .cache_limit_mib
        .unwrap_or(machine.cache_mib)
        .min(disk_mib);
    let cache_root = settings
        .cache_path
        .clone()
        .unwrap_or_else(|| parent.join("data/prefix"));
    let cache_limit = Arc::new(AtomicUsize::new(cache_limit_mib));
    let mut scheduling = settings.scheduling;
    if !settings.specified_limits.contains("max_active") {
        scheduling.max_active = machine.max_active;
    }
    if !settings.specified_limits.contains("max_pending") {
        scheduling.max_pending = machine.max_pending;
    }
    if !settings.specified_limits.contains("max_batch") {
        scheduling.max_batch = machine.max_batch;
    }
    if !settings.specified_limits.contains("workspace_mib") {
        scheduling.workspace_mib = machine.workspace_mib;
    }
    scheduling.max_active = scheduling.max_active.min(machine.max_active);
    scheduling.max_batch = scheduling
        .max_batch
        .min(machine.max_batch)
        .min(scheduling.max_active);
    scheduling.max_pending = scheduling.max_pending.min(machine.max_pending);
    scheduling.workspace_mib = scheduling.workspace_mib.min(machine.workspace_mib);
    let device = settings.device;
    let cpu_config = settings.cpu_config.clone();
    let loader_cache_root = cache_root.clone();
    let loader_cache_limit = Arc::clone(&cache_limit);
    let loader = move |spec: &ModelSpec| {
        let load = LoadOptions {
            context: spec.context,
            disk_cache_dir: Some(server::cache_path(&loader_cache_root, &spec.id)),
            disk_cache_mib: Some(loader_cache_limit.load(Ordering::Acquire)),
            max_batch: Some(scheduling.max_active.max(scheduling.max_batch)),
            ..LoadOptions::default()
        }
        .with_service_limits(
            host_mib.saturating_mul(1 << 20),
            vram_mib.saturating_mul(1 << 20),
        );
        if let Some(config) = &cpu_config {
            Model::load_cpu_configured(&spec.path, config.clone(), load)
        } else {
            Model::load_on_configured(&spec.path, device, load)
        }
    };
    let registry_config = RegistryConfig {
        max_vram_bytes: Some(vram_mib.saturating_mul(1 << 20)),
        max_host_bytes: Some(host_mib.saturating_mul(1 << 20)),
        default_context: None,
        generation: settings.generation,
        ..RegistryConfig::default()
    };
    let mut registry = ModelRegistry::with_specs(registry_config, loader);
    for model in &settings.models {
        registry
            .register(ModelSpec {
                id: model.id.clone(),
                path: artifacts::checkpoint(&settings.model_root, &model.path, &model.files)?,
                context: model.context,
            })
            .map_err(|error| io::Error::other(error.json()))?;
        registry
            .set_generation(&model.id, model.generation)
            .map_err(|error| io::Error::other(error.json()))?;
    }
    let access = Access {
        admin_token: credentials::read_token(&settings.admin_token_file)?,
        inference_token: settings
            .inference_token_file
            .as_ref()
            .map(|p| credentials::read_token(p))
            .transpose()?,
        allow_lan: settings.allow_lan,
        allow_remote_admin: settings.allow_remote_admin,
    };
    let addr = settings.listen;
    let admin = ControlAdmin::new(settings, cache_root, cache_limit, disk_mib)?;
    let mut service = Server::managed(registry, scheduling, access, Box::new(admin))
        .map_err(|error| io::Error::other(error.json()))?;
    let listener = std::net::TcpListener::bind(addr)?;
    writeln!(
        stdout,
        "Inference ready at http://{}",
        listener.local_addr()?
    )?;
    stdout.flush()?;
    service.run(&listener)
}
