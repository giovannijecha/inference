/// Optional placement tuning parameters passed when loading a model.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoadOptions {
    pub context: Option<usize>,
    pub kv_precision: Option<crate::KvPrecision>,
    pub vram_budget_bytes: Option<usize>,
    /// Total device ceiling for a resident, including allocations made before planning.
    pub resident_vram_bytes: Option<usize>,
    pub host_cache_bytes: Option<usize>,
    pub mtp_depth: Option<usize>,
    pub disk_cache_dir: Option<std::path::PathBuf>,
    pub disk_cache_mib: Option<usize>,
    pub speculation: Option<crate::SpeculationMode>,
    pub max_batch: Option<usize>,
}

impl LoadOptions {
    /// Apply service ceilings without turning all available RAM into pinned cache.
    pub fn with_service_limits(mut self, host: usize, device: usize) -> Self {
        use super::planner::{SAFE_HOST_CACHE_RESERVE_BYTES, host_available_memory_bytes};
        let safe = host_available_memory_bytes()
            .unwrap_or(host)
            .saturating_sub(SAFE_HOST_CACHE_RESERVE_BYTES);
        self.host_cache_bytes = Some(host.min(safe));
        self.resident_vram_bytes = Some(device);
        self
    }
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn remaining_device_budget(&self, allocated: usize) -> Option<usize> {
        let available = self
            .resident_vram_bytes
            .map(|cap| cap.saturating_sub(allocated));
        match (self.vram_budget_bytes, available) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}
