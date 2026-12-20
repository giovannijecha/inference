//! Catalog changes keep active handles and generation defaults intact.
use super::{ApiError, ModelRegistry, Result, validate_model_id};

impl ModelRegistry {
    pub(crate) fn ids(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
    pub(crate) fn check_change(&self, id: &str, adding: bool) -> Result<()> {
        validate_model_id(id)?;
        match (self.entries.get(id), adding) {
            (Some(_), true) => Err(ApiError::new(
                409,
                "duplicate_model",
                "model ID already registered",
            )),
            (None, false) => Err(ApiError::new(
                404,
                "model_not_found",
                "unknown registered model",
            )),
            (Some(e), false) if e.busy() => Err(ApiError::new(
                409,
                "model_busy",
                "model has active requests",
            )),
            _ => Ok(()),
        }
    }
    pub(crate) fn forget(&mut self, id: &str) {
        self.entries.remove(id);
        if self.active_model.as_deref() == Some(id) {
            self.active_model = None;
        }
    }

    pub(crate) fn set_cache_share(&mut self, bytes: u64) -> Result<()> {
        self.cache_share = Some(bytes);
        for entry in self.entries.values() {
            if let Some(loaded) = &entry.loaded {
                loaded.model.set_disk_cache_limit(bytes)?;
            }
        }
        Ok(())
    }
}
