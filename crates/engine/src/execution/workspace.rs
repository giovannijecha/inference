//! Capacity choices shared by session workspaces.

/// Bytes reserved for workspaces, excluding immutable loaded model weights.
/// Device allocations and host-side state have separate accounting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorkspaceMemory {
    pub host: usize,
    pub device: usize,
}

impl WorkspaceMemory {
    pub fn total(self) -> usize {
        self.host.saturating_add(self.device)
    }

    pub fn plus(self, other: Self) -> Self {
        Self {
            host: self.host.saturating_add(other.host),
            device: self.device.saturating_add(other.device),
        }
    }

    pub fn checked_sub(self, other: Self) -> Option<Self> {
        Some(Self {
            host: self.host.checked_sub(other.host)?,
            device: self.device.checked_sub(other.device)?,
        })
    }
}

/// Keep graph-capable tiles fixed so lazy allocations cannot change reduction order.
pub(crate) fn stable_tile_capacity(
    context: usize,
    base: usize,
    graph_capable: bool,
    graph_threshold: usize,
    graph_tile: usize,
    min_tile: usize,
    eager_cap: usize,
) -> usize {
    if graph_capable && base >= graph_threshold {
        graph_tile.min(context).max(min_tile)
    } else {
        base.clamp(min_tile, eager_cap).min(context)
    }
}
