//! Capacity choices shared by session workspaces.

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
