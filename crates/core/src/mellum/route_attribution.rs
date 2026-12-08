//! Test-only captures at causal layer boundaries for router attribution.

use super::routing::RoutedOps;
use crate::Result;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Point {
    LayerInput,
    Attended,
    AttentionBranch,
    PostAttention,
    RouterInput,
    RouterScores,
    LayerOutput,
}

impl Point {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::LayerInput => "layer_input",
            Self::Attended => "attended",
            Self::AttentionBranch => "attention_branch",
            Self::PostAttention => "post_attention",
            Self::RouterInput => "router_input",
            Self::RouterScores => "router_scores",
            Self::LayerOutput => "layer_output",
        }
    }
}

pub(super) struct Row {
    pub(super) position: usize,
    pub(super) layer: usize,
    pub(super) point: Point,
    pub(super) values: Vec<f32>,
}

struct State {
    positions: Vec<usize>,
    rows: Vec<Row>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static ACTIVE: AtomicBool = AtomicBool::new(false);

pub(super) fn begin(positions: &[usize]) {
    let mut state = STATE.lock().expect("attribution lock");
    assert!(state.is_none());
    let mut positions = positions.to_vec();
    positions.sort_unstable();
    positions.dedup();
    *state = Some(State {
        positions,
        rows: Vec::new(),
    });
    ACTIVE.store(true, Ordering::Release);
}

pub(super) fn finish() -> Vec<Row> {
    ACTIVE.store(false, Ordering::Release);
    let mut state = STATE.lock().expect("attribution lock");
    let mut rows = state.take().expect("active attribution").rows;
    rows.sort_by_key(|row| (row.position, row.layer, row.point));
    rows
}

pub(super) fn capture<D: RoutedOps>(
    device: &D,
    buffer: &D::Buffer,
    layer: usize,
    position: usize,
    count: usize,
    width: usize,
    point: Point,
) -> Result<()> {
    if !ACTIVE.load(Ordering::Acquire) {
        return Ok(());
    }
    let selected = {
        let state = STATE.lock().expect("attribution lock");
        state.as_ref().is_some_and(|state| {
            state
                .positions
                .iter()
                .any(|&selected| (position..position + count).contains(&selected))
        })
    };
    if !selected {
        return Ok(());
    }
    let values = device.diagnostic_router_scores(buffer, count * width)?;
    let mut state = STATE.lock().expect("attribution lock");
    let state = state.as_mut().expect("active attribution");
    for (row, values) in values.chunks_exact(width).enumerate() {
        if state.positions.binary_search(&(position + row)).is_ok() {
            state.rows.push(Row {
                position: position + row,
                layer,
                point,
                values: values.to_vec(),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
mod tests;
