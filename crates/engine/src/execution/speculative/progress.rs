//! Draft alignment, verified output and statistics outlive a single step.
use super::{native::StepStats, verify::take_matching_pending};
use std::collections::VecDeque;

#[derive(Default)]
pub(crate) struct Progress {
    position: usize,
    synced: bool,
    pending: VecDeque<(u32, u32)>,
    pub steps: u64,
    pub total: StepStats,
}

impl Progress {
    #[cfg(any(feature = "cuda", test))]
    pub fn cursor(&self) -> (usize, bool) {
        (self.position, self.synced)
    }
    #[cfg(any(feature = "cuda", test))]
    pub fn resume(&mut self, position: usize, synced: bool) {
        self.position = position;
        self.synced = synced;
        self.pending.clear();
    }
    pub fn advance(&mut self, position: usize) {
        self.synced = true;
        self.position = position;
    }
    pub fn synced_at(&self) -> Option<usize> {
        self.synced.then_some(self.position)
    }
    pub fn ready(&self, position: usize) -> bool {
        position == 0 || self.synced_at() == Some(position - 1)
    }
    /// At the start of a prompt the first token supplies the initial hidden row.
    pub fn tile_offset(&self, start: usize, count: usize) -> Option<usize> {
        let offset = usize::from(start == 0);
        (self.ready(start) && offset < count).then_some(offset)
    }
    pub fn take(&mut self, input: &[u32]) -> Option<u32> {
        take_matching_pending(&mut self.pending, input)
    }
    pub fn queue(&mut self, verified: Vec<(u32, u32)>) {
        self.pending.extend(verified);
    }
    pub fn record(&mut self, stats: StepStats) {
        self.steps += 1;
        self.total.proposed += stats.proposed;
        self.total.accepted += stats.accepted;
        self.total.draft_ns += stats.draft_ns;
        self.total.trunk_ns += stats.trunk_ns;
        self.total.lm_ns += stats.lm_ns;
        self.total.rollback_ns += stats.rollback_ns;
        self.total.sync_ns += stats.sync_ns;
    }
}

/// A lookup draft needs the previous hidden row for its input. When the
/// native head has already consumed that input, start at verifier row zero.
pub(crate) fn sync_rows(
    tokens: &[u32],
    include_input: bool,
) -> impl Iterator<Item = (u32, Option<usize>)> + '_ {
    tokens
        .iter()
        .copied()
        .enumerate()
        .map(move |(i, id)| (id, i.checked_sub(usize::from(include_input))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_aligned_tiles_can_continue_after_restore() {
        let mut p = Progress::default();
        assert_eq!(p.tile_offset(0, 1), None);
        assert_eq!(p.tile_offset(0, 2), Some(1));
        assert_eq!(p.tile_offset(1, 2), None);
        p.advance(11);
        p.queue(vec![(2, 3)]);
        assert_eq!(p.tile_offset(12, 2), Some(0));
        p.resume(11, false);
        assert_eq!(p.cursor(), (11, false));
        assert_eq!(p.take(&[2]), None);
        assert!(!p.ready(12));
        p.resume(11, true);
        assert!(p.ready(12));
        assert!(!p.ready(11));
    }
    #[test]
    fn row_alignment_depends_on_input_consumption() {
        assert_eq!(
            sync_rows(&[1, 2, 3], true).collect::<Vec<_>>(),
            [(1, None), (2, Some(0)), (3, Some(1))]
        );
        assert_eq!(
            sync_rows(&[2, 3], false).collect::<Vec<_>>(),
            [(2, Some(0)), (3, Some(1))]
        );
    }
}
