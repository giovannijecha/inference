//! Generic looped-layer schedule shared by looped transformer architectures
//! (e.g., full-stack looped dense models and core-looped MoE models).

use crate::{Error, Result};

/// Describes a contiguous physical layer range `[start, end)` executed `count`
/// times, yielding `physical_layers + (end - start) * (count - 1)` logical
/// layers with independent KV/recurrent state per logical step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LoopSpec {
    physical_layers: usize,
    start: usize,
    end: usize,
    count: usize,
    logical_layers: usize,
}

/// One step in the unrolled logical execution order of a `LoopSpec`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LogicalStep {
    pub(crate) logical_layer: usize,
    pub(crate) physical_layer: usize,
    /// `Some(0..count)` while inside the looped core, `None` in prelude/epilogue.
    pub(crate) loop_pass: Option<usize>,
    /// True on the last physical layer of each loop pass.
    pub(crate) is_loop_end: bool,
    /// True on the final loop pass (`loop_pass == Some(count - 1)`).
    pub(crate) is_final_pass: bool,
}

impl LoopSpec {
    pub(crate) fn new(
        physical_layers: usize,
        start: usize,
        end: usize,
        count: usize,
    ) -> Result<Self> {
        if physical_layers == 0 {
            return Err(Error::invalid(
                "loop spec requires at least one physical layer",
            ));
        }
        if count == 0 || count > 16 {
            return Err(Error::invalid("loop count must be in 1..=16"));
        }
        if start >= end || end > physical_layers {
            return Err(Error::invalid("loop layer range is out of bounds"));
        }
        let body = end - start;
        let extra = body
            .checked_mul(count - 1)
            .ok_or_else(|| Error::invalid("logical layer count overflow"))?;
        let logical_layers = physical_layers
            .checked_add(extra)
            .ok_or_else(|| Error::invalid("logical layer count overflow"))?;
        Ok(Self {
            physical_layers,
            start,
            end,
            count,
            logical_layers,
        })
    }

    pub(crate) fn physical_layers(&self) -> usize {
        self.physical_layers
    }

    pub(crate) fn logical_layers(&self) -> usize {
        self.logical_layers
    }

    #[allow(dead_code)] // Used by core-looped architectures (Inkling) in Slice 3.
    pub(crate) fn start(&self) -> usize {
        self.start
    }

    #[allow(dead_code)] // Used by core-looped architectures (Inkling) in Slice 3.
    pub(crate) fn end(&self) -> usize {
        self.end
    }

    #[allow(dead_code)] // Used by core-looped architectures (Inkling) in Slice 3.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Iterates over every logical step in forward execution order.
    pub(crate) fn steps(&self) -> impl Iterator<Item = LogicalStep> + '_ {
        let prelude = (0..self.start).map(|phys| LogicalStep {
            logical_layer: phys,
            physical_layer: phys,
            loop_pass: None,
            is_loop_end: false,
            is_final_pass: false,
        });
        let body_len = self.end - self.start;
        let looped = (0..self.count).flat_map(move |pass| {
            let base = self.start + pass * body_len;
            let is_final_pass = pass + 1 == self.count;
            let end = self.end;
            (self.start..end).map(move |phys| LogicalStep {
                logical_layer: base + (phys - self.start),
                physical_layer: phys,
                loop_pass: Some(pass),
                is_loop_end: phys + 1 == end,
                is_final_pass,
            })
        });
        let epilogue_base = self.start + self.count * body_len;
        let epilogue = (self.end..self.physical_layers).map(move |phys| LogicalStep {
            logical_layer: epilogue_base + (phys - self.end),
            physical_layer: phys,
            loop_pass: None,
            is_loop_end: false,
            is_final_pass: false,
        });
        prelude.chain(looped).chain(epilogue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_stack_loop_schedule() {
        let spec = LoopSpec::new(22, 0, 22, 2).unwrap();
        assert_eq!(spec.logical_layers(), 44);
        let steps: Vec<_> = spec.steps().collect();
        assert_eq!(steps.len(), 44);
        assert_eq!(steps[0].logical_layer, 0);
        assert_eq!(steps[0].physical_layer, 0);
        assert_eq!(steps[0].loop_pass, Some(0));
        assert!(!steps[0].is_loop_end);
        assert_eq!(steps[21].physical_layer, 21);
        assert!(steps[21].is_loop_end);
        assert!(!steps[21].is_final_pass);
        assert_eq!(steps[22].logical_layer, 22);
        assert_eq!(steps[22].physical_layer, 0);
        assert_eq!(steps[22].loop_pass, Some(1));
        assert!(steps[43].is_loop_end);
        assert!(steps[43].is_final_pass);
    }

    #[test]
    fn core_loop_schedule_with_prelude_and_epilogue() {
        let spec = LoopSpec::new(24, 6, 18, 3).unwrap();
        assert_eq!(spec.logical_layers(), 48);
        let steps: Vec<_> = spec.steps().collect();
        assert_eq!(steps.len(), 48);
        for (i, s) in steps.iter().enumerate() {
            assert_eq!(s.logical_layer, i);
        }
        assert_eq!(steps[5].physical_layer, 5);
        assert_eq!(steps[5].loop_pass, None);
        assert_eq!(steps[6].physical_layer, 6);
        assert_eq!(steps[6].loop_pass, Some(0));
        assert_eq!(steps[18].physical_layer, 6);
        assert_eq!(steps[18].loop_pass, Some(1));
        assert_eq!(steps[30].physical_layer, 6);
        assert_eq!(steps[30].loop_pass, Some(2));
        assert!(steps[41].is_loop_end && steps[41].is_final_pass);
        assert_eq!(steps[42].physical_layer, 18);
        assert_eq!(steps[42].loop_pass, None);
        assert_eq!(steps[47].physical_layer, 23);
    }

    #[test]
    fn rejects_invalid_bounds() {
        assert!(LoopSpec::new(0, 0, 1, 1).is_err());
        assert!(LoopSpec::new(4, 0, 4, 0).is_err());
        assert!(LoopSpec::new(4, 2, 2, 2).is_err());
        assert!(LoopSpec::new(4, 3, 5, 2).is_err());
    }
}
