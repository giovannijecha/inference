use crate::cpu::CpuKernel;

/// Explicit packed-Q8 CPU execution settings. `threads` includes the caller.
/// The default preserves the original one-thread path.
#[derive(Clone, Debug)]
pub struct CpuConfig {
    pub kernel: CpuKernel,
    pub threads: usize,
    /// One distinct logical CPU index per compute thread, caller first.
    pub affinity: Option<Vec<usize>>,
}

impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            kernel: CpuKernel::Scalar,
            threads: 1,
            affinity: None,
        }
    }
}
