//! Global paged attention with no additional recurrent checkpoint.
use super::{cuda_pool::SharedPagedPool, weights::Network, workspace::CudaWorkspace};
use crate::{
    Result,
    cuda::{
        Cuda,
        attention::paged::PagedKvArena,
        kv_disk::{PageLayout, Paged},
    },
    runtime::kv::{KvPrecision, disk_prefix::DiskPrefixState},
};
use std::sync::Mutex;
impl Network<Cuda> {
    pub(crate) fn disk_state<'a>(
        &'a self,
        work: &'a mut CudaWorkspace,
    ) -> impl DiskPrefixState + 'a {
        Paged(work)
    }
}
impl PageLayout for &mut CudaWorkspace {
    const TAG: u32 = 5;
    type Pool = SharedPagedPool;
    fn context(&self) -> usize {
        self.context
    }
    fn storage(&self) -> (&Mutex<Self::Pool>, &[u32]) {
        (&self.pool, &self.blocks)
    }
    fn arenas(pool: &Self::Pool) -> (&[PagedKvArena], KvPrecision) {
        (&pool.arenas, pool.precision)
    }
    fn can_probe(&self) -> bool {
        self.blocks.is_empty()
    }
    fn prepare(&mut self, pos: usize) -> Result<()> {
        self.ensure_blocks(pos)
    }
    fn invalidate(&mut self) {
        self.blocks.clear();
        self.sealed_blocks = 0;
    }
}
