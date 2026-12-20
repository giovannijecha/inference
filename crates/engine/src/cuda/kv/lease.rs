//! The block map owns each reference until reset or session destruction.
//! A layout selects the physical pool (global or ring) once at construction.
use super::{Arc, BlockId, Mutex, PagedKvPool, Result};

pub(crate) struct PageLease<P> {
    owner: Arc<Mutex<P>>,
    pages: fn(&mut P) -> &mut PagedKvPool,
    ids: Vec<BlockId>,
}

impl<P> PageLease<P> {
    pub fn new(
        owner: &Arc<Mutex<P>>,
        ids: Vec<BlockId>,
        pages: fn(&mut P) -> &mut PagedKvPool,
    ) -> Self {
        Self {
            owner: Arc::clone(owner),
            pages,
            ids,
        }
    }
    pub fn grow(&mut self, end: usize) -> Result<bool> {
        super::grow(&self.owner, &mut self.ids, end, self.pages)
    }
    pub fn bind(&mut self, matched: Vec<BlockId>) {
        assert!(self.ids.is_empty(), "prefix requires an empty block map");
        self.ids = matched;
    }
    pub fn clear(&mut self) {
        if !self.ids.is_empty()
            && let Ok(mut pool) = self.owner.lock()
        {
            (self.pages)(&mut pool).release_blocks(&self.ids);
            self.ids.clear();
        }
    }
    pub fn as_slice(&self) -> &[BlockId] {
        &self.ids
    }
}

impl<P> std::ops::Deref for PageLease<P> {
    type Target = [BlockId];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}
impl<P> std::ops::DerefMut for PageLease<P> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.ids
    }
}
impl<P> Drop for PageLease<P> {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn growth_failure_preserves_existing_lease_and_drop_releases_it() {
        let pool = Arc::new(Mutex::new(PagedKvPool::new(2, 0)));
        let mut lane = PageLease::new(&pool, Vec::new(), |p| p);
        assert!(lane.grow(1).unwrap());
        assert!(lane.grow(3 * super::super::BLOCK_TOKENS).is_err());
        assert_eq!(lane.len(), 1);
        assert_eq!(pool.lock().unwrap().active_blocks(), 1);
        lane.clear();
        assert_eq!(pool.lock().unwrap().active_blocks(), 0);
        lane.grow(1).unwrap();
        drop(lane);
        assert_eq!(pool.lock().unwrap().active_blocks(), 0);
    }
}
