use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::consume_allocation;
use crate::cuda::device::accounting::{AllocationAccounting, Credit};

struct MockAlloc {
    _owner: Arc<()>,
    acc: Arc<AllocationAccounting>,
    bytes: usize,
    consumed: bool,
    frees: Arc<AtomicUsize>,
}

impl Drop for MockAlloc {
    fn drop(&mut self) {
        if !self.consumed {
            self.frees.fetch_add(1, Ordering::Relaxed);
            self.acc.account_free(self.bytes);
        }
    }
}

#[test]
fn consume_allocation_frees_once_drops_owner_and_is_conservative_on_failed_free() {
    // Success path: free called once, Drop disarmed, owner Arc dropped, credit returned.
    let acc = AllocationAccounting::new();
    acc.configure_limits(Some(512), None).unwrap();
    acc.reserve(256).unwrap().commit();
    let owner = Arc::new(());
    let weak = Arc::downgrade(&owner);
    let frees = Arc::new(AtomicUsize::new(0));
    let mut alloc = MockAlloc {
        _owner: owner,
        acc: Arc::clone(&acc),
        bytes: 256,
        consumed: false,
        frees: Arc::clone(&frees),
    };
    let credit: Credit = consume_allocation(
        &mut alloc,
        |a| a.consumed = true,
        |a| {
            a.frees.fetch_add(1, Ordering::Relaxed);
            true
        },
        |a| a.acc.reclaim_to_credit(a.bytes),
    )
    .expect("successful free converts to credit");
    drop(alloc);
    assert_eq!(frees.load(Ordering::Relaxed), 1);
    assert!(weak.upgrade().is_none(), "owner Arc must drop immediately");
    assert_eq!(
        (acc.snapshot().allocated, acc.snapshot().reserved),
        (0, 256)
    );
    drop(credit);
    assert_eq!((acc.snapshot().allocated, acc.snapshot().reserved), (0, 0));

    // Failed-free / context-entry failure: free attempted once, Drop does NOT retry,
    // no credit minted, bytes stay conservatively charged in allocated, owner still drops.
    acc.reserve(256).unwrap().commit();
    let owner2 = Arc::new(());
    let weak2 = Arc::downgrade(&owner2);
    let frees2 = Arc::new(AtomicUsize::new(0));
    let mut alloc2 = MockAlloc {
        _owner: owner2,
        acc: Arc::clone(&acc),
        bytes: 256,
        consumed: false,
        frees: Arc::clone(&frees2),
    };
    let none = consume_allocation(
        &mut alloc2,
        |a| a.consumed = true,
        |a| {
            a.frees.fetch_add(1, Ordering::Relaxed);
            false
        },
        |a| a.acc.reclaim_to_credit(a.bytes),
    );
    drop(alloc2);
    assert!(none.is_none());
    assert_eq!(frees2.load(Ordering::Relaxed), 1);
    assert!(
        weak2.upgrade().is_none(),
        "owner Arc must drop on failed free"
    );
    assert_eq!(
        (acc.snapshot().allocated, acc.snapshot().reserved),
        (256, 0)
    );
    assert_eq!(acc.remaining_budget(), Some(256));
}
