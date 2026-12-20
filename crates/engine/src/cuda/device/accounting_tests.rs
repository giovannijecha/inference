use super::*;
use std::sync::Barrier;

#[test]
fn limits_overflow_exact_fit_one_byte_excess_and_reconfig_rejected() {
    let acc = AllocationAccounting::new();
    let w = acc.reserve(1000).unwrap();
    w.commit();
    assert!(acc.configure_limits(Some(999), None).is_err());
    acc.configure_limits(Some(1500), Some(400)).unwrap();
    assert!(acc.configure_limits(Some(2000), Some(800)).is_err());
    assert_eq!(acc.remaining_budget(), Some(400));
    assert!(acc.reserve(usize::MAX).is_err());
    assert!(acc.reserve(401).is_err());
    assert_eq!(acc.snapshot().reserved, 0);
    assert_eq!(acc.snapshot().peak_charged, 1000);
    let mut c = acc.reserve(400).unwrap();
    let snap_res = acc.snapshot();
    assert_eq!(snap_res.allocated, 1000);
    assert_eq!(snap_res.peak_allocated, 1000);
    assert_eq!(snap_res.reserved, 400);
    assert_eq!(snap_res.peak_charged, 1400);
    assert!(acc.reserve(1).is_err());
    let half = c.split(250).unwrap();
    half.commit();
    drop(c);
    let snap_after = acc.snapshot();
    assert_eq!(snap_after.allocated, 1250);
    assert_eq!(snap_after.peak_allocated, 1250);
    assert_eq!(snap_after.reserved, 0);
    assert_eq!(snap_after.peak_charged, 1400);
    let retry = acc.reserve(150).unwrap();
    retry.commit();
    assert_eq!(acc.snapshot().allocated, 1400);
    let reclaimed = acc.reclaim_to_credit(400);
    assert_eq!(acc.snapshot().allocated, 1000);
    assert_eq!(acc.snapshot().reserved, 400);
    assert!(acc.reserve(1).is_err());
    drop(reclaimed);
    assert_eq!(acc.remaining_budget(), Some(400));
}

#[test]
fn concurrent_reserve_commit_free_never_exceeds_ceiling() {
    let acc = AllocationAccounting::new();
    let w = acc.reserve(1000).unwrap();
    w.commit();
    acc.configure_limits(Some(1300), None).unwrap();
    let threads = 8;
    let barrier = Arc::new(Barrier::new(threads));
    let winners: usize = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let a = Arc::clone(&acc);
                let b = Arc::clone(&barrier);
                s.spawn(move || {
                    b.wait();
                    let mut won = 0usize;
                    for _ in 0..64 {
                        if let Ok(c) = a.reserve(100) {
                            c.commit();
                            won += 1;
                            std::thread::yield_now();
                            a.account_free(100);
                        }
                    }
                    won
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert!(winners > 0);
    let snap = acc.snapshot();
    assert_eq!(snap.allocated, 1000);
    assert_eq!(snap.reserved, 0);
    assert!(snap.peak_allocated <= 1300);
    assert!(snap.peak_charged <= 1300);
}

#[test]
fn credit_releases_exactly_once_on_unwind() {
    let acc = AllocationAccounting::new();
    acc.configure_limits(Some(500), None).unwrap();
    let a2 = Arc::clone(&acc);
    let res = std::panic::catch_unwind(move || {
        let _c = a2.reserve(400).unwrap();
        panic!("simulated panic during initialization");
    });
    assert!(res.is_err());
    let snap = acc.snapshot();
    assert_eq!(snap.allocated, 0);
    assert_eq!(snap.reserved, 0);
    assert_eq!(snap.peak_allocated, 0);
    assert_eq!(snap.peak_charged, 400);
    assert_eq!(acc.remaining_budget(), Some(500));
}

#[test]
fn finalize_buffer_init_handles_confirmed_and_unconfirmed_cleanup() {
    let acc = AllocationAccounting::new();
    acc.configure_limits(Some(500), None).unwrap();

    // Zeroing error + confirmed free -> budget returned, committed peak untouched
    let c1 = acc.reserve(300).unwrap();
    let err1 = finalize_buffer_init(c1, true, || Err(Error::device("mock zero error")), || true)
        .unwrap_err();
    assert!(err1.to_string().contains("mock zero error"));
    let s1 = acc.snapshot();
    assert_eq!(
        (
            s1.allocated,
            s1.peak_allocated,
            s1.reserved,
            s1.peak_charged
        ),
        (0, 0, 0, 300)
    );
    assert_eq!(acc.remaining_budget(), Some(500));

    // Zeroing error + unconfirmed free -> bytes stay conservatively charged in reserved,
    // committed allocated/peak_allocated remain 0, original error preserved
    let c2 = acc.reserve(300).unwrap();
    let err2 = finalize_buffer_init(
        c2,
        true,
        || Err(Error::device("mock zero error 2")),
        || false,
    )
    .unwrap_err();
    assert!(err2.to_string().contains("mock zero error 2"));
    let s2 = acc.snapshot();
    assert_eq!(
        (
            s2.allocated,
            s2.peak_allocated,
            s2.reserved,
            s2.peak_charged
        ),
        (0, 0, 300, 300)
    );
    assert_eq!(acc.remaining_budget(), Some(200));
    assert!(acc.reserve(201).is_err());
    let c3 = acc.reserve(200).unwrap();
    finalize_buffer_init(c3, false, || Ok(()), || true).unwrap();
    let s3 = acc.snapshot();
    assert_eq!(
        (
            s3.allocated,
            s3.peak_allocated,
            s3.reserved,
            s3.peak_charged
        ),
        (200, 200, 300, 500)
    );
}

#[test]
fn cross_owner_credit_merge_rejected_without_mutation_or_double_release() {
    let a = AllocationAccounting::new();
    let b = AllocationAccounting::new();
    a.configure_limits(Some(512), None).unwrap();
    b.configure_limits(Some(512), None).unwrap();
    let mut ca = a.reserve(256).unwrap();
    let mut cb = b.reserve(256).unwrap();
    let part_b = cb.split(128).unwrap();
    assert!(ca.merge(part_b).is_err());
    assert_eq!(ca.bytes(), 256);
    assert_eq!(a.snapshot().reserved, 256);
    // `part_b` dropped cleanly once -> b still holds only `cb` (128 B)
    assert_eq!(b.snapshot().reserved, 128);
    assert!(ca.belongs_to(&a) && !ca.belongs_to(&b));
    drop((ca, cb));
    assert_eq!((a.snapshot().reserved, b.snapshot().reserved), (0, 0));

    // Checked arithmetic overflow rejected without mutating `c_max`.
    let ov = AllocationAccounting::new();
    let mut c_max = ov.reserve(usize::MAX - 1).unwrap();
    let err = c_max
        .merge(Credit {
            accounting: Arc::clone(&ov),
            bytes: 2,
        })
        .unwrap_err();
    assert!(err.to_string().contains("overflow"));
    assert_eq!(c_max.bytes(), usize::MAX - 1);
    // Reconcile the synthetic unreserved 2-byte probe before dropping `c_max` in debug builds.
    c_max.bytes = ov.snapshot().reserved;
    drop(c_max);
    assert_eq!(ov.snapshot().reserved, 0);
}

#[test]
fn finalize_buffer_init_retaining_keeps_credit_without_gap() {
    let acc = AllocationAccounting::new();
    acc.configure_limits(Some(300), None).unwrap();

    // Confirmed free returns the full Credit still reserved (zero uncharged gap).
    let c1 = acc.reserve(300).unwrap();
    let (err1, ret1) = finalize_buffer_init_retaining(
        c1,
        true,
        || Err(Error::device("primary zero fail")),
        || true,
    )
    .unwrap_err();
    assert!(err1.to_string().contains("primary zero fail"));
    let ret1 = ret1.expect("confirmed free must return retained credit");
    assert_eq!(ret1.bytes(), 300);
    assert_eq!(acc.snapshot().reserved, 300);
    assert!(
        acc.reserve(1).is_err(),
        "competitor must see zero gap while credit retained"
    );
    drop(ret1);
    assert_eq!(acc.remaining_budget(), Some(300));

    // Unconfirmed free returns None, retains conservative reserved charge, preserves primary error.
    let c2 = acc.reserve(300).unwrap();
    let (err2, ret2) = finalize_buffer_init_retaining(
        c2,
        true,
        || Err(Error::device("primary zero fail 2")),
        || false,
    )
    .unwrap_err();
    assert!(err2.to_string().contains("primary zero fail 2"));
    assert!(ret2.is_none());
    let snap = acc.snapshot();
    assert_eq!(
        (snap.allocated, snap.peak_allocated, snap.reserved),
        (0, 0, 300)
    );
    assert!(acc.reserve(1).is_err());
}
