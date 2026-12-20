use super::*;
use crate::{
    CudaCompute, Device,
    test_support::{Encoding, FileFixture, hybrid},
};
use std::cell::Cell;

thread_local! {
    static FAIL_AFTER_EVALUATION: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn fail_after_evaluation<T>(result: Result<T>) -> Result<T> {
    if FAIL_AFTER_EVALUATION.replace(false) {
        result.and_then(|_| Err(Error::Device("injected output completion failure".into())))
    } else {
        result
    }
}

#[test]
#[ignore = "requires native CUDA"]
fn uncertain_cohort_failure_invalidates_all_lanes_but_not_other_sessions() {
    let file = FileFixture::write(&hybrid::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let model = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        },
    )
    .unwrap();
    let mut a = model.session(16).unwrap();
    let mut b = model.session(16).unwrap();
    let mut peer = model.session(16).unwrap();
    let mut reference = model.session(16).unwrap();
    a.retain(&[1, 2]).unwrap();
    b.retain(&[3, 4, 5]).unwrap();
    peer.retain(&[6, 7]).unwrap();
    reference.retain(&[6, 7]).unwrap();
    // Prove the same shape can really execute on this device before injection.
    {
        let mut lanes = [
            DecodeStep::new(&mut a, 8, DecodeMode::Greedy),
            DecodeStep::new(&mut b, 9, DecodeMode::Logits),
        ];
        model.decode_batch(&mut lanes).unwrap();
        assert!(lanes[0].selected().is_some());
        assert!(lanes[1].scores().is_some());
    }
    {
        let mut lanes = [
            DecodeStep::new(&mut a, 10, DecodeMode::Greedy),
            DecodeStep::new(&mut b, 11, DecodeMode::Logits),
        ];
        FAIL_AFTER_EVALUATION.set(true);
        let error = model.decode_batch(&mut lanes).unwrap_err();
        assert!(
            matches!(error, Error::Device(message) if message == "injected output completion failure")
        );
        assert!(
            lanes
                .iter()
                .all(|lane| lane.selected().is_none() && lane.scores().is_none())
        );
    }
    assert_eq!((a.position(), b.position()), (3, 4));
    assert!(a.step(12).is_err());
    assert!(b.step(13).is_err());
    assert_eq!(peer.step(14).unwrap(), reference.step(14).unwrap());
    // Failed workspaces are not recycled as valid session storage.
    let before = model.device_memory().unwrap().unwrap().allocated;
    drop((a, b));
    assert!(model.device_memory().unwrap().unwrap().allocated < before);
}
