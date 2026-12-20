//! Bind checked, disjoint session lanes to the selected backend recipe.
use super::{Forward, Network};
use crate::{DecodeMode, DecodeStep, Error, Result};

impl Network {
    pub(crate) fn decode_cohort(
        &self,
        steps: &mut [DecodeStep<'_, '_>],
    ) -> Result<Vec<Option<u32>>> {
        #[cfg(feature = "cuda")]
        macro_rules! dispatch {
            ($variant:ident,$execute:expr) => {{
                let mut batch = crate::cuda::cohort::Lanes::new(steps.len());
                for step in steps.iter_mut() {
                    let state = &mut *step.session;
                    let Forward::$variant(_, work) = &mut state.forward else {
                        return Err(Error::invalid("decode binding mismatch"));
                    };
                    batch.push(
                        work.as_deref_mut().expect("live workspace"),
                        step.token,
                        state.position,
                        step.mode,
                        &mut state.logits,
                    );
                }
                ($execute)(batch)
            }};
        }
        match self {
            Network::Cpu(net) => {
                let [a, b] = steps else {
                    return Err(Error::invalid("expected two CPU decode lanes"));
                };
                let (Forward::Cpu(_, aw), Forward::Cpu(_, bw)) =
                    (&mut a.session.forward, &mut b.session.forward)
                else {
                    return Err(Error::invalid("CPU pair binding mismatch"));
                };
                net.evaluate_cpu_pair(
                    [a.token, b.token],
                    [a.session.position, b.session.position],
                    aw.as_deref_mut().expect("live workspace"),
                    bw.as_deref_mut().expect("live workspace"),
                    [&mut a.session.logits, &mut b.session.logits],
                    [a.mode == DecodeMode::Greedy, b.mode == DecodeMode::Greedy],
                )
                .map(Vec::from)
            }
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => {
                dispatch!(Cuda, |mut lanes: crate::cuda::cohort::Lanes<'_, _>| {
                    let mut outputs = lanes
                        .outputs
                        .into_iter()
                        .zip(lanes.modes)
                        .map(|(host, mode)| crate::ops::LaneOutput {
                            host,
                            greedy: mode == DecodeMode::Greedy,
                            selected: None,
                        })
                        .collect::<Vec<_>>();
                    net.evaluate_cohort(
                        &lanes.tokens,
                        &lanes.positions,
                        &mut lanes.works,
                        &mut outputs,
                    )?;
                    Ok(outputs.into_iter().map(|lane| lane.selected).collect())
                })
            }
            #[cfg(feature = "cuda")]
            Network::NanbeigeCuda(net) => {
                dispatch!(NanbeigeCuda, |mut lanes: crate::cuda::cohort::Lanes<
                    '_,
                    _,
                >| net.evaluate_cuda_batch(
                    &lanes.tokens,
                    &lanes.positions,
                    &mut lanes.works,
                    &mut lanes.outputs,
                    &lanes.modes
                ))
            }
            #[cfg(feature = "cuda")]
            Network::InklingCuda(net) => {
                dispatch!(InklingCuda, |mut lanes: crate::cuda::cohort::Lanes<
                    '_,
                    _,
                >| net.decode_batch_cuda(
                    &mut lanes.works,
                    &lanes.tokens,
                    &lanes.modes,
                    &mut lanes.outputs
                ))
            }
            _ => Err(Error::unsupported("placement has no multi-lane execution")),
        }
    }
}

#[cfg(feature = "cuda")]
impl Network {
    pub(crate) fn prefill_cohort(
        &self,
        lanes: Vec<crate::runtime::prefill_batch::PrefillLane<'_, '_>>,
    ) -> Result<Vec<Option<u32>>> {
        let Self::NanbeigeCuda(net) = self else {
            return Err(Error::unsupported("placement has no packed prefill"));
        };
        let mut batch = crate::cuda::cohort::Packed::new(lanes.len());
        for lane in lanes {
            let Forward::NanbeigeCuda(_, work) = lane.forward else {
                return Err(Error::invalid("prefill binding mismatch"));
            };
            batch.push(
                lane.tokens,
                lane.start,
                work.as_deref_mut().expect("live workspace"),
                lane.finish,
                lane.logits,
                lane.mode,
            );
        }
        net.prefill_cuda_batch(batch)
    }
}
