use super::*;
use crate::cpu::CpuKernel;

struct PairProbe;

impl PairProbe {
    fn enable() -> Self {
        crate::cpu::attention::set_pair_probe(true);
        Self
    }
}

impl Drop for PairProbe {
    fn drop(&mut self) {
        crate::cpu::attention::set_pair_probe(false);
    }
}

fn next(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed as i32 as f32) / i32::MAX as f32
}

fn generated(seed: &mut u32, len: usize) -> Vec<f32> {
    (0..len).map(|_| next(seed)).collect()
}

fn same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
    }
}

#[test]
fn paired_packed_heads_match_independent_heads_across_wrap_and_staged_tail() {
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
    {
        return;
    }
    let team = Team::new(2, None).unwrap();
    for width in [32, 64, 128] {
        let heads = Heads {
            query: 8,
            kv: 4,
            width,
        };
        let stride = heads.kv_width();
        let capacity = 256;
        let start = 510;
        let count = 6;
        let mut seed = 0x7a33_6d28;
        let mut cache = KvCache::for_kernel(capacity, heads, CpuKernel::Avx2Packed).unwrap();
        assert!(cache.pair_ready());
        for position in 0..start {
            let key = generated(&mut seed, stride);
            let value = generated(&mut seed, stride);
            cache.store(position, &key, &value);
        }
        let keys = generated(&mut seed, count * stride);
        let values = generated(&mut seed, count * stride);
        let history = History {
            cache: &cache,
            tail: Some(Tail {
                start,
                keys: &keys,
                values: &values,
            }),
        };
        let query = generated(&mut seed, count * heads.query_width());
        let gates = generated(&mut seed, count * heads.query);
        for window in [Some(72), Some(capacity)] {
            for gated in [false, true] {
                let gates = gated.then_some(gates.as_slice());
                let mut expected = vec![0.0; query.len()];
                let mut actual = vec![0.0; query.len()];
                team.attend(
                    history,
                    heads,
                    start,
                    count,
                    window,
                    &query,
                    gates,
                    &mut expected,
                )
                .unwrap();
                {
                    let _probe = PairProbe::enable();
                    team.attend(
                        history,
                        heads,
                        start,
                        count,
                        window,
                        &query,
                        gates,
                        &mut actual,
                    )
                    .unwrap();
                }
                same_bits(&actual, &expected);
            }
        }
        let position = start + count - 1;
        let first = position + 1 - capacity;
        let len = position + 1 - first;
        let head = 2;
        let offset = ((count - 1) * heads.query + head) * width;
        let left = &query[offset..offset + width];
        let right = &query[offset + width..offset + 2 * width];
        let mut expected_a = vec![0.0; len];
        let mut expected_b = vec![0.0; len];
        let mut actual_a = vec![0.0; len];
        let mut actual_b = vec![0.0; len];
        let mut out_a = vec![0.0; width];
        let mut out_b = vec![0.0; width];
        let mut pair_a = vec![0.0; width];
        let mut pair_b = vec![0.0; width];
        heads.attend_head(history, first, head, left, &mut expected_a, &mut out_a);
        heads.attend_head(history, first, head + 1, right, &mut expected_b, &mut out_b);
        heads.attend_pair(
            history,
            first,
            head,
            [left, right],
            [&mut actual_a, &mut actual_b],
            [&mut pair_a, &mut pair_b],
        );
        same_bits(&actual_a, &expected_a);
        same_bits(&actual_b, &expected_b);
        same_bits(&pair_a, &out_a);
        same_bits(&pair_b, &out_b);
    }
}

#[test]
fn parallel_for_disjoint_when_tasks_fewer_than_threads() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(8);
    if threads < 4 {
        return;
    }
    let team = Team::new(threads, None).unwrap();
    for total in [2usize, 3, threads - 1, threads, threads + 3] {
        let hits: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
        team.parallel_for(total, &|first, end| {
            for slot in &hits[first..end] {
                slot.fetch_add(1, Ordering::Relaxed);
            }
        })
        .unwrap();
        for (i, slot) in hits.iter().enumerate() {
            assert_eq!(
                slot.load(Ordering::Relaxed),
                1,
                "task {i} of {total} on {threads} threads must run exactly once"
            );
        }
    }
}
