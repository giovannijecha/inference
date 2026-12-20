use super::*;
use crate::cpu::{CpuConfig, CpuKernel};

#[test]
fn staged_tiles_keep_each_causal_window_and_commit_only_real_rows() {
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
    {
        return;
    }
    let cpu = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 2,
        affinity: None,
    })
    .unwrap();
    let heads = Heads {
        query: 4,
        kv: 2,
        width: 7,
    };
    let make = |start: usize, n: usize, k: usize| {
        (start..start + n)
            .map(|i| ((i * k + 17) % 103) as f32 * 0.018 - 0.9)
            .collect::<Vec<_>>()
    };
    for gated in [false, true] {
        let mut golden = KvCache::new(8, heads).unwrap();
        let mut cache = KvCache::for_kernel(8, heads, CpuKernel::Avx2Packed).unwrap();
        let mut start = 506;
        for i in start - 8..start {
            let k = make(i * 14, 14, 23);
            let v = make(i * 14, 14, 43);
            golden.store(i, &k, &v);
            cache.store(i, &k, &v);
        }
        for count in [6, 19, 1, 8, 3] {
            let q = make(start * 28, count * 28, 37);
            let k = make(start * 14, count * 14, 23);
            let v = make(start * 14, count * 14, 43);
            let g = make(start * 4, count * 4, 17);
            let mut expected = Vec::new();
            for i in 0..count {
                let position = start + i;
                golden.store(position, &k[i * 14..][..14], &v[i * 14..][..14]);
                let mut out = [0.0; 28];
                heads.attend(
                    &golden,
                    position + 1 - 8,
                    &q[i * 28..][..28],
                    &mut [0.0; 8],
                    &mut out,
                );
                if gated {
                    for (head, row) in out.chunks_exact_mut(7).enumerate() {
                        gate(row, g[i * 4 + head]);
                    }
                }
                expected.extend(out.map(f32::to_bits));
            }
            let mut actual = vec![0.0; count * 28];
            cpu.attend_prepared(
                &mut cache,
                Prepared {
                    batch: Batch { start, count },
                    heads,
                    window: Some(8),
                    query: &q,
                    key: &k,
                    value: &v,
                    gates: gated.then_some(&g),
                    scores: &mut [0.0; 8],
                    output: &mut actual,
                },
            )
            .unwrap();
            assert_eq!(
                expected,
                actual.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            );
            start += count;
        }
    }
}
