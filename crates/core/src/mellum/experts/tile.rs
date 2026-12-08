use super::{ACTIVE, Cpu, EXPERTS, ExpertBuffers, INNER, Layer, Result, WIDTH, select, weighted};
use crate::cpu::{Projection, swiglu};

/// Group whole rows by expert, dispatch all gate/up matrices together,
/// then all down matrices. The final reduction follows each original route.
pub(in crate::mellum) fn cpu_tile(
    d: &Cpu,
    layer: &Layer<Cpu>,
    input: &[f32],
    out: &mut [f32],
    b: &mut ExpertBuffers<Cpu>,
    count: usize,
) -> Result<()> {
    let mut ends = [0; EXPERTS + 1];
    let mut routes = Vec::with_capacity(count * ACTIVE);
    for logits in b.router[..count * EXPERTS].chunks_exact_mut(EXPERTS) {
        for (expert, weight) in select(logits)? {
            ends[expert + 1] += 1;
            routes.push((expert, weight));
        }
    }
    for id in 0..EXPERTS {
        ends[id + 1] += ends[id];
    }
    let mut cursor = ends;
    for (slot, (expert, _)) in routes.iter_mut().enumerate() {
        let index = cursor[*expert];
        cursor[*expert] += 1;
        let start = (slot / ACTIVE) * WIDTH;
        b.projected[index * WIDTH..][..WIDTH].copy_from_slice(&input[start..start + WIDTH]);
        *expert = index;
    }
    let total = routes.len() * INNER;
    {
        let mut jobs = Vec::with_capacity(2 * EXPERTS);
        let mut gates = &mut b.gate[..total];
        let mut ups = &mut b.up[..total];
        for (id, pair) in ends.windows(2).enumerate() {
            let count = pair[1] - pair[0];
            if count == 0 {
                continue;
            }
            let input = &b.projected[pair[0] * WIDTH..pair[1] * WIDTH];
            let (gate, rest) = gates.split_at_mut(count * INNER);
            gates = rest;
            let (up, rest) = ups.split_at_mut(count * INNER);
            ups = rest;
            jobs.push(Projection {
                matrix: &layer.gate[id],
                input,
                output: gate,
                count,
            });
            jobs.push(Projection {
                matrix: &layer.up[id],
                input,
                output: up,
                count,
            });
        }
        d.project_varied(&mut jobs)?;
    }
    swiglu(&mut b.gate[..total], &b.up[..total]);
    {
        let mut jobs = Vec::with_capacity(EXPERTS);
        let mut dest = &mut b.projected[..routes.len() * WIDTH];
        for (id, pair) in ends.windows(2).enumerate() {
            let count = pair[1] - pair[0];
            if count == 0 {
                continue;
            }
            let (output, rest) = dest.split_at_mut(count * WIDTH);
            dest = rest;
            jobs.push(Projection {
                matrix: &layer.down[id],
                input: &b.gate[pair[0] * INNER..pair[1] * INNER],
                output,
                count,
            });
        }
        d.project_varied(&mut jobs)?;
    }
    for (slot, &(index, weight)) in routes.iter().enumerate() {
        let dest = &mut out[(slot / ACTIVE) * WIDTH..][..WIDTH];
        weighted(
            dest,
            &b.projected[index * WIDTH..][..WIDTH],
            weight,
            slot % ACTIVE == 0,
        );
    }
    Ok(())
}
