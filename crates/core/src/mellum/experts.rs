//! Group routed rows by expert for prefill. Reduce each token's eight
//! products in router order, independent of the order of matrix dispatch.

use super::{
    Layer,
    config::{ACTIVE, EXPERTS, INNER, WIDTH},
    routing::{RoutedOps, select},
};
use crate::{Result, cpu::Cpu, ops::Ops};

pub(crate) struct ExpertBuffers<D: Ops> {
    pub(super) router: D::Buffer,
    pub(super) gate: D::Buffer,
    pub(super) up: D::Buffer,
    pub(super) projected: D::Buffer,
    #[cfg(feature = "cuda")]
    pub(super) group_plan: Option<D::Buffer>,
}

pub(crate) fn group_plan_words(cap: usize) -> usize {
    let routes = cap * ACTIVE;
    routes + 3 * group_plan_groups(cap) + 1
}

pub(crate) fn group_plan_groups(cap: usize) -> usize {
    let routes = cap * ACTIVE;
    routes.min((routes + 3 * EXPERTS).div_ceil(4))
}

impl<D: RoutedOps> ExpertBuffers<D> {
    pub(super) fn new(d: &D, cap: usize) -> Result<Self> {
        let rows = if d.device_routes() || cap > 1 {
            cap * ACTIVE
        } else {
            cap
        };
        Ok(Self {
            router: d.scratch(cap * EXPERTS)?,
            gate: d.scratch(rows * INNER)?,
            up: d.scratch(rows * INNER)?,
            projected: d.scratch(rows * WIDTH)?,
            #[cfg(feature = "cuda")]
            group_plan: d
                .device_routes()
                .then(|| d.scratch(group_plan_words(cap)))
                .transpose()?,
        })
    }
}

pub(super) fn one<D: RoutedOps>(
    d: &D,
    layer: &Layer<D>,
    input: &D::Buffer,
    out: &mut D::Buffer,
    b: &mut ExpertBuffers<D>,
) -> Result<()> {
    let routes = d.routes(&mut b.router)?;
    for (slot, (expert, weight)) in routes.into_iter().enumerate() {
        d.gated_projection(
            [&layer.gate[expert], &layer.up[expert]],
            input,
            &mut b.gate,
            &mut b.up,
            1,
            INNER,
        )?;
        d.project(&layer.down[expert], &b.gate, &mut b.projected, 1)?;
        d.accumulate(out, &b.projected, weight, slot == 0, WIDTH)?;
    }
    Ok(())
}

mod tile;
pub(super) use tile::cpu_tile;

/// One gate/up dispatch and one down dispatch across all active experts.
/// The existing prefill workspace supplies separate outputs for each route.
pub(super) fn cpu_decode(
    d: &Cpu,
    layer: &Layer<Cpu>,
    input: &[f32],
    out: &mut [f32],
    b: &mut ExpertBuffers<Cpu>,
) -> Result<()> {
    let routes = select(&mut b.router[..EXPERTS])?;
    let matrices = std::array::from_fn::<_, { 2 * ACTIVE }, _>(|i| {
        let expert = routes[i % ACTIVE].0;
        if i < ACTIVE {
            &layer.gate[expert]
        } else {
            &layer.up[expert]
        }
    });
    let mut rows = b.gate[..ACTIVE * INNER]
        .chunks_exact_mut(INNER)
        .chain(b.up[..ACTIVE * INNER].chunks_exact_mut(INNER));
    let outputs = std::array::from_fn(|_| rows.next().expect("one output per matrix"));
    d.project_independent(matrices, [&input[..WIDTH]; 2 * ACTIVE], outputs)?;
    crate::cpu::swiglu(&mut b.gate[..ACTIVE * INNER], &b.up[..ACTIVE * INNER]);
    let downs = routes.map(|(id, _)| &layer.down[id]);
    let inputs = std::array::from_fn(|i| &b.gate[i * INNER..][..INNER]);
    let mut results = b.projected[..ACTIVE * WIDTH].chunks_exact_mut(WIDTH);
    let outputs = std::array::from_fn(|_| results.next().expect("one output per expert"));
    d.project_independent(downs, inputs, outputs)?;
    for (i, (_, weight)) in routes.into_iter().enumerate() {
        weighted(
            &mut out[..WIDTH],
            &b.projected[i * WIDTH..][..WIDTH],
            weight,
            i == 0,
        );
    }
    Ok(())
}

pub(super) fn weighted(dst: &mut [f32], src: &[f32], weight: f32, first: bool) {
    if first {
        for (out, x) in dst.iter_mut().zip(src) {
            *out = x * weight;
        }
    } else {
        for (out, x) in dst.iter_mut().zip(src) {
            *out += x * weight;
        }
    }
}
