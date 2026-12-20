//! Grouped bounded-slab backing allocation for shared `kv::Stack` paged arenas.
//!
//! Packs per-layer K/V (and quantized scale) planes into 256-byte-aligned views
//! over one or more bounded physical `Buffer` allocations, avoiding per-buffer
//! driver granularity amplification without hardcoding any device quantum.

use crate::{
    Error, Result,
    cuda::{
        Cuda,
        attention::paged::{PagedKvArena, PagedKvStorage},
        device::{buffer::Buffer, dispatch::require},
    },
    ops::Heads,
    runtime::kv::{BLOCK_TOKENS, KvPrecision},
};

/// Byte alignment for every plane view inside a grouped KV backing slab.
/// Matches CUDA's minimum `cuMemAlloc_v2` alignment and vectorized load requirements.
pub(crate) const KV_SLICE_ALIGN: usize = 256;

/// Upper bound on a single contiguous KV backing slab (512 MiB).
/// Bounds maximum single allocation size on long-context pools without ever
/// splitting a single contiguous plane across slabs.
pub(crate) const DEFAULT_KV_SLAB_MAX_BYTES: usize = 512 << 20;

/// Exact per-layer plane byte sizes derived once from the real `PagedKvStorage` layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PagedKvPlaneBytes {
    Pair {
        k: usize,
        v: usize,
    },
    Quantized {
        k_q: usize,
        k_s: usize,
        v_q: usize,
        v_s: usize,
    },
}

/// Derives exact per-layer plane byte lengths across F32/F16/Q8_0/Q4_0 (including scale planes).
pub(crate) fn plane_bytes(
    num_blocks: usize,
    heads: Heads,
    precision: KvPrecision,
) -> Result<PagedKvPlaneBytes> {
    require(num_blocks > 0 && heads.width <= 256 && heads.width.is_multiple_of(32))?;
    let total_tokens = num_blocks
        .checked_mul(BLOCK_TOKENS)
        .ok_or_else(|| Error::invalid("KV block count overflow"))?;
    let elems = total_tokens
        .checked_mul(heads.kv_width())
        .ok_or_else(|| Error::invalid("KV element count overflow"))?;
    let words_to_bytes = |w: usize| {
        w.checked_mul(4)
            .ok_or_else(|| Error::invalid("KV plane byte size overflow"))
    };
    match precision {
        KvPrecision::F32 => {
            let b = words_to_bytes(elems)?;
            Ok(PagedKvPlaneBytes::Pair { k: b, v: b })
        }
        KvPrecision::F16 => {
            let b = words_to_bytes(elems.div_ceil(2))?;
            Ok(PagedKvPlaneBytes::Pair { k: b, v: b })
        }
        KvPrecision::Q8_0 => {
            require(elems.is_multiple_of(32))?;
            let q = words_to_bytes(elems.div_ceil(4))?;
            let s = words_to_bytes((elems / 32).div_ceil(2))?;
            Ok(PagedKvPlaneBytes::Quantized {
                k_q: q,
                k_s: s,
                v_q: q,
                v_s: s,
            })
        }
        KvPrecision::Q4_0 => {
            require(elems.is_multiple_of(32))?;
            let q = words_to_bytes((elems / 2).div_ceil(4))?;
            let s = words_to_bytes((elems / 32).div_ceil(2))?;
            Ok(PagedKvPlaneBytes::Quantized {
                k_q: q,
                k_s: s,
                v_q: q,
                v_s: s,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct KvSlabSlice {
    pub(crate) slab: usize,
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct KvSlabPlan {
    pub(crate) slab_bytes: Vec<usize>,
    pub(crate) slices: Vec<KvSlabSlice>,
}

fn checked_align_up(value: usize, align: usize) -> Result<usize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(Error::invalid("KV slab alignment must be a power of two"));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| Error::invalid("KV slab alignment overflow"))
}

/// Pure, device-independent layout planner grouping contiguous plane byte
/// lengths into one or more bounded backing slabs with `align`-byte offsets.
pub(crate) fn plan_kv_slabs(
    plane_sizes: &[usize],
    align: usize,
    max_slab_bytes: usize,
) -> Result<KvSlabPlan> {
    if align == 0 || !align.is_power_of_two() || max_slab_bytes == 0 {
        return Err(Error::invalid("invalid KV slab packing parameters"));
    }
    if plane_sizes.is_empty() {
        return Ok(KvSlabPlan {
            slab_bytes: Vec::new(),
            slices: Vec::new(),
        });
    }

    let mut slab_bytes = Vec::new();
    let mut slices = Vec::with_capacity(plane_sizes.len());
    let mut cur_len = 0usize;

    for &bytes in plane_sizes {
        if bytes == 0 {
            return Err(Error::invalid("empty KV plane allocation"));
        }
        let aligned_off = checked_align_up(cur_len, align)?;
        let next_len = aligned_off
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("KV slab byte length overflow"))?;
        if cur_len > 0 && next_len > max_slab_bytes {
            slab_bytes.push(cur_len);
            let slab = slab_bytes.len();
            slices.push(KvSlabSlice {
                slab,
                offset: 0,
                bytes,
            });
            cur_len = bytes;
        } else {
            let slab = slab_bytes.len();
            slices.push(KvSlabSlice {
                slab,
                offset: aligned_off,
                bytes,
            });
            cur_len = next_len;
        }
    }
    if cur_len > 0 {
        slab_bytes.push(cur_len);
    }
    Ok(KvSlabPlan { slab_bytes, slices })
}

pub(crate) fn allocate_grouped_arenas(
    cuda: &Cuda,
    layers: usize,
    heads: Heads,
    blocks: usize,
    precision: KvPrecision,
) -> Result<Vec<PagedKvArena>> {
    allocate_grouped_arenas_bounded(
        cuda,
        layers,
        heads,
        blocks,
        precision,
        DEFAULT_KV_SLAB_MAX_BYTES,
    )
}

pub(crate) fn allocate_grouped_arenas_bounded(
    cuda: &Cuda,
    layers: usize,
    heads: Heads,
    blocks: usize,
    precision: KvPrecision,
    max_slab_bytes: usize,
) -> Result<Vec<PagedKvArena>> {
    if layers == 0 {
        return Ok(Vec::new());
    }
    let per_layer = plane_bytes(blocks, heads, precision)?;
    let planes_per_layer = match per_layer {
        PagedKvPlaneBytes::Pair { .. } => 2,
        PagedKvPlaneBytes::Quantized { .. } => 4,
    };
    let total_planes = layers
        .checked_mul(planes_per_layer)
        .ok_or_else(|| Error::invalid("KV plane count overflow"))?;
    let mut plane_sizes = Vec::with_capacity(total_planes);
    for _ in 0..layers {
        match per_layer {
            PagedKvPlaneBytes::Pair { k, v } => {
                plane_sizes.push(k);
                plane_sizes.push(v);
            }
            PagedKvPlaneBytes::Quantized { k_q, k_s, v_q, v_s } => {
                plane_sizes.push(k_q);
                plane_sizes.push(k_s);
                plane_sizes.push(v_q);
                plane_sizes.push(v_s);
            }
        }
    }

    let plan = plan_kv_slabs(&plane_sizes, KV_SLICE_ALIGN, max_slab_bytes)?;
    let mut slabs = Vec::with_capacity(plan.slab_bytes.len());
    for &slab_len in &plan.slab_bytes {
        // On partial failure, dropping `slabs` releases every earlier slab cleanly.
        slabs.push(Buffer::new(&cuda.context, slab_len, false)?);
    }

    let slice_one = |s: KvSlabSlice| -> Result<Buffer> {
        slabs[s.slab].slice_bytes_aligned(s.offset, s.bytes, KV_SLICE_ALIGN)
    };

    let mut arenas = Vec::with_capacity(layers);
    let mut idx = 0usize;
    for _ in 0..layers {
        let storage = match precision {
            KvPrecision::F32 => {
                let k_arena = slice_one(plan.slices[idx])?;
                let v_arena = slice_one(plan.slices[idx + 1])?;
                idx += 2;
                PagedKvStorage::F32 { k_arena, v_arena }
            }
            KvPrecision::F16 => {
                let k_arena = slice_one(plan.slices[idx])?;
                let v_arena = slice_one(plan.slices[idx + 1])?;
                idx += 2;
                PagedKvStorage::F16 { k_arena, v_arena }
            }
            KvPrecision::Q8_0 => {
                let k_q = slice_one(plan.slices[idx])?;
                let k_s = slice_one(plan.slices[idx + 1])?;
                let v_q = slice_one(plan.slices[idx + 2])?;
                let v_s = slice_one(plan.slices[idx + 3])?;
                idx += 4;
                PagedKvStorage::Q8 { k_q, k_s, v_q, v_s }
            }
            KvPrecision::Q4_0 => {
                let k_q = slice_one(plan.slices[idx])?;
                let k_s = slice_one(plan.slices[idx + 1])?;
                let v_q = slice_one(plan.slices[idx + 2])?;
                let v_s = slice_one(plan.slices[idx + 3])?;
                idx += 4;
                PagedKvStorage::Q4 { k_q, k_s, v_q, v_s }
            }
        };
        arenas.push(PagedKvArena {
            storage,
            num_blocks: blocks,
            heads,
        });
    }
    Ok(arenas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inkling_heads() -> Heads {
        Heads {
            query: 24,
            kv: 8,
            width: 128,
        }
    }

    #[test]
    fn cpu_plan_kv_slabs_packs_r5a_shapes_and_all_precisions_without_overlap() {
        let h = inkling_heads();

        assert_eq!(
            plane_bytes(68, h, KvPrecision::F32).unwrap(),
            PagedKvPlaneBytes::Pair {
                k: 4_456_448,
                v: 4_456_448
            }
        );
        let plan =
            plan_kv_slabs(&[4_456_448; 80], KV_SLICE_ALIGN, DEFAULT_KV_SLAB_MAX_BYTES).unwrap();
        assert_eq!(plan.slab_bytes, vec![80 * 4_456_448]);

        assert_eq!(
            plane_bytes(96, h, KvPrecision::F16).unwrap(),
            PagedKvPlaneBytes::Pair {
                k: 3 << 20,
                v: 3 << 20
            }
        );
        let plan =
            plan_kv_slabs(&[3 << 20; 80], KV_SLICE_ALIGN, DEFAULT_KV_SLAB_MAX_BYTES).unwrap();
        assert_eq!(plan.slab_bytes, vec![80 * (3 << 20)]);

        assert_eq!(
            plane_bytes(334, h, KvPrecision::F32).unwrap(),
            PagedKvPlaneBytes::Pair {
                k: 21_889_024,
                v: 21_889_024
            }
        );
        assert_eq!(
            plane_bytes(332, h, KvPrecision::F16).unwrap(),
            PagedKvPlaneBytes::Pair {
                k: 10_878_976,
                v: 10_878_976
            }
        );
        assert_eq!(
            plane_bytes(36, h, KvPrecision::F32).unwrap(),
            PagedKvPlaneBytes::Pair {
                k: 2_359_296,
                v: 2_359_296
            }
        );

        for prec in [KvPrecision::Q8_0, KvPrecision::Q4_0] {
            let PagedKvPlaneBytes::Quantized { k_q, k_s, v_q, v_s } =
                plane_bytes(3, h, prec).unwrap()
            else {
                panic!("expected quantized layout");
            };
            assert!(k_q > 0 && k_s > 0 && k_q == v_q && k_s == v_s);
            let mut sizes = Vec::new();
            for _ in 0..7 {
                sizes.extend_from_slice(&[k_q, k_s, v_q, v_s]);
            }
            let plan = plan_kv_slabs(&sizes, KV_SLICE_ALIGN, DEFAULT_KV_SLAB_MAX_BYTES).unwrap();
            assert_eq!(plan.slab_bytes.len(), 1);
            assert_eq!(plan.slices.len(), 28);
            let mut prev_end = 0usize;
            for s in &plan.slices {
                assert_eq!(s.offset % KV_SLICE_ALIGN, 0);
                assert!(s.offset >= prev_end);
                prev_end = s.offset + s.bytes;
            }
            assert_eq!(prev_end, plan.slab_bytes[0]);
        }
    }

    #[test]
    fn cpu_plan_kv_slabs_handles_cross_slab_boundaries_oversized_plane_and_errors() {
        let plan = plan_kv_slabs(&[300, 300, 300, 700, 2048, 128], 256, 1024).unwrap();
        assert_eq!(plan.slab_bytes, vec![812, 300, 700, 2048, 128]);
        assert_eq!(
            (
                plan.slices[0].slab,
                plan.slices[1].slab,
                plan.slices[1].offset
            ),
            (0, 0, 512)
        );
        assert_eq!(
            (
                plan.slices[2].slab,
                plan.slices[3].slab,
                plan.slices[4].slab,
                plan.slices[5].slab
            ),
            (1, 2, 3, 4)
        );
        assert_eq!(plan.slices[4].bytes, 2048);

        assert!(plan_kv_slabs(&[0], 256, 1024).is_err());
        assert!(plan_kv_slabs(&[64], 0, 1024).is_err());
        assert!(plan_kv_slabs(&[64], 24, 1024).is_err());
        assert!(plan_kv_slabs(&[64], 256, 0).is_err());
        assert!(plan_kv_slabs(&[usize::MAX - 16, 64], 256, usize::MAX).is_err());
        assert!(plane_bytes(usize::MAX, inkling_heads(), KvPrecision::F32).is_err());
    }
}
