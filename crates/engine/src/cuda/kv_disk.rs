//! Shared CUDA buffer and paged-KV streaming helpers for the persistent SSD
//! prefix cache across all supported architectures.

use crate::{
    ComputeProfile, Result,
    cuda::{
        Kv,
        attention::paged::{PagedKvArena, PagedKvStorage},
        device::buffer::Buffer,
    },
    runtime::kv::{
        BLOCK_TOKENS, KvPrecision,
        disk_cache_format::{DiskPrefixKey, KvSliceEntry, KvSliceSpec},
        disk_cache_io::{BulkExtentWriter, VerifiedExtentReader},
    },
};

mod checkpoint;
mod paged;
pub(crate) use checkpoint::CheckpointReader;
pub(crate) use paged::{PageLayout, Paged};

/// Builds the shared key envelope without changing architecture-owned tags.
pub(crate) fn disk_key(
    fingerprint: [u8; 32],
    arch_id: u32,
    precision: KvPrecision,
    profile: ComputeProfile,
) -> DiskPrefixKey {
    DiskPrefixKey {
        model_fingerprint: fingerprint,
        arch_id,
        kv_precision: kv_prec_code(precision),
        compute_profile: profile_code(profile),
    }
}

pub(crate) const fn kv_prec_code(prec: KvPrecision) -> u32 {
    match prec {
        KvPrecision::F32 => 1,
        KvPrecision::F16 => 2,
        KvPrecision::Q8_0 => 3,
        KvPrecision::Q4_0 => 4,
    }
}

pub(crate) const fn profile_code(profile: ComputeProfile) -> u32 {
    match profile {
        ComputeProfile::Strict => 1,
        ComputeProfile::Balanced => 2,
    }
}

/// Appends the full bytes of a small recurrent/sliding CUDA `Buffer` into `out`.
pub(crate) fn append_device_buf(buf: &Buffer, out: &mut Vec<u8>) -> Result<()> {
    let start = out.len();
    out.resize(start + buf.bytes(), 0);
    buf.download_bytes_at(0, &mut out[start..])
}

/// Reads `buf.bytes()` from `src[*cursor..]` and uploads them into `buf`.
pub(crate) fn load_device_buf(buf: &Buffer, src: &[u8], cursor: &mut usize) -> Result<bool> {
    let end = match cursor.checked_add(buf.bytes()) {
        Some(e) if e <= src.len() => e,
        _ => return Ok(false),
    };
    buf.upload_bytes_at(0, &src[*cursor..end])?;
    *cursor = end;
    Ok(true)
}

/// Appends `KvSliceSpec` entries for one full-context contiguous `Kv`.
pub(crate) fn push_kv_specs(kv: &Kv, layer: u32, tokens: usize, out: &mut Vec<KvSliceSpec>) {
    let rb = kv.row_bytes() as u64;
    out.push(KvSliceSpec {
        tag: 1,
        layer,
        unit_bytes: rb,
        units_total: tokens as u32,
    });
    out.push(KvSliceSpec {
        tag: 2,
        layer,
        unit_bytes: rb,
        units_total: tokens as u32,
    });
}

/// Appends `KvSliceSpec` entries for all planes of a VRAM `PagedKvArena`.
pub(crate) fn push_paged_arena_specs(
    arena: &PagedKvArena,
    layer: u32,
    blocks: usize,
    out: &mut Vec<KvSliceSpec>,
) {
    let elems_per_block = BLOCK_TOKENS * arena.heads.kv_width();
    match &arena.storage {
        PagedKvStorage::F32 { .. } => {
            let ub = (elems_per_block * 4) as u64;
            for tag in [10u32, 11] {
                out.push(KvSliceSpec {
                    tag,
                    layer,
                    unit_bytes: ub,
                    units_total: blocks as u32,
                });
            }
        }
        PagedKvStorage::F16 { .. } => {
            let ub = (elems_per_block * 2) as u64;
            for tag in [10u32, 11] {
                out.push(KvSliceSpec {
                    tag,
                    layer,
                    unit_bytes: ub,
                    units_total: blocks as u32,
                });
            }
        }
        PagedKvStorage::Q8 { .. } => {
            let q_ub = elems_per_block as u64;
            let s_ub = ((elems_per_block / 32) * 2) as u64;
            for (tag, ub) in [(10u32, q_ub), (11, s_ub), (12, q_ub), (13, s_ub)] {
                out.push(KvSliceSpec {
                    tag,
                    layer,
                    unit_bytes: ub,
                    units_total: blocks as u32,
                });
            }
        }
        PagedKvStorage::Q4 { .. } => {
            let q_ub = (elems_per_block / 2) as u64;
            let s_ub = ((elems_per_block / 32) * 2) as u64;
            for (tag, ub) in [(10u32, q_ub), (11, s_ub), (12, q_ub), (13, s_ub)] {
                out.push(KvSliceSpec {
                    tag,
                    layer,
                    unit_bytes: ub,
                    units_total: blocks as u32,
                });
            }
        }
    }
}

/// Describes the ordered arena collection used by looped adapters.
pub(crate) fn push_paged_arenas_specs(
    arenas: &[PagedKvArena],
    blocks: usize,
    out: &mut Vec<KvSliceSpec>,
) {
    for (layer, arena) in arenas.iter().enumerate() {
        push_paged_arena_specs(arena, layer as u32, blocks, out);
    }
}

/// Streams the same collection in descriptor order using its logical block map.
pub(crate) fn write_paged_arenas_blocks(
    arenas: &[PagedKvArena],
    blocks: &[u32],
    writer: &mut BulkExtentWriter<'_>,
    bounce: &mut [u8],
) -> Result<()> {
    for arena in arenas {
        write_paged_arena_blocks(arena, blocks, writer, bounce)?;
    }
    Ok(())
}

/// Streams a full-context `Kv` (`0..tokens`) into `writer`.
pub(crate) fn write_kv(
    kv: &Kv,
    tokens: usize,
    writer: &mut BulkExtentWriter<'_>,
    bounce: &mut [u8],
) -> Result<()> {
    let total = tokens * kv.row_bytes();
    kv.keys_buf().stream_to_writer(total, writer, bounce)?;
    kv.values_buf().stream_to_writer(total, writer, bounce)
}

/// Streams all planes of a `PagedKvArena` (`0..blocks`) into `writer`.
pub(crate) fn write_paged_arena(
    arena: &PagedKvArena,
    blocks: usize,
    writer: &mut BulkExtentWriter<'_>,
    bounce: &mut [u8],
) -> Result<()> {
    let elems = blocks * BLOCK_TOKENS * arena.heads.kv_width();
    match &arena.storage {
        PagedKvStorage::F32 { k_arena, v_arena } => {
            k_arena.stream_to_writer(elems * 4, writer, bounce)?;
            v_arena.stream_to_writer(elems * 4, writer, bounce)
        }
        PagedKvStorage::F16 { k_arena, v_arena } => {
            k_arena.stream_to_writer(elems * 2, writer, bounce)?;
            v_arena.stream_to_writer(elems * 2, writer, bounce)
        }
        PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
            let s_bytes = (elems / 32) * 2;
            k_q.stream_to_writer(elems, writer, bounce)?;
            k_s.stream_to_writer(s_bytes, writer, bounce)?;
            v_q.stream_to_writer(elems, writer, bounce)?;
            v_s.stream_to_writer(s_bytes, writer, bounce)
        }
        PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
            let s_bytes = (elems / 32) * 2;
            k_q.stream_to_writer(elems / 2, writer, bounce)?;
            k_s.stream_to_writer(s_bytes, writer, bounce)?;
            v_q.stream_to_writer(elems / 2, writer, bounce)?;
            v_s.stream_to_writer(s_bytes, writer, bounce)
        }
    }
}

/// Restores one slice (tag 1/2) into a contiguous `Kv`.
pub(crate) fn read_kv_slice(
    kv: &Kv,
    slice: &KvSliceEntry,
    prefix_bytes: u64,
    reader: &mut VerifiedExtentReader<'_>,
) -> Result<bool> {
    match slice.spec.tag {
        1 => kv
            .keys_buf()
            .stream_from_reader(slice, prefix_bytes, reader),
        2 => kv
            .values_buf()
            .stream_from_reader(slice, prefix_bytes, reader),
        _ => Ok(false),
    }
}

/// Restores one plane slice (tag 10..=13) into a VRAM `PagedKvArena`.
pub(crate) fn read_paged_arena_slice(
    arena: &PagedKvArena,
    slice: &KvSliceEntry,
    prefix_bytes: u64,
    reader: &mut VerifiedExtentReader<'_>,
) -> Result<bool> {
    match (&arena.storage, slice.spec.tag) {
        (PagedKvStorage::F32 { k_arena, .. } | PagedKvStorage::F16 { k_arena, .. }, 10) => {
            k_arena.stream_from_reader(slice, prefix_bytes, reader)
        }
        (PagedKvStorage::F32 { v_arena, .. } | PagedKvStorage::F16 { v_arena, .. }, 11) => {
            v_arena.stream_from_reader(slice, prefix_bytes, reader)
        }
        (PagedKvStorage::Q8 { k_q, .. } | PagedKvStorage::Q4 { k_q, .. }, 10) => {
            k_q.stream_from_reader(slice, prefix_bytes, reader)
        }
        (PagedKvStorage::Q8 { k_s, .. } | PagedKvStorage::Q4 { k_s, .. }, 11) => {
            k_s.stream_from_reader(slice, prefix_bytes, reader)
        }
        (PagedKvStorage::Q8 { v_q, .. } | PagedKvStorage::Q4 { v_q, .. }, 12) => {
            v_q.stream_from_reader(slice, prefix_bytes, reader)
        }
        (PagedKvStorage::Q8 { v_s, .. } | PagedKvStorage::Q4 { v_s, .. }, 13) => {
            v_s.stream_from_reader(slice, prefix_bytes, reader)
        }
        _ => Ok(false),
    }
}

/// Streams block-indexed planes (`blocks[0..]`) of a shared `PagedKvArena` into `writer`.
pub(crate) fn write_paged_arena_blocks(
    arena: &PagedKvArena,
    blocks: &[u32],
    writer: &mut BulkExtentWriter<'_>,
    bounce: &mut [u8],
) -> Result<()> {
    let elems = BLOCK_TOKENS * arena.heads.kv_width();
    let write_plane = |buf: &Buffer,
                       unit: usize,
                       writer: &mut BulkExtentWriter<'_>,
                       bounce: &mut [u8]|
     -> Result<()> {
        let mut i = 0usize;
        while i < blocks.len() {
            let start_phys = blocks[i] as usize;
            let mut run = 1usize;
            while i + run < blocks.len() && blocks[i + run] as usize == start_phys + run {
                run += 1;
            }
            let total = run * unit;
            let base = start_phys * unit;
            let mut off = 0usize;
            while off < total {
                let take = (total - off).min(bounce.len());
                buf.download_bytes_at(base + off, &mut bounce[..take])?;
                writer.write_bytes(&bounce[..take])?;
                off += take;
            }
            i += run;
        }
        Ok(())
    };
    match &arena.storage {
        PagedKvStorage::F32 { k_arena, v_arena } => {
            write_plane(k_arena, elems * 4, writer, bounce)?;
            write_plane(v_arena, elems * 4, writer, bounce)
        }
        PagedKvStorage::F16 { k_arena, v_arena } => {
            write_plane(k_arena, elems * 2, writer, bounce)?;
            write_plane(v_arena, elems * 2, writer, bounce)
        }
        PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            write_plane(k_q, elems, writer, bounce)?;
            write_plane(k_s, s_unit, writer, bounce)?;
            write_plane(v_q, elems, writer, bounce)?;
            write_plane(v_s, s_unit, writer, bounce)
        }
        PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            write_plane(k_q, elems / 2, writer, bounce)?;
            write_plane(k_s, s_unit, writer, bounce)?;
            write_plane(v_q, elems / 2, writer, bounce)?;
            write_plane(v_s, s_unit, writer, bounce)
        }
    }
}

/// Restores one plane slice (tag 10..=13) into block-indexed slots of a shared `PagedKvArena`.
pub(crate) fn read_paged_arena_blocks(
    arena: &PagedKvArena,
    blocks: &[u32],
    slice: &KvSliceEntry,
    prefix_bytes: u64,
    reader: &mut VerifiedExtentReader<'_>,
) -> Result<bool> {
    let unit = slice.spec.unit_bytes as usize;
    if unit == 0 || prefix_bytes != (blocks.len() as u64) * (unit as u64) {
        return Ok(false);
    }
    let buf = match (&arena.storage, slice.spec.tag) {
        (PagedKvStorage::F32 { k_arena, .. } | PagedKvStorage::F16 { k_arena, .. }, 10) => k_arena,
        (PagedKvStorage::F32 { v_arena, .. } | PagedKvStorage::F16 { v_arena, .. }, 11) => v_arena,
        (PagedKvStorage::Q8 { k_q, .. } | PagedKvStorage::Q4 { k_q, .. }, 10) => k_q,
        (PagedKvStorage::Q8 { k_s, .. } | PagedKvStorage::Q4 { k_s, .. }, 11) => k_s,
        (PagedKvStorage::Q8 { v_q, .. } | PagedKvStorage::Q4 { v_q, .. }, 12) => v_q,
        (PagedKvStorage::Q8 { v_s, .. } | PagedKvStorage::Q4 { v_s, .. }, 13) => v_s,
        _ => return Ok(false),
    };
    let mut logical_off = 0usize;
    reader.read_slice_verified(slice, prefix_bytes, |mut chunk| {
        while !chunk.is_empty() {
            let blk_idx = logical_off / unit;
            let in_blk = logical_off % unit;
            let start_phys = blocks[blk_idx] as usize;
            let mut run_end = blk_idx + 1;
            if in_blk == 0 {
                while run_end < blocks.len()
                    && blocks[run_end] as usize == start_phys + (run_end - blk_idx)
                    && (run_end - blk_idx) * unit < chunk.len()
                {
                    run_end += 1;
                }
            }
            let avail = (run_end - blk_idx) * unit - in_blk;
            let take = chunk.len().min(avail);
            buf.upload_bytes_at(start_phys * unit + in_blk, &chunk[..take])?;
            logical_off += take;
            chunk = &chunk[take..];
        }
        Ok(())
    })
}

/// Exact serialized byte length of one physical block across all planes of `arena`.
pub(crate) fn paged_block_bytes(arena: &PagedKvArena) -> usize {
    let elems = BLOCK_TOKENS * arena.heads.kv_width();
    match &arena.storage {
        PagedKvStorage::F32 { .. } => elems * 8,
        PagedKvStorage::F16 { .. } => elems * 4,
        PagedKvStorage::Q8 { .. } => 2 * (elems + (elems / 32) * 2),
        PagedKvStorage::Q4 { .. } => 2 * (elems / 2 + (elems / 32) * 2),
    }
}

/// Appends one physical block's planes from `arena` into `out` (used for sliding-window snapshots).
pub(crate) fn download_paged_block(
    arena: &PagedKvArena,
    phys: u32,
    out: &mut Vec<u8>,
) -> Result<()> {
    let elems = BLOCK_TOKENS * arena.heads.kv_width();
    let mut push = |buf: &Buffer, unit: usize| -> Result<()> {
        let start = out.len();
        out.resize(start + unit, 0);
        buf.download_bytes_at((phys as usize) * unit, &mut out[start..])
    };
    match &arena.storage {
        PagedKvStorage::F32 { k_arena, v_arena } => {
            push(k_arena, elems * 4)?;
            push(v_arena, elems * 4)
        }
        PagedKvStorage::F16 { k_arena, v_arena } => {
            push(k_arena, elems * 2)?;
            push(v_arena, elems * 2)
        }
        PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            push(k_q, elems)?;
            push(k_s, s_unit)?;
            push(v_q, elems)?;
            push(v_s, s_unit)
        }
        PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            push(k_q, elems / 2)?;
            push(k_s, s_unit)?;
            push(v_q, elems / 2)?;
            push(v_s, s_unit)
        }
    }
}

/// Uploads one physical block's planes into `arena` from `src[cursor..]`, returning the new cursor.
pub(crate) fn upload_paged_block(
    arena: &PagedKvArena,
    phys: u32,
    src: &[u8],
    mut cursor: usize,
) -> Result<usize> {
    let elems = BLOCK_TOKENS * arena.heads.kv_width();
    let mut load = |buf: &Buffer, unit: usize| -> Result<()> {
        if cursor.checked_add(unit).is_none_or(|e| e > src.len()) {
            return Err(crate::Error::invalid("truncated paged KV block snapshot"));
        }
        buf.upload_bytes_at((phys as usize) * unit, &src[cursor..cursor + unit])?;
        cursor += unit;
        Ok(())
    };
    match &arena.storage {
        PagedKvStorage::F32 { k_arena, v_arena } => {
            load(k_arena, elems * 4)?;
            load(v_arena, elems * 4)?;
        }
        PagedKvStorage::F16 { k_arena, v_arena } => {
            load(k_arena, elems * 2)?;
            load(v_arena, elems * 2)?;
        }
        PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            load(k_q, elems)?;
            load(k_s, s_unit)?;
            load(v_q, elems)?;
            load(v_s, s_unit)?;
        }
        PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
            let s_unit = (elems / 32) * 2;
            load(k_q, elems / 2)?;
            load(k_s, s_unit)?;
            load(v_q, elems / 2)?;
            load(v_s, s_unit)?;
        }
    }
    Ok(cursor)
}
