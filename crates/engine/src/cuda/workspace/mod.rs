//! Reusable storage for mutually exclusive activation layouts.
use super::device::buffer::Buffer;
use crate::{Error, Result};
use std::sync::Mutex;

/// Lease storage for one operation. Unwinding or any failed device step
/// drops the allocation rather than publishing an uncertain layout.
pub(crate) fn with<T, R>(
    pool: &Mutex<Option<T>>,
    fits: impl FnOnce(&T) -> bool,
    allocate: impl FnOnce() -> Result<T>,
    capacity: impl Fn(&T) -> usize,
    run: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    let mut scratch = take(pool, fits, allocate)?;
    let result = run(&mut scratch)?;
    release(pool, scratch, capacity);
    Ok(result)
}

/// The owning device must be current on entry. Drop undersized storage
/// before allocating its replacement to avoid double charging peak VRAM.
fn take<T>(
    pool: &Mutex<Option<T>>,
    fits: impl FnOnce(&T) -> bool,
    allocate: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let idle = pool
        .lock()
        .map_err(|_| Error::invalid("activation workspace lock"))?
        .take();
    if let Some(work) = idle.filter(fits) {
        return Ok(work);
    }
    allocate()
}

/// Never hand an uncertain device allocation to another session.
fn release<T>(pool: &Mutex<Option<T>>, work: T, capacity: impl Fn(&T) -> usize) {
    if let Ok(mut idle) = pool.lock()
        && idle
            .as_ref()
            .is_none_or(|current| capacity(current) <= capacity(&work))
    {
        *idle = Some(work);
    }
}

/// Serialize device buffers in caller-defined order, preserving each byte layout.
pub(crate) fn snapshot_buffers<'a>(
    buffers: impl Iterator<Item = &'a Buffer> + Clone,
) -> Result<Vec<u8>> {
    let total: usize = buffers.clone().map(|buffer| buffer.bytes()).sum();
    let mut out = vec![0u8; total];
    let mut offset = 0;
    for buffer in buffers {
        let len = buffer.bytes();
        buffer.download_bytes_at(0, &mut out[offset..offset + len])?;
        offset += len;
    }
    Ok(out)
}

pub(crate) fn restore_buffers<'a>(
    buffers: impl Iterator<Item = &'a Buffer>,
    data: &[u8],
    truncated: &'static str,
) -> Result<()> {
    let mut offset = 0;
    for buffer in buffers {
        let len = buffer.bytes();
        if offset + len > data.len() {
            return Err(Error::invalid(truncated));
        }
        buffer.upload_bytes_at(0, &data[offset..offset + len])?;
        offset += len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuses_only_valid_compatible_storage() {
        let pool = Mutex::new(Some(4));
        assert_eq!(take(&pool, |&n| n >= 4, || panic!()).unwrap(), 4);
        let failed: Result<()> = with(
            &pool,
            |_| true,
            || Ok(8),
            |&n| n,
            |_| Err(Error::invalid("operation failed")),
        );
        assert!(failed.is_err());
        assert!(pool.lock().unwrap().is_none());
        release(&pool, 4, |&n| n);
        assert_eq!(take(&pool, |&n| n >= 5, || Ok(7)).unwrap(), 7);
        release(&pool, 7, |&n| n);
        release(&pool, 6, |&n| n);
        assert_eq!(*pool.lock().unwrap(), Some(7));
    }
}
