//! Bounded expert I/O. The optional reader holds only one future slab while
//! the caller uploads or repacks the current slab.

use std::{
    io::{Read, Seek, SeekFrom},
    sync::mpsc::sync_channel,
    thread,
};

use crate::{Error, Result};

pub(super) fn read_allocated(source: &mut impl Read, length: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| Error::invalid("could not allocate GGUF tensor data"))?;
    bytes.resize(length, 0);
    source.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub(super) fn read_expert_series(
    source: &mut (impl Read + Seek),
    offset: u64,
    length: usize,
    count: usize,
    mut visit: impl FnMut(Vec<u8>) -> Result<()>,
) -> Result<()> {
    source.seek(SeekFrom::Start(offset))?;
    for _ in 0..count {
        visit(read_allocated(source, length)?)?;
    }
    Ok(())
}

pub(super) fn read_expert_series_prefetched<S: Read + Seek + Send>(
    source: &mut S,
    offset: u64,
    length: usize,
    count: usize,
    mut visit: impl FnMut(Vec<u8>) -> Result<()>,
) -> Result<()> {
    thread::scope(|scope| {
        // A rendezvous channel prevents the reader from allocating a second
        // future slab before the caller accepts the first one.
        let (send, receive) = sync_channel(0);
        let reader = scope.spawn(move || -> Result<()> {
            source.seek(SeekFrom::Start(offset))?;
            for _ in 0..count {
                let slab = read_allocated(source, length);
                let failed = slab.is_err();
                if send.send(slab).is_err() || failed {
                    break;
                }
            }
            Ok(())
        });
        let mut outcome = Ok(());
        for _ in 0..count {
            match receive.recv() {
                Ok(Ok(bytes)) => {
                    if let Err(error) = visit(bytes) {
                        outcome = Err(error);
                        break;
                    }
                }
                Ok(Err(error)) => {
                    outcome = Err(error);
                    break;
                }
                Err(_) => break,
            }
        }
        drop(receive);
        let producer = reader
            .join()
            .map_err(|_| Error::invalid("GGUF expert reader thread panicked"))?;
        outcome.and(producer)
    })
}
