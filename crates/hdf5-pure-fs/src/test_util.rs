//! Unit-test helpers for allocation tracking and logged [`StorageBackend`] operations.

use std::io::{self, Write};

use hdf5_pure_io::__private::StorageBackend;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use heapscope::Alloc;
use test_util::disk_log;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[global_allocator]
static ALLOC: Alloc = Alloc::system();

/// A [`StorageBackend`] wrapper that routes reads, writes, resizes, and synchronizations through
/// [`disk_log`] for recording and fault injection.
pub(crate) struct LoggedStore<S> {
    inner: S,
}

impl<S> LoggedStore<S> {
    /// Wraps `inner` as a logged [`StorageBackend`].
    pub(crate) fn new(inner: S) -> Self {
        Self { inner }
    }
}

impl<S: StorageBackend<Error = io::Error>> StorageBackend for LoggedStore<S> {
    type Error = io::Error;

    fn len(&self) -> io::Result<u64> {
        self.inner.len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        disk_log::record_read_request(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let mut writer = StoreWriter {
            store: &mut self.inner,
            offset,
        };
        disk_log::write_all(&mut writer, offset, bytes)
    }

    fn set_len(&mut self, len: u64) -> io::Result<()> {
        disk_log::set_len_with(len, || self.inner.set_len(len))
    }

    fn sync_data(&mut self) -> io::Result<()> {
        disk_log::synchronize_with(disk_log::Synchronization::Data, || self.inner.sync_data())
    }

    fn sync_all(&mut self) -> io::Result<()> {
        disk_log::synchronize_with(disk_log::Synchronization::All, || self.inner.sync_all())
    }
}

struct StoreWriter<'a, S> {
    store: &'a mut S,
    offset: u64,
}

impl<S: StorageBackend<Error = io::Error>> Write for StoreWriter<'_, S> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.store.write_all_at(self.offset, bytes)?;
        self.offset += bytes.len() as u64;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
