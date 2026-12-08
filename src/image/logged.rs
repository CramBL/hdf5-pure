//! Test-only [`StorageBackend`] wrapper that records operations and injects faults
//! through [`test_util::disk_log`].

use std::io::{self, Write};

use test_util::disk_log;

use super::StorageBackend;

/// A [`StorageBackend`] wrapper that routes reads, writes, resizes, and synchronizations through
/// [`test_util::disk_log`].
pub(crate) struct LoggedStore<S> {
    inner: S,
}

impl<S> LoggedStore<S> {
    /// Wraps `inner` so its reads, writes, resizes, and synchronizations pass through
    /// [`test_util::disk_log`].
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
