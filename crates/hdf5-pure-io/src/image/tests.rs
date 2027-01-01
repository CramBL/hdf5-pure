use alloc::boxed::Box;
use alloc::string::{String, ToString as _};
use alloc::vec::Vec;
use core::cell::RefCell;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, MetadataCacheConfig, PhysicalAddress, Source};
use rstest::rstest;

use super::storage;
use super::{
    BufferedStorage, BufferedWrites, FileImage, InMemoryBackend, StorageBackend, StorageError,
    WriteBuffering,
};

#[test]
fn storage_error_preserves_display_source_and_format_conversion() {
    let format = FormatError::UnexpectedSourceEof {
        expected: 8,
        available: 4,
    };
    let from_format: StorageError<StoreFailure> = format.clone().into();
    assert_eq!(from_format.to_string(), format.to_string());
    assert_eq!(
        from_format.source().unwrap().downcast_ref::<FormatError>(),
        Some(&format)
    );
    assert_eq!(from_format.into_format_error(), format);

    let storage = StoreFailure("flash write rejected");
    let from_storage = StorageError::Backend(storage);
    assert_eq!(from_storage.to_string(), "flash write rejected");
    assert_eq!(
        from_storage
            .source()
            .unwrap()
            .downcast_ref::<StoreFailure>(),
        Some(&storage)
    );
    assert_eq!(
        from_storage.into_format_error(),
        FormatError::Source(String::from("flash write rejected"))
    );
}

#[test]
fn bounded_store_read_separates_bounds_and_backend_errors() {
    let mut backing = RecordingBackend::new(b"abcd");
    let mut buf = [0u8; 4];

    let eof = storage::read_bounded(&backing, 2, 0, &mut buf).unwrap_err();
    assert_eq!(
        eof,
        StorageError::Format(FormatError::UnexpectedSourceEof {
            expected: 4,
            available: 2,
        })
    );

    let overflow = storage::read_bounded(&backing, 4, u64::MAX, &mut buf[..1]).unwrap_err();
    assert_eq!(
        overflow,
        StorageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );

    backing.fail_read = Some(StoreFailure("bus read error"));
    let read_error = storage::read_bounded(&backing, 4, 0, &mut buf).unwrap_err();
    assert_eq!(
        read_error,
        StorageError::Backend(StoreFailure("bus read error"))
    );
}

#[test]
fn buffered_storage_supports_buffered_edits_zeros_and_truncation() {
    let mut image = portable_image(b"abcdefgh");
    image
        .set_write_buffering(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();

    image.write_at(1, b"ZZ").unwrap();
    assert_eq!(image.append(b"ijkl").unwrap(), 8);
    assert_eq!(image.len(), 12);
    assert_eq!(image.read_exact_at(0, 12).unwrap(), b"aZZdefghijkl");
    assert_eq!(image.read_metadata(0, 6).unwrap().as_ref(), b"aZZdef");
    assert_eq!(image.disk_bytes().unwrap(), b"abcdefgh");

    image
        .fill_zeros(FileRange::new(PhysicalAddress::new(4), 2).unwrap())
        .unwrap();
    image
        .fill_zeros(FileRange::new(PhysicalAddress::new(12), 4).unwrap())
        .unwrap();
    assert_eq!(image.len(), 16);
    assert_eq!(
        image.read_exact_at(0, 16).unwrap(),
        b"aZZd\0\0ghijkl\0\0\0\0"
    );

    image.ordering_barrier().unwrap();
    assert_eq!(image.disk_bytes().unwrap(), b"aZZd\0\0ghijkl\0\0\0\0");
    let mut stored = [0u8; 4];
    image.read_disk_at(8, &mut stored).unwrap();
    assert_eq!(&stored, b"ijkl");

    image.truncate(6).unwrap();
    assert_eq!(image.len(), 6);
    assert_eq!(image.read_exact_at(0, 6).unwrap(), b"aZZd\0\0");
    assert_eq!(image.disk_bytes().unwrap(), b"aZZd\0\0");

    image.sync_data().unwrap();
    image.sync_all().unwrap();
}

#[test]
fn buffered_storage_read_metadata_at_uses_overlay_cache_invalidation_and_bounds() {
    let mut image = BufferedStorage::new(
        RecordingBackend::new(b"abcdefgh"),
        8,
        MetadataCacheConfig::new(4096),
    );
    image
        .set_write_buffering(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();
    image.write_at(1, b"ZZ").unwrap();

    assert_eq!(image.read_metadata_at(0, 6).unwrap(), b"aZZdef");
    let after_miss = image.metadata_cache_stats().unwrap();
    assert_eq!(after_miss.misses(), 1);
    assert_eq!(after_miss.hits(), 0);
    assert_eq!(after_miss.invalidations(), 0);

    assert_eq!(image.read_metadata_at(0, 6).unwrap(), b"aZZdef");
    let after_hit = image.metadata_cache_stats().unwrap();
    assert_eq!(after_hit.misses(), 1);
    assert_eq!(after_hit.hits(), 1);
    assert_eq!(after_hit.invalidations(), 0);

    image.write_at(4, b"WW").unwrap();
    assert_eq!(image.read_metadata_at(0, 6).unwrap(), b"aZZdWW");
    let after_invalidation = image.metadata_cache_stats().unwrap();
    assert_eq!(after_invalidation.misses(), 2);
    assert_eq!(after_invalidation.hits(), 1);
    assert_eq!(after_invalidation.invalidations(), 1);

    assert_eq!(
        image.read_metadata_at(6, 4).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 10,
            available: 8,
        }
    );
}

#[test]
fn buffered_writes_preserve_pending_runs_on_storage_errors() {
    let mut store = RecordingBackend::new(b"abcdefgh");
    store.fail_read = Some(StoreFailure("gap read failed"));
    let mut writes = BufferedWrites::new(store, 8);
    writes
        .set_mode(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();
    writes.write_at(0, b"X").unwrap();
    writes.write_at(4, b"Y").unwrap();

    let gap_error = writes.flush().unwrap_err();
    assert_eq!(
        gap_error,
        StorageError::Format(FormatError::Source(String::from("gap read failed")))
    );
    assert_eq!(writes.pending_bytes(), 2);
    assert_eq!(writes.run_len(0), Some(1));
    assert_eq!(writes.store().inner.as_slice(), b"abcdefgh");

    writes.discard_pending_writes();
    assert_eq!(writes.pending_bytes(), 0);

    let mut failing_write = RecordingBackend::new(b"abcdefgh");
    failing_write.fail_write = Some(StoreFailure("write rejected"));
    failing_write.fail_set_len = Some(StoreFailure("resize rejected"));
    failing_write.fail_sync = Some(StoreFailure("sync rejected"));
    let mut writes = BufferedWrites::new(failing_write, 8);
    writes
        .set_mode(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();
    writes.write_at(0, b"ZZ").unwrap();
    assert_eq!(
        writes.set_len(4).unwrap_err(),
        StorageError::Backend(StoreFailure("resize rejected"))
    );
    assert_eq!(writes.pending_bytes(), 2);
    assert_eq!(
        writes.flush().unwrap_err(),
        StorageError::Backend(StoreFailure("write rejected"))
    );
    assert_eq!(writes.pending_bytes(), 2);
    writes.discard_pending_writes();
    assert_eq!(
        writes.sync_data().unwrap_err(),
        StorageError::Backend(StoreFailure("sync rejected"))
    );
    assert_eq!(
        writes.sync_all().unwrap_err(),
        StorageError::Backend(StoreFailure("sync rejected"))
    );
}

#[test]
fn discard_operation_writes_clears_operation_mode_and_retains_session_mode() {
    let mut writes = BufferedWrites::new(RecordingBackend::new(b"abcdefgh"), 8);
    writes
        .set_mode(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();
    writes.write_at(0, b"XY").unwrap();
    assert_eq!(writes.pending_bytes(), 2);
    writes.discard_operation_writes();
    assert_eq!(writes.pending_bytes(), 0);
    assert_eq!(writes.store().inner.as_slice(), b"abcdefgh");

    writes
        .set_mode(WriteBuffering::Session {
            page_size: 16,
            max_bytes: 128,
        })
        .unwrap();
    writes.write_at(2, b"ZW").unwrap();
    assert_eq!(writes.pending_bytes(), 2);
    writes.discard_operation_writes();
    assert_eq!(writes.pending_bytes(), 2);
    writes.flush().unwrap();
    assert_eq!(writes.store().inner.as_slice(), b"abZWefgh");
}

#[test]
fn buffered_writes_coalesce_same_page_runs_and_preserve_clean_gaps() {
    let initial: Vec<u8> = (0u8..64).collect();
    let mut writes = BufferedWrites::new(RecordingBackend::new(&initial), 64);
    writes
        .set_mode(WriteBuffering::Session {
            page_size: 32,
            max_bytes: 128,
        })
        .unwrap();
    writes.write_at(2, b"AA").unwrap();
    writes.write_at(10, b"BB").unwrap();
    writes.write_at(40, b"CC").unwrap();
    writes.ordering_barrier().unwrap();
    assert_eq!(writes.pending_bytes(), 6);
    assert_eq!(writes.disk_bytes().unwrap(), initial);
    writes.store().read_ranges.borrow_mut().clear();

    writes.flush().unwrap();
    assert_eq!(writes.pending_bytes(), 0);
    assert_eq!(writes.store().read_ranges.borrow().as_slice(), [(4, 6)]);
    assert_eq!(writes.store().write_ranges.as_slice(), [(2, 10), (40, 2)]);
    writes.sync_data().unwrap();
    writes.sync_all().unwrap();
    assert_eq!(writes.store().sync_data_calls, 1);
    assert_eq!(writes.store().sync_all_calls, 1);
    let mut expected = initial;
    expected[2..4].copy_from_slice(b"AA");
    expected[10..12].copy_from_slice(b"BB");
    expected[40..42].copy_from_slice(b"CC");
    assert_eq!(writes.disk_bytes().unwrap(), expected);
}

#[rstest]
#[case::past_end(5, b"ZZ", FormatError::UnexpectedSourceEof { expected: 7, available: 6 })]
#[case::overflow(u64::MAX, b"Z", FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
fn buffered_storage_rejects_out_of_bounds_write_at(
    #[case] offset: u64,
    #[case] bytes: &[u8],
    #[case] expected: FormatError,
) {
    let mut image = portable_image(b"abcdef");
    assert_eq!(
        image.write_at(offset, bytes).unwrap_err(),
        StorageError::Format(expected)
    );
    assert_eq!(image.len(), 6);
    assert_eq!(image.read_exact_at(0, 6).unwrap(), b"abcdef");
    assert_eq!(image.disk_bytes().unwrap(), b"abcdef");
}

#[test]
fn buffered_storage_rejects_truncation_past_end() {
    let mut image = portable_image(b"abcdef");
    assert_eq!(
        image.truncate(7).unwrap_err(),
        StorageError::Format(FormatError::UnexpectedSourceEof {
            expected: 7,
            available: 6,
        })
    );
    assert_eq!(image.len(), 6);
    assert_eq!(image.read_exact_at(0, 6).unwrap(), b"abcdef");
    assert_eq!(image.disk_bytes().unwrap(), b"abcdef");
}

#[test]
fn buffered_storage_append_rejects_length_overflow() {
    let mut image = BufferedStorage::new(
        RecordingBackend::new(b""),
        u64::MAX,
        MetadataCacheConfig::disabled(),
    );
    assert_eq!(
        image.append(b"Z").unwrap_err(),
        StorageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );
    assert_eq!(image.len(), u64::MAX);
}

#[test]
fn buffered_writes_reject_overflowing_offsets_and_clamp_overlay() {
    let mut unbuffered = BufferedWrites::new(RecordingBackend::new(b"abcd"), 4);
    assert_eq!(
        unbuffered.write_at(u64::MAX, b"Z").unwrap_err(),
        StorageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );
    assert!(unbuffered.store().write_ranges.is_empty());

    let mut buffered = BufferedWrites::new(RecordingBackend::new(b"abcd"), 4);
    buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 64,
        })
        .unwrap();
    assert_eq!(
        buffered.write_at(u64::MAX, b"Z").unwrap_err(),
        StorageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );
    assert_eq!(buffered.pending_bytes(), 0);

    buffered.write_at(u64::MAX - 2, b"XY").unwrap();
    let mut buf = *b"0123";
    buffered.overlay(u64::MAX - 2, &mut buf);
    assert_eq!(&buf, b"XY23");
    buffered.discard_pending_writes();
}

#[test]
fn buffered_write_overlapping_later_run_preserves_trailing_bytes() {
    let mut buffered = BufferedWrites::new(InMemoryBackend::from_vec(vec![0u8; 64]), 64);
    buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 4096,
            max_bytes: 4096,
        })
        .unwrap();
    buffered.write_at(10, &[0xAAu8; 20]).unwrap();
    buffered.write_at(5, &[0xBBu8; 10]).unwrap();
    assert_eq!(buffered.run_len(5), Some(25));
    assert_eq!(buffered.pending_bytes(), 25);
    buffered.flush().unwrap();
    assert_eq!(&buffered.store().as_slice()[5..15], &[0xBBu8; 10]);
    assert_eq!(&buffered.store().as_slice()[15..30], &[0xAAu8; 15]);
}

fn portable_image(initial: &[u8]) -> Box<dyn FileImage<Error = StoreFailure>> {
    let store = RecordingBackend::new(initial);
    Box::new(BufferedStorage::new(
        store,
        initial.len() as u64,
        MetadataCacheConfig::new(4096),
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StoreFailure(&'static str);

impl fmt::Display for StoreFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl CoreError for StoreFailure {}

struct RecordingBackend {
    inner: InMemoryBackend,
    fail_read: Option<StoreFailure>,
    fail_write: Option<StoreFailure>,
    fail_set_len: Option<StoreFailure>,
    fail_sync: Option<StoreFailure>,
    read_ranges: RefCell<Vec<(u64, usize)>>,
    write_ranges: Vec<(u64, usize)>,
    sync_data_calls: usize,
    sync_all_calls: usize,
}

impl RecordingBackend {
    fn new(initial: &[u8]) -> Self {
        Self {
            inner: InMemoryBackend::from_vec(initial.to_vec()),
            fail_read: None,
            fail_write: None,
            fail_set_len: None,
            fail_sync: None,
            read_ranges: RefCell::new(Vec::new()),
            write_ranges: Vec::new(),
            sync_data_calls: 0,
            sync_all_calls: 0,
        }
    }
}

impl StorageBackend for RecordingBackend {
    type Error = StoreFailure;

    fn len(&self) -> Result<u64, StoreFailure> {
        Ok(Source::len(&self.inner))
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), StoreFailure> {
        self.read_ranges.borrow_mut().push((offset, buf.len()));
        if let Some(error) = self.fail_read {
            return Err(error);
        }
        StorageBackend::read_exact_at(&self.inner, offset, buf)
            .map_err(|_error| StoreFailure("memory backend read failed"))
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_write {
            return Err(error);
        }
        self.inner
            .write_all_at(offset, bytes)
            .map_err(|_error| StoreFailure("memory backend write failed"))?;
        self.write_ranges.push((offset, bytes.len()));
        Ok(())
    }

    fn set_len(&mut self, len: u64) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_set_len {
            return Err(error);
        }
        self.inner
            .set_len(len)
            .map_err(|_error| StoreFailure("memory backend resize failed"))
    }

    fn sync_data(&mut self) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_sync {
            return Err(error);
        }
        self.inner
            .sync_data()
            .map_err(|_error| StoreFailure("memory backend sync_data failed"))?;
        self.sync_data_calls += 1;
        Ok(())
    }

    fn sync_all(&mut self) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_sync {
            return Err(error);
        }
        self.inner
            .sync_all()
            .map_err(|_error| StoreFailure("memory backend sync_all failed"))?;
        self.sync_all_calls += 1;
        Ok(())
    }
}
