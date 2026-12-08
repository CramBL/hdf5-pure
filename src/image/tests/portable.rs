use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, MetadataCacheConfig, PhysicalAddress, Source};
use rstest::rstest;

use super::super::store;
use super::super::{
    BufferedWrites, ByteStore, FileImage, HandleImage, ImageError, MirrorImage, WriteBuffering,
};

#[test]
fn image_error_preserves_display_source_and_format_conversion() {
    let format = FormatError::UnexpectedSourceEof {
        expected: 8,
        available: 4,
    };
    let from_format: ImageError<StoreFailure> = format.clone().into();
    assert_eq!(from_format.to_string(), format.to_string());
    assert_eq!(
        from_format.source().unwrap().downcast_ref::<FormatError>(),
        Some(&format)
    );
    assert_eq!(from_format.into_format_error(), format);

    let storage = StoreFailure("flash write rejected");
    let from_storage = ImageError::Storage(storage);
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
    let mut backing = MemoryStore::new(b"abcd");
    let mut buf = [0u8; 4];

    let eof = store::read_bounded(&backing, 2, 0, &mut buf).unwrap_err();
    assert_eq!(
        eof,
        ImageError::Format(FormatError::UnexpectedSourceEof {
            expected: 4,
            available: 2,
        })
    );

    let overflow = store::read_bounded(&backing, 4, u64::MAX, &mut buf[..1]).unwrap_err();
    assert_eq!(
        overflow,
        ImageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );

    backing.fail_read = Some(StoreFailure("bus read error"));
    let read_error = store::read_bounded(&backing, 4, 0, &mut buf).unwrap_err();
    assert_eq!(
        read_error,
        ImageError::Storage(StoreFailure("bus read error"))
    );
}

#[rstest]
#[case::handle(Backing::Handle)]
#[case::mirror(Backing::Mirror)]
fn portable_images_support_buffered_edits_zeros_and_truncation(#[case] backing: Backing) {
    let mut image = portable_image(b"abcdefgh", backing);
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
    assert_eq!(
        image.as_slice(),
        matches!(backing, Backing::Mirror).then_some(&b"aZZd\0\0"[..])
    );
}

#[test]
fn buffered_writes_on_memory_store_preserve_pending_runs_on_storage_errors() {
    let mut store = MemoryStore::new(b"abcdefgh");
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
        ImageError::Format(FormatError::Source(String::from("gap read failed")))
    );
    assert_eq!(writes.pending_bytes(), 2);
    assert_eq!(writes.run_len(0), Some(1));
    assert_eq!(writes.store().bytes.as_slice(), b"abcdefgh");

    writes.discard_pending_writes();
    assert_eq!(writes.pending_bytes(), 0);

    let mut failing_write = MemoryStore::new(b"abcdefgh");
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
        ImageError::Storage(StoreFailure("resize rejected"))
    );
    assert_eq!(writes.pending_bytes(), 2);
    assert_eq!(
        writes.flush().unwrap_err(),
        ImageError::Storage(StoreFailure("write rejected"))
    );
    assert_eq!(writes.pending_bytes(), 2);
    writes.discard_pending_writes();
    assert_eq!(
        writes.sync_data().unwrap_err(),
        ImageError::Storage(StoreFailure("sync rejected"))
    );
    assert_eq!(
        writes.sync_all().unwrap_err(),
        ImageError::Storage(StoreFailure("sync rejected"))
    );
}

#[test]
fn buffered_writes_coalesce_same_page_runs_and_preserve_clean_gaps() {
    let initial: Vec<u8> = (0u8..64).collect();
    let mut writes = BufferedWrites::new(MemoryStore::new(&initial), 64);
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
fn portable_images_reject_out_of_bounds_write_at(
    #[case] offset: u64,
    #[case] bytes: &[u8],
    #[case] expected: FormatError,
    #[values(Backing::Handle, Backing::Mirror)] backing: Backing,
) {
    let mut image = portable_image(b"abcdef", backing);
    assert_eq!(
        image.write_at(offset, bytes).unwrap_err(),
        ImageError::Format(expected)
    );
    assert_eq!(image.len(), 6);
    assert_eq!(image.read_exact_at(0, 6).unwrap(), b"abcdef");
    assert_eq!(image.disk_bytes().unwrap(), b"abcdef");
}

#[rstest]
#[case::handle(Backing::Handle)]
#[case::mirror(Backing::Mirror)]
fn portable_images_reject_truncation_past_end(#[case] backing: Backing) {
    let mut image = portable_image(b"abcdef", backing);
    assert_eq!(
        image.truncate(7).unwrap_err(),
        ImageError::Format(FormatError::UnexpectedSourceEof {
            expected: 7,
            available: 6,
        })
    );
    assert_eq!(image.len(), 6);
    assert_eq!(image.read_exact_at(0, 6).unwrap(), b"abcdef");
    assert_eq!(image.disk_bytes().unwrap(), b"abcdef");
}

#[test]
fn handle_image_append_rejects_length_overflow() {
    let mut image = HandleImage::new(
        MemoryStore::new(b""),
        u64::MAX,
        MetadataCacheConfig::disabled(),
    );
    assert_eq!(
        image.append(b"Z").unwrap_err(),
        ImageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );
    assert_eq!(image.len(), u64::MAX);
}

#[test]
fn buffered_writes_reject_overflowing_offsets_and_clamp_overlay() {
    let mut unbuffered = BufferedWrites::new(MemoryStore::new(b"abcd"), 4);
    assert_eq!(
        unbuffered.write_at(u64::MAX, b"Z").unwrap_err(),
        ImageError::Format(FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        })
    );
    assert!(unbuffered.store().write_ranges.is_empty());

    let mut buffered = BufferedWrites::new(MemoryStore::new(b"abcd"), 4);
    buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 16,
            max_bytes: 64,
        })
        .unwrap();
    assert_eq!(
        buffered.write_at(u64::MAX, b"Z").unwrap_err(),
        ImageError::Format(FormatError::OffsetOverflow {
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

fn portable_image(initial: &[u8], backing: Backing) -> Box<dyn FileImage<Error = StoreFailure>> {
    let store = MemoryStore::new(initial);
    match backing {
        Backing::Handle => Box::new(HandleImage::new(
            store,
            initial.len() as u64,
            MetadataCacheConfig::new(4096),
        )),
        Backing::Mirror => Box::new(MirrorImage::new(store, initial.to_vec())),
    }
}

#[derive(Clone, Copy, Debug)]
enum Backing {
    Handle,
    Mirror,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StoreFailure(&'static str);

impl fmt::Display for StoreFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl CoreError for StoreFailure {}

struct MemoryStore {
    bytes: Vec<u8>,
    fail_read: Option<StoreFailure>,
    fail_write: Option<StoreFailure>,
    fail_set_len: Option<StoreFailure>,
    fail_sync: Option<StoreFailure>,
    read_ranges: RefCell<Vec<(u64, usize)>>,
    write_ranges: Vec<(u64, usize)>,
    sync_data_calls: usize,
    sync_all_calls: usize,
}

impl MemoryStore {
    fn new(initial: &[u8]) -> Self {
        Self {
            bytes: initial.to_vec(),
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

impl ByteStore for MemoryStore {
    type Error = StoreFailure;

    fn len(&self) -> Result<u64, StoreFailure> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), StoreFailure> {
        self.read_ranges.borrow_mut().push((offset, buf.len()));
        if let Some(error) = self.fail_read {
            return Err(error);
        }
        let start =
            usize::try_from(offset).map_err(|_error| StoreFailure("offset exceeds usize"))?;
        let end = start
            .checked_add(buf.len())
            .ok_or(StoreFailure("read end overflows usize"))?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(StoreFailure("unexpected end of memory store"))?;
        buf.copy_from_slice(slice);
        Ok(())
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_write {
            return Err(error);
        }
        let start =
            usize::try_from(offset).map_err(|_error| StoreFailure("offset exceeds usize"))?;
        let end = start
            .checked_add(bytes.len())
            .ok_or(StoreFailure("write end overflows usize"))?;
        if end > self.bytes.len() {
            self.bytes.resize(end, 0);
        }
        self.bytes[start..end].copy_from_slice(bytes);
        self.write_ranges.push((offset, bytes.len()));
        Ok(())
    }

    fn set_len(&mut self, len: u64) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_set_len {
            return Err(error);
        }
        let len = usize::try_from(len).map_err(|_error| StoreFailure("length exceeds usize"))?;
        self.bytes.resize(len, 0);
        Ok(())
    }

    fn sync_data(&mut self) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_sync {
            return Err(error);
        }
        self.sync_data_calls += 1;
        Ok(())
    }

    fn sync_all(&mut self) -> Result<(), StoreFailure> {
        if let Some(error) = self.fail_sync {
            return Err(error);
        }
        self.sync_all_calls += 1;
        Ok(())
    }
}
