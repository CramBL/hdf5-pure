use std::fs;
use std::io::{Error as IoError, ErrorKind, Read, Write};
use std::num::NonZeroU64;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_io::__private as image_io;
use rstest::rstest;
use test_util::disk_log;
use test_util::values::{GOLDEN_RATIO_SEED, Xorshift64};

use super::super::{
    BorrowedHandle, BufferedWrites, ByteStore, FileImage, HandleImage, ImageError, LoggedStore,
    MirrorImage, OsFile, PersistedHandle, SourceOnlyImage, WriteBuffering,
};
use crate::address::{AddressMap, ImageFormat};
use crate::convert::Narrow;
use crate::error::{Error, FormatError};
use crate::free_sections;
use crate::source::{MetadataCacheConfig, Source};

#[rstest::rstest]
#[case::actual_short_read(4, 4)]
#[case::known_short_source(0, 4)]
fn handle_acquisition_distinguishes_source_bounds_and_io(
    #[case] recorded_length: u64,
    #[case] read_length: usize,
) {
    use std::error::Error as StdError;

    let path = test_util::temp::temp_path("source.h5");
    fs::write(&path, []).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let error = Error::from(
        image_io::read_bounded(&file, recorded_length, 0, &mut vec![0; read_length]).unwrap_err(),
    );
    if recorded_length == 0 {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = error
        else {
            panic!("{error:?}");
        };
        assert_eq!((expected, available), (4, 0));
    } else {
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}

#[rstest::rstest]
#[case::probe(true)]
#[case::manager(false)]
fn opening_sources_preserve_read_failures(
    #[case] probe: bool,
    #[values(0, 4)] recorded_length: u64,
) {
    use std::error::Error as StdError;

    use hdf5_pure_core::PhysicalAddress;

    let path = test_util::temp::temp_path("truncated.h5");
    fs::write(&path, []).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let source = BorrowedHandle::new(&file, recorded_length);
    let error = if probe {
        source.finish(source.read_exact_at(0, 4).map_err(Error::from))
    } else {
        free_sections::PersistedManagerSource::read(
            &PersistedHandle::from_borrowed(&source),
            FileRange::new(PhysicalAddress::new(0), 4).unwrap(),
        )
    }
    .unwrap_err();
    if recorded_length == 0 {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = error
        else {
            panic!("{error:?}");
        };
        assert_eq!((expected, available), (4, 0));
    } else {
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}

#[rstest::rstest]
#[case::header(ManagerRead::Header)]
#[case::section_list(ManagerRead::SectionList)]
#[case::unused_capacity(ManagerRead::Allocation)]
fn completed_manager_acquisition_preserves_context_and_io(#[case] read: ManagerRead) {
    use std::error::Error as StdError;

    use hdf5_pure_core::__private::FileSpaceInfoFields;
    use hdf5_pure_format::__private as format;

    use crate::BaseAddress;
    use crate::DecodedStoredAddress;
    use crate::FileSpacePageSize;
    use crate::FileSpaceStrategy;
    use crate::StoredAddress;
    use crate::address::BaseAddressExt;
    use crate::address::StoredAddressExt;
    use crate::free_sections::PersistedManagerSet;

    let widths = format::FormatWidths::from_sizes(8, 8).unwrap();
    let (actual_len, recorded_len, list) = match read {
        ManagerRead::Header => (0, 1024, None),
        ManagerRead::SectionList => (146, 1024, Some(146)),
        ManagerRead::Allocation => (181, 181, Some(146)),
    };
    let (mut header, sections) = test_util::free_space::raw_manager_eight(64, 146, &[(256, 32)]);
    if matches!(read, ManagerRead::Allocation) {
        header[70..78].copy_from_slice(&128u64.to_le_bytes());
        test_util::checksum::restamp(&mut header, 0, 82);
    }
    let mut bytes = vec![0; 181];
    bytes[64..146].copy_from_slice(&header);
    bytes[146..181].copy_from_slice(&sections);
    bytes.truncate(actual_len);
    let path = test_util::temp::temp_path("acquisition.h5");
    fs::write(&path, bytes).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let source = BorrowedHandle::new(&file, recorded_len);
    let info = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        page_size: FileSpacePageSize::default(),
        page_end_meta_threshold: 0,
        eoa_pre_fsm: None,
        manager_addrs: vec![DecodedStoredAddress::Defined(StoredAddress::new(64))],
    }
    .build();
    let error = PersistedManagerSet::read(
        &PersistedHandle::from_borrowed(&source),
        ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        1024,
        &info,
    )
    .unwrap_err();
    let Error::PersistedFreeSpace {
        manager_slot,
        header_address,
        section_list_address,
        section,
        source: cause,
    } = &error
    else {
        panic!("{error:?}")
    };
    assert_eq!(
        (
            *manager_slot,
            *header_address,
            *section_list_address,
            *section
        ),
        (
            0,
            StoredAddress::new(64),
            list.map(StoredAddress::new),
            None
        )
    );
    if matches!(read, ManagerRead::Allocation) {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = **cause
        else {
            panic!("{cause:?}")
        };
        assert_eq!((expected, available), (274, 181));
    } else {
        let io = error
            .source()
            .unwrap()
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(io.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}

enum ManagerRead {
    Allocation,
    Header,
    SectionList,
}

/// The two backings [`FileImage`] exists to make interchangeable. Every case
/// below runs against both, because a primitive that holds for one and not
/// the other is exactly the divergence this seam would otherwise hide.
#[derive(Clone, Copy, Debug)]
enum Backing {
    Mirror,
    Handle,
}

const BACKINGS: [Backing; 2] = [Backing::Mirror, Backing::Handle];

/// Open a fresh file holding `initial`, wrapped in `backing`. The handle image
/// caches metadata reads, so the cache stays active.
fn image(
    dir: &std::path::Path,
    initial: &[u8],
    backing: Backing,
) -> (std::path::PathBuf, Box<dyn FileImage<Error = IoError>>) {
    let path = dir.join(std::format!("{backing:?}.bin"));
    std::fs::write(&path, initial).unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let store = LoggedStore::new(OsFile::new(handle));
    let img: Box<dyn FileImage<Error = IoError>> = match backing {
        Backing::Mirror => Box::new(MirrorImage::new(store, initial.to_vec())),
        Backing::Handle => Box::new(HandleImage::new(
            store,
            initial.len() as u64,
            MetadataCacheConfig::new(64 * 1024),
        )),
    };
    (path, img)
}

/// The whole image read back through [`Source`], which is the interface
/// every parser above this layer uses.
fn bytes(img: &dyn FileImage<Error = IoError>) -> Vec<u8> {
    let mut buf = vec![0u8; img.len().to_usize().unwrap()];
    img.read_at(0, &mut buf).unwrap();
    buf
}

/// The invariant the layer exists to hold: after any primitive, what the
/// image reports and what is on disk agree. A primitive that updates only
/// one side is the defect that would otherwise surface as a corrupt file
/// much later.
fn assert_in_sync(path: &std::path::Path, img: &dyn FileImage<Error = IoError>, backing: Backing) {
    let on_disk = std::fs::read(path).unwrap();
    assert_eq!(
        img.len(),
        on_disk.len() as u64,
        "{backing:?}: end-of-file disagrees with the file"
    );
    assert_eq!(
        bytes(img),
        on_disk,
        "{backing:?}: reads disagree with the file"
    );
    if let Some(slice) = img.as_slice() {
        assert_eq!(
            slice,
            &on_disk[..],
            "{backing:?}: the slice disagrees with the file"
        );
    }
}

#[test]
fn append_returns_the_pre_append_end_and_extends_by_exactly_the_length() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = image(dir.path(), b"abcd", backing);

        let addr = img.append(b"XYZ").unwrap();

        assert_eq!(addr, 4, "{backing:?}: append must report where it wrote");
        assert_eq!(
            img.len(),
            7,
            "{backing:?}: append must extend len by exactly bytes.len()"
        );
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

#[test]
fn write_at_overwrites_both_sides_in_place() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = image(dir.path(), b"abcdef", backing);

        img.write_at(2, b"ZZ").unwrap();

        assert_eq!(bytes(img.as_ref()), b"abZZef");
        assert_eq!(
            img.len(),
            6,
            "{backing:?}: an in-place write must not move end-of-file"
        );
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

#[rstest::rstest]
#[case::past_extent(5, b"zz", FormatError::UnexpectedSourceEof { expected: 7, available: 6 })]
#[case::large_offset(4_294_967_536, b"zz", FormatError::UnexpectedSourceEof { expected: 4_294_967_538, available: 6 })]
#[case::overflow(u64::MAX, b"z", FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
fn rejected_handle_writes_preserve_the_image(
    #[case] offset: u64,
    #[case] data: &[u8],
    #[case] expected: FormatError,
) {
    let dir = tempfile::tempdir().unwrap();
    let (path, mut img) = image(dir.path(), b"abcdef", Backing::Handle);
    let error = img.write_at(offset, data).unwrap_err();
    let ImageError::Format(actual) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(actual, expected);
    assert_eq!(img.len(), 6);
    assert_eq!(bytes(img.as_ref()), b"abcdef");
    drop(img);
    assert_eq!(fs::metadata(&path).unwrap().len(), 6);
    assert_eq!(fs::read(path).unwrap(), b"abcdef");
}

#[test]
fn truncate_shrinks_both_sides() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = image(dir.path(), b"abcdef", backing);

        img.truncate(2).unwrap();

        assert_eq!(bytes(img.as_ref()), b"ab");
        assert_eq!(img.len(), 2, "{backing:?}");
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// A write following a truncate must land at the shortened end-of-file, not
/// wherever the previous operation left the handle's cursor.
#[test]
fn append_after_truncate_lands_at_the_new_end() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = image(dir.path(), b"abcdef", backing);

        img.truncate(3).unwrap();
        let addr = img.append(b"Z").unwrap();

        assert_eq!(addr, 3, "{backing:?}");
        assert_eq!(bytes(img.as_ref()), b"abcZ");
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// Reads go through `Source`, so they must observe writes immediately because
/// the engine plans its next edit against bytes it just wrote.
#[test]
fn reads_observe_writes_immediately() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (_path, mut img) = image(dir.path(), b"abcdef", backing);
        img.write_at(0, b"ZY").unwrap();
        img.append(b"!").unwrap();

        let mut buf = [0u8; 3];
        img.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"ZYc", "{backing:?}");
        img.read_at(6, &mut buf[..1]).unwrap();
        assert_eq!(buf[0], b'!', "{backing:?}");
    }
}

/// The same, through the *cached* read path: a metadata read taken before a
/// write must not survive it. This is the handle image's own hazard, since the
/// mirror has no cache to go stale, but it runs on both so the case is
/// stated once.
#[test]
fn cached_reads_observe_writes_immediately() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (_path, mut img) = image(dir.path(), b"abcdef", backing);

        assert_eq!(img.read_metadata_at(0, 4).unwrap(), b"abcd", "{backing:?}");
        img.write_at(1, b"ZZ").unwrap();

        assert_eq!(
            img.read_metadata_at(0, 4).unwrap(),
            b"aZZd",
            "{backing:?}: a cached read outlived the write that overwrote it"
        );
    }
}

#[rstest::rstest]
#[case::immediate(WriteBuffering::Unbuffered)]
#[case::gathered(GATHERED)]
fn shared_handle_metadata_owners_survive_writes_and_cache_invalidation(
    #[case] buffering: WriteBuffering,
) {
    let path = test_util::temp::temp_path("shared-metadata.bin");
    std::fs::write(&path, b"abcdefgh").unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut image = HandleImage::new(OsFile::new(handle), 8, MetadataCacheConfig::new(8));
    image.set_write_buffering(buffering).unwrap();
    let before = image.read_metadata(0, 4).unwrap().shared().unwrap();
    let untouched = image.read_metadata(4, 4).unwrap().shared().unwrap();
    let warm = image.read_metadata(0, 4).unwrap();
    assert_eq!(warm.as_ptr(), before.as_ptr());
    assert_eq!(warm.as_ref(), b"abcd");
    drop(warm);
    image.write_at(1, b"ZZ").unwrap();
    let after = image.read_metadata(0, 4).unwrap().shared().unwrap();
    assert_eq!(after.as_ref(), b"aZZd");
    assert_ne!(after.as_ptr(), before.as_ptr());
    assert_eq!(before.as_ref(), b"abcd");
    let still_cached = image.read_metadata(4, 4).unwrap();
    assert_eq!(still_cached.as_ref(), b"efgh");
    assert_eq!(still_cached.as_ptr(), untouched.as_ptr());
    drop(still_cached);
    let stats = image.metadata_cache_stats().unwrap();
    assert_eq!(
        (
            stats.hits(),
            stats.misses(),
            stats.invalidations(),
            stats.entries(),
            stats.bytes(),
        ),
        (2, 3, 1, 2, 8)
    );
    image.truncate(4).unwrap();
    image.append(b"WXYZ").unwrap();
    let replaced = image.read_metadata(4, 4).unwrap().shared().unwrap();
    assert_eq!(replaced.as_ref(), b"WXYZ");
    assert_ne!(replaced.as_ptr(), untouched.as_ptr());
    assert_eq!(untouched.as_ref(), b"efgh");
    assert_eq!(image.metadata_cache_stats().unwrap().invalidations(), 2);
    image.ordering_barrier().unwrap();
    drop(image);
    assert_eq!(std::fs::read(&path).unwrap(), b"aZZdWXYZ");
    assert_eq!(before.as_ref(), b"abcd");
    assert_eq!(after.as_ref(), b"aZZd");
    assert_eq!(untouched.as_ref(), b"efgh");
    assert_eq!(replaced.as_ref(), b"WXYZ");
}

/// Truncate makes a range unreadable, a later append reuses those addresses,
/// and a read cached before the truncate must not resurface.
///
/// What this pins is `truncate`'s invalidation, not `append`'s: for an image
/// that rejects reads past end-of-file the two overlap, and deleting the call
/// in `append` leaves this green. See the trait's `append` contract for why
/// the call stays anyway.
#[test]
fn a_cached_read_does_not_survive_being_truncated_and_appended_over() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (_path, mut img) = image(dir.path(), b"abcdef", backing);

        assert_eq!(img.read_metadata_at(4, 2).unwrap(), b"ef", "{backing:?}");
        img.truncate(4).unwrap();
        img.append(b"ZZ").unwrap();

        assert_eq!(
            img.read_metadata_at(4, 2).unwrap(),
            b"ZZ",
            "{backing:?}: a read cached before the truncate survived the append"
        );
    }
}

#[rstest]
fn reads_past_end_of_file_are_refused(
    #[values(Backing::Mirror, Backing::Handle)] backing: Backing,
) {
    let dir = tempfile::tempdir().unwrap();
    let (_path, img) = image(dir.path(), b"abcd", backing);
    let mut buf = [0u8; 2];
    assert_eq!(
        img.read_at(3, &mut buf).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4
        }
    );
}

/// A 64-byte page, so a test can put two writes in one page or in two
/// without writing kilobytes to say so.
const PAGE: u64 = 64;

/// Gather writes for the duration of one operation, at [`PAGE`].
const GATHERED: WriteBuffering = WriteBuffering::Operation {
    page_size: PAGE,
    max_bytes: 4096,
};

/// An image over `initial`, gathering its writes under `mode`.
fn gathering(
    dir: &std::path::Path,
    initial: &[u8],
    backing: Backing,
    mode: WriteBuffering,
) -> (std::path::PathBuf, Box<dyn FileImage<Error = IoError>>) {
    gathering_named(dir, "g", initial, backing, mode)
}

/// The same, under a caller-chosen name. A test that holds two images at once
/// needs it: [`image`] derives its file name from the backing alone, so two of them
/// would share a path, and the first, still alive and still flushing on drop,
/// would be writing into a file the second had truncated.
fn gathering_named(
    dir: &std::path::Path,
    name: &str,
    initial: &[u8],
    backing: Backing,
    mode: WriteBuffering,
) -> (std::path::PathBuf, Box<dyn FileImage<Error = IoError>>) {
    let path = dir.join(std::format!("{name}_{backing:?}.bin"));
    std::fs::write(&path, initial).unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let store = LoggedStore::new(OsFile::new(handle));
    let mut img: Box<dyn FileImage<Error = IoError>> = match backing {
        Backing::Mirror => Box::new(MirrorImage::new(store, initial.to_vec())),
        Backing::Handle => Box::new(HandleImage::new(
            store,
            initial.len() as u64,
            MetadataCacheConfig::new(64 * 1024),
        )),
    };
    img.set_write_buffering(mode).unwrap();
    (path, img)
}

/// The engine plans its next edit against bytes it just wrote, so a gathered
/// write has to read back through the image even while the file still holds
/// the old ones. That divide is the whole hazard the gathering introduces,
/// and it runs on both backings because they serve buffered reads differently:
/// the mirror is already current, and the handle image overlays pending writes.
#[test]
fn a_gathered_write_reads_back_before_it_reaches_the_file() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdef", backing, GATHERED);

        img.write_at(1, b"ZZ").unwrap();
        img.append(b"gh").unwrap();

        assert_eq!(bytes(img.as_ref()), b"aZZdefgh", "{backing:?}");
        assert_eq!(
            img.read_metadata_at(0, 4).unwrap(),
            b"aZZd",
            "{backing:?}: the cached read path must see it too"
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"abcdef",
            "{backing:?}: nothing was to be issued yet"
        );

        // A read that *starts inside* a pending run, not at or before it.
        // The overlay has to walk back to the run covering the window's
        // first byte. Starting the walk at the window would miss it, and the
        // reader would get the stale byte off the disk.
        let mut inner = [0u8; 1];
        img.read_at(2, &mut inner).unwrap();
        assert_eq!(
            &inner, b"Z",
            "{backing:?}: a read starting inside a pending run missed it"
        );

        img.ordering_barrier().unwrap();
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// Two writes into one page cost one write. The same two, one page apart,
/// cost two. The join reads the clean bytes between them back, so it must
/// leave them alone. Otherwise, "one write per page" would write zeros over
/// a neighbor.
#[test]
fn writes_sharing_a_page_are_issued_as_one() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let initial: Vec<u8> = (0..PAGE as u8 * 3).collect();

        let (path, mut img) = gathering_named(dir.path(), "one_page", &initial, backing, GATHERED);
        disk_log::start_write_ranges(1);
        img.write_at(2, b"XX").unwrap();
        img.write_at(40, b"YY").unwrap();
        img.ordering_barrier().unwrap();
        assert_eq!(
            disk_log::take_write_ranges(),
            [(2, 40)],
            "{backing:?}: two writes in one page are one write"
        );
        let mut want = initial.clone();
        want[2..4].copy_from_slice(b"XX");
        want[40..42].copy_from_slice(b"YY");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            want,
            "{backing:?}: joining two runs must not disturb the bytes between them"
        );

        let (path2, mut img2) =
            gathering_named(dir.path(), "two_pages", &initial, backing, GATHERED);
        disk_log::start_write_ranges(2);
        img2.write_at(2, b"XX").unwrap();
        img2.write_at(2 + PAGE, b"YY").unwrap();
        img2.ordering_barrier().unwrap();
        assert_eq!(
            disk_log::take_write_ranges(),
            [(2, 2), (2 + PAGE, 2)],
            "{backing:?}: two writes a page apart stay two"
        );
        let mut want2 = initial.clone();
        want2[2..4].copy_from_slice(b"XX");
        want2[PAGE as usize + 2..PAGE as usize + 4].copy_from_slice(b"YY");
        assert_eq!(std::fs::read(&path2).unwrap(), want2, "{backing:?}");
    }
}

/// A write over a gathered one replaces it without racing it to the
/// file: the superblock is rewritten twice within one in-place append, and
/// the second is the one that must land.
#[test]
fn a_later_write_wins_over_the_gathered_one_it_covers() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdefgh", backing, GATHERED);

        img.write_at(2, b"1111").unwrap();
        img.write_at(3, b"22").unwrap();
        img.ordering_barrier().unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"ab1221gh", "{backing:?}");
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// Every durability barrier drains first, so what an `fsync` forces is
/// everything written up to it. A barrier that synced around the gathered
/// bytes would report a commit durable while it sat in this process.
#[test]
fn a_barrier_issues_what_was_gathered() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdef", backing, GATHERED);
        img.write_at(0, b"Z").unwrap();
        img.sync_data().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"Zbcdef", "{backing:?}");

        img.write_at(1, b"Y").unwrap();
        img.sync_all().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"ZYcdef", "{backing:?}");
    }
}

/// Truncation drops the gathered bytes it puts past end-of-file *without
/// issuing them*, and keeps the ones below the cut.
///
/// The result alone cannot say this: writing a doomed run and then cutting it
/// off leaves the same file, which is why the count is asserted. What it buys
/// is real: a commit that appends and then trims can otherwise write out
/// every byte it is about to discard, which is the write amplification this
/// whole layer exists to remove.
#[test]
fn truncate_discards_the_gathered_bytes_past_the_cut_rather_than_writing_them() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdefgh", backing, GATHERED);

        img.append(&[9u8; 200]).unwrap();
        disk_log::start_write_ranges(0);
        img.truncate(8).unwrap();

        assert!(
            disk_log::take_write_ranges().is_empty(),
            "{backing:?}: bytes about to stop existing were written out first"
        );
        assert_eq!(img.len(), 8, "{backing:?}");
        assert_eq!(std::fs::read(&path).unwrap(), b"abcdefgh", "{backing:?}");

        // A run straddling the cut keeps its half below it, and carries only
        // that half. Here the write happens either way, so it is the *bytes*
        // that say whether the doomed half rode along.
        disk_log::start_write_ranges(1);
        img.write_at(1, b"ZZZZZZ").unwrap();
        img.truncate(4).unwrap();
        assert_eq!(
            disk_log::take_write_ranges(),
            [(1, 3)],
            "{backing:?}: the part of the run past the cut was written anyway"
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"aZZZ", "{backing:?}");
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// After a truncate, the image's idea of the file's real length is the
/// truncated one, so a later append reads back as what was appended, not as
/// the end of a file that is no longer there.
///
/// The bounded image serves a read by taking what exists on disk and patching
/// the pending writes over it, and the boundary between those two is exactly
/// this length. Leave it stale after a truncate and the read tries to take
/// bytes off a file that has since shrunk.
#[test]
fn a_truncate_leaves_the_real_length_where_a_later_append_can_read_back() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (_path, mut img) = gathering(dir.path(), b"abcdefgh", backing, GATHERED);

        img.truncate(4).unwrap();
        img.append(b"WXYZ").unwrap();

        let mut buf = [0u8; 4];
        img.read_at(4, &mut buf)
            .unwrap_or_else(|e| panic!("{backing:?}: reading the appended range failed: {e}"));
        assert_eq!(&buf, b"WXYZ", "{backing:?}");
        assert_eq!(bytes(img.as_ref()), b"abcdWXYZ", "{backing:?}");
    }
}

/// In the general merge (the path taken when a write joins runs on both
/// sides of it), the new bytes still win over the older run they overlap.
///
/// `a_later_write_wins_over_the_gathered_one_it_covers` pins the same rule on
/// the wholly-contained fast path. This is the other branch, and it needs a
/// write that *partly* overlaps a held run and reaches a second one, which no
/// engine path happens to produce. Nothing else distinguishes copying the
/// absorbed runs before the new bytes from copying them after.
#[test]
fn the_general_merge_also_lets_the_later_write_win() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdefghij", backing, GATHERED);

        // Two runs with a hole between them, then one write that overlaps the
        // tail of the first, spans the hole, and touches the second.
        img.write_at(0, b"111").unwrap();
        img.write_at(6, b"222").unwrap();
        img.write_at(2, b"XXXXX").unwrap();
        img.ordering_barrier().unwrap();

        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"11XXXXX22j",
            "{backing:?}: the general merge must let the later write win"
        );
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

#[rstest]
#[case::mirror(Backing::Mirror)]
#[case::bounded(Backing::Handle)]
fn disk_inspection_preserves_pending_writes_and_reads_partial_growth(#[case] backing: Backing) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("locked.bin");
    fs::write(&path, b"abcdef").unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    handle.try_lock().unwrap();
    let store = LoggedStore::new(OsFile::new(handle));
    let mut image: Box<dyn FileImage<Error = IoError>> = match backing {
        Backing::Mirror => Box::new(MirrorImage::new(store, b"abcdef".to_vec())),
        Backing::Handle => Box::new(HandleImage::new(store, 6, MetadataCacheConfig::new(4096))),
    };
    image
        .set_write_buffering(WriteBuffering::Session {
            page_size: 4096,
            max_bytes: 4096,
        })
        .unwrap();
    image.write_at(0, b"ZZ").unwrap();
    assert_eq!(image.append(b"tail").unwrap(), 6);
    assert_eq!(bytes(image.as_ref()), b"ZZcdeftail");
    disk_log::start();
    assert_eq!(image.disk_bytes().unwrap(), b"abcdef");
    assert_eq!(bytes(image.as_ref()), b"ZZcdeftail");
    assert!(disk_log::finish().events.is_empty());
    disk_log::fail_write_after(0, 8);
    let error = image.flush().unwrap_err();
    let ImageError::Storage(error) = error else {
        panic!("expected injected write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    disk_log::clear_failures();
    disk_log::start();
    assert_eq!(image.disk_bytes().unwrap(), b"ZZcdefta");
    assert_eq!(image.len(), 10);
    assert!(disk_log::finish().events.is_empty());
    let contender = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let error = contender.try_lock().unwrap_err();
    assert!(matches!(error, fs::TryLockError::WouldBlock), "{error:?}");
    drop(contender);
    image.discard_pending_writes();
    drop(image);
    assert_eq!(fs::read(&path).unwrap(), b"ZZcdefta");
    directory.close().unwrap();
}

#[rstest]
#[case::mirror(Backing::Mirror)]
#[case::bounded(Backing::Handle)]
fn explicit_flush_drains_session_buffering_without_changing_retention(#[case] backing: Backing) {
    let directory = tempfile::tempdir().unwrap();
    let buffering = WriteBuffering::Session {
        page_size: PAGE,
        max_bytes: 4096,
    };
    let (path, mut image) =
        gathering_named(directory.path(), "flushed", b"abcdef", backing, buffering);
    image.write_at(0, b"Z").unwrap();
    image.ordering_barrier().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"abcdef");
    image.flush().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"Zbcdef");
    image.write_at(1, b"Y").unwrap();
    image.ordering_barrier().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"Zbcdef");
    image.flush().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"ZYcdef");
    drop(image);
}

/// Operation retention drains at every ordering barrier. Session retention
/// does not, which is the whole difference between the default and an
/// explicit page buffer.
#[test]
fn session_retention_survives_an_ordering_barrier_and_operation_retention_does_not() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let held = WriteBuffering::Session {
            page_size: PAGE,
            max_bytes: 4096,
        };
        let (path, mut img) = gathering_named(dir.path(), "held", b"abcdef", backing, held);
        img.write_at(0, b"Z").unwrap();
        img.ordering_barrier().unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"abcdef",
            "{backing:?}: a page buffer must survive an ordering barrier"
        );
        img.sync_all().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"Zbcdef", "{backing:?}");

        // The other half of the name, which is the default and the one the
        // engine's barriers depend on.
        let (released, mut img) =
            gathering_named(dir.path(), "released", b"abcdef", backing, GATHERED);
        img.write_at(0, b"Z").unwrap();
        img.ordering_barrier().unwrap();
        assert_eq!(
            std::fs::read(&released).unwrap(),
            b"Zbcdef",
            "{backing:?}: operation retention must release at an ordering barrier"
        );
    }
}

/// The budget is a ceiling on what is held, not advice: a session-retained
/// buffer that never drained until close would spend memory without bound on
/// a long-running writer.
#[test]
fn the_budget_drains_a_buffer_that_would_outgrow_it() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(
            dir.path(),
            &vec![0u8; 4096],
            backing,
            WriteBuffering::Session {
                page_size: PAGE,
                max_bytes: 100,
            },
        );
        // Three separate pages, 64 bytes each: the third crosses 100 bytes.
        for page in 0..3u64 {
            img.write_at(page * PAGE, &[7u8; 40]).unwrap();
        }
        assert_ne!(
            std::fs::read(&path).unwrap(),
            vec![0u8; 4096],
            "{backing:?}: the budget must have forced a drain"
        );
        img.sync_all().unwrap();
        assert_in_sync(&path, img.as_ref(), backing);
    }
}

/// A truncate that **fails** keeps every write it would have discarded.
///
/// `discard_from` is irreversible, so the order it sits in is the whole
/// subject: the doomed runs have to go before the flush, or bytes about to
/// stop existing get written out (the test above), and they must not go
/// before the truncate, or a truncate that fails leaves the image reporting
/// a length whose bytes nothing will ever write. Putting the truncate first
/// satisfies both, since until it succeeds nothing is doomed.
///
/// Asserted through a read-only handle, which is the cheapest `set_len`
/// failure there is. No engine path reaches this today: the one
/// `FileImage::truncate` caller barriers first, so the buffer is always
/// empty by the time it arrives. That is why it needs a test: the suite
/// cannot otherwise distinguish this order from the one that loses the write.
#[test]
fn a_failed_truncate_keeps_the_writes_it_would_have_discarded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("read_only");
    std::fs::write(&path, b"abcdefgh").unwrap();

    let mut writes = BufferedWrites::new(OsFile::new(fs::File::open(&path).unwrap()), 8);
    writes.set_mode(GATHERED).unwrap();
    writes.write_at(8, &[9u8; 200]).unwrap();
    assert_eq!(
        writes.pending_bytes(),
        200,
        "the write must be held, not issued"
    );

    assert_io_error(
        writes.set_len(8).unwrap_err(),
        fs::File::open(&path).unwrap().set_len(8).unwrap_err(),
    );
    assert_eq!(
        writes.pending_bytes(),
        200,
        "a truncate that failed discarded the writes it never doomed"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"abcdefgh",
        "a failed truncate must not have written anything either"
    );
}

#[rstest]
#[case::before_write(0)]
#[case::partial_write(3)]
#[case::completed_write(usize::MAX)]
fn discarded_pending_writes_are_excluded_from_teardown(
    #[case] prefix: usize,
    #[values(Backing::Mirror, Backing::Handle)] backing: Backing,
) {
    let directory = tempfile::tempdir().unwrap();
    let (path, mut image) = image(directory.path(), b"0123456789abcdef", backing);
    image.set_write_buffering(GATHERED).unwrap();
    image.write_at(0, b"changed").unwrap();
    image.write_at(12, b"tail").unwrap();
    disk_log::fail_write_after(0, prefix);
    let error = image.flush().unwrap_err();
    let ImageError::Storage(error) = error else {
        panic!("expected injected write failure, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    let before = fs::read(&path).unwrap();
    assert_eq!(&before[..prefix.min(7)], &b"changed"[..prefix.min(7)]);
    image.discard_pending_writes();
    disk_log::start();
    drop(image);
    assert!(disk_log::take().is_empty());
    assert_eq!(fs::read(&path).unwrap(), before);
}

/// A flush that cannot write leaves its writes **pending**, so the next one
/// retries them and does not report success over a batch it lost.
///
/// This is the failure mode buffering introduces and straight-through writing
/// cannot have: a write is accepted, reported as fine, and only fails later at
/// the drain. If that drain then emptied the buffer, the `force_sync` on the
/// close path would find nothing to do and return `Ok` over a file missing up
/// to a whole budget of writes, turning "the commit errored" into "the commit
/// errored and then close said fine".
///
/// A read-only handle is the cheapest write failure to arrange.
#[test]
fn a_failed_flush_keeps_its_writes_pending() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("readonly.bin");
    std::fs::write(&path, b"abcdefgh").unwrap();
    let handle = fs::OpenOptions::new().read(true).open(&path).unwrap();
    let mut img = MirrorImage::new(OsFile::new(handle), b"abcdefgh".to_vec());
    img.set_write_buffering(GATHERED).unwrap();

    let write_error = || Write::write(&mut fs::File::open(&path).unwrap(), b"ZZ").unwrap_err();
    img.write_at(0, b"ZZ").unwrap();
    assert_io_error(img.sync_all().unwrap_err(), write_error());
    assert_io_error(img.sync_all().unwrap_err(), write_error());
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"abcdefgh",
        "nothing should have reached the file"
    );

    // The other failure inside a flush is the read that fills the gap between
    // two runs sharing a page. A write-only handle reaches exactly it: the
    // mirror serves ordinary reads from memory, so this is the only read in
    // play, and the writes must survive it just the same.
    let write_only = fs::OpenOptions::new().write(true).open(&path).unwrap();
    let mut gapped = MirrorImage::new(OsFile::new(write_only), b"abcdefgh".to_vec());
    gapped.set_write_buffering(GATHERED).unwrap();
    gapped.write_at(0, b"X").unwrap();
    gapped.write_at(4, b"Y").unwrap();
    let read_error = || {
        Read::read(
            &mut fs::OpenOptions::new().write(true).open(&path).unwrap(),
            &mut [0],
        )
        .unwrap_err()
    };
    assert_source_error(gapped.sync_all().unwrap_err(), read_error());
    assert_source_error(gapped.sync_all().unwrap_err(), read_error());
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"abcdefgh",
        "a failed gap read must not have written a partial join"
    );

    // A failed gap read must also leave the run at the length it had, not at
    // the length the aborted read resized it to. Keeping the zero padding
    // would leave the run *touching* its neighbour, so a retry would skip the
    // gap read and write those zeros over the clean bytes between them. Asserted against the buffer directly: the retry cannot be run
    // here (the handle still cannot read), and the state is the invariant.
    let write_only = fs::OpenOptions::new().write(true).open(&path).unwrap();
    let mut w = BufferedWrites::new(OsFile::new(write_only), 8);
    w.set_mode(GATHERED).unwrap();
    w.write_at(0, b"X").unwrap();
    w.write_at(4, b"Y").unwrap();
    assert_source_error(w.flush().unwrap_err(), read_error());
    assert_eq!(
        w.pending_bytes(),
        2,
        "the run kept the padding the failed gap read added"
    );
    assert_eq!(
        w.run_len(0),
        Some(1),
        "the restored run must end where it did, clear of its neighbour"
    );

    // And once the obstacle is gone, the pending writes are still there to
    // land, which is the point of keeping them and retrying.
    let writable = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut recovered = MirrorImage::new(OsFile::new(writable), b"abcdefgh".to_vec());
    recovered.set_write_buffering(GATHERED).unwrap();
    recovered.write_at(0, b"ZZ").unwrap();
    recovered.sync_all().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"ZZcdefgh");
}

/// A session dropped without a teardown still lands its writes. The engine's
/// own close syncs, so this covers the paths that do not: an unwind, and the
/// bare engines the tests build.
#[test]
fn dropping_the_image_issues_what_it_still_holds() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let (path, mut img) = gathering(dir.path(), b"abcdef", backing, GATHERED);
        img.write_at(0, b"Z").unwrap();
        drop(img);

        assert_eq!(std::fs::read(&path).unwrap(), b"Zbcdef", "{backing:?}");
    }
}

/// Only the mirror lends its buffer out. The handle image withholds it, and
/// that difference is the one the read paths branch on.
#[test]
fn only_the_mirror_offers_a_whole_file_slice() {
    let dir = tempfile::tempdir().unwrap();
    let (_p1, mirror) = image(dir.path(), b"abcdef", Backing::Mirror);
    let (_p2, handle) = image(dir.path(), b"abcdef", Backing::Handle);

    assert_eq!(mirror.as_slice(), Some(&b"abcdef"[..]));
    assert!(handle.as_slice().is_none());
}

/// `SourceOnlyImage` must differ from the mirror in exactly one respect.
#[test]
fn source_only_withholds_the_slice_but_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source_only.bin");
    std::fs::write(&path, b"abcdef").unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut only = SourceOnlyImage::new(MirrorImage::new(OsFile::new(handle), b"abcdef".to_vec()));

    assert!(only.as_slice().is_none(), "the slice must be withheld");

    only.write_at(1, b"Z").unwrap();
    only.append(b"gh").unwrap();
    assert_eq!(only.len(), 8);

    let mut buf = [0u8; 8];
    only.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf, b"aZcdefgh");
}

// -----------------------------------------------------------------------
// Differential tests against a byte model
// -----------------------------------------------------------------------

/// The gathering configurations the sweep below runs under.
///
/// The narrow ones are the point. `max_bytes` of 96 against writes of up to
/// 80 bytes means a single write frequently exceeds the budget on its own,
/// which is the bypass in [`BufferedWrites::write_at`] that flushes and
/// issues directly without absorbing. A configuration generous enough never to
/// reach it leaves that path untested. The 1-byte page is the degenerate end,
/// where two writes merge only by touching.
const MIXES: [WriteBuffering; 5] = [
    WriteBuffering::Unbuffered,
    WriteBuffering::Operation {
        page_size: 1,
        max_bytes: 4096,
    },
    WriteBuffering::Operation {
        page_size: 16,
        max_bytes: 96,
    },
    WriteBuffering::Operation {
        page_size: 64,
        max_bytes: 4096,
    },
    WriteBuffering::Operation {
        page_size: 4096,
        max_bytes: 1 << 20,
    },
];

/// Random sequences of every primitive, against a `Vec<u8>` that models what
/// the file should hold, on both backings and under every gathering
/// configuration.
///
/// Two claims, checked after *every* operation, so a failure identifies the
/// operation that caused it, not the one that happened to notice:
///
/// - reads through the image equal the model, which for the handle backing
///   means the overlay reassembles pending runs, clean bytes and the gaps
///   between them correctly.
/// - at every ordering barrier the *file* equals the model too. The
///   gathering may delay a write, but never lose or reorder one across the
///   point that exists to bound it.
///
/// This uses sequences, not single cases, because what this shape catches is about
/// *history*: a run left touching its neighbour, a merge that copies the old
/// bytes over the new, a trailing-run scan off by one at a page boundary.
/// None of those is reachable by a single write.
///
/// The in-loop barrier is [`FileImage::ordering_barrier`] and not
/// `sync_data`, which would prove exactly the same thing about the model and
/// cost twenty times the wall clock: measured here at **12.4s against 0.6s**,
/// the difference being 2,400 `fsync`s that flush what the barrier had
/// already flushed. One `sync_data` per configuration covers the flush-then-
/// fsync ordering, and `assert_in_sync` closes each one.
#[test]
fn a_random_operation_sequence_matches_a_byte_model() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        for (mi, mode) in MIXES.into_iter().enumerate() {
            for seed in 0..8u64 {
                let initial: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
                let sub = dir.path().join(std::format!("m{mi}s{seed}"));
                std::fs::create_dir_all(&sub).unwrap();
                let (path, mut img) = gathering(&sub, &initial, backing, mode);
                let mut model = initial.clone();
                let mut rng = Xorshift64::new(
                    NonZeroU64::new(GOLDEN_RATIO_SEED.get() ^ (seed << 32) ^ (mi as u64)).unwrap(),
                );
                let at = |step: u32| std::format!("{backing:?} mode {mi} seed {seed} step {step}");
                // One step per configuration takes the durable barrier.
                let fsync_at = (rng.next_u64() % 300) as u32;

                for step in 0..300u32 {
                    match rng.next_u64() % 10 {
                        0..=3 if !model.is_empty() => {
                            let len = 1 + (rng.next_u64() % 48).min(model.len() as u64 - 1);
                            let offset = rng.next_u64() % (model.len() as u64 - len + 1);
                            let bytes = vec![(rng.next_u64() & 0xff) as u8; len as usize];
                            img.write_at(offset, &bytes).unwrap();
                            model[offset as usize..(offset + len) as usize].copy_from_slice(&bytes);
                        }
                        4..=6 => {
                            let bytes = vec![
                                (rng.next_u64() & 0xff) as u8;
                                1 + (rng.next_u64() % 80) as usize
                            ];
                            let placed = img.append(&bytes).unwrap();
                            assert_eq!(placed, model.len() as u64, "{}: append", at(step));
                            model.extend_from_slice(&bytes);
                        }
                        7 => {
                            let keep = rng.next_u64() % (model.len() as u64 + 1);
                            img.truncate(keep).unwrap();
                            model.truncate(keep as usize);
                        }
                        _ => {
                            if step == fsync_at {
                                img.sync_data().unwrap();
                            } else {
                                img.ordering_barrier().unwrap();
                            }
                            assert_eq!(
                                std::fs::read(&path).unwrap(),
                                model,
                                "{}: a barrier left the file disagreeing with the model",
                                at(step)
                            );
                        }
                    }
                    assert_eq!(img.len(), model.len() as u64, "{}: length", at(step));
                    assert_eq!(bytes(img.as_ref()), model, "{}: reads", at(step));
                    if let Some(slice) = img.as_slice() {
                        assert_eq!(slice, &model[..], "{}: slice", at(step));
                    }
                }

                img.sync_all().unwrap();
                assert_in_sync(&path, img.as_ref(), backing);
            }
        }
    }
}

/// Every window of a buffer holding several pending runs reads back as the
/// model says, including the ones that make the overlay's bookkeeping
/// awkward: a window entirely inside one run, one spanning a gap, one
/// covering two runs that meet on the same byte, a single byte, an empty
/// window, and one reaching past the file's real end into bytes that exist
/// only as a pending append.
///
/// Exhaustive coverage of all windows. There are only a few thousand windows, and
/// choosing a handful by hand is how an off-by-one at exactly one boundary
/// survives.
#[test]
fn every_window_over_a_buffered_image_matches_the_model() {
    let dir = tempfile::tempdir().unwrap();
    for backing in BACKINGS {
        let initial: Vec<u8> = (0..200u32).map(|i| (i % 251) as u8).collect();
        let (_, mut img) = gathering(dir.path(), &initial, backing, GATHERED);
        let mut model = initial.clone();

        // Runs chosen for their relationships: two that meet exactly at byte 40,
        // one alone in the middle of a page, a single byte, and one that exists
        // only as a pending append past the file's real end.
        let put = |img: &mut Box<dyn FileImage<Error = IoError>>,
                   model: &mut Vec<u8>,
                   at: u64,
                   b: &[u8]| {
            img.write_at(at, b).unwrap();
            model[at as usize..at as usize + b.len()].copy_from_slice(b);
        };
        put(&mut img, &mut model, 30, &[0xA1; 10]);
        put(&mut img, &mut model, 40, &[0xA2; 10]);
        put(&mut img, &mut model, 90, &[0xB0; 1]);
        put(&mut img, &mut model, 130, &[0xC0; 20]);
        let tail = [0xD0u8; 30];
        img.append(&tail).unwrap();
        model.extend_from_slice(&tail);

        let len = model.len() as u64;
        assert_eq!(img.len(), len);
        for start in 0..=len {
            for end in start..=len {
                let mut buf = vec![0u8; (end - start) as usize];
                img.read_at(start, &mut buf).unwrap();
                assert_eq!(
                    buf,
                    &model[start as usize..end as usize],
                    "{backing:?}: window {start}..{end}"
                );
            }
        }
    }
}
#[test]
fn logged_store_records_operations_and_injects_faults_over_os_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("logged.bin");
    fs::write(&path, b"abcdef").unwrap();
    let handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut store = LoggedStore::new(OsFile::new(handle));

    disk_log::start();
    disk_log::start_read_ranges();
    let mut read_buf = [0u8; 4];
    store.read_exact_at(1, &mut read_buf).unwrap();
    assert_eq!(&read_buf, b"bcde");
    assert_eq!(disk_log::take_read_ranges(), [(1, 4)]);

    store.write_all_at(2, b"ZZ").unwrap();
    store.set_len(5).unwrap();
    store.sync_data().unwrap();
    store.sync_all().unwrap();

    let recording = disk_log::finish();
    assert_eq!(
        recording.operations,
        [
            disk_log::DiskOp::Write {
                offset: 2,
                bytes: b"ZZ".to_vec(),
            },
            disk_log::DiskOp::SetLen(5),
        ]
    );
    assert_eq!(
        recording.events,
        [
            disk_log::IoEvent::Write {
                offset: 2,
                requested: 2,
                written: 2,
                outcome: disk_log::IoOutcome::Succeeded,
                operation: Some(0),
            },
            disk_log::IoEvent::Resize {
                length: 5,
                outcome: disk_log::IoOutcome::Succeeded,
                operation: Some(1),
            },
            disk_log::IoEvent::Synchronize {
                kind: disk_log::Synchronization::Data,
                outcome: disk_log::IoOutcome::Succeeded,
            },
            disk_log::IoEvent::Synchronize {
                kind: disk_log::Synchronization::All,
                outcome: disk_log::IoOutcome::Succeeded,
            },
        ]
    );
    assert_eq!(store.len().unwrap(), 5);

    disk_log::fail_write_after(0, 1);
    let write_err = store.write_all_at(0, b"XY").unwrap_err();
    assert_eq!(write_err.kind(), ErrorKind::Other);
    assert_eq!(write_err.to_string(), "injected disk write failure");

    disk_log::fail_resize_after(0, disk_log::FailurePoint::Before);
    let resize_err = store.set_len(2).unwrap_err();
    assert_eq!(resize_err.kind(), ErrorKind::Other);
    assert_eq!(resize_err.to_string(), "injected disk resize failure");

    disk_log::fail_sync_after(0, disk_log::FailurePoint::Before);
    let sync_err = store.sync_data().unwrap_err();
    assert_eq!(sync_err.kind(), ErrorKind::Other);
    assert_eq!(
        sync_err.to_string(),
        "injected disk synchronization failure"
    );

    disk_log::clear_failures();
    drop(store);
    assert_eq!(fs::read(&path).unwrap(), b"XbZZe");
    directory.close().unwrap();
}

/// Asserts [`FormatError::Source`] with the complete message from `expected`.
fn assert_source_error(error: ImageError<IoError>, expected: IoError) {
    let ImageError::Format(FormatError::Source(message)) = error else {
        panic!("expected source read error, got {error:?}");
    };
    assert!(expected.raw_os_error().is_some(), "{expected:?}");
    assert_eq!(message, expected.to_string());
}

/// Asserts [`ImageError::Storage`] with the kind and raw OS code of `expected`.
fn assert_io_error(error: ImageError<IoError>, expected: IoError) {
    let ImageError::Storage(error) = error else {
        panic!("expected I/O error, got {error:?}");
    };
    assert!(expected.raw_os_error().is_some(), "{expected:?}");
    assert_eq!(error.kind(), expected.kind());
    assert_eq!(error.raw_os_error(), expected.raw_os_error());
}
