use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use hdf5_pure_fs::__private::FileBackend;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::dataset::Unlimited;

use super::*;

#[test]
fn swmr_refresh_bounds_read_bytes_and_calls_on_large_dataset() {
    const ELEMENTS: usize = 524_288;
    const CHUNK: usize = 4_096;

    let path = temp::temp_path("swmr-refresh-read-bytes.h5");
    let initial: Vec<i32> = (0..ELEMENTS as i32).collect();
    Unlimited::new("values", &initial, CHUNK as u64).pure_create(&path);
    drop(initial);

    let initial_file_len = fs::metadata(&path).unwrap().len();
    assert!(initial_file_len >= 2 * 1024 * 1024);

    let reads = Arc::new(ReadCounts::default());
    let backend = CountingSwmrBackend::new(FileBackend::open(&path).unwrap(), Arc::clone(&reads));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                FileAccessProperties::new(),
                OpenTarget::Path(&path),
            )
            .unwrap(),
        ),
    };
    assert!(file.as_bytes().is_empty());
    assert_eq!(file.file_size(), initial_file_len);
    assert!(reads.bytes() > 0);
    assert!(
        reads.bytes() < 4_096,
        "initial SWMR open read {} bytes",
        reads.bytes()
    );

    let writer = File::open_swmr_writer(&path).unwrap();
    let appended: Vec<i32> = (ELEMENTS as i32..(ELEMENTS + CHUNK) as i32).collect();
    writer.dataset("values").unwrap().append(&appended).unwrap();
    writer.close().unwrap();

    let updated_file_len = fs::metadata(&path).unwrap().len();
    assert!(updated_file_len > initial_file_len);

    reads.reset();
    file.refresh().unwrap();

    let refresh_bytes = reads.bytes();
    let refresh_calls = reads.calls();
    assert!(refresh_bytes > 0);
    assert!(
        refresh_bytes < 4_096,
        "SWMR refresh read {refresh_bytes} bytes on a {updated_file_len}-byte file"
    );
    assert!(
        refresh_calls < 16,
        "SWMR refresh issued {refresh_calls} reads"
    );
    assert_eq!(file.file_size(), updated_file_len);
    assert_eq!(
        file.dataset("values").unwrap().shape().unwrap(),
        [(ELEMENTS + CHUNK) as u64]
    );
    assert_eq!(
        file.dataset("values")
            .unwrap()
            .read_i32_rows(ELEMENTS as u64, CHUNK as u64)
            .unwrap(),
        appended
    );
    file.close().unwrap();
}

#[rstest]
#[cfg_attr(
    feature = "checksum",
    case::checksum_mismatch(SuperblockFault::ChecksumMismatch)
)]
#[case::truncated(SuperblockFault::Truncated)]
fn swmr_refresh_retries_transient_superblock_parse_failures(#[case] fault: SuperblockFault) {
    let path = temp::temp_path("swmr-refresh-transient-superblock.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (corrupt_bytes, _) = fault.corrupted_superblock_bytes(&path);
    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::CorruptPrefix {
            remaining: 3,
            corrupt_bytes,
        },
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::Path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read_i32().unwrap(),
        (0..8).collect::<Vec<_>>()
    );
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("values")
        .unwrap()
        .append(&(8..16).collect::<Vec<i32>>())
        .unwrap();
    writer.close().unwrap();

    file.refresh().unwrap();
    assert_eq!(attempts.load(Ordering::Relaxed), 4);
    assert_eq!(file.inner.content_revision(), 1);
    assert_eq!(file.inner.address_revision(), 1);
    let after_stats = file.metadata_cache_stats().unwrap();
    assert_eq!(after_stats.entries(), 0);
    assert_eq!(after_stats.bytes(), 0);
    assert_eq!(after_stats.invalidations(), before_stats.entries() as u64);
    assert_eq!(
        file.dataset("values").unwrap().read_i32().unwrap(),
        (0..16).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[rstest]
#[cfg_attr(
    feature = "checksum",
    case::checksum_mismatch(SuperblockFault::ChecksumMismatch)
)]
#[case::truncated(SuperblockFault::Truncated)]
fn swmr_refresh_preserves_previous_state_after_exhausted_superblock_parse_retries(
    #[case] fault: SuperblockFault,
) {
    let path = temp::temp_path("swmr-refresh-exhausted-superblock.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (corrupt_bytes, expected_error) = fault.corrupted_superblock_bytes(&path);
    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::CorruptPrefix {
            remaining: usize::MAX,
            corrupt_bytes,
        },
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::Path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read_i32().unwrap(),
        (0..8).collect::<Vec<_>>()
    );

    let before_size = file.file_size();
    let before_eof = file.superblock().eof_address;
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);

    let err = file.refresh().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(attempts.load(Ordering::Relaxed), 100);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock().eof_address, before_eof);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);
    assert_eq!(
        file.dataset("values").unwrap().read_i32().unwrap(),
        (0..8).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[test]
fn swmr_refresh_preserves_previous_state_on_metadata_io_error() {
    let path = temp::temp_path("swmr-refresh-io-error.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::IoError,
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::Path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read_i32().unwrap(),
        (0..8).collect::<Vec<_>>()
    );

    let before_size = file.file_size();
    let before_eof = file.superblock().eof_address;
    let before_stats = file.metadata_cache_stats().unwrap();

    let err = file.refresh().unwrap_err();
    let Error::Io(io_err) = err else {
        panic!("expected Error::Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::PermissionDenied);
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock().eof_address, before_eof);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);
    file.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum SuperblockFault {
    #[cfg(feature = "checksum")]
    ChecksumMismatch,
    Truncated,
}

impl SuperblockFault {
    fn corrupted_superblock_bytes(self, path: &Path) -> (Vec<u8>, FormatError) {
        let mut bytes = fs::read(path).unwrap();
        assert!(bytes.len() >= Self::SUPERBLOCK_LEN);
        match self {
            #[cfg(feature = "checksum")]
            Self::ChecksumMismatch => {
                bytes.truncate(Self::SUPERBLOCK_LEN);
                let computed = u32::from_le_bytes(*bytes.last_chunk().unwrap());
                bytes[Self::SUPERBLOCK_LEN - 4] ^= 0xff;
                let expected = u32::from_le_bytes(*bytes.last_chunk().unwrap());
                (bytes, FormatError::ChecksumMismatch { expected, computed })
            }
            Self::Truncated => {
                bytes.truncate(Self::TRUNCATED_LEN);
                (
                    bytes,
                    FormatError::UnexpectedSourceEof {
                        expected: Self::SUPERBLOCK_LEN as u64,
                        available: Self::TRUNCATED_LEN as u64,
                    },
                )
            }
        }
    }

    // A version 3 superblock with 8-byte offsets and lengths is 48 bytes.
    const SUPERBLOCK_LEN: usize = 48;
    // Past the 15-byte candidate prefix and shorter than the 48-byte superblock.
    const TRUNCATED_LEN: usize = 30;
}

#[derive(Default)]
struct ReadCounts {
    calls: AtomicU64,
    bytes: AtomicU64,
}

impl ReadCounts {
    fn record(&self, len: usize) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
        self.bytes.store(0, Ordering::Relaxed);
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

struct CountingSwmrBackend {
    inner: FileBackend,
    counts: Arc<ReadCounts>,
}

impl CountingSwmrBackend {
    fn new(inner: FileBackend, counts: Arc<ReadCounts>) -> Self {
        Self { inner, counts }
    }
}

impl Source for CountingSwmrBackend {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.counts.record(buf.len());
        self.inner.read_at(offset, buf)
    }
}

impl RefreshableSource for CountingSwmrBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        let counts = Arc::clone(&self.counts);
        self.inner.try_refresh_len(|view| {
            let counting = CountingView {
                inner: view,
                counts: &counts,
            };
            validate(&counting)
        })
    }
}

struct CountingView<'a> {
    inner: &'a dyn Source,
    counts: &'a ReadCounts,
}

impl Source for CountingView<'_> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.counts.record(buf.len());
        self.inner.read_at(offset, buf)
    }
}

enum FaultMode {
    CorruptPrefix {
        remaining: usize,
        corrupt_bytes: Vec<u8>,
    },
    IoError,
}

struct FaultySwmrBackend {
    inner: FileBackend,
    mode: FaultMode,
    attempts: Arc<AtomicUsize>,
}

impl Source for FaultySwmrBackend {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }
}

impl RefreshableSource for FaultySwmrBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        self.attempts.fetch_add(1, Ordering::Relaxed);
        match &mut self.mode {
            FaultMode::CorruptPrefix {
                remaining,
                corrupt_bytes,
            } if *remaining > 0 => {
                *remaining -= 1;
                let source = BytesSource::new(corrupt_bytes.as_slice());
                Ok(validate(&source))
            }
            FaultMode::CorruptPrefix { .. } => self.inner.try_refresh_len(validate),
            FaultMode::IoError => Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "injected stat failure",
            )),
        }
    }
}
