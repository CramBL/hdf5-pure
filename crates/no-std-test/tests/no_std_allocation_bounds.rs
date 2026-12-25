#![cfg(test)]
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use core::marker::PhantomData;

use hdf5_pure::{
    DeflateLevel, File, FileAccessProperties, FileBuilder, FormatError, MetadataCacheConfig, Source,
};
use hdf5_pure_filter::__private::Error as FilterError;
use hdf5_pure_io::__private::{BytesSource, MetadataCachingSource};
use rstest::rstest;
use test_util::allocation::{self, Measured};
use test_util::values;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

// Fails the build if `$type` implements `$trait`: the inherent constant then shadows the default.
macro_rules! assert_not_implemented {
    ($type:ty: $trait:path, $message:literal) => {
        const _: () = {
            struct Probe<T>(PhantomData<T>);
            trait Unimplemented {
                const IMPLEMENTED: bool = false;
            }
            impl<T> Unimplemented for Probe<T> {}
            impl<T: $trait> Probe<T> {
                #[expect(dead_code, reason = "used only if `$type` implements `$trait`")]
                const IMPLEMENTED: bool = true;
            }
            assert!(!Probe::<$type>::IMPLEMENTED, $message);
        };
    };
}

assert_not_implemented!(File: Sync, "`hdf5-pure-engine` is built with `std`");
assert_not_implemented!(
    MetadataCachingSource<BytesSource<Vec<u8>>>: Sync,
    "`hdf5-pure-io` is built with `std`"
);
assert_not_implemented!(FilterError: core::error::Error, "`hdf5-pure-filter` is built with `std`");

#[rstest]
#[case::contiguous(
    Storage::Contiguous,
    Bounds { peak_copies: 2, total_copies: 2, buffers: 0, codec: 0 },
    Bounds { peak_copies: 1, total_copies: 2, buffers: 1, codec: 0 },
)]
#[case::chunked(
    Storage::Chunked,
    Bounds { peak_copies: 3, total_copies: 3, buffers: 0, codec: 0 },
    Bounds { peak_copies: 1, total_copies: 3, buffers: 3, codec: 0 },
)]
#[case::deflate(
    Storage::Deflate,
    Bounds { peak_copies: 3, total_copies: 4, buffers: 0, codec: COMPRESSOR },
    Bounds { peak_copies: 1, total_copies: 4, buffers: 4, codec: DECOMPRESSOR },
)]
fn whole_roundtrip_allocations_and_copies_are_bounded_as_elements_grow(
    #[case] storage: Storage,
    #[case] write: Bounds,
    #[case] read: Bounds,
    #[values(Backend::Bytes, Backend::CachedSource)] backend: Backend,
) {
    const CHUNKS: usize = 8;
    const SMALL: usize = 128 * 1024;
    const LARGE: usize = 4 * 1024 * 1024;

    let measure = |bytes| {
        let region = format!("elements_{storage:?}_{backend:?}_{bytes}");
        measure_roundtrip(&region, storage, backend, bytes, bytes / CHUNKS)
    };
    let small = measure(SMALL);
    let large = measure(LARGE);

    write.assert_hold(small.write, SMALL, CHUNKS);
    write.assert_hold(large.write, LARGE, CHUNKS);
    read.assert_hold(small.read, SMALL, CHUNKS);
    read.assert_hold(large.read, LARGE, CHUNKS);
    assert!(
        large.write.blocks <= small.write.blocks + GROWTH_BLOCKS,
        "{}; {}",
        small.write,
        large.write
    );
    assert!(
        large.read.blocks <= small.read.blocks + GROWTH_BLOCKS,
        "{}; {}",
        small.read,
        large.read
    );
}

#[rstest]
#[case::chunked(
    Storage::Chunked,
    Bounds { peak_copies: 3, total_copies: 3, buffers: 0, codec: 0 },
    Bounds { peak_copies: 1, total_copies: 2, buffers: 3, codec: 0 },
    1,
)]
#[case::deflate(
    Storage::Deflate,
    Bounds { peak_copies: 3, total_copies: 3, buffers: 0, codec: COMPRESSOR },
    Bounds { peak_copies: 1, total_copies: 3, buffers: 3, codec: DECOMPRESSOR },
    2,
)]
fn whole_roundtrip_allocations_and_copies_are_bounded_as_chunks_grow(
    #[case] storage: Storage,
    #[case] write: Bounds,
    #[case] read: Bounds,
    #[case] read_blocks_per_chunk: u64,
    #[values(Backend::Bytes, Backend::CachedSource)] backend: Backend,
) {
    const CHUNK_BYTES: usize = 4096;
    const FEW: usize = 64;
    const MANY: usize = 1024;

    let measure = |chunks| {
        let region = format!("chunks_{storage:?}_{backend:?}_{chunks}");
        measure_roundtrip(&region, storage, backend, chunks * CHUNK_BYTES, CHUNK_BYTES)
    };
    let few = measure(FEW);
    let many = measure(MANY);

    write.assert_hold(few.write, FEW * CHUNK_BYTES, FEW);
    write.assert_hold(many.write, MANY * CHUNK_BYTES, MANY);
    read.assert_hold(few.read, FEW * CHUNK_BYTES, FEW);
    read.assert_hold(many.read, MANY * CHUNK_BYTES, MANY);
    let added_chunks = u64::try_from(MANY - FEW).unwrap();
    assert!(
        many.write.blocks <= few.write.blocks + added_chunks + GROWTH_BLOCKS,
        "{}; {}",
        few.write,
        many.write
    );
    // Adjacent chunks share their read buffers, so these add a fraction of a block per chunk.
    let shared_buffers = added_chunks / 4;
    assert!(
        many.read.blocks <= few.read.blocks + read_blocks_per_chunk * added_chunks + shared_buffers,
        "{}; {}",
        few.read,
        many.read
    );
}

#[rstest]
#[case::contiguous(Storage::Contiguous, 2, 2, 0)]
#[case::chunked(Storage::Chunked, 4, 5, 1)]
#[case::deflate(Storage::Deflate, 5, 6, 1)]
fn window_read_allocations_are_bounded_by_the_window_and_chunk_count(
    #[case] storage: Storage,
    #[case] peak_windows: usize,
    #[case] total_windows: usize,
    #[case] blocks_per_chunk: u64,
    #[values(Backend::Bytes, Backend::CachedSource)] backend: Backend,
) {
    const FEW: usize = 16;
    const MANY: usize = 256;

    let bounds = Bounds {
        peak_copies: peak_windows,
        total_copies: total_windows,
        buffers: 0,
        codec: 0,
    };
    let measure = |chunks| {
        let region = format!("window_{storage:?}_{backend:?}_{chunks}");
        measure_window_read(&region, storage, backend, chunks)
    };
    let few = measure(FEW);
    let many = measure(MANY);

    bounds.assert_hold(few, WINDOW_BYTES, FEW);
    bounds.assert_hold(many, WINDOW_BYTES, MANY);
    let added_chunks = u64::try_from(MANY - FEW).unwrap();
    assert!(
        many.blocks <= few.blocks + blocks_per_chunk * added_chunks + GROWTH_BLOCKS,
        "{few}; {many}"
    );
}

const WINDOW_BYTES: usize = 64 * 1024;

fn measure_window_read(
    region: &str,
    storage: Storage,
    backend: Backend,
    chunks: usize,
) -> Measured {
    const CHUNK_BYTES: usize = 32 * 1024;
    // Starts in the middle of the second chunk and ends in the middle of the fourth.
    const START: usize = 3 * CHUNK_BYTES / 2;

    let elements = values::noisy_sine_f64(chunks * CHUNK_BYTES / size_of::<f64>());
    let file = backend.open(build(storage, &elements, CHUNK_BYTES).finish().unwrap());
    let dataset = file.dataset("d").unwrap();
    let window = START / size_of::<f64>()..(START + WINDOW_BYTES) / size_of::<f64>();
    let rows = u64::try_from(window.start).unwrap()..u64::try_from(window.end).unwrap();
    let (read, measured) = allocation::measure(region, || dataset.read_rows::<f64>(rows).unwrap());
    assert!(read == elements[window], "{region}: the values differ");
    measured
}

#[test]
fn roundtrip_allocations_are_bounded_per_dataset() {
    const FEW: u32 = 64;
    const MANY: u32 = 1024;
    const WRITE_BLOCKS: u64 = 14;
    const WRITE_BYTES: u64 = 4608;
    const WRITE_PEAK_BYTES: u64 = 1792;
    const READ_BLOCKS: u64 = 31;
    const READ_BYTES: u64 = 3072;

    let few = measure_datasets("datasets", FEW);
    let many = measure_datasets("datasets", MANY);

    let added = u64::from(MANY - FEW);
    assert!(few.write.blocks > u64::from(FEW), "{}", few.write);
    assert!(
        many.write.blocks <= few.write.blocks + WRITE_BLOCKS * added + GROWTH_BLOCKS,
        "{}; {}",
        few.write,
        many.write
    );
    assert!(
        many.write.bytes <= few.write.bytes + WRITE_BYTES * added,
        "{}; {}",
        few.write,
        many.write
    );
    assert!(
        many.write.peak_bytes <= few.write.peak_bytes + WRITE_PEAK_BYTES * added,
        "{}; {}",
        few.write,
        many.write
    );

    assert!(few.read.blocks > u64::from(FEW), "{}", few.read);
    assert!(
        many.read.blocks <= few.read.blocks + READ_BLOCKS * added + GROWTH_BLOCKS,
        "{}; {}",
        few.read,
        many.read
    );
    assert!(
        many.read.bytes <= few.read.bytes + READ_BYTES * added,
        "{}; {}",
        few.read,
        many.read
    );
    let added_elements = added * u64::try_from(size_of::<u32>()).unwrap();
    assert!(
        many.read.peak_bytes <= few.read.peak_bytes + added_elements + 1024,
        "{}; {}",
        few.read,
        many.read
    );
}

fn measure_datasets(region: &str, count: u32) -> Roundtrip {
    let names: Vec<String> = (0..count).map(|index| format!("d{index:04}")).collect();
    let (image, write) = allocation::measure(&format!("{region}_{count}_write"), || {
        let mut builder = FileBuilder::new();
        for (name, element) in names.iter().zip(0..) {
            builder.create_dataset(name).with_data::<u32>(&[element]);
        }
        builder.finish().unwrap()
    });
    let mut elements = Vec::new();
    let ((), read) = allocation::measure(&format!("{region}_{count}_read"), || {
        let file = File::from_bytes(image).unwrap();
        elements.reserve_exact(names.len());
        for name in &names {
            elements.extend(file.dataset(name).unwrap().read::<u32>().unwrap());
        }
    });
    assert_eq!(elements, (0..count).collect::<Vec<_>>());
    Roundtrip { write, read }
}

#[rstest]
#[case::small(128 * 1024)]
#[case::large(4 * 1024 * 1024)]
fn opening_from_bytes_copies_no_file_data(#[case] bytes: usize) {
    let elements = values::noisy_sine_f64(bytes / size_of::<f64>());
    let image = build(Storage::Contiguous, &elements, 0).finish().unwrap();
    let (file, measured) = allocation::measure(&format!("open_{bytes}"), || {
        File::from_bytes(image).unwrap()
    });
    assert!(file.dataset("d").unwrap().read::<f64>().unwrap() == elements);
    assert!(measured.blocks > 0, "{measured}");
    assert!(measured.blocks <= 2, "{measured}");
    assert!(measured.bytes <= 512, "{measured}");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "Measures exact allocation counts in the pinned environment"]
fn deflated_dataset_creation_and_read_match_their_snapshots() {
    const ELEMENTS: usize = 16_384;
    const CHUNK_ELEMENTS: usize = 512;

    let Roundtrip { write, read } = measure_roundtrip(
        "snapshot_deflated",
        Storage::Deflate,
        Backend::Bytes,
        ELEMENTS * size_of::<f64>(),
        CHUNK_ELEMENTS * size_of::<f64>(),
    );
    let sizes = [
        (ELEMENTS as u64, "total"),
        (CHUNK_ELEMENTS as u64, "per chunk"),
    ];

    let creation_report = write.snapshot_report(
        "Create a shuffled and deflated f64 dataset in memory",
        &[("elements", &sizes)],
    );
    let read_report = read.snapshot_report(
        "Open a file in memory and read its shuffled and deflated f64 dataset",
        &[("elements", &sizes)],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("deflated_dataset_creation", creation_report);
        insta::assert_snapshot!("deflated_dataset_read", read_report);
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "Measures exact allocation counts in the pinned environment"]
fn creation_and_read_of_sixty_four_datasets_match_their_snapshots() {
    const DATASETS: u32 = 64;

    let Roundtrip { write, read } = measure_datasets("snapshot_datasets", DATASETS);
    let sizes = [(u64::from(DATASETS), "total")];

    let creation_report = write.snapshot_report(
        "Create datasets of one u32 in memory",
        &[("datasets", &sizes)],
    );
    let read_report = read.snapshot_report(
        "Open a file in memory and read its datasets of one u32",
        &[("datasets", &sizes)],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("sixty_four_datasets_creation", creation_report);
        insta::assert_snapshot!("sixty_four_datasets_read", read_report);
    });
}

#[derive(Clone, Copy, Debug)]
enum Storage {
    Chunked,
    Contiguous,
    Deflate,
}

fn build(storage: Storage, elements: &[f64], chunk_bytes: usize) -> FileBuilder {
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d").with_data::<f64>(elements);
    let chunk_elements = u64::try_from(chunk_bytes / size_of::<f64>()).unwrap();
    match storage {
        Storage::Chunked => {
            dataset.with_chunks(&[chunk_elements]);
        }
        Storage::Contiguous => {}
        Storage::Deflate => {
            dataset
                .with_chunks(&[chunk_elements])
                .with_shuffle()
                .with_deflate(DeflateLevel::One);
        }
    }
    builder
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    Bytes,
    CachedSource,
}

impl Backend {
    fn open(self, image: Vec<u8>) -> File {
        match self {
            Self::Bytes => File::from_bytes(image),
            Self::CachedSource => File::from_source_with_options(
                OwnedReads(image),
                FileAccessProperties::new()
                    .with_metadata_cache(MetadataCacheConfig::new(METADATA_CACHE)),
            ),
        }
        .unwrap()
    }
}

// Unlike `BytesSource`, returns owned metadata, which the metadata cache retains.
struct OwnedReads(Vec<u8>);

impl Source for OwnedReads {
    fn len(&self) -> u64 {
        BytesSource::new(&self.0).len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        BytesSource::new(&self.0).read_at(offset, buf)
    }
}

struct Roundtrip {
    write: Measured,
    read: Measured,
}

fn measure_roundtrip(
    region: &str,
    storage: Storage,
    backend: Backend,
    bytes: usize,
    chunk_bytes: usize,
) -> Roundtrip {
    let elements = values::noisy_sine_f64(bytes / size_of::<f64>());
    let (image, write) = allocation::measure(&format!("{region}_write"), || {
        build(storage, &elements, chunk_bytes).finish().unwrap()
    });
    let (read_elements, read) = allocation::measure(&format!("{region}_read"), || {
        let file = backend.open(image);
        file.dataset("d").unwrap().read::<f64>().unwrap()
    });
    assert!(read_elements == elements, "{region}: the values differ");
    Roundtrip { write, read }
}

// Copies are multiples of the size of the elements that the operation writes or reads.
#[derive(Clone, Copy)]
struct Bounds {
    peak_copies: usize,
    total_copies: usize,
    buffers: usize,
    codec: usize,
}

impl Bounds {
    #[track_caller]
    fn assert_hold(self, measured: Measured, bytes: usize, chunks: usize) {
        let overhead =
            self.buffers * bytes.min(MAX_BUFFER) + self.codec + METADATA + chunks * CHUNK_METADATA;
        let floor = u64::try_from(bytes).unwrap();
        let peak = u64::try_from(self.peak_copies * bytes + overhead).unwrap();
        let total = u64::try_from(self.total_copies * bytes + overhead).unwrap();
        assert!(measured.peak_bytes >= floor, "{measured}");
        assert!(measured.peak_bytes <= peak, "peak over {peak}: {measured}");
        assert!(measured.bytes <= total, "total over {total}: {measured}");
    }
}

const MAX_BUFFER: usize = 1024 * 1024;
const COMPRESSOR: usize = 512 * 1024;
const DECOMPRESSOR: usize = 64 * 1024;
const METADATA: usize = 16 * 1024;
const CHUNK_METADATA: usize = 128;
const METADATA_CACHE: usize = 1024 * 1024;
const GROWTH_BLOCKS: u64 = 48;
