//! Dataset fixtures, append modes, and filter pipelines shared by tests.
//!
//! [`Unlimited`] fixtures have rank one and an unlimited dimension. Native construction through
//! libhdf5 requires the `__libhdf5-1.10` feature.

use std::path::Path;

use hdf5_pure::DatasetBuilder;
use hdf5_pure::DatasetCreateProperties;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::H5Element;
use hdf5_pure::MaxExtent;
use hdf5_pure::PartialEdgeFiltering;
use hdf5_pure::ScaleOffset;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_format::__private::FormatWidths;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::Datatype;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::Extent;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::dataset::ChunkOpts;

mod append;

pub use append::AppendMode;

/// Writes dataset `d` with value 0, chunk length 4, and finite maximum 4.
///
/// Applies `settings` and optionally deflate level 1. The dataset has a Single Chunk index.
///
/// # Panics
///
/// Panics if fixture creation or writing `path` fails.
pub fn write_single_chunk_i32(path: &Path, settings: FileSpaceSettings, filtered: bool) {
    write_finite_chunked_i32(path, settings, filtered, FiniteChunkIndex::Single);
}

/// The finite index selected by the shared four-element chunk fixtures.
#[derive(Clone, Copy, Debug)]
pub enum FiniteChunkIndex {
    /// A Fixed Array with maximum extent 16.
    Fixed,
    /// A Single Chunk with maximum extent 4.
    Single,
}

impl FiniteChunkIndex {
    /// Returns the maximum extent that selects this index for four-element chunks.
    pub const fn maximum(self) -> u64 {
        match self {
            Self::Fixed => 16,
            Self::Single => 4,
        }
    }
}

/// Writes dataset `d` with value 0, chunk length 4, and the selected finite maximum.
///
/// Applies the supplied file-space policy and optional deflate level 1.
///
/// # Panics
///
/// Panics if fixture creation or writing `path` fails.
pub fn write_finite_chunked_i32(
    path: &Path,
    settings: FileSpaceSettings,
    filtered: bool,
    index: FiniteChunkIndex,
) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    let dataset = builder
        .create_dataset("d")
        .with_i32_data(&[0])
        .with_maxshape(&[MaxExtent::Fixed(index.maximum())])
        .with_chunks(&[4]);
    if filtered {
        dataset.with_deflate(DeflateLevel::One);
    }
    builder.write(path).unwrap();
}

/// Writes an empty native dataset `d` with an unallocated Single Chunk reference.
///
/// Uses chunk length 4, finite maximum 4, the supplied file widths, and optional deflate level 1.
/// Releases all native handles before returning.
///
/// # Panics
///
/// Panics if libhdf5 rejects creation, resizing, or closure.
#[cfg(feature = "__libhdf5-1.10")]
pub fn write_native_empty_single_chunk_i32(path: &Path, widths: FormatWidths, filtered: bool) {
    write_native_empty_finite_chunked_i32(path, widths, filtered, FiniteChunkIndex::Single);
}

/// Writes an empty native dataset `d` with the selected unallocated finite index.
///
/// Uses four-element chunks, the supplied widths, and optional deflate level 1. Releases every
/// native handle before returning.
///
/// # Panics
///
/// Panics if libhdf5 rejects creation, resizing, or closure.
#[cfg(feature = "__libhdf5-1.10")]
pub fn write_native_empty_finite_chunked_i32(
    path: &Path,
    widths: FormatWidths,
    filtered: bool,
    index: FiniteChunkIndex,
) {
    let native =
        crate::file::libhdf5_create_v110_with_widths(path, widths.offsets, widths.lengths, 0);
    let mut builder = native
        .new_dataset_builder()
        .empty_as(crate::numeric::ByteOrder::LittleEndian.i32_datatype())
        .shape((4..=usize::try_from(index.maximum()).unwrap(),))
        .chunk((4,));
    if filtered {
        builder = builder.deflate(1);
    }
    let dataset = builder.create("d").unwrap();
    dataset.resize((0,)).unwrap();
    drop(dataset);
    native.close().unwrap();
}

/// One stage of a filter pipeline. A dataset applies its stages in the order it lists them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Filter {
    Deflate(DeflateLevel),
    Shuffle,
    Fletcher32,
    ScaleOffset(ScaleOffset),
    Lzf,
}

/// Shuffle followed by deflate at level 6, the common append interoperability pipeline.
pub const SHUFFLE_DEFLATE_6: &[Filter] = &[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)];

/// A filter pipeline shared by tests and benchmarks.
#[derive(Clone, Copy, Debug)]
pub enum Pipeline {
    /// Storage without filters.
    Unfiltered,
    /// Shuffle followed by deflate at level 6.
    ShuffleDeflate,
}

impl Pipeline {
    /// Every pipeline, in declaration order.
    pub const ALL: [Self; 2] = [Self::Unfiltered, Self::ShuffleDeflate];

    /// Returns the ordered filters used to create the dataset.
    pub fn filters(self) -> &'static [Filter] {
        match self {
            Self::Unfiltered => &[],
            Self::ShuffleDeflate => SHUFFLE_DEFLATE_6,
        }
    }
}

/// Applies `filters` to a dataset builder in the order they are listed.
pub fn apply_filters(builder: &mut DatasetBuilder, filters: &[Filter]) {
    for filter in filters {
        match *filter {
            Filter::Deflate(level) => builder.with_deflate(level),
            Filter::Shuffle => builder.with_shuffle(),
            Filter::Fletcher32 => builder.with_fletcher32(),
            Filter::ScaleOffset(mode) => builder.with_scale_offset(mode),
            Filter::Lzf => builder.with_lzf(),
        };
    }
}

/// A malformed dataset geometry request shared by writer and editor validation tests.
#[derive(Clone, Copy)]
pub struct InvalidGeometryCase {
    /// Describes the invalid geometry in assertion failures.
    pub label: &'static str,
    /// Applies the invalid geometry to a dataset builder.
    pub configure: fn(&mut DatasetBuilder),
    /// Identifies the expected [`hdf5_pure::FormatError::InvalidChunkGeometry`] reason.
    pub expected: &'static str,
}

/// Geometry errors both initial writes and in-place dataset creation must reject.
pub const INVALID_GEOMETRY_CASES: &[InvalidGeometryCase] = &[
    InvalidGeometryCase {
        label: "auto-chunked empty shape",
        configure: |builder| {
            builder
                .with_f64_data(&[])
                .with_shape(&[0])
                .with_maxshape(&[MaxExtent::Unlimited]);
        },
        expected: "explicit chunk dimensions",
    },
    InvalidGeometryCase {
        label: "chunk rank mismatch",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4, 5, 6])
                .with_shape(&[2, 3])
                .with_chunks(&[2]);
        },
        expected: "chunk dimensions must have the same rank",
    },
    InvalidGeometryCase {
        label: "zero chunk dim",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_chunks(&[0]);
        },
        expected: "chunk dimensions must all be non-zero",
    },
    InvalidGeometryCase {
        label: "maxshape rank mismatch",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Unlimited])
                .with_chunks(&[2]);
        },
        expected: "maxshape must have the same rank",
    },
    InvalidGeometryCase {
        label: "scalar with chunks",
        configure: |builder| {
            builder
                .with_f64_data(&[1.0])
                .with_shape(&[])
                .with_chunks(&[1]);
        },
        expected: "a scalar dataset cannot be chunked",
    },
    InvalidGeometryCase {
        label: "maxshape below shape",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Fixed(2)]);
        },
        expected: "maxshape must be at least the current shape",
    },
];

/// Additional geometry errors covered by complete-file writer validation tests.
pub const WRITER_ONLY_INVALID_GEOMETRY_CASES: &[InvalidGeometryCase] = &[
    InvalidGeometryCase {
        label: "auto-chunked empty inner dim",
        configure: |builder| {
            builder
                .with_i32_data(&[])
                .with_shape(&[4, 0])
                .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Unlimited]);
        },
        expected: "explicit chunk dimensions",
    },
    InvalidGeometryCase {
        label: "a fixed maximum at the unlimited marker",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Fixed(u64::MAX)])
                .with_chunks(&[2]);
        },
        expected: "the format's unlimited marker",
    },
];

/// Dataset shapes that staged and immediate append tests reject.
#[derive(Clone, Copy, Debug)]
pub enum AppendRefusalFixture {
    /// A contiguous dataset, which has no chunk index to extend.
    Contiguous,
    /// A chunked dataset with a finite maximum extent.
    FixedChunked,
    /// A rank-2 chunked dataset with one unlimited dimension.
    Rank2,
    /// A rank-1 unlimited `i32` dataset with a deflate filter.
    UnlimitedI32,
}

impl AppendRefusalFixture {
    /// Writes this fixture to `path`.
    #[track_caller]
    pub fn write(self, path: &Path) {
        let mut builder = FileBuilder::new();
        match self {
            Self::Contiguous => {
                builder
                    .create_dataset("d")
                    .with_i32_data(&[1, 2, 3])
                    .with_shape(&[3]);
            }
            Self::FixedChunked => {
                builder
                    .create_dataset("d")
                    .with_i32_data(&(0..6).collect::<Vec<_>>())
                    .with_shape(&[6])
                    .with_maxshape(&[MaxExtent::Fixed(100)])
                    .with_chunks(&[3]);
            }
            Self::Rank2 => {
                builder
                    .create_dataset("d")
                    .with_i32_data(&(0..12).collect::<Vec<_>>())
                    .with_shape(&[3, 4])
                    .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Fixed(4)])
                    .with_chunks(&[1, 4]);
            }
            Self::UnlimitedI32 => {
                Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4)
                    .filters(&[Filter::Deflate(DeflateLevel::Six)])
                    .add_to(&mut builder);
            }
        }
        builder
            .write(path)
            .unwrap_or_else(|e| panic!("write {path:?}: {e}"));
    }

    /// Returns the initial `i32` values stored in `d`.
    pub fn expected_i32(self) -> Vec<i32> {
        match self {
            Self::Contiguous => vec![1, 2, 3],
            Self::FixedChunked => (0..6).collect(),
            Self::Rank2 => (0..12).collect(),
            Self::UnlimitedI32 => (0..4).collect(),
        }
    }
}

/// A reusable rank-1 `i32` append interoperability fixture.
#[derive(Clone, Copy, Debug)]
pub struct AppendInteropFixture {
    source: AppendInteropSource,
    len: usize,
    chunk: u64,
    filters: &'static [Filter],
    incompressible_seed: Option<u32>,
}

impl AppendInteropFixture {
    /// Returns a pure-written filtered fixture seeded with `0..len`.
    pub const fn filtered_pure(len: usize, chunk: u64) -> Self {
        Self {
            source: AppendInteropSource::Pure,
            len,
            chunk,
            filters: SHUFFLE_DEFLATE_6,
            incompressible_seed: None,
        }
    }

    /// Returns a pure-written unfiltered fixture seeded with `0..len`.
    pub const fn unfiltered_pure(len: usize, chunk: u64) -> Self {
        Self {
            source: AppendInteropSource::Pure,
            len,
            chunk,
            filters: &[],
            incompressible_seed: None,
        }
    }

    /// Returns a C-library-written filtered fixture seeded with `0..len`.
    #[cfg(feature = "__libhdf5-1.10")]
    pub const fn filtered_libhdf5(len: usize, chunk: u64) -> Self {
        Self {
            source: AppendInteropSource::Libhdf5,
            len,
            chunk,
            filters: SHUFFLE_DEFLATE_6,
            incompressible_seed: None,
        }
    }

    /// Returns a C-library-written filtered fixture with deterministic incompressible values.
    #[cfg(feature = "__libhdf5-1.10")]
    pub const fn incompressible_libhdf5(seed: u32, len: usize, chunk: u64) -> Self {
        Self {
            source: AppendInteropSource::Libhdf5,
            len,
            chunk,
            filters: SHUFFLE_DEFLATE_6,
            incompressible_seed: Some(seed),
        }
    }

    /// Writes the fixture and returns its initial values.
    #[track_caller]
    pub fn write(self, path: &Path) -> Vec<i32> {
        let values = match self.incompressible_seed {
            Some(seed) => incompressible(seed, self.len),
            None => {
                let end = i32::try_from(self.len).expect("an append fixture length that fits i32");
                (0..end).collect()
            }
        };
        let fixture = Unlimited::new("d", &values, self.chunk).filters(self.filters);
        match self.source {
            AppendInteropSource::Pure => fixture.pure_create(path),
            #[cfg(feature = "__libhdf5-1.10")]
            AppendInteropSource::Libhdf5 => fixture.libhdf5_create(path),
        }
        values
    }
}

#[derive(Clone, Copy, Debug)]
enum AppendInteropSource {
    #[cfg(feature = "__libhdf5-1.10")]
    Libhdf5,
    Pure,
}

/// A chunked dataset of one dimension whose maximum is unlimited, seeded with `data`.
///
/// Under the 1.10 format or newer both libraries index its chunks with an Extensible Array, the
/// index an in-place append grows.
#[derive(Clone, Debug)]
pub struct Unlimited<'a, T> {
    name: &'a str,
    data: &'a [T],
    chunk: u64,
    filters: Vec<Filter>,
    fill: Option<T>,
    partial_edge_chunks_unfiltered: bool,
    #[cfg(feature = "__libhdf5-1.10")]
    stored: Option<Datatype>,
}

impl<'a, T: Copy> Unlimited<'a, T> {
    pub fn new(name: &'a str, data: &'a [T], chunk: u64) -> Self {
        Self {
            name,
            data,
            chunk,
            filters: Vec::new(),
            fill: None,
            partial_edge_chunks_unfiltered: false,
            #[cfg(feature = "__libhdf5-1.10")]
            stored: None,
        }
    }

    pub fn filters(mut self, filters: &[Filter]) -> Self {
        self.filters = filters.to_vec();
        self
    }

    pub fn fill_value(mut self, fill: T) -> Self {
        self.fill = Some(fill);
        self
    }

    /// Sets the dataset to store each partial edge chunk without the filter pipeline.
    pub fn partial_edge_chunks_unfiltered(mut self) -> Self {
        self.partial_edge_chunks_unfiltered = true;
        self
    }

    /// Sets the datatype the file stores the elements in, in place of the datatype of `T`.
    ///
    /// Only `libhdf5_create` writes the setting.
    #[cfg(feature = "__libhdf5-1.10")]
    pub fn stored_as(mut self, datatype: Datatype) -> Self {
        self.stored = Some(datatype);
        self
    }
}

impl<T: H5Element> Unlimited<'_, T> {
    /// Writes a file holding only this dataset.
    ///
    /// # Panics
    ///
    /// Panics if the caller set `stored_as`, or if the write fails.
    #[track_caller]
    pub fn pure_create(&self, path: &Path) {
        let mut builder = FileBuilder::new();
        self.add_to(&mut builder);
        builder
            .write(path)
            .unwrap_or_else(|e| panic!("write {path:?}: {e}"));
    }

    /// Adds this dataset to a file whose other properties the caller sets.
    ///
    /// # Panics
    ///
    /// Panics if the caller set `stored_as`.
    pub fn add_to(&self, builder: &mut FileBuilder) {
        let Self {
            name,
            data,
            chunk,
            ref filters,
            fill,
            partial_edge_chunks_unfiltered,
            #[cfg(feature = "__libhdf5-1.10")]
            ref stored,
        } = *self;
        #[cfg(feature = "__libhdf5-1.10")]
        assert!(
            stored.is_none(),
            "hdf5-pure stores the datatype of its element type"
        );
        let dataset = builder
            .create_dataset(name)
            .with_data(data)
            .with_shape(&[data.len() as u64])
            .with_maxshape(&[MaxExtent::Unlimited]);
        if partial_edge_chunks_unfiltered {
            dataset.with_create_properties(
                DatasetCreateProperties::new()
                    .with_partial_edge_filtering(PartialEdgeFiltering::Skip),
            );
        }
        dataset.with_chunks(&[chunk]);
        apply_filters(dataset, filters);
        if let Some(fill) = fill {
            dataset.with_fill_value(fill);
        }
    }
}

#[cfg(feature = "__libhdf5-1.10")]
impl<T: libhdf5::H5Type + Copy> Unlimited<'_, T> {
    /// Has the C library write a file in the 1.10 format holding only this dataset.
    ///
    /// Flushes the dataset and file, and checks close before returning.
    ///
    /// # Panics
    ///
    /// Panics if the chunk length exceeds [`usize::MAX`], or native creation, writing,
    /// flushing, or close fails.
    #[track_caller]
    pub fn libhdf5_create(&self, path: &Path) {
        let Self {
            name,
            data,
            chunk,
            ref filters,
            fill,
            partial_edge_chunks_unfiltered,
            ref stored,
        } = *self;
        let file = crate::file::libhdf5_create_v110(path);
        let chunk = usize::try_from(chunk).expect("a chunk length this host can address");
        let builder = match stored {
            Some(datatype) => file.new_dataset_builder().empty_as(datatype),
            None => file.new_dataset::<T>(),
        };
        let mut builder = builder
            .chunk((chunk,))
            .shape((Extent::resizable(data.len()),));
        for filter in filters {
            builder = match *filter {
                Filter::Deflate(level) => builder.deflate(level.get()),
                Filter::Shuffle => builder.shuffle(),
                Filter::Fletcher32 => builder.fletcher32(),
                Filter::ScaleOffset(mode) => builder.scale_offset(libhdf5_scale_offset(mode)),
                Filter::Lzf => builder.lzf(),
            };
        }
        if let Some(fill) = fill {
            builder = builder.fill_value(fill);
        }
        if partial_edge_chunks_unfiltered {
            builder = builder.chunk_opts(ChunkOpts::DONT_FILTER_PARTIAL_CHUNKS);
        }
        let dataset = builder
            .create(name)
            .unwrap_or_else(|e| panic!("create {name:?} in {path:?}: {e}"));
        if !data.is_empty() {
            dataset
                .write_raw(data)
                .unwrap_or_else(|e| panic!("write {name:?} in {path:?}: {e}"));
        }
        dataset
            .flush()
            .unwrap_or_else(|e| panic!("flush {name:?} in {path:?}: {e}"));
        drop(dataset);
        file.flush()
            .unwrap_or_else(|e| panic!("flush {path:?}: {e}"));
        file.close()
            .unwrap_or_else(|e| panic!("close {path:?}: {e}"));
    }
}

/// Every element of the dataset at `name`, read by `hdf5-pure`.
#[track_caller]
pub fn read_pure<T: H5Element>(path: &Path, name: &str) -> Vec<T> {
    File::open(path)
        .unwrap_or_else(|e| panic!("open {path:?}: {e}"))
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"))
}

/// Every element of the dataset at `name`, read by the C library.
#[cfg(feature = "libhdf5")]
#[track_caller]
pub fn read_libhdf5<T: libhdf5::H5Type>(path: &Path, name: &str) -> Vec<T> {
    let file = libhdf5::File::open(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    let values = file
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read_raw()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"));
    file.close()
        .unwrap_or_else(|e| panic!("close {path:?}: {e}"));
    values
}

/// Returns every string of the dataset at `name`, read by `hdf5-pure`.
///
/// # Panics
///
/// Panics if the file or the dataset cannot be opened, or the strings cannot be read.
#[track_caller]
pub fn read_pure_strings(path: &Path, name: &str) -> Vec<String> {
    File::open(path)
        .unwrap_or_else(|e| panic!("open {path:?}: {e}"))
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read_string()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"))
}

/// Returns every variable-length UTF-8 string of the dataset at `name`, read by the C library.
///
/// # Panics
///
/// Panics if the file or the dataset cannot be opened, the strings cannot be read, or the file
/// cannot be closed.
#[cfg(feature = "libhdf5")]
#[track_caller]
pub fn read_libhdf5_strings(path: &Path, name: &str) -> Vec<String> {
    read_libhdf5::<libhdf5::types::VarLenUnicode>(path, name)
        .into_iter()
        .map(|string| string.as_str().to_owned())
        .collect()
}

/// Appends `values` to the dataset at `name` in place, in one session that closes before this
/// returns.
#[track_caller]
pub fn pure_append<T: H5Element>(path: &Path, name: &str, values: &[T]) {
    let file = File::open_rw(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    file.dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .append(values)
        .unwrap_or_else(|e| panic!("append to {name:?} in {path:?}: {e}"));
    file.close()
        .unwrap_or_else(|e| panic!("close {path:?}: {e}"));
}

/// Appends `values` to the dataset at `name` through a staged append, which rebuilds its chunk
/// index at the commit.
#[track_caller]
pub fn pure_append_staged<T: H5Element>(path: &Path, name: &str, values: &[T]) {
    let file = File::open_rw(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    file.dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .append_staged(|builder| {
            builder.append(values);
        })
        .unwrap_or_else(|e| panic!("stage an append to {name:?} in {path:?}: {e}"));
    file.commit()
        .unwrap_or_else(|e| panic!("commit {path:?}: {e}"));
}

/// `len` pseudo-random values from `seed`, which deflate cannot shrink: the C library stores each
/// chunk of them unfiltered and records a nonzero filter mask for it.
pub fn incompressible(seed: u32, len: usize) -> Vec<i32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x as i32
        })
        .collect()
}

#[cfg(feature = "__libhdf5-1.10")]
fn libhdf5_scale_offset(mode: ScaleOffset) -> libhdf5::filters::ScaleOffset {
    match mode {
        ScaleOffset::Integer(minbits) => libhdf5::filters::ScaleOffset::Integer(
            u16::try_from(minbits).expect("a minimum bit count libhdf5 takes"),
        ),
        ScaleOffset::FloatDScale(scale) => libhdf5::filters::ScaleOffset::FloatDScale(
            u8::try_from(scale).expect("a decimal scale factor libhdf5 takes"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure::DeflateLevel;
    use hdf5_pure::FilterId;
    use hdf5_pure::{ChunkIndex, File, Layout, MaxExtent};

    use crate::dataset::{self, Filter, Unlimited};

    #[test]
    fn a_created_dataset_is_unlimited_and_grows_by_either_append() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.h5");
        Unlimited::new("d", &[1i32, 2, 3], 2)
            .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
            .fill_value(9)
            .pure_create(&path);
        dataset::pure_append(&path, "d", &[4i32]);
        dataset::pure_append_staged(&path, "d", &[5i32, 6]);

        assert_eq!(
            dataset::read_pure::<i32>(&path, "d"),
            vec![1, 2, 3, 4, 5, 6]
        );
        let file = File::open(&path).unwrap();
        let d = file.dataset("d").unwrap();
        assert_eq!(d.maxshape().unwrap(), Some(vec![MaxExtent::Unlimited]));
        assert_eq!(
            d.layout().unwrap(),
            Layout::Chunked {
                chunk_shape: vec![2],
                index: ChunkIndex::ExtensibleArray,
            }
        );
        assert_eq!(
            d.filters().unwrap(),
            vec![FilterId::Shuffle, FilterId::Deflate]
        );
        assert_eq!(d.fill_value::<i32>().unwrap(), Some(9));
    }
}
