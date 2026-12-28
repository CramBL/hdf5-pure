//! Unlimited rank-1 dataset fixtures and append test builders.

use std::path::Path;

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::DatasetCreateProperties;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::H5Element;
use hdf5_pure_engine::PartialEdgeFiltering;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::Datatype;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::Extent;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::dataset::ChunkOpts;

use super::filter::{self, Filter, SHUFFLE_DEFLATE_6};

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
    ///
    /// # Panics
    ///
    /// Panics if writing `path` fails.
    #[track_caller]
    pub fn write(self, path: &Path) {
        let mut builder = FileBuilder::new();
        match self {
            Self::Contiguous => {
                builder
                    .create_dataset("d")
                    .with_data::<i32>(&[1, 2, 3])
                    .with_shape(&[3]);
            }
            Self::FixedChunked => {
                builder
                    .create_dataset("d")
                    .with_data::<i32>(&(0..6).collect::<Vec<_>>())
                    .with_shape(&[6])
                    .with_maxshape(&[MaxExtent::fixed(100).unwrap()])
                    .with_chunks(&[3]);
            }
            Self::Rank2 => {
                builder
                    .create_dataset("d")
                    .with_data::<i32>(&(0..12).collect::<Vec<_>>())
                    .with_shape(&[3, 4])
                    .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()])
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
    ///
    /// # Panics
    ///
    /// Panics if the fixture length exceeds [`i32::MAX`] or creating `path` fails.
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
    /// Describes an unlimited rank-1 dataset named `name` with initial `data` and `chunk` length.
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

    /// Sets the filter pipeline applied to the dataset.
    #[must_use]
    pub fn filters(mut self, filters: &[Filter]) -> Self {
        self.filters = filters.to_vec();
        self
    }

    /// Sets the dataset's fill value.
    #[must_use]
    pub fn fill_value(mut self, fill: T) -> Self {
        self.fill = Some(fill);
        self
    }

    /// Sets the dataset to store each partial edge chunk without the filter pipeline.
    #[must_use]
    pub fn partial_edge_chunks_unfiltered(mut self) -> Self {
        self.partial_edge_chunks_unfiltered = true;
        self
    }

    /// Sets the datatype the file stores the elements in, in place of the datatype of `T`.
    ///
    /// Only [`Self::libhdf5_create`] writes the setting.
    #[cfg(feature = "__libhdf5-1.10")]
    #[must_use]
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
            .with_maxshape(&[MaxExtent::unlimited()]);
        if partial_edge_chunks_unfiltered {
            dataset.with_create_properties(
                DatasetCreateProperties::new()
                    .with_partial_edge_filtering(PartialEdgeFiltering::Skip),
            );
        }
        dataset.with_chunks(&[chunk]);
        filter::apply_filters(dataset, filters);
        if let Some(fill) = fill {
            dataset.with_fill_value(fill);
        }
    }
}

#[cfg(feature = "__libhdf5-1.10")]
impl<T: libhdf5::H5Type + Copy> Unlimited<'_, T> {
    /// Writes a 1.10-format file holding only this dataset through libhdf5.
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
        let file = crate::native::file::libhdf5_create_v110(path);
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
                Filter::ScaleOffset(mode) => {
                    builder.scale_offset(filter::libhdf5_scale_offset(mode))
                }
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

/// Returns `len` pseudo-random values from `seed` that deflate cannot compress.
///
/// libhdf5 stores each chunk of these values unfiltered and records a nonzero filter mask.
pub fn incompressible(seed: u32, len: usize) -> Vec<i32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x as i32
        })
        .collect()
}
