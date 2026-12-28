//! Reader backend selection and storage-ownership inspection.

use core::ops::Range;
use std::fs;
use std::path::Path;

use hdf5_pure_core::Source as _;
use test_util_hdf5::reader::ReadBackend;

pub(in crate::reader) use test_util_hdf5::file_space::assert_eof_matches_physical_size;
pub(in crate::reader) use test_util_hdf5::file_space::serialized_manager_padding;

use crate::ContiguousStorage;
use crate::FileAccessProperties;
use crate::Layout;
use crate::ReadSeekSource;
use crate::SyncPolicy;
use crate::edit::SpaceOwnership;
use crate::error::{Error, FormatError};
use crate::reader::File;

/// Opens a file through the selected reader backend.
///
/// # Errors
///
/// Returns the errors of [`File::open`], [`File::from_bytes`], or [`File::from_source`] for the
/// selected backend, and [`Error::Io`] for filesystem reads.
pub(in crate::reader) fn open(path: &Path, backend: ReadBackend) -> Result<File, Error> {
    match backend {
        ReadBackend::Buffered | ReadBackend::Bytes => File::from_bytes(fs::read(path)?),
        ReadBackend::Source => File::from_source(ReadSeekSource::new(fs::File::open(path)?)?),
        ReadBackend::Streaming => File::open(path),
    }
}

pub(crate) fn open_rw(path: &Path) -> Result<File, Error> {
    File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
}

/// Accounts for a fixture's file image and live reusable sections.
pub(crate) fn ownership(file: &File) -> Result<SpaceOwnership, Error> {
    let image = file.inner.with_read_section(|section| {
        let source = section.source();
        Ok(source.read_exact_at(0, usize::try_from(source.len()).unwrap())?)
    })?;
    Ok(crate::edit::storage_snapshot(
        &image,
        &file.reusable_free_sections()?,
    ))
}

/// Returns the allocated contiguous payload range of the dataset at `path`.
///
/// # Panics
///
/// Panics if the dataset or layout cannot be read or its storage is not allocated and contiguous.
pub(in crate::reader) fn contiguous_extent(file: &File, path: &str) -> Range<u64> {
    let layout = file.dataset(path).unwrap().layout().unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = layout
    else {
        panic!("expected allocated contiguous storage, got {layout:?}");
    };
    address.get()..address.get() + size
}

/// Returns contiguous or stored chunk payload ranges for the dataset at `path`.
///
/// Compact and unallocated storage contribute an empty list.
///
/// # Panics
///
/// Panics if the dataset, layout, or chunks cannot be read, or a range end cannot be represented.
pub(in crate::reader) fn raw_extents(file: &File, path: &str) -> Vec<Range<u64>> {
    let dataset = file.dataset(path).unwrap();
    match dataset.layout().unwrap() {
        Layout::Contiguous {
            storage: ContiguousStorage::Allocated(address),
            size,
        } => core::iter::once(address.get()..address.get() + size).collect(),
        Layout::Chunked { .. } => dataset
            .chunks()
            .unwrap()
            .into_iter()
            .map(|chunk| chunk.address().get()..chunk.address().get() + chunk.storage_size())
            .collect(),
        Layout::Compact { .. } | Layout::Contiguous { .. } | Layout::Virtual => Vec::new(),
    }
}

/// Asserts a complete, disjoint classification of every file byte.
///
/// # Panics
///
/// Panics if [`assert_space_ownership`] fails with an empty list of expected unclassified extents.
pub(in crate::reader) fn assert_exact_space_ownership(file: &File) -> SpaceOwnership {
    assert_space_ownership(file, &[])
}

/// Asserts a complete byte partition with exactly the unclassified extents in `expected`.
///
/// # Panics
///
/// Panics if analysis fails or [`SpaceOwnership::assert_classified`] fails.
pub(in crate::reader) fn assert_space_ownership(
    file: &File,
    expected: &[(u64, u64)],
) -> SpaceOwnership {
    let owned = ownership(file).unwrap();
    owned.assert_classified(expected);
    owned
}

#[track_caller]
pub(crate) fn assert_path_not_found(err: &Error, expected: &str) {
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound({expected:?}), got {err:?}");
    };
    assert_eq!(missing, expected);
}
