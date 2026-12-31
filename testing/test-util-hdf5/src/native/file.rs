//! Files opened or created with libhdf5.

#[cfg(feature = "__libhdf5-1.10")]
use alloc::ffi::CString;
#[cfg(feature = "__libhdf5-1.10")]
use core::num::NonZeroUsize;
use std::path::Path;

#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_core::FileSpacePageSize;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_core::UserblockSize;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_core::{FileSpaceSettings, FileSpaceStrategy};
use hdf5_pure_core::{LengthWidth, OffsetWidth};
use libhdf5::file::LibraryVersion;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::plist::file_create::FileSpaceStrategy as NativeStrategy;
use libhdf5::plist::file_create::{Sizeof, SizeofInfo};

/// Opens an existing file for read-only native observations.
///
/// # Panics
///
/// Panics if libhdf5 cannot open `path`.
#[track_caller]
pub fn libhdf5_open(path: &Path) -> libhdf5::File {
    libhdf5::File::open(path).unwrap_or_else(|error| panic!("open {path:?}: {error}"))
}

/// Opens an existing file read-only with a native page-buffer capacity of `capacity` bytes.
///
/// # Panics
///
/// Panics if libhdf5 cannot open `path` with a page buffer of `capacity` bytes.
#[cfg(feature = "__libhdf5-1.10")]
#[track_caller]
pub fn libhdf5_open_with_page_buffer(path: &Path, capacity: NonZeroUsize) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|properties| properties.page_buffer_size(capacity.get(), 0, 0))
        .open(path)
        .unwrap_or_else(|error| panic!("open {path:?}: {error}"))
}

/// Opens an existing file read-only, using a native page buffer where supported.
///
/// Under HDF5 1.14 and later, opens `path` with a page-buffer capacity of four `page`-byte pages.
/// Under earlier releases, opens `path` without a page buffer.
///
/// `H5PB_read` reads past the end of heap buffers during paged reads on releases before 1.14
/// (`H5PB.c`, HDF5 1.10.11 and 1.12.3).
///
/// # Panics
///
/// Panics if libhdf5 cannot open `path`. Under HDF5 1.14 and later, also panics if four times
/// `page` cannot be represented as a [`NonZeroUsize`].
#[cfg(feature = "__libhdf5-1.10")]
#[track_caller]
pub(crate) fn libhdf5_open_page_compatible(path: &Path, page: u64) -> libhdf5::File {
    if cfg!(feature = "__libhdf5-1.14") {
        let capacity = usize::try_from(4 * u128::from(page))
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or_else(|| panic!("page-buffer capacity for page size {page} is out of range"));
        libhdf5_open_with_page_buffer(path, capacity)
    } else {
        libhdf5_open(path)
    }
}

/// Creates a native PAGE fixture with threshold 1 and optional persistence.
///
/// # Panics
///
/// Panics if libhdf5 cannot create `path` with these settings.
#[cfg(feature = "__libhdf5-1.10")]
#[track_caller]
pub fn libhdf5_create_page(
    path: &Path,
    page: FileSpacePageSize,
    userblock: UserblockSize,
    persist: bool,
) -> libhdf5::File {
    libhdf5_page_builder(page, userblock, persist)
        .create(path)
        .unwrap_or_else(|error| panic!("create {path:?}: {error}"))
}

/// Configures a native paged file builder with a 1.10 lower format bound and threshold 1.
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_page_builder(
    page: FileSpacePageSize,
    userblock: UserblockSize,
    persist: bool,
) -> libhdf5::FileBuilder {
    let mut builder = libhdf5::File::with_options();
    builder
        .with_fapl(|properties| properties.libver_v110())
        .with_fcpl(|properties| {
            properties
                .userblock(userblock.get())
                .file_space_page_size(page.get())
                .file_space_strategy(NativeStrategy::FreeSpaceManager {
                    paged: true,
                    persist,
                    threshold: 1,
                })
        });
    builder
}

/// Opens an existing file for native read and write observations.
///
/// # Panics
///
/// Panics if libhdf5 cannot open `path` for writing.
#[track_caller]
pub fn libhdf5_open_rw(path: &Path) -> libhdf5::File {
    libhdf5::File::open_rw(path).unwrap_or_else(|error| panic!("open {path:?}: {error}"))
}

/// A file the C library creates in the 1.8 format or newer: version 2 object
/// headers and link-message groups. HDF5 2.0 made that the default, and every
/// earlier release writes version 1 headers by default.
pub fn libhdf5_create_v18(path: &Path) -> libhdf5::File {
    create_bounded(path, LibraryVersion::V18)
}

/// Creates a file with both of the C library's version bounds at 1.8.
///
/// # Panics
///
/// Panics if the C library cannot create the file.
#[track_caller]
pub fn libhdf5_create_v18_only(path: &Path) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::V18))
        .create(path)
        .unwrap_or_else(|e| panic!("create {path:?}: {e}"))
}

/// A file the C library creates in the 1.10 format or newer, which indexes the chunks of a
/// dataset with one unlimited dimension with an Extensible Array.
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_create_v110(path: &Path) -> libhdf5::File {
    create_bounded(path, LibraryVersion::V110)
}

/// A file the C library creates under a low bound of `H5F_LIBVER_EARLIEST`: a version 0
/// superblock and version 1 object headers, which no checksum covers.
pub fn libhdf5_create_earliest(path: &Path) -> libhdf5::File {
    create_bounded(path, LibraryVersion::Earliest)
}

/// Creates a native file with the earliest lower format bound.
///
/// Sets the address and length widths independently and reserves `userblock` bytes before the
/// superblock. The upper format bound is [`LibraryVersion::latest`].
///
/// # Panics
///
/// Panics if libhdf5 rejects the creation properties or cannot create `path`.
pub fn libhdf5_create_earliest_with_widths(
    path: &Path,
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock: u64,
) -> libhdf5::File {
    create_with_widths(
        path,
        offsets,
        lengths,
        userblock,
        LibraryVersion::Earliest,
        LibraryVersion::latest(),
    )
}

/// Creates a native file under HDF5 1.8 or newer format bounds.
///
/// Sets the address and length widths independently and reserves `userblock` bytes before the
/// superblock.
///
/// # Panics
///
/// Panics if libhdf5 rejects the creation properties or cannot create `path`.
pub fn libhdf5_create_with_widths(
    path: &Path,
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock: u64,
) -> libhdf5::File {
    create_with_widths(
        path,
        offsets,
        lengths,
        userblock,
        LibraryVersion::V18,
        LibraryVersion::latest(),
    )
}

/// Creates a native file with both format bounds set to HDF5 1.10.
///
/// Sets the address and length widths independently and reserves `userblock` bytes before the
/// superblock.
///
/// # Panics
///
/// Panics if libhdf5 rejects the creation properties or cannot create `path`.
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_create_v110_with_widths(
    path: &Path,
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock: u64,
) -> libhdf5::File {
    create_with_widths(
        path,
        offsets,
        lengths,
        userblock,
        LibraryVersion::V110,
        LibraryVersion::V110,
    )
}

/// Creates a native fixture with independent widths and the supplied file-space settings.
///
/// Sets both format bounds to HDF5 1.10 and reserves `userblock` bytes before the superblock.
///
/// # Panics
///
/// Panics if libhdf5 rejects the creation properties or cannot create `path`.
///
/// # Examples
///
/// ```
/// use libhdf5::plist::file_create::Sizeof;
/// use hdf5_pure_core::{FileSpaceSettings, FileSpaceStrategy, LengthWidth, OffsetWidth};
/// use test_util_hdf5::native::file::libhdf5_create_with_widths_and_space;
///
/// # let directory = tempfile::tempdir()?;
/// let path = directory.path().join("native.h5");
/// let file = libhdf5_create_with_widths_and_space(
///     &path,
///     OffsetWidth::Four,
///     LengthWidth::Two,
///     0,
///     FileSpaceSettings::none(),
/// );
/// let sizes = file.create_plist()?.get_sizes()?;
/// assert_eq!(sizes.sizeof_addr, Sizeof::Bytes4);
/// assert_eq!(sizes.sizeof_size, Sizeof::Bytes2);
/// file.close()?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_create_with_widths_and_space(
    path: &Path,
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock: u64,
    settings: FileSpaceSettings,
) -> libhdf5::File {
    let strategy = match settings.strategy() {
        FileSpaceStrategy::None => NativeStrategy::None,
        FileSpaceStrategy::Aggr => NativeStrategy::PageAggregation,
        FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page => NativeStrategy::FreeSpaceManager {
            paged: settings.strategy() == FileSpaceStrategy::Page,
            persist: settings.persist(),
            threshold: settings.threshold(),
        },
    };
    libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V110, LibraryVersion::V110)
        })
        .with_fcpl(|properties| {
            properties
                .sizes(sizes(offsets, lengths))
                .userblock(userblock)
                .file_space_strategy(strategy)
                .file_space_page_size(settings.page_size().get())
        })
        .create(path)
        .unwrap()
}

/// Creates a native file at `path` with the root group's link phase-change thresholds set on its
/// file-creation property list.
///
/// # Panics
///
/// Panics if `path` is not valid UTF-8 or contains a NUL byte, or if libhdf5 rejects the
/// property lists or cannot create `path`.
#[cfg(feature = "__libhdf5-1.10")]
pub fn create_with_root_link_phase_change(
    path: &Path,
    builder: &mut libhdf5::FileBuilder,
    thresholds: (u32, u32),
) -> libhdf5::File {
    let properties = builder.fcpl().finish().unwrap();
    libhdf5::sync::sync(|| {
        assert_eq!(
            // SAFETY: The library lock serializes access, and `properties` owns the live list.
            unsafe {
                libhdf5_sys::h5p::H5Pset_link_phase_change(
                    properties.id(),
                    thresholds.0,
                    thresholds.1,
                )
            },
            0
        );
    });
    let access = builder.fapl().finish().unwrap();
    let filename = CString::new(path.to_str().unwrap()).unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, and the filename and property lists remain live.
        let id = unsafe {
            libhdf5_sys::h5f::H5Fcreate(
                filename.as_ptr(),
                libhdf5_sys::h5f::H5F_ACC_TRUNC,
                properties.id(),
                access.id(),
            )
        };
        // SAFETY: The returned handle owns the newly created file ID.
        unsafe { libhdf5::from_id::<libhdf5::File>(id) }.unwrap()
    })
}

fn create_with_widths(
    path: &Path,
    offsets: OffsetWidth,
    lengths: LengthWidth,
    userblock: u64,
    lower: LibraryVersion,
    upper: LibraryVersion,
) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_bounds(lower, upper))
        .with_fcpl(|properties| {
            properties
                .sizes(sizes(offsets, lengths))
                .userblock(userblock)
        })
        .create(path)
        .unwrap()
}

fn sizes(offsets: OffsetWidth, lengths: LengthWidth) -> SizeofInfo {
    let sizeof_addr = match offsets {
        OffsetWidth::Two => Sizeof::Bytes2,
        OffsetWidth::Four => Sizeof::Bytes4,
        OffsetWidth::Eight => Sizeof::Bytes8,
    };
    let sizeof_size = match lengths {
        LengthWidth::Two => Sizeof::Bytes2,
        LengthWidth::Four => Sizeof::Bytes4,
        LengthWidth::Eight => Sizeof::Bytes8,
    };
    SizeofInfo {
        sizeof_addr,
        sizeof_size,
    }
}

#[track_caller]
fn create_bounded(path: &Path, low: LibraryVersion) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(low, LibraryVersion::latest()))
        .create(path)
        .unwrap_or_else(|e| panic!("create {path:?}: {e}"))
}

#[cfg(all(test, feature = "__libhdf5-1.10"))]
mod tests {
    use rstest::rstest;

    use crate::native::file;
    use crate::native::page_managers;
    use crate::native::page_managers::Geometry;

    #[rstest]
    #[case::small(Geometry::Small)]
    #[case::userblock_aligned_page(Geometry::UserblockAlignedPage)]
    #[case::large(Geometry::Large)]
    fn page_reader_uses_version_compatible_buffer(#[case] geometry: Geometry) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("page.h5");
        page_managers::write_native(&path, geometry);
        let file = file::libhdf5_open_page_compatible(&path, geometry.page_size());
        let buffer = file.fapl().unwrap().get_page_buffer_size().unwrap();
        assert_eq!(
            buffer.buf_size,
            if cfg!(feature = "__libhdf5-1.14") {
                usize::try_from(4 * geometry.page_size()).unwrap()
            } else {
                0
            }
        );
        assert_eq!(buffer.min_meta_perc, 0);
        assert_eq!(buffer.min_raw_perc, 0);
        file.close().unwrap();
        directory.close().unwrap();
    }
}
