//! Filesystem-backed and SWMR methods for [`File`] and [`FileInner`], and [`is_hdf5`].

use alloc::boxed::Box;
use alloc::sync::Arc;
use std::path::Path;

#[cfg(doc)]
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_fs::__private::FileBackend;
use hdf5_pure_io::__private::StorageBackend as _;
use hdf5_pure_metadata::__private::{ImageFormat, OpeningMetadata, superblock};

use super::Backend;
use super::BackendKind;
use super::File;
use super::FileAccessProperties;
use super::FileInner;
#[cfg(doc)]
use crate::chunk_cache::ChunkCacheConfig;
#[cfg(doc)]
use crate::edit::PersistedFreeSpacePolicy;
#[cfg(doc)]
use crate::edit::SyncPolicy;
use crate::edit::WriteEngine;
use crate::error::Error;
#[cfg(doc)]
use crate::error::FormatError;
use crate::file_create_properties::FileCreateProperties;
use crate::file_lock::{self, OpenIntent, OpenTarget};
use crate::libver::{LibVer, LibVerExt as _};
#[cfg(doc)]
use crate::source::MetadataCacheConfig;
use crate::source::{OpenedSource, OriginalSource as _, SourceReader};
use crate::swmr_source::{
    self, ChecksumMismatchError as _, RefreshableSource, RefreshedSuperblock,
    SWMR_METADATA_READ_ATTEMPTS, SwmrSource,
};

/// Returns `Ok(true)` if the file at `path` contains the HDF5 signature at an address where a
/// superblock may start.
///
/// Reads at most 15 bytes at byte 0, byte 512, and each address twice the previous one, up to the
/// signature or the end of the file. Returns `Ok(true)` for a file whose bytes after the signature
/// are truncated or malformed. [`File::open`] parses the superblock and the rest of the file.
/// `H5Fis_accessible` makes the same check.
///
/// # Errors
///
/// Returns an [`io::Error`](std::io::Error) if opening the file, reading its metadata, or reading
/// it fails.
pub fn is_hdf5<P: AsRef<Path>>(path: P) -> std::io::Result<bool> {
    let source = FileBackend::open(path)?;
    superblock::find_signature(&SourceReader::new(&source))
        .map(|address| address.is_some())
        .map_err(std::io::Error::other)
}

impl FileInner {
    /// Opens the HDF5 file at `path` for positioned, on-demand reads.
    pub(super) fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::open_with_options(path, FileAccessProperties::new())
    }

    /// Opens the HDF5 file at `path` for positioned, on-demand reads with explicit access
    /// properties.
    pub(super) fn open_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Self::open_read_only(path.as_ref(), AccessMode::ReadOnly, properties)
    }

    /// Opens the file at `path` for streaming reads whose object header parses are
    /// made under `access_mode`. A parse under [`AccessMode::ReadWrite`] rejects a
    /// message of a type this crate cannot name that a decoder with write access
    /// must understand.
    pub(crate) fn open_with_access_mode(
        path: &Path,
        access_mode: AccessMode,
    ) -> Result<Self, Error> {
        Self::open_read_only(path, access_mode, FileAccessProperties::new())
    }

    fn open_read_only(
        path: &Path,
        access_mode: AccessMode,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let source = FileBackend::open_shared(path, properties.read_locking().into())?;
        let identity = source.identity()?;
        let mut inner = Self::streaming(source, access_mode, properties, OpenTarget::path(path))?;
        inner.identity = identity;
        Ok(inner)
    }

    /// Opens an HDF5 file for single-writer/multiple-reader access with positioned I/O.
    pub(super) fn open_swmr<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::open_swmr_with_options(path, FileAccessProperties::new())
    }

    /// Opens an HDF5 file for SWMR reading with positioned I/O and explicit access properties.
    ///
    /// Applies both the metadata-cache and chunk-cache settings from `properties`.
    pub(super) fn open_swmr_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let source = FileBackend::open(path.as_ref())?;
        let identity = source.identity()?;
        let mut inner =
            Self::open_swmr_source(source, properties, OpenTarget::path(path.as_ref()))?;
        inner.identity = identity;
        Ok(inner)
    }

    pub(super) fn open_swmr_source<S: RefreshableSource + 'static>(
        source: S,
        properties: FileAccessProperties,
        target: OpenTarget<'_>,
    ) -> Result<Self, Error> {
        let swmr = SwmrSource::new(source, properties.metadata_cache);
        let (superblock, widths, opened) = swmr
            .retry_checksum_read(|source, _| Self::parse_superblock(&SourceReader::new(source)))?;
        if superblock.version() != SWMR_SUPERBLOCK_VERSION {
            opened.require_complete(swmr.refreshed_len())?;
        }
        file_lock::check_status_flags(&superblock, OpenIntent::SwmrRead, target)?;
        Self::from_parts(
            Backend::Swmr(Box::new(swmr)),
            AccessMode::ReadOnly,
            superblock,
            widths,
            opened,
            None,
            properties,
        )
    }

    /// Open an existing HDF5 file for reading **and** in-place editing, applying
    /// `properties` (its [`FileLocking`](crate::file_lock::FileLocking) policy governs the OS file
    /// lock held for the file's life, and its chunk cache is the file-wide default).
    fn open_rw<P: AsRef<Path>>(path: P, properties: FileAccessProperties) -> Result<Self, Error> {
        let file = FileBackend::open_exclusive(path.as_ref(), properties.locking().into())?;
        Self::edit_locked(file, path.as_ref(), properties)
    }

    /// Opens an editing session on `file`, to which the caller has applied the locking policy.
    fn edit_locked(
        file: FileBackend,
        path: &Path,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let identity = file.identity()?;
        let session = WriteEngine::open_rw_prepared(
            file,
            path,
            properties.metadata_cache,
            properties.persisted_free_space_policy,
        )?;
        let mut inner = Self::from_opening_session(session, properties)?;
        inner.identity = identity;
        Ok(inner)
    }

    /// Opens a bounded SWMR writer with no OS lock and the superblock SWMR-write flag raised.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `properties` holds unsatisfiable library-version bounds, and
    /// [`Error::EditUnsupported`] if the caller configures a page buffer or an upper
    /// library-version bound below [`LibVer::V110`]. Returns the opening errors of [`WriteEngine::open_swmr_prepared`]
    /// and the configuration or address errors of
    /// [`from_opening_session`](Self::from_opening_session).
    fn open_swmr_writer<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        // SWMR requires a version 3 superblock because neither library reads
        // the SWMR-write flag on older superblocks. Reject an upper bound that
        // restricts output to the 1.8 format before writing status flags.
        if let Some((low, high)) = properties.libver_bounds {
            LibVer::resolve_writable(Some((low, high)))?;
            if high < LibVer::V110 {
                return Err(Error::EditUnsupported(
                    "the SWMR writer requires a version 3 superblock, which is the v1.10 format\n\
                     HINT: allow the HDF5 1.10 format or newer",
                ));
            }
        }
        // A SWMR reader follows the writer's ordered phases as they become
        // visible, so coalescing writes would expose an inconsistent state.
        if properties.page_buffer_size != 0 {
            return Err(Error::EditUnsupported(
                "the SWMR writer cannot buffer its writes: its readers observe the order they \
                 become visible in\n\
                 HINT: turn off the page buffer",
            ));
        }
        let file = FileBackend::open_rw(path.as_ref())?;
        let identity = file.identity()?;
        let session = WriteEngine::open_swmr_prepared(
            file,
            path.as_ref(),
            properties.metadata_cache,
            properties.sync_policy,
        )?;
        let mut inner = Self::from_opening_session(session, properties)?;
        inner.identity = identity;
        Ok(inner)
    }

    /// Refreshes the file's length, superblock, and metadata cache from disk after a concurrent
    /// writer appends data.
    ///
    /// Queries the updated file length, re-parses and checksum-validates the superblock through
    /// positioned I/O without buffering the whole file, reloads any shared-message table,
    /// invalidates cached metadata, and advances the file's revision counters. Makes up to 100
    /// attempts with linear microsecond pauses on superblock parse failures and extension or
    /// shared-message table checksum mismatches, returning other extension or table errors on
    /// the first attempt. Preserves the previous file length, superblock, shared-message table,
    /// metadata cache, and revisions if refreshing fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SwmrUnsupported`] if the file was not opened with [`File::open_swmr`] or
    /// [`File::open_swmr_with_options`], [`Error::FileClosed`] if the file is closed,
    /// [`Error::Io`] if querying the file's length fails, the last parse error if superblock or
    /// checksum validation fails across all attempts, or the first non-checksum error from reading
    /// the superblock extension or shared-message table.
    pub(super) fn refresh(&mut self) -> Result<(), Error> {
        if self.backend_kind != BackendKind::Swmr {
            return Err(Error::SwmrUnsupported);
        }
        let access_mode = self.access_mode;
        let Some(Backend::Swmr(swmr)) = self.backend.get_mut().as_open_mut() else {
            return Err(Error::FileClosed);
        };

        let mut attempt = 0;
        loop {
            let mut extension_failed = false;
            let parsed = swmr
                .try_refresh(|source| {
                    let (superblock, widths, opened) =
                        Self::parse_superblock(&SourceReader::new(source))?;
                    let opened_source = OpenedSource::from_source(
                        source,
                        ImageFormat::new(widths, opened.address_map()),
                    );
                    let sohm_table = match OpeningMetadata::read(
                        opened_source.physical_view(),
                        access_mode,
                        &superblock,
                    ) {
                        Ok(metadata) => metadata.into_table(),
                        Err(error) => {
                            extension_failed = true;
                            return Err(error.into());
                        }
                    };
                    Ok(RefreshedSuperblock {
                        superblock,
                        widths,
                        opened,
                        sohm_table,
                    })
                })
                .map_err(Error::Io)?;
            match parsed {
                Ok(RefreshedSuperblock {
                    superblock,
                    widths,
                    opened,
                    sohm_table,
                }) => {
                    swmr.invalidate_metadata_cache();
                    self.superblock = superblock;
                    self.widths = widths;
                    self.opened = opened;
                    self.sohm_table = sohm_table;
                    self.content_revision.increment_mut();
                    self.address_revision.increment_mut();
                    self.committed_revision.increment_mut();
                    return Ok(());
                }
                Err(error) => {
                    if extension_failed && !error.is_checksum_mismatch() {
                        return Err(error);
                    }
                    attempt += 1;
                    if attempt >= SWMR_METADATA_READ_ATTEMPTS {
                        return Err(error);
                    }
                    swmr_source::sleep_before_retry(attempt);
                }
            }
        }
    }
}

impl File {
    /// Opens the HDF5 file at `path`, reading metadata and dataset storage on demand.
    ///
    /// Uses positioned I/O without buffering the whole file in memory, so memory use scales with
    /// the metadata parsed and the dataset regions read. Files larger than the process address
    /// space can be opened directly. [`File::from_bytes`] reads an in-memory byte vector, and
    /// [`File::open_swmr`] follows a file that a concurrent writer is appending to.
    ///
    /// # Locking
    ///
    /// Takes a shared OS lock on the file and holds it until [`close`](Self::close) is called, or
    /// until the last handle derived from the returned `File` is dropped (including after
    /// [`close_weak`](Self::close_weak)). Other readers can open the file, while
    /// [`open_rw`](Self::open_rw), [`create`](Self::create), and
    /// [`FileBuilder::write`](crate::FileBuilder::write) return [`Error::FileLocked`] for it, also
    /// within one process. To edit the file, drop every handle first. To read and edit it at once,
    /// open it with [`open_rw`](Self::open_rw) and read through that `File`.
    ///
    /// On a filesystem without locks, the open proceeds without one.
    /// [`FileAccessProperties::with_locking`] and the `HDF5_USE_FILE_LOCKING` environment variable
    /// change the policy.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if opening `path` or querying its length fails, or if locking it fails
    /// while `HDF5_USE_FILE_LOCKING` enables locking, and [`FormatError::Source`] through
    /// [`Error::Format`] if reading the file fails.
    ///
    /// Returns [`Error::FileLocked`] if another handle holds an exclusive lock on the file, such as
    /// a `File` from [`open_rw`](Self::open_rw), unless `HDF5_USE_FILE_LOCKING` disables locking.
    ///
    /// Returns [`FormatError::TruncatedFile`] through [`Error::Format`] if the physical file is
    /// shorter than the recorded EOF after relocation. Bytes after that position are permitted.
    ///
    /// Returns [`Error::Format`] if the superblock, superblock extension, or shared-message table
    /// is malformed or includes an unsupported must-understand message.
    ///
    /// Returns [`Error::FileMarkedInUse`] if the version-3 superblock's status flags mark
    /// the file as open for writing. `H5Fopen` makes the same check. The flag marks a live writer
    /// or one that exited without closing the file.
    /// [`clear_status_flags`](Self::clear_status_flags) clears a stale flag,
    /// [`open_swmr`](Self::open_swmr) follows a live SWMR writer, and
    /// [`from_bytes`](Self::from_bytes) reads the bytes its caller already holds without the check,
    /// which is the way to read a flagged file on a read-only mount.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open(path)?),
        })
    }

    /// Opens the HDF5 file at `path` for on-demand reads with explicit access properties.
    ///
    /// [`MetadataCacheConfig`] controls caching of metadata reads, and [`ChunkCacheConfig`]
    /// sets the file-wide default for dataset chunk caches.
    ///
    /// [`FileAccessProperties::with_locking`] sets the policy of the shared lock that
    /// [`File::open`] describes. Without it, an open under
    /// [`WriteMarkPolicy::AllowSnapshot`](crate::WriteMarkPolicy::AllowSnapshot) skips locking.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::open`], subject to `properties`. Under
    /// [`FileLocking::Enabled`](crate::FileLocking::Enabled), a failure to lock the file is
    /// [`Error::Io`].
    pub fn open_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_with_options(path, properties)?),
        })
    }

    /// Opens the HDF5 file at `path`, delegating to [`File::open`].
    ///
    /// Deprecated alias for [`File::open`], which reads metadata and dataset storage on demand
    /// with positioned I/O.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::open`].
    #[deprecated(note = "use `File::open` instead")]
    pub fn open_streaming<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::open(path)
    }

    /// Opens the HDF5 file at `path` with explicit access properties, delegating to
    /// [`File::open_with_options`].
    ///
    /// Deprecated alias for [`File::open_with_options`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::open_with_options`].
    #[deprecated(note = "use `File::open_with_options` instead")]
    pub fn open_streaming_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Self::open_with_options(path, properties)
    }

    /// Opens the file at `path` for the streaming reads of a repack, whose object
    /// header parses are made under the `access_mode` the caller's
    /// [`RepackOptions`](crate::RepackOptions) gives.
    pub(crate) fn open_with_access_mode(
        path: &Path,
        access_mode: AccessMode,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_with_access_mode(path, access_mode)?),
        })
    }

    /// Opens the HDF5 file at `path` for single-writer/multiple-reader access.
    ///
    /// Reads metadata and dataset storage on demand with positioned I/O without buffering the
    /// whole file in memory. Retains a live file handle so [`File::refresh`] can update the
    /// superblock and invalidate cached metadata after a concurrent writer appends data. With a
    /// version-3 superblock, the physical file may be shorter than the recorded EOF while the
    /// writer extends it. Each metadata or data read must have its requested bytes available.
    ///
    /// Reads without an OS lock, so that a writer can have the file open.
    ///
    /// During open and subsequent reads, the reader retries metadata reads that fail with
    /// [`FormatError::ChecksumMismatch`] up to a bounded number of attempts with linear
    /// microsecond pauses, invalidating cached metadata on each mismatch. It returns any other
    /// error on the first attempt.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if opening `path` or querying its length fails, and
    /// [`FormatError::Source`] through [`Error::Format`] if reading the file fails.
    /// Returns [`FormatError::ChecksumMismatch`] through [`Error::Format`] if superblock,
    /// superblock extension, or shared-message table checksum validation fails across all
    /// attempts, and [`Error::Format`] if any of those structures is malformed or the extension
    /// includes an unsupported must-understand message.
    /// Returns [`FormatError::TruncatedFile`] through [`Error::Format`] if the superblock version
    /// is 0, 1, or 2 and the physical file is shorter than the recorded EOF after relocation.
    /// Returns [`Error::FileMarkedInUse`] if exactly one of the version-3 superblock's write-access
    /// bit 0 and SWMR-write bit 2 is set. A file with both flags set can be read alongside
    /// its SWMR writer.
    #[doc(alias = "H5F_ACC_SWMR_READ")]
    pub fn open_swmr<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_swmr(path)?),
        })
    }

    /// Opens the HDF5 file at `path` for SWMR reading with explicit access properties.
    ///
    /// [`MetadataCacheConfig`] controls caching of metadata reads, and [`ChunkCacheConfig`] sets
    /// the file-wide default for dataset chunk caches. [`File::refresh`] invalidates cached
    /// metadata entries after validating the updated superblock, superblock extension, and
    /// shared-message table, and the reader also invalidates them on each metadata checksum
    /// mismatch during open or subsequent reads.
    ///
    /// Ignores the locking policy of `properties`, since a SWMR reader runs without a lock.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::open_swmr`].
    pub fn open_swmr_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_swmr_with_options(path, properties)?),
        })
    }

    /// Opens an existing HDF5 file for reading and editing.
    ///
    /// Takes an exclusive OS file lock held until [`close`](Self::close) is called or the last
    /// handle is dropped, and lets owned handles modify the file: immediate
    /// [`Dataset::append`](super::Dataset::append)s, plus
    /// [`Dataset::write`](super::Dataset::write)/`set_attr`,
    /// [`Group::create_dataset`](super::Group::create_dataset)/`create_group`/`delete`/`set_attr`,
    /// and [`copy`](Self::copy)/[`copy_from`](Self::copy_from) staged until
    /// [`commit`](Self::commit). The editor preserves the file's independent address and length
    /// widths of 2, 4, or 8 bytes. The superblock must be at its base address. A canonical
    /// userblock, as in a MATLAB `.mat` file, is supported.
    ///
    /// The lock excludes every [`open`](Self::open) and `open_rw` of the file, also within one
    /// process. A program that reads and edits one file can read through the returned `File`,
    /// which threads can share.
    ///
    /// The fast immediate [`Dataset::append`](super::Dataset::append) additionally requires a
    /// latest-format (version-2/3) file with no userblock and an
    /// eligible Extensible Array, Fixed Array, or Single Chunk dataset. See
    /// [`Dataset::append`](super::Dataset::append) for dataset requirements.
    /// [`Dataset::append_staged`](super::Dataset::append_staged) supports other eligible chunk
    /// indexes.
    ///
    /// A [`FileSpaceStrategy::Page`] file with persistence disabled supports staged edits with
    /// bounded positioned I/O. Allocations use fresh typed pages after the original
    /// allocated region and physical extent, aligned relative to the effective base.
    /// Freed space remains unavailable, and persistence stays
    /// disabled. Commits require supported attribute storage and a tree proved free of object
    /// references. Immediate append, SWMR writing, and page buffering are unsupported in this mode.
    ///
    /// Two checks reject this open: the exclusive OS lock, which a reader from [`open`](Self::open)
    /// or another editor blocks, reported as [`Error::FileLocked`], and the superblock's
    /// status-flags byte, reported as [`Error::FileMarkedInUse`]. The second covers what the first
    /// cannot: a SWMR writer skips the OS lock, and a writer that exited without closing the file
    /// leaves the flag behind. Recover a stale one with
    /// [`clear_status_flags`](Self::clear_status_flags).
    ///
    /// # Memory
    ///
    /// The editor reads and writes through bounded positioned I/O. It holds metadata, configured
    /// caches, and the content an edit builds, without buffering the whole file in memory.
    ///
    /// The editor publishes a large immediate append in whole-chunk batches. An interruption
    /// between batches can leave a published prefix. Durability depends on the synchronization
    /// policy and publication ordering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for unsupported file layouts.
    /// Returns [`Error::Format`] for malformed superblock, superblock-extension, File Space Info,
    /// or shared-message table metadata, an unsupported must-understand extension message, or
    /// invalid address arithmetic, and [`Error::InvalidSpaceOwnershipExtent`] for invalid
    /// allocation extents.
    /// Returns [`Error::FileLocked`] if another process, or a handle still open in this one,
    /// holds a lock on the file, such as the shared lock of [`File::open`],
    /// [`Error::FileMarkedInUse`] if the file's status flags indicate a writer,
    /// and [`Error::Io`] if opening or reading fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{LengthWidth, MaxExtent, OffsetWidth};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// # let directory = tempfile::tempdir()?;
    /// let path = directory.path().join("append.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.with_offset_width(OffsetWidth::Two).with_length_width(LengthWidth::Eight);
    /// builder.create_dataset("samples")
    ///     .with_data(&[1, 2, 3])
    ///     .with_chunks(&[4])
    ///     .with_maxshape(&[MaxExtent::unlimited()]);
    /// builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// let mut samples = file.dataset("samples")?;
    /// samples.append(&[4_i32, 5])?;
    /// drop(samples);
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.dataset("samples")?.read::<i32>()?, [1, 2, 3, 4, 5]);
    /// assert_eq!(reopened.superblock().offset_size(), OffsetWidth::Two);
    /// assert_eq!(reopened.superblock().length_size(), LengthWidth::Eight);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Fopen")]
    pub fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::open_rw_with_options(path, FileAccessProperties::new())
    }

    /// Opens an existing file for reading and in-place editing with explicit access properties.
    ///
    /// The properties configure the locking policy (the `H5Pset_file_locking` analogue,
    /// [`FileAccessProperties::with_locking`]), the `fsync` cadence
    /// ([`FileAccessProperties::with_sync_policy`]), the metadata cache, and the file-wide
    /// chunk-cache default applied to datasets opened from this file. A read path, such as
    /// [`File::open_with_options`], takes the same [`FileAccessProperties`] value.
    ///
    /// [`FileAccessProperties::with_persisted_free_space_policy`] controls recovery of persisted
    /// free space. Strict parsing completes before allocator installation or page buffering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PersistedFreeSpace`] for a manager read or parse failure under
    /// [`PersistedFreeSpacePolicy::Strict`]. The error includes the decoded manager context and
    /// its cause. Other failures are the errors of [`open_rw`](Self::open_rw).
    pub fn open_rw_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_rw(path, properties)?),
        })
    }

    /// Open an existing file for **SWMR** (single-writer/multiple-reader) appending: skip the OS
    /// lock (which on Windows would block the reads of concurrent readers) and raise the
    /// superblock's SWMR-write flag so a reader may attach with [`File::open_swmr`], the C
    /// library's `H5F_ACC_SWMR_READ`, or h5py `swmr=True`.
    ///
    /// A reader from [`File::open`] holds a shared lock, which on Windows blocks the writes of
    /// this writer.
    ///
    /// Only immediate [`Dataset::append`](super::Dataset::append) is permitted, and only over the
    /// SWMR subset: an **unfiltered**, chunk-aligned append, so a concurrent reader
    /// only ever observes a consistent prefix. A filtered or non-chunk-aligned
    /// append returns [`Error::SwmrAppendUnsupported`].
    /// The staged edit surface (`write`/`set_attr`/`create_*`/`delete`/`copy`/
    /// `commit`) returns
    /// [`Error::SwmrStagedUnsupported`].
    /// [`close`](Self::close) clears the SWMR-write flag. A writer that exits
    /// without a clean close leaves it set: recover with
    /// [`clear_status_flags`](Self::clear_status_flags). While the flag stands, this
    /// open is rejected with
    /// [`Error::FileMarkedInUse`], which is what keeps a second writer off a
    /// file SWMR gives only one (no OS lock is held to do it).
    ///
    /// Requires a latest-format (version-3 superblock) file with no userblock,
    /// no persisted free space, and a strategy other than [`FileSpaceStrategy::Page`].
    /// Other files are rejected with
    /// [`Error::SwmrAppendUnsupported`]. The version-3 requirement is the C
    /// library's: neither library reads the SWMR-write flag back on an older
    /// superblock, so raising one there would announce the writer to nobody.
    ///
    /// The file writer writes a version 3 superblock under a lower bound of [`LibVer::V110`], set
    /// with [`FileBuilder::with_libver_bounds`](crate::FileBuilder::with_libver_bounds) or
    /// [`RepackOptions::with_libver_bounds`](crate::RepackOptions::with_libver_bounds). To edit a
    /// paged file without persisted free space, open it with [`open_rw`](Self::open_rw) and commit
    /// staged edits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SwmrAppendUnsupported`] if the file does not meet the requirements above,
    /// [`Error::FileMarkedInUse`] if the superblock marks it as open for writing,
    /// [`Error::Format`] if its metadata is malformed, or [`Error::Io`] if opening, reading,
    /// writing, or syncing fails.
    #[doc(alias = "H5F_ACC_SWMR_WRITE")]
    pub fn open_swmr_writer<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::open_swmr_writer_with_options(path, FileAccessProperties::new())
    }

    /// Opens an existing file for SWMR appending with explicit access properties.
    ///
    /// Reads and writes through bounded positioned I/O without buffering the whole file, applies
    /// the configured metadata cache, and applies the configured chunk cache as the file-wide
    /// default for datasets opened from this file. Ignores the locking policy because SWMR
    /// disables OS locking.
    ///
    /// Applies [`SyncPolicy`] to appends and to the superblock SWMR-write flag write. See
    /// [`open_swmr_writer`](Self::open_swmr_writer) for file and dataset requirements.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the caller configures a page buffer or an upper
    /// library-version bound below [`LibVer::V110`] in `properties`. Returns [`Error::Format`]
    /// if `properties` holds unsatisfiable library-version bounds or the file metadata is
    /// malformed, [`Error::Io`] if opening, reading, writing, or syncing fails, and
    /// [`Error::SwmrAppendUnsupported`] or [`Error::FileMarkedInUse`] as documented on
    /// [`open_swmr_writer`](Self::open_swmr_writer).
    pub fn open_swmr_writer_with_options<P: AsRef<Path>>(
        path: P,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Arc::new(FileInner::open_swmr_writer(path, properties)?),
        })
    }

    /// Clears superblock status flags left by an interrupted writer.
    ///
    /// Clears the flags used by ordinary and SWMR writers, including the crash mark of a
    /// page-buffered session ([`FileAccessProperties::with_page_buffer_size`]). This is equivalent
    /// to `h5clear --status` (`h5clear -s`). The other `h5clear` operations, such as removing a
    /// metadata cache image or changing the file size, are outside its scope. The superblock
    /// checksum is updated with the flags. A file whose flags are already clear is unchanged,
    /// as is a version 0 or 1 superblock.
    ///
    /// Use this method only after the writer has stopped. With locking enabled, it attempts to
    /// acquire an exclusive OS lock. A live SWMR writer runs without a lock and cannot be excluded
    /// by that check.
    ///
    /// Clearing the flags permits opening a file left marked by an interrupted writer. It does
    /// not repair corruption, validate data integrity, or guarantee that writing can safely
    /// continue. An interrupted page-buffer flush can leave silently incorrect data even when
    /// every checksum verifies, including fill values or bytes from a deleted object.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileLocked`] if another handle holds a conflicting lock, such as the shared
    /// lock of [`File::open`], and locking is enabled. Returns [`Error::Io`] if the file cannot be
    /// opened for reading and writing, or if locking, reading, writing, or synchronizing fails.
    /// Returns [`Error::Format`] if the superblock cannot be parsed or serialized.
    pub fn clear_status_flags(path: impl AsRef<Path>) -> Result<(), Error> {
        file_lock::clear_status_flags_at(path.as_ref())
    }

    /// Creates a new, empty HDF5 file at `path` and opens it for reading and
    /// writing, so its contents can be built entirely through owned handles
    /// ([`Group::create_dataset`](super::Group::create_dataset)/[`create_group`](super::Group::create_group),
    /// then [`commit`](Self::commit)).
    ///
    /// Replaces any existing file at `path`. The call locks the file before it truncates it, so a
    /// file that another handle holds locked is left unchanged, and a failure after the truncation
    /// loses the previous contents. For an all-at-once write, use
    /// [`FileBuilder`](crate::FileBuilder) instead.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileLocked`] if another handle holds a conflicting lock on an existing file
    /// at `path`, such as the shared lock of [`File::open`], and the other errors of
    /// [`File::create_with_options`].
    #[doc(alias = "H5Fcreate")]
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::create_with_options(
            path,
            FileCreateProperties::new(),
            FileAccessProperties::new(),
        )
    }

    /// Creates an empty HDF5 file and opens it for reading and editing.
    ///
    /// Mirrors `H5Fcreate(name, flags, fcpl_id, fapl_id)`: `create` carries the
    /// creation properties recorded in the new file (userblock, file-space
    /// strategy, address and length widths, library-version bounds, root link policy), and
    /// `access` the properties governing
    /// the handle returned (locking policy, `fsync` cadence, chunk cache). Both are values, so a
    /// layout defined once can be reused across every file an application writes.
    ///
    /// Replaces any existing file at `path`, as [`File::create`] does. The locking policy in
    /// `access` governs the lock the call takes before it truncates the file, and the handle
    /// returned holds that lock.
    ///
    /// The writer checks content and allocation against the widths in `create`. The editor
    /// preserves those widths throughout subsequent appends and commits. A file created with
    /// [`FileSpaceStrategy::Page`] and persistence enabled supports
    /// immediate [`Dataset::append`](super::Dataset::append) and staged commits. With persistence
    /// disabled, staged edits use bounded positioned I/O under the restrictions documented by
    /// [`File::open_rw`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the creation and access properties cannot be used
    /// together, such as a page buffer combined with [`SyncPolicy::Always`], nonpersistent PAGE
    /// allocation, or a lower library-version bound below [`LibVer::V110`].
    /// These combinations are rejected before writing. Returns [`Error::Format`] if content or
    /// allocation exceeds the selected widths, or if the library-version bounds in `access` are
    /// unsatisfiable. Returns [`Error::FileLocked`] if another handle holds a conflicting lock on
    /// an existing file at `path`, such as the shared lock of [`File::open`], and the file stays
    /// unchanged. Other failures are the build errors, the
    /// [`Error::Io`] of opening, locking, and writing `path`, and the
    /// [`File::open_rw_with_options`] errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{LengthWidth, MaxExtent, OffsetWidth};
    /// use hdf5_pure_engine::{File, FileAccessProperties, FileCreateProperties};
    ///
    /// # let directory = tempfile::tempdir()?;
    /// let path = directory.path().join("created.h5");
    /// let file = File::create_with_options(
    ///     &path,
    ///     FileCreateProperties::new()
    ///         .with_offset_width(OffsetWidth::Eight)
    ///         .with_length_width(LengthWidth::Two),
    ///     FileAccessProperties::new(),
    /// )?;
    /// let max = MaxExtent::fixed(12)?;
    /// let mut samples = file.root().create_dataset("samples", |dataset| {
    ///     dataset.with_data(&[1, 2]).with_chunks(&[4])
    ///         .with_maxshape(&[max]);
    /// })?;
    /// file.commit()?;
    /// samples.append_staged(|append| { append.append(&[3, 4]); })?;
    /// file.commit()?;
    /// samples.append(&[5_i32, 6])?;
    /// drop(samples);
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.dataset("samples")?.read::<i32>()?, [1, 2, 3, 4, 5, 6]);
    /// assert_eq!(reopened.superblock().offset_size(), OffsetWidth::Eight);
    /// assert_eq!(reopened.superblock().length_size(), LengthWidth::Two);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_with_options<P: AsRef<Path>>(
        path: P,
        create: FileCreateProperties,
        access: FileAccessProperties,
    ) -> Result<Self, Error> {
        // Reject a pair the editing session below would reject, before anything is
        // written: this call promises a file *and* an open handle, and half of
        // that is worse than neither.
        if let Some(reason) = crate::edit::create_would_refuse_reopen(
            &create,
            access.page_buffer_size(),
            access.sync_policy(),
        ) {
            return Err(Error::EditUnsupported(reason));
        }
        LibVer::resolve_writable(access.libver_bounds())?;
        let mut builder = crate::writer::FileBuilder::new();
        builder.with_create_properties(create);
        let bytes = builder.finish()?;
        let path = path.as_ref();
        let mut file = FileBackend::create_exclusive(path, access.locking().into())?;
        file.write_all_at(0, &bytes)?;
        Ok(Self {
            inner: Arc::new(FileInner::edit_locked(file, path, access)?),
        })
    }
}

// H5F__super_read in src/H5Fsuper.c, HDF5 1.14.6, exempts initial SWMR reads from the EOF
// completeness check for superblock version 3 and later.
const SWMR_SUPERBLOCK_VERSION: SuperblockVersion = SuperblockVersion::Three;
