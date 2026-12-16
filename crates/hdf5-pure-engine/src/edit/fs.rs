//! Filesystem-backed [`WriteEngine`] opening methods.
//!
//! The path constructors open a [`FileBackend`] at a [`Path`] and acquire any requested OS advisory
//! lock through [`file_lock`]. [`WriteEngine::open_rw_prepared`] and
//! [`WriteEngine::open_swmr_prepared`] take a [`FileBackend`] that the caller has opened. All of
//! them delegate metadata parsing and session setup to [`WriteEngine::open_prepared_storage`].

use alloc::boxed::Box;
#[cfg(test)]
use core::ops::Range;
use std::path::Path;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::AtomicU64;

use hdf5_pure_core::__private::SuperblockStatusFlagsExt;
use hdf5_pure_core::SuperblockStatusFlags;
use hdf5_pure_core::SuperblockVersion;
#[cfg(test)]
use hdf5_pure_metadata::__private::superblock;

use super::OpeningBuffering;
use super::OpeningSession;
use super::PersistedFreeSpacePolicy;
use super::SyncPolicy;
use super::WriteEngine;
use crate::error::Error;
use crate::file_lock;
#[cfg(any(test, doc))]
use crate::file_lock::FileLocking;
#[cfg(test)]
use crate::image::CountingImage;
#[cfg(test)]
use crate::image::LoggedStore;
#[cfg(test)]
use crate::image::TornWriteImage;
#[cfg(test)]
use crate::image::WriteBuffering;
use crate::image::{BufferedStorage, EditImage, FileBackend};
#[cfg(test)]
use crate::page_publication_failure::{PagePublicationFailure, PublicationFailureImage};
use crate::source::MetadataCacheConfig;
#[cfg(test)]
use crate::source::SourceReader;

impl WriteEngine {
    /// Opens an existing HDF5 file for in-place editing under an explicit
    /// file-locking policy.
    ///
    /// Retains a read/write handle and reads through it with positioned I/O. Under
    /// [`FileLocking::Enabled`], acquires an exclusive OS advisory lock so the file
    /// cannot be opened concurrently by another writer or reader. The operating system
    /// releases the lock when the session is dropped or the process exits.
    /// `HDF5_USE_FILE_LOCKING` overrides `locking`, as in the C library.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileLocked`] if the file is already locked, [`Error::EditUnsupported`] if
    /// the file is not a supported target, and the other acquisition and metadata errors of
    /// `open_imaged`.
    #[cfg(any(test, doc))]
    pub fn open_with_locking<P: AsRef<Path>>(path: P, locking: FileLocking) -> Result<Self, Error> {
        Self::open_imaged(path.as_ref(), locking, |handle, len| {
            Ok(Self::handle_image(
                handle,
                len,
                MetadataCacheConfig::default(),
            ))
        })
    }

    /// Opens a strict bounded session with shared image-read counters.
    ///
    /// # Errors
    ///
    /// Returns the acquisition, metadata, and backing errors of
    /// [`open_prepared`](Self::open_prepared).
    #[cfg(test)]
    pub(crate) fn open_prepared_counting(
        path: &Path,
        bytes: Arc<AtomicU64>,
        calls: Arc<AtomicU64>,
    ) -> Result<OpeningSession, Error> {
        Self::open_prepared(
            path,
            FileLocking::Enabled,
            PersistedFreeSpacePolicy::Strict,
            |handle, len| {
                Ok(Box::new(
                    CountingImage::new(
                        Self::handle_image(handle, len, MetadataCacheConfig::disabled()),
                        bytes,
                        Arc::default(),
                    )
                    .with_read_calls(calls),
                ))
            },
        )
    }

    /// Opens a handle-backed PAGE session configured to inject one publication error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] unless the file uses nonpersistent PAGE allocation.
    /// Returns the opening or buffering error if the session cannot be configured.
    #[cfg(test)]
    pub(crate) fn open_page_publication_failure(
        path: &Path,
        failure: PagePublicationFailure,
        gathered: bool,
    ) -> Result<Self, Error> {
        let mut session = Self::open_imaged(path, FileLocking::Enabled, |handle, len| {
            let inner = BufferedStorage::new(
                LoggedStore::new(handle),
                len,
                MetadataCacheConfig::disabled(),
            );
            let publication_offset = superblock::read(&SourceReader::new(&inner))?.address.get();
            Ok(Box::new(PublicationFailureImage::new(
                inner,
                publication_offset,
                failure,
            )))
        })?;
        if session.fresh_page_boundary.is_none() {
            return Err(Error::EditUnsupported(
                "publication failure crosschecks require non-persistent PAGE allocation",
            ));
        }
        if !gathered {
            session
                .image
                .set_write_buffering(WriteBuffering::Unbuffered)?;
        }
        Ok(session)
    }

    /// Opens a locked session behind a [`TornWriteImage`] that fails writes overlapping `fails`.
    ///
    /// Uses [`FileLocking::Enabled`] and [`MetadataCacheConfig::disabled`]. On the first write
    /// overlapping `fails`, [`TornWriteImage`] writes and flushes the bytes before returning an
    /// error. Later writes overlapping `fails` return an error without writing.
    ///
    /// # Errors
    ///
    /// Returns the acquisition, metadata, and backing errors of [`open_imaged`](Self::open_imaged).
    #[cfg(test)]
    pub(crate) fn open_torn_writes(path: &Path, fails: Range<u64>) -> Result<Self, Error> {
        Self::open_imaged(path, FileLocking::Enabled, |handle, len| {
            Ok(Box::new(TornWriteImage::new(
                BufferedStorage::new(
                    LoggedStore::new(handle),
                    len,
                    MetadataCacheConfig::disabled(),
                ),
                fails,
            )))
        })
    }

    /// Opens a bounded session whose image counts the bytes read through it into `read_bytes`.
    ///
    /// Uses [`FileLocking::Enabled`], [`MetadataCacheConfig::disabled`], and batched appends.
    /// The counter is shared with the caller so a test can assert how much of the file an
    /// operation reads.
    ///
    /// # Errors
    ///
    /// Returns the acquisition, metadata, and backing errors of [`open_imaged`](Self::open_imaged).
    #[cfg(test)]
    pub(crate) fn open_bounded_counting(
        path: &Path,
        read_bytes: Arc<AtomicU64>,
    ) -> Result<Self, Error> {
        let mut session = Self::open_imaged(path, FileLocking::Enabled, |handle, len| {
            Ok(Box::new(CountingImage::new(
                Self::handle_image(handle, len, MetadataCacheConfig::disabled()),
                read_bytes,
                Arc::default(),
            )))
        })?;
        session.batched_appends = true;
        Ok(session)
    }

    /// Opens a bounded session under `policy` whose image counts `fsync` calls into `syncs`.
    ///
    /// Uses [`FileLocking::Enabled`], [`MetadataCacheConfig::disabled`], and batched appends,
    /// matching the bounded backing [`File::open_rw`](crate::File::open_rw) constructs. The
    /// counter is shared with the caller so a test can verify the synchronization calls a write
    /// path issues.
    ///
    /// # Errors
    ///
    /// Returns the acquisition, metadata, and backing errors of [`open_imaged`](Self::open_imaged).
    #[cfg(test)]
    pub(crate) fn open_sync_counting(
        path: &Path,
        policy: SyncPolicy,
        syncs: Arc<AtomicU64>,
    ) -> Result<Self, Error> {
        let mut session = Self::open_imaged(path, FileLocking::Enabled, |handle, len| {
            Ok(Box::new(CountingImage::new(
                Self::handle_image(handle, len, MetadataCacheConfig::disabled()),
                Arc::default(),
                syncs,
            )))
        })?;
        session.batched_appends = true;
        session.set_sync_policy(policy);
        Ok(session)
    }

    /// Opens a writable session under the selected persisted-manager policy.
    ///
    /// Metadata and acquisition errors are returned directly. Discards pending reader metadata
    /// and returns the mutable engine.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for unsupported layouts and the other errors of
    /// [`open_rw_prepared`](Self::open_rw_prepared).
    #[cfg(any(test, doc))]
    pub(crate) fn open_rw(
        path: &Path,
        cache: MetadataCacheConfig,
        locking: FileLocking,
        policy: PersistedFreeSpacePolicy,
    ) -> Result<Self, Error> {
        let file = FileBackend::open_exclusive(path, locking.into())?;
        Self::open_rw_prepared(file, path, cache, policy).map(OpeningSession::into_engine)
    }

    /// Opens a handle-backed writable session with pending extension facts.
    ///
    /// The caller has applied the locking policy to `file`.
    ///
    /// # Errors
    ///
    /// Returns the metadata and backing errors of [`open_prepared`](Self::open_prepared).
    pub(crate) fn open_rw_prepared(
        file: FileBackend,
        path: &Path,
        cache: MetadataCacheConfig,
        policy: PersistedFreeSpacePolicy,
    ) -> Result<OpeningSession, Error> {
        let mut opened = Self::open_prepared_file(
            file,
            path,
            policy,
            OpeningBuffering::OperationGathered,
            |handle, len| Ok(Self::handle_image(handle, len, cache)),
        )?;
        opened.session.batched_appends = true;
        Ok(opened)
    }

    /// Opens an existing file for SWMR writing with bounded positioned I/O.
    ///
    /// Disables OS locking and raises the superblock's SWMR-write consistency flag through
    /// [`open_swmr_prepared`](Self::open_swmr_prepared) with the default metadata cache.
    /// Discards pending reader metadata and returns the mutable engine.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`open_swmr_prepared`](Self::open_swmr_prepared).
    #[cfg(any(test, doc))]
    pub(crate) fn open_swmr_writer<P: AsRef<Path>>(
        path: P,
        sync_policy: SyncPolicy,
    ) -> Result<Self, Error> {
        let path = path.as_ref();
        Self::open_swmr_prepared(
            FileBackend::open_rw(path)?,
            path,
            MetadataCacheConfig::default(),
            sync_policy,
        )
        .map(OpeningSession::into_engine)
    }

    /// Opens a bounded SWMR writer and invalidates opening facts before writing status flags.
    ///
    /// Leaves `file` unlocked and reads through positioned I/O with `cache`. Leaves
    /// [`batched_appends`](Self::batched_appends) disabled so each append call publishes in one
    /// step. Reader construction reads shared-message metadata after the flag write.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SwmrAppendUnsupported`] unless the file has a version 3 superblock,
    /// no userblock, no persisted free space, and no nonpersistent PAGE allocation. Returns
    /// opening errors from [`open_prepared`](Self::open_prepared) and publication errors from
    /// [`set_consistency_flags`](Self::set_consistency_flags).
    pub(crate) fn open_swmr_prepared(
        file: FileBackend,
        path: &Path,
        cache: MetadataCacheConfig,
        sync_policy: SyncPolicy,
    ) -> Result<OpeningSession, Error> {
        // Gathered writes could reach a concurrent SWMR reader out of order.
        let mut opened = Self::open_prepared_file(
            file,
            path,
            PersistedFreeSpacePolicy::Tolerant,
            OpeningBuffering::Unbuffered,
            |handle, len| Ok(Self::handle_image(handle, len, cache)),
        )?;
        let session = &mut opened.session;
        // Before the flag write below, which is a durability point like any
        // other: a caller that requested no `fsync` gets none, and the flag still
        // reaches every other process, which reads it from the operating system.
        session.set_sync_policy(sync_policy);
        if session.fresh_page_boundary.is_some() {
            return Err(Error::SwmrAppendUnsupported(
                "SWMR writing of PAGE files without persisted free space is unsupported; \
                 use File::open_rw with staged edits and File::commit",
            ));
        }
        if session.context.superblock().version() != SuperblockVersion::Three {
            return Err(Error::SwmrAppendUnsupported(
                "SWMR writing requires a version 3 superblock, and this file's is older; write \
                 or repack it with a lower library-version bound of LibVer::V110",
            ));
        }
        if !session.context.superblock().base_address().is_zero() || session.persist.is_some() {
            return Err(Error::SwmrAppendUnsupported(
                "SWMR writing requires a file with no userblock and no persisted free-space",
            ));
        }
        session.swmr_mode = true;
        if session.space.is_enabled() {
            session.aggregation = None;
        }
        // The flag write invalidates facts even when accepted references overlap the superblock.
        opened.shared_table = None;
        session.set_consistency_flags(SuperblockStatusFlags::swmr_write_marked())?;
        Ok(opened)
    }

    /// Wraps `file` in a store-backed [`BufferedStorage`] using [`FileBackend`].
    #[cfg(not(test))]
    fn handle_image(
        file: FileBackend,
        len: u64,
        cache: MetadataCacheConfig,
    ) -> Box<dyn EditImage + Send> {
        Box::new(BufferedStorage::new(file, len, cache))
    }

    /// Wraps `file` in a store-backed [`BufferedStorage`] using [`LoggedStore`] and [`FileBackend`].
    #[cfg(test)]
    pub(crate) fn handle_image(
        file: FileBackend,
        len: u64,
        cache: MetadataCacheConfig,
    ) -> Box<dyn EditImage + Send> {
        Box::new(BufferedStorage::new(LoggedStore::new(file), len, cache))
    }

    /// Opens a session with tolerant persisted free-space recovery.
    ///
    /// Calls the image constructor with the handle and physical file length after parsing
    /// the superblock and File Space Info.
    ///
    /// # Errors
    ///
    /// Returns the acquisition and parsing errors of
    /// [`open_imaged_with_policy`](Self::open_imaged_with_policy).
    #[cfg(any(test, doc))]
    pub(super) fn open_imaged(
        path: &Path,
        locking: FileLocking,
        build: impl FnOnce(FileBackend, u64) -> Result<Box<dyn EditImage + Send>, Error>,
    ) -> Result<Self, Error> {
        Self::open_imaged_with_policy(path, locking, PersistedFreeSpacePolicy::Tolerant, build)
    }

    /// Parses opening metadata before constructing the editing image.
    ///
    /// Under [`PersistedFreeSpacePolicy::Strict`], reads the complete persisted manager set and
    /// extension allocation ranges before calling `build`. Strict metadata parsing failures occur
    /// before allocator installation or page buffering. Calls `build` with the handle and
    /// physical file length. Discards pending reader metadata and returns the mutable engine.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for opening failures, and for superblock or extension read failures
    /// under the strict policy. Returns [`Error::FileLocked`] for a lock conflict,
    /// [`Error::FileMarkedInUse`] for writer status
    /// flags, or [`Error::PersistedFreeSpace`] for a strict manager read or parse failure.
    /// Returns [`Error::Format`] for invalid opening metadata or address arithmetic.
    /// Other failures are the errors of `build` and backing configuration.
    #[cfg(any(test, doc))]
    pub(super) fn open_imaged_with_policy(
        path: &Path,
        locking: FileLocking,
        policy: PersistedFreeSpacePolicy,
        build: impl FnOnce(FileBackend, u64) -> Result<Box<dyn EditImage + Send>, Error>,
    ) -> Result<Self, Error> {
        Self::open_prepared(path, locking, policy, build).map(OpeningSession::into_engine)
    }

    /// Parses opening metadata before constructing the editing image and pending handoff.
    ///
    /// Under [`PersistedFreeSpacePolicy::Strict`], reads the complete persisted manager set and
    /// extension allocation ranges before calling `build`. Calls `build` with the handle and
    /// physical file length. The image constructor and buffering setup preserve source content
    /// while the pending message outcome is retained.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for opening failures, and for superblock or extension read failures
    /// under the strict policy. Returns [`Error::FileLocked`] for a lock conflict,
    /// [`Error::FileMarkedInUse`] for writer status flags, or [`Error::PersistedFreeSpace`] for
    /// a strict manager read or parse failure. Returns [`Error::Format`] for invalid opening
    /// metadata or address arithmetic. Other failures are the errors of `build` and backing
    /// configuration.
    #[cfg(any(test, doc))]
    pub(super) fn open_prepared(
        path: &Path,
        locking: FileLocking,
        policy: PersistedFreeSpacePolicy,
        build: impl FnOnce(FileBackend, u64) -> Result<Box<dyn EditImage + Send>, Error>,
    ) -> Result<OpeningSession, Error> {
        Self::open_prepared_file(
            FileBackend::open_exclusive(path, locking.into())?,
            path,
            policy,
            OpeningBuffering::OperationGathered,
            build,
        )
    }

    fn open_prepared_file(
        file: FileBackend,
        path: &Path,
        policy: PersistedFreeSpacePolicy,
        buffering: OpeningBuffering,
        build: impl FnOnce(FileBackend, u64) -> Result<Box<dyn EditImage + Send>, Error>,
    ) -> Result<OpeningSession, Error> {
        Self::open_prepared_storage(
            file,
            file_lock::OpenTarget::path(path),
            policy,
            buffering,
            build,
        )
    }
}
