//! Reading API: File, Dataset, and Group handles for reading HDF5 files.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
#[cfg(test)]
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use core::ops::{Range, RangeBounds};

use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
#[cfg(test)]
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
#[cfg(any(doc, test))]
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::FilterId;
#[cfg(test)]
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::H5Compound;
use hdf5_pure_core::Hyperslab;
use hdf5_pure_core::IterationOrder;
use hdf5_pure_core::Link;
use hdf5_pure_core::LinkName;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
#[cfg(not(feature = "std"))]
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::ObjectTimestamps;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SoftLink;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_core::VlenStringReadOptions;
use hdf5_pure_data::__private as read_execution;
use hdf5_pure_data::__private::NumericDecoder;
use hdf5_pure_data::__private::NumericReadTarget;
use hdf5_pure_data::__private::ReadRegion;
use hdf5_pure_data::__private::RegionReadPlan;
use hdf5_pure_data::__private::RegionRequest;
use hdf5_pure_data::__private::{self as data, ElementDecoder};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FillValueMessage;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkProjectionError;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectClass;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_format::__private::SharedMessageRef;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::FileIdentity;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageBounds;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::OpeningMetadata;
use hdf5_pure_metadata::__private::attribute::StoredAttribute;
use hdf5_pure_metadata::__private::chunk_index::ChunkFiltering;
use hdf5_pure_metadata::__private::global_heap::CachedGlobalHeapCollection;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v1::GroupEntry;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::group::v2::storage::{
    DenseLinkInspectionError, GroupLinkInspectionError,
};
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_metadata::__private::superblock::LocatedSuperblock;

use self::dataset_reader::CachedWholeRead;
use self::dataset_reader::DatasetReader;
use self::dataset_reader::ElementRead;
use self::dataset_state::{DatasetMessages, DatasetState};
#[cfg(doc)]
use self::header_messages::HeaderMessages;
use self::read_section::ReadSection;
use self::sync::{CachedState, CloseState, CloseStatus, ReadWriteLock, RevisionCounter, Shared};
use crate::LinkPhaseChange;
use crate::appender::{BufferedAppender, OwnedBufferedAppender};
use crate::chunk_cache::{CachePass, ChunkCache, ChunkCacheConfig, ChunkCacheStats};
use crate::chunked_write::{PartialEdgeFiltering, PartialEdgeFilteringExt as _};
use crate::creation_order::CreationOrder;
use crate::data_read;
use crate::edit::AppendBuilder;
use crate::edit::AppendGeometry;
use crate::edit::AppendOptions;
use crate::edit::AppendTarget;
use crate::edit::CreationId;
use crate::edit::CreationState;
#[cfg(any(feature = "fs", test))]
use crate::edit::OpeningSession;
use crate::edit::PersistedFreeSpacePolicy;
use crate::edit::StagedChild;
use crate::edit::StagedKind;
use crate::edit::StagedMeta;
use crate::edit::StagedTarget;
use crate::edit::SyncPolicy;
use crate::edit::WriteEngine;
use crate::element::H5Element;
use crate::error::{Error, FormatError};
use crate::file_create_properties::FileCreateProperties;
use crate::file_lock::{self, FileLocking, OpenIntent, OpenTarget, WriteMarkPolicy};
use crate::file_space_info::FileSpaceInfo;
use crate::file_writer::source::AttributeReconstruction;
use crate::filter_pipeline::FilterPipeline;
use crate::free_sections::FreeSections;
use crate::free_sections::PersistedFreeSections;
use crate::free_sections::PersistedFreeSectionsExt as _;
use crate::free_sections::ReusableSpaceStats;
use crate::layout_info::{
    Chunk, ChunkExt as _, ChunkIndex, ChunkIndexExt as _, ContiguousStorage, Filter, Layout,
};
use crate::libver::LibVer;
use crate::object_path::{ObjectPath, ObjectPathBuf, PathComponent, PathComponentBuf};
#[cfg(not(feature = "std"))]
use crate::source::BytesSource;
use crate::source::MetadataCacheConfig;
use crate::source::MetadataCacheStats;
use crate::source::MetadataCachingSource;
use crate::source::OpenedSource;
use crate::source::OriginalSource as _;
#[cfg(test)]
use crate::source::PhysicalView;
#[cfg(all(feature = "std", any(test, doc)))]
use crate::source::ReadSeekSource;
use crate::source::Source;
use crate::source::SourceReader;
use crate::source::ValidatedSource;
#[cfg(doc)]
use crate::swmr_source::SWMR_METADATA_READ_ATTEMPTS;
#[cfg(feature = "fs")]
use crate::swmr_source::SwmrSource;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::types;
#[expect(
    deprecated,
    reason = "Dataset::dtype returns deprecated DType for compatibility"
)]
use crate::types::DType;

mod attrs;
mod dataset_reader;
mod dataset_state;
#[cfg(feature = "fs")]
mod fs;
mod header_messages;
mod iter_epoch;
mod links;
mod parsed_header;
mod read_section;
mod sync;

pub use self::attrs::Attrs;
#[cfg(test)]
pub(crate) use self::attrs::{attr_datatypes_map, attrs_map, collect_attrs};
#[cfg(feature = "fs")]
pub use self::fs::is_hdf5;
pub use self::links::Links;
pub(crate) use parsed_header::ParsedHeader;

#[cfg(test)]
#[cfg(feature = "fs")]
pub(crate) mod session_observer;
#[cfg(test)]
#[cfg(feature = "fs")]
pub(crate) mod test_util;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "fs")]
mod native_crosschecks;

// ---------------------------------------------------------------------------
// File
// ---------------------------------------------------------------------------

/// Owned, thread-safe view of a [`File`]'s byte source and [`AddressMap`] for streaming raw
/// chunks.
///
/// Wraps a cloned [`File`] under `std`. Without `std`, clones the underlying [`Arc`]-backed
/// buffer or uncached [`Source`] so verbatim chunk streaming implements `Send + Sync` while
/// [`File`] uses [`alloc::rc::Rc`].
pub(crate) struct RawChunkSource {
    #[cfg(feature = "std")]
    file: File,
    #[cfg(not(feature = "std"))]
    backing: RawChunkBacking,
    #[cfg(not(feature = "std"))]
    address_map: AddressMap,
}

impl RawChunkSource {
    pub(crate) fn address_map(&self) -> AddressMap {
        #[cfg(feature = "std")]
        {
            self.file.address_map()
        }
        #[cfg(not(feature = "std"))]
        {
            self.address_map
        }
    }

    /// Calls `f` with the file's byte source, holding an editing session's read lock meanwhile.
    pub(crate) fn with_source<R>(
        &self,
        f: impl FnOnce(&dyn Source) -> Result<R, FormatError>,
    ) -> Result<R, FormatError> {
        #[cfg(feature = "std")]
        {
            self.file
                .inner
                .with_open_read_section(|section| f(section.source()))
                .ok_or_else(|| FormatError::Source(String::from("file is closed")))?
        }
        #[cfg(not(feature = "std"))]
        {
            match &self.backing {
                RawChunkBacking::Empty => f(&BytesSource::new(&[])),
                RawChunkBacking::InMemory(bytes) => f(&BytesSource::new(bytes.as_slice())),
                RawChunkBacking::Streaming(source) => f(source.as_ref()),
            }
        }
    }
}

#[cfg(not(feature = "std"))]
enum RawChunkBacking {
    Empty,
    InMemory(Arc<Vec<u8>>),
    Streaming(Arc<dyn Source + Send + Sync>),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum BackendKind {
    Edit,
    InMemory,
    Streaming,
    #[cfg(feature = "fs")]
    Swmr,
}

impl BackendKind {
    const fn is_immutable_read_only(self) -> bool {
        match self {
            Self::InMemory | Self::Streaming => true,
            Self::Edit => false,
            #[cfg(feature = "fs")]
            Self::Swmr => false,
        }
    }
}

#[derive(Clone, Copy)]
struct ClosedSnapshot {
    file_size: u64,
    #[cfg(feature = "std")]
    object_changes: u64,
}

enum BackendSlot {
    Closed(ClosedSnapshot),
    Open(Backend),
}

impl BackendSlot {
    const fn as_open(&self) -> Option<&Backend> {
        match self {
            Self::Open(backend) => Some(backend),
            Self::Closed(_) => None,
        }
    }

    const fn as_open_mut(&mut self) -> Option<&mut Backend> {
        match self {
            Self::Open(backend) => Some(backend),
            Self::Closed(_) => None,
        }
    }

    fn close_with(&mut self, snapshot: ClosedSnapshot) -> Option<Backend> {
        match core::mem::replace(self, Self::Closed(snapshot)) {
            Self::Open(backend) => Some(backend),
            Self::Closed(_) => None,
        }
    }
}

/// Backing store for a [`File`]: an in-memory buffer ([`File::from_bytes`]), a
/// [`Source`] that reads regions on demand (`File::open`, [`File::from_source`]), a positioned
/// SWMR source (`File::open_swmr`), or an editing session (`File::open_rw`,
/// `File::open_swmr_writer`).
enum Backend {
    #[cfg(feature = "std")]
    InMemory(Vec<u8>),
    #[cfg(not(feature = "std"))]
    InMemory(Arc<Vec<u8>>),
    #[cfg(feature = "std")]
    Streaming(Box<dyn Source + Send + Sync>),
    #[cfg(not(feature = "std"))]
    Streaming(Box<StreamingSource>),
    #[cfg(feature = "fs")]
    Swmr(Box<SwmrSource>),
    /// A read-write file opened with `File::open_rw`: a [`WriteEngine`] (exclusive OS lock + staged
    /// edit queues + append geometry cache), so owned handles can
    /// both read and mutate in place. Handle write methods route to the engine,
    /// and `File::commit` applies staged structural edits.
    ///
    /// Reads go through the session's handle-backed image through
    /// [`with_read_section`](FileInner::with_read_section). Boxed to keep the `Backend` enum small.
    #[cfg_attr(
        not(any(feature = "fs", test)),
        expect(
            dead_code,
            reason = "constructed by `reader::fs` and portable edit tests"
        )
    )]
    Edit(Box<WriteEngine>),
}

impl Backend {
    const fn kind(&self) -> BackendKind {
        match self {
            Self::InMemory(_) => BackendKind::InMemory,
            Self::Streaming(_) => BackendKind::Streaming,
            #[cfg(feature = "fs")]
            Self::Swmr(_) => BackendKind::Swmr,
            Self::Edit(_) => BackendKind::Edit,
        }
    }

    fn file_size(&self) -> u64 {
        match self {
            Self::InMemory(bytes) => bytes.len() as u64,
            #[cfg(feature = "std")]
            Self::Streaming(source) => source.len(),
            #[cfg(not(feature = "std"))]
            Self::Streaming(source) => source.as_source().len(),
            #[cfg(feature = "fs")]
            Self::Swmr(swmr) => swmr.refreshed_len(),
            Self::Edit(engine) => engine.opened_source().len(),
        }
    }

    #[cfg(feature = "std")]
    fn object_changes(&self) -> u64 {
        match self {
            Self::Edit(engine) => engine.object_changes(),
            Self::InMemory(_) | Self::Streaming(_) => 0,
            #[cfg(feature = "fs")]
            Self::Swmr(_) => 0,
        }
    }
}

/// Pairs the uncached [`Source`] with an optional [`MetadataCachingSource`] so
/// [`File::raw_chunk_source`] can clone the raw source under `no_std`.
#[cfg(not(feature = "std"))]
struct StreamingSource {
    raw: Arc<dyn Source + Send + Sync>,
    cached: Option<MetadataCachingSource<SharedSource>>,
}

#[cfg(not(feature = "std"))]
impl StreamingSource {
    fn new<S: Source + Send + Sync + 'static>(source: S, config: MetadataCacheConfig) -> Self {
        let raw: Arc<dyn Source + Send + Sync> = Arc::new(source);
        let cached = config
            .is_enabled()
            .then(|| MetadataCachingSource::new(SharedSource(Arc::clone(&raw)), config));
        Self { raw, cached }
    }

    fn as_source(&self) -> &(dyn Source + Send) {
        match &self.cached {
            Some(cached) => cached,
            None => self.raw.as_ref(),
        }
    }
}

/// [`Source`] adapter over a shared [`Arc`] trait object.
#[cfg(not(feature = "std"))]
struct SharedSource(Arc<dyn Source + Send + Sync>);

#[cfg(not(feature = "std"))]
impl Source for SharedSource {
    fn len(&self) -> u64 {
        self.0.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.0.read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.0.read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.0.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.0.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.0.read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.0.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.0.reset_metadata_cache_stats()
    }
}

/// What an operation through a file's write session can do to it, which is what
/// decides how much of an object handle's memo it invalidates — and, with it,
/// which edit surface the operation is using.
///
/// One variant carries both because they coincide: the *staged* surface is the
/// one that commits, and a commit is the only thing that moves an object header,
/// so [`Relocating`](Self::Relocating) is exactly the surface a SWMR writer
/// refuses. An operation off that surface that could relocate would break the
/// pairing and would have to say which it was separately.
#[derive(Clone, Copy)]
enum Change {
    /// Stages or applies commit edits, which can delete objects or relocate undersized headers.
    ///
    /// Staging an edit counts too, though it writes nothing: a pending edit can relocate an
    /// undersized header or remove a target once committed, so an address-only handle becomes
    /// stale against it. Invalidates a handle's address as well as the header it parsed.
    ///
    /// This is the staged surface, which a SWMR writer rejects.
    Relocating,
    /// Changes bytes without moving any object header: an immediate
    /// [`Dataset::append`], which rewrites the dataset's dimension where its
    /// header stands, and the free-space and status-flag bookkeeping a session's
    /// teardown rewrites where it stands. Invalidates the parsed header alone,
    /// which is what lets a handle reached by object reference — the one kind
    /// with no name to look itself up by — go on appending.
    InPlace,
    /// Changes nothing a handle can observe: a durability barrier over writes
    /// the operations that made them already accounted for, or a question whose
    /// answer the engine caches. Invalidates no memo.
    ///
    /// Distinct from not going through the gate at all, which is what a *read*
    /// does: these still need the write session, and still need the file to be
    /// open for writing and unsealed.
    Nothing,
}

#[derive(Clone, Copy)]
enum LayoutMutation {
    Committed,
    Uncommitted,
}

/// Where an object handle's header sits, and what that answer holds as of.
///
/// A handle names its object — by path, or by the address a reference gave it —
/// and this is a memo of what that name last resolved to. See
/// [`ReadSection::locate`], which takes one, and the two counters it reads.
#[derive(Clone, Copy)]
struct Resolution {
    content_revision: u64,
    address_revision: u64,
    address: u64,
}

/// The pair of revisions read *before* a resolution is worked out, which the
/// answer is then labelled with.
///
/// Splitting the reads from the address is what keeps the order right at every
/// call site: there is no way to label an address with a revision taken after
/// it, which would claim a freshness the address does not have. See
/// [`ReadSection::locate`].
#[derive(Clone, Copy)]
struct Revisions {
    content: u64,
    address: u64,
    committed: u64,
}

impl Revisions {
    /// Label `address` as worked out at these revisions.
    const fn at(self, address: u64) -> Resolution {
        Resolution {
            content_revision: self.content,
            address_revision: self.address,
            address,
        }
    }
}

/// File-access properties applied when opening an HDF5 file.
///
/// This is the `hdf5-pure` analogue of an HDF5 **file access property list**
/// (`fapl`): one value carrying every access-time setting, built once and passed
/// to whichever open a caller reaches for, exactly as a `fapl` is handed to
/// `H5Fopen`. Every `*_with_options` constructor on [`File`] accepts it, so a
/// read path and a read-write path can share one configuration.
///
/// The `Properties` suffix means this type represents a file access property list. It is a
/// [`Copy`] value with no handle to create or close, runtime property registry, or fallible setter.
///
/// - The metadata cache (`H5Pset_mdc_config`) applies to positioned, custom-source, SWMR reader,
///   SWMR writer, and read-write opens. An in-memory open holds the whole file in one buffer.
/// - The chunk cache (`H5Pset_cache`) is the file-wide default for datasets
///   opened from any backend, overridable per dataset with
///   [`DatasetAccessProperties`].
/// - The locking policy (`H5Pset_file_locking`) applies to `File::open_with_options`,
///   `File::open_rw_with_options`, and `File::create_with_options`. Its default differs between
///   them, see [`with_locking`](Self::with_locking). The SWMR reader and writer run without a lock.
/// - The write-mark policy applies to the read-only opens, and has no C
///   counterpart: `H5Fopen` refuses a file marked open for write with no
///   override, where [`with_write_mark_policy`](Self::with_write_mark_policy)
///   can admit a snapshot read of one.
///
/// The persisted-free-space policy applies to writable opening. Configure it through
/// [`with_persisted_free_space_policy`](Self::with_persisted_free_space_policy).
///
/// # Supported properties
///
/// Selected through the [`File`] open-mode constructor, with memory budgets and locking set through
/// [`FileAccessProperties`](Self), [`DatasetAccessProperties`] and [`FileLocking`]. The [status
/// legend](crate::FileCreateProperties#status-legend) explains the status column.
///
/// | HDF5 property / driver | `hdf5-pure` | Status | Behavior |
/// |---|---|---|---|
/// | `H5Fopen(RDONLY)`, default sec2 | `File::open` / `open_with_options` | **Genuine (read-only, bounded)** | Positioned, on-demand metadata and chunk reads under a shared OS lock, keeping peak memory near one chunk. |
/// | user-supplied read driver (cf. `H5Pset_driver`) | [`File::from_source`](crate::File::from_source) / [`from_source_with_options`](crate::File::from_source_with_options), over the [`Source`] trait | **Genuine (read-only, bounded)** | The same on-demand reads over bytes that are not a path: an object store addressed by range request, or a sandboxed guest handed byte ranges by its host. A read that comes back short is rejected. |
/// | `H5Pset_fapl_core` / `H5Pset_file_image` | [`File::from_bytes`](crate::File::from_bytes) / [`FileBuilder::finish`](crate::FileBuilder::finish) | **Genuine** | Read an in-memory file image, or build one into a `Vec<u8>`. |
/// | `H5Fopen(RDWR)` | `File::open_rw` / `open_rw_with_options` | **Genuine (read-write)** | Reads, appends, and staged edits with [`commit`](crate::File::commit). Uses bounded positioned I/O for every file supported for editing, including files with a pre-v2 superblock, a userblock, or non-persistent PAGE allocation. Non-persistent PAGE commits place new allocations in fresh typed pages without reusing or reclaiming old space. |
/// | `H5F_ACC_SWMR_READ` / `H5F_ACC_SWMR_WRITE` | `File::open_swmr` / `open_swmr_writer` (`*_with_options`) | **Genuine** | No OS lock. The reader uses positioned I/O without buffering the whole file, refreshes the file length and superblock on demand, and applies configured metadata caches. The writer uses bounded positioned I/O, applies configured metadata caches, raises the superblock SWMR-write flag (a v3 superblock is required, as in the C library), and appends alone. |
/// | superblock status flags (`h5clear --status`) | checked by `File::open`, [`from_source`](crate::File::from_source), `open_rw`, `open_swmr`, and `open_swmr_writer`, and cleared by `File::clear_status_flags` | **Genuine** | Rejects a file marked as open for writing with [`Error::FileMarkedInUse`], as `H5Fopen` does. `File::open_swmr` follows a SWMR-marked file and rejects a half-set mark. Applies to version-3 superblocks only, matching libhdf5. [`File::from_bytes`](crate::File::from_bytes) and `mat::from_file` skip this check because they parse an in-memory buffer. |
/// | no C counterpart | [`with_write_mark_policy`](Self::with_write_mark_policy), [`WriteMarkPolicy`] | **Behavioral** | Whether a read-only open proceeds past a file marked open for write with write-access bit 0 set and SWMR-write bit 2 clear, which `File::open_swmr` rejects. `AllowSnapshot` accepts write-access alone and rejects files with SWMR-write set. The caller must ensure the writer has flushed ([`File::sync`](crate::File::sync) or a clean close). The snapshot open does not check this. It skips locking unless [`with_locking`](Self::with_locking) or `HDF5_USE_FILE_LOCKING` sets a policy. It admits no other mark: a SWMR pair belongs to `File::open_swmr`, and `File::open_rw` and `File::open_swmr_writer` are rejected whatever it says. The default `Refuse` is what `H5Fopen` does (`H5F_open` in `H5Fint.c`, HDF5 2.2.0), and `H5Fopen` offers no override at all: `h5clear` is its one way through, and it edits the file. |
/// | `H5Pset_file_locking` + `HDF5_USE_FILE_LOCKING` | [`with_locking`](Self::with_locking), [`FileLocking`] | **Genuine** | A non-blocking advisory lock, shared on `File::open` and exclusive on read-write opens and on `File::create_with_options`, returning [`Error::FileLocked`] if another process, or a handle still open in this one, holds a conflicting lock. Without `with_locking`, writable opens use `Enabled`, `File::open` uses `BestEffort`, and an `AllowSnapshot` open skips locking. The environment-variable override recognizes the same values as the C library. The SWMR reader and writer run without a lock and ignore the setting. |
/// | `H5Fget_libver_bounds` (read) | [`File::libver_bound`](crate::File::libver_bound) | **Read-only** | Reports the low library-version bound the superblock version implies. |
/// | `H5Pset_cache` (`rdcc`) / `H5Pset_chunk_cache` (`dapl`) | [`with_chunk_cache`](Self::with_chunk_cache), [`DatasetAccessProperties::with_chunk_cache`](crate::DatasetAccessProperties::with_chunk_cache) | **Genuine (all backends)** | A cache of decompressed chunks and parsed indexes, 1 MiB in 16 slots by default. `rdcc_nslots` and `rdcc_nbytes` map directly. There is no write coalescing, since a mutation clears the cache, and no `rdcc_w0`, for the reason below. [`Dataset::chunk_cache_stats`](crate::Dataset::chunk_cache_stats) reports what it did. |
/// | `H5Pset_mdc_config` | [`with_metadata_cache`](Self::with_metadata_cache), [`MetadataCacheConfig`] | **Behavioral (partial)** | A byte budget for a metadata-read LRU on positioned, custom-source, SWMR reader, SWMR writer, and read-write opens, off by default. [`File::metadata_cache_stats`](crate::File::metadata_cache_stats) reports what it did (`H5Fget_mdc_hit_rate` and `H5Fget_mdc_size`) and [`File::reset_metadata_cache_stats`](crate::File::reset_metadata_cache_stats) clears the counters (`H5Freset_mdc_hit_rate_stats`). Of `H5AC_cache_config_t` this is `max_size`, and [the metadata cache](#the-metadata-cache-h5pset_mdc_config) below covers what the other 29 fields would mean here. |
/// | no C counterpart | [`with_sync_policy`](Self::with_sync_policy), [`SyncPolicy`], [`File::sync`](crate::File::sync) | **Behavioral** | `Always` requests durability at publication barriers. `OnClose` defers durability until explicit synchronization or session closure. Immediate appends preserve allocation and reference ordering under both policies, including with explicit page buffering. Page-buffered staged commits can retain writes after returning. |
/// | `H5Pset_page_buffer_size` | [`with_page_buffer_size`](Self::with_page_buffer_size) | **Genuine** | A write buffer with a byte budget. Staged commit writes can remain buffered across operations. Immediate appends drain pending writes at allocation and reference publication boundaries. Requires `SyncPolicy::OnClose`, a version-3 superblock, a budget of at least one merge page, and persisted free space on paged files. SWMR writers reject it. The editor marks the file for the session lifetime. Off by default. |
/// | `H5Pset_fapl_family` / `split` / `multi` / `mpio` / `direct` / `ros3` / `log` | none | **Unsupported** | Only two implicit drivers exist: an in-memory buffer and `Read + Seek` positioned I/O. A multi-file, parallel, or remote-object file is not opened. |
///
/// ## The metadata cache (`H5Pset_mdc_config`)
///
/// `H5AC_cache_config_t` is 30 fields (version 1, checked against HDF5 2.1.0).
/// [`MetadataCacheConfig`] models one of them, `max_size`, as `max_bytes`, plus a `max_entry_bytes`
/// cap that has no C counterpart. That ratio invites the reading that 29 things are missing. This
/// cache holds byte ranges of a file being read, where the C cache holds parsed entries of a file
/// being written, and each group of fields would mean this here:
///
/// | Group | Fields | Applies here? |
/// |---|---|---|
/// | `max_size` | 1 | **Modeled**, as [`MetadataCacheConfig::max_bytes`](hdf5_pure_core::MetadataCacheConfig::max_bytes). |
/// | Adaptive resize: `min_size`, `epoch_length`, `incr_mode` + 4, `flash_incr_mode` + 2, `decr_mode` + 7 | 18 | Not modeled: they are one feature, and not 18 separate settings. See below. |
/// | Dirty-data and parallel: `min_clean_fraction`, `dirty_bytes_threshold`, `metadata_write_strategy` | 3 | **Never.** This cache holds bytes read alone, so there is no dirty entry to keep clean, flush, or write. A read-write session drops the ranges its writes overlap, and a SWMR reader clears cached entries on [`File::refresh`](crate::File::refresh) and on metadata checksum mismatches. [`MetadataCacheStats::invalidations`](hdf5_pure_core::MetadataCacheStats::invalidations) counts every invalidated entry. |
/// | Diagnostics: `version`, `rpt_fcn_enabled`, `open_trace_file`, `close_trace_file`, `trace_file_name` | 5 | No. `version` is C ABI evolution, and the rest are a trace-file facility this crate has no counterpart to. [`File::metadata_cache_stats`](crate::File::metadata_cache_stats) reports what they were for. |
/// | Initial sizing: `set_initial_size`, `initial_size` | 2 | No effect to have. There is no arena allocated up front: entries are allocated as reads admit them, so the initial size is zero and the maximum is the only bound. |
/// | `evictions_enabled` | 1 | Expressible already, as a budget larger than the metadata a session reads. A separate flag would be a second way to say it, and one that silently uncaps memory. |
///
/// Adaptive resize is the one substantive gap, and leaving it out is deliberate. The algorithm
/// grows the cache when an epoch's hit rate falls below `lower_hr_threshold` and shrinks it when
/// the rate rises above `upper_hr_threshold` or entries age out, so that a caller does not have to
/// pick a size. Picking one is cheap here: the store is indexed and not scanned
/// ([#367](https://github.com/hdf5-pure/hdf5-pure/issues/367)), so a hit costs about the same at
/// 65,000 entries as at 1,000, 161 nanoseconds against 136, measured, and an over-generous budget
/// costs memory and nothing else. The advice the algorithm would arrive at is one line, set the
/// budget generously, and [`File::metadata_cache_stats`](crate::File::metadata_cache_stats)
/// confirms it landed. Note also the direction the algorithm runs in: a low hit rate makes it hold
/// more.
///
/// ## The chunk cache (`rdcc`)
///
/// [`ChunkCacheConfig`] models `rdcc_nslots` and `rdcc_nbytes` directly. The third field,
/// `rdcc_w0`, is not modeled, and the reason is what it discriminates, and not a gap in the
/// eviction code.
///
/// In `H5Dchunk.c`, `w0` is a head start measured in entries: `w[0] = (int)(rdcc->nused *
/// rdcc->w0)`, counted down one per step of `H5D__chunk_cache_prune`. Two methods walk the LRU list
/// from its least-recently-used end. Method 0 preempts the entries that are not partially consumed.
/// Method 1 preempts anything unlocked, and is not introduced until the head start reaches zero. So
/// `w0` sets how far the selective rule gets to run alone, and its discriminator is
/// `H5D_rdcc_ent_t::rd_count` and `wr_count`, per-entry counts of bytes remaining, initialized to
/// the chunk size and decremented by `naccessed` in `H5D__chunk_unlock`. `w0` decides exactly one
/// thing: whether to drop a chunk the caller consumed in full ahead of one it consumed in part.
///
/// Nothing here turns on that decision, for two separate reasons.
///
/// | C field | Applies here? |
/// |---|---|
/// | `wr_count` | **Never.** This cache holds decompressed data read from the file. There is no dirty chunk to write back. A commit in the session drops what it may have made stale, which [`ChunkCacheStats::invalidations`](crate::ChunkCacheStats::invalidations) counts. |
/// | `rd_count` | **Not recorded.** A slot records that it holds a chunk, and never how much of that chunk a caller took. The class `w0` sorts by therefore does not exist here to be sorted. Partial consumption is the common case: an edge chunk of a dataset whose extent is not a multiple of its chunk extent is stored full-size and read in part, which is `rd_count > 0` in C too. |
///
/// The second reason is that on the path where a scan would thrash, there is no prune to order at
/// all. A whole read visits each of its chunks exactly once, so it fills the cache and then stops
/// offering, and it hands back none of the chunks it has already placed for chunks it will never
/// read again. That removes the problem `w0` exists to soften.
///
/// Which figure reports a too-small budget therefore depends on how the dataset is read, and each
/// is structurally zero on the other's path:
///
/// | read | admission | budget signal |
/// |---|---|---|
/// | whole ([`read`](crate::Dataset::read), [`read_raw`](crate::Dataset::read_raw), [`read_string`](crate::Dataset::read_string)) | fills the cache, then stops offering | `rejections`, with `evictions` at 0 |
/// | row window ([`read_rows`](crate::Dataset::read_rows), [`read_raw_rows`](crate::Dataset::read_raw_rows), [`read_string_rows`](crate::Dataset::read_string_rows)) | plain LRU, since the chunk its successor needs is the one it finished on | `evictions`, with `rejections` at 0 |
///
/// A row window is the one path that does evict, so it is the only place a `w0` analogue could ever
/// pick a different victim. It would not pick a better one: the entry the next window needs is the
/// one this read finished on, which is the most recently used and the last thing an LRU rule gives
/// up, while the partially-consumed entries `w0` would additionally protect are the leading
/// boundary chunks that a forward sweep never revisits. That is an argument about the access
/// patterns these readers generate, and not a proof for an arbitrary one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(alias = "fapl")]
pub struct FileAccessProperties {
    metadata_cache: MetadataCacheConfig,
    chunk_cache: ChunkCacheConfig,
    locking: Option<FileLocking>,
    libver_bounds: Option<(LibVer, LibVer)>,
    sync_policy: SyncPolicy,
    page_buffer_size: usize,
    write_mark_policy: WriteMarkPolicy,
    persisted_free_space_policy: PersistedFreeSpacePolicy,
}

impl FileAccessProperties {
    /// Creates properties with the crate's default access behavior.
    ///
    /// Persisted free-space recovery defaults to [`PersistedFreeSpacePolicy::Tolerant`].
    pub const fn new() -> Self {
        Self {
            metadata_cache: MetadataCacheConfig::disabled(),
            chunk_cache: ChunkCacheConfig::new(),
            locking: None,
            libver_bounds: None,
            sync_policy: SyncPolicy::Always,
            page_buffer_size: 0,
            write_mark_policy: WriteMarkPolicy::Refuse,
            persisted_free_space_policy: PersistedFreeSpacePolicy::Tolerant,
        }
    }

    /// Configure the bounded streaming metadata cache.
    #[doc(alias = "H5Pset_mdc_config")]
    #[must_use]
    pub const fn with_metadata_cache(mut self, metadata_cache: MetadataCacheConfig) -> Self {
        self.metadata_cache = metadata_cache;
        self
    }

    /// Configure the per-dataset raw chunk cache used by datasets opened from
    /// this file. This is the `H5Pset_cache`-style file-wide default.
    #[doc(alias = "H5Pset_cache")]
    #[must_use]
    pub const fn with_chunk_cache(mut self, chunk_cache: ChunkCacheConfig) -> Self {
        self.chunk_cache = chunk_cache;
        self
    }

    /// Sets the OS advisory file-locking policy of `File::open_with_options`,
    /// `File::open_rw_with_options`, and `File::create_with_options`.
    ///
    /// Without this call, `File::open_rw_with_options` and `File::create_with_options` use
    /// [`FileLocking::Enabled`], and `File::open_with_options` uses [`FileLocking::BestEffort`], or
    /// skips locking under [`WriteMarkPolicy::AllowSnapshot`]. A policy set here applies to readers
    /// and writers alike, so under [`FileLocking::Enabled`] a read-only open fails on a filesystem
    /// without locks.
    ///
    /// Use [`FileLocking::Disabled`] only when an external mechanism already keeps each writer
    /// apart from readers and other writers, or [`FileLocking::BestEffort`] on a filesystem (such
    /// as some network mounts) where the OS lock is unavailable. Setting `HDF5_USE_FILE_LOCKING` in
    /// the environment overrides this, as in the C library.
    ///
    /// `File::open_swmr_with_options`, `File::open_swmr_writer_with_options`, and
    /// [`File::from_source_with_options`] run without a lock and ignore this.
    #[doc(alias = "H5Pset_file_locking")]
    #[must_use]
    pub const fn with_locking(mut self, locking: FileLocking) -> Self {
        self.locking = Some(locking);
        self
    }

    /// Constrains the on-disk format an editing session may write, mirroring
    /// HDF5's `H5Pset_libver_bounds`. The C library classifies this property
    /// as a file access property because it governs what a write to an existing
    /// file may add.
    ///
    /// Unset by default, which keeps `File::open_rw` adding whatever the
    /// content needs. That default is what lets a file the C library wrote under
    /// its own bounds be edited at all, but it means a session can add content
    /// only a newer library can read *without changing the superblock*, and the
    /// caller has no way to see it happen: adding a chunked, filtered, or
    /// resizable dataset to an HDF5 1.8 file needs the version 4 data-layout
    /// message and a 1.10 chunk index, since this crate does not write the
    /// version 1 B-tree index that 1.8 used.
    ///
    /// Setting a `high` below [`LibVer::V110`] rejects that addition with
    /// [`FormatError::LibverTooOldForContent`]
    /// at [`File::commit`] instead, matching the behavior of
    /// [`FileBuilder::with_libver_bounds`](crate::FileBuilder::with_libver_bounds)
    /// when writing a whole file. Under the same `high`, [`File::commit`] also rejects a copy of a
    /// dataset whose layout message is version 4, and an overwrite that moves the chunks of a dataset indexed by
    /// a version 1 B-tree, since the move writes a 1.10 chunk index.
    ///
    /// A session writes the contiguous datasets it adds with layout message version 3 under a
    /// `low` of [`LibVer::Earliest`] or [`LibVer::V18`], and with version 4 under [`LibVer::V110`]
    /// or newer. It keeps the superblock version of the file it opens. Without bounds, the layout
    /// message version follows the superblock of the file.
    ///
    /// Native complex datatypes require HDF5 2.0, including when nested in compounds, arrays,
    /// or variable-length sequences. Under an upper bound older than [`LibVer::V200`],
    /// [`File::commit`] rejects newly emitted native complex datatypes in added datasets, added or
    /// replaced attributes, and copied objects with [`Error::Format`] containing
    /// [`FormatError::LibverTooOldForContent`]. The editor does not screen retained native complex
    /// metadata in existing datasets and attributes, and a `high` of [`LibVer::V200`] or omitted
    /// bounds allow native complex output.
    ///
    /// Read-write opens reject inverted bounds and an upper bound of [`LibVer::Earliest`] with
    /// [`FormatError::LibverBoundsUnsatisfiable`].
    ///
    /// Read-only opens ignore this setting. `File::open_swmr_writer` requires a version 3
    /// superblock and rejects a `high` below [`LibVer::V110`] immediately.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{ComplexType, Datatype, DatatypeByteOrder, FloatingPointType, FormatError};
    /// use hdf5_pure_engine::{Error, File, FileAccessProperties, FileBuilder, LibVer};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("example.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let properties = FileAccessProperties::new()
    ///     .with_libver_bounds(LibVer::Earliest, LibVer::V114);
    /// let file = File::open_rw_with_options(&path, properties)?;
    ///
    /// let component = FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian);
    /// let datatype = Datatype::Complex(ComplexType::new(component)?);
    /// file.root().create_dataset("z", |builder| {
    ///     builder.with_unallocated_storage(datatype, &[1]);
    /// })?;
    ///
    /// let Error::Format(error) = file.commit().unwrap_err() else {
    ///     panic!("expected incompatible content");
    /// };
    /// assert_eq!(error, FormatError::LibverTooOldForContent {
    ///     content: "a native complex datatype",
    ///     needs: "v2.0",
    ///     writing: "v1.14",
    /// });
    /// drop(file);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_libver_bounds")]
    #[must_use]
    pub const fn with_libver_bounds(mut self, low: LibVer, high: LibVer) -> Self {
        self.libver_bounds = Some((low, high));
        self
    }

    /// Selects the durability policy for a read-write editing session.
    ///
    /// The default is [`SyncPolicy::Always`]. [`SyncPolicy::OnClose`] defers durability until
    /// [`File::sync`] or session closure. Immediate appends issue their writes in publication
    /// order under either policy, including with an explicit page buffer. Page-buffered staged
    /// commits can retain writes after returning.
    ///
    /// Read-only opens ignore this setting.
    #[must_use]
    pub const fn with_sync_policy(mut self, sync_policy: SyncPolicy) -> Self {
        self.sync_policy = sync_policy;
        self
    }

    /// Sets the byte budget for retaining writes across operations.
    ///
    /// Defaults to `0`, which uses gathering within each operation. A nonzero budget permits staged
    /// commit writes to remain buffered across operations and general ordering barriers.
    /// Immediate appends drain the buffer at allocation and reference publication boundaries,
    /// before publishing their dataspace growth. A successful append has issued its writes to
    /// the operating system, without requesting power-loss durability under [`SyncPolicy::OnClose`].
    ///
    /// Pending ranges within a page are combined when flushed. Reaching the byte budget drains
    /// every pending range, so a smaller budget can increase writes within a long append batch.
    /// The resulting file bytes are independent of the budget.
    ///
    /// The editor marks the superblock for the session's lifetime and clears the mark during
    /// successful closure. An interrupted session can leave staged commit references published
    /// before their content. Opens normally return [`Error::FileMarkedInUse`] while the mark
    /// remains. `File::clear_status_flags` permits inspection after the writer stops, without
    /// guaranteeing data integrity.
    ///
    /// # Requirements
    ///
    /// A writable open returns [`Error::EditUnsupported`] for any of these configurations:
    ///
    /// - A budget smaller than the file-space page size for [`FileSpaceStrategy::Page`], or
    ///   smaller than 4 KiB for other strategies
    /// - A paged file without persisted free space
    /// - A superblock older than version 3
    /// - [`SyncPolicy::Always`]
    /// - A SWMR writer
    ///
    /// Select [`SyncPolicy::OnClose`] with [`with_sync_policy`](Self::with_sync_policy). If the
    /// file is paged, create it with
    /// [persisted free space](hdf5_pure_core::ManagedFileSpaceSettings::with_persistence). The
    /// file writer writes a version 3 superblock under a lower bound of [`LibVer::V110`], which
    /// [`FileCreateProperties::with_libver_bounds`](crate::FileCreateProperties::with_libver_bounds)
    /// sets for a new file and
    /// [`RepackOptions::with_libver_bounds`](crate::RepackOptions::with_libver_bounds) for a
    /// repacked one.
    ///
    /// `File::create_with_options` rejects an incompatible creation/access pair before
    /// writing the file. Read-only opens ignore this setting.
    #[doc(alias = "H5Pset_page_buffer_size")]
    #[must_use]
    pub const fn with_page_buffer_size(mut self, bytes: usize) -> Self {
        self.page_buffer_size = bytes;
        self
    }

    /// Let a read-only open proceed past a superblock marked open for write by a
    /// writer that is not a SWMR writer — status-flag bit 0 alone, which is what
    /// [`with_page_buffer_size`](Self::with_page_buffer_size) raises for a
    /// session's whole life.
    ///
    /// Defaults to [`WriteMarkPolicy::Refuse`], which matches `H5Fopen`:
    /// `File::open` and [`File::from_source`] report [`Error::FileMarkedInUse`].
    /// With [`WriteMarkPolicy::AllowSnapshot`], `File::open_with_options` and
    /// [`File::from_source_with_options`] open the file for reading instead.
    ///
    /// # What the caller is asserting
    ///
    /// That the writer has flushed: it called [`File::sync`], or it stopped
    /// after a flush and the mark stands only because nothing cleared it (a
    /// clean [`File::close`] takes the mark down, and leaves nothing to opt past).
    /// The mark is durable and says nothing about *when* — a live writer
    /// mid-operation and one that exited without closing carry the same byte —
    /// so this crate cannot check the assertion, and passing this value is how a
    /// caller states it. It is exactly true for a writer under
    /// [`SyncPolicy::OnClose`] that syncs at the
    /// points it wants readable, and it is what the mark exists to guard against
    /// when it is false: page-buffered staged commit references can be written
    /// before their content, so a snapshot taken during flushing can show a
    /// dataset that reads clean and returns fill values, with every checksum
    /// verifying.
    ///
    /// `File::open_with_options` and [`File::from_source_with_options`] read
    /// regions on demand, so concurrent writes from an active writer can modify
    /// bytes under subsequent reads. Ensure the writer has stopped modifying the
    /// file before reading through positioned I/O, or copy the file bytes into
    /// memory and pass them to [`File::from_bytes`] when a point-in-time copy is
    /// required.
    ///
    /// # What it does not unlock
    ///
    /// - a **SWMR pair** (both bits): that file has a reader of its own, and
    ///   `File::open_swmr` follows it, including across the writer's later
    ///   appends, which a snapshot cannot;
    /// - `File::open_rw` and `File::open_swmr_writer`, which are rejected
    ///   whatever this says. A second writer must not join a file a writer
    ///   already holds.
    ///
    /// A file left marked by a writer that *crashed* is a different question,
    /// and this is not the answer to it: it reads such a file as willingly as a
    /// flushed one, and leaves the mark standing for the next reader to meet.
    /// `File::clear_status_flags` clears the mark after the writer has stopped, without
    /// guaranteeing data integrity.
    ///
    /// libhdf5 offers no counterpart: `H5Fopen` rejects the byte with no
    /// override, and `h5clear` is its only way through. This is the narrower one,
    /// since it changes nothing on disk.
    ///
    /// # Locking
    ///
    /// Under [`WriteMarkPolicy::AllowSnapshot`], `File::open_with_options` skips locking unless
    /// [`with_locking`](Self::with_locking) or `HDF5_USE_FILE_LOCKING` sets a policy, because the
    /// writer of a marked file can hold its exclusive lock. `File::open_rw` can then change an
    /// unmarked file while such a reader has it open. A reader that does take the shared lock
    /// returns [`Error::FileLocked`] while a writer holds the exclusive one.
    #[must_use]
    pub const fn with_write_mark_policy(mut self, policy: WriteMarkPolicy) -> Self {
        self.write_mark_policy = policy;
        self
    }

    /// Sets how writable opening handles persisted free-space metadata.
    ///
    /// Defaults to [`PersistedFreeSpacePolicy::Tolerant`]. With
    /// [`PersistedFreeSpacePolicy::Strict`], a metadata parsing failure leaves the file's bytes,
    /// length, and status flags unchanged, including when a page buffer is configured through
    /// [`with_page_buffer_size`](Self::with_page_buffer_size).
    ///
    /// Read-only opening ignores this setting. The selected policy is available through
    /// [`File::access_properties`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileAccessProperties, PersistedFreeSpacePolicy};
    ///
    /// # let path = test_util::temp::temp_path("strict-open.h5");
    /// # hdf5_pure_engine::FileBuilder::new().write(&path)?;
    /// let properties = FileAccessProperties::new()
    ///     .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict);
    /// let file = File::open_rw_with_options(&path, properties)?;
    /// assert_eq!(
    ///     file.access_properties().persisted_free_space_policy(),
    ///     PersistedFreeSpacePolicy::Strict,
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[must_use]
    pub const fn with_persisted_free_space_policy(
        mut self,
        policy: PersistedFreeSpacePolicy,
    ) -> Self {
        self.persisted_free_space_policy = policy;
        self
    }

    /// Return the configured streaming metadata cache.
    pub const fn metadata_cache(&self) -> MetadataCacheConfig {
        self.metadata_cache
    }

    /// Return the configured library-version bounds, or `None` when an editing
    /// session may write whatever its content needs.
    pub const fn libver_bounds(&self) -> Option<(LibVer, LibVer)> {
        self.libver_bounds
    }

    /// Return the configured per-dataset chunk cache.
    pub const fn chunk_cache(&self) -> ChunkCacheConfig {
        self.chunk_cache
    }

    /// Returns the policy set with [`with_locking`](Self::with_locking), or
    /// [`FileLocking::Enabled`] if none was set.
    ///
    /// `File::open_with_options` without a set policy uses [`FileLocking::BestEffort`], or no lock
    /// under [`WriteMarkPolicy::AllowSnapshot`].
    pub const fn locking(&self) -> FileLocking {
        match self.locking {
            Some(locking) => locking,
            None => FileLocking::Enabled,
        }
    }

    /// Return the configured `fsync` policy.
    pub const fn sync_policy(&self) -> SyncPolicy {
        self.sync_policy
    }

    /// Return the configured page-buffer budget in bytes; `0` when none was
    /// asked for.
    pub const fn page_buffer_size(&self) -> usize {
        self.page_buffer_size
    }

    /// Return the configured write-mark policy.
    pub const fn write_mark_policy(&self) -> WriteMarkPolicy {
        self.write_mark_policy
    }

    /// Returns the configured policy for persisted free-space recovery during writable opening.
    pub const fn persisted_free_space_policy(&self) -> PersistedFreeSpacePolicy {
        self.persisted_free_space_policy
    }

    #[cfg(feature = "fs")]
    fn read_locking(&self) -> FileLocking {
        self.locking.unwrap_or(match self.write_mark_policy {
            WriteMarkPolicy::Refuse => FileLocking::BestEffort,
            // The writer of a marked file can hold its exclusive lock.
            WriteMarkPolicy::AllowSnapshot => FileLocking::Disabled,
        })
    }
}

/// Dataset-access properties applied when opening a single dataset.
///
/// This is the `hdf5-pure` analogue of an HDF5 **dataset access property list**
/// (`dapl`). Its chunk cache corresponds to `H5Pset_chunk_cache`: it overrides,
/// for this one dataset, the file-wide chunk-cache default configured with
/// [`FileAccessProperties::with_chunk_cache`] (the `H5Pset_cache` analogue). When
/// left unset, the dataset inherits that file-wide default — matching the `dapl`
/// default sentinels (`H5D_CHUNK_CACHE_*_DEFAULT`), which also mean "use the
/// file's setting".
///
/// The `Properties` suffix means the type stands in for one whole HDF5 property
/// list, so every setting on it has a C counterpart to look up. It is a stand-in
/// and not a port: a plain `Copy` value, with no handle to create or close, no
/// runtime property registry, and no setter that can fail. `dapl` and each
/// `H5Pset_*` it models are doc aliases, so a search for either lands here.
/// The chunk cache is the one `dapl` property modeled, and
/// [Supported properties](#supported-properties) has the rest.
///
/// [`ChunkCacheConfig`] maps `H5Pset_chunk_cache`'s `rdcc_nslots` and
/// `rdcc_nbytes`; its `rdcc_w0` preemption policy is not modeled, for the reason
/// on [`ChunkCacheConfig::from_h5p_cache`].
///
/// Pass it to [`File::dataset_with_options`] or [`Group::dataset_with_options`].
///
/// # Supported properties
///
/// Passed to [`File::dataset_with_options`](crate::File::dataset_with_options) /
/// [`Group::dataset_with_options`](crate::Group::dataset_with_options) as a
/// [`DatasetAccessProperties`](Self), overriding the file-wide access defaults for one dataset. The
/// status column is explained by the [status legend](crate::FileCreateProperties#status-legend).
///
/// | HDF5 property (C API) | `hdf5-pure` | Status | Behavior |
/// |---|---|---|---|
/// | `H5Pset_chunk_cache` | [`with_chunk_cache`](Self::with_chunk_cache) | **Genuine** | Overrides the file-wide chunk cache for this dataset only. Unset means inherit, matching the `H5D_CHUNK_CACHE_*_DEFAULT` sentinels. `rdcc_nslots` and `rdcc_nbytes` map directly, and `rdcc_w0` is not modeled, for the reason under [The chunk cache](crate::FileAccessProperties#the-chunk-cache-rdcc). |
/// | `H5Pset_efile_prefix` / `H5Pset_virtual_prefix` | none | **Unsupported** | External and virtual datasets are not resolved, so there is no prefix to set. |
/// | `H5Pset_virtual_view` / `H5Pset_virtual_printf_gap` | none | **Unsupported** | Virtual datasets are not supported. |
/// | `H5Pset_append_flush` | none | **Unsupported** | There is no append callback and no per-boundary flush, and [`Dataset::append`](crate::Dataset::append) flushes on its own schedule. |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(alias = "dapl")]
pub struct DatasetAccessProperties {
    chunk_cache: Option<ChunkCacheConfig>,
}

impl DatasetAccessProperties {
    /// A value that inherits every file-wide access default.
    pub const fn new() -> Self {
        Self { chunk_cache: None }
    }

    /// Override the raw chunk cache for this one dataset, ignoring the file-wide
    /// default. This is the `H5Pset_chunk_cache` analogue.
    #[doc(alias = "H5Pset_chunk_cache")]
    #[must_use]
    pub const fn with_chunk_cache(mut self, chunk_cache: ChunkCacheConfig) -> Self {
        self.chunk_cache = Some(chunk_cache);
        self
    }

    /// Return the chunk-cache override, or `None` when the dataset inherits the
    /// file-wide default.
    pub const fn chunk_cache(&self) -> Option<ChunkCacheConfig> {
        self.chunk_cache
    }

    /// Resolve the effective chunk-cache config: the per-dataset override if one
    /// was set, otherwise the file-wide `default`.
    const fn resolved_chunk_cache(&self, default: ChunkCacheConfig) -> ChunkCacheConfig {
        match self.chunk_cache {
            Some(config) => config,
            None => default,
        }
    }
}

/// Returns `true` if `data` contains the HDF5 signature at an address where a superblock may
/// start.
///
/// This is the in-memory counterpart of `is_hdf5`.
pub fn is_hdf5_bytes(data: &[u8]) -> bool {
    matches!(superblock::find_signature(data), Ok(Some(_)))
}

/// An open HDF5 file for reading.
struct FileInner {
    backend: ReadWriteLock<BackendSlot>,
    backend_kind: BackendKind,
    /// The mode every object header parse of this file is made under:
    /// [`AccessMode::ReadWrite`] for an editing session and for a repack that parses
    /// its source as a writer does, [`AccessMode::ReadOnly`] for every other open.
    /// Fixed at the open, so the backend a later [`File::refresh`] swaps in cannot
    /// change it.
    access_mode: AccessMode,
    /// The identity of the file opened from a path, or `None` for any other source or a file
    /// without an identity.
    #[cfg(feature = "fs")]
    identity: Option<FileIdentity>,
    superblock: Superblock,
    /// The address and length widths validated while parsing the superblock.
    widths: FormatWidths,
    /// The effective address base and EOF derived from the physical signature position.
    opened: ImageBounds,
    /// The shared object header message (SOHM) table, if readable.
    ///
    /// When the table is unreadable, the reader can open the file and read objects with inline
    /// metadata. Resolving a heap reference without the table returns
    /// [`FormatError::UnsupportedSohmReference`].
    /// Boxing limits the absent case to one pointer without an allocation.
    sohm_table: Option<Box<hdf5_pure_format::__private::SohmTable>>,
    access_properties: FileAccessProperties,
    close_state: CloseState,
    /// How many times a write session has been given the chance to change this
    /// file's bytes, counted so an owned [`Dataset`] handle can tell that the
    /// object header it parsed no longer says what the file says.
    ///
    /// [`FileInner::with_engine_mut`] advances it for every operation that can
    /// change the file, and `File::refresh` advances it for a SWMR reader. It
    /// stays at zero for other read-only files.
    content_revision: RevisionCounter,
    /// How many times a write session has been given the chance to *move* an
    /// object header, which is the narrower question of whether an address a
    /// handle is holding still names its object.
    ///
    /// [`Change::InPlace`] leaves this alone: an immediate [`Dataset::append`]
    /// rewrites a dataset's header where it stands, so an address stays good
    /// across one. That is what lets a handle reached by object reference — the
    /// one kind with no name to look itself up by — go on appending, while a
    /// commit ends it.
    address_revision: RevisionCounter,
    /// Counts committed layout changes, closes, and SWMR refreshes.
    committed_revision: RevisionCounter,
    /// True for a file opened with `File::open_swmr_writer`: no OS lock is held,
    /// the superblock's SWMR-write flag is raised, only immediate
    /// [`Dataset::append`] is permitted (the staged surface is refused), and the
    /// flag is cleared on [`File::close`] / `Drop`. `false` for every other file.
    swmr_write: bool,
}

impl Drop for FileInner {
    /// Attempts finalization and synchronization for an unclosed editing session.
    ///
    /// Discards staged edits. Releases writer status flags only after successful synchronization.
    /// For a session rejected with [`Error::AllocationPublicationUncertain`], the editor discards
    /// queued writes and rejects cleanup.
    fn drop(&mut self) {
        if self.close_state.status() != CloseStatus::Open {
            return;
        }
        if let Some(Backend::Edit(session)) = self.backend.get_mut().as_open_mut() {
            session.close_session(self.swmr_write).ok();
        }
    }
}

impl FileInner {
    /// Opens an HDF5 file from any [`Source`], reading metadata and chunks on
    /// demand as `FileInner::open` does.
    pub(crate) fn from_source<S: Source + Send + Sync + 'static>(source: S) -> Result<Self, Error> {
        Self::from_source_with_options(source, FileAccessProperties::new())
    }

    /// Open an HDF5 file from any [`Source`] with explicit access properties.
    pub(crate) fn from_source_with_options<S: Source + Send + Sync + 'static>(
        source: S,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        // The only source that reaches the parsers from outside the crate, and
        // so the only one whose reads are length-checked: see `ValidatedSource`.
        Self::streaming(
            ValidatedSource::new(source),
            AccessMode::ReadOnly,
            properties,
            OpenTarget::SOURCE,
        )
    }

    /// The body every streaming open shares.
    ///
    /// Wraps the source in whatever metadata cache the properties ask for,
    /// parses the superblock through it, and rejects a file a writer holds.
    /// The three differ in where the source came from, in `access_mode`, and in
    /// `target`, which does nothing but name the file in that rejection. One
    /// body is what keeps the rest of it from drifting apart.
    fn streaming<S: Source + Send + Sync + 'static>(
        source: S,
        access_mode: AccessMode,
        properties: FileAccessProperties,
        target: OpenTarget<'_>,
    ) -> Result<Self, Error> {
        #[cfg(feature = "std")]
        let (backend, superblock, widths, opened) = {
            let source: Box<dyn Source + Send + Sync> = if properties.metadata_cache.is_enabled() {
                Box::new(MetadataCachingSource::new(
                    source,
                    properties.metadata_cache,
                ))
            } else {
                Box::new(source)
            };
            let (superblock, widths, opened) =
                Self::parse_superblock(&SourceReader::new(source.as_ref()))?;
            opened.require_complete(source.len())?;
            (Backend::Streaming(source), superblock, widths, opened)
        };
        #[cfg(not(feature = "std"))]
        let (backend, superblock, widths, opened) = {
            let source = Box::new(StreamingSource::new(source, properties.metadata_cache));
            let (superblock, widths, opened) =
                Self::parse_superblock(&SourceReader::new(source.as_source()))?;
            opened.require_complete(source.as_source().len())?;
            (Backend::Streaming(source), superblock, widths, opened)
        };
        file_lock::check_status_flags(
            &superblock,
            OpenIntent::Read(properties.write_mark_policy),
            target,
        )?;
        Self::from_parts(
            backend,
            access_mode,
            superblock,
            widths,
            opened,
            None,
            properties,
        )
    }

    /// Open an HDF5 file from an in-memory byte vector.
    pub(crate) fn from_bytes(data: Vec<u8>) -> Result<Self, Error> {
        Self::from_bytes_with_options(data, FileAccessProperties::new())
    }

    /// Open an HDF5 file from an in-memory byte vector with explicit access properties.
    pub(crate) fn from_bytes_with_options(
        data: Vec<u8>,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let (superblock, widths, opened) = Self::parse_superblock(data.as_slice())?;
        opened.require_complete(data.len() as u64)?;
        #[cfg(feature = "std")]
        let backend = Backend::InMemory(data);
        #[cfg(not(feature = "std"))]
        let backend = Backend::InMemory(Arc::new(data));
        Self::from_parts(
            backend,
            AccessMode::ReadOnly,
            superblock,
            widths,
            opened,
            None,
            properties,
        )
    }

    /// Wraps an existing [`WriteEngine`] with a fresh extension-metadata read.
    ///
    /// # Errors
    ///
    /// Returns the configuration and address errors of
    /// [`from_opening_session`](Self::from_opening_session).
    #[cfg(test)]
    fn from_rw_session(
        session: WriteEngine,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Self::from_opening_session(OpeningSession::from_engine(session), properties)
    }

    /// Constructs a reader after configuring the opening session and reading opening metadata.
    ///
    /// # Errors
    ///
    /// Returns configuration and shared-message errors from [`OpeningSession::into_reader_parts`],
    /// address errors from [`ImageBounds::reconcile`], or extension-read errors from
    /// [`Self::from_parts`].
    #[cfg(any(feature = "fs", test))]
    fn from_opening_session(
        opening: OpeningSession,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let (session, extension) = opening.into_reader_parts(
            properties.libver_bounds,
            properties.sync_policy,
            properties.page_buffer_size,
        )?;
        // Reuse the parsed superblock so the image need not provide a whole-file slice.
        let superblock = session.superblock().clone();
        let widths = session.widths();
        let opened = ImageBounds::reconcile(
            superblock.base_address(),
            superblock.eof_address().get(),
            session.address_map().effective_base().get(),
        )?;
        Self::from_parts(
            Backend::Edit(Box::new(session)),
            AccessMode::ReadWrite,
            superblock,
            widths,
            opened,
            extension,
            properties,
        )
    }

    const fn is_immutable_read_only(&self) -> bool {
        self.backend_kind.is_immutable_read_only()
    }

    fn is_read_closed(&self) -> bool {
        self.close_state.is_read_closed()
    }

    /// After the caller has confirmed a [`Backend::Edit`] backend, gate the
    /// mutation: refuse a sealed file with [`Error::FileClosed`], and in
    /// SWMR-writer mode refuse a staged edit (`staged = true`) with
    /// [`Error::SwmrStagedUnsupported`] — only immediate appends are allowed.
    fn check_mutable(&self, staged: bool) -> Result<(), Error> {
        if self.close_state.is_write_closed() {
            return Err(Error::FileClosed);
        }
        if staged && self.swmr_write {
            return Err(Error::SwmrStagedUnsupported);
        }
        Ok(())
    }

    /// Gate a staged edit *without* taking the session lock: the backend must
    /// offer the staged surface, and the file must still be mutable.
    ///
    /// [`with_engine_mut`](Self::with_engine_mut) checks the same conditions once it
    /// holds the session lock. A public method that takes a user closure calls this
    /// first to report a read-only or sealed file, runs the closure with no lock
    /// held, and takes the lock only to record the result (issue #200).
    fn check_staged_writable(&self) -> Result<(), Error> {
        if self.backend_kind == BackendKind::Edit {
            self.check_mutable(true)
        } else {
            Err(Error::ReadOnly)
        }
    }

    /// Runs an operation against the editing session and updates handle revisions under one lock.
    ///
    /// The caller passes the expected effect as `change`. If the engine adopts a different root,
    /// the editor records [`Change::Relocating`] even when the caller passed [`Change::Nothing`].
    /// Handles opened by path then resolve their objects again, and address-only handles become
    /// stale. A relocating or in-place change advances revisions even if `f` returns an error
    /// or only records a staged edit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file has no editing session, or the mutation-gate error
    /// if it cannot be edited. Returns the error from `f` if the operation fails.
    fn with_engine_mut<R>(
        &self,
        change: Change,
        f: impl FnOnce(&mut WriteEngine) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.with_engine_mut_with_layout(change, LayoutMutation::Uncommitted, f)
    }

    fn with_engine_mut_with_layout<R>(
        &self,
        change: Change,
        layout: LayoutMutation,
        f: impl FnOnce(&mut WriteEngine) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if self.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        #[cfg(all(test, feature = "fs"))]
        session_observer::notify_acquisition();
        self.backend.write_with(|slot| {
            self.check_mutable(matches!(change, Change::Relocating))?;
            let Some(Backend::Edit(engine)) = slot.as_open_mut() else {
                return Err(Error::FileClosed);
            };
            let root = engine.superblock().root_group_address();
            let out = f(engine);
            let root_moved = root != engine.superblock().root_group_address();
            if matches!(layout, LayoutMutation::Committed) || root_moved {
                self.committed_revision.increment();
            }
            self.note(if root_moved {
                Change::Relocating
            } else {
                change
            });
            out
        })
    }

    fn finalize_edit_session(
        &self,
        session: &mut WriteEngine,
    ) -> (Result<(), Error>, Change, LayoutMutation) {
        let swmr = self.swmr_write;
        let change = if swmr {
            Change::InPlace
        } else {
            Change::Relocating
        };
        let root = session.superblock().root_group_address();
        let result = (|| {
            if !swmr {
                session.commit()?;
            }
            session.close_session(swmr)
        })();
        let root_moved = root != session.superblock().root_group_address();
        let actual_change = if root_moved {
            Change::Relocating
        } else {
            change
        };
        let layout = if !swmr || root_moved {
            LayoutMutation::Committed
        } else {
            LayoutMutation::Uncommitted
        };
        (result, actual_change, layout)
    }

    fn close_strong(&self) -> Result<(), Error> {
        #[cfg(all(test, feature = "fs"))]
        if self.backend_kind == BackendKind::Edit {
            session_observer::notify_acquisition();
        }
        self.backend.write_with(|slot| {
            match self.close_state.status() {
                CloseStatus::Open => {
                    if let Some(Backend::Edit(session)) = slot.as_open_mut() {
                        let (result, change, layout) = self.finalize_edit_session(session);
                        if let Err(error) = result {
                            if matches!(layout, LayoutMutation::Committed) {
                                self.committed_revision.increment();
                            }
                            self.note(change);
                            return Err(error);
                        }
                    }
                }
                CloseStatus::WeaklyClosed => {}
                CloseStatus::StronglyClosed => return Err(Error::FileClosed),
            }
            let Some(backend) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            let snapshot = ClosedSnapshot {
                file_size: backend.file_size(),
                #[cfg(feature = "std")]
                object_changes: backend.object_changes(),
            };
            let backend = slot.close_with(snapshot);
            self.close_state.mark_strongly_closed();
            self.committed_revision.increment();
            self.note(Change::Relocating);
            drop(backend);
            Ok(())
        })
    }

    fn close_weak(&self) -> Result<(), Error> {
        #[cfg(all(test, feature = "fs"))]
        if self.backend_kind == BackendKind::Edit {
            session_observer::notify_acquisition();
        }
        self.backend.write_with(|slot| {
            if self.close_state.status() != CloseStatus::Open {
                return Err(Error::FileClosed);
            }
            if let Some(Backend::Edit(session)) = slot.as_open_mut() {
                let (result, change, layout) = self.finalize_edit_session(session);
                if matches!(layout, LayoutMutation::Committed) {
                    self.committed_revision.increment();
                }
                self.note(change);
                result?;
            }
            self.close_state.mark_weakly_closed();
            Ok(())
        })
    }

    /// Record that an operation of kind `change` has run against this file.
    ///
    /// The caller holds the session lock, so the revisions read under that lock match the file's
    /// bytes.
    ///
    /// The address counter moves *first*, against [`revisions`](Self::revisions)
    /// reading it second. A reader that sees the new content revision has
    /// therefore already synchronized with this release, so it cannot then read
    /// an address revision from before it and conclude that its memoized address
    /// outlived a commit that moved it.
    fn note(&self, change: Change) {
        match change {
            Change::Relocating => {
                self.address_revision.increment();
                self.content_revision.increment();
            }
            Change::InPlace => {
                self.content_revision.increment();
            }
            Change::Nothing => {}
        }
    }

    /// How many times a write session has been given the chance to change this
    /// file's bytes. Under the session lock, a [`Dataset`] header parsed at this
    /// value matches the file.
    fn content_revision(&self) -> u64 {
        self.content_revision.load()
    }

    /// How many times a write session has been given the chance to move an
    /// object header. An address worked out at this value still names its
    /// object.
    pub(super) fn address_revision(&self) -> u64 {
        self.address_revision.load()
    }

    pub(super) fn committed_revision(&self) -> u64 {
        self.committed_revision.load()
    }

    /// The revisions to label a resolution that is about to be worked out with.
    fn revisions(&self) -> Revisions {
        Revisions {
            content: self.content_revision(),
            address: self.address_revision(),
            committed: self.committed_revision(),
        }
    }

    /// Parses encoded superblock values and reconciles the opened image's physical positions.
    ///
    /// The returned superblock holds the encoded addresses. The effective base is the physical
    /// signature position, and the reader applies the same relocation to the encoded EOF.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if a read of `file` fails, the signature is absent, `file` ends
    /// inside the superblock, the superblock does not parse, or the relocated EOF is outside the
    /// [`u64`] range.
    fn parse_superblock(
        file: &(impl ReadAt<PhysicalAddress> + ?Sized),
    ) -> Result<(Superblock, FormatWidths, ImageBounds), Error> {
        let LocatedSuperblock {
            address,
            superblock,
            widths,
        } = superblock::read(file)?;
        let opened = ImageBounds::reconcile(
            superblock.base_address(),
            superblock.eof_address().get(),
            address.get(),
        )?;
        Ok((superblock, widths, opened))
    }

    /// Constructs shared file state from a prepared shared-message table or reads it from the superblock extension.
    fn from_parts(
        backend: Backend,
        access_mode: AccessMode,
        superblock: Superblock,
        widths: FormatWidths,
        opened: ImageBounds,
        extension: Option<OpeningMetadata>,
        access_properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let backend_kind = backend.kind();
        let swmr_write = match &backend {
            Backend::Edit(engine) => engine.is_swmr(),
            Backend::InMemory(_) | Backend::Streaming(_) => false,
            #[cfg(feature = "fs")]
            Backend::Swmr(_) => false,
        };
        let mut file = Self {
            backend: ReadWriteLock::new(BackendSlot::Open(backend)),
            backend_kind,
            access_mode,
            #[cfg(feature = "fs")]
            identity: None,
            superblock,
            widths,
            opened,
            sohm_table: None,
            access_properties,
            close_state: CloseState::new(),
            content_revision: RevisionCounter::new(0),
            address_revision: RevisionCounter::new(0),
            committed_revision: RevisionCounter::new(0),
            swmr_write,
        };
        file.sohm_table = match extension {
            Some(extension) => extension.into_table(),
            None => file.read_sohm_table()?,
        };
        Ok(file)
    }

    fn create_properties(&self) -> Result<FileCreateProperties, Error> {
        self.try_with_read_section(|section| {
            let widths = section.format_widths();
            let userblock =
                UserblockSize::try_from(section.source().address_map().effective_base().get())?;
            let file_space_settings = self
                .parse_file_space_info_in(section)?
                .map(|info| info.settings());
            let root_address = section.root_address()?;
            let root_header = section.parse_header(root_address)?;
            if !root_header.is_group() {
                return Err(Error::NotAGroup(String::new()));
            }
            let messages = section.messages(&root_header);
            let link_phase_change = messages.link_phase_change()?;
            let link_creation_order = messages.link_creation_order()?;
            let mut properties = FileCreateProperties::new()
                .with_offset_width(widths.offsets)
                .with_length_width(widths.lengths)
                .with_userblock(userblock)
                .with_root_group_link_phase_change(link_phase_change)
                .with_root_group_link_creation_order(link_creation_order);
            if let Some(settings) = file_space_settings {
                properties = properties.with_file_space_settings(settings);
            }
            Ok(properties)
        })
    }

    /// Parses the File Space Info message from the superblock extension, or returns `None` if the
    /// file has no superblock extension or the extension holds no such message.
    ///
    /// # Errors
    ///
    /// Returns the error of the extension's address, its object header, or the message that does
    /// not parse, such as [`FormatError::InvalidFileSpacePageSize`] for a page size outside
    /// 512 bytes to 1 GiB.
    fn parse_file_space_info(&self) -> Result<Option<FileSpaceInfo>, Error> {
        self.try_with_read_section(|section| self.parse_file_space_info_in(section))
    }

    fn parse_file_space_info_in(
        &self,
        section: &ReadSection<'_>,
    ) -> Result<Option<FileSpaceInfo>, Error> {
        if let Some(engine) = section.engine() {
            return Ok(engine.parse_file_space_info()?);
        }
        let Some(rel) = section.superblock().superblock_extension_address() else {
            return Ok(None);
        };
        if rel.is_undefined(self.widths.offsets) {
            return Ok(None);
        }
        let abs = self.address_map().to_physical(rel)?.get();
        let header = section.parse_header(abs)?;
        let Some((_, body)) = header
            .message_bodies()
            .find(|(msg, _)| msg.msg_type == MessageType::FILE_SPACE_INFO)
        else {
            return Ok(None);
        };
        Ok(Some(
            body.decode::<FileSpaceInfo>(self.widths)?.into_value(),
        ))
    }

    /// Reads the shared-message master table from the superblock extension, retrying checksum mismatches on a SWMR backend.
    fn read_sohm_table(
        &self,
    ) -> Result<Option<Box<hdf5_pure_format::__private::SohmTable>>, Error> {
        self.try_with_read_section(|section| {
            Ok(OpeningMetadata::read(
                section.source().physical_view(),
                self.access_mode,
                &self.superblock,
            )?
            .into_table())
        })
    }

    /// Returns the access properties this file was opened with.
    pub(crate) const fn access_properties(&self) -> FileAccessProperties {
        self.access_properties
    }

    /// What this file's metadata cache has done, or `None` where the backend
    /// holds none.
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.with_open_read_section(|section| section.source().metadata_cache_stats())
            .flatten()
    }

    /// Zero those counters, keeping the cached entries.
    fn reset_metadata_cache_stats(&self) {
        self.with_open_read_section(|section| section.source().reset_metadata_cache_stats());
    }

    /// Returns a reference to the parsed superblock.
    pub(crate) fn superblock(&self) -> &Superblock {
        &self.superblock
    }

    /// Returns the address and length widths validated when this file was opened.
    pub(crate) const fn widths(&self) -> FormatWidths {
        self.widths
    }

    /// Returns the effective base used to interpret stored addresses in this image.
    pub(crate) fn base_address(&self) -> BaseAddress {
        self.address_map().effective_base()
    }

    /// Returns the mapping between stored addresses and physical positions in this image.
    pub(crate) const fn address_map(&self) -> AddressMap {
        self.opened.address_map()
    }

    /// Returns the format widths and address mapping for this image.
    pub(crate) const fn image_format(&self) -> ImageFormat {
        ImageFormat::new(self.widths, self.address_map())
    }

    /// Returns the mode this file reads under.
    pub(crate) fn access_mode(&self) -> AccessMode {
        self.access_mode
    }

    /// Returns the physical byte length of the backing store.
    ///
    /// This includes any userblock prefix and trailing bytes. For a streaming file, the source
    /// reports the length. For a SWMR reader, this is the length observed at open or during the
    /// last successful [`File::refresh`]. For an in-memory file, it is the buffer length. The
    /// encoded [`Superblock::eof_address`] may use a different coordinate frame if the image was
    /// relocated.
    pub(crate) fn file_size(&self) -> u64 {
        self.backend.read_with(|slot| match slot {
            BackendSlot::Open(backend) => backend.file_size(),
            BackendSlot::Closed(snapshot) => snapshot.file_size,
        })
    }

    /// The minimum library version required to read this file, derived from its
    /// superblock version (the *low bound* of HDF5's `H5Fget_libver_bounds`).
    ///
    /// A version 3 superblock, for example, reports [`LibVer::V110`] because it
    /// was introduced in HDF5 1.10.
    pub(crate) fn libver_bound(&self) -> LibVer {
        LibVer::from_superblock_version(self.superblock.version())
    }

    fn parse_header(&self, address: u64) -> Result<ObjectHeader, Error> {
        self.try_with_read_section(|section| Ok(section.parse_header(address)?))
    }

    /// Resolves a base-relative object-header address to an [`Object`].
    fn object_at_relative(
        file: &Shared<Self>,
        section: &ReadSection<'_>,
        rel_addr: RelativeAddress,
    ) -> Result<Object, Error> {
        if rel_addr == RelativeAddress::ZERO
            || rel_addr >= RelativeAddress::undefined(file.widths.offsets)
        {
            return Err(FormatError::InvalidObjectReference(rel_addr.get()).into());
        }
        let abs = file.address_map().to_physical(rel_addr)?.get();
        let at = section.revisions().at(abs);
        let hdr = section.parse_header(abs)?;
        Self::open_stored_object(file, section, at, hdr, None, || {
            FormatError::InvalidObjectReference(rel_addr.get()).into()
        })
    }

    fn open_found_object(
        file: &Shared<Self>,
        section: &ReadSection<'_>,
        found: FoundObject,
        path: Option<&ObjectPathBuf>,
        reported: impl FnOnce() -> String,
    ) -> Result<Object, Error> {
        match found {
            FoundObject::Staged {
                kind: StagedKind::Group,
                creation,
                path,
            } => Ok(Object::Group(Group::pending(file.clone(), path, creation))),
            FoundObject::Staged {
                kind: StagedKind::Dataset,
                creation,
                path,
            } => {
                let chunk_cache = DatasetAccessProperties::new()
                    .resolved_chunk_cache(file.access_properties.chunk_cache);
                Ok(Object::Dataset(Box::new(Dataset::pending(
                    file.clone(),
                    chunk_cache,
                    path,
                    creation,
                ))))
            }
            FoundObject::StagedCommittedDatatype { datatype, .. } => {
                Ok(Object::NamedDatatype(datatype))
            }
            FoundObject::StagedSymbolicLink { path } => Err(Error::NotCommitted(path.to_string())),
            FoundObject::Stored { at, header } => {
                Self::open_stored_object(file, section, at, header, path.cloned(), || {
                    Error::UnknownObjectKind(reported())
                })
            }
        }
    }

    fn open_stored_object(
        file: &Shared<Self>,
        section: &ReadSection<'_>,
        at: Resolution,
        header: ObjectHeader,
        path: Option<ObjectPathBuf>,
        on_unknown: impl FnOnce() -> Error,
    ) -> Result<Object, Error> {
        match ObjectClass::from(&header) {
            ObjectClass::Group => Ok(Object::Group(Group::new(file.clone(), at, path))),
            ObjectClass::Dataset => {
                let chunk_cache = DatasetAccessProperties::new()
                    .resolved_chunk_cache(file.access_properties.chunk_cache);
                Ok(Object::Dataset(Box::new(Dataset::new(
                    file.clone(),
                    at,
                    header,
                    chunk_cache,
                    path,
                ))))
            }
            ObjectClass::NamedDatatype => Ok(Object::NamedDatatype(
                section.messages(&header).datatype()?.into_datatype(),
            )),
            ObjectClass::Unknown => Err(on_unknown()),
        }
    }

    /// Reads encoded group links and their creation-order policy for reconstruction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RepackUnsupported`] for mixed or unsupported storage, repeated Link Info,
    /// inconsistent link metadata, or a compact group's nonempty Filter Pipeline message.
    /// Propagates source, address, and parsing errors.
    fn group_link_storage(&self, header: &ObjectHeader) -> Result<GroupLinkStorage, Error> {
        let inspection = self.try_with_read_section(|section| {
            group_v2::storage::inspect_group_links(
                section.source().physical_view(),
                self.access_mode(),
                header,
                group_v1::group_leaf_node_k(&self.superblock),
                self.sohm_table.as_deref(),
            )
            .map_err(repack_group_link_error)
        })?;
        if inspection.has_nonempty_filter_pipeline {
            return Err(Error::RepackUnsupported(
                "a compact group's link filters cannot be reproduced".into(),
            ));
        }
        Ok(inspection.storage)
    }

    fn decode_attribute_value(
        &self,
        attr: &AttributeMessage,
        committed_revision: u64,
        global_heap_cache: Option<&CachedState<CachedGlobalHeapCollection>>,
    ) -> Result<AttrValue, Error> {
        types::decode_attr_to_value(attr, self.widths.offsets, |descriptors, visit| {
            let mut payloads = Vec::with_capacity(descriptors.len());
            self.try_with_read_section(|section| {
                payloads.clear();
                if section.revisions().committed != committed_revision {
                    return Err(Error::StaleHandle);
                }
                section.resolve_vlen_payloads(descriptors, global_heap_cache, |payload| {
                    payloads.push(payload);
                })?;
                Ok(())
            })
            .map_err(|error| {
                if let Error::Format(source) = error {
                    Error::AttributeDecode {
                        name: attr.name.clone(),
                        source,
                    }
                } else {
                    error
                }
            })?;
            for payload in payloads {
                visit(payload);
            }
            Ok(())
        })
    }

    /// Returns the object-header address a *shared* header message refers to, as the message
    /// stores it, or `None` if the message stores its content inline or refers to the
    /// shared-message heap.
    ///
    /// [`HeaderMessages`] parses the content of the message, and the returned address is that of
    /// the object header that stores it. A rewrite needs both: the content to reproduce the type,
    /// and the address to tell which users share one committed object rather than
    /// each naming a type of their own. A heap-stored message has no such object
    /// — it is one anonymous copy rather than a named one — so it answers `None`
    /// and a rewrite spells the message out, which is what the file already
    /// means.
    pub(crate) fn shared_target_address(
        &self,
        msg: &HeaderMessage,
    ) -> Result<Option<RelativeAddress>, Error> {
        if !msg.flags.is_shared() {
            return Ok(None);
        }
        Ok(SharedMessageRef::decode_prefix(&msg.data, self.widths)?
            .into_value()
            .object_header_address())
    }
}

/// Reads a checked region through the opened image's stored-coordinate source view.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedVirtualLayout`] for virtual storage,
/// [`FormatError::UnexpectedSourceEof`] if a contiguous selection extends past the source's end,
/// and [`FormatError::AllocationFailed`] if reserving the output buffer fails. Returns errors from
/// reading or placing the selected bytes, applying filters, or reading fill values for unallocated
/// storage.
fn read_region_framed(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    region: &ReadRegion<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
    pass: CachePass,
) -> Result<Vec<u8>, FormatError> {
    match read_execution::plan_region_read(region)? {
        RegionReadPlan::Ready(bytes) => Ok(bytes),
        RegionReadPlan::Chunked => crate::chunked_read::read_chunked_region_from_source(
            source, region, widths, cache, pass,
        ),
        RegionReadPlan::Contiguous(plan) => {
            plan.require_within(source.len())?;
            let total = plan.byte_len();
            let mut output = Vec::new();
            plan.visit_runs(|offset, length| {
                if output.is_empty() {
                    output = source.read_bytes(offset, length)?;
                    output.try_reserve_exact(total - length).map_err(|source| {
                        FormatError::AllocationFailed {
                            values: total,
                            source,
                        }
                    })?;
                } else {
                    let start = output.len();
                    crate::bytes::resize_buffer(&mut output, start + length)?;
                    source.read_into(offset, &mut output[start..])?;
                }
                Ok(())
            })?;
            Ok(output)
        }
    }
}

impl fmt::Debug for FileInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("File")
            .field("size", &self.file_size())
            .field("superblock_version", &self.superblock.version())
            .finish_non_exhaustive()
    }
}

/// An open HDF5 file.
///
/// A `File` is an owned, cheaply cloneable handle to an open file: cloning it (or
/// deriving a [`Dataset`]/[`Group`] from it) shares one underlying open file
/// rather than re-reading it. Object handles returned by [`dataset`](Self::dataset),
/// [`group`](Self::group), and [`root`](Self::root) are **owned** — they keep the
/// file open for as long as they live and carry no borrow of the `File`, so they
/// can be stored in a struct, cached, cloned, and moved across threads. They stay
/// usable across a [`commit`](Self::commit), which is what makes caching one
/// worthwhile; see [`commit`](Self::commit) for the two cases that report
/// instead.
///
/// On a file opened with `File::open_rw`, reads on several threads run at the same
/// time, and an edit runs alone.
///
/// Edits staged on a file opened with `File::open_rw` stay in memory until
/// [`commit`](Self::commit) or [`close`](Self::close) writes them. Dropping every
/// handle to the file discards them, as do
/// [`discard_staged_edits`](Self::discard_staged_edits) and a commit that fails
/// before it publishes.
#[derive(Clone)]
pub struct File {
    inner: Shared<FileInner>,
}

impl fmt::Debug for File {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.inner, f)
    }
}

impl File {
    /// Opens an HDF5 image from a [`Source`], fetching metadata and data on demand.
    ///
    /// This is the streaming open for a caller whose bytes are not a path: an
    /// object store addressed by HTTP range request, a sandboxed guest that
    /// receives byte ranges from its host, a decrypting layer. A [`Source`]
    /// supplies a length and reads at an absolute offset, which is all the
    /// reader asks of a file, so peak memory stays at the metadata being parsed
    /// plus the chunks a read touches — not the file. Wrap a `Read + Seek` in
    /// `ReadSeekSource` to adapt a standard reader.
    ///
    /// A file marked as held by a writer is rejected here as it is by
    /// `File::open`. Because there is no path to report, the
    /// error names the source instead. Recovering such a file in place needs a
    /// path, through `File::clear_status_flags`, so a caller that has none is
    /// left with [`File::from_bytes`](Self::from_bytes) and the whole file in
    /// memory.
    ///
    /// The metadata cache is **off** unless
    /// [`from_source_with_options`](Self::from_source_with_options) turns it
    /// on, which matters more here than it does for a local file: without one,
    /// every read a parser makes is a round trip. See
    /// [`MetadataCacheConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TruncatedFile`] through [`Error::Format`] if [`Source::len`] is less
    /// than the recorded EOF after relocation. Bytes after that position are permitted.
    /// Returns [`FormatError::Source`] through [`Error::Format`] if reading the source fails,
    /// [`Error::Format`] if the superblock, superblock extension, or shared-message table is
    /// malformed or includes an unsupported must-understand message, and
    /// [`Error::FileMarkedInUse`] if the version-3 superblock's status flags mark the image as
    /// open for writing.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use hdf5_pure_core::{FormatError, Source};
    /// use hdf5_pure_engine::File;
    ///
    /// // However the bytes actually arrive: a range request, a host call, a
    /// // decrypting layer over a file.
    /// # fn fetch(offset: u64, len: usize) -> Result<Vec<u8>, String> { unimplemented!() }
    ///
    /// struct Remote {
    ///     len: u64,
    /// }
    ///
    /// impl Source for Remote {
    ///     fn len(&self) -> u64 {
    ///         self.len
    ///     }
    ///
    ///     fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
    ///         // Fill the whole request or fail: a short read is an error.
    ///         let bytes = fetch(offset, buf.len()).map_err(FormatError::Source)?;
    ///         buf.copy_from_slice(&bytes);
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let file = File::from_source(Remote { len: 1 << 30 })?;
    /// let rows = file.dataset("frames")?.read_rows::<f64>(0..64)?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    ///
    /// A `Read + Seek` needs none of that: wrap it in `ReadSeekSource`. For a
    /// filesystem path, use `File::open`.
    pub fn from_source<S: Source + Send + Sync + 'static>(source: S) -> Result<Self, Error> {
        Ok(Self {
            inner: Shared::new(FileInner::from_source(source)?),
        })
    }

    /// Opens an HDF5 image from a [`Source`] with explicit access properties.
    ///
    /// [`MetadataCacheConfig`] controls caching of metadata reads.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::from_source`], subject to `properties`.
    pub fn from_source_with_options<S: Source + Send + Sync + 'static>(
        source: S,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Shared::new(FileInner::from_source_with_options(source, properties)?),
        })
    }

    /// Opens an HDF5 image from an in-memory byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TruncatedFile`] through [`Error::Format`] if `data` is shorter than
    /// the recorded EOF after relocation. Bytes after that position are permitted.
    /// Returns [`Error::Format`] if the superblock, superblock extension, or shared-message table
    /// is malformed or includes an unsupported must-understand message.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, Error> {
        Ok(Self {
            inner: Shared::new(FileInner::from_bytes(data)?),
        })
    }

    /// Opens an HDF5 image from an in-memory byte vector with explicit access properties.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`File::from_bytes`].
    pub fn from_bytes_with_options(
        data: Vec<u8>,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Shared::new(FileInner::from_bytes_with_options(data, properties)?),
        })
    }

    /// Reads the complete file through the editing session's retained disk handle.
    ///
    /// Pending writes remain buffered, and the session lock remains held.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file has no editing session, `Error::Io` if reading
    /// the length or bytes fails, or [`Error::Format`] if the length exceeds [`usize::MAX`].
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        if self.inner.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        self.inner.with_read_section(|section| {
            section
                .engine()
                .ok_or(Error::ReadOnly)
                .and_then(WriteEngine::disk_bytes)
        })
    }

    /// Reads issued file bytes through the editing session's disk handle.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file has no editing session, or the snapshot read error.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn page_publication_snapshot(&self) -> Result<Vec<u8>, Error> {
        self.with_edit_session(Change::Nothing, |session| {
            session.page_publication_snapshot()
        })
    }

    /// Reads the editing session's complete image, including buffered changes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file has no editing session, [`Error::FileClosed`]
    /// if it is closed, or [`Error::Format`] if the image length exceeds [`usize::MAX`] or the
    /// source read fails.
    #[cfg(test)]
    #[test_util_hdf5::hdf5_1_10_tests]
    pub(crate) fn group_inspection_snapshot(&self) -> Result<Vec<u8>, Error> {
        self.with_edit_session(Change::Nothing, |session| {
            let image = session.image();
            image
                .read_metadata_at(0, image.len().to_usize()?)
                .map_err(Error::from)
        })
    }

    #[cfg(test)]
    pub(crate) fn from_test_edit_session(
        engine: WriteEngine,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: Shared::new(FileInner::from_rw_session(engine, properties)?),
        })
    }

    /// Applies staged edits and publishes pending free-space manager changes.
    ///
    /// Staged edits are applied as one transaction. Dropping every handle to the file before this
    /// call discards them. Immediate [`Dataset::append`] calls publish their elements during the
    /// call. With no staged edits, the editor can publish manager changes
    /// pending from retired append allocations, including replacements that leave EOF unchanged.
    /// For hard-link deletions and same-file copies, updates supported reference counts and
    /// reclaims a deleted object's supported storage when the remaining hard-link and declared
    /// counts are both zero. The editor retains affected storage when count or ownership evidence
    /// is incomplete.
    ///
    /// Requires a read-write file (`File::open_rw`). A read-only file returns
    /// [`Error::ReadOnly`].
    ///
    /// Updates version 1 and version 2 object headers whose chunk 0 is large enough for an Object
    /// Header Continuation message at their existing addresses without relocating them or
    /// rebuilding untouched ancestor groups across all staged edits, covering attribute edits,
    /// dataset overwrites, staged dataset appends, group and dataset creations, object
    /// replacements, same-file and cross-file copies, and hard-link deletions. Multi-hard-linked
    /// targets with a chunk 0 of at least that size remain supported, and stored object references
    /// to those headers remain valid. Symbol-table groups keep their symbol-table storage across
    /// attribute-only edits and convert to compact or dense link storage on link changes when
    /// single-linked, clearing any cached symbol-table entry in the parent symbol-table node or
    /// version 0/1 superblock root entry before switching and reclaiming the superseded
    /// local-heap, B-tree, and symbol-table node spans. Chunked dataset overwrites allocate new
    /// chunks and a new chunk index, update the layout message at the existing header address, and
    /// reclaim the previous chunks and index. Staged dataset appends encode new and rewritten
    /// partial-tail chunks and a rebuilt chunk index, update the dataspace and layout messages at
    /// the existing header address (retaining an extensible chunked dataset's dataspace message in
    /// chunk 0 for version 2 headers when it fits within chunk 0's starting 512-byte sector
    /// alongside the continuation message, or placing it at the end of the final continuation chunk
    /// otherwise), and
    /// reclaim superseded index blocks and replaced partial tail chunks. Hard-link deletions unlink
    /// the target from its parent group, decrement surviving reference counts, and reclaim dying
    /// version 1 and version 2 objects' headers, data storage, chunk indexes, dense attribute, link,
    /// and symbol-table storage, and session-local variable-length global heap collections without
    /// scanning pre-session global heap collections.
    ///
    /// For undersized single-link version 1 or version 2 headers, the editor relocates only the
    /// undersized headers as same-version headers whose chunk 0 is large enough for an Object
    /// Header Continuation message and updates their parent links (cascading through undersized
    /// ancestors to the root when needed), while undersized headers with multiple hard links
    /// return [`Error::EditUnsupported`]. Copying an existing version 1 object also returns
    /// [`Error::EditUnsupported`].
    ///
    /// Outstanding [`Dataset`] and [`Group`] handles stay usable: each path-based handle resolves
    /// its object again by path on its next use, so a long-lived handle reads the file the
    /// commit left. Two exceptions return an error on an invalid state. A *read* through a handle
    /// onto an object the commit deleted, or replaced with one of a different kind
    /// ([`Error::NotADataset`] or [`Error::NotAGroup`]), fails the way opening it would. Its
    /// write methods address the file by path, so they stage and the commit rejects them. A
    /// handle reached by object reference ([`Dataset::dereference`]) has no path to look up, so
    /// it returns [`Error::StaleHandle`] after staging, a commit, or teardown. [`File::sync`]
    /// preserves these handles. Dereference again from a fresh read after relocation or deletion.
    ///
    /// A handle onto an object this commit publishes (one
    /// [`Group::create_group`], [`Group::create_group_with`] or
    /// [`Group::create_dataset`] handed back, or a lookup of a staged name found)
    /// starts reading its object here. Until then it returns
    /// [`Error::NotCommitted`] for anything needing
    /// bytes. A commit that fails before it publishes discards the staged edits,
    /// and the handle then reports [`Error::CreationDiscarded`].
    ///
    /// Under the default [`SyncPolicy::Always`], the commit is durable when it returns. Under
    /// [`SyncPolicy::OnClose`], the writes have reached the operating system unless buffered by an
    /// explicit page buffer, and the editor defers durability until [`sync`](Self::sync) or
    /// [`close`](Self::close). The editor releases eligible freed space for session reuse,
    /// persisted free-space manager updates, or tail truncation under either policy.
    ///
    /// **A commit that fails before live publication or mutation begins leaves every dataset
    /// reading what it read before.** The editor writes new objects, copied subtrees, chunks, chunk
    /// indexes, contiguous allocations, continuation chunks, global heap collections, dense
    /// storage, and any relocated undersized headers before publishing EOF or free-space manager
    /// updates, incrementing copied shared-datatype reference counts, clearing cached symbol-table
    /// entries in parent symbol-table nodes or version 0/1 superblock root entries, applying live
    /// header and contiguous-data switches (followed by any relocated root superblock write, link
    /// removals, and reference-count decrements), and reclaiming dying storage. A failure before
    /// live publication or mutation begins rolls back allocator state, discards pending writes,
    /// and truncates file growth.
    ///
    /// A commit that returns an error clears the staged edits, so
    /// [`has_staged_edits`](Self::has_staged_edits) returns `false` afterwards and
    /// a later commit applies none of them. After an error past publication, the
    /// batch's values are already in the file.
    ///
    /// Non-persistent PAGE sessions place new allocations in fresh typed pages, pad EOF to a page
    /// boundary before publishing EOF, and retain original allocations without reclaiming them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain. Close and reopen the file before editing again.
    ///
    /// Returns [`Error::CommitInterrupted`] if the commit fails after live publication or
    /// in-place mutation begins. The editor discards queued writes and rejects later mutating
    /// operations and explicit synchronization in the session with
    /// [`Error::AllocationPublicationUncertain`] until the file is closed and reopened.
    ///
    /// Returns [`Error::InvalidSpaceOwnershipExtent`] if storage the commit would free overlaps
    /// free space, the superblock, the superblock extension, or a free-space manager block, as in
    /// a damaged file.
    ///
    /// Returns [`Error::EditUnsupported`] if the file or staged edits use an unsupported
    /// structure, such as copying a version 1 object or relocating an undersized header with
    /// multiple hard links. Returns [`Error::CopyScreenUnreadable`] if an in-file copy contains an
    /// unreadable message whose references cannot be screened against the same commit's deletions
    /// or relocations.
    pub fn commit(&self) -> Result<(), Error> {
        self.inner.with_engine_mut_with_layout(
            Change::Relocating,
            LayoutMutation::Committed,
            WriteEngine::commit,
        )
    }

    /// Discards every staged edit without applying it.
    ///
    /// Immediate [`Dataset::append`] calls are not staged, so their elements stay in the file.
    /// A handle onto a staged creation reports [`Error::CreationDiscarded`] afterwards, and a
    /// handle onto an object in the file reads the file. A commit that fails before it publishes
    /// discards the staged edits in the same way. With nothing staged, this changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if this file is read-only, [`Error::FileClosed`] if this file
    /// has been closed, and [`Error::SwmrStagedUnsupported`] if this file is a SWMR writer.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("discard.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1.0, 2.0]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().create_group("draft")?;
    /// assert!(file.has_staged_edits());
    ///
    /// file.discard_staged_edits()?;
    /// assert!(!file.has_staged_edits());
    ///
    /// file.root().create_group("kept")?;
    /// file.commit()?;
    /// file.close()?;
    /// assert_eq!(File::open(&path)?.root().groups()?, ["kept"]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn discard_staged_edits(&self) -> Result<(), Error> {
        self.inner.check_staged_writable()?;
        self.with_edit_session(Change::Nothing, |session| {
            if session.has_staged_edits() {
                session.discard_staged_edits();
            }
            Ok(())
        })
    }

    /// Copy the object at `src` to `dst` within this file (the in-file
    /// `H5Ocopy`), staged until [`commit`](Self::commit).
    ///
    /// A dataset whose storage was never allocated is copied as the storage it
    /// has — none — rather than as the fill value reading it answers with, so a
    /// schema-only dataset stays one. A dataset whose elements live in external
    /// files (`H5Pset_external`) carries that same empty storage while holding
    /// data this crate does not read, and is refused with
    /// [`Error::EditUnsupported`]. Copying it would leave its elements behind.
    ///
    /// Soft and external links are copied with their stored targets, so a relative soft link in
    /// the copy is resolved from the copied group.
    ///
    /// Requires a read-write file (`File::open_rw`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if this file is read-only, or [`Error::Format`] with
    /// [`FormatError::InvalidLinkName`] if any component of `src` or `dst` contains a NUL byte.
    /// The [`commit`](Self::commit) that
    /// applies the copy returns [`Error::EditUnsupported`] if the source reaches one object through
    /// more than one hard link, as an alias or a cycle does, or if a copied group contains a
    /// user-defined link, and [`Error::TraversalLimitExceeded`] if it reaches more objects or hard
    /// links than a copy reads.
    pub fn copy(&self, src: &str, dst: &str) -> Result<(), Error> {
        self.with_edit_session(Change::Relocating, |session| {
            session.copy(&ObjectPathBuf::parse(src)?, &ObjectPathBuf::parse(dst)?)
        })
    }

    /// Stages a deep copy of the object at `src` in `source` at `dst` for the next
    /// [`commit`](Self::commit).
    ///
    /// Accepts any open [`File`] as `source`, including positioned (`File::open`), in-memory
    /// ([`File::from_bytes`]), custom-source ([`File::from_source`]), and read-write
    /// (`File::open_rw`) files. For a read-write source, reads its committed state.
    /// The source must have the same address and length widths as the destination and no
    /// userblock. Reads the source subtree before returning, so `source` need not outlive this
    /// call. Unsupported source storage is rejected here. [`File::commit`] checks destination
    /// collisions and parent groups before publication. Requires a read-write destination
    /// opened with `File::open_rw`.
    ///
    /// Soft and external links are copied with their stored targets, so an absolute soft link in
    /// the copy is resolved from the root group of this file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if this file is read-only, [`Error::FileClosed`] if this file
    /// has been closed, and [`Error::SwmrStagedUnsupported`] if this file is a SWMR writer.
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of `src`
    /// or `dst` contains a NUL byte.
    /// Returns [`Error::EditUnsupported`] if `source` has a userblock, has different file
    /// widths, or uses source storage that cannot be reproduced, if traversing the source subtree
    /// reaches one object through more than one hard link (as an alias or a cycle does), if
    /// either path is the root, or if a live buffered appender overlaps `dst`. Returns
    /// [`Error::TraversalLimitExceeded`] if traversing the source subtree reaches more objects or
    /// hard links than a copy reads. Propagates source-read and preparation errors.
    pub fn copy_from(&self, source: &Self, src: &str, dst: &str) -> Result<(), Error> {
        self.inner.check_staged_writable()?;
        let src = ObjectPathBuf::parse(src)?;
        let dst = ObjectPathBuf::parse(dst)?;
        let tree = source.with_opened_source_and_superblock(|opened, superblock| {
            WriteEngine::prepare_copy_from(
                self.inner.widths(),
                opened,
                superblock,
                source.access_mode(),
                &src,
                &dst,
            )
        })?;
        self.with_edit_session(Change::Relocating, |session| {
            session.stage_copy_from(dst, tree)
        })
    }

    /// Returns whether this file has structural edits staged for [`commit`](Self::commit).
    ///
    /// Staged edits include [`Dataset::write`], [`Dataset::set_attr`],
    /// [`Dataset::set_attr_committed`], [`Dataset::remove_attr`], [`Dataset::append_staged`],
    /// [`Group::create_group`], [`Group::create_group_with`], [`Group::create_dataset`],
    /// [`Group::commit_datatype`], [`Group::create_soft_link`], [`Group::create_external_link`],
    /// [`Group::delete`], [`Group::set_attr`], [`Group::set_attr_committed`],
    /// [`Group::remove_attr`], [`copy`](Self::copy), and [`copy_from`](Self::copy_from).
    /// Immediate [`Dataset::append`] calls are never staged and
    /// do not count. Always returns `false` for a read-only file.
    ///
    /// A `commit` that returns an error clears the staged edits, so this returns `false`
    /// afterwards, as it does after [`discard_staged_edits`](Self::discard_staged_edits).
    pub fn has_staged_edits(&self) -> bool {
        if self.inner.backend_kind != BackendKind::Edit {
            return false;
        }
        self.inner.backend.read_with(|slot| match slot.as_open() {
            Some(Backend::Edit(engine)) => engine.has_staged_edits(),
            _ => false,
        })
    }

    /// Returns a snapshot of this writable session's logical size and reusable free bytes.
    ///
    /// Reports committed changes and immediate appends. Staged edits affect the statistics
    /// when applied by [`commit`](Self::commit). Unused classic aggregate reservations are
    /// included in the reusable total. See [`ReusableSpaceStats::reusable_free_bytes`] for
    /// reservation and persistence semantics.
    ///
    /// Computes the values from cached counters without allocating or enumerating free sections.
    /// The counter work takes constant time with respect to the number of free sections.
    ///
    /// The method shares the session lock with other reads and waits for an edit of the same
    /// session. On some platforms, the first call that waits for an edit can allocate the lock's
    /// internal state. After that, polling does not allocate.
    ///
    /// These values describe session state. They do not predict whether a particular write fits
    /// or how much physical storage is available. For section enumeration, use
    /// [`reusable_free_sections`](Self::reusable_free_sections).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file was opened read-only, or [`Error::FileClosed`]
    /// if the file was closed with [`close`](Self::close). Returns [`Error::Format`] with
    /// [`FormatError::OffsetOverflow`] if the reusable-byte sum exceeds [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::MaxExtent;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("session-stats.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("log").with_data(&[1; 4]).with_chunks(&[4])
    /// #     .with_maxshape(&[MaxExtent::unlimited()]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.dataset("log")?.append(&[2; 4])?;
    /// let stats = file.reusable_space_stats()?;
    /// assert_eq!(stats.logical_size(), file.file_size());
    /// assert!(stats.reusable_free_bytes() <= stats.logical_size());
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn reusable_space_stats(&self) -> Result<ReusableSpaceStats, Error> {
        if self.inner.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        self.inner.backend.read_with(|slot| {
            let Some(Backend::Edit(engine)) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            Ok(engine.reusable_space_stats()?)
        })
    }

    /// Issues pending writes and synchronizes file content and metadata to durable storage.
    ///
    /// Synchronization is durable under every [`SyncPolicy`], including [`SyncPolicy::OnClose`].
    /// In a session rejected with [`Error::AllocationPublicationUncertain`], the editor discards
    /// queued storage writes and rejects synchronization. Other pending writes are issued before
    /// synchronization. New staged edits remain pending for [`commit`](Self::commit).
    /// Elements held by a [`BufferedAppender`] or an [`OwnedBufferedAppender`] require the
    /// appender's buffer to be flushed first. Call [`commit`](Self::commit) before `sync` to
    /// include pending free-space manager changes from immediate tail retirement.
    ///
    /// [`close`](Self::close) and dropping the last handle perform their own synchronization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file has no editing session, or [`Error::FileClosed`] if
    /// it has been sealed. Returns `Error::Io` if writing or synchronization fails.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain. Close and reopen the file before editing again.
    /// Returns [`Error::Format`] if an internal allocation batch remains provisional.
    #[doc(alias = "fsync")]
    pub fn sync(&self) -> Result<(), Error> {
        self.with_edit_session(Change::Nothing, WriteEngine::force_sync)
    }

    /// Commits any staged edits, drops the storage handle, and releases any OS lock on
    /// this file immediately.
    ///
    /// Any surviving [`Dataset`], [`Group`], or [`File`] handle is invalidated when `close`
    /// returns. After `close`, reads, writes, and [`File::refresh`] through surviving handles
    /// return [`Error::FileClosed`], as does an operation on another thread that waits for `close`
    /// to finish. [`File::file_size`] continues to report the final physical byte length observed
    /// before closing, and [`File::metadata_cache_stats`] returns `None`. Dropping every handle
    /// without calling `close` discards staged edits instead.
    ///
    /// To keep reading through surviving handles after committing, use [`close_weak`](Self::close_weak)
    /// instead. A surviving [`File`] clone can also call `close` after another clone called
    /// [`close_weak`](Self::close_weak) to drop the storage handle and release the OS lock
    /// immediately.
    ///
    /// Under [`FileSpaceStrategy::Aggr`] or [`FileSpaceStrategy::FsmAggr`], an ordinary read-write
    /// session releases unused aggregate tails after publishing the shorter EOA with the current
    /// root, provided publication completed successfully. A persistent session returns unused
    /// interior aggregate spare through replacement free-space managers, subject to its
    /// free-section threshold. It then synchronizes pending writes before clearing any session
    /// status flags.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if another handle already closed the file with `close`.
    /// Returns `Error::Io` if writing, synchronizing, or truncating the file fails. Returns
    /// [`Error::Format`] if metadata geometry or address conversion is invalid. Errors from
    /// applying staged edits are returned as described in [`commit`](Self::commit). The failed
    /// commit clears the staged edits, and `close` does not close the file.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_engine::{Error, File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("close.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let dataset = file.dataset("values")?;
    /// file.close()?;
    ///
    /// assert!(matches!(dataset.read::<i32>(), Err(Error::FileClosed)));
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.dataset("values")?.read::<i32>()?, [1, 2, 3]);
    /// reopened.close()?;
    /// # Ok::<(), Error>(())
    /// ```
    pub fn close(self) -> Result<(), Error> {
        self.inner.close_strong()
    }

    /// Commits any staged edits and closes this file for writing while keeping reads open across
    /// surviving handles.
    ///
    /// Dropping every handle without calling `close_weak` or [`close`](Self::close) discards
    /// staged edits instead.
    ///
    /// After `close_weak`, writes through any surviving [`Dataset`], [`Group`], or [`File`]
    /// handle return [`Error::FileClosed`], as does a write on another thread that waits for
    /// `close_weak` to finish. Reads continue to work, and any OS lock stays held until the last
    /// handle derived from this file is dropped or a surviving [`File`] clone calls
    /// [`close`](Self::close).
    ///
    /// Under [`FileSpaceStrategy::Aggr`] or [`FileSpaceStrategy::FsmAggr`], an ordinary read-write
    /// session releases unused aggregate tails after publishing the shorter EOA with the current
    /// root, provided publication completed successfully. A persistent session returns unused
    /// interior aggregate spare through replacement free-space managers, subject to its
    /// free-section threshold. It then synchronizes pending writes before clearing any session
    /// status flags. A handle reached by [`Dataset::dereference`] reports [`Error::StaleHandle`]
    /// after the commit, while a handle opened by path re-resolves and keeps reading.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if another handle already closed the file with `close_weak`
    /// or [`close`](Self::close). Returns `Error::Io` if writing, synchronizing, or truncating
    /// the file fails. Returns [`Error::Format`] if metadata geometry or address conversion is
    /// invalid. Errors from applying staged edits are returned as described in
    /// [`commit`](Self::commit). The failed commit clears the staged edits, and `close_weak` does
    /// not seal the file. Returns [`Error::AllocationPublicationUncertain`] if an earlier editing
    /// outcome is uncertain.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_engine::{Error, File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("close-weak.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let dataset = file.dataset("values")?;
    /// file.close_weak()?;
    ///
    /// assert_eq!(dataset.read::<i32>()?, [1, 2, 3]);
    /// assert!(matches!(File::open(&path), Err(Error::FileLocked(_))));
    /// drop(dataset);
    /// let reopened = File::open(&path)?;
    /// reopened.close()?;
    /// # Ok::<(), Error>(())
    /// ```
    pub fn close_weak(self) -> Result<(), Error> {
        self.inner.close_weak()
    }

    /// Runs `f` with the locked editing session and updates handle revisions for `change`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] for a read-only file, [`Error::FileClosed`] once the file is
    /// sealed by [`close`](Self::close), [`Error::SwmrStagedUnsupported`] for [`Change::Relocating`]
    /// on a SWMR-writer file, or the error returned by `f`.
    fn with_edit_session<R>(
        &self,
        change: Change,
        f: impl FnOnce(&mut WriteEngine) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.inner.with_engine_mut(change, f)
    }

    /// Returns an owned handle to the root group.
    ///
    /// The physical root address is resolved when the handle is used.
    pub fn root(&self) -> Group {
        Group {
            file: self.inner.clone(),
            state: CachedState::empty(),
            path: Some(ObjectPathBuf::root()),
            creation: None,
        }
    }

    /// Resolves a path and returns an owned [`Dataset`] handle.
    ///
    /// Hard and soft links are followed. Relative soft targets start at their containing
    /// group, and absolute targets start at the file root. External links are unsupported, and
    /// user-defined links are reported as missing.
    ///
    /// The dataset uses the file-wide chunk-cache default (configured with
    /// [`FileAccessProperties::with_chunk_cache`]). To override the cache for this
    /// one dataset, use [`dataset_with_options`](Self::dataset_with_options).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte.
    ///
    /// Returns [`Error::NotADataset`] if the path names something that is not a
    /// dataset. Every intermediate component must be a group: if `a/b` is a dataset,
    /// resolving `a/b/c` returns [`Error::NotAGroup`] with `"a/b"`. Missing components and
    /// user-defined links return [`FormatError::PathNotFound`].
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, [`FormatError::ExternalLinkUnsupported`] for an external target, and
    /// [`Error::NotCommitted`] if `path` identifies or traverses a staged symbolic link before
    /// [`File::commit`].
    pub fn dataset(&self, path: &str) -> Result<Dataset, Error> {
        self.dataset_with_options(path, DatasetAccessProperties::new())
    }

    /// Resolve a path and return an owned [`Dataset`] handle, applying per-dataset
    /// [`DatasetAccessProperties`] that override file-wide access defaults.
    ///
    /// This is the dataset-open-with-access-property-list path (HDF5's `dapl`):
    /// the properties' chunk cache corresponds to `H5Pset_chunk_cache` and takes
    /// precedence, for this dataset only, over the `H5Pset_cache`-style
    /// file-wide default.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`dataset`](Self::dataset).
    pub fn dataset_with_options(
        &self,
        path: &str,
        properties: DatasetAccessProperties,
    ) -> Result<Dataset, Error> {
        let chunk_cache = properties.resolved_chunk_cache(self.inner.access_properties.chunk_cache);
        let path = ObjectPathBuf::parse(path)?;
        let found = self.inner.try_with_read_section(|section| {
            section.find_object(Some(&path), || section.resolve_path(&path.as_path()))
        })?;
        match found {
            FoundObject::Staged {
                kind: StagedKind::Dataset,
                creation,
                path,
            } => Ok(Dataset::pending(
                self.inner.clone(),
                chunk_cache,
                path,
                creation,
            )),
            FoundObject::StagedSymbolicLink { path } => Err(Error::NotCommitted(path.to_string())),
            FoundObject::Stored { at, header } if header.has_message(MessageType::DATA_LAYOUT) => {
                Ok(Dataset::new(
                    self.inner.clone(),
                    at,
                    header,
                    chunk_cache,
                    Some(path),
                ))
            }
            FoundObject::Staged { .. }
            | FoundObject::StagedCommittedDatatype { .. }
            | FoundObject::Stored { .. } => Err(Error::NotADataset(path.to_string())),
        }
    }

    /// Resolves a path and returns an owned [`Group`] handle.
    ///
    /// Hard and soft links are followed. Relative soft targets start at their containing
    /// group, and absolute targets start at the file root. External links are unsupported, and
    /// user-defined links are reported as missing.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte.
    ///
    /// Returns [`Error::NotAGroup`] if the path identifies an object that is not a
    /// group, and [`FormatError::PathNotFound`] if it identifies nothing.
    ///
    /// Every intermediate component must be a group: if `a/b` is a dataset,
    /// resolving `a/b/c` returns [`Error::NotAGroup`] with `"a/b"`. Missing components and
    /// user-defined links return [`FormatError::PathNotFound`].
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, [`FormatError::ExternalLinkUnsupported`] for an external target, and
    /// [`Error::NotCommitted`] if `path` identifies or traverses a staged symbolic link before
    /// [`File::commit`].
    pub fn group(&self, path: &str) -> Result<Group, Error> {
        let path = ObjectPathBuf::parse(path)?;
        let found = self.inner.try_with_read_section(|section| {
            section.find_object(Some(&path), || section.resolve_path(&path.as_path()))
        })?;
        match found {
            FoundObject::Staged {
                kind: StagedKind::Group,
                creation,
                path,
            } => Ok(Group::pending(self.inner.clone(), path, creation)),
            FoundObject::StagedSymbolicLink { path } => Err(Error::NotCommitted(path.to_string())),
            FoundObject::Stored { at, header } if header.is_group() => {
                Ok(Group::new(self.inner.clone(), at, Some(path)))
            }
            // Normalized, so that the same object refused here and refused by a
            // live handle below names itself the same way: a handle knows only
            // the normalized path it memoized.
            FoundObject::Staged { .. }
            | FoundObject::StagedCommittedDatatype { .. }
            | FoundObject::Stored { .. } => Err(Error::NotAGroup(path.to_string())),
        }
    }

    /// Resolves `path` and opens the target as an [`Object`].
    ///
    /// Returns [`Object::Group`] for a group, [`Object::Dataset`] for a dataset with the
    /// file-wide chunk-cache default, or [`Object::NamedDatatype`] for a committed (`H5Tcommit`)
    /// datatype. Paths `"/"`, `""`, and `"."` identify the root group.
    ///
    /// Hard and soft links are followed. Relative soft targets start at their containing group,
    /// and absolute targets start at the file root. External links are unsupported, and
    /// user-defined links are reported as missing.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte,
    /// and [`FormatError::PathNotFound`] if a component is missing or identifies a user-defined
    /// link.
    ///
    /// Returns [`Error::NotAGroup`] if an intermediate component is not a group, and
    /// [`Error::UnknownObjectKind`] if the target object header is not a group, dataset, or
    /// committed datatype.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution follows more than 64 soft links,
    /// [`FormatError::ExternalLinkUnsupported`] for an external target, and [`Error::NotCommitted`]
    /// if `path` identifies or traverses a staged symbolic link before [`File::commit`]. Returns
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], and propagates
    /// [`Error::Format`] from reading or parsing object headers and messages.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Datatype;
    /// use hdf5_pure_engine::{File, FileBuilder, Object};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// builder.commit_datatype("sample_type", Datatype::i32());
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// match file.object("values")? {
    ///     Object::Dataset(dataset) => assert_eq!(dataset.read::<i32>()?, [1, 2, 3]),
    ///     _ => unreachable!(),
    /// }
    /// assert!(matches!(file.object("sample_type")?, Object::NamedDatatype(_)));
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn object(&self, path: &str) -> Result<Object, Error> {
        let path = ObjectPathBuf::parse(path)?;
        self.inner.try_with_read_section(|section| {
            let found =
                section.find_object(Some(&path), || section.resolve_path(&path.as_path()))?;
            FileInner::open_found_object(&self.inner, section, found, Some(&path), || {
                path.to_string()
            })
        })
    }

    /// Refreshes the file's length, superblock, and metadata cache to observe data appended by a
    /// concurrent writer.
    ///
    /// Uses positioned I/O to query the updated file length, re-validate the superblock, and
    /// reload any superblock extension and shared-message table without re-reading dataset storage.
    /// Invalidates cached metadata entries on success, and preserves the previous superblock,
    /// length, shared-message table, and metadata cache if refreshing fails.
    /// Retries transient superblock parse failures and extension or shared-message table checksum
    /// mismatches a bounded number of times, and returns non-checksum extension or table errors
    /// on the first attempt. With a version-3 superblock, the physical file may be shorter than
    /// the recorded EOF while the writer extends it. Obtain new [`Dataset`] and [`Group`] handles
    /// after refreshing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if the file was closed with [`close`](Self::close).
    /// Returns [`Error::SwmrUnsupported`] if the file was opened without `File::open_swmr` or
    /// `File::open_swmr_with_options`.
    /// Returns [`Error::HandlesOutstanding`] if an owned [`Dataset`], [`Group`], [`Attribute`],
    /// [`Attrs`], or [`Links`] handle, an active [`Group::iter_datasets`] iterator, or a clone of
    /// this file is alive.
    /// Returns `Error::Io` if querying the file's length fails, or [`Error::Format`] if
    /// superblock validation or checksum verification fails across all attempts or if reading the
    /// superblock extension or shared-message table fails.
    pub fn refresh(&mut self) -> Result<(), Error> {
        #[cfg(feature = "fs")]
        {
            let inner = Shared::get_mut(&mut self.inner).ok_or(Error::HandlesOutstanding)?;
            inner.refresh()
        }
        #[cfg(not(feature = "fs"))]
        {
            let _ = Shared::get_mut(&mut self.inner).ok_or(Error::HandlesOutstanding)?;
            Err(Error::SwmrUnsupported)
        }
    }

    // --- delegating value getters (forward to the shared inner state) ---

    /// Returns the access properties this file was opened with.
    ///
    /// An open without options, such as `File::open`, has [`FileAccessProperties::new`].
    pub fn access_properties(&self) -> FileAccessProperties {
        self.inner.access_properties()
    }

    /// Returns the file-creation properties read from this file's stored metadata.
    ///
    /// Populates the address and length widths from the superblock, the effective userblock size
    /// from the image's signature offset (including relocated images), any File Space Info
    /// settings from the superblock extension, and the root group's link phase-change thresholds
    /// and link creation-order policy. Leaves [`FileCreateProperties::libver_bounds`] as `None`,
    /// because write-time library-version bounds are not stored on disk. Inspect the on-disk
    /// format version with [`Self::libver_bound`] or [`Self::superblock`].
    ///
    /// Uses [`LinkPhaseChange::default`] when Group Info is absent, and
    /// [`CreationOrder::Untracked`] for a version 1 symbol-table root group or when Link Info is
    /// absent. Works with buffered, streaming, and editing handles. Editing handles read the
    /// published metadata, excluding staged edits. libhdf5 reads a file's creation properties
    /// through `H5Fget_create_plist`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if the file was closed with [`Self::close`], or
    /// [`Error::NotAGroup`] with an empty path if the root object is not a group.
    ///
    /// Returns [`Error::Format`] if the effective base is not a valid [`UserblockSize`], if the
    /// superblock extension or its File Space Info message is malformed or unreadable, if the
    /// root object header or its Group Info or Link Info messages fail to parse (including
    /// [`FormatError::DuplicateGroupInfo`], [`FormatError::DuplicateLinkInfo`],
    /// [`FormatError::LinkCreationOrderIndexedWithoutTracking`], and
    /// [`FormatError::InvalidLinkCreationOrderCounter`]), or if a source read fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{
    ///     CreationOrder, File, FileBuilder, FileCreateProperties, LinkPhaseChange,
    /// };
    ///
    /// let expected = FileCreateProperties::new()
    ///     .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
    ///     .with_root_group_link_creation_order(CreationOrder::Indexed);
    /// let mut builder = FileBuilder::new();
    /// builder.with_create_properties(expected);
    /// builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// assert_eq!(file.create_properties()?, expected);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Fget_create_plist")]
    pub fn create_properties(&self) -> Result<FileCreateProperties, Error> {
        self.inner.create_properties()
    }

    /// What this file's metadata cache has done, and what it is holding.
    ///
    /// [`FileAccessProperties::with_metadata_cache`] sets a byte budget before
    /// any read has happened; this is how a caller finds out whether it was the
    /// right one. See [`MetadataCacheStats`] for which figure answers which
    /// question. Together the two are the `hdf5-pure` counterpart of HDF5's
    /// `H5Fget_mdc_hit_rate` and `H5Fget_mdc_size`.
    ///
    /// Returns `None` when no metadata cache is active: an in-memory open
    /// ([`from_bytes`](Self::from_bytes)), an on-demand open
    /// (`open`, `open_swmr`,
    /// `open_swmr_writer`, [`from_source`](Self::from_source), or
    /// `open_rw`) whose metadata cache is left disabled, or a file closed with
    /// [`close`](Self::close).
    ///
    /// # Examples
    ///
    /// ```
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("data.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("a").with_data(&[1.0, 2.0]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_core::MetadataCacheConfig;
    /// use hdf5_pure_engine::{File, FileAccessProperties};
    ///
    /// let properties =
    ///     FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(8 << 20));
    /// let file = File::open_with_options(&path, properties)?;
    /// for name in file.root().datasets()? {
    ///     let _ = file.dataset(&name)?.read_raw()?;
    /// }
    ///
    /// let stats = file.metadata_cache_stats().expect("the budget enabled a cache");
    /// assert!(stats.reads() > 0);
    /// file.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    /// Zero this file's metadata-cache counters, keeping every cached entry.
    ///
    /// HDF5's `H5Freset_mdc_hit_rate_stats`, for measuring one phase of a
    /// program rather than a whole run: the reads that populate a cache miss by
    /// definition, so a hit rate taken over the run charges the steady state for
    /// the warm-up. Reset after warming to measure the part that repeats.
    ///
    /// It evicts nothing: occupancy, which
    /// [`metadata_cache_stats`](Self::metadata_cache_stats) also reports, is a
    /// measurement of the cache rather than a tally of its history. A file with
    /// no metadata cache ignores the call.
    pub fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }

    /// Returns a reference to the parsed superblock.
    ///
    /// The address accessors return the encoded values. The base and end-of-file
    /// addresses are absolute. The other metadata addresses are base-relative [`RelativeAddress`]
    /// values, interpreted through the opened image's address map during navigation.
    /// For a relocated image, the effective base and EOF differ from the encoded values.
    pub fn superblock(&self) -> &Superblock {
        self.inner.superblock()
    }

    /// Resolves a relative address using this file's effective address base.
    ///
    /// For a relocated image, the effective base is the physical signature position. The encoded
    /// [`Superblock::base_address`] may differ. The resolved position need not lie within the
    /// file's current length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DefinedAddressIsUndefined`] if `stored` is the undefined marker at
    /// this file's address width, or [`FormatError::OffsetOverflow`] if the sum exceeds
    /// [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::UserblockSize;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_userblock(UserblockSize::try_from(512)?);
    /// # let file = File::from_bytes(builder.finish()?)?;
    /// let relative = file.superblock().root_group_address();
    /// let physical = file.resolve_address(relative)?;
    /// assert_eq!(physical.get(), 512 + relative.get());
    /// assert_eq!(file.relative_address(physical)?, relative);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn resolve_address(&self, stored: RelativeAddress) -> Result<PhysicalAddress, FormatError> {
        if stored.is_undefined(self.superblock().offset_size()) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: stored.get(),
                offset_size: self.superblock().offset_size().get(),
            });
        }
        self.address_map().to_physical(stored)
    }

    /// Returns the relative address of a physical position using this file's effective address base.
    ///
    /// Uses the same effective base as [`resolve_address`](Self::resolve_address), including for
    /// relocated images. The physical position need not lie within the file's current length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if `physical` lies below the effective base, or
    /// [`FormatError::DefinedAddressIsUndefined`] if the result is the undefined marker at this
    /// file's address width.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{PhysicalAddress, UserblockSize};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_userblock(UserblockSize::try_from(512)?);
    /// # let file = File::from_bytes(builder.finish()?)?;
    /// let origin = PhysicalAddress::new(512);
    /// let relative = file.relative_address(origin)?;
    /// assert_eq!(relative.get(), 0);
    /// assert_eq!(file.resolve_address(relative)?, origin);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    ///
    /// A relative address cannot be passed as a physical position:
    ///
    /// ```compile_fail,E0308
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_engine::File;
    ///
    /// fn convert(file: &File, relative: RelativeAddress) {
    ///     let _ = file.relative_address(relative);
    /// }
    /// ```
    pub fn relative_address(
        &self,
        physical: PhysicalAddress,
    ) -> Result<RelativeAddress, FormatError> {
        let stored = self.address_map().to_stored(physical)?;
        if stored.is_undefined(self.superblock().offset_size()) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: stored.get(),
                offset_size: self.superblock().offset_size().get(),
            });
        }
        Ok(stored)
    }

    /// Returns the address and length widths validated when this file was opened.
    #[cfg(test)]
    pub(crate) fn widths(&self) -> FormatWidths {
        self.inner.widths()
    }

    /// Returns the file-space configuration recorded in the superblock extension.
    ///
    /// Returns `Ok(None)` if the file has no File Space Info message. Callers that need the
    /// default configuration can apply [`Option::unwrap_or_default`] to the returned option.
    /// Strategies without free-space managers use the normalized values described by
    /// [`FileSpaceSettings`]. A version 0 message uses [`hdf5_pure_core::FileSpacePageSize::DEFAULT`] for its
    /// absent page-size field.
    ///
    /// Works with buffered, streaming, and editing handles. Editing handles read the current
    /// published metadata, excluding staged edits. Use [`Self::reusable_space_stats`] and
    /// [`Self::reusable_free_sections`] to inspect a writable session's reusable space, and
    /// [`Self::file_space_info`] for raw message fields.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the message or its superblock-extension metadata is malformed
    /// or unreadable, including an invalid address, object header, or page size.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::FileSpaceStrategy;
    /// use hdf5_pure_engine::File;
    /// # use hdf5_pure_core::FileSpaceSettings;
    /// # use hdf5_pure_engine::FileBuilder;
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("settings.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_file_space_settings(
    /// #     FileSpaceSettings::fsm_aggr()
    /// #         .with_persistence(true)
    /// #         .with_threshold(128),
    /// # );
    /// # builder.create_dataset("data").with_data(&[1, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open(&path)?;
    /// if let Some(settings) = file.file_space_settings()? {
    ///     assert_eq!(settings.strategy(), FileSpaceStrategy::FsmAggr);
    ///     assert_eq!(settings.threshold(), 128);
    /// }
    /// if let Some(report) = file.persisted_free_sections()? {
    ///     println!("free bytes: {}", report.free_bytes());
    ///     for manager in report.managers() {
    ///         println!(
    ///             "slot {}: {}, {} sections",
    ///             manager.slot(),
    ///             manager.role(),
    ///             manager.free_sections().section_count()
    ///         );
    ///     }
    /// }
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn file_space_settings(&self) -> Result<Option<FileSpaceSettings>, Error> {
        Ok(self
            .inner
            .parse_file_space_info()?
            .map(|info| info.settings()))
    }

    /// Returns the parsed File Space Info message, including its storage-layout fields.
    ///
    /// This advanced metadata view includes the page-end metadata threshold, the end of
    /// allocation before manager placement, and manager-address slots. Use
    /// [`Self::file_space_settings`] for the recorded configuration and
    /// [`Self::persisted_free_sections`] for stored free sections.
    ///
    /// Returns `Ok(None)` if the message is absent. Works with buffered, streaming, and editing
    /// handles. Editing handles read the current published metadata, excluding staged edits.
    /// Parsed version 0 messages retain their six manager slots when persistent and have no
    /// pre-manager end-of-allocation field, as described by [`FileSpaceInfo`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the message or its superblock-extension metadata is malformed
    /// or unreadable, including an invalid address, object header, or page size.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// # use hdf5_pure_core::FileSpaceSettings;
    /// # use hdf5_pure_engine::FileBuilder;
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("raw-file-space-info.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_file_space_settings(
    /// #     FileSpaceSettings::fsm_aggr()
    /// #         .with_persistence(true),
    /// # );
    /// # builder.create_dataset("data").with_data(&[1, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open(&path)?;
    /// if let Some(info) = file.file_space_info()? {
    ///     println!("EOA before managers: {:?}", info.eoa_pre_fsm());
    ///     println!("manager addresses: {:?}", info.manager_addrs());
    ///     println!("page-end metadata threshold: {:?}", info.page_end_meta_threshold());
    /// }
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn file_space_info(&self) -> Result<Option<FileSpaceInfo>, Error> {
        self.inner.parse_file_space_info()
    }

    /// Returns the sections recorded in the file's persisted free-space managers.
    ///
    /// Reads managers through buffered or streaming sources without requiring a whole-file
    /// copy. Returns `None` if the File Space Info message is absent or persistence is disabled.
    /// Configured persistence with zero sections returns `Some` with an empty report.
    ///
    /// Section and manager addresses are base-relative [`RelativeAddress`] values. For a relocated
    /// source image, the reader resolves relative addresses against the effective base of that image.
    ///
    /// Each defined manager has a report, including empty managers and managers with an unknown
    /// role. The combined count and free-byte total equal the sums of the per-manager values.
    /// [`PersistedFreeSections::manager_metadata_bytes`] reports the file bytes allocated to
    /// manager headers and section lists, including unused list capacity. A manager with zero
    /// free sections can occupy file storage.
    /// Session-reusable space is available through
    /// [`reusable_free_sections`](Self::reusable_free_sections).
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if the file was closed with [`close`](Self::close).
    /// Returns [`Error::FreeSectionInspectionUnsupported`] if this is a writable handle.
    /// Returns [`Error::OverlappingFreeSections`] if free sections overlap within or across
    /// managers, including duplicate extents.
    /// Returns [`Error::Format`] if File Space Info records the same manager header address in
    /// multiple slots, File Space Info or manager metadata is malformed or truncated,
    /// a manager header or section-list checksum fails verification,
    /// manager allocations overlap, an allocation or section exceeds the file allocation, or an
    /// address or byte total overflows. Source read errors are also reported through [`Error::Format`].
    ///
    /// # Examples
    ///
    /// Absence of persistence and configured persistence with zero sections are distinct:
    ///
    /// ```
    /// use hdf5_pure_core::FileSpaceSettings;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let file = File::from_bytes(FileBuilder::new().finish()?)?;
    /// assert_eq!(file.persisted_free_sections()?, None);
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_file_space_settings(
    ///     FileSpaceSettings::fsm_aggr()
    ///         .with_persistence(true),
    /// );
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let report = file.persisted_free_sections()?.expect("persistence is configured");
    /// assert_eq!(report.section_count(), 0);
    /// assert_eq!(report.free_bytes(), 0);
    /// assert_eq!(report.manager_metadata_bytes(), 0);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    ///
    /// Reads sections through a streaming handle, prints free bytes and manager metadata bytes,
    /// and compares the combined count with the manager counts:
    ///
    /// ```
    /// # use hdf5_pure_core::FileSpaceSettings;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// use hdf5_pure_core::RelativeAddress;
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("free-sections.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_file_space_settings(
    /// #     FileSpaceSettings::fsm_aggr()
    /// #         .with_persistence(true),
    /// # );
    /// # builder.create_dataset("a").with_data(&[1; 100]);
    /// # builder.create_dataset("b").with_data(&[2; 400]);
    /// # builder.create_dataset("c").with_data(&[3; 100]);
    /// # builder.write(&path)?;
    /// # {
    /// #     let file = File::open_rw(&path)?;
    /// #     file.root().delete("b")?;
    /// #     file.commit()?;
    /// # }
    ///
    /// let file = File::open(&path)?;
    /// let report = file.persisted_free_sections()?.expect("persistence is configured");
    /// println!("Free section bytes: {}", report.free_bytes());
    /// println!("Persisted manager metadata bytes: {}", report.manager_metadata_bytes());
    /// let section = report.sections().next().expect("deleted storage is free");
    /// let start: RelativeAddress = section.address();
    /// let end: RelativeAddress = section.end_address();
    /// assert_eq!(end.get() - start.get(), section.length().get());
    /// assert_eq!(
    ///     report.managers().iter().map(|manager| manager.free_sections().section_count())
    ///         .sum::<usize>(),
    ///     report.section_count(),
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn persisted_free_sections(&self) -> Result<Option<PersistedFreeSections>, Error> {
        if self.inner.backend_kind == BackendKind::Edit {
            return Err(Error::FreeSectionInspectionUnsupported);
        }
        let Some(info) = self.inner.parse_file_space_info()? else {
            return Ok(None);
        };
        if !info.persist() {
            return Ok(None);
        }
        let stored_eof = self
            .inner
            .superblock
            .eof_address()
            .get()
            .checked_sub(self.inner.superblock.base_address().get())
            .ok_or_else(|| {
                FormatError::InvalidFreeSpaceManager(
                    "the end of file is below the stored base address".into(),
                )
            })?;
        Ok(Some(self.inner.try_with_read_section(|section| {
            PersistedFreeSections::read(section.source().physical_view(), stored_eof, &info)
                .map_err(Error::from)
        })?))
    }

    /// Returns the free sections currently reusable by this editing session.
    ///
    /// Reports committed changes and immediate in-place appends. Staged edits affect the report after
    /// [`commit`](Self::commit). Sections use [`PhysicalAddress`] offsets from the beginning of the
    /// file, counting any userblock prefix.
    ///
    /// The report can include session aggregate reservations and space absent from persisted
    /// managers. Persisted manager contents are available through
    /// [`persisted_free_sections`](Self::persisted_free_sections) on a read-only handle.
    /// For the same session state, the byte total equals [`ReusableSpaceStats::reusable_free_bytes`].
    /// Adjacent sections can remain separate across page types.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file was opened read-only, or [`Error::FileClosed`] if
    /// the file was closed with [`close`](Self::close). Returns [`Error::Format`]
    /// if a section has zero length or its end address or the total free bytes overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::FileSpaceSettings;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// use hdf5_pure_core::PhysicalAddress;
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("reusable-sections.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    /// # builder.create_dataset("a").with_data(&[1; 100]);
    /// # builder.create_dataset("b").with_data(&[2; 400]);
    /// # builder.create_dataset("c").with_data(&[3; 100]);
    /// # builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// file.root().delete("b")?;
    /// file.commit()?;
    /// let stats = file.reusable_space_stats()?;
    /// let sections = file.reusable_free_sections()?;
    /// assert!(sections.section_count() > 0);
    /// assert_eq!(stats.reusable_free_bytes(), sections.free_bytes());
    /// for section in sections.sections() {
    ///     let start: PhysicalAddress = section.address();
    ///     let end: PhysicalAddress = section.end_address();
    ///     assert_eq!(end.get() - start.get(), section.length().get());
    /// }
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn reusable_free_sections(&self) -> Result<FreeSections<PhysicalAddress>, Error> {
        if self.inner.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        self.inner.backend.read_with(|slot| {
            let Some(Backend::Edit(engine)) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            engine.reusable_free_sections()
        })
    }

    /// Returns the physical byte length of the backing store.
    ///
    /// This includes any userblock prefix and trailing bytes. For a SWMR reader, this is the
    /// length observed at open or during the last successful [`File::refresh`]. After
    /// [`close`](Self::close), this returns the final physical byte length observed before closing.
    /// The encoded [`Superblock::eof_address`] may use a different coordinate frame if the image was
    /// relocated.
    pub fn file_size(&self) -> u64 {
        self.inner.file_size()
    }

    /// The minimum library version required to read this file, derived from its
    /// superblock version (the *low bound* of HDF5's `H5Fget_libver_bounds`).
    pub fn libver_bound(&self) -> LibVer {
        self.inner.libver_bound()
    }

    /// Returns an owned [`RawChunkSource`] for streaming encoded chunks from this file's backing
    /// store.
    pub(crate) fn raw_chunk_source(&self) -> Result<RawChunkSource, Error> {
        #[cfg(feature = "std")]
        {
            if self.inner.is_read_closed() {
                return Err(Error::FileClosed);
            }
            Ok(RawChunkSource { file: self.clone() })
        }
        #[cfg(not(feature = "std"))]
        {
            let backing = self.inner.backend.read_with(|slot| match slot.as_open() {
                Some(Backend::InMemory(bytes)) => Ok(RawChunkBacking::InMemory(Arc::clone(bytes))),
                Some(Backend::Streaming(streaming)) => {
                    Ok(RawChunkBacking::Streaming(Arc::clone(&streaming.raw)))
                }
                Some(Backend::Edit(_)) => Ok(RawChunkBacking::Empty),
                None => Err(Error::FileClosed),
            })?;
            Ok(RawChunkSource {
                backing,
                address_map: self.address_map(),
            })
        }
    }

    /// Calls `f` with the original backend and the opened image's format and address map.
    ///
    /// For editable backends, holds the write-engine lock for reading during the callback. The
    /// callback uses the supplied source for accesses to this backend.
    #[cfg(test)]
    pub(crate) fn with_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> R {
        self.inner
            .with_open_read_section(|section| f(section.source()))
            .expect("with_opened_source requires an open File")
    }

    /// Calls `f` with the original backend, image format, and current superblock, retrying SWMR
    /// checksum mismatches.
    ///
    /// For editable backends, locks the write engine for reading during `f` and passes the engine's
    /// current superblock. On a SWMR backend, retries `f` on a checksum mismatch up to
    /// [`SWMR_METADATA_READ_ATTEMPTS`] attempts while invalidating cached metadata.
    ///
    /// # Errors
    ///
    /// Returns the error from `f` on non-SWMR backends, on the first error that is not a checksum
    /// mismatch, or after [`SWMR_METADATA_READ_ATTEMPTS`] checksum mismatches on a SWMR backend.
    pub(crate) fn with_opened_source_and_superblock<R>(
        &self,
        mut f: impl FnMut(&OpenedSource<'_>, &Superblock) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.inner
            .try_with_read_section(|section| f(section.source(), section.superblock()))
    }

    /// The access mode this file was opened under, which a cross-file copy passes
    /// to every parse it makes of this file's objects.
    pub(crate) fn access_mode(&self) -> AccessMode {
        self.inner.access_mode()
    }

    /// Returns the identity of the file this handle opened from a path, or `None` for a handle
    /// built from bytes or a [`Source`], and where the platform or the file system cannot identify
    /// the file.
    #[cfg(feature = "fs")]
    pub(crate) fn identity(&self) -> Option<FileIdentity> {
        self.inner.identity
    }

    /// Returns the editing session's object change count, or 0 for a file without one.
    #[cfg(feature = "std")]
    pub(crate) fn object_changes(&self) -> u64 {
        if self.inner.backend_kind != BackendKind::Edit {
            return 0;
        }
        self.inner.backend.read_with(|slot| match slot {
            BackendSlot::Open(backend) => backend.object_changes(),
            BackendSlot::Closed(snapshot) => snapshot.object_changes,
        })
    }

    /// Returns the effective base used to interpret stored metadata addresses in this image.
    pub(crate) fn base_address(&self) -> BaseAddress {
        self.inner.base_address()
    }

    /// Returns the mapping between stored addresses and physical positions in this image.
    pub(crate) fn address_map(&self) -> AddressMap {
        self.inner.address_map()
    }

    /// Returns the class of the object whose header is at `header`, and the hard links of the
    /// object if it is a group.
    ///
    /// The result includes the parsed header for later reuse. In a version 2 group,
    /// discovery reads hard-link addresses and skips soft, external, and user-defined target
    /// values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for a malformed object header or a link-storage format error
    /// encountered during discovery.
    pub(crate) fn hard_links_at(
        &self,
        header: PhysicalAddress,
    ) -> Result<(ObjectClass, Vec<GroupEntry>, ParsedHeader), Error> {
        let revision = self.inner.content_revision();
        let parsed = self.inner.parse_header(header.get())?;
        let class = ObjectClass::from(&parsed);
        let links = match class {
            ObjectClass::Group => self.inner.try_with_read_section(|section| {
                Ok(section.group_children(&parsed, group_v2::GroupEntryProjection::Discovery)?)
            })?,
            ObjectClass::Dataset | ObjectClass::NamedDatatype | ObjectClass::Unknown => Vec::new(),
        };
        Ok((
            class,
            links,
            ParsedHeader::new(Shared::clone(&self.inner), header, revision, parsed),
        ))
    }

    /// Reads an object's class, optional group link storage, and checked discovery header.
    ///
    /// # Errors
    ///
    /// Propagates object-header parsing and group link inspection errors.
    pub(crate) fn repack_links_at(
        &self,
        header: PhysicalAddress,
    ) -> Result<(ObjectClass, Option<GroupLinkStorage>, ParsedHeader), Error> {
        let revision = self.inner.content_revision();
        let parsed = self.inner.parse_header(header.get())?;
        let class = ObjectClass::from(&parsed);
        let links = if class == ObjectClass::Group {
            Some(self.inner.group_link_storage(&parsed)?)
        } else {
            None
        };
        Ok((
            class,
            links,
            ParsedHeader::new(Shared::clone(&self.inner), header, revision, parsed),
        ))
    }

    /// Reads attributes, reconstruction metadata, and effective Group Info at `header`.
    ///
    /// Consumes `parsed` under the source, address, and revision checks of [`ParsedHeader`].
    /// A fresh parse retains only the Attribute, Attribute Info, and Group Info messages. Uses
    /// default Group Info when the message is absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if `parsed` belongs to another
    /// source or address. Propagates object-header, attribute-reading, and Group Info parsing errors.
    pub(crate) fn attr_messages_and_group_info_at(
        &self,
        header: PhysicalAddress,
        mut parsed: Option<ParsedHeader>,
    ) -> Result<(AttributeReconstruction, GroupInfo), Error> {
        self.inner.try_with_read_section(|section| {
            let header = self.header_in(
                section,
                header,
                parsed.take(),
                MessageFilter::Only(&mut |message_type, _| {
                    matches!(
                        message_type,
                        MessageType::ATTRIBUTE
                            | MessageType::ATTRIBUTE_INFO
                            | MessageType::GROUP_INFO
                    )
                }),
            )?;
            Ok((
                section.attribute_reconstruction(&header)?,
                section.messages(&header).group_info()?,
            ))
        })
    }

    /// Returns a handle to the dataset whose object header is at `header`, which `path`
    /// identifies from the root group.
    ///
    /// The handle has the chunk cache of the file's access properties. Consumes `parsed` under
    /// the source, address, and revision checks of [`ParsedHeader`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the object header does not parse, or with
    /// [`FormatError::Internal`] if `parsed` belongs to another source or address. Returns
    /// [`Error::NotADataset`] if the object has another class.
    pub(crate) fn dataset_at(
        &self,
        header: PhysicalAddress,
        path: ObjectPathBuf,
        mut parsed: Option<ParsedHeader>,
    ) -> Result<Dataset, Error> {
        let (at, parsed) = self.inner.try_with_read_section(|section| {
            Ok::<_, Error>((
                section.revisions().at(header.get()),
                self.header_in(section, header, parsed.take(), MessageFilter::All)?,
            ))
        })?;
        if ObjectClass::from(&parsed) != ObjectClass::Dataset {
            return Err(Error::NotADataset(path.to_string()));
        }
        let chunk_cache = DatasetAccessProperties::new()
            .resolved_chunk_cache(self.inner.access_properties.chunk_cache);
        Ok(Dataset::new(
            Shared::clone(&self.inner),
            at,
            parsed,
            chunk_cache,
            Some(path),
        ))
    }

    /// Returns the datatype of the committed datatype whose object header is at `header`.
    ///
    /// Consumes `parsed` under the source, address, and revision checks of [`ParsedHeader`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the object header or its Datatype message does not parse,
    /// or with [`FormatError::Internal`] if `parsed` belongs to another source or address. Returns
    /// [`Error::MissingMessage`] if the header has no Datatype message.
    pub(crate) fn named_datatype_at(
        &self,
        header: PhysicalAddress,
        mut parsed: Option<ParsedHeader>,
    ) -> Result<Datatype, Error> {
        self.inner.try_with_read_section(|section| {
            let header = self.header_in(section, header, parsed.take(), MessageFilter::All)?;
            Ok(section.messages(&header).datatype()?.into_datatype())
        })
    }

    /// Reuses a current parsed header or reads the messages `filter` keeps at `address`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if `parsed` belongs to another
    /// source or address. Propagates object-header parsing errors.
    fn header_in(
        &self,
        section: &ReadSection<'_>,
        address: PhysicalAddress,
        parsed: Option<ParsedHeader>,
        filter: MessageFilter<'_>,
    ) -> Result<ObjectHeader, Error> {
        match parsed
            .map(|parsed| parsed.reuse(self, address, section.revisions().content))
            .transpose()?
            .flatten()
        {
            Some(header) => Ok(header),
            None => Ok(section.parse_header_filtered(address.get(), filter)?),
        }
    }
}

// ---------------------------------------------------------------------------
// Object reference target
// ---------------------------------------------------------------------------

/// An HDF5 object opened by path or by dereferencing an object reference.
///
/// Returned by [`File::object`], [`Group::object`], and [`Dataset::dereference`].
///
/// [`Object::Dataset`] boxes its [`Dataset`] handle because that handle stores a parsed object
/// header and is much larger than a [`Group`] handle or a [`Datatype`]. Boxing keeps `Object` and
/// `Vec<Object>` compact without a size disparity, and `Box<Dataset>` derefs to `&Dataset`.
///
/// This enum is marked `#[non_exhaustive]` so future HDF5 object kinds can be added without a
/// breaking change. Match with a wildcard `_` arm.
#[non_exhaustive]
pub enum Object {
    /// An opened group handle.
    Group(Group),
    /// An opened dataset handle, boxed to keep `Object` compact.
    Dataset(Box<Dataset>),
    /// A decoded committed (`H5Tcommit`) datatype.
    NamedDatatype(Datatype),
}

impl fmt::Debug for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Group(_) => f.write_str("Object::Group"),
            Self::Dataset(_) => f.write_str("Object::Dataset"),
            Self::NamedDatatype(datatype) => f
                .debug_tuple("Object::NamedDatatype")
                .field(datatype)
                .finish(),
        }
    }
}

/// An opened HDF5 attribute on a [`Group`] or [`Dataset`].
///
/// Returned by [`Group::attr`] and [`Dataset::attr`], and yielded by [`Attrs`]. Stores the
/// attribute's name, parsed
/// [`Dataspace`], resolved [`Datatype`], raw element bytes, optional creation-order index, and a
/// handle to the open [`File`] for reading variable-length string payloads from the global heap
/// during [`value`](Self::value).
///
/// [`name`](Self::name), [`dataspace`](Self::dataspace), [`datatype`](Self::datatype),
/// [`raw_data`](Self::raw_data), and [`creation_order`](Self::creation_order) read the metadata
/// captured when the attribute was opened, including for datatypes that have no [`AttrValue`]
/// representation. [`value`](Self::value) decodes the stored element bytes on demand: fixed-size
/// attributes decode in memory without reading the file, and variable-length string attributes with
/// elements read global-heap payloads from the committed layout revision at which the handle was
/// opened.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{AttrValue, Dataspace, Datatype};
/// use hdf5_pure_engine::{File, FileBuilder};
///
/// let mut builder = FileBuilder::new();
/// builder.set_attr("calibration", AttrValue::F64Array(vec![0.1, 0.2, 0.3]));
/// let file = File::from_bytes(builder.finish()?)?;
///
/// let attr = file.root().attr("calibration")?.unwrap();
/// assert_eq!(attr.name(), "calibration");
/// assert_eq!(attr.dataspace(), &Dataspace::simple(vec![3], None)?);
/// assert_eq!(attr.datatype(), &Datatype::f64());
/// assert_eq!(attr.raw_data().len(), 24);
/// assert_eq!(attr.creation_order(), None);
/// assert_eq!(attr.value()?, AttrValue::F64Array(vec![0.1, 0.2, 0.3]));
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
#[derive(Clone)]
pub struct Attribute {
    file: Shared<FileInner>,
    message: AttributeMessage,
    creation_order: Option<u16>,
    committed_revision: u64,
    global_heap_cache: Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
}

impl Attribute {
    fn new(file: Shared<FileInner>, stored: StoredAttribute, committed_revision: u64) -> Self {
        Self::with_global_heap_cache(file, stored, committed_revision, None)
    }

    fn with_global_heap_cache(
        file: Shared<FileInner>,
        stored: StoredAttribute,
        committed_revision: u64,
        global_heap_cache: Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
    ) -> Self {
        Self {
            file,
            message: stored.message,
            creation_order: stored.creation_index,
            committed_revision,
            global_heap_cache,
        }
    }

    /// Returns the attribute's name.
    pub fn name(&self) -> &str {
        &self.message.name
    }

    /// Returns the attribute's stored [`Dataspace`].
    ///
    /// Preserves the on-disk dataspace kind (scalar, simple, or null), exact dimensions of
    /// multi-dimensional simple dataspaces, and optional maximum extents.
    pub fn dataspace(&self) -> &Dataspace {
        &self.message.dataspace
    }

    /// Returns the attribute's stored [`Datatype`].
    ///
    /// Committed datatype references are resolved to the referenced datatype when the attribute is
    /// opened.
    pub fn datatype(&self) -> &Datatype {
        &self.message.datatype
    }

    /// Returns the attribute's stored element bytes in on-disk encoding.
    ///
    /// The slice holds the Data field of the Attribute message, defined in "The Attribute Message"
    /// of the [format specification, version 4.0][spec], matching [`datatype`](Self::datatype) and
    /// [`dataspace`](Self::dataspace) even when the datatype has no [`AttrValue`] representation.
    /// For variable-length datatypes, these bytes are the global-heap descriptors, and
    /// [`value`](Self::value) reads the referenced payloads for variable-length string attributes
    /// with elements.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute
    pub fn raw_data(&self) -> &[u8] {
        &self.message.raw_data
    }

    /// Returns the attribute's creation-order index, if creation order is tracked on the object.
    ///
    /// Returns `None` on version 1 object headers and on objects whose attribute creation order is
    /// [`CreationOrder::Untracked`]. Compact attributes store this index in the version 2
    /// object-header message record, defined in "Version 2 Data Object Header Prefix" of the
    /// [format specification, version 4.0][spec], and dense attributes store it in the
    /// attribute name-index B-tree record. libhdf5 reports this index in `H5A_info_t::corder`
    /// when `corder_valid` is true (`H5Aget_info`).
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
    pub fn creation_order(&self) -> Option<u16> {
        self.creation_order
    }

    /// Decodes the attribute's stored bytes into an [`AttrValue`].
    ///
    /// Non-variable-length attributes and variable-length attributes with zero elements decode
    /// from the attribute's in-memory bytes without reading the file or taking a session lock.
    /// Variable-length string attributes with elements read referenced global-heap payloads from
    /// the open [`File`] at the committed revision recorded when this handle was opened.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if the file was closed with [`File::close`].
    ///
    /// Returns [`Error::StaleHandle`] if the attribute has variable-length string elements and a
    /// [`File::commit`] or a committing [`File::close_weak`] ran after this handle was opened.
    /// Staged edits, [`File::discard_staged_edits`], [`File::sync`], and immediate
    /// [`Dataset::append`] keep earlier variable-length attribute handles valid.
    ///
    /// Returns [`Error::AttributeDatatypeUnsupported`] if the attribute's datatype has no
    /// [`AttrValue`] representation, such as a compound, an opaque type, a fixed-point type wider
    /// than 8 bytes, or a floating-point layout other than 4-byte IEEE 754 binary32 or 8-byte
    /// IEEE 754 binary64.
    ///
    /// Returns [`Error::AttributeDecode`] if decoding a supported datatype fails or reading a
    /// referenced global-heap payload fails. The error identifies the attribute and retains the
    /// original [`FormatError`], also available through [`core::error::Error::source`].
    pub fn value(&self) -> Result<AttrValue, Error> {
        if self.file.is_read_closed() {
            return Err(Error::FileClosed);
        }
        self.file.decode_attribute_value(
            &self.message,
            self.committed_revision,
            self.global_heap_cache.as_deref(),
        )
    }
}

impl fmt::Debug for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Attribute")
            .field("name", &self.message.name)
            .field("datatype", &self.message.datatype)
            .field("dataspace", &self.message.dataspace)
            .finish_non_exhaustive()
    }
}

pub(crate) struct AttributeValueDecoder<'a> {
    file: &'a FileInner,
    committed_revision: u64,
    global_heap_cache: CachedState<CachedGlobalHeapCollection>,
}

impl<'a> AttributeValueDecoder<'a> {
    pub(crate) fn new(file: &'a File) -> Self {
        Self {
            file: &file.inner,
            committed_revision: file.inner.committed_revision(),
            global_heap_cache: CachedState::empty(),
        }
    }

    pub(crate) fn decode(&self, attr: &AttributeMessage) -> Result<AttrValue, Error> {
        if self.file.is_read_closed() {
            return Err(Error::FileClosed);
        }
        self.file.decode_attribute_value(
            attr,
            self.committed_revision,
            Some(&self.global_heap_cache),
        )
    }
}

// ---------------------------------------------------------------------------
// Group handle
// ---------------------------------------------------------------------------

/// A group that exists only as a staged edit, passed to
/// [`Group::create_group_with`]'s closure so a caller can configure group creation properties and
/// stage attributes, nested groups, datasets, committed datatypes, and symbolic links in one
/// call.
///
/// [`Group::create_group`] and [`Group::create_group_with`] both return a live [`Group`] handle
/// onto the staged group that stages the same attributes, nested groups, datasets, committed
/// datatypes, and symbolic links, while a caller configures link policies only on [`StagedGroup`]
/// through [`with_link_phase_change`](Self::with_link_phase_change) and
/// [`with_link_creation_order`](Self::with_link_creation_order). Use the closure when configuring
/// link policies or when the subtree's structure is known at the call, and use the handle when
/// code builds the group through a `&Group`.
///
/// Every method stages; nothing is written until [`File::commit`].
///
/// The closure holding this records into a buffer rather than into the file's
/// writable session, so nothing is locked while it runs. The recorded operations
/// are applied together when it returns, which is why an object staged here is
/// addressable only once the closure has returned.
pub struct StagedGroup<'a> {
    ops: &'a mut Vec<StagedOp>,
    path: ObjectPathBuf,
}

impl StagedGroup<'_> {
    /// Sets this staged group's compact and dense link storage thresholds.
    ///
    /// The default is [`LinkPhaseChange::default`]. On [`File::commit`], the writer stores links
    /// compactly through the policy's maximum and uses dense storage above it, keeping empty
    /// groups in compact storage even under [`LinkPhaseChange::AlwaysDense`]. A later call on
    /// the same uncommitted group replaces the previous threshold policy. libhdf5 configures these
    /// thresholds with `H5Pset_link_phase_change`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_engine::{File, FileBuilder, LinkPhaseChange};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-phase-change.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let policy = LinkPhaseChange::from_constants::<2, 1>();
    /// file.root().create_group_with("records", |group| {
    ///     group.with_link_phase_change(policy);
    ///     for index in 0..3 {
    ///         group.create_dataset(&format!("value_{index}"), |dataset| {
    ///             dataset.with_data(&[index]);
    ///         });
    ///     }
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.group("records")?.link_phase_change()?, policy);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_phase_change")]
    pub fn with_link_phase_change(&mut self, policy: LinkPhaseChange) -> &mut Self {
        self.ops.push(StagedOp::SetGroupLinkPhaseChange {
            path: self.path.clone(),
            policy,
        });
        self
    }

    /// Sets this staged group's link creation-order tracking and indexing policy.
    ///
    /// The default is [`CreationOrder::Untracked`]. When tracking is enabled, [`File::commit`]
    /// assigns zero-based creation-order values in the order links are staged on this group
    /// across [`Self::create_dataset`], [`Self::create_group`], [`Self::create_group_with`],
    /// [`Self::commit_datatype`], [`Self::create_soft_link`], [`Self::create_external_link`], and
    /// subsequent staged edits or
    /// copies into the group. A later call on the same uncommitted group replaces the previous
    /// creation-order policy. libhdf5 configures this property with `H5Pset_link_creation_order`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{IterationOrder, Link};
    /// # use hdf5_pure_engine::{CreationOrder, Error, File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-creation-order.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().create_group_with("ordered", |group| {
    ///     group.with_link_creation_order(CreationOrder::Indexed);
    ///     group.create_dataset("second", |dataset| {
    ///         dataset.with_data(&[2]);
    ///     });
    ///     group.create_dataset("first", |dataset| {
    ///         dataset.with_data(&[1]);
    ///     });
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// let ordered = reopened.group("ordered")?;
    /// assert_eq!(ordered.link_creation_order()?, CreationOrder::Indexed);
    /// let by_creation: Vec<Link> = ordered
    ///     .links_in_order(IterationOrder::CreationOrder)?
    ///     .collect::<Result<_, Error>>()?;
    /// assert_eq!(by_creation[0].name().as_str(), Ok("second"));
    /// assert_eq!(by_creation[1].name().as_str(), Ok("first"));
    /// drop(ordered);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_creation_order")]
    pub fn with_link_creation_order(&mut self, order: CreationOrder) -> &mut Self {
        self.ops.push(StagedOp::SetGroupLinkCreationOrder {
            path: self.path.clone(),
            order,
        });
        self
    }

    /// Stage an attribute on this group, applied with its creation on
    /// [`File::commit`].
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> &mut Self {
        self.ops.push(StagedOp::SetGroupAttr {
            path: self.path.clone(),
            name: name.to_owned(),
            value,
        });
        self
    }

    /// Stages an attribute on this group using the committed datatype at `path`, applied with its
    /// creation on [`File::commit`].
    ///
    /// `path` is resolved from the file root on [`File::commit`], with an optional leading `/`,
    /// against committed datatypes already in the file or staged in the same commit. The datatype
    /// implied by `value` must match the committed datatype at `path`.
    ///
    /// If any component of `path` contains a NUL byte, the enclosing
    /// [`Group::create_group_with`] call returns [`FormatError::InvalidLinkName`] and rolls back
    /// everything staged in the closure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{AttrValue, Datatype};
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-attr-committed.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().create_group_with("records", |group| {
    ///     group.commit_datatype("sample_t", Datatype::i32());
    ///     group.set_attr_committed("version", AttrValue::I32(1), "records/sample_t");
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(
    ///     reopened.group("records")?.attr("version")?.unwrap().value()?,
    ///     AttrValue::I32(1)
    /// );
    /// assert_eq!(reopened.root().named_datatype_references("records/sample_t")?, 2);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) -> &mut Self {
        let target = match ObjectPathBuf::parse(path) {
            Ok(target) => target,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error.into()));
                return self;
            }
        };
        self.ops.push(StagedOp::SetGroupAttrCommitted {
            path: self.path.clone(),
            name: name.to_owned(),
            value,
            target,
        });
        self
    }

    /// Stages a committed (`H5Tcommit`) datatype in this group at `path`.
    ///
    /// `path` follows the rules of [`create_group`](Self::create_group). If `path` has no link
    /// name, contains a NUL byte, collides with an existing link or staged creation, or cannot
    /// encode `datatype` or its link message, the enclosing [`Group::create_group_with`] call
    /// returns [`Error::EditUnsupported`] or [`Error::Format`] and rolls back everything staged
    /// in the closure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::Datatype;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-commit-datatype.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().create_group_with("types", |group| {
    ///     group.commit_datatype("sample_t", Datatype::i32());
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.root().named_datatype("types/sample_t")?, Datatype::i32());
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn commit_datatype(&mut self, path: &str, datatype: Datatype) -> &mut Self {
        let child = match self.child_path(path) {
            Ok(child) => child,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error));
                return self;
            }
        };
        self.ops.push(StagedOp::CommitDatatype {
            path: child,
            datatype,
        });
        self
    }

    /// Stages an empty subgroup of this group.
    ///
    /// `path` may have several components, which stages a group under this one, or begin with
    /// `/`, which stages it from the root group, both on the terms
    /// [`Group::create_group`] sets out. If `path` has no link name, such as `""`, `"."`, or
    /// `"/"`, or if any component contains a NUL byte, the enclosing [`Group::create_group_with`]
    /// call returns [`Error::EditUnsupported`] or [`FormatError::InvalidLinkName`] and rolls back
    /// everything staged in the closure.
    ///
    /// To configure it in the same commit, use
    /// [`create_group_with`](Self::create_group_with). To get a [`Group`] handle
    /// onto it, look it up by name once this closure has returned, or stage it
    /// through [`Group::create_group`] instead, which hands one back.
    pub fn create_group(&mut self, path: &str) -> &mut Self {
        self.create_group_with(path, |_| {})
    }

    /// Stages a subgroup of this group, configured through `build`.
    ///
    /// `path` follows the rules of [`create_group`](Self::create_group). If `path` has no link
    /// name or any component contains a NUL byte, `build` is not called, and the enclosing
    /// [`Group::create_group_with`] call returns [`Error::EditUnsupported`] or
    /// [`FormatError::InvalidLinkName`] and rolls back everything staged in the closure.
    pub fn create_group_with(
        &mut self,
        path: &str,
        build: impl FnOnce(&mut StagedGroup<'_>),
    ) -> &mut Self {
        let child = match self.child_path(path) {
            Ok(child) => child,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error));
                return self;
            }
        };
        self.ops.push(StagedOp::CreateGroup(child.clone()));
        let mut staged = StagedGroup {
            ops: &mut *self.ops,
            path: child,
        };
        build(&mut staged);
        self
    }

    /// Stages a dataset in this group, configured through `build`.
    ///
    /// `path` follows the rules of [`create_group`](Self::create_group). If `path` has no link
    /// name or any component contains a NUL byte, `build` is not called, and the enclosing
    /// [`Group::create_group_with`] call returns [`Error::EditUnsupported`] or
    /// [`FormatError::InvalidLinkName`] and rolls back everything staged in the closure.
    pub fn create_dataset(
        &mut self,
        path: &str,
        build: impl FnOnce(&mut DatasetBuilder),
    ) -> &mut Self {
        let child = match self.child_path(path) {
            Ok(child) => child,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error));
                return self;
            }
        };
        let mut builder = DatasetBuilder::new(path);
        build(&mut builder);
        self.ops.push(StagedOp::CreateDataset {
            path: child,
            builder: Box::new(builder),
        });
        self
    }

    /// Stages a soft link to `target` in this group at `path`.
    ///
    /// The editor stores `target` without resolving it, so dangling soft links are permitted.
    /// `path` follows the rules of [`create_group`](Self::create_group). If `path` has no link
    /// name, contains a NUL byte, or collides with an existing link or staged creation, the
    /// enclosing [`Group::create_group_with`] call returns [`Error::EditUnsupported`] or
    /// [`FormatError::InvalidLinkName`] and rolls back everything staged in the closure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::SoftLink;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-soft-link.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let target = SoftLink::new("/values")?;
    /// file.root().create_group_with("links", |group| {
    ///     group.create_soft_link("alias", target);
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.dataset("links/alias")?.read::<i32>()?, [1, 2, 3]);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_soft_link(&mut self, path: &str, target: SoftLink) -> &mut Self {
        let child = match self.child_path(path) {
            Ok(child) => child,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error));
                return self;
            }
        };
        self.ops.push(StagedOp::CreateSoftLink {
            path: child,
            target,
        });
        self
    }

    /// Stages an external link to `target` in this group at `path`.
    ///
    /// The editor stores `target` without opening the external file. `path` follows the rules of
    /// [`create_group`](Self::create_group). If `path` has no link name, contains a NUL byte, or
    /// collides with an existing link or staged creation, the enclosing
    /// [`Group::create_group_with`] call returns [`Error::EditUnsupported`] or
    /// [`FormatError::InvalidLinkName`] and rolls back everything staged in the closure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{ExternalLink, LinkTarget};
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("staged-external-link.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let target = ExternalLink::new("other.h5", "/values")?;
    /// file.root().create_group_with("links", |group| {
    ///     group.create_external_link("external", target.clone());
    /// })?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// let link = reopened.group("links")?.link("external")?.expect("link exists");
    /// assert_eq!(link.target(), &LinkTarget::External(target));
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_external_link(&mut self, path: &str, target: ExternalLink) -> &mut Self {
        let child = match self.child_path(path) {
            Ok(child) => child,
            Err(error) => {
                self.ops.push(StagedOp::InvalidPath(error));
                return self;
            }
        };
        self.ops.push(StagedOp::CreateExternalLink {
            path: child,
            target,
        });
        self
    }

    fn child_path(&self, path: &str) -> Result<ObjectPathBuf, Error> {
        let relative = ObjectPath::parse(path)?;
        if relative.components().is_empty() {
            return Err(Error::EditUnsupported(NO_LINK_TO_WRITE));
        }
        Ok(self.path.join_path(&relative))
    }
}

impl fmt::Debug for StagedGroup<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedGroup")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// One edit recorded by a [`StagedGroup`] closure, replayed onto the writable
/// session after the closure returns.
///
/// The indirection is what keeps user code off the session lock: the closure
/// touches only this buffer, so calling back into the same [`File`] from inside
/// it is at worst wrongly ordered rather than a deadlock (issue #200).
enum StagedOp {
    CommitDatatype {
        path: ObjectPathBuf,
        datatype: Datatype,
    },
    CreateDataset {
        path: ObjectPathBuf,
        /// Boxed because a `DatasetBuilder` dwarfs the other variants, and a
        /// closure staging many groups would otherwise pay its size per entry.
        builder: Box<DatasetBuilder>,
    },
    CreateExternalLink {
        path: ObjectPathBuf,
        target: ExternalLink,
    },
    CreateGroup(ObjectPathBuf),
    CreateSoftLink {
        path: ObjectPathBuf,
        target: SoftLink,
    },
    InvalidPath(Error),
    SetGroupAttr {
        path: ObjectPathBuf,
        name: String,
        value: AttrValue,
    },
    SetGroupAttrCommitted {
        path: ObjectPathBuf,
        name: String,
        value: AttrValue,
        target: ObjectPathBuf,
    },
    SetGroupLinkCreationOrder {
        path: ObjectPathBuf,
        order: CreationOrder,
    },
    SetGroupLinkPhaseChange {
        path: ObjectPathBuf,
        policy: LinkPhaseChange,
    },
}

impl StagedOp {
    /// Record this edit on the session. Applied in the order the closure made
    /// the calls, so a group is always staged before its own attributes and
    /// children.
    fn apply(self, session: &mut WriteEngine) -> Result<(), Error> {
        match self {
            Self::CommitDatatype { path, datatype } => session.commit_datatype(&path, datatype),
            Self::CreateDataset { path, builder } => {
                session.stage_created_dataset(&path, *builder)?;
                Ok(())
            }
            Self::CreateExternalLink { path, target } => {
                session.create_external_link(&path, target)
            }
            Self::CreateGroup(path) => {
                session.create_group(&path)?;
                Ok(())
            }
            Self::CreateSoftLink { path, target } => session.create_soft_link(&path, target),
            Self::InvalidPath(error) => Err(error),
            Self::SetGroupAttr { path, name, value } => session.set_group_attr(&path, &name, value),
            Self::SetGroupAttrCommitted {
                path,
                name,
                value,
                target,
            } => session.set_group_attr_committed(&path, &name, value, target),
            Self::SetGroupLinkCreationOrder { path, order } => {
                session.create_group_with_properties(&path, None, Some(order))?;
                Ok(())
            }
            Self::SetGroupLinkPhaseChange { path, policy } => {
                session.create_group_with_properties(&path, Some(policy), None)?;
                Ok(())
            }
        }
    }
}

/// An owned handle to an HDF5 group.
///
/// The handle names the group by its root-relative path and remembers where that
/// path resolved to. A [`File::commit`] rewrites and relocates object headers,
/// so the memo is worked out again on the first use after any edit and the
/// handle goes on answering for the same group — see [`File::commit`] for the
/// two cases that report instead. Cloning gives a second handle to the same
/// group.
///
/// # Listings
///
/// [`datasets`](Self::datasets), [`groups`](Self::groups),
/// [`named_datatypes`](Self::named_datatypes), [`iter_datasets`](Self::iter_datasets), and
/// [`iter_groups`](Self::iter_groups) each read the group and its children from one version of the
/// file. An edit on another thread waits until the call returns.
///
/// A reader opened with `File::open_swmr` is the exception: it reads each child header separately,
/// and the writer can append between two of those reads.
pub struct Group {
    file: Shared<FileInner>,
    /// Where this group's object header sits, as of the file revision it was
    /// resolved at. Re-resolved on first use after an edit could have moved it;
    /// see [`Group::header_address`]. A group carries no parsed header of its
    /// own — it re-reads one per call — so the address is the whole memo, and the
    /// content revision the [`Resolution`] carries beside it names no header this
    /// handle read and is never read back.
    ///
    /// `None` for a group this session has *staged* and not yet committed: there
    /// is no header to name one. Such a handle resolves its path on every use,
    /// and installs a memo the first time a commit gives it something to point
    /// at.
    state: CachedState<Resolution>,
    /// Root-relative path of this group (the root group's own path has no
    /// components), used to address the group and its children for write
    /// operations on a read-write file, and to find it again after an edit moved
    /// it. `None` for a group reached by object reference
    /// ([`Dataset::dereference`]), which has no resolvable path.
    path: Option<ObjectPathBuf>,
    /// The creation this handle was made onto, and `None` for a handle opened onto a group in the
    /// file.
    creation: Option<CreationId>,
}

impl Clone for Group {
    /// Clones share nothing but the open file: the clone is a second handle to
    /// the same group, resolved as of the same revision.
    fn clone(&self) -> Self {
        Self {
            file: Shared::clone(&self.file),
            state: self.state.clone(),
            path: self.path.clone(),
            creation: self.creation,
        }
    }
}

impl fmt::Debug for Group {
    /// Reports the handle as it stands, without re-resolving: a `Debug` that
    /// read the file could fail, and one that failed would have nothing to
    /// print. `staged` is true for a group this session has created and not yet
    /// committed, which has no address to report.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let staged = self.creation.is_some() && !self.state.is_some();
        f.debug_struct("Group")
            .field("path", &self.path)
            .field("staged", &staged)
            .finish_non_exhaustive()
    }
}

impl Group {
    /// Build a handle for a group whose header was found at `at`.
    fn new(file: Shared<FileInner>, at: Resolution, path: Option<ObjectPathBuf>) -> Self {
        Self {
            file,
            state: CachedState::new(at.address_revision, at),
            path,
            creation: None,
        }
    }

    /// Build a handle for a group this session has staged and not yet
    /// committed, which has no header to memoize.
    ///
    /// It addresses the group by name from the moment it is staged: further
    /// creations, deletions and attribute edits under it are staged through it
    /// like any other handle. Anything that has to *read* the group reports
    /// [`Error::NotCommitted`] until [`File::commit`], after which the first use
    /// resolves the path and the handle behaves as if it had been opened by
    /// name.
    ///
    /// The caller reads `creation` while it holds the session lock to find, list, or stage the
    /// group. If a commit publishes the staged set between that lock and this call, the handle
    /// reads the file.
    fn pending(file: Shared<FileInner>, path: ObjectPathBuf, creation: CreationId) -> Self {
        Self {
            creation: Some(creation),
            file,
            state: CachedState::empty(),
            path: Some(path),
        }
    }

    /// This group's object-header address (base-adjusted, file-absolute), worked
    /// out again from its path if an edit could have moved it since the memo was
    /// taken. Also what resolves an object reference that points at this group.
    ///
    /// Returns [`Error::StaleHandle`] for a handle
    /// that has no path to re-resolve — one an object reference produced — once
    /// a commit has run under it, and the resolution's own error (a
    /// `PathNotFound`, say, for a group a commit deleted) when the path no
    /// longer names anything. A group this session has staged and not committed
    /// has no header at all, and that is [`Error::NotCommitted`]. A commit that
    /// replaces this group with a dataset of the same name (issue #305) leaves
    /// the path naming something that is not a group, and that is
    /// [`Error::NotAGroup`].
    pub(crate) fn header_address(&self) -> Result<u64, Error> {
        match self.current_address(self.file.address_revision()) {
            Some(address) => Ok(address),
            None => self
                .file
                .try_with_read_section(|section| Ok(self.resolve_in(section)?.0)),
        }
    }

    /// Returns the effective link storage thresholds from the group's stored metadata.
    ///
    /// Uses default thresholds of eight compact links and six dense links when Group Info is
    /// absent, including for legacy groups. Reads the policy independently of the current storage
    /// form.
    /// libhdf5 reports these thresholds through `H5Pget_link_phase_change`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged group before [`File::commit`],
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference, or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    /// Returns [`Error::Format`] for malformed Group Info or object header metadata, or a source
    /// read failure. Path resolution errors are propagated.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder, LinkPhaseChange};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("records", |_| {});
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.root().link_phase_change()?, LinkPhaseChange::default());
    /// assert_eq!(file.group("records")?.link_phase_change()?, LinkPhaseChange::default());
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn link_phase_change(&self) -> Result<LinkPhaseChange, Error> {
        self.with_header(|section, header| {
            if !header.is_group() {
                return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
            }
            section.messages(header).link_phase_change()
        })
    }

    /// Returns the link creation-order policy from the group's stored metadata.
    ///
    /// Returns [`CreationOrder::Untracked`] for a version 1 symbol-table group or when the Link
    /// Info message is absent.
    /// libhdf5 reports these flags through `H5Pget_link_creation_order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged group before [`File::commit`],
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] with [`FormatError::DuplicateLinkInfo`] for repeated Link Info
    /// messages, [`FormatError::LinkCreationOrderIndexedWithoutTracking`] or
    /// [`FormatError::InvalidLinkCreationOrderCounter`] for inconsistent Link Info flags or
    /// counters, or another [`FormatError`] variant for malformed metadata or a source read
    /// failure. Path resolution errors are propagated.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{CreationOrder, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("ordered", |group| {
    ///     group.with_link_creation_order(CreationOrder::Tracked);
    /// });
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.root().link_creation_order()?, CreationOrder::Untracked);
    /// assert_eq!(file.group("ordered")?.link_creation_order()?, CreationOrder::Tracked);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn link_creation_order(&self) -> Result<CreationOrder, Error> {
        self.with_header(|section, header| {
            if !header.is_group() {
                return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
            }
            section.messages(header).link_creation_order()
        })
    }

    /// Returns the attribute creation-order policy from the group's stored metadata.
    ///
    /// Returns [`CreationOrder::Untracked`] for a version 1 object header, and reads the policy
    /// from the version 2 object header prefix flags and any Attribute Info message otherwise.
    /// libhdf5 reports these flags through `H5Pget_attr_creation_order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged group before [`File::commit`],
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] with [`FormatError::DuplicateAttributeInfo`] for repeated
    /// Attribute Info messages, [`FormatError::AttributeCreationOrderIndexedWithoutTracking`] or
    /// [`FormatError::AttributeCreationOrderMetadataMismatch`] for inconsistent object-header and
    /// Attribute Info flags, or another [`FormatError`] variant for malformed metadata or a source
    /// read failure. Path resolution errors are propagated.
    pub fn attribute_creation_order(&self) -> Result<CreationOrder, Error> {
        self.with_header(|section, header| {
            if !header.is_group() {
                return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
            }
            section.messages(header).attribute_creation_order()
        })
    }

    /// Returns the timestamps stored on this group's object header, or [`None`] if absent.
    ///
    /// Returns [`ObjectTimestamps::V2`] when a version 2 object header stores timestamps in its
    /// prefix, including when all four fields are zero, and [`ObjectTimestamps::Legacy`] when an
    /// Object Modification Time message (`0x0012` or `0x000E`, inline or shared) is present.
    /// `H5Oget_info` reports zero fields both when timestamps are omitted and when stored as zero
    /// (`H5O_get_info` in `H5Oint.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged group before [`File::commit`],
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] with [`FormatError::ConflictingObjectTimestamps`] if the header
    /// stores both version 2 prefix timestamps and an Object Modification Time message,
    /// [`FormatError::DuplicateObjectModificationTime`] if the header stores more than one
    /// Object Modification Time message, or another [`FormatError`] variant for malformed
    /// metadata or a source read failure. Path resolution errors are propagated.
    pub fn timestamps(&self) -> Result<Option<ObjectTimestamps>, Error> {
        self.with_header(|section, header| {
            if !header.is_group() {
                return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
            }
            section.messages(header).timestamps()
        })
    }

    /// Returns the direct link `name` in this group, or [`None`] if absent.
    ///
    /// Accepts a single link-name component, without `'/'`, and inspects the group's link metadata
    /// without opening the target object. Soft, external, and user-defined links, as well as hard
    /// links whose target address cannot be opened, are returned as [`Link`] values. Staged
    /// groups, datasets, and committed datatypes visible in the same editing session are returned
    /// as hard links, and staged soft and external links with their staged
    /// [`LinkTarget`](hdf5_pure_core::LinkTarget), when no stored link exists or when the staged
    /// creation replaces a deleted link.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if `name` is empty, equals
    /// `"."`, or contains `'/'` or a NUL byte (`'\0'`).
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] if resolving the group or reading or parsing its header, B-tree,
    /// symbol table, fractal heap, or link message fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::LinkTarget;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("data").with_data(&[1_i32, 2, 3]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let root = file.root();
    ///
    /// let link = root.link("data")?.expect("data link exists");
    /// assert_eq!(link.name().as_str(), Ok("data"));
    /// assert_eq!(link.target(), &LinkTarget::Hard);
    /// assert_eq!(root.link("missing")?, None);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn link(&self, name: &str) -> Result<Option<Link>, Error> {
        let leaf = PathComponent::new(name)
            .ok_or_else(|| FormatError::InvalidLinkName(String::from(name)))?;
        self.file.try_with_read_section(|section| {
            self.require_creation_in(section)?;
            let stored_group = match self.header_with_address_in(section) {
                Ok((address, header)) => {
                    if !header.is_group() {
                        return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
                    }
                    Some((address, header))
                }
                Err(Error::NotCommitted(_)) => None,
                Err(error) => return Err(error),
            };
            if section.has_staged_creations() {
                match (&self.path, &stored_group) {
                    (Some(parent), _) => {
                        if let Some(child) = child_path_of(Some(parent), leaf)
                            && let Some(staged) = section.staged_object(&child)
                        {
                            if !staged.replaces_link
                                && let Some((_, header)) = &stored_group
                                && let Some(stored) =
                                    section.find_group_link(header, leaf.as_str().as_bytes())?
                            {
                                return Ok(Some(stored));
                            }
                            return Ok(Some(links::staged_link(
                                LinkName::new(leaf.as_str())?,
                                staged.target.to_link_target(),
                            )));
                        }
                    }
                    (None, Some((address, header))) => {
                        let staged = section.staged_children_at(*address);
                        if let Some(child) = staged.iter().find(|c| c.name == leaf.as_str()) {
                            if !child.replaces_link
                                && let Some(stored) =
                                    section.find_group_link(header, leaf.as_str().as_bytes())?
                            {
                                return Ok(Some(stored));
                            }
                            return Ok(Some(links::staged_link(
                                LinkName::new(leaf.as_str())?,
                                child.target.to_link_target(),
                            )));
                        }
                    }
                    (None, None) => {}
                }
            }
            let Some((_, header)) = &stored_group else {
                return Ok(None);
            };
            Ok(section.find_group_link(header, leaf.as_str().as_bytes())?)
        })
    }

    /// Returns a lazy iterator over the direct links in this group in native storage order.
    ///
    /// Equivalent to calling [`links_in_order(IterationOrder::Native)`](Self::links_in_order).
    /// Inspects link entries without opening target objects, and reflects staged creations visible
    /// in the current editing session.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] if resolving the group or reading its link storage metadata
    /// fails. Individual iterator steps may also return [`Error::IteratorInvalidated`],
    /// [`Error::FileClosed`], or [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Link;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("alpha").with_data(&[1_i32]);
    /// builder.create_group_with("beta", |_| {});
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let mut links: Vec<Link> = file.root().links()?.collect::<Result<_, Error>>()?;
    /// links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
    /// assert_eq!(links.len(), 2);
    /// assert_eq!(links[0].name().as_str(), Ok("alpha"));
    /// assert_eq!(links[1].name().as_str(), Ok("beta"));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn links(&self) -> Result<Links, Error> {
        self.links_in_order(IterationOrder::Native)
    }

    /// Returns a lazy iterator over the direct links in this group in the requested `order`.
    ///
    /// Inspects link metadata without opening target objects, and reflects staged creations
    /// visible in the current editing session.
    /// [`IterationOrder::Native`] follows the group's on-disk
    /// storage order, [`IterationOrder::Name`] orders links
    /// lexicographically by raw name bytes, and
    /// [`IterationOrder::CreationOrder`] orders stored links
    /// by their creation-order index with staged creations yielded afterward.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationOrderNotTracked`] if `order` is
    /// [`IterationOrder::CreationOrder`] and the group is a
    /// version 1 symbol-table group or does not track link creation order.
    ///
    /// Returns [`Error::NotCommitted`] if `order` is
    /// [`IterationOrder::CreationOrder`] on a staged group
    /// before [`File::commit`].
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] if resolving the group or reading or validating its Link Info,
    /// B-tree, or link metadata fails (including [`FormatError::MissingLinkCreationOrder`] when
    /// creation-order iteration encounters a link without a creation-order field). Individual
    /// iterator steps may also return [`Error::IteratorInvalidated`], [`Error::FileClosed`], or
    /// [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{IterationOrder, Link};
    /// use hdf5_pure_engine::{CreationOrder, Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("ordered", |group| {
    ///     group.with_link_creation_order(CreationOrder::Tracked);
    ///     group.create_dataset("second").with_data(&[2_i32]);
    ///     group.create_dataset("first").with_data(&[1_i32]);
    /// });
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let ordered = file.group("ordered")?;
    ///
    /// let by_creation: Vec<Link> = ordered
    ///     .links_in_order(IterationOrder::CreationOrder)?
    ///     .collect::<Result<_, Error>>()?;
    /// assert_eq!(by_creation[0].name().as_str(), Ok("second"));
    /// assert_eq!(by_creation[1].name().as_str(), Ok("first"));
    ///
    /// let by_name: Vec<Link> = ordered
    ///     .links_in_order(IterationOrder::Name)?
    ///     .collect::<Result<_, Error>>()?;
    /// assert_eq!(by_name[0].name().as_str(), Ok("first"));
    /// assert_eq!(by_name[1].name().as_str(), Ok("second"));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn links_in_order(&self, order: IterationOrder) -> Result<Links, Error> {
        Links::open(self, order)
    }

    /// List the names of datasets in this group.
    ///
    /// Lists hard-linked datasets and skips soft, external, and user-defined links.
    ///
    /// To read from the datasets themselves, prefer
    /// [`iter_datasets`](Self::iter_datasets): it hands back opened handles for
    /// the cost of this call, where opening each name separately re-walks the
    /// group once per member.
    ///
    /// A dataset this session has staged and not yet committed is listed too,
    /// once — a name that is both on disk and staged is the replacement of issue
    /// #305, and the staged object is what that name already resolves to.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if this group's links or a member's object header cannot be
    /// parsed.
    pub fn datasets(&self) -> Result<Vec<String>, Error> {
        self.member_names(Some(StagedKind::Dataset), |header| {
            header.has_message(MessageType::DATA_LAYOUT)
        })
    }

    /// Opens every dataset in this group, each paired with its name.
    ///
    /// Yields hard-linked datasets and skips soft, external, and user-defined links.
    ///
    /// This is the walk to reach for when the members themselves are what you
    /// want — their attributes, shapes or data — rather than a list of names.
    /// [`datasets`](Self::datasets) already parses every child's object header to
    /// tell a dataset from a group, and then keeps only the name, so following it
    /// with a [`dataset`](Self::dataset) call per entry re-walks the group's link
    /// structure and re-parses that same header. This keeps what it read, and
    /// costs one enumeration of the group rather than one per member.
    ///
    /// **This walk is for taking every member, or nearly every one.** Telling a
    /// dataset from a group means parsing its header, so the whole group is
    /// enumerated and every child's header parsed before the iterator is
    /// returned — breaking out early saves nothing, and reaching one known member
    /// this way costs far more than [`dataset`](Self::dataset) does. Only the
    /// handle construction is deferred to each step, and that is not where the
    /// cost is.
    ///
    /// The headers of the members are held for the length of the walk, since each
    /// one is what its handle is built from. That is bounded by the group being
    /// walked rather than by the file, but it is proportional to the group: a
    /// header carries a compact dataset's data and its compact attributes inline,
    /// so a large group of such datasets is a large allocation.
    ///
    /// Each dataset gets the file-wide chunk-cache default; to override the cache
    /// for one, open it by name with
    /// [`dataset_with_options`](Self::dataset_with_options).
    ///
    /// Members arrive in the order the group's link structure yields them — the
    /// same order [`datasets`](Self::datasets) reports, which is not necessarily
    /// sorted, with this session's staged datasets after them.
    ///
    /// The members and their names are fixed when the iterator is built, and each handle follows
    /// later edits as [`File::commit`] sets out. On a group reached by object reference, stored
    /// members have no path, so their handles return [`Error::StaleHandle`] after an edit is
    /// staged or committed. Handles for staged members have their staged paths and follow later
    /// commits.
    ///
    /// ```no_run
    /// # use hdf5_pure_engine::File;
    /// # fn main() -> Result<(), hdf5_pure_engine::Error> {
    /// let file = File::open("runs.h5")?;
    /// for (name, dataset) in file.root().iter_datasets()? {
    ///     println!("{name}: {:?}", dataset.shape());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] if this handle was reached by object reference and invalidated, or
    /// [`Error::Format`] if this group's links or a member's object header cannot be parsed.
    pub fn iter_datasets(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = (String, Dataset)> + use<>, Error> {
        let members = self.members(Some(StagedKind::Dataset), |at, header| {
            header
                .has_message(MessageType::DATA_LAYOUT)
                .then_some((at, header))
        })?;
        let file = Shared::clone(&self.file);
        let parent = self.path.clone();
        let chunk_cache = DatasetAccessProperties::new()
            .resolved_chunk_cache(self.file.access_properties.chunk_cache);
        Ok(members.into_iter().map(move |(name, member)| {
            let dataset = match member {
                Member::Stored((at, header)) => {
                    let path = PathComponent::new(&name)
                        .and_then(|leaf| child_path_of(parent.as_ref(), leaf));
                    Dataset::new(Shared::clone(&file), at, header, chunk_cache, path)
                }
                Member::Staged(staged) => Dataset::pending(
                    Shared::clone(&file),
                    chunk_cache,
                    staged.path,
                    staged.creation,
                ),
            };
            (name, dataset)
        }))
    }

    /// Returns the names of committed (`H5Tcommit`) datatype children in this group.
    ///
    /// A committed datatype has an object header with a datatype and neither data nor links. It is
    /// the third kind of object HDF5 links into a group, and it appears in neither
    /// [`datasets`](Self::datasets) nor [`groups`](Self::groups). Read the type itself with
    /// [`named_datatype`](Self::named_datatype).
    ///
    /// Lists hard-linked committed datatypes and skips soft, external, and user-defined links.
    /// Includes committed datatypes staged in this editing session, and omits stored committed
    /// datatypes replaced by staged edits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] if this handle was reached by object reference and invalidated, or
    /// [`Error::Format`] if this group's links or a member's object header cannot be parsed.
    pub fn named_datatypes(&self) -> Result<Vec<String>, Error> {
        self.collect_members(
            |staged, entries| {
                staged
                    .into_iter()
                    .filter_map(|child| {
                        (matches!(child.target, StagedTarget::CommittedDatatype(_))
                            && (child.replaces_link
                                || !entries.iter().any(|e| e.name == child.name)))
                        .then_some(child.name)
                    })
                    .collect()
            },
            |name, _, header| header.is_named_datatype().then_some(name),
            |name| name,
        )
    }

    /// Returns the datatype the committed (`H5Tcommit`) object `path` names holds.
    ///
    /// `path` resolves as it does for [`dataset`](Self::dataset), and its last component is a name
    /// [`named_datatypes`](Self::named_datatypes) reports for the group that holds it. Returns the
    /// staged [`Datatype`] directly for a committed datatype staged in this editing session before
    /// [`File::commit`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte,
    /// [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link, [`Error::NotAGroup`] if an object along the way is not a group,
    /// [`Error::NotCommitted`] if `path` identifies or traverses a staged symbolic link before
    /// [`File::commit`], and [`Error::NotANamedDatatype`] if `path` identifies a staged group or
    /// dataset or a stored object of another kind, as `H5Topen` rejects one.
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded, also for
    /// an absolute `path`.
    pub fn named_datatype(&self, path: &str) -> Result<Datatype, Error> {
        self.with_named_datatype(
            path,
            |datatype, _| Ok(datatype),
            |section, header| Ok(section.messages(header).datatype()?.into_datatype()),
        )
    }

    /// Returns how many things reference the committed (`H5Tcommit`) datatype `path` names:
    /// its hard links, plus every dataset and attribute that names it.
    ///
    /// This is HDF5's own object reference count (`H5Oget_info`'s `rc`), and what
    /// says whether unlinking the name would destroy the type or merely stop it
    /// being reachable through the link. A version 1 object header keeps the count
    /// in its prefix, a version 2 header in an Object Reference Count message,
    /// and a version 2 header without that message has exactly one reference,
    /// which is what the format means by omitting it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if `path` identifies a staged committed datatype or
    /// identifies or traverses a staged symbolic link before [`File::commit`]. Returns
    /// [`FormatError::InvalidLinkName`], [`FormatError::PathNotFound`], [`Error::NotAGroup`],
    /// [`Error::NotANamedDatatype`], and [`Error::CreationDiscarded`] on the terms
    /// [`named_datatype`](Self::named_datatype) sets out, and [`FormatError::UnexpectedEof`] for
    /// an Object Reference Count message too short to hold its count.
    pub fn named_datatype_references(&self, path: &str) -> Result<u32, Error> {
        self.with_named_datatype(
            path,
            |_, staged_path| Err(Error::NotCommitted(staged_path.to_string())),
            |section, header| section.messages(header).reference_count(),
        )
    }

    /// Returns the timestamps stored on the committed (`H5Tcommit`) datatype `path` names, or
    /// [`None`] if absent.
    ///
    /// Resolves `path` as [`named_datatype`](Self::named_datatype) does. Returns
    /// [`ObjectTimestamps::V2`] when a version 2 object header stores timestamps in its prefix,
    /// including when all four fields are zero, and [`ObjectTimestamps::Legacy`] when an Object
    /// Modification Time message (`0x0012` or `0x000E`, inline or shared) is present.
    /// `H5Oget_info` reports zero fields both when timestamps are omitted and when stored as zero
    /// (`H5O_get_info` in `H5Oint.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this group is staged before [`File::commit`], or if
    /// `path` identifies a staged committed datatype or identifies or traverses a staged symbolic
    /// link before [`File::commit`]. Returns [`Error::CreationDiscarded`] if this handle's staged
    /// creation was discarded (even for an absolute `path`), [`Error::StaleHandle`] for an
    /// invalidated handle reached by reference, [`Error::FileClosed`] if the file was closed with
    /// [`File::close`], [`Error::NotAGroup`] if this handle or an intermediate component of `path`
    /// is not a group, or [`Error::NotANamedDatatype`] if `path` identifies a staged group or
    /// dataset or a stored object of another kind.
    ///
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of `path`
    /// contains a NUL byte, [`FormatError::PathNotFound`] if a component of `path` is missing or
    /// identifies a user-defined link, [`FormatError::ConflictingObjectTimestamps`] if the header
    /// stores both version 2 prefix timestamps and an Object Modification Time message,
    /// [`FormatError::DuplicateObjectModificationTime`] if the header stores more than one
    /// Object Modification Time message, or another [`FormatError`] variant for malformed
    /// metadata or a source read failure.
    pub fn named_datatype_timestamps(&self, path: &str) -> Result<Option<ObjectTimestamps>, Error> {
        self.with_named_datatype(
            path,
            |_, staged_path| Err(Error::NotCommitted(staged_path.to_string())),
            |section, header| section.messages(header).timestamps(),
        )
    }

    /// Calls `read` with the object header of the committed datatype `path` identifies.
    ///
    /// The one place the by-name datatype lookups classify what they reached, so
    /// that an object this rejects cannot be one
    /// [`named_datatypes`](Self::named_datatypes) would list. Reached the way
    /// [`group`](Self::group) and [`dataset`](Self::dataset) reach theirs, which
    /// looks each component up by name.
    fn with_named_datatype<R>(
        &self,
        path: &str,
        mut on_staged: impl FnMut(Datatype, ObjectPathBuf) -> Result<R, Error>,
        mut read: impl FnMut(&ReadSection<'_>, &ObjectHeader) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let relative = ObjectPath::parse(path)?;
        let child = self.child_path(&relative);
        self.file.try_with_read_section(|section| {
            self.require_creation_in(section)?;
            match section
                .find_object(child.as_ref(), || self.resolve_path_in(section, &relative))?
            {
                FoundObject::StagedCommittedDatatype { datatype, path } => {
                    on_staged(datatype, path)
                }
                FoundObject::StagedSymbolicLink { path } => {
                    Err(Error::NotCommitted(path.to_string()))
                }
                FoundObject::Stored { header, .. } if header.is_named_datatype() => {
                    read(section, &header)
                }
                FoundObject::Staged { .. } | FoundObject::Stored { .. } => {
                    Err(Error::NotANamedDatatype(self.root_relative(&relative)))
                }
            }
        })
    }

    /// List the names of subgroups in this group.
    ///
    /// Lists hard-linked subgroups and skips soft, external, and user-defined links.
    ///
    /// To descend into the subgroups themselves, prefer
    /// [`iter_groups`](Self::iter_groups), which hands back opened handles for
    /// the cost of this call.
    ///
    /// A group this session has staged and not yet committed is listed too, on
    /// the terms [`datasets`](Self::datasets) sets out.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if this group's links or a member's object header cannot be
    /// parsed.
    pub fn groups(&self) -> Result<Vec<String>, Error> {
        self.member_names(Some(StagedKind::Group), ObjectHeader::is_group)
    }

    /// Opens every subgroup of this group, each paired with its name.
    ///
    /// Yields hard-linked subgroups and skips soft, external, and user-defined links.
    ///
    /// The counterpart to [`iter_datasets`](Self::iter_datasets), and the way to
    /// recurse without paying a [`group`](Self::group) lookup per child: that
    /// lookup re-walks this group's link structure, which a walk of the whole
    /// tree would otherwise repeat once per subgroup.
    ///
    /// As with [`iter_datasets`](Self::iter_datasets), the whole group is
    /// enumerated and classified before the iterator is returned, so this is the
    /// walk for taking every subgroup rather than for reaching one — breaking out
    /// early saves nothing. A [`Group`] handle carries no parsed header, so
    /// unlike `iter_datasets` this holds none of them.
    ///
    /// Members arrive in the order the group's link structure yields them — the
    /// same order [`groups`](Self::groups) reports, which is not necessarily
    /// sorted, with this session's staged groups after them. The members are fixed and the handles
    /// follow edits on the terms [`iter_datasets`](Self::iter_datasets) sets out.
    ///
    /// ```no_run
    /// # use hdf5_pure_engine::{Error, Group};
    /// fn total_datasets(group: &Group) -> Result<usize, Error> {
    ///     let mut n = group.datasets()?.len();
    ///     for (_, child) in group.iter_groups()? {
    ///         n += total_datasets(&child)?;
    ///     }
    ///     Ok(n)
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] if this handle was reached by object reference and invalidated, or
    /// [`Error::Format`] if this group's links or a member's object header cannot be parsed.
    pub fn iter_groups(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = (String, Self)> + use<>, Error> {
        let members = self.members(Some(StagedKind::Group), |at, header| {
            header.is_group().then_some(at)
        })?;
        let file = Shared::clone(&self.file);
        let parent = self.path.clone();
        Ok(members.into_iter().map(move |(name, member)| {
            let group = match member {
                Member::Stored(at) => {
                    let path = PathComponent::new(&name)
                        .and_then(|leaf| child_path_of(parent.as_ref(), leaf));
                    Self::new(Shared::clone(&file), at, path)
                }
                Member::Staged(staged) => {
                    Self::pending(Shared::clone(&file), staged.path, staged.creation)
                }
            };
            (name, group)
        }))
    }

    /// Returns a lazy iterator over this group's committed attributes in native storage order.
    ///
    /// Equivalent to calling [`attrs_in_order(IterationOrder::Native)`](Self::attrs_in_order).
    /// Yields an [`Attribute`] handle for each attribute on the group, including attributes whose
    /// datatypes have no [`AttrValue`] representation, without decoding sibling values up front.
    /// Call [`Attribute::value`] to decode a value, or [`Attribute::datatype`],
    /// [`Attribute::dataspace`], and [`Attribute::raw_data`] to inspect stored metadata and bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged group before
    /// [`File::commit`], [`Error::CreationDiscarded`] if its staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] if resolving the group or reading or validating its attribute
    /// metadata fails. Individual iterator steps may also return [`Error::IteratorInvalidated`],
    /// [`Error::FileClosed`], or [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.set_attr("version", AttrValue::I32(1));
    /// builder.set_attr("scale", AttrValue::F64(2.5));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let mut attrs: Vec<_> = file
    ///     .root()
    ///     .attrs()?
    ///     .map(|attr| {
    ///         let attr = attr?;
    ///         Ok::<_, Error>((attr.name().to_owned(), attr.value()?))
    ///     })
    ///     .collect::<Result<_, _>>()?;
    /// attrs.sort_by(|left, right| left.0.cmp(&right.0));
    /// assert_eq!(
    ///     attrs,
    ///     vec![
    ///         ("scale".to_owned(), AttrValue::F64(2.5)),
    ///         ("version".to_owned(), AttrValue::I32(1)),
    ///     ]
    /// );
    /// # Ok::<(), Error>(())
    /// ```
    pub fn attrs(&self) -> Result<Attrs, Error> {
        self.attrs_in_order(IterationOrder::Native)
    }

    /// Returns a lazy iterator over this group's committed attributes in the requested `order`.
    ///
    /// Yields an [`Attribute`] handle for each attribute on the group, including attributes whose
    /// datatypes have no [`AttrValue`] representation, without decoding sibling values up front.
    /// [`IterationOrder::Native`] follows the group's on-disk storage order,
    /// [`IterationOrder::Name`] orders attributes lexicographically by decoded name
    /// ([`Attribute::name`]), and
    /// [`IterationOrder::CreationOrder`] orders attributes by their creation-order index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationOrderNotTracked`] if `order` is
    /// [`IterationOrder::CreationOrder`] and the group uses a version 1 object header or does not
    /// track attribute creation order.
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged group before
    /// [`File::commit`], [`Error::CreationDiscarded`] if its staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotAGroup`] if the resolved object is not a group.
    ///
    /// Returns [`Error::Format`] if resolving the group or reading or validating its attribute
    /// metadata fails (including [`FormatError::MissingAttributeCreationOrder`] when
    /// creation-order iteration encounters an attribute without a creation-order field).
    /// Individual iterator steps may also return [`Error::IteratorInvalidated`],
    /// [`Error::FileClosed`], or [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AttrValue, IterationOrder};
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.set_attr("second", AttrValue::I32(2));
    /// builder.set_attr("first", AttrValue::I32(1));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let by_name: Vec<_> = file
    ///     .root()
    ///     .attrs_in_order(IterationOrder::Name)?
    ///     .map(|attr| {
    ///         let attr = attr?;
    ///         Ok::<_, Error>((attr.name().to_owned(), attr.value()?))
    ///     })
    ///     .collect::<Result<_, _>>()?;
    /// assert_eq!(
    ///     by_name,
    ///     vec![
    ///         ("first".to_owned(), AttrValue::I32(1)),
    ///         ("second".to_owned(), AttrValue::I32(2)),
    ///     ]
    /// );
    /// # Ok::<(), Error>(())
    /// ```
    pub fn attrs_in_order(&self, order: IterationOrder) -> Result<Attrs, Error> {
        Attrs::open_group(self, order)
    }

    /// Opens the attribute named `name` on this group, or returns `None` if absent.
    ///
    /// Searches compact and dense attribute storage for `name` without decoding unrelated
    /// attributes. Returns an [`Attribute`] handle whose [`Attribute::name`],
    /// [`Attribute::dataspace`], [`Attribute::datatype`], [`Attribute::raw_data`],
    /// [`Attribute::creation_order`], and [`Attribute::value`] methods inspect the attribute,
    /// including when its datatype has no [`AttrValue`] representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged group that has not been
    /// committed, or [`Error::CreationDiscarded`] if its staged creation was discarded. Propagates
    /// [`Error::Format`] and handle-resolution errors from resolving the group, reading its
    /// metadata, searching attribute storage, or parsing the matched attribute message.
    pub fn attr(&self, name: &str) -> Result<Option<Attribute>, Error> {
        Ok(self
            .with_header(|section, header| {
                let committed = section.revisions().committed;
                Ok(section
                    .find_attribute(header, name)?
                    .map(|stored| (stored, committed)))
            })?
            .map(|(stored, committed)| {
                Attribute::new(Shared::clone(&self.file), stored, committed)
            }))
    }

    /// Every attribute message on this group as it is encoded on disk, in the
    /// order the header holds them.
    #[cfg(test)]
    pub(crate) fn attr_messages(&self) -> Result<Vec<AttributeMessage>, Error> {
        self.with_header(|section, header| Ok(section.attribute_messages(header)?))
    }

    /// Returns the dataset `path` names, relative to this group.
    ///
    /// `path` is one link name or several separated by `/`, and a `path` that begins with `/`
    /// resolves from the root group of the file instead. libhdf5 starts an absolute name at
    /// the root the same way (`H5G__traverse_real` in `H5Gtraverse.c`, HDF5 1.14.6). A repeated or
    /// a trailing separator separates nothing, and a `.` component identifies the group reached so
    /// far, so `a/b`, `a//b/` and `./a/b` identify one dataset.
    ///
    /// Hard and soft links are followed. Relative soft targets start at their containing
    /// group, and absolute targets start at the file root. External links are unsupported, and
    /// user-defined links are reported as missing.
    ///
    /// The dataset uses the file-wide chunk-cache default. To override the cache
    /// for this one dataset, use
    /// [`dataset_with_options`](Self::dataset_with_options).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte,
    /// [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link, [`Error::NotADataset`] if `path` identifies an object that is not a
    /// dataset, and [`Error::NotAGroup`] if an object along the way is not a group. Paths in these
    /// errors are relative to the root group, except through an object-reference handle, which has
    /// no path of its own.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, [`FormatError::ExternalLinkUnsupported`] for an external target, and
    /// [`Error::NotCommitted`] if `path` identifies or traverses a staged symbolic link before
    /// [`File::commit`].
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded, also for
    /// an absolute `path`.
    pub fn dataset(&self, path: &str) -> Result<Dataset, Error> {
        self.dataset_with_options(path, DatasetAccessProperties::new())
    }

    /// Returns the dataset `path` names, applying per-dataset
    /// [`DatasetAccessProperties`] that override the file-wide access defaults (HDF5's
    /// `dapl`, `H5Pset_chunk_cache`).
    ///
    /// `path` resolves as it does for [`dataset`](Self::dataset).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`], [`FormatError::PathNotFound`],
    /// [`Error::NotADataset`], [`Error::NotAGroup`], and
    /// [`Error::CreationDiscarded`] on the terms [`dataset`](Self::dataset) sets out.
    pub fn dataset_with_options(
        &self,
        path: &str,
        properties: DatasetAccessProperties,
    ) -> Result<Dataset, Error> {
        let chunk_cache = properties.resolved_chunk_cache(self.file.access_properties.chunk_cache);
        let relative = ObjectPath::parse(path)?;
        let child = self.child_path(&relative);
        match self.find_object_at(child.as_ref(), &relative)? {
            FoundObject::Staged {
                kind: StagedKind::Dataset,
                creation,
                path,
            } => Ok(Dataset::pending(
                self.file.clone(),
                chunk_cache,
                path,
                creation,
            )),
            FoundObject::StagedSymbolicLink { path } => Err(Error::NotCommitted(path.to_string())),
            FoundObject::Stored { at, header } if header.has_message(MessageType::DATA_LAYOUT) => {
                Ok(Dataset::new(
                    self.file.clone(),
                    at,
                    header,
                    chunk_cache,
                    child,
                ))
            }
            FoundObject::Staged { .. }
            | FoundObject::StagedCommittedDatatype { .. }
            | FoundObject::Stored { .. } => Err(Error::NotADataset(self.root_relative(&relative))),
        }
    }

    /// Returns the subgroup `path` names, relative to this group.
    ///
    /// `path` resolves as it does for [`dataset`](Self::dataset). A relative `path` that spells no
    /// link, `""` or `"."`, identifies this group, and an absolute one, `"/"`, identifies the root
    /// group.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte.
    ///
    /// Returns [`Error::NotAGroup`] if `path` identifies an object that is not a group, the way
    /// [`dataset`](Self::dataset) returns [`Error::NotADataset`] for the mirror case, and
    /// [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, [`FormatError::ExternalLinkUnsupported`] for an external target, and
    /// [`Error::NotCommitted`] if `path` identifies or traverses a staged symbolic link before
    /// [`File::commit`].
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded, also for
    /// an absolute `path`.
    pub fn group(&self, path: &str) -> Result<Self, Error> {
        let relative = ObjectPath::parse(path)?;
        let child = self.child_path(&relative);
        match self.find_object_at(child.as_ref(), &relative)? {
            FoundObject::Staged {
                kind: StagedKind::Group,
                creation,
                path,
            } => Ok(Self::pending(self.file.clone(), path, creation)),
            FoundObject::StagedSymbolicLink { path } => Err(Error::NotCommitted(path.to_string())),
            FoundObject::Stored { at, header } if header.is_group() => {
                Ok(Self::new(self.file.clone(), at, child))
            }
            FoundObject::Staged { .. }
            | FoundObject::StagedCommittedDatatype { .. }
            | FoundObject::Stored { .. } => Err(Error::NotAGroup(self.root_relative(&relative))),
        }
    }

    /// Resolves `path` relative to this group and opens the target as an [`Object`].
    ///
    /// Returns [`Object::Group`] for a group, [`Object::Dataset`] for a dataset with the
    /// file-wide chunk-cache default, or [`Object::NamedDatatype`] for a committed (`H5Tcommit`)
    /// datatype. `path` resolves as it does for [`dataset`](Self::dataset): a relative `path` of
    /// `""` or `"."` identifies this group, and `"/"` identifies the root group.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte,
    /// and [`FormatError::PathNotFound`] if a component is missing or identifies a user-defined
    /// link.
    ///
    /// Returns [`Error::NotAGroup`] if an intermediate component is not a group, and
    /// [`Error::UnknownObjectKind`] if the target object header is not a group, dataset, or
    /// committed datatype.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution follows more than 64 soft links,
    /// [`FormatError::ExternalLinkUnsupported`] for an external target, and [`Error::NotCommitted`]
    /// if `path` identifies or traverses a staged symbolic link before [`File::commit`].
    ///
    /// Returns [`Error::CreationDiscarded`] if this handle's staged creation was discarded, also
    /// for an absolute `path`. Returns [`Error::StaleHandle`] if this handle was reached by
    /// reference and invalidated, [`Error::FileClosed`] if the file was closed with
    /// [`File::close`], and propagates [`Error::Format`] from reading or parsing object headers
    /// and messages.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Datatype;
    /// use hdf5_pure_engine::{File, FileBuilder, Object};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("nested", |group| {
    ///     group.create_dataset("values").with_data(&[1_i32, 2, 3]);
    ///     group.commit_datatype("sample_type", Datatype::i32());
    /// });
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let nested = file.group("nested")?;
    ///
    /// match nested.object("values")? {
    ///     Object::Dataset(dataset) => assert_eq!(dataset.read::<i32>()?, [1, 2, 3]),
    ///     _ => unreachable!(),
    /// }
    /// assert!(matches!(nested.object("sample_type")?, Object::NamedDatatype(_)));
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn object(&self, path: &str) -> Result<Object, Error> {
        let relative = ObjectPath::parse(path)?;
        let child = self.child_path(&relative);
        self.file.try_with_read_section(|section| {
            self.require_creation_in(section)?;
            let found =
                section.find_object(child.as_ref(), || self.resolve_path_in(section, &relative))?;
            FileInner::open_found_object(&self.file, section, found, child.as_ref(), || {
                self.root_relative(&relative)
            })
        })
    }

    /// Looks up `relative` after checking this handle's creation in the same [`ReadSection`].
    fn find_object_at(
        &self,
        child: Option<&ObjectPathBuf>,
        relative: &ObjectPath<'_>,
    ) -> Result<FoundObject, Error> {
        self.file.try_with_read_section(|section| {
            self.require_creation_in(section)?;
            section.find_object(child, || self.resolve_path_in(section, relative))
        })
    }

    /// Returns the physical object-header position of `path`, resolved from this group, or from
    /// the root group if `path` is absolute.
    fn resolve_path_in(
        &self,
        section: &ReadSection<'_>,
        path: &ObjectPath<'_>,
    ) -> Result<u64, Error> {
        let (own, _) = self.resolve_in(section)?;
        Ok(group_v2::resolve_link_path(
            section.root_address()?,
            own,
            self.path.as_ref().unwrap_or(&ObjectPathBuf::root()),
            path,
            |address, name| section.find_child(address, name),
        )?)
    }

    /// Calls `read` with this group's header in one [`ReadSection`] that resolves the group.
    fn with_header<R>(
        &self,
        mut read: impl FnMut(&ReadSection<'_>, &ObjectHeader) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.file
            .try_with_read_section(|section| read(section, &self.header_in(section)?))
    }

    fn header_in(&self, section: &ReadSection<'_>) -> Result<ObjectHeader, Error> {
        Ok(self.header_with_address_in(section)?.1)
    }

    fn header_with_address_in(
        &self,
        section: &ReadSection<'_>,
    ) -> Result<(u64, ObjectHeader), Error> {
        let (address, header) = self.resolve_in(section)?;
        let header = match header {
            Some(header) => header,
            None => section.parse_header(address)?,
        };
        Ok((address, header))
    }

    /// Returns the memoized address if it is current at `address_revision`.
    fn current_address(&self, address_revision: u64) -> Option<u64> {
        if self.file.is_read_closed() {
            return None;
        }
        self.state
            .load_at(address_revision)
            .map(|memo| memo.address)
    }

    /// Returns the group's address in `section`, and its header if the lookup parsed it.
    fn resolve_in(&self, section: &ReadSection<'_>) -> Result<(u64, Option<ObjectHeader>), Error> {
        if let Some(address) = self.current_address(section.revisions().address) {
            return Ok((address, None));
        }
        let memo = self.state.load();
        let at = section.locate_staged(self.path.as_ref(), memo, self.creation)?;
        // An initial root handle takes its address from the superblock without reading a header.
        // Every other resolution is classified before it is memoized.
        let initial_root =
            memo.is_none() && self.path.as_ref().is_some_and(ObjectPathBuf::is_empty);
        let header = if initial_root {
            None
        } else {
            let header = section.parse_header(at.address)?;
            if !header.is_group() {
                // A path-less handle never reaches here: it failed the short-circuit
                // above, and `locate` returns `StaleHandle` for one whose address
                // memo it cannot reuse.
                return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
            }
            Some(header)
        };
        self.state
            .store_if_current_or_newer(at.address_revision, at);
        Ok((at.address, header))
    }

    /// Returns the root-relative path of the object `path` identifies from this group, or from
    /// the root group where `path` is absolute, and `None` if this group itself has no resolvable
    /// path (reached by object reference).
    fn child_path(&self, path: &ObjectPath<'_>) -> Option<ObjectPathBuf> {
        Some(self.path.as_ref()?.join_path(path))
    }

    /// Returns the path an error reports the object `path` reaches by: its path from the root
    /// group.
    ///
    /// One object is reported one way whether the caller holds a [`File`] or a [`Group`] handle,
    /// and from the root, so that the caller can go and open what the error reported. For a group
    /// reached by object reference, whose own path is `None`, the result is `path` alone, in the
    /// form [`ObjectPath`] displays.
    fn root_relative(&self, path: &ObjectPath<'_>) -> String {
        self.child_path(path)
            .map_or_else(|| path.to_string(), |child| child.to_string())
    }

    /// Creates an empty subgroup at `path` within this group, staged until
    /// [`File::commit`], and returns a handle to it.
    ///
    /// The handle addresses the new group straight away: further groups,
    /// datasets, symbolic links, deletions, and attributes can be staged through it, and
    /// [`group`](Self::group) finds it by name from the same session. `path` may have several
    /// components, and every group above the new one has to be in the file already or
    /// staged in this session: `create_group("a/b")` with no `a` anywhere stages it, and the
    /// commit rejects the whole batch (issue #533). Reading it
    /// — its attributes, or a member's data — reports
    /// [`Error::NotCommitted`] until the commit,
    /// after which the same handle answers for the group in the file. Deleting
    /// it before the commit discards the creation, and the handle reports
    /// [`Error::CreationDiscarded`] from then on.
    ///
    /// A commit that fails before it publishes discards the creation too, and so
    /// does [`File::discard_staged_edits`].
    ///
    /// The handle keeps the file's exclusive OS lock alive until [`File::close`] is called, or
    /// until the handle is dropped after [`File::close_weak`], so `let g = root.create_group(..)?`
    /// keeps the file locked past the semicolon unless `close` releases it. [`File::close`] states
    /// the rule.
    ///
    /// [`create_group_with`](Self::create_group_with) builds a whole subtree in
    /// one call instead.
    ///
    /// Requires a read-write file (`File::open_rw`), else
    /// [`Error::ReadOnly`]. A `path` that begins with `/` stages
    /// the group from the root, as [`dataset`](Self::dataset) resolves an absolute path, and one
    /// that spells no link, `""`, `"."` or `"/"`, is rejected with
    /// [`Error::EditUnsupported`], since a write addresses a link. A name the file already
    /// links to is refused here with
    /// [`Error::EditUnsupported`] unless this
    /// session also deletes it — a [replacement](Self::delete) — since there
    /// would otherwise be no new object for the handle to address. A name this
    /// session already staged a dataset, committed datatype, or symbolic link at is rejected for
    /// the same reason, because one name cannot mean two objects, and the handle would refer to
    /// whichever was staged first. Staging the same group twice is
    /// allowed and returns another handle onto that one group, allowing
    /// attributes and children to be added to a group already staged.
    /// [`delete`](Self::delete) discards a staged creation, which frees the
    /// name for another.
    ///
    /// ```no_run
    /// # use hdf5_pure_engine::File;
    /// # fn main() -> Result<(), hdf5_pure_engine::Error> {
    /// let file = File::open_rw("runs.h5")?;
    /// let run = file.root().create_group("run2")?;
    /// run.create_dataset("signal", |b| {
    ///     b.with_data(&[1.0, 2.0, 3.0]);
    /// })?;
    /// file.commit()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`set_attr`](Self::set_attr), checked for `path`,
    /// [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte, and
    /// [`Error::EditUnsupported`] if `path` has no link name or its name is taken by an existing
    /// link, a staged dataset, a staged committed datatype, or a staged symbolic link.
    pub fn create_group(&self, path: &str) -> Result<Self, Error> {
        self.create_group_with(path, |_| {})
    }

    /// Creates a subgroup at `path` within this group, configuring it through
    /// `build` (group creation properties, attributes, nested groups, datasets, committed
    /// datatypes, and symbolic links), staged until [`File::commit`], and returns a handle to it.
    ///
    /// The closure configures link policies through [`StagedGroup::with_link_phase_change`] and
    /// [`StagedGroup::with_link_creation_order`] and describes a whole subtree in one call. Both
    /// [`create_group`](Self::create_group) and this method make the new group addressable by name
    /// before [`File::commit`], and the handle this returns is the same one
    /// [`group`](Self::group) would give back.
    ///
    /// The closure records into a buffer rather than into the file itself, and
    /// what it stages is applied together when it returns — so reading the same
    /// [`File`] from inside it sees the file as it was before this call, and
    /// everything it staged is addressable by name from the moment it returns.
    ///
    /// The handle this returns keeps the file's exclusive OS lock alive until [`File::close`] is
    /// called, or until the handle is dropped after [`File::close_weak`].
    ///
    /// Requires a read-write file (`File::open_rw`), else
    /// [`Error::ReadOnly`]. Paths without a link name, paths containing NUL bytes, and name
    /// collisions are rejected on
    /// [`create_group`](Self::create_group)'s terms, for the group this creates
    /// and for everything the closure stages under it.
    ///
    /// If this handle's staged creation or a staged ancestor of `path` is discarded
    /// before the call stages its edits, as `build` can do, the call stages nothing
    /// and returns [`Error::CreationDiscarded`].
    ///
    /// ```no_run
    /// # use hdf5_pure_core::AttrValue;
    /// # use hdf5_pure_engine::File;
    /// # fn main() -> Result<(), hdf5_pure_engine::Error> {
    /// let file = File::open_rw("runs.h5")?;
    /// file.root().create_group_with("run2", |g| {
    ///     g.set_attr("count", AttrValue::I64(7));
    ///     g.set_attr("label", AttrValue::String("second".into()));
    /// })?;
    /// file.commit()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`create_group`](Self::create_group), or an error if an edit `build`
    /// makes cannot be staged.
    pub fn create_group_with(
        &self,
        path: &str,
        build: impl FnOnce(&mut StagedGroup<'_>),
    ) -> Result<Self, Error> {
        let (child, ancestors) = self.prepare_child_creation(path)?;
        let mut ops = Vec::new();
        build(&mut StagedGroup {
            ops: &mut ops,
            path: child.clone(),
        });
        let creation = self.apply_staged(&ancestors, |session| {
            let creation = session.create_group(&child)?;
            for op in ops {
                op.apply(session)?;
            }
            Ok(creation)
        })?;
        Ok(Self::pending(self.file.clone(), child, creation))
    }

    /// Creates a dataset at `path` within this group, configuring it through `build`
    /// (shape, data, chunks, filters, …), staged until [`File::commit`], and
    /// returns a handle to it.
    ///
    /// The handle addresses the new dataset straight away, which is what lets a
    /// writer cache one per column while it is still building the schema. It
    /// answers [`shape`](Dataset::shape), [`maxshape`](Dataset::maxshape),
    /// [`dtype`](Dataset::dtype), [`datatype`](Dataset::datatype),
    /// [`is_chunked`](Dataset::is_chunked) and [`filters`](Dataset::filters)
    /// from what was staged, and [`append_staged`](Dataset::append_staged) folds
    /// more elements into the pending creation. Anything that reads the
    /// dataset's bytes ([`Dataset::read`] and related readers, its attributes,
    /// or an immediate [`append`](Dataset::append)) reports
    /// [`Error::NotCommitted`] until the commit, after which the same handle
    /// reads the dataset in the file. Deleting it before the commit discards the
    /// creation, and the handle reports [`Error::CreationDiscarded`] from then on.
    ///
    /// A commit that fails before it publishes discards the creation too, and so
    /// does [`File::discard_staged_edits`].
    ///
    /// The handle keeps the file's exclusive OS lock alive until [`File::close`] is called, or
    /// until the handle is dropped after [`File::close_weak`], so
    /// `let ds = root.create_dataset(..)?` keeps the file locked past the semicolon unless `close`
    /// releases it. [`File::close`] states the rule.
    ///
    /// As with [`create_group_with`](Self::create_group_with), the closure
    /// configures a builder rather than the file, so it may read the same
    /// [`File`] — it will see the file as it was before this call.
    ///
    /// Requires a read-write file (`File::open_rw`), else
    /// [`Error::ReadOnly`]. `path` may have several components or begin with `/`, and one
    /// that spells no link is rejected, all on the terms
    /// [`create_group`](Self::create_group) sets out.
    /// A name the file already
    /// links to is refused here with
    /// [`Error::EditUnsupported`] unless this
    /// session also deletes it — a [replacement](Self::delete) — since there
    /// would otherwise be no new dataset for the handle to address. A name this
    /// session already staged a creation at is refused for the same reason:
    /// two creations at one path are one name for two objects, and the handle
    /// would answer for whichever was staged first. [`delete`](Self::delete)
    /// discards a staged creation, which frees the name for another.
    ///
    /// On [`File::commit`], the editor resolves targets passed to
    /// [`DatasetBuilder::with_committed_datatype`] or [`DatasetBuilder::set_attr_committed`] from
    /// the file root against surviving or same-commit committed datatypes, returning
    /// [`FormatError::UnknownCommittedDatatype`] if a target is absent and
    /// [`FormatError::CommittedDatatypeMismatch`] if the declared datatype disagrees with it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`create_group`](Self::create_group).
    ///
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of a path
    /// passed to [`DatasetBuilder::with_committed_datatype`],
    /// [`DatasetBuilder::with_path_references`], or [`DatasetBuilder::set_attr_committed`]
    /// contains a NUL byte.
    /// Returns [`Error::Format`] with [`FormatError::DatasetReferenceTargetMismatch`] if `build`
    /// stages [path references](DatasetBuilder::with_path_references) at positions other than
    /// those of the object references in the datatype it sets. Returns [`Error::Format`] with
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] if `build` stages
    /// [variable-length strings](DatasetBuilder::with_vlen_strings) and then sets a datatype that
    /// does not fit them.
    ///
    /// Returns [`Error::CreationDiscarded`] and stages nothing if this handle's staged creation or
    /// a staged ancestor of `path` is discarded before the dataset is staged, as `build` can do.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use hdf5_pure_core::MaxExtent;
    /// # use hdf5_pure_engine::File;
    /// # fn main() -> Result<(), hdf5_pure_engine::Error> {
    /// let file = File::open_rw("runs.h5")?;
    /// let mut col = file.root().create_dataset("col", |b| {
    ///     b.with_data::<f64>(&[])
    ///         .with_shape(&[0])
    ///         .with_maxshape(&[MaxExtent::unlimited()])
    ///         .with_chunks(&[512]);
    /// })?;
    /// col.append_staged(|a| {
    ///     a.append(&[1.0, 2.0, 3.0]);
    /// })?;
    /// file.commit()?;
    /// assert_eq!(col.read::<f64>()?, vec![1.0, 2.0, 3.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn create_dataset(
        &self,
        path: &str,
        build: impl FnOnce(&mut DatasetBuilder),
    ) -> Result<Dataset, Error> {
        let (child, ancestors) = self.prepare_child_creation(path)?;
        let mut builder = DatasetBuilder::new(path);
        build(&mut builder);
        let creation = self.apply_staged(&ancestors, |session| {
            session.stage_created_dataset(&child, builder)
        })?;
        Ok(Dataset::pending(
            self.file.clone(),
            DatasetAccessProperties::new()
                .resolved_chunk_cache(self.file.access_properties.chunk_cache),
            child,
            creation,
        ))
    }

    /// Stages a soft link to `target` at `path` within this group for the next [`File::commit`].
    ///
    /// The editor stores `target` without resolving it, so dangling soft links are permitted.
    /// `path` may have several components or begin with `/`, which stages the link from the root
    /// group, on the terms [`create_group`](Self::create_group) sets out. Deleting an existing
    /// link in the same commit replaces it, and [`delete`](Self::delete) discards an uncommitted
    /// link.
    ///
    /// Before [`File::commit`], [`link`](Self::link), [`links`](Self::links), and
    /// [`links_in_order`](Self::links_in_order) return the staged link.
    /// [`dataset`](Self::dataset), [`group`](Self::group), [`object`](Self::object), and
    /// [`named_datatype`](Self::named_datatype) return [`Error::NotCommitted`] for paths that
    /// identify or traverse it.
    ///
    /// Requires a read-write file (`File::open_rw`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, or [`Error::CreationDiscarded`] if this handle's staged creation was
    /// discarded.
    ///
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of `path`
    /// contains a NUL byte, and [`Error::EditUnsupported`] if `path` has no link name, traverses a
    /// staged symbolic link, identifies a path with staged children, collides with an existing link or
    /// staged creation, or overlaps a live [`BufferedAppender`] or [`OwnedBufferedAppender`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::SoftLink;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("soft-link.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().create_soft_link("alias", SoftLink::new("/values")?)?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.dataset("alias")?.read::<i32>()?, [1, 2, 3]);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_soft_link(&self, path: &str, target: SoftLink) -> Result<(), Error> {
        self.with_child_session(path, |session, child| {
            session.create_soft_link(child, target)
        })
    }

    /// Stages committing `datatype` at `path` within this group for the next [`File::commit`].
    ///
    /// `path` may have several components or begin with `/`, which stages the committed datatype
    /// from the root group, on the terms [`create_group`](Self::create_group) sets out. Deleting
    /// an existing link at `path` in the same commit replaces it, and [`delete`](Self::delete)
    /// discards a staged datatype.
    ///
    /// Before [`File::commit`], [`named_datatypes`](Self::named_datatypes),
    /// [`named_datatype`](Self::named_datatype), [`object`](Self::object), [`link`](Self::link),
    /// [`links`](Self::links), and [`links_in_order`](Self::links_in_order) reflect the staged
    /// datatype, while [`named_datatype_references`](Self::named_datatype_references) returns
    /// [`Error::NotCommitted`].
    ///
    /// Requires a read-write file (`File::open_rw`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, or [`Error::CreationDiscarded`] if this handle's staged creation was
    /// discarded.
    ///
    /// Returns [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of `path`
    /// contains a NUL byte, [`FormatError::ReferenceWidthUnsupported`] if `datatype` contains an
    /// object or dataset-region reference on a file whose offset width is not 8, or another
    /// [`FormatError`] variant if `datatype` cannot be encoded or exceeds the object-header
    /// message limit.
    ///
    /// Returns [`Error::EditUnsupported`] if `path` has no link name, traverses a staged symbolic
    /// link or staged committed datatype, identifies a path with staged children, collides with an
    /// existing link or staged creation, or overlaps a live [`BufferedAppender`] or
    /// [`OwnedBufferedAppender`], or if the encoded link message exceeds the object-header message
    /// limit.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::Datatype;
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("commit-datatype.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().commit_datatype("sample_type", Datatype::i32())?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(reopened.root().named_datatype("sample_type")?, Datatype::i32());
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn commit_datatype(&self, path: &str, datatype: Datatype) -> Result<(), Error> {
        self.with_child_session(path, |session, child| {
            session.commit_datatype(child, datatype)
        })
    }

    /// Stages an external link to `target` at `path` within this group for the next [`File::commit`].
    ///
    /// The editor stores `target` without opening the external file. See
    /// [`create_soft_link`](Self::create_soft_link) for path rules, replacement, and visibility
    /// before [`File::commit`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`create_soft_link`](Self::create_soft_link).
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{ExternalLink, LinkTarget};
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("external-link.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let target = ExternalLink::new("other.h5", "/values")?;
    /// file.root().create_external_link("external", target.clone())?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// let link = reopened.root().link("external")?.expect("link exists");
    /// assert_eq!(link.target(), &LinkTarget::External(target));
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_external_link(&self, path: &str, target: ExternalLink) -> Result<(), Error> {
        self.with_child_session(path, |session, child| {
            session.create_external_link(child, target)
        })
    }

    /// Deletes the object at `path` from this group, staged until
    /// [`File::commit`]. See [`create_group`](Self::create_group) for the
    /// file-mode rules.
    ///
    /// Creating a new object at the same path in the same commit *replaces* it:
    /// the removal is applied before the addition and a single link switch on the
    /// parent group publishes both (relocating only an undersized parent), so a
    /// rotation costs one commit and the path is never momentarily absent.
    ///
    /// Deleting an object this session **staged** and has not committed
    /// discards the creation instead, with its attributes, appends and staged
    /// children, since there is no link in the file to unlink. Where
    /// the deletion was part of a replacement, the plain deletion of the file's
    /// own object is what remains. A handle onto the discarded creation reports
    /// [`Error::CreationDiscarded`] from then on.
    ///
    /// Deleting a group carries its whole subtree away, but only a commit that
    /// builds that group *again* can put anything back under it: staging a
    /// creation below a deleted path that nothing recreates is a batch `commit`
    /// refuses, and until it does the file's own children still own their names.
    /// The root itself cannot be deleted.
    ///
    /// A `path` that spells no link, `""`, `"."` or `"/"`, is rejected with
    /// [`Error::EditUnsupported`], since a deletion takes a link. libhdf5 rejects `"."` from
    /// `H5L__delete_cb` (`H5Lint.c`) and an empty name in its argument check
    /// (`H5VL_setup_name_args` in `H5VLint.c`, HDF5 1.14.6). A `path` that begins with `/` deletes
    /// from the root group, as [`create_group`](Self::create_group) stages from there.
    ///
    /// ```no_run
    /// # use hdf5_pure_engine::File;
    /// # fn main() -> Result<(), hdf5_pure_engine::Error> {
    /// let file = File::open_rw("ring.h5")?;
    /// file.root().delete("t0")?;
    /// file.root().create_dataset("t0", |b| { b.with_data(&[1, 2, 3]); })?;
    /// file.commit()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`set_attr`](Self::set_attr), checked for `path`,
    /// [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte, and
    /// [`Error::EditUnsupported`] if `path` has no link name.
    pub fn delete(&self, path: &str) -> Result<(), Error> {
        self.with_child_session(path, WriteEngine::delete)
    }

    /// Stages adding or updating an attribute on this group for the next [`File::commit`].
    ///
    /// Works on both committed and staged groups, including [`File::root`]. Use
    /// [`remove_attr`](Self::remove_attr) to remove an attribute.
    ///
    /// Updates version 1 and version 2 object headers whose chunk 0 is large enough for an Object
    /// Header Continuation message at their existing addresses without relocating headers or
    /// rebuilding ancestor groups, supporting groups with multiple
    /// hard links (including attribute-only edits on symbol-table groups). Undersized single-link
    /// headers relocate only themselves and repoint their parent links, while undersized headers
    /// with multiple hard links return [`Error::EditUnsupported`].
    ///
    /// Compact and dense attribute storage follow the group's attribute phase-change thresholds
    /// (defaulting to a maximum of eight compact attributes and a minimum of six dense attributes).
    /// When the compact limit or the object-header message size limit is exceeded, the editor
    /// writes the attribute set to a fractal heap on [`File::commit`], and a group already
    /// using dense storage is rebuilt there unless the count drops below the dense minimum and
    /// every remaining message fits in the header.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, [`Error::CreationDiscarded`] if this handle's staged creation was
    /// discarded, or [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this
    /// group's path.
    pub fn set_attr(&self, name: &str, value: AttrValue) -> Result<(), Error> {
        self.with_own_session(|session, path| session.set_group_attr(path, name, value))
    }

    /// Stages adding or updating an attribute on this group using the committed datatype at
    /// `path` for the next [`File::commit`].
    ///
    /// Works on both committed and staged groups, including [`File::root`], under the file-mode,
    /// hard-link, header-relocation, and compact or dense storage rules of
    /// [`set_attr`](Self::set_attr).
    ///
    /// `path` is resolved from the file root on [`File::commit`], with an optional leading `/`,
    /// against committed datatypes already in the file or staged in the same commit. The datatype
    /// implied by `value` must match the committed datatype at `path`. On [`File::commit`], the
    /// editor returns [`FormatError::UnknownCommittedDatatype`] if `path` does not identify a
    /// surviving committed datatype, and [`FormatError::CommittedDatatypeMismatch`] if `value`
    /// disagrees with it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, [`Error::CreationDiscarded`] if this handle's staged creation was
    /// discarded, [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of
    /// `path` contains a NUL byte, or [`Error::EditUnsupported`] if a live [`BufferedAppender`]
    /// overlaps this group's path.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{AttrValue, Datatype};
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("group-attr-committed.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.commit_datatype("sample_t", Datatype::i32());
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// file.root().set_attr_committed("version", AttrValue::I32(2), "sample_t")?;
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(
    ///     reopened.root().attr("version")?.unwrap().value()?,
    ///     AttrValue::I32(2)
    /// );
    /// assert_eq!(reopened.root().named_datatype_references("sample_t")?, 2);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn set_attr_committed(
        &self,
        name: &str,
        value: AttrValue,
        path: &str,
    ) -> Result<(), Error> {
        self.file.check_staged_writable()?;
        self.refuse_if_discarded()?;
        if self.path.is_none() {
            return Err(Error::ReadOnly);
        }
        let target = ObjectPathBuf::parse(path)?;
        self.with_own_session(|session, group_path| {
            session.set_group_attr_committed(group_path, name, value, target)
        })
    }

    /// Stages removing an attribute from this group for the next [`File::commit`].
    ///
    /// The attribute must exist after earlier staged attribute operations are applied. See
    /// [`set_attr`](Self::set_attr) for the file-mode, hard-link, and storage rules.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, [`Error::CreationDiscarded`] if this handle's staged creation was
    /// discarded, or [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this
    /// group's path.
    pub fn remove_attr(&self, name: &str) -> Result<(), Error> {
        self.with_own_session(|session, path| session.remove_group_attr(path, name))
    }

    /// Runs `f` with the writable session and the root-relative path of the child `path`
    /// identifies.
    ///
    /// # Errors
    ///
    /// Returns what [`child_edit_path`](Self::child_edit_path) returns for `path`,
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded, and whatever
    /// `f` returns.
    fn with_child_session<R>(
        &self,
        path: &str,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let child = self.child_edit_path(path)?;
        self.with_session_mut(|session| f(session, &child))
    }

    /// Rejects a discarded handle before a user closure runs, ahead of the check in
    /// [`with_session_mut`](Self::with_session_mut).
    fn refuse_if_discarded(&self) -> Result<(), Error> {
        if self.creation.is_none() {
            return Ok(());
        }
        self.file
            .with_read_section(|section| self.require_creation_in(section))
    }

    fn require_creation_in(&self, section: &ReadSection<'_>) -> Result<(), Error> {
        section
            .engine()
            .map_or(Ok(()), |engine| self.require_creation(engine))
    }

    /// Rejects this handle if its staged creation was discarded.
    fn require_creation(&self, session: &WriteEngine) -> Result<(), Error> {
        match &self.path {
            Some(path) => session.require_creation(path, self.creation),
            None => Ok(()),
        }
    }

    /// Runs `f` with the writable session, after [`require_creation`](Self::require_creation)
    /// under the same lock.
    fn with_session_mut<R>(
        &self,
        f: impl FnOnce(&mut WriteEngine) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.file.with_engine_mut(Change::Relocating, |session| {
            self.require_creation(session)?;
            f(session)
        })
    }

    /// Returns the root-relative path of the child `path` identifies, checked as the target of a
    /// staged edit.
    fn child_edit_path(&self, path: &str) -> Result<ObjectPathBuf, Error> {
        self.file.check_staged_writable()?;
        self.refuse_if_discarded()?;
        let relative = ObjectPath::parse(path)?;
        if relative.components().is_empty() {
            // A write addresses a link, and a path that parses to no
            // components spells none. libhdf5 rejects the same call from
            // `H5L__delete_cb`, which reports a `"."` as a link it cannot
            // delete (`H5Lint.c`, HDF5 1.14.6).
            return Err(Error::EditUnsupported(NO_LINK_TO_WRITE));
        }
        self.child_path(&relative).ok_or(Error::ReadOnly)
    }

    /// Checks that staged edits are permitted on this group and returns the target path and staged
    /// ancestors before a creation closure runs.
    fn prepare_child_creation(
        &self,
        path: &str,
    ) -> Result<(ObjectPathBuf, Vec<(ObjectPathBuf, CreationId)>), Error> {
        self.file.check_staged_writable()?;
        let relative = ObjectPath::parse(path)?;
        let child = self.child_path(&relative);
        let has_ancestors =
            !relative.components().is_empty() && child.as_ref().is_some_and(|path| path.len() > 1);
        let ancestors = if self.creation.is_some() || has_ancestors {
            self.file.with_read_section(|section| -> Result<_, Error> {
                self.require_creation_in(section)?;
                Ok(match (&child, section.engine()) {
                    (Some(child), Some(engine)) if has_ancestors => {
                        engine.staged_ancestor_creations(child)
                    }
                    _ => Vec::new(),
                })
            })?
        } else {
            Vec::new()
        };
        if relative.components().is_empty() {
            return Err(Error::EditUnsupported(NO_LINK_TO_WRITE));
        }
        Ok((child.ok_or(Error::ReadOnly)?, ancestors))
    }

    /// Records an already-built creation on the writable session after checking this handle and
    /// any staged `ancestors`.
    fn apply_staged(
        &self,
        ancestors: &[(ObjectPathBuf, CreationId)],
        stage: impl FnOnce(&mut WriteEngine) -> Result<CreationId, Error>,
    ) -> Result<CreationId, Error> {
        self.with_session_mut(|session| {
            for (ancestor, creation) in ancestors {
                session.require_creation(ancestor, Some(*creation))?;
            }
            // All or nothing: one call can carry a whole subtree, and each op is
            // validated as it is staged, so a refusal partway must not leave the
            // ops before it recorded.
            session.stage_atomically(stage)
        })
    }

    /// Run `f` with the writable session and this group's *own* root-relative
    /// path (for attribute edits, which act on the group itself rather than a
    /// child). Returns [`Error::ReadOnly`] if the file is read-only or this
    /// group has no resolvable path, [`Error::CreationDiscarded`] if its staged
    /// creation was discarded, and [`Error::FileClosed`] once the file is sealed.
    fn with_own_session<R>(
        &self,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let path = self.path.as_ref().ok_or(Error::ReadOnly)?;
        self.with_session_mut(|session| f(session, path))
    }

    fn member_names(
        &self,
        staged_kind: Option<StagedKind>,
        is_member: impl Fn(&ObjectHeader) -> bool,
    ) -> Result<Vec<String>, Error> {
        self.collect_members(
            |staged, entries| match staged_kind {
                Some(kind) => staged_members(staged, kind, entries),
                None => Vec::new(),
            },
            |name, _, header| is_member(&header).then_some(name),
            |child| child.name,
        )
    }

    /// Returns each child `select` accepts, and each staged `staged_kind` child.
    fn members<T>(
        &self,
        staged_kind: Option<StagedKind>,
        mut select: impl FnMut(Resolution, ObjectHeader) -> Option<T>,
    ) -> Result<Vec<(String, Member<T>)>, Error> {
        self.collect_members(
            |staged, entries| match staged_kind {
                Some(kind) => staged_members(staged, kind, entries),
                None => Vec::new(),
            },
            |name, at, header| select(at, header).map(|member| (name, Member::Stored(member))),
            |child| {
                let name = child.name;
                (
                    name,
                    Member::Staged(Box::new(StagedMember {
                        path: child.path,
                        creation: child.creation,
                    })),
                )
            },
        )
    }

    fn collect_members<S, M>(
        &self,
        select_staged: impl Fn(StagedChildren, &[GroupEntry]) -> Vec<S>,
        select_stored: impl FnMut(String, Resolution, ObjectHeader) -> Option<M>,
        map_staged: impl FnMut(S) -> M,
    ) -> Result<Vec<M>, Error> {
        #[cfg(feature = "fs")]
        if self.file.backend_kind == BackendKind::Swmr {
            // A SWMR writer runs unlocked beside its readers, so each child header is retried alone.
            return self
                .file
                .try_with_read_section(|section| self.children_in(section, &select_staged))?
                .into_members(select_stored, map_staged, |address| {
                    self.file.parse_header(address)
                });
        }
        self.file.with_read_section(|section| {
            self.children_in(section, &select_staged)?.into_members(
                select_stored,
                map_staged,
                |address| Ok(section.parse_header(address)?),
            )
        })
    }

    /// Returns this group's links after dropping staged replacements, and the staged children
    /// `select_staged` keeps.
    fn children_in<S>(
        &self,
        section: &ReadSection<'_>,
        select_staged: impl FnOnce(StagedChildren, &[GroupEntry]) -> Vec<S>,
    ) -> Result<Children<S>, Error> {
        let (group_address, mut entries) = match self.header_with_address_in(section) {
            Ok((address, header)) => (
                Some(address),
                section.group_children(&header, group_v2::GroupEntryProjection::Text)?,
            ),
            Err(Error::NotCommitted(_)) => (None, Vec::new()),
            Err(error) => return Err(error),
        };
        let staged = match (&self.path, group_address) {
            (Some(path), _) => section.staged_children(path),
            (None, Some(address)) => section.staged_children_at(address),
            (None, None) => Vec::new(),
        };
        entries.retain(|entry| !superseded(&staged, &entry.name));
        let staged = select_staged(staged, &entries);
        Ok(Children {
            revisions: section.revisions(),
            addresses: section.source().address_map(),
            entries,
            staged,
        })
    }
}

/// A group's children, with the revisions and address map they were read under.
struct Children<S> {
    revisions: Revisions,
    addresses: AddressMap,
    entries: Vec<GroupEntry>,
    staged: Vec<S>,
}

impl<S> Children<S> {
    fn into_members<M>(
        self,
        mut select_stored: impl FnMut(String, Resolution, ObjectHeader) -> Option<M>,
        map_staged: impl FnMut(S) -> M,
        parse_header: impl Fn(u64) -> Result<ObjectHeader, Error>,
    ) -> Result<Vec<M>, Error> {
        let mut members = Vec::new();
        for entry in self.entries {
            let address = self
                .addresses
                .to_physical(entry.object_header_address)?
                .get();
            if let Some(member) = select_stored(
                entry.name,
                self.revisions.at(address),
                parse_header(address)?,
            ) {
                members.push(member);
            }
        }
        members.extend(self.staged.into_iter().map(map_staged));
        Ok(members)
    }
}

/// An object found by [`ReadSection::find_object`], staged in the session or stored in the file.
enum FoundObject {
    Staged {
        kind: StagedKind,
        creation: CreationId,
        path: ObjectPathBuf,
    },
    StagedCommittedDatatype {
        datatype: Datatype,
        path: ObjectPathBuf,
    },
    StagedSymbolicLink {
        path: ObjectPathBuf,
    },
    Stored {
        at: Resolution,
        header: ObjectHeader,
    },
}

/// One child in a group listing, either a staged creation or a value selected from the file.
enum Member<T> {
    Staged(Box<StagedMember>),
    Stored(T),
}

/// The path and creation identity of a staged child in a group listing.
struct StagedMember {
    path: ObjectPathBuf,
    creation: CreationId,
}

struct StagedNamedMember {
    name: String,
    path: ObjectPathBuf,
    creation: CreationId,
}

/// The children of one group this session has staged.
type StagedChildren = Vec<StagedChild>;

/// Whether a staged creation takes `name` over from the link the file holds
/// there — which it does only when the same commit removes that link.
///
/// A creation that merely collides with a surviving link is refused where it is
/// staged, so the file's own object is what the name lists as.
fn superseded(staged: &[StagedChild], name: &str) -> bool {
    staged.iter().any(|c| c.name == name && c.replaces_link)
}

/// The staged children of `kind` that own their names, given the on-disk links
/// they sit beside, in the order they were staged.
fn staged_members(
    staged: StagedChildren,
    kind: StagedKind,
    entries: &[GroupEntry],
) -> Vec<StagedNamedMember> {
    staged
        .into_iter()
        .filter_map(|child| {
            let StagedTarget::Creation {
                kind: child_kind,
                creation,
            } = child.target
            else {
                return None;
            };
            (child_kind == kind
                && (child.replaces_link || !entries.iter().any(|e| e.name == child.name)))
            .then_some(StagedNamedMember {
                name: child.name,
                path: child.path,
                creation,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Dataset handle
// ---------------------------------------------------------------------------

/// An owned handle to an HDF5 dataset.
///
/// The handle names the dataset by its root-relative path and remembers where
/// that path resolved to and what the header there said. A [`File::commit`]
/// rewrites and relocates object headers, and an immediate [`append`](Self::append)
/// rewrites one where it stands, so the memo is worked out again on the first
/// use after either and the handle goes on answering for the same dataset — see
/// [`File::commit`] for the two cases that report instead. That covers an edit
/// made through *another* handle to the same dataset as well as through this
/// one. Cloning gives a second handle to the same dataset, sharing its chunk
/// cache.
///
/// [`filters`](Self::filters) and [`filter_pipeline`](Self::filter_pipeline)
/// return errors if the dataset cannot be resolved or its filter metadata
/// cannot be read or parsed. [`is_chunked`](Self::is_chunked) returns `false`
/// if the layout cannot be read or is not chunked.
///
/// # Reading
///
/// A read returns a flat `Vec<T>` in row-major order. Numeric [`read`](Self::read) calls convert
/// the stored values into `T`, so a read whose element type differs from the stored datatype can
/// lose precision.
///
/// | Method | Returns |
/// |---|---|
/// | [`read::<T>()`](Self::read) (generic over [`H5Element`]: numeric scalars, `[u8; N]`, [`FixedAscii`](hdf5_pure_core::FixedAscii)) | `Vec<T>` |
/// | [`read_compound::<T>()`](Self::read_compound) (over [`H5Compound`]) | `Vec<T>` |
/// | [`read_string`](Self::read_string) | `Vec<String>` (fixed- and variable-length string datasets) |
/// | [`read_raw`](Self::read_raw) | `Vec<u8>` (complete unfiltered record bytes) |
/// | `read_array` (`ndarray` feature) | `Array<T, D>` (static rank `D`) |
/// | `read_array_dyn` (`ndarray` feature) | `ArrayD<T>` (runtime rank) |
///
/// ```rust
/// # let dir = tempfile::tempdir()?;
/// # let path = dir.path().join("output.h5");
/// # let mut builder = hdf5_pure_engine::FileBuilder::new();
/// # builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
/// # builder.write(&path)?;
/// use hdf5_pure_engine::File;
///
/// let file = File::open(&path)?;
/// let ds = file.dataset("temperature")?;
/// let values = ds.read::<f64>()?;
/// # assert_eq!(values, vec![22.5, 23.1, 21.8]);
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
///
/// [`read::<T>()`](Self::read) requests delivery as `T`, which asserts nothing about the stored
/// datatype, so a lossless read picks the `T` the file stores.
/// [`read_compound::<T>()`](Self::read_compound) decodes each element using its exact on-disk
/// datatype, reading field offsets from the file. [`read_raw`](Self::read_raw) returns the
/// unfiltered record bytes verbatim, which pairs with [`datatype`](Self::datatype) for inspecting
/// or re-emitting an arbitrary type. `read_array` and
/// `read_array_dyn` require the `ndarray` feature.
///
/// Two further reads take variable-length strings beyond [`read_string`](Self::read_string):
/// [`read_vlen_strings(options)`](Self::read_vlen_strings) and the streaming
/// [`visit_vlen_strings(options, f)`](Self::visit_vlen_strings), bounded by
/// [`VlenStringReadOptions`], with [`vlen_string_payload_size()`](Self::vlen_string_payload_size)
/// reporting the payload size up front.
///
/// # Inspecting a dataset's type
///
/// [`datatype`](Self::datatype) returns the full [`Datatype`], including exact compound field
/// offsets, bit precision, and byte order. Call [`Datatype::numeric_kind`] on the result to match
/// a standard numeric scalar.
pub struct Dataset {
    file: Shared<FileInner>,
    /// This dataset's object header, its address, and the values decoded from the header, as of one
    /// file revision. Replaced on first use after the file changes, see [`Dataset::resolved`].
    ///
    /// `None` for a dataset this session has *staged* and not yet committed:
    /// there is no header to read. Such a handle answers the metadata questions
    /// from what was staged and resolves its path on every other use, until a
    /// commit gives it a header to memoize.
    state: CachedState<Shared<DatasetState>>,
    // Held per-dataset: the chunk index is keyed only by chunk coordinate, so
    // a file-level cache would alias chunk addresses across datasets. Shared
    // between clones, which are the same dataset: a chunk read through one is
    // warm for the other, and an edit through either drops it for both.
    chunk_cache: Shared<ChunkCache>,
    // The effective chunk-cache config for this dataset: the file-wide default
    // or a per-dataset DAPL override. Reported by `chunk_cache_config`.
    chunk_cache_config: ChunkCacheConfig,
    /// Root-relative path of this dataset, used to address it for write
    /// operations on a read-write file, and to find it again after an edit moved
    /// it. `None` for a dataset reached by object reference
    /// ([`Dataset::dereference`]), which has no resolvable path.
    path: Option<ObjectPathBuf>,
    /// The creation this handle was made onto, and `None` for a handle opened onto a dataset in the
    /// file.
    creation: Option<CreationId>,
}

impl Clone for Dataset {
    /// The clone is a second handle to the same dataset, sharing its chunk cache
    /// and resolved as of the same revision.
    fn clone(&self) -> Self {
        Self {
            file: Shared::clone(&self.file),
            state: self.state.clone(),
            chunk_cache: Shared::clone(&self.chunk_cache),
            chunk_cache_config: self.chunk_cache_config,
            path: self.path.clone(),
            creation: self.creation,
        }
    }
}

impl fmt::Debug for Dataset {
    /// Reports the memo as it stands, without re-resolving: a `Debug` that read
    /// the file could fail, and one that failed would have nothing to print.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.state.load() {
            Some(state) => f
                .debug_struct("Dataset")
                .field("messages", &state.header.messages.len())
                .finish_non_exhaustive(),
            None => f
                .debug_struct("Dataset")
                .field("staged", &true)
                .finish_non_exhaustive(),
        }
    }
}

/// How many stored bytes a typed whole-dataset read holds beside its output,
/// before rounding the window up to whole chunk bands.
///
/// The decoded values are the caller's and there is no bound to put on them;
/// what this bounds is the *stored* copy standing next to them, which used to be
/// the whole dataset over again (issue #289). A mebibyte is small against any
/// dataset large enough for that to matter, and large enough that a sweep costs
/// reads in the tens rather than the thousands. A dataset that fits inside one
/// window is read whole, exactly as before.
const TYPED_READ_WINDOW_BYTES: u64 = 1 << 20;

/// How many leading-dimension rows a typed whole-dataset read decodes at a time.
///
/// [`TYPED_READ_WINDOW_BYTES`] of stored bytes, rounded *down* to whole chunk
/// bands so that no chunk is ever decoded for two windows, and never fewer than
/// one row — or one band, when a single band is already over budget, since a
/// window narrower than that would decode the same chunks again.
///
/// A dataset whose rows have no bytes (a zero inner dimension) has no elements
/// to read at all: it answers `NonZeroU64::MAX`, which the caller reads as "one
/// window covers it".
///
/// The answer is a `NonZeroU64` because the sweep advances by it: a window of no
/// rows would leave that loop running forever rather than returning something
/// wrong, and a test cannot report the difference.
fn typed_window_rows(
    dl: &DataLayout,
    ds: &Dataspace,
    elem_size: NonZeroUsize,
) -> Result<NonZeroU64, FormatError> {
    let mut row_bytes = elem_size.get() as u64;
    for &d in ds.dimensions().iter().skip(1) {
        row_bytes = row_bytes
            .checked_mul(d)
            .ok_or(FormatError::OffsetOverflow {
                offset: row_bytes,
                length: d,
            })?;
    }
    if row_bytes == 0 {
        return Ok(NonZeroU64::MAX);
    }

    let mut rows = (TYPED_READ_WINDOW_BYTES / row_bytes).max(1);
    if let DataLayout::Chunked {
        chunk_dimensions, ..
    } = dl
    {
        // A chunked layout message carries rank + 1 dimensions, the last being
        // the element size, so the first is the leading dimension's chunk extent
        // for every layout version this crate parses.
        if let Some(band) = chunk_dimensions.first().copied().filter(|&d| d > 0) {
            rows = if rows < band {
                band
            } else {
                rows - rows % band
            };
        }
    }
    // At least one row always, and at least one whole band when a band applied:
    // that arm runs only when `rows >= band`, so the remainder it subtracts
    // leaves a band standing.
    Ok(NonZeroU64::new(rows).unwrap_or(NonZeroU64::MIN))
}

impl Dataset {
    /// Build a handle for a dataset whose header was found, and read, at `at`.
    fn new(
        file: Shared<FileInner>,
        at: Resolution,
        header: ObjectHeader,
        chunk_cache_config: ChunkCacheConfig,
        path: Option<ObjectPathBuf>,
    ) -> Self {
        Self {
            file,
            state: CachedState::new(
                at.content_revision,
                Shared::new(DatasetState::new(at, header)),
            ),
            chunk_cache: Shared::new(ChunkCache::with_config(chunk_cache_config)),
            chunk_cache_config,
            path,
            creation: None,
        }
    }

    /// Build a handle for a dataset this session has staged and not yet
    /// committed, which has no object header to read.
    ///
    /// It answers the questions the staged builder already settles — shape,
    /// maximum shape, datatype, whether the storage is chunked and which filters
    /// it carries — and stages further edits on the pending creation. Everything
    /// that needs bytes reports [`Error::NotCommitted`] until [`File::commit`],
    /// after which the first use resolves the path and the handle behaves as if
    /// it had been opened by name.
    ///
    /// The caller reads `creation` as for [`Group::pending`].
    fn pending(
        file: Shared<FileInner>,
        chunk_cache_config: ChunkCacheConfig,
        path: ObjectPathBuf,
        creation: CreationId,
    ) -> Self {
        Self {
            creation: Some(creation),
            file,
            state: CachedState::empty(),
            chunk_cache: Shared::new(ChunkCache::with_config(chunk_cache_config)),
            chunk_cache_config,
            path: Some(path),
        }
    }

    /// What this dataset's staged creation says about itself, `Ok(None)` once it
    /// is committed (or when it never was staged), and
    /// [`Error::CreationDiscarded`] when the creation this handle was made onto
    /// was discarded, the one result that is neither the staged record nor
    /// the file, because the object the file holds at that path is not the one
    /// this handle was made onto.
    ///
    /// Only a handle with no memo can be pending: one that has resolved a header
    /// names an object the file already holds, so this costs a lock read rather
    /// than a session lock on the common path.
    fn staged_meta(&self) -> Result<Option<StagedMeta>, Error> {
        if self.state.is_some() {
            return Ok(None);
        }
        self.read_staged_meta()
    }

    #[inline(never)]
    fn read_staged_meta(&self) -> Result<Option<StagedMeta>, Error> {
        self.file
            .with_read_section(|section| self.staged_meta_in(section))
    }

    fn staged_meta_in(&self, section: &ReadSection<'_>) -> Result<Option<StagedMeta>, Error> {
        if self.state.is_some() {
            return Ok(None);
        }
        let (Some(path), Some(creation)) = (&self.path, self.creation) else {
            return Ok(None);
        };
        section.staged_dataset_view(path, creation)
    }

    /// Refuse an operation that needs this dataset's bytes while it is still
    /// staged.
    fn refuse_if_pending(&self) -> Result<(), Error> {
        match self.staged_meta()? {
            // `staged_meta` answers only for a handle with a path.
            Some(_) => Err(Error::NotCommitted(reported_path(self.path.as_ref()))),
            None => Ok(()),
        }
    }

    /// This dataset's address and parsed header, worked out again if the file
    /// has changed since the memo was taken.
    ///
    /// Returns [`Error::StaleHandle`] for a handle
    /// that has no path to re-resolve — one an object reference produced — once
    /// a commit has run under it, and the resolution's own error (a
    /// `PathNotFound`, say, for a dataset a commit deleted) when the path no
    /// longer names anything. A dataset this session has staged and not
    /// committed has no header at all, and that is
    /// [`Error::NotCommitted`]. A path that now names something other than a
    /// dataset is [`Error::NotADataset`], the error opening it afresh reports.
    fn resolved(&self) -> Result<Shared<DatasetState>, Error> {
        match self.current_state(self.file.content_revision()) {
            Some(state) => Ok(state),
            None => self.with_state(|_, state| Ok(state)),
        }
    }

    /// Calls `read` with this dataset's current header in one [`ReadSection`], again after a
    /// checksum mismatch on a SWMR reader.
    fn with_state<R>(
        &self,
        mut read: impl FnMut(&ReadSection<'_>, Shared<DatasetState>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.file
            .try_with_read_section(|section| read(section, self.resolve_in(section)?))
    }

    /// Calls `parse` with [`DatasetMessages`] for this dataset's current header, in a
    /// [`ReadSection`] only if the state is outdated or `parse` decodes a shared message.
    fn with_messages<R>(
        &self,
        mut parse: impl FnMut(&DatasetMessages<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if let Some(state) = self.current_state(self.file.content_revision()) {
            let messages = state.inline_messages(self.file.widths);
            let parsed = parse(&messages);
            if !messages.needs_section() {
                return parsed;
            }
        }
        self.with_state(|section, state| parse(&state.messages_in(section)))
    }

    fn with_messages_or_staged<R>(
        &self,
        from_staged: impl FnOnce(StagedMeta) -> Result<R, Error>,
        mut from_messages: impl FnMut(&DatasetMessages<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if let Some(state) = self.current_state(self.file.content_revision()) {
            let messages = state.inline_messages(self.file.widths);
            let parsed = from_messages(&messages);
            if !messages.needs_section() {
                return parsed;
            }
        }
        if let Some(meta) = self.staged_meta()? {
            return from_staged(meta);
        }
        self.with_state(|section, state| from_messages(&state.messages_in(section)))
    }

    fn current_state(&self, content_revision: u64) -> Option<Shared<DatasetState>> {
        if self.file.is_read_closed() {
            return None;
        }
        self.state.load_at(content_revision)
    }

    /// Returns the memoized header if it is current in `section`, and parses the header otherwise.
    fn resolve_in(&self, section: &ReadSection<'_>) -> Result<Shared<DatasetState>, Error> {
        if let Some(state) = self.current_state(section.revisions().content) {
            return Ok(state);
        }
        let memo = self.state.load().map(|state| state.at);
        let at = section.locate_staged(self.path.as_ref(), memo, self.creation)?;
        let header = section.parse_header(at.address)?;
        // Checked *before* it is memoized. A header installed and then refused is
        // the answer every later call short-circuits on, so this handle would
        // report `NotADataset` once and then serve the other object's header —
        // which a commit replacing a dataset with a group at the same path
        // (issue #305) makes reachable.
        if !header.has_message(MessageType::DATA_LAYOUT) {
            // Only a path can reach this: an address memo that survived is the
            // address of the dataset this handle already read there.
            return Err(Error::NotADataset(reported_path(self.path.as_ref())));
        }
        Ok(self.install(at, header))
    }

    /// Memoize `header`, read at `at`, as this handle's resolution.
    ///
    /// Drops the chunk cache: an edit that rewrote this header can have moved
    /// the chunk index and the chunks it names, so what the cache holds belongs
    /// to the copy the edit replaced.
    fn install(&self, at: Resolution, header: ObjectHeader) -> Shared<DatasetState> {
        let fresh = Shared::new(DatasetState::new(at, header));
        self.chunk_cache.clear();
        self.state
            .store_if_current_or_newer(at.content_revision, Shared::clone(&fresh));
        fresh
    }

    /// Returns the address of this dataset's object header, absolute in the file.
    #[cfg(test)]
    pub(crate) fn header_address(&self) -> Result<u64, Error> {
        Ok(self.resolved()?.at.address)
    }

    /// Appends `data` in place along the first dimension.
    ///
    /// Every handle onto the dataset reads the new length afterwards.
    ///
    /// Supports numeric scalars, fixed byte arrays, and [`FixedAscii`](hdf5_pure_core::FixedAscii)
    /// strings through [`H5Element`]. Numeric datatypes must match exactly. Array dimensions
    /// and base types must match, with byte order ignored for one-byte fixed-point leaves.
    /// Fixed ASCII strings require null-padded ASCII storage of the same width. The writer
    /// preserves the stored datatype and checks compatibility even for empty input.
    ///
    /// The file must have been opened for writing with `File::open_rw`.
    /// A read-only file returns
    /// [`Error::ReadOnly`]. The target must be chunked and rank one, with either an unlimited
    /// Extensible Array index or a finite Single Chunk or Fixed Array index. A Single Chunk maximum
    /// must fit within one chunk. Both finite paths require a nonzero stored reference count on
    /// the dataset's object header and header, index, and affected chunk ranges that lie within
    /// EOF and do not overlap one another, the superblock, the superblock extension, persisted
    /// free-space manager blocks, or session free space.
    /// An unsupported target returns [`Error::AppendInPlaceUnsupported`], or
    /// [`Error::AppendUnsupported`] when finite-index inspection rejects the stored reference count
    /// or a local metadata overlap. A missing path returns
    /// [`Error::Format`] with [`FormatError::PathNotFound`], and a header message
    /// that does not read or parse returns [`Error::Format`] with the failure the
    /// read or the parse produced.
    ///
    /// An eligible empty Extensible Array dataset may have an undefined index-header address.
    /// The first nonempty
    /// write initializes the index with the layout's creation parameters. The writer publishes
    /// ownership and EOF for the complete header and index block before linking the header from
    /// the layout message. Empty appends leave index and element storage unallocated.
    ///
    /// For unfiltered storage and lossless filters, the current and appended lengths may be
    /// unaligned. The writer decodes a partial tail, extends it, and places the replacement
    /// separately from its predecessor. It covers the payload with the superblock's recorded EOF
    /// before publishing the new index record. After confirming the record and its ordering
    /// barrier, the editor retires the predecessor's complete stored allocation. Reuse follows
    /// the file-space strategy, threshold, and PAGE class rules.
    /// Under [`FileSpaceStrategy::Aggr`] and [`FileSpaceStrategy::None`], the editor discards freed
    /// extents.
    ///
    /// A partial tail stored under lossy filters (ZFP or float D-scale scale-offset) cannot
    /// grow through this call, because re-encoding it could change committed values. Use
    /// [`append_with_options`](Self::append_with_options) to permit such a rewrite. Under
    /// [`PartialEdgeFiltering::Skip`], partial tails stay
    /// unfiltered and can grow. With a lossy pipeline, the writer filters a tail when it
    /// becomes complete, after publishing the new extent. The editor retires the original
    /// allocation after confirming its raw replacement, and the intermediate raw allocation after
    /// confirming the final filtered record. An interruption between those updates can leave the
    /// completed chunk unfiltered.
    ///
    /// An absent trailing chunk in an Extensible Array requires a chunk-aligned starting length
    /// or [`append_staged`](Self::append_staged). For absent finite-index chunks, the writer fills
    /// the existing prefix from the dataset's fill value. An append beyond a finite
    /// maximum is rejected before writing any part of that call.
    ///
    /// With ordinary write buffering, the writer preserves publication order under either
    /// [`SyncPolicy`]. Under the default [`SyncPolicy::Always`], the writer forces writes to
    /// durable storage at each barrier. Under [`SyncPolicy::OnClose`], the writer defers power-loss
    /// durability until [`File::sync`] or clean session closure. The writer also drains explicit
    /// page buffers at allocation and reference publication boundaries.
    ///
    /// For extensible chunked datasets whose version 2 object header was emitted or rewritten by
    /// this crate, the writer places the dataspace dimension fields and trailing chunk checksum
    /// within one 512-byte physical sector, so the final extent write stays within one sector.
    /// Other metadata writes, version 1 object headers, and headers laid out by external writers
    /// remain exposed to torn physical metadata writes.
    ///
    /// A **SWMR** writer (`File::open_swmr_writer`) requires an unfiltered Extensible Array and
    /// chunk-aligned extents. It appends at end-of-file and leaves published chunks unchanged
    /// while concurrent readers may access them.
    ///
    /// The editor tries reusable free space before extending the file. In a persistent session,
    /// it writes provisional content before publishing replacement free-space managers that
    /// exclude the complete allocations. It completes ownership publication before linking
    /// references. Unissued intervals remain recorded under the configured threshold policy,
    /// including reusable PAGE tails. An interruption after ownership publication can leave
    /// actual allocations unreferenced.
    ///
    /// Under either [`SyncPolicy`], the editor makes eligible retired storage reusable during the
    /// session immediately. For persistent files, the editor publishes remaining free-space manager
    /// changes during [`File::commit`] or clean session closure, even when EOF is unchanged. Call
    /// [`File::commit`] before [`File::sync`] to include pending manager updates in an explicit
    /// synchronization. The editor retains confirmed retirements if a later phase fails. After
    /// uncertain publication, the editor withholds possibly referenced allocations and may defer
    /// manager cleanup.
    ///
    /// A handle reached by object reference ([`dereference`](Self::dereference))
    /// has no resolvable path, so it names its dataset by the object-header
    /// address it was reached through and can append like any other — until the
    /// session stages or commits an edit. A commit can move that header, and the
    /// bytes it vacates still parse as the dataset they were, so an append
    /// against the old address would land in a header nothing points at. Rather
    /// than do that silently, such an append is refused once edits are staged or
    /// a commit has run; re-open the dataset by path to keep appending. A
    /// path-named handle is unaffected, because the path is resolved afresh every
    /// time.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, [`Error::AppendInPlaceUnsupported`]
    /// if the dataset or input is unsupported or conflicts with staged edits, or
    /// [`Error::AppendUnsupported`] if finite-index inspection rejects the stored reference count
    /// or a local metadata overlap. Returns
    /// [`Error::SwmrAppendUnsupported`] for filtered or unaligned SWMR appends. Propagates
    /// metadata, allocation, encoding, and I/O errors. Returns
    /// [`Error::InvalidSpaceOwnershipExtent`] if identified storage overlaps or exceeds the logical
    /// end of file.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    ///
    /// # Performance
    ///
    /// For byte-array input, the writer borrows the flattened slice and allocates buffers for
    /// chunk encoding and storage. Bounded sessions limit the full-chunk portion of each
    /// batch, allowing at least one chunk and space to complete an existing partial tail.
    /// ASCII and numeric inputs are encoded into a temporary buffer per batch.
    /// For finite-index appends, the editor checks only the target dataset's object header,
    /// index, and affected chunks locally without walking the file. The writer retains one logical chunk
    /// for Single Chunk appends and the prepared batch chunks for Fixed Arrays. When completing an
    /// unfiltered edge under lossy filters, it retains an additional encoded version.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FixedAscii, MaxExtent};
    /// use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("fixed.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("bytes")
    ///     .with_data(&[[0u8, 255]])
    ///     .with_maxshape(&[MaxExtent::unlimited()])
    ///     .with_chunks(&[4]);
    /// builder.create_dataset("labels")
    ///     .with_data(&[FixedAscii::<4>::new("ab")?])
    ///     .with_maxshape(&[MaxExtent::unlimited()])
    ///     .with_chunks(&[4]);
    /// builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// file.dataset("bytes")?.append(&[[128u8, 42]])?;
    /// file.dataset("labels")?.append(&[FixedAscii::<4>::new("xyz")?])?;
    /// assert_eq!(file.dataset("bytes")?.read::<[u8; 2]>()?, [[0, 255], [128, 42]]);
    /// let labels = file.dataset("labels")?.read::<FixedAscii<4>>()?;
    /// assert_eq!(labels, [FixedAscii::new("ab")?, FixedAscii::new("xyz")?]);
    /// drop(file);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Appending within a finite Single Chunk maximum:
    ///
    /// ```
    /// use hdf5_pure_core::MaxExtent;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("finite.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("d")
    ///     .with_data(&[1])
    ///     .with_maxshape(&[MaxExtent::fixed(4)?])
    ///     .with_chunks(&[4]);
    /// builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let mut dataset = file.dataset("d")?;
    /// dataset.append(&[2_i32, 3, 4])?;
    /// assert_eq!(dataset.read::<i32>()?, [1, 2, 3, 4]);
    /// assert!(matches!(dataset.append(&[5_i32]),
    ///     Err(Error::AppendInPlaceUnsupported(
    ///         "append exceeds the dataset's maximum first dimension"
    ///     ))
    /// ));
    /// assert_eq!(dataset.shape()?, [4]);
    /// drop(dataset);
    /// file.close()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Growing across chunk boundaries within a finite Fixed Array maximum:
    ///
    /// ```
    /// use hdf5_pure_core::MaxExtent;
    /// use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("fixed-array.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("d")
    ///     .with_data(&[1])
    ///     .with_maxshape(&[MaxExtent::fixed(12)?])
    ///     .with_chunks(&[4]);
    /// builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let mut dataset = file.dataset("d")?;
    /// dataset.append(&[2_i32, 3, 4, 5, 6, 7, 8])?;
    /// let mut appender = dataset.buffered_appender()?;
    /// appender.append(&[9_i32, 10, 11, 12])?;
    /// appender.finish()?;
    /// assert_eq!(dataset.read::<i32>()?, (1..=12).collect::<Vec<i32>>());
    /// drop(dataset);
    /// file.close()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn append<T: H5Element>(&mut self, data: &[T]) -> Result<(), Error> {
        self.append_with_options(AppendOptions::new(), data)
    }

    /// Appends `data` in place using the policy in `options`.
    ///
    /// The file, dataset, and datatype requirements match [`append`](Self::append).
    /// [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow) permits growing a
    /// partial tail stored under lossy filters, with the additional quantization error
    /// described by [`LossyTailReencoding`](crate::LossyTailReencoding).
    ///
    /// During such a rewrite, the writer publishes the replacement chunk's index record
    /// before the new extent. An interrupted append can therefore leave re-quantized tail
    /// values visible at the old length. Both extents remain readable, but the old values
    /// are not preserved atomically with the length. Other append restrictions apply,
    /// including the rejection of filtered SWMR appends.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, [`Error::AppendInPlaceUnsupported`]
    /// if the dataset or input is unsupported, lossy-tail re-encoding is forbidden, or the
    /// append conflicts with staged edits, or [`Error::AppendUnsupported`] if finite-index
    /// inspection rejects the stored reference count or a local metadata overlap. Returns
    /// [`Error::SwmrAppendUnsupported`] for filtered or unaligned SWMR appends. Propagates
    /// metadata, allocation, encoding, and I/O errors. Returns
    /// [`Error::InvalidSpaceOwnershipExtent`] as [`append`](Self::append) does.
    pub fn append_with_options<T: H5Element>(
        &mut self,
        options: AppendOptions,
        data: &[T],
    ) -> Result<(), Error> {
        let g = self.append_geometry()?;
        if let Some(encoded) = T::borrowed_encoding(data) {
            let (bytes, datatype) = encoded?;
            let target = self.append_target()?;
            return self.file.with_engine_mut(Change::InPlace, |engine| {
                engine.append_inplace_bytes(target, options, Some(&datatype), bytes)
            });
        }
        self.append_batches(g, options, data.len() as u64, |b, r| {
            b.append(&data[r]);
        })
    }

    /// Appends raw little-endian element bytes in place.
    ///
    /// Uses [`AppendOptions::new`]. Prefer [`append`](Self::append) when the element type is
    /// known. See [`append_raw_with_options`](Self::append_raw_with_options) for the byte
    /// requirements and errors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only. Other errors are described by
    /// [`append_raw_with_options`](Self::append_raw_with_options).
    pub fn append_raw(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.append_raw_with_options(AppendOptions::new(), bytes)
    }

    /// Appends raw little-endian element bytes using the policy in `options`.
    ///
    /// The byte length must be a multiple of the dataset's element size. Numeric fields must
    /// be little-endian, except one-byte integers, whose byte order is immaterial.
    /// Variable-length and reference datatypes are unsupported. The file requirements,
    /// lossy-tail policy, and interruption behavior match
    /// [`append_with_options`](Self::append_with_options).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, [`Error::AppendInPlaceUnsupported`]
    /// if the bytes, datatype, or dataset are unsupported, lossy-tail re-encoding is forbidden, or
    /// the append conflicts with staged edits, or [`Error::AppendUnsupported`] if finite-index
    /// inspection rejects the stored reference count or a local metadata overlap. Returns
    /// [`Error::SwmrAppendUnsupported`] for filtered or unaligned SWMR appends. Propagates
    /// metadata, allocation, encoding, and I/O errors. Returns
    /// [`Error::InvalidSpaceOwnershipExtent`] as [`append`](Self::append) does.
    pub fn append_raw_with_options(
        &mut self,
        options: AppendOptions,
        bytes: &[u8],
    ) -> Result<(), Error> {
        let g = self.append_geometry()?;
        let es = g.element_size;
        // Whole-element length is checked before any batch applies, so the
        // refusal is atomic (the per-batch validation would only reject the
        // final, short batch after earlier ones had durably committed).
        if bytes.len() % es != 0 {
            return Err(Error::AppendInPlaceUnsupported(
                "appended byte length is not a whole number of elements",
            ));
        }
        let total = (bytes.len() / es) as u64;
        self.append_batches(g, options, total, |b, r| {
            b.append_raw(&bytes[r.start * es.get()..r.end * es.get()]);
        })
    }

    /// How an append names this dataset to the session: by path when the handle
    /// has one, so the session can check the target against its own staged
    /// edits, and otherwise by the object-header address the handle was reached
    /// through — which is what lets a handle obtained by object reference append
    /// at all.
    fn append_target(&self) -> Result<AppendTarget<'_>, Error> {
        Ok(match &self.path {
            Some(path) => AppendTarget::Path(path),
            None => AppendTarget::Header(ObjectId::new(PhysicalAddress::new(
                self.resolved()?.at.address,
            ))),
        })
    }

    /// Creates a buffered appender with [`AppendOptions::new`].
    ///
    /// Elements stay in memory until an automatic write or an explicit flush. The default
    /// rejects an existing filtered lossy partial tail and partial flushes that would leave
    /// one. [`buffered_appender_with_options`](Self::buffered_appender_with_options) permits
    /// explicitly allowing lossy-tail re-encoding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only. Other errors are described by
    /// [`buffered_appender_with_options`](Self::buffered_appender_with_options).
    pub fn buffered_appender(&mut self) -> Result<BufferedAppender<'_>, Error> {
        self.buffered_appender_with_options(AppendOptions::new())
    }

    /// Creates a buffered appender whose writes use `options` for its lifetime.
    ///
    /// The file and dataset requirements match [`append`](Self::append), and SWMR sessions
    /// are rejected. A SWMR writer appends whole chunks with [`append`](Self::append).
    /// [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow) permits growing filtered
    /// lossy partial tails and repeated partial flushes. Rewrites can add quantization error to
    /// previously published tail values, with the interruption behavior described by
    /// [`append_with_options`](Self::append_with_options).
    ///
    /// The policy applies to automatic writes, [`flush`](BufferedAppender::flush),
    /// [`finish`](BufferedAppender::finish), and drop. It is not stored in the file or applied
    /// to other append calls, including calls made after reopening the file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, [`Error::SwmrAppendUnsupported`]
    /// if it is a SWMR session, [`Error::AppendInPlaceUnsupported`] if the file or dataset is
    /// unsupported or a filtered lossy partial tail requires re-encoding without permission, or
    /// [`Error::AppendUnsupported`] if finite-index inspection rejects the stored reference count
    /// or a local metadata overlap.
    /// Returns [`Error::EditUnsupported`] if another appender conflicts with this one.
    /// Propagates file-state and metadata errors.
    pub fn buffered_appender_with_options(
        &mut self,
        options: AppendOptions,
    ) -> Result<BufferedAppender<'_>, Error> {
        BufferedAppender::new(self, options)
    }

    /// Consumes the dataset and buffers appends with [`AppendOptions::new`].
    ///
    /// The owned dataset retains the editing session after the original [`File`] is dropped.
    /// The default policy rejects an existing filtered lossy partial tail and partial flushes
    /// that would leave one. See [`OwnedBufferedAppender`] for buffering and recovery.
    ///
    /// # Errors
    ///
    /// Returns the errors described by
    /// [`into_buffered_appender_with_options`](Self::into_buffered_appender_with_options).
    pub fn into_buffered_appender(self) -> Result<OwnedBufferedAppender, Error> {
        self.into_buffered_appender_with_options(AppendOptions::new())
    }

    /// Consumes the dataset and buffers appends under a captured policy.
    ///
    /// The file and dataset requirements match
    /// [`buffered_appender_with_options`](Self::buffered_appender_with_options).
    /// The supplied [`AppendOptions`] apply to
    /// automatic writes, [`flush`](OwnedBufferedAppender::flush),
    /// [`finish`](OwnedBufferedAppender::finish), and drop. They are not stored in the file
    /// or applied to other append calls. The owned dataset retains the editing session after
    /// the original [`File`] is dropped. Explicitly closing the file closes that session.
    ///
    /// [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow) permits growing
    /// filtered lossy partial tails and repeated partial flushes, with the quantization and
    /// interruption behavior described by [`append_with_options`](Self::append_with_options).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, [`Error::SwmrAppendUnsupported`]
    /// if it is a SWMR session, [`Error::AppendInPlaceUnsupported`] if the file or dataset is
    /// unsupported or a filtered lossy partial tail requires re-encoding without permission, or
    /// [`Error::AppendUnsupported`] if finite-index inspection rejects the stored reference count
    /// or a local metadata overlap.
    /// Returns [`Error::EditUnsupported`] if another appender conflicts with this one.
    /// Propagates file-state and metadata errors. The dataset is consumed even on error.
    pub fn into_buffered_appender_with_options(
        self,
        options: AppendOptions,
    ) -> Result<OwnedBufferedAppender, Error> {
        OwnedBufferedAppender::new(self, options)
    }

    /// Applies the session's live mutation gate to appender operations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if the appender's session is closed, or [`Error::ReadOnly`]
    /// if the file has no editing session. Returns [`Error::AllocationPublicationUncertain`] if
    /// an earlier editing outcome is uncertain, or [`FormatError::Internal`] if an allocation
    /// batch remains provisional.
    pub(crate) fn check_appender_mutable(&self) -> Result<(), Error> {
        if self.file.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        self.file.backend.read_with(|slot| {
            self.file.check_mutable(false)?;
            let Some(Backend::Edit(engine)) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            engine.check_append_publication()
        })
    }

    /// Register a live `BufferedAppender` on this dataset with the session, so a
    /// staged edit that would stop it from flushing is refused at the call that
    /// creates the conflict rather than in the appender's `Drop`.
    pub(crate) fn claim_for_appender(&self) -> Result<u64, Error> {
        if self.file.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        self.file.backend.write_with(|slot| {
            self.file.check_mutable(false)?;
            let Some(Backend::Edit(engine)) = slot.as_open_mut() else {
                return Err(Error::FileClosed);
            };
            engine.claim_for_appender(self.path.as_ref())
        })
    }

    /// Release the claim taken by [`claim_for_appender`](Self::claim_for_appender).
    pub(crate) fn release_appender_claim(&self, token: u64) {
        if self.file.backend_kind != BackendKind::Edit {
            return;
        }
        self.file.backend.write_with(|slot| {
            if let Some(Backend::Edit(engine)) = slot.as_open_mut() {
                engine.release_appender_claim(token);
            }
        });
    }

    /// Whether this dataset's session is the SWMR writer, whose append rules are
    /// a strict subset of the ordinary ones. `false` for a read-only file, which
    /// has no session to ask.
    pub(crate) fn session_is_swmr(&self) -> bool {
        self.file.swmr_write
    }

    /// Immediate in-place append of an already-gathered builder, used by
    /// [`BufferedAppender`], whose bytes are materialized in its buffer before
    /// it decides how many of them to write. `append_batches` exists for the
    /// opposite case — a caller whose bytes are cheaper to build per batch — so
    /// this hands the engine one builder and lets it batch the plan.
    pub(crate) fn append_prebuilt(&mut self, b: &AppendBuilder) -> Result<(), Error> {
        let target = self.append_target()?;
        self.file.with_engine_mut(Change::InPlace, |engine| {
            engine.append_inplace_gathered(target, b)
        })
    }

    /// Fetch (locating on first use) this dataset's append geometry from the
    /// write session, which also applies every refusal that does not depend on
    /// the bytes being appended.
    pub(crate) fn append_geometry(&self) -> Result<AppendGeometry, Error> {
        // An in-place append rewrites bytes where they stand, and a dataset this
        // session has only staged has none. Refused here rather than deep in the
        // engine, so `append`, `append_raw` and `buffered_appender` all say the
        // same thing.
        self.refuse_if_pending()?;
        let target = self.append_target()?;
        if self.file.backend_kind != BackendKind::Edit {
            return Err(Error::ReadOnly);
        }
        if let Some(geometry) = self.file.backend.read_with(|slot| {
            self.file.check_mutable(false)?;
            let Some(Backend::Edit(engine)) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            engine.cached_append_geometry(target)
        })? {
            return Ok(geometry);
        }
        self.file
            .with_engine_mut(Change::Nothing, |engine| engine.append_geometry(target))
    }

    /// Appends data in place batch by batch.
    ///
    /// Splits the call into aligned batches, filling any trailing partial chunk first and then
    /// writing whole-chunk batches under the session's byte budget. `fill` builds each batch's
    /// bytes on demand so peak memory stays bounded by one batch. SWMR writer sessions disable
    /// batching and publish the whole call in one step.
    ///
    /// Every predictable refusal (wrong datatype, ineligible dataset) is raised
    /// before the first batch is applied. The cached header and chunk cache are
    /// then refreshed so later reads on this handle observe the new length. A
    /// filtered dataset sitting on a partial trailing chunk is grown by the
    /// first batch, which re-encodes that chunk into a fresh allocation and
    /// leaves every later batch starting on a boundary.
    fn append_batches(
        &mut self,
        AppendGeometry {
            chunk_elems,
            element_size: _,
            current_dim: mut dim,
            maximum,
            lossy_filters: _,
            full_batch_elems,
        }: AppendGeometry,
        options: AppendOptions,
        total_elems: u64,
        fill: impl Fn(&mut AppendBuilder, Range<usize>),
    ) -> Result<(), Error> {
        let end = dim
            .checked_add(total_elems)
            .ok_or(Error::AppendInPlaceUnsupported(
                "append would overflow the dataset dimension",
            ))?;
        if let Some(maximum) = maximum.size()
            && end > maximum
        {
            return Err(Error::AppendInPlaceUnsupported(
                "append exceeds the dataset's maximum first dimension",
            ));
        }
        // Worked out once for the whole call: every batch names the same
        // dataset, and an in-place append does not move it.
        let target = self.append_target()?;
        let mut done = 0u64;
        loop {
            // An empty append still runs one (empty) engine call, so datatype
            // validation happens whether or not there are elements.
            let to_boundary = (chunk_elems - dim % chunk_elems) % chunk_elems;
            let take = (total_elems - done).min(to_boundary.saturating_add(full_batch_elems));
            let mut b = AppendBuilder::with_options(options);
            fill(&mut b, done.to_usize()?..(done + take).to_usize()?);
            if let Some(error) = b.take_error() {
                return Err(error.into());
            }
            self.file.with_engine_mut(Change::InPlace, |engine| {
                engine.append_inplace_gathered(target, &b)
            })?;
            dim += take;
            done += take;
            if done >= total_elems {
                break;
            }
        }
        Ok(())
    }

    /// Stages an overwrite of this dataset's values for the next [`File::commit`].
    ///
    /// Preserves the dataset's existing scalar, one-dimensional, or multidimensional shape, using
    /// the grown length when a rank-1 dataset has pending [`append_staged`](Self::append_staged)
    /// edits, and interprets `data` in row-major order. The element count must match that shape,
    /// and `T`'s datatype must match the on-disk dataset (checked at [`File::commit`]). This call
    /// rejects element-count mismatches and null dataspaces before staging, leaving earlier staged
    /// edits intact, and the overwrite is discarded if every handle to the file is dropped before
    /// [`File::commit`]. Unlike [`append`](Self::append) (immediate), this is a staged edit
    /// applied on [`File::commit`].
    ///
    /// On [`File::commit`], a same-length contiguous overwrite writes directly into the existing
    /// data allocation, whereas mismatched-length contiguous and chunked overwrites allocate new
    /// storage (new chunks and a new chunk index for chunked datasets) and update the layout
    /// message, and compact overwrites rewrite the inline layout message. Over version 1 or
    /// version 2 object headers whose chunk 0 is large enough for an Object Header Continuation
    /// message, the commit updates the dataset header at its existing address without rebuilding
    /// ancestor groups, and relocates only undersized single-link headers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, [`Error::NotCommitted`] if this dataset was staged and not yet
    /// committed, [`Error::CreationDiscarded`] if its staged creation was discarded,
    /// [`Error::EditUnsupported`] if the dataset has a null dataspace, uses external storage, or
    /// overlaps a live [`BufferedAppender`], or [`Error::Format`] if `data`'s length disagrees
    /// with the dataset's shape ([`FormatError::LogicalShapeDataMismatch`]), `T`'s datatype is
    /// invalid, or reading the dataset's dataspace fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("matrix.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("grid")
    ///     .with_data(&[1_i32, 2, 3, 4])
    ///     .with_shape(&[2, 2]);
    /// builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// let mut grid = file.dataset("grid")?;
    /// grid.write(&[10_i32, 20, 30, 40])?;
    /// file.commit()?;
    /// drop(grid);
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// let ds = reopened.dataset("grid")?;
    /// assert_eq!(ds.shape()?, vec![2, 2]);
    /// assert_eq!(ds.read::<i32>()?, vec![10, 20, 30, 40]);
    /// # drop(ds);
    /// # reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn write<T: H5Element>(&mut self, data: &[T]) -> Result<(), Error> {
        // Build off the lock, as `write_staged` does: `write_into` is trait
        // code reached with no lock held, keeping both paths identical.
        self.check_staged_edit()?;
        let dataspace = self.dataspace()?;
        let mut builder = DatasetBuilder::new("");
        T::write_into(&mut builder, data);
        self.with_session_mut(|session, path| {
            session.stage_dataset_write_preserving_shape(path, &dataspace, builder)
        })
    }

    /// Stages an overwrite of this dataset's values through a [`DatasetBuilder`] for
    /// [`File::commit`].
    ///
    /// This method is the builder-level counterpart of [`write`](Self::write). It accepts a shape
    /// through [`with_shape`](DatasetBuilder::with_shape) and supports element forms that
    /// [`write`](Self::write) does not take directly, such as compound values, complex values,
    /// variable-length strings, object references, or raw byte slices under an explicit datatype.
    ///
    /// The replacement shape and datatype must match the on-disk dataset, except
    /// that byte order is ignored for one-byte fixed-point types, including nested
    /// base and member types. [`File::commit`] returns [`Error::EditUnsupported`]
    /// if the datatype is incompatible or the shape differs.
    ///
    /// On [`File::commit`], a same-length contiguous overwrite writes directly into the existing
    /// allocation, while mismatched-length contiguous and chunked overwrites write new storage
    /// (new chunks and a new chunk index for chunked datasets) and update the layout message, and
    /// compact overwrites rewrite the inline layout message. Over version 1 or version 2 object
    /// headers whose chunk 0 is large enough for an Object Header Continuation message, the commit
    /// updates the dataset header at its existing address, supporting multiple hard links and
    /// keeping stored object references valid, and relocates only undersized single-link headers.
    ///
    /// This overwrites element bytes and nothing else, so a builder asking for
    /// more than that is rejected by this call before anything is staged:
    /// chunking, filters, an extensible shape,
    /// a [`PartialEdgeFiltering`] policy, an attribute, a committed datatype, a fill
    /// value, a fill time, and [`with_path_references`](DatasetBuilder::with_path_references), whose
    /// element bytes are placeholder addresses only a newly created dataset can
    /// resolve. Set those when the dataset is created.
    ///
    /// [`with_vlen_strings`](DatasetBuilder::with_vlen_strings) and
    /// [`with_vlen_ascii_strings`](DatasetBuilder::with_vlen_ascii_strings) are allowed:
    /// overwriting a variable-length-string dataset places a fresh global heap collection for the
    /// new strings and resolves the staged element references against it. Overwriting the same
    /// dataset again reclaims the collection the previous overwrite placed, so rotating its
    /// strings in a session does not grow the file without bound. An overwrite does not reclaim
    /// the collections the dataset held when the session opened: a collection can be shared
    /// between objects, and only this session's own placements are known not to be, so `repack`
    /// is what recovers those.
    ///
    /// The reference restriction is on the builder, not on the datatype it produces:
    /// such a dataset can still be overwritten by supplying element bytes that
    /// need no resolving, with
    /// [`with_reference_data`](DatasetBuilder::with_reference_data) or
    /// [`with_raw_data`](DatasetBuilder::with_raw_data). An object reference
    /// supplied that way is screened at `commit` by address against both what
    /// the same commit deletes and what it moves elsewhere, so it cannot be
    /// left naming storage the commit is vacating. Co-edited objects on the
    /// fixed-header path stay at their existing addresses.
    ///
    /// The closure configures a standalone builder, not the file, so it may read
    /// the same [`File`]. Nothing it stages resolves until [`File::commit`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only or the handle has no path,
    /// [`Error::FileClosed`] if the file has been closed, [`Error::SwmrStagedUnsupported`] if the
    /// file is a SWMR writer, [`Error::NotCommitted`] if this dataset was staged and not yet
    /// committed, [`Error::CreationDiscarded`] if its staged creation was discarded, or
    /// [`Error::EditUnsupported`] if the dataset uses external storage, overlaps a live
    /// [`BufferedAppender`], or if `build` sets an unsupported option. Returns [`Error::Format`]
    /// with [`FormatError::DatasetReferenceTargetMismatch`] if `build` stages path references at
    /// positions other than those of the object references in the datatype it sets, or
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] if `build` stages variable-length
    /// strings and then sets a datatype that does not fit them.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("counters.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.create_dataset("ticks").with_data(&[0_u16, 0, 0]);
    /// # builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// let mut ds = file.dataset("ticks")?;
    /// // Keep the dataset's own datatype and supply the replacement bytes it
    /// // describes: three little-endian 16-bit elements here.
    /// let dt = ds.datatype()?;
    /// ds.write_staged(|b| {
    ///     b.with_raw_data(dt, vec![1, 0, 2, 0, 3, 0], 3);
    /// })?;
    /// file.commit()?;
    /// drop(ds);
    /// file.close()?;
    /// assert_eq!(File::open(&path)?.dataset("ticks")?.read::<u16>()?, vec![1, 2, 3]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn write_staged(&mut self, build: impl FnOnce(&mut DatasetBuilder)) -> Result<(), Error> {
        // Report a read-only, sealed, or unaddressable dataset before running the
        // closure, then run it with no lock held; `stage_dataset_write` names the
        // builder from the dataset's path (issue #200).
        self.check_staged_edit()?;
        let mut builder = DatasetBuilder::new("");
        build(&mut builder);
        self.with_session_mut(|session, path| session.stage_dataset_write(path, builder))
    }

    /// Stages an append to this dataset for publication by [`File::commit`].
    ///
    /// Rebuilds the chunk index on commit, including indexes whose storage is unallocated.
    /// Supports single-chunk, Fixed Array, Extensible Array, and version 1 B-tree indexes. With a
    /// version 1 B-tree, the committed length must be a multiple of the chunk length unless the
    /// same commit also overwrites the dataset.
    /// An append that grows a partial tail stored under lossy filters (ZFP or float D-scale
    /// scale-offset) is rejected before any changes are staged. Use
    /// [`append_staged_with_options`](Self::append_staged_with_options) to permit it. Under
    /// [`PartialEdgeFiltering::Skip`], partial tails stay
    /// unfiltered and can grow. With a lossy pipeline, the writer filters a tail when complete.
    /// Configure the appended elements through `build` on the
    /// [`AppendBuilder`]; repeated calls within the builder concatenate in
    /// order. A committed dataset must be rank 1, chunked, and use a supported index and a
    /// re-encodable filter pipeline. Growth must fit its maximum first dimension, which may be
    /// finite or unlimited. [`File::commit`] returns [`Error::AppendUnsupported`] if these
    /// requirements are not met.
    ///
    /// Over version 1 or version 2 object headers whose chunk 0 is large enough for an Object
    /// Header Continuation message, [`File::commit`] writes new and rewritten partial-tail chunks
    /// and the rebuilt chunk index, updates the dataspace and layout messages at the dataset's
    /// existing header address, and reclaims superseded index blocks and
    /// replaced partial tail chunks, supporting multiple hard links and keeping stored object
    /// references valid. Undersized single-link version 1 or version 2 headers relocate only the
    /// dataset header and repoint its parent link, while undersized headers with multiple hard
    /// links return [`Error::EditUnsupported`]. Reuse follows the file-space strategy and
    /// retention threshold.
    ///
    /// The file must have been opened with `File::open_rw`, else
    /// [`Error::ReadOnly`].
    /// The closure configures a standalone builder, not the file, so it may read
    /// the same [`File`]; nothing it stages resolves until [`File::commit`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, or [`Error::AppendUnsupported`]
    /// if growing the partial tail would re-encode lossy values. Propagates errors from
    /// resolving the dataset or checking for conflicting staged edits. [`File::commit`] reports
    /// unsupported storage geometry or growth beyond the maximum first dimension.
    ///
    /// Returns [`Error::CreationDiscarded`] and stages nothing if this dataset's staged creation
    /// is discarded before the elements are staged, as `build` can do.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::MaxExtent;
    /// use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("finite.h5");
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("values")
    ///     .with_data(&[1, 2])
    ///     .with_chunks(&[2])
    ///     .with_maxshape(&[MaxExtent::fixed(6)?]);
    /// builder.write(&path)?;
    ///
    /// let file = File::open_rw(&path)?;
    /// let mut values = file.dataset("values")?;
    /// values.append_staged(|append| {
    ///     append.append(&[3, 4]);
    /// })?;
    /// file.commit()?;
    /// assert_eq!(values.read::<i32>()?, [1, 2, 3, 4]);
    /// assert_eq!(values.maxshape()?, Some(vec![MaxExtent::fixed(6)?]));
    /// drop(values);
    /// file.close()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn append_staged(&mut self, build: impl FnOnce(&mut AppendBuilder)) -> Result<(), Error> {
        self.append_staged_with_options(AppendOptions::new(), build)
    }

    /// Stages an append with the policy in `options` for publication by [`File::commit`].
    ///
    /// The dataset requirements and builder semantics match
    /// [`append_staged`](Self::append_staged). The commit uses the supplied policy, including
    /// permission to re-encode a partial tail stored under lossy filters. Such a rewrite can
    /// change previously published values as described by
    /// [`LossyTailReencoding`](crate::LossyTailReencoding). Complete chunks preceding the
    /// tail retain their storage. The supplied policy does not affect later append calls.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file is read-only, or [`Error::AppendUnsupported`]
    /// if growing the partial tail requires lossy re-encoding that `options` rejects.
    /// Propagates errors from resolving the dataset or checking for conflicting staged edits.
    /// [`File::commit`] reports unsupported dataset geometry, datatypes, or filter pipelines.
    ///
    /// Returns [`Error::CreationDiscarded`] and stages nothing if this dataset's staged creation
    /// is discarded before the elements are staged, as `build` can do.
    pub fn append_staged_with_options(
        &mut self,
        options: AppendOptions,
        build: impl FnOnce(&mut AppendBuilder),
    ) -> Result<(), Error> {
        // A dataset *this handle* names and this session has not written has no
        // bytes to grow, so the elements are folded into the pending creation
        // instead (see the note above). `check_staged_edit` refuses that dataset,
        // so ask it only about one the file already holds; the file-mode and path
        // gates apply either way.
        //
        // The distinction is the handle's, not the path's: a handle onto the
        // object a staged creation *replaces* is not pending, and the session
        // refuses its append rather than growing the replacement under it.
        let pending = self.staged_meta()?.is_some();
        if pending {
            self.file.check_staged_writable()?;
        } else {
            self.check_staged_edit()?;
        }
        let mut builder = AppendBuilder::with_options(options);
        build(&mut builder);
        if let Some(error) = builder.take_error() {
            return Err(error.into());
        }
        let creation = self.creation;
        // Decided under the session lock, since `build` can commit the creation.
        self.with_session_mut(|session, path| {
            if creation.is_some_and(|id| session.creation_state(id) == CreationState::Staged) {
                session.stage_dataset_append_pending(path, &builder)
            } else {
                session.stage_dataset_append(path, builder)
            }
        })
    }

    /// Stages adding or updating an attribute on a committed dataset for the next [`File::commit`].
    ///
    /// Use [`remove_attr`](Self::remove_attr) to remove an attribute, or
    /// [`DatasetBuilder::set_attr`](crate::DatasetBuilder::set_attr) to attach attributes when
    /// staging a new dataset. Staged attribute edits are discarded if every handle to the file is
    /// dropped before [`File::commit`].
    ///
    /// Updates version 1 and version 2 object headers whose chunk 0 is large enough for an Object
    /// Header Continuation message at their existing addresses without relocating headers or
    /// rebuilding ancestor groups, supporting datasets with multiple
    /// hard links. Undersized single-link headers relocate only themselves and repoint their parent
    /// links, while undersized headers with multiple hard links return [`Error::EditUnsupported`].
    /// Compact and dense attribute storage follow the same threshold rules as [`Group::set_attr`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this dataset was staged and not yet committed,
    /// [`Error::CreationDiscarded`] if its staged creation was discarded, [`Error::ReadOnly`] if
    /// the file is read-only or the handle has no path, [`Error::FileClosed`] if the file has
    /// been closed, [`Error::SwmrStagedUnsupported`] if the file is a SWMR writer, or
    /// [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this dataset's path.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> Result<(), Error> {
        self.refuse_if_pending()?;
        self.with_session_mut(|session, path| session.set_dataset_attr(path, name, value))
    }

    /// Stages adding or updating an attribute on a committed dataset using the committed datatype
    /// at `path` for the next [`File::commit`].
    ///
    /// Use [`remove_attr`](Self::remove_attr) to remove an attribute. Staged attribute edits are
    /// discarded if every handle to the file is dropped before [`File::commit`].
    ///
    /// `path` is resolved from the file root on [`File::commit`], with an optional leading `/`,
    /// against committed datatypes already in the file or staged in the same commit. The datatype
    /// implied by `value` must match the committed datatype at `path`. Header updates,
    /// relocations, and storage transitions follow [`set_attr`](Self::set_attr), and target
    /// validation on [`File::commit`] follows [`Group::set_attr_committed`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this dataset was staged and not yet committed,
    /// [`Error::CreationDiscarded`] if its staged creation was discarded, [`Error::ReadOnly`] if
    /// the file is read-only or the handle has no path, [`Error::FileClosed`] if the file has
    /// been closed, [`Error::SwmrStagedUnsupported`] if the file is a SWMR writer,
    /// [`Error::Format`] with [`FormatError::InvalidLinkName`] if any component of `path` contains
    /// a NUL byte, or [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this
    /// dataset's path.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hdf5_pure_core::{AttrValue, Datatype};
    /// # use hdf5_pure_engine::{File, FileBuilder};
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("dataset-attr-committed.h5");
    /// # let mut builder = FileBuilder::new();
    /// # builder.commit_datatype("sample_t", Datatype::i32());
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let mut dataset = file.dataset("values")?;
    /// dataset.set_attr_committed("tag", AttrValue::I32(7), "sample_t")?;
    /// drop(dataset);
    /// file.commit()?;
    /// file.close()?;
    ///
    /// let reopened = File::open(&path)?;
    /// assert_eq!(
    ///     reopened.dataset("values")?.attr("tag")?.unwrap().value()?,
    ///     AttrValue::I32(7)
    /// );
    /// assert_eq!(reopened.root().named_datatype_references("sample_t")?, 2);
    /// reopened.close()?;
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn set_attr_committed(
        &mut self,
        name: &str,
        value: AttrValue,
        path: &str,
    ) -> Result<(), Error> {
        self.file.check_staged_writable()?;
        if self.path.is_none() {
            return Err(Error::ReadOnly);
        }
        self.refuse_if_pending()?;
        let target = ObjectPathBuf::parse(path)?;
        self.with_session_mut(|session, dataset_path| {
            session.set_dataset_attr_committed(dataset_path, name, value, target)
        })
    }

    /// Stages removing an attribute from a committed dataset for the next [`File::commit`].
    ///
    /// The attribute must exist after earlier staged attribute operations are applied. See
    /// [`set_attr`](Self::set_attr) for the file-mode, hard-link, and storage rules.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this dataset was staged and not yet committed,
    /// [`Error::CreationDiscarded`] if its staged creation was discarded, [`Error::ReadOnly`] if
    /// the file is read-only or the handle has no path, [`Error::FileClosed`] if the file has
    /// been closed, [`Error::SwmrStagedUnsupported`] if the file is a SWMR writer, or
    /// [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this dataset's path.
    pub fn remove_attr(&mut self, name: &str) -> Result<(), Error> {
        self.refuse_if_pending()?;
        self.with_session_mut(|session, path| session.remove_dataset_attr(path, name))
    }

    /// Gate a staged edit on this dataset *without* taking the session lock:
    /// the file must accept staged edits, this handle must have a resolvable
    /// path, and this dataset's elements must be ones the engine owns.
    ///
    /// The path check belongs here rather than only in
    /// [`with_session_mut`](Self::with_session_mut) so that every reason to
    /// refuse is reported *before* a user closure runs, not after. A handle
    /// reached by object reference ([`dereference`](Self::dereference)) has no
    /// path, and would otherwise have its closure run and its result discarded.
    ///
    /// This is the one gate every data-writing entry point shares — `write`,
    /// `write_staged`, `append_staged`, and the staged rewrite behind
    /// [`BufferedAppender`] — which is why the external-storage refusal is here
    /// and not on any one of them. Attribute edits do not come through here, and
    /// are unaffected: they change the object header, not the elements.
    fn check_staged_edit(&self) -> Result<(), Error> {
        self.file.check_staged_writable()?;
        if self.path.is_none() {
            return Err(Error::ReadOnly);
        }
        // Ahead of the external-storage question, which reads a header this
        // dataset does not have yet. `append_staged` is the one staged edit that
        // *is* supported on a pending dataset, and it re-admits itself below.
        self.refuse_if_pending()?;
        // The elements of an externally stored dataset are not in this file, and
        // the engine writes only this file. Its contiguous layout message records
        // no address, so a write took it for never-allocated storage, appended the
        // new bytes and pointed the layout at them — leaving the file with two
        // contradictory records of where the data lives, and the reference
        // library still reading the external files it had not touched. See
        // [`has_external_storage`](Self::has_external_storage).
        if self.has_external_storage()? {
            return Err(Error::EditUnsupported(
                "this dataset's elements live in external files, which this \
                 engine does not write; writing them into the HDF5 file would leave it disagreeing \
                 with the external files about where the data is\n\
                 HINT: delete the dataset and create it again in the same commit to replace it",
            ));
        }
        Ok(())
    }

    /// Runs `f` with the writable session and this dataset's path, after checking this handle's
    /// creation under the same lock. Returns [`Error::ReadOnly`] if the file is read-only or the
    /// handle has no resolvable path (reached by object reference), and
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded.
    fn with_session_mut<R>(
        &mut self,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let path = self.path.as_ref().ok_or(Error::ReadOnly)?;
        self.file.with_engine_mut(Change::Relocating, |session| {
            session.require_creation(path, self.creation)?;
            f(session, path)
        })
    }

    /// The effective raw chunk-cache configuration for this dataset.
    ///
    /// This reflects the per-dataset [`DatasetAccessProperties`] override when one
    /// was supplied to [`File::dataset_with_options`] /
    /// [`Group::dataset_with_options`], otherwise the file-wide default. It is
    /// the read-side analogue of HDF5's `H5Pget_chunk_cache`.
    pub const fn chunk_cache_config(&self) -> ChunkCacheConfig {
        self.chunk_cache_config
    }

    /// A point-in-time snapshot of this dataset handle's chunk-cache occupancy.
    ///
    /// Lets callers confirm a chunk-cache configuration (set with
    /// [`FileAccessProperties::with_chunk_cache`]) is taking effect: after a
    /// chunked read, an enabled cache reports a loaded index and retained
    /// chunks; a disabled one (or one over its budget) reports fewer or none.
    /// The cache is per-handle, though clones of one handle share it, so a freshly opened
    /// [`Dataset`] reports an empty snapshot until its first read. After [`File::close`], clears
    /// any retained chunks and reports zero occupancy.
    pub fn chunk_cache_stats(&self) -> ChunkCacheStats {
        if self.file.is_read_closed() {
            self.chunk_cache.clear();
            return self.chunk_cache.stats();
        }
        // Notice any edit first, which is what drops the chunks it invalidated.
        // A snapshot taken before that would count chunks no read will ever be
        // served, and this exists to say what the cache is holding *for* a read.
        // An unresolvable handle has no live cache to report, and an empty
        // snapshot is the truthful answer for one.
        self.resolved().ok();
        self.chunk_cache.stats()
    }

    /// Zero this handle's cumulative chunk-cache counters, leaving the retained
    /// index and chunks in place.
    ///
    /// [`ChunkCacheStats`]'s occupancy figures are unaffected — this resets what
    /// the cache has *done*, not what it is *holding* — so a caller can measure
    /// one read on a cache an earlier read already warmed. The cache is
    /// per-handle, though clones of one handle share it, so this resets the
    /// counters those clones report too.
    pub fn reset_chunk_cache_stats(&self) {
        if self.file.is_read_closed() {
            self.chunk_cache.clear();
            self.chunk_cache.reset_stats();
            return;
        }
        // Resolve first for the same reason [`Self::chunk_cache_stats`] does: an
        // edit drops the chunks it invalidated, and those belong in the
        // invalidation count of the window being reset, not the next one.
        self.resolved().ok();
        self.chunk_cache.reset_stats();
    }

    /// Returns the shape (dimensions) of the dataset.
    ///
    /// A dataset this session has staged and not yet committed answers from what
    /// was staged, which includes the elements
    /// [`append_staged`](Self::append_staged) has folded into it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingMessage`] if the object header has no Dataspace message, or
    /// [`Error::Format`] if the message is malformed.
    pub fn shape(&self) -> Result<Vec<u64>, Error> {
        if let Some(state) = self.current_state(self.file.content_revision())
            && let Some(dataspace) = state.kept_dataspace()
        {
            return Ok(dataspace.dimensions().to_vec());
        }
        self.resolve_shape()
    }

    /// Returns the dataset's maximum dimensions, when it is extensible.
    ///
    /// A dimension that grows without bound is [`MaxExtent::unlimited()`].
    /// Returns `Ok(None)` for a fixed-shape dataset: one with no
    /// maximum-dimensions record, and one whose record is the current shape.
    /// A dataset this session has staged and not yet committed reports what was
    /// staged.
    ///
    /// Together with [`is_chunked`](Self::is_chunked), [`chunk_shape`](Self::chunk_shape),
    /// and [`chunk_index`](Self::chunk_index), this lets a caller check whether a committed
    /// dataset can accept further appends. For committed datasets,
    /// [`Dataset::append_staged`](crate::Dataset::append_staged) and
    /// [`Dataset::append`](crate::Dataset::append) require a chunked dataset whose first
    /// maximum dimension accommodates the appended elements: an unlimited maximum for an
    /// extensible array, or a finite maximum large enough to contain the growth for a
    /// single chunk or fixed array. Staging an append on a pending creation can also
    /// extend a dataset without chunked storage (see [`append_staged`](Self::append_staged)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the dataspace message cannot be parsed, and
    /// [`Error::StaleHandle`] for a handle an object reference produced once a
    /// commit has run under it.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::MaxExtent;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("maxshape.h5");
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("series")
    ///     .with_data(&[1, 2])
    ///     .with_chunks(&[2])
    ///     .with_maxshape(&[MaxExtent::fixed(10)?]);
    /// builder.write(&path)?;
    ///
    /// let file = File::open(&path)?;
    /// let dataset = file.dataset("series")?;
    /// assert_eq!(dataset.maxshape()?, Some(vec![MaxExtent::fixed(10)?]));
    /// drop(dataset);
    /// drop(file);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn maxshape(&self) -> Result<Option<Vec<MaxExtent>>, Error> {
        if let Some(state) = self.current_state(self.file.content_revision())
            && let Some(dataspace) = state.kept_dataspace()
        {
            return Ok(dataspace
                .extensible_max_dimensions()
                .map(<[MaxExtent]>::to_vec));
        }
        self.resolve_maxshape()
    }

    /// Returns whether the dataset uses chunked storage.
    ///
    /// Filtered datasets are always chunked. Returns `false` when the layout cannot be read or is
    /// not chunked. A staged dataset returns the storage its builder selected.
    pub fn is_chunked(&self) -> bool {
        self.with_messages_or_staged(
            |meta| Ok(meta.chunked.is_some()),
            |messages| {
                Ok(matches!(
                    messages.data_layout()?,
                    DataLayout::Chunked { .. }
                ))
            },
        )
        .unwrap_or(false)
    }

    /// Returns the dataset's chunk dimensions, one per rank, or `Ok(None)` if not chunked.
    ///
    /// Strips the trailing element-size dimension from the on-disk layout so the returned vector
    /// aligns with [`shape`](Self::shape) and [`maxshape`](Self::maxshape). For a staged dataset,
    /// returns the resolved chunk dimensions configured on its builder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the data-layout message or dataspace cannot be parsed.
    /// Propagates errors from resolving the dataset or reading its metadata.
    pub fn chunk_shape(&self) -> Result<Option<Vec<u64>>, Error> {
        self.with_messages_or_staged(
            |meta| Ok(meta.chunked.map(|chunked| chunked.chunk_shape)),
            |messages| {
                let DataLayout::Chunked {
                    chunk_dimensions, ..
                } = messages.data_layout()?
                else {
                    return Ok(None);
                };
                Ok(strip_element_dimension(
                    &chunk_dimensions,
                    messages.dataspace()?,
                ))
            },
        )
    }

    /// Returns the filter identifiers in application order.
    ///
    /// Returns an empty vector for an unfiltered dataset. For a staged dataset, returns the
    /// identifiers requested by its builder. Reads the pipeline message and filter identifiers
    /// without decoding chunk data or validating filter client data. Use
    /// [`filter_pipeline`](Self::filter_pipeline) to inspect and validate recorded filter
    /// parameters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the filter pipeline message is invalid or a filter identifier
    /// is zero. Propagates errors from resolving the dataset, reading its metadata, or parsing
    /// messages.
    pub fn filters(&self) -> Result<Vec<FilterId>, Error> {
        self.with_messages_or_staged(
            |meta| {
                Ok(meta
                    .filters
                    .into_iter()
                    .map(|spec| spec.kind.filter_id())
                    .collect())
            },
            |messages| {
                messages
                    .filter_pipeline()?
                    .into_iter()
                    .flat_map(FilterPipeline::into_filters)
                    .map(|description| FilterId::try_from(description.filter_id))
                    .collect::<Result<_, _>>()
                    .map_err(Error::from)
            },
        )
    }

    /// Returns how and where this dataset's raw data is stored: compact, contiguous, chunked, or
    /// virtual.
    ///
    /// Classifies on-disk storage layout while omitting on-disk encoding artifacts such as
    /// message version numbers and chunk-index addresses. A contiguous dataset with an external
    /// data files message reports [`ContiguousStorage::External`]. A chunked dataset includes its
    /// [`PartialEdgeFiltering`] policy.
    ///
    /// A staged contiguous dataset reports [`ContiguousStorage::Unallocated`] with its planned
    /// byte extent until [`File::commit`] allocates storage. A staged chunked dataset reports its
    /// resolved chunk shape, planned [`ChunkIndex`], and configured [`PartialEdgeFiltering`]
    /// policy.
    ///
    /// For chunk index details, see [`chunk_index`](Self::chunk_index). For per-chunk addresses,
    /// stored sizes, and filter masks, see [`chunks`](Self::chunks). For pipeline filters, see
    /// [`filter_pipeline`](Self::filter_pipeline).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the data-layout message, dataspace, or staged chunk-index
    /// parameters cannot be parsed. Propagates errors from resolving the dataset or reading its
    /// metadata.
    pub fn layout(&self) -> Result<Layout, Error> {
        self.with_messages_or_staged(StagedMeta::layout, |messages| {
            Ok(match messages.data_layout()? {
                DataLayout::Compact { data } => Layout::Compact {
                    size: data.len() as u64,
                },
                DataLayout::Contiguous { address, size } => {
                    let storage = if messages.has_external_storage() {
                        ContiguousStorage::External
                    } else {
                        match self.absolute_address(address)? {
                            Some(addr) => ContiguousStorage::Allocated(addr),
                            None => ContiguousStorage::Unallocated,
                        }
                    };
                    Layout::Contiguous { storage, size }
                }
                DataLayout::Chunked {
                    flags,
                    chunk_dimensions,
                    index,
                    ..
                } => Layout::Chunked {
                    chunk_shape: strip_element_dimension(&chunk_dimensions, messages.dataspace()?)
                        .unwrap_or_default(),
                    index: ChunkIndex::from_layout(index),
                    partial_edge_filtering: PartialEdgeFiltering::from_layout_flags(flags),
                },
                DataLayout::Virtual => Layout::Virtual,
            })
        })
    }

    /// Returns the [`ChunkIndex`] kind of this chunked dataset, or `Ok(None)` if not chunked.
    ///
    /// A shortcut for the `index` of [`Layout::Chunked`], useful for checking append eligibility
    /// with [`ChunkIndex::supports_inplace_append`]. Complements [`maxshape`](Self::maxshape) and
    /// [`chunk_shape`](Self::chunk_shape). For a staged chunked dataset, returns the index kind
    /// the writer will emit on [`File::commit`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the data-layout message or staged chunk-index parameters
    /// cannot be parsed. Propagates errors from resolving the dataset or reading its metadata.
    pub fn chunk_index(&self) -> Result<Option<ChunkIndex>, Error> {
        self.with_messages_or_staged(
            |meta| meta.chunk_index(),
            |messages| {
                Ok(match messages.data_layout()? {
                    DataLayout::Chunked { index, .. } => Some(ChunkIndex::from_layout(index)),
                    DataLayout::Compact { .. }
                    | DataLayout::Contiguous { .. }
                    | DataLayout::Virtual => None,
                })
            },
        )
    }

    /// Returns every allocated chunk in index order, with its originating filter pipeline.
    ///
    /// Reads the chunk index and filter metadata without reading chunk data. Each [`Chunk`]
    /// retains the ordered pipeline and reports a bypassed pipeline independently of its recorded
    /// mask through [`Chunk::filters`]. Returns an empty vector for chunked storage without any
    /// allocated chunks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the dataset is not chunked or its layout, chunk index, or
    /// filter metadata is invalid. Propagates errors from resolving the dataset or reading
    /// its metadata.
    pub fn chunks(&self) -> Result<Vec<Chunk>, Error> {
        let (dataspace, flags, chunk_dimensions, filters, records) =
            self.with_state(|section, state| {
                let messages = state.messages_in(section);
                let dataspace = messages.dataspace()?;
                let DataLayout::Chunked {
                    flags,
                    chunk_dimensions,
                    index,
                    ..
                } = messages.data_layout()?
                else {
                    return Err(FormatError::ChunkedReadError(
                        "chunk enumeration requires a chunked dataset".into(),
                    )
                    .into());
                };
                let filters = messages.filters()?;
                let records = section.chunk_records(&state, index, &chunk_dimensions)?;
                Ok((dataspace.clone(), flags, chunk_dimensions, filters, records))
            })?;
        let rank = dataspace.dimensions().len();
        let filters: Arc<[Filter]> = filters.into();
        let addresses = self.file.address_map();
        records
            .into_iter()
            .map(|c| {
                let bypasses_pipeline =
                    ChunkFiltering::for_chunk(flags, &chunk_dimensions, dataspace.dimensions(), &c)
                        .is_unfiltered();
                Ok(Chunk::new(
                    Arc::clone(&filters),
                    &c.offsets[..c.offsets.len().min(rank)],
                    addresses.to_physical(c.address)?,
                    c.chunk_size.get(),
                    c.filter_mask,
                    bypasses_pipeline,
                )?)
            })
            .collect()
    }

    /// Returns the filter pipeline in application order.
    ///
    /// Each [`Filter`] includes its identifier, recorded name, flags, interpreted parameters, and
    /// complete client data. Returns an empty vector for an unfiltered dataset.
    ///
    /// A staged dataset reports its configured [`FilterParameters`](crate::FilterParameters),
    /// identifier, and optional flag, with no recorded name and empty client data. The writer
    /// derives the encoded client data from the dataset when [`File::commit`] serializes it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the filter message, known filter parameters, or a staged
    /// shuffle filter's element size is invalid. Propagates errors from resolving the dataset,
    /// reading its metadata, or parsing messages.
    pub fn filter_pipeline(&self) -> Result<Vec<Filter>, Error> {
        let width = self.file.widths.offsets;
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "method item fixes the DatasetMessages lifetime and fails the higher-ranked bound"
        )]
        self.with_messages_or_staged(
            |meta| {
                let datatype = &meta.datatype;
                meta.filters
                    .into_iter()
                    .map(|spec| {
                        Filter::from_staged(spec, || {
                            hdf5_pure_format::__private::stored_element_size(datatype, width)
                        })
                    })
                    .collect::<Result<_, _>>()
                    .map_err(Error::from)
            },
            |messages| messages.filters(),
        )
    }

    /// Returns the absolute file position of `address`, and `None` where a layout message stores
    /// the undefined address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds `u64`.
    fn absolute_address(
        &self,
        address: Option<RelativeAddress>,
    ) -> Result<Option<PhysicalAddress>, Error> {
        match address {
            Some(stored) => Ok(Some(self.file.address_map().to_physical(stored)?)),
            None => Ok(None),
        }
    }

    /// Returns the simplified datatype of the dataset.
    ///
    /// A dataset this session has staged and not yet committed answers with the
    /// datatype its builder settled on.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`datatype`](Self::datatype).
    #[deprecated(note = "use `Dataset::datatype()` and `Datatype::numeric_kind()` instead")]
    #[expect(deprecated, reason = "returns deprecated DType for compatibility")]
    pub fn dtype(&self) -> Result<DType, Error> {
        let dt = self.datatype()?;
        Ok(types::classify_datatype(&dt))
    }

    /// Returns the size in bytes of one stored dataset element.
    ///
    /// Computes variable-length reference sizes with the file's offset width, and array sizes
    /// from their stored base types and dimensions. Uses declared compound record sizes.
    /// Variable-length payloads are stored separately in global heaps.
    ///
    /// Multiplying this size by the element count from [`shape`](Self::shape) gives the byte
    /// length of a full [`read_raw`](Self::read_raw) result.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroSizedDatatype`] if the datatype occupies zero bytes, or
    /// [`FormatError::LengthTooLarge`] if an array size exceeds its four-byte field. Propagates
    /// datatype parsing errors.
    pub fn element_size(&self) -> Result<u64, Error> {
        let width = self.file.widths.offsets;
        if let Some(state) = self.current_state(self.file.content_revision())
            && let Some(datatype) = state.kept_datatype()
        {
            return Ok(NonZeroU64::from(datatype.element_size_at(width)?).get());
        }
        self.resolve_element_size()
    }

    /// Returns the dataset's fill time policy.
    ///
    /// A dataset without a Fill Value message defaults to [`FillTime::IfSet`].
    /// The policy is defined in "The Data Storage - Fill Value Message" of the
    /// [format specification, version 4.0][spec].
    ///
    /// libhdf5 calls this property `H5D_fill_time_t` and sets it with
    /// `H5Pset_fill_time`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the Fill Value message is malformed.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::FillTime;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("data").with_data(&[1, 2, 3]);
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    ///
    /// let dataset = file.dataset("data").unwrap();
    /// assert_eq!(dataset.fill_time().unwrap(), FillTime::IfSet);
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
    pub fn fill_time(&self) -> Result<FillTime, Error> {
        self.with_messages(|messages| {
            Ok(messages
                .with_fill_value(|view| view.fill_time())?
                .unwrap_or(FillTime::IfSet))
        })
    }

    /// Returns the raw bytes of the dataset's user-defined fill value, or `None`
    /// if no user-defined fill value is set.
    ///
    /// Reads either the current Fill Value message (`0x0005`, versions 1, 2, or
    /// 3) or the legacy Fill Value message (`0x0004`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the Fill Value message is malformed.
    pub(crate) fn defined_fill_bytes(&self) -> Result<Option<Vec<u8>>, Error> {
        self.with_messages(|messages| {
            Ok(messages
                .fill_value()?
                .and_then(FillValueMessage::into_value))
        })
    }

    /// Returns the user-defined fill value with the datatype of the same header.
    pub(crate) fn defined_fill_value(&self) -> Result<Option<(Vec<u8>, Datatype)>, Error> {
        self.with_messages(|messages| {
            let Some(bytes) = messages
                .fill_value()?
                .and_then(FillValueMessage::into_value)
            else {
                return Ok(None);
            };
            Ok(Some((bytes, messages.datatype()?.datatype().clone())))
        })
    }

    /// Reads numeric values in row windows with one parsed source encoding.
    ///
    /// Reserves the output for the dataset after reading the first window. The reader keeps
    /// one window of stored bytes beside the output. Datasets that fit in one window are read
    /// whole. The reader checks numeric datatype eligibility even for an empty dataset.
    /// For chunked storage, reuses one parsed index across the windows even when index caching
    /// is disabled.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the numeric encoding is unsupported or the input contains
    /// an incomplete element. Returns [`FormatError::AllocationFailed`] through [`Error::Format`]
    /// if reserving the output for a windowed read fails. Propagates errors from reading the
    /// dataset metadata and stored bytes.
    ///
    /// # Panics
    ///
    /// Panics if decoding a single-window dataset requires more than [`isize::MAX`] bytes
    /// of output capacity.
    fn read_whole_typed<T: NumericReadTarget>(&self) -> Result<Vec<T>, Error> {
        self.read_whole_decoded::<T, NumericDecoder<T>>()
    }

    /// Reads typed elements in row windows with one parsed decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype or input bytes are unsupported for `T`.
    /// Returns [`FormatError::AllocationFailed`] through [`Error::Format`] if reserving
    /// windowed output fails. Propagates errors from reading metadata and stored bytes.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    pub(crate) fn read_whole_decoded<T, D: ElementDecoder<T>>(&self) -> Result<Vec<T>, Error> {
        match self.read_cached_whole_decoded::<T, D>()? {
            CachedWholeRead::Hit(values) => Ok(values),
            CachedWholeRead::Fallback(state) => self
                .with_fallback_reader(state, |reader: &DatasetReader<'_>| {
                    reader.read_decoded::<T, D>()
                })?
                .into_values::<D>(),
        }
    }

    pub(crate) fn read_selection_decoded<T, D: ElementDecoder<T>>(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<Vec<T>, Error> {
        self.with_reader(|reader| reader.read_selection_decoded::<T, D>(request))?
            .into_values::<D>()
    }

    /// Reads all elements as [`f64`] values.
    ///
    /// Equivalent to [`read::<f64>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_f64(&self) -> Result<Vec<f64>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`f32`] values.
    ///
    /// Equivalent to [`read::<f32>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_f32(&self) -> Result<Vec<f32>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`i32`] values.
    ///
    /// Equivalent to [`read::<i32>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_i32(&self) -> Result<Vec<i32>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`i64`] values.
    ///
    /// Equivalent to [`read::<i64>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_i64(&self) -> Result<Vec<i64>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`u64`] values.
    ///
    /// Equivalent to [`read::<u64>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_u64(&self) -> Result<Vec<u64>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`u8`] values.
    ///
    /// Equivalent to [`read::<u8>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_u8(&self) -> Result<Vec<u8>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`i8`] values.
    ///
    /// Equivalent to [`read::<i8>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_i8(&self) -> Result<Vec<i8>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`i16`] values.
    ///
    /// Equivalent to [`read::<i16>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_i16(&self) -> Result<Vec<i16>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`u16`] values.
    ///
    /// Equivalent to [`read::<u16>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_u16(&self) -> Result<Vec<u16>, Error> {
        self.read_whole_typed()
    }

    /// Reads all elements as [`u32`] values.
    ///
    /// Equivalent to [`read::<u32>`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype cannot be decoded as numeric values or if
    /// reserving windowed output fails ([`FormatError::AllocationFailed`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    #[deprecated(note = "use `Dataset::read` instead")]
    pub fn read_u32(&self) -> Result<Vec<u32>, Error> {
        self.read_whole_typed()
    }

    /// Read all data as `String` values.
    ///
    /// Fixed-length and variable-length HDF5 string datasets are both
    /// supported. Use [`read_vlen_strings`](Self::read_vlen_strings) when
    /// variable-length allocation limits are required.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed, or
    /// [`FormatError::TypeMismatch`] if the elements are not strings.
    pub fn read_string(&self) -> Result<Vec<String>, Error> {
        self.with_reader(|reader| {
            if data::is_vlen_string_datatype(reader.datatype()?) {
                let descriptors = reader.read_vlen_descriptors(VlenStringReadOptions::default())?;
                return reader
                    .read_vlen_strings(&descriptors)
                    .map(ElementRead::Decoded);
            }
            reader.with_prepared(|prepared| {
                let bytes = reader.read_bytes(&prepared.spec()?)?;
                Ok(prepared.into_stored(bytes))
            })
        })?
        .into_strings()
    }

    /// Return the total bytes referenced by this VL string dataset.
    ///
    /// This is the payload equivalent of HDF5's `H5Dvlen_get_buf_size`: it
    /// excludes `Vec<String>` and `String` allocation metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed, or
    /// [`FormatError::TypeMismatch`] if the elements are not variable-length strings.
    pub fn vlen_string_payload_size(&self) -> Result<u64, Error> {
        let (bytes, count) = self.with_reader(|reader| {
            require_vlen_string(reader.datatype()?)?;
            reader.with_prepared(|prepared| {
                let bytes = reader.read_bytes(&prepared.spec()?)?;
                Ok((bytes, prepared.dataspace.element_count()?))
            })
        })?;
        Ok(data::vlen_string_payload_size(
            &bytes,
            count,
            self.file.widths.offsets,
        )?)
    }

    /// Read a VL string dataset with explicit allocation limits.
    ///
    /// Both limits are checked before any string payload is materialized.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed,
    /// [`FormatError::TypeMismatch`] if the elements are not variable-length strings, or
    /// [`FormatError::VariableLengthElementLimitExceeded`] or
    /// [`FormatError::VariableLengthByteLimitExceeded`] if the data exceeds a limit in `options`.
    pub fn read_vlen_strings(&self, options: VlenStringReadOptions) -> Result<Vec<String>, Error> {
        self.with_reader(|reader| {
            require_vlen_string(reader.datatype()?)?;
            reader.read_vlen_strings(&reader.read_vlen_descriptors(options)?)
        })
    }

    /// Visit a VL string dataset one element at a time.
    ///
    /// The string slice passed to `visitor` is valid only for the duration of
    /// that callback. This avoids retaining all decoded string payloads at once.
    ///
    /// Under `std`, the visitor runs while the file's lock is held for reading across all file
    /// modes, so re-entering any handle of the same [`File`] from inside `visitor` panics in both
    /// debug and release builds. Collect values and act on them after the call instead.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed,
    /// [`FormatError::TypeMismatch`] if the elements are not variable-length strings, or
    /// [`FormatError::VariableLengthElementLimitExceeded`] or
    /// [`FormatError::VariableLengthByteLimitExceeded`] if the data exceeds a limit in `options`.
    ///
    /// # Panics
    ///
    /// Under `std`, panics if `visitor` reads or edits the same [`File`] through any handle.
    pub fn visit_vlen_strings<F>(
        &self,
        options: VlenStringReadOptions,
        mut visitor: F,
    ) -> Result<(), Error>
    where
        F: FnMut(&str),
    {
        self.with_reader(|reader| {
            require_vlen_string(reader.datatype()?)?;
            let descriptors = reader.read_vlen_descriptors(options)?;
            reader.visit_payloads(&descriptors, 1, |payload| {
                visitor(&data::decode_vl_string_bytes(payload.as_bytes()));
            })
        })
    }

    /// Read a VL string dataset's exact heap bytes, preserving the
    /// null-vs-empty distinction and never lossily decoding.
    ///
    /// Unlike [`read_vlen_strings`](Self::read_vlen_strings), which returns
    /// `String`s via `from_utf8_lossy` and so cannot reproduce embedded NULs or
    /// non-UTF-8 payloads, this yields each element's raw bytes (or a null
    /// marker). It underpins faithful rewriting (e.g. repack) of VL strings.
    pub(crate) fn read_vlen_string_bytes(
        &self,
        options: VlenStringReadOptions,
    ) -> Result<Vec<data::VlByteObject>, Error> {
        self.with_reader(|reader| {
            require_vlen_string(reader.datatype()?)?;
            reader.read_vlen_objects(&reader.read_vlen_descriptors(options)?, 1)
        })
    }

    /// Read every element of a *non-string* variable-length (sequence) dataset as
    /// its exact heap bytes, alongside the base-type element size in bytes.
    ///
    /// Each element's heap object holds `length * element_size` bytes, where
    /// `length` is the stored element count and `element_size` is the byte width
    /// of the sequence's base type. Returning the raw bytes (not decoded values)
    /// keeps a faithful rewrite (repack) byte-exact for any base type whose bytes
    /// carry no embedded heap or file addresses. Errors with a
    /// [`TypeMismatch`](hdf5_pure_core::FormatError::TypeMismatch) if the datatype is not a
    /// non-string VL datatype.
    pub(crate) fn read_vlen_sequence_bytes(
        &self,
        options: VlenStringReadOptions,
    ) -> Result<(Vec<data::VlByteObject>, usize), Error> {
        self.with_reader(|reader| {
            let datatype = reader.datatype()?;
            let Datatype::VariableLength(VariableLengthType::Sequence(sequence)) = datatype else {
                return Err(FormatError::TypeMismatch {
                    expected: "non-string variable-length",
                    actual: "non-variable-length",
                }
                .into());
            };
            if data::is_vlen_string_datatype(datatype) {
                return Err(FormatError::TypeMismatch {
                    expected: "non-string variable-length",
                    actual: "variable-length string",
                }
                .into());
            }
            let element_size = sequence
                .element_type()
                .stored_size(self.file.widths.offsets)?
                .get()
                .to_usize()?;
            let descriptors = reader.read_vlen_descriptors(options)?;
            Ok((
                reader.read_vlen_objects(&descriptors, element_size)?,
                element_size,
            ))
        })
    }

    /// Reads stored elements, their variable-length descriptor offsets, and their heap payloads.
    ///
    /// Pass `slots` prepared for this dataset's datatype at the file's address width. The reader
    /// acquires `n` complete elements before visiting any descriptors. It applies the heap read
    /// limits in `options` to each slot across those elements.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the slots use an address width different from the
    /// file's. Returns [`FormatError::UnexpectedEof`] if the element bytes are incomplete.
    /// Propagates errors from reading the elements or resolving their descriptors.
    pub(crate) fn read_embedded_vlen_bytes(
        &self,
        slots: &data::EmbeddedVlenSlots,
        n: ElementCount,
        options: VlenStringReadOptions,
    ) -> Result<data::EmbeddedVlData, Error> {
        if slots.offset_width() != self.file.widths.offsets {
            return Err(FormatError::Internal(
                "embedded variable-length descriptor width differs from the file's offset width"
                    .into(),
            )
            .into());
        }
        data::check_vlen_element_limit(options, n)?;

        // A zero-element dataset owns no element bytes, so there is no storage
        // to visit: skip the read rather than open a dataset the C library
        // left unallocated only to receive the same empty buffer back.
        if n.is_zero() {
            return Ok(data::EmbeddedVlData {
                raw: Vec::new(),
                offsets: data::extract_embedded_vl_descriptors(&[], slots, n, options)?.offsets,
                objects: Vec::new(),
            });
        }
        self.with_reader(|reader| {
            let raw = reader.read_raw_bytes()?;
            let extracted = data::extract_embedded_vl_descriptors(&raw, slots, n, options)?;
            let mut objects = Vec::with_capacity(extracted.offsets.len());
            for slot in &extracted.slots {
                reader.visit_payloads(&slot.descriptors, slot.element_size, |payload| {
                    objects.push(data::vl_byte_object(payload.into_bytes()));
                })?;
            }
            Ok(data::EmbeddedVlData {
                raw,
                offsets: extracted.offsets,
                objects,
            })
        })
    }

    /// Returns a lazy iterator over this dataset's committed attributes in native storage order.
    ///
    /// Equivalent to calling [`attrs_in_order(IterationOrder::Native)`](Self::attrs_in_order).
    /// Yields an [`Attribute`] handle for each attribute on the dataset, including attributes whose
    /// datatypes have no [`AttrValue`] representation, without decoding sibling values up front.
    /// Call [`Attribute::value`] to decode a value, or [`Attribute::datatype`],
    /// [`Attribute::dataspace`], and [`Attribute::raw_data`] to inspect stored metadata and bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged dataset before
    /// [`File::commit`], [`Error::CreationDiscarded`] if its staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotADataset`] if the resolved object is not a dataset.
    ///
    /// Returns [`Error::Format`] if resolving the dataset or reading or validating its attribute
    /// metadata fails. Individual iterator steps may also return [`Error::IteratorInvalidated`],
    /// [`Error::FileClosed`], or [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("signal")
    ///     .with_data(&[1.0_f64, 2.0])
    ///     .set_attr("unit", AttrValue::AsciiString("V".into()))
    ///     .set_attr("gain", AttrValue::F64(1.0));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let mut attrs: Vec<_> = file
    ///     .dataset("signal")?
    ///     .attrs()?
    ///     .map(|attr| {
    ///         let attr = attr?;
    ///         Ok::<_, Error>((attr.name().to_owned(), attr.value()?))
    ///     })
    ///     .collect::<Result<_, _>>()?;
    /// attrs.sort_by(|left, right| left.0.cmp(&right.0));
    /// assert_eq!(
    ///     attrs,
    ///     vec![
    ///         ("gain".to_owned(), AttrValue::F64(1.0)),
    ///         ("unit".to_owned(), AttrValue::AsciiString("V".into())),
    ///     ]
    /// );
    /// # Ok::<(), Error>(())
    /// ```
    pub fn attrs(&self) -> Result<Attrs, Error> {
        self.attrs_in_order(IterationOrder::Native)
    }

    /// Returns a lazy iterator over this dataset's committed attributes in the requested `order`.
    ///
    /// Yields an [`Attribute`] handle for each attribute on the dataset, including attributes whose
    /// datatypes have no [`AttrValue`] representation, without decoding sibling values up front.
    /// [`IterationOrder::Native`] follows the dataset's on-disk storage order,
    /// [`IterationOrder::Name`] orders attributes lexicographically by decoded name
    /// ([`Attribute::name`]), and
    /// [`IterationOrder::CreationOrder`] orders attributes by their creation-order index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CreationOrderNotTracked`] if `order` is
    /// [`IterationOrder::CreationOrder`] and the dataset uses a version 1 object header or does not
    /// track attribute creation order.
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged dataset before
    /// [`File::commit`], [`Error::CreationDiscarded`] if its staged creation was discarded,
    /// [`Error::StaleHandle`] for a handle reached by object reference after the file changed,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotADataset`] if the resolved object is not a dataset.
    ///
    /// Returns [`Error::Format`] if resolving the dataset or reading or validating its attribute
    /// metadata fails (including [`FormatError::MissingAttributeCreationOrder`] when
    /// creation-order iteration encounters an attribute without a creation-order field).
    /// Individual iterator steps may also return [`Error::IteratorInvalidated`],
    /// [`Error::FileClosed`], or [`Error::Format`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AttrValue, IterationOrder};
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("signal")
    ///     .with_data(&[1.0_f64, 2.0])
    ///     .set_attr("second", AttrValue::I32(2))
    ///     .set_attr("first", AttrValue::I32(1));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let by_name: Vec<_> = file
    ///     .dataset("signal")?
    ///     .attrs_in_order(IterationOrder::Name)?
    ///     .map(|attr| {
    ///         let attr = attr?;
    ///         Ok::<_, Error>((attr.name().to_owned(), attr.value()?))
    ///     })
    ///     .collect::<Result<_, _>>()?;
    /// assert_eq!(
    ///     by_name,
    ///     vec![
    ///         ("first".to_owned(), AttrValue::I32(1)),
    ///         ("second".to_owned(), AttrValue::I32(2)),
    ///     ]
    /// );
    /// # Ok::<(), Error>(())
    /// ```
    pub fn attrs_in_order(&self, order: IterationOrder) -> Result<Attrs, Error> {
        Attrs::open_dataset(self, order)
    }

    /// Returns the attribute creation-order policy from the dataset's stored metadata.
    ///
    /// Returns [`CreationOrder::Untracked`] for a version 1 object header, and reads the policy
    /// from the version 2 object header prefix flags and any Attribute Info message otherwise.
    /// libhdf5 reports these flags through `H5Pget_attr_creation_order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged dataset before [`File::commit`],
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotADataset`] if the resolved object is not a dataset.
    ///
    /// Returns [`Error::Format`] with [`FormatError::DuplicateAttributeInfo`] for repeated
    /// Attribute Info messages, [`FormatError::AttributeCreationOrderIndexedWithoutTracking`] or
    /// [`FormatError::AttributeCreationOrderMetadataMismatch`] for inconsistent object-header and
    /// Attribute Info flags, or another [`FormatError`] variant for malformed metadata or a source
    /// read failure. Path resolution errors are propagated.
    pub fn attribute_creation_order(&self) -> Result<CreationOrder, Error> {
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "method item fixes the DatasetMessages lifetime and fails the higher-ranked bound"
        )]
        self.with_messages(|messages| messages.attribute_creation_order())
    }

    /// Returns the timestamps stored on this dataset's object header, or [`None`] if absent.
    ///
    /// Returns [`ObjectTimestamps::V2`] when a version 2 object header stores timestamps in its
    /// prefix, including when all four fields are zero, and [`ObjectTimestamps::Legacy`] when an
    /// Object Modification Time message (`0x0012` or `0x000E`, inline or shared) is present.
    /// `H5Oget_info` reports zero fields both when timestamps are omitted and when stored as zero
    /// (`H5O_get_info` in `H5Oint.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] for a staged dataset before [`File::commit`],
    /// [`Error::CreationDiscarded`] if this handle's staged creation was discarded,
    /// [`Error::StaleHandle`] for an invalidated handle reached by reference,
    /// [`Error::FileClosed`] if the file was closed with [`File::close`], or
    /// [`Error::NotADataset`] if the resolved object is not a dataset.
    ///
    /// Returns [`Error::Format`] with [`FormatError::ConflictingObjectTimestamps`] if the header
    /// stores both version 2 prefix timestamps and an Object Modification Time message,
    /// [`FormatError::DuplicateObjectModificationTime`] if the header stores more than one
    /// Object Modification Time message, or another [`FormatError`] variant for malformed
    /// metadata or a source read failure. Path resolution errors are propagated.
    pub fn timestamps(&self) -> Result<Option<ObjectTimestamps>, Error> {
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "method item fixes the DatasetMessages lifetime and fails the higher-ranked bound"
        )]
        self.with_messages(|messages| messages.timestamps())
    }

    /// Opens the attribute named `name` on this dataset, or returns `None` if absent.
    ///
    /// Searches compact and dense attribute storage for `name` without decoding unrelated
    /// attributes. Returns an [`Attribute`] handle whose [`Attribute::name`],
    /// [`Attribute::dataspace`], [`Attribute::datatype`], [`Attribute::raw_data`],
    /// [`Attribute::creation_order`], and [`Attribute::value`] methods inspect the attribute,
    /// including when its datatype has no [`AttrValue`] representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged dataset that has not been
    /// committed, or [`Error::CreationDiscarded`] if its staged creation was discarded. Propagates
    /// [`Error::Format`] and handle-resolution errors from resolving the dataset, reading its
    /// metadata, searching attribute storage, or parsing the matched attribute message.
    pub fn attr(&self, name: &str) -> Result<Option<Attribute>, Error> {
        Ok(self
            .with_state(|section, state| {
                let committed = section.revisions().committed;
                Ok(section
                    .find_attribute(&state.header, name)?
                    .map(|stored| (stored, committed)))
            })?
            .map(|(stored, committed)| {
                Attribute::new(Shared::clone(&self.file), stored, committed)
            }))
    }

    /// Every attribute message on this dataset as it is encoded on disk, in the
    /// order the header holds them.
    #[cfg(test)]
    pub(crate) fn attr_messages(&self) -> Result<Vec<AttributeMessage>, Error> {
        self.with_state(|section, state| Ok(section.attribute_messages(&state.header)?))
    }

    /// Reads this dataset's attributes with checked storage and creation metadata.
    ///
    /// # Errors
    ///
    /// Propagates object resolution, attribute-reading, and reconstruction-metadata errors.
    pub(crate) fn reconstruction_attributes(&self) -> Result<AttributeReconstruction, Error> {
        self.with_state(|section, state| section.attribute_reconstruction(&state.header))
    }

    /// Returns the exact HDF5 datatype, including compound field offsets and
    /// total record size.
    ///
    /// A committed (`H5Tcommit`) element type — what netCDF-4 writes for a
    /// user-defined type, and what h5py writes for
    /// `create_dataset(..., dtype=f["t"])` — is stored as a reference to the
    /// datatype's own object header and is resolved to the type it names.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype message is incomplete or malformed, including
    /// [`FormatError::InvalidDatatypeMessageVersion`] if the outer header's version is outside
    /// `1..=5`.
    /// When datatype parsing returns [`FormatError::UnexpectedEof`], the byte counts refer to
    /// the start of the datatype message body.
    /// Reports [`FormatError::NestingDepthExceeded`] if a path through the datatype message
    /// contains more than 64 descriptions, including the outer description.
    /// Propagates errors resolving the dataset and reading the message.
    pub fn datatype(&self) -> Result<Datatype, Error> {
        if let Some(state) = self.current_state(self.file.content_revision())
            && let Some(datatype) = state.kept_datatype()
        {
            return Ok(datatype.datatype().clone());
        }
        self.resolve_datatype()
    }

    /// Returns the object-header address of this dataset's committed element type, as its
    /// Datatype message stores it, or `None` if the type is stored inline or in the
    /// shared-message heap.
    ///
    /// [`datatype`](Self::datatype) resolves it either way, so this is for
    /// callers that must *reproduce* the dataset: writing the resolved type back
    /// inline loses the link every C-library reader reports by name, and the
    /// address is what says which committed object to name instead.
    pub(crate) fn committed_datatype_address(&self) -> Result<Option<RelativeAddress>, Error> {
        let state = self.resolved()?;
        let msg = find_message(&state.header, MessageType::DATATYPE)?;
        self.file.shared_target_address(msg)
    }

    pub(crate) fn dataspace(&self) -> Result<Dataspace, Error> {
        self.with_messages(|messages| Ok(messages.dataspace()?.clone()))
    }

    pub(crate) fn data_layout(&self) -> Result<DataLayout, Error> {
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "method item fixes the DatasetMessages lifetime and fails the higher-ranked bound"
        )]
        self.with_messages(|messages| messages.data_layout())
    }

    /// Returns the current header, with the body of its Filter Pipeline message if that message is
    /// shared.
    pub(crate) fn filter_pipeline_source(
        &self,
    ) -> Result<(Shared<DatasetState>, Option<OwnedBody>), Error> {
        self.with_state(|section, state| {
            let shared_body = match state.messages_in(section).filter_pipeline_body()? {
                Some(ResolvedBody::Shared(body)) => Some(body),
                Some(ResolvedBody::Inline(_)) | None => None,
            };
            Ok((state, shared_body))
        })
    }

    /// Whether this dataset's element bytes live in files outside this one
    /// (`H5Pset_external`, the External Data Files header message, type 7).
    ///
    /// Such a dataset carries a *contiguous* layout message whose data address
    /// is undefined — the same encoding a never-written dataset uses — so a
    /// caller that reads "no address" as "no storage" would call a dataset full
    /// of data empty. This crate does not follow the external files, so the only
    /// safe result is an error: [`read_raw`](Self::read_raw) and `repack` both
    /// return one.
    pub(crate) fn has_external_storage(&self) -> Result<bool, Error> {
        self.with_messages(|messages| Ok(messages.has_external_storage()))
    }

    /// Returns one [`ChunkInfo`](hdf5_pure_metadata::__private::chunk_index::ChunkInfo) per allocated chunk of this
    /// chunked dataset, the records the chunked reader walks before decompressing.
    ///
    /// Every address is in the frame the chunk index stores it in, so a caller reading the
    /// still-compressed chunk bytes from the file's own source adds the base address first,
    /// as `repack` does when it copies a chunk without decoding it.
    ///
    /// Returns `Err` if the layout is not chunked. Returns `Ok(vec![])` for an
    /// empty / never-allocated chunked dataset (no index address). Covers every
    /// index type the reader supports (v3 B-tree and all five v4 index types, including the
    /// version 2 B-tree).
    pub(crate) fn raw_chunks(
        &self,
    ) -> Result<Vec<hdf5_pure_metadata::__private::chunk_index::ChunkInfo>, Error> {
        self.with_state(|section, state| {
            let DataLayout::Chunked {
                chunk_dimensions,
                index,
                ..
            } = state.messages_in(section).data_layout()?
            else {
                return Err(Error::Format(FormatError::ChunkedReadError(
                    "chunk enumeration requires a chunked dataset".into(),
                )));
            };
            section.chunk_records(&state, index, &chunk_dimensions)
        })
    }

    /// Read the dataset's exact unfiltered element bytes.
    ///
    /// For compound datasets this preserves all file padding and uses the
    /// offsets reported by [`datatype`](Self::datatype).
    ///
    /// A dataset whose elements live in external files (`H5Pset_external`) is
    /// refused with `FormatError::UnsupportedExternalStorage` rather than read as
    /// unallocated storage, which is what its layout message alone says. This
    /// applies to every read here; its shape, datatype, and
    /// [`layout`](Self::layout) still read.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed, or
    /// [`Error::Format`] if its stored bytes cannot be decoded.
    pub fn read_raw(&self) -> Result<Vec<u8>, Error> {
        match self.read_cached_whole_raw()? {
            CachedWholeRead::Hit(bytes) => Ok(bytes),
            CachedWholeRead::Fallback(state) =>
            {
                #[expect(
                    clippy::redundant_closure_for_method_calls,
                    reason = "method item fixes the DatasetReader lifetime and fails the higher-ranked bound"
                )]
                self.with_fallback_reader(state, |reader| reader.read_raw_bytes())
            }
        }
    }

    /// Reads the unfiltered element bytes of complete leading-dimension rows.
    ///
    /// `rows` must stay within the leading dimension's current extent and is never clamped. Each
    /// row includes every element of the inner dimensions. A scalar dataspace has an extent of 1
    /// row, and a null dataspace has an extent of 0 rows. The reader returns an empty vector for
    /// an empty in-bounds range or a dataset with a zero inner dimension.
    ///
    /// Reads a contiguous byte range for compact or contiguous storage and decodes intersecting
    /// chunks for chunked storage. For a selection covering the whole dataset, reads through
    /// [`read_raw`](Self::read_raw). Variable-length string elements contain heap references.
    /// Use [`read_string_rows`](Self::read_string_rows) to read their text.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidRegionRange`] if `rows` is inverted or overflows [`u64`],
    /// and [`FormatError::RegionOutOfBounds`] if `rows` extends past the leading dimension.
    /// Returns [`FormatError::OffsetOverflow`] if byte arithmetic overflows, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's buffer
    /// limit. These format errors are returned as [`Error::Format`].
    ///
    /// Returns errors from reading dataset metadata, storage, or filters. Dataset layout
    /// consistency checks apply to empty selections.
    ///
    /// # Examples
    ///
    /// ```
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("pixels.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("pixels")
    /// #     .with_data(&[0u16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    /// #     .with_shape(&[3, 4]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_engine::File;
    ///
    /// let file = File::open(&path)?;
    /// let dataset = file.dataset("pixels")?;
    /// let bytes = dataset.read_raw_rows(1..2)?;
    /// assert_eq!(bytes, [4, 0, 5, 0, 6, 0, 7, 0]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_raw_rows(&self, rows: impl RangeBounds<u64>) -> Result<Vec<u8>, Error> {
        self.read_raw_selection(RegionRequest::Rows {
            start: rows.start_bound().cloned(),
            end: rows.end_bound().cloned(),
        })
    }

    /// Reads unfiltered element bytes from a region in row-major order.
    ///
    /// `region` converts into a [`Hyperslab`] with one axis selection per dataset dimension, such
    /// as a range array, a tuple of heterogeneous ranges, `()` for a rank-zero dataspace, or
    /// [`Hyperslab::starting_at`] paired with [`Hyperslab::with_count`] and
    /// [`Hyperslab::with_stride`]. Every axis must be valid, have a positive stride, and fit the
    /// current shape. The reader returns an empty vector for a zero count in any dimension after
    /// checking every axis. For a scalar dataspace, pass `()` or an empty range slice to read its
    /// single element. For a null dataspace, pass `()` or an empty range slice to get an empty
    /// vector.
    ///
    /// The result is packed with the last dimension varying fastest. Contiguous reads fetch the
    /// selected byte runs, and chunked reads decode only chunks intersecting the selected
    /// coordinates. For a region covering the whole dataset, reads through
    /// [`read_raw`](Self::read_raw).
    ///
    /// Variable-length string elements contain heap references. Use
    /// [`read_string_region`](Self::read_string_region) to read their text.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::RegionRankMismatch`] if the start or count length differs from the
    /// dataset rank, [`FormatError::RegionStrideRankMismatch`] if the stride length differs from
    /// the dataset rank, and [`FormatError::DatasetRankUnsupported`] if the dataset rank exceeds
    /// 32. Returns [`FormatError::InvalidRegionRange`] if an axis range is inverted or overflows
    /// [`u64`], [`FormatError::ZeroRegionStride`] if an axis has a zero stride,
    /// [`FormatError::RegionOutOfBounds`] if a range, unit-stride count, or start coordinate
    /// exceeds its current extent, and [`FormatError::StridedRegionOutOfBounds`] if a nonempty
    /// count-based axis with stride greater than 1 extends past its current extent or overflows
    /// [`u64`]. Returns [`FormatError::OffsetOverflow`] if byte arithmetic overflows, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the result exceeds the platform's
    /// buffer limit. These format errors are returned as [`Error::Format`].
    ///
    /// Returns errors from reading dataset metadata, storage, or filters. Dataset layout
    /// consistency checks apply to empty selections.
    ///
    /// # Examples
    ///
    /// ```
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("pixels.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("pixels")
    /// #     .with_data(&[0u16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    /// #     .with_shape(&[3, 4]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_engine::File;
    ///
    /// let file = File::open(&path)?;
    /// let dataset = file.dataset("pixels")?;
    /// let bytes = dataset.read_raw_region([1..3, 1..3])?;
    /// assert_eq!(bytes, [5, 0, 6, 0, 9, 0, 10, 0]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_raw_region(&self, region: impl Into<Hyperslab>) -> Result<Vec<u8>, Error> {
        let hyperslab = region.into();
        self.read_raw_selection(RegionRequest::Hyperslab(&hyperslab))
    }

    /// Reads a unit-stride region as row-major [`f64`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_f64_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<f64>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_f64(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`f32`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_f32_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<f32>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_f32(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`i8`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_i8_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<i8>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_i8(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`i16`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_i16_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<i16>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_i16(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`i32`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_i32_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<i32>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_i32(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`i64`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_i64_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<i64>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_i64(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`u8`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_u8_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<u8>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_u8(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`u16`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_u16_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<u16>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_u16(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`u32`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_u32_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<u32>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_u32(&raw, &datatype)?)
    }

    /// Reads a unit-stride region as row-major [`u64`] values.
    ///
    /// Selects a unit-stride [`Hyperslab`] from `start` and `count` using the selection rules of
    /// [`read_raw_region`](Self::read_raw_region) and decodes numeric elements using the
    /// conversions of [`read`](Self::read).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the region cannot be read or the datatype cannot be decoded
    /// as numeric values. See [`read_raw_region`](Self::read_raw_region) for selection and
    /// storage errors.
    #[deprecated(note = "use `Dataset::read_region` instead")]
    pub fn read_u64_region(&self, start: &[u64], count: &[u64]) -> Result<Vec<u64>, Error> {
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(
            &Hyperslab::starting_at(start).with_count(count),
        ))?;
        Ok(data_read::read_as_u64(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`f64`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_f64_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<f64>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_f64(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`f32`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_f32_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<f32>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_f32(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`i8`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_i8_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<i8>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_i8(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`i16`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_i16_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<i16>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_i16(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`i32`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_i32_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<i32>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_i32(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`i64`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_i64_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<i64>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_i64(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`u8`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_u8_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<u8>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_u8(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`u16`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_u16_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<u16>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_u16(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`u32`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_u32_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<u32>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_u32(&raw, &datatype)?)
    }

    /// Reads up to `num_rows` leading-dimension rows starting at `start_row` as [`u64`] values.
    ///
    /// Clamps the window to the leading dimension's current extent and decodes elements
    /// using the conversions of [`read`](Self::read). [`read_rows`](Self::read_rows) accepts any
    /// [`RangeBounds`] and checks bounds without clamping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the datatype cannot be decoded as numeric values, byte
    /// arithmetic overflows ([`FormatError::OffsetOverflow`]), or the selection exceeds the
    /// platform's buffer limit ([`FormatError::ValueTooLargeForPlatform`]). Propagates errors
    /// from reading dataset metadata, storage, or filters.
    #[deprecated(note = "use `Dataset::read_rows` instead")]
    pub fn read_u64_rows(&self, start_row: u64, num_rows: u64) -> Result<Vec<u64>, Error> {
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::ClampedRows {
                start: start_row,
                count: num_rows,
            })?;
        Ok(data_read::read_as_u64(&raw, &datatype)?)
    }

    /// Reads fixed-length or variable-length strings from complete leading-dimension rows in
    /// row-major order.
    ///
    /// Uses the row-selection rules of [`read_raw_rows`](Self::read_raw_rows), checking `rows`
    /// strictly against the leading dimension without clamping. For fixed-length strings, the
    /// reader decodes from the selected row bytes. For variable-length strings, it resolves only
    /// the selected rows' heap references, so peak allocation is those references, their text, and
    /// the metadata of the heap collections they touch.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] through [`Error::Format`] if the dataset's datatype
    /// is not a string type. Returns errors from [`read_raw_rows`](Self::read_raw_rows), decoding
    /// strings, or reading global heap objects.
    ///
    /// # Examples
    ///
    /// ```
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("labels.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("labels")
    /// #     .with_vlen_strings(&["north", "south", "east", "west", "up", "down"])
    /// #     .with_shape(&[2, 3]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_engine::File;
    ///
    /// let file = File::open(&path)?;
    /// let dataset = file.dataset("labels")?;
    /// let labels = dataset.read_string_rows(1..2)?;
    /// assert_eq!(labels, ["west", "up", "down"]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_string_rows(&self, rows: impl RangeBounds<u64>) -> Result<Vec<String>, Error> {
        let request = RegionRequest::Rows {
            start: rows.start_bound().cloned(),
            end: rows.end_bound().cloned(),
        };
        self.with_reader(|reader| reader.read_selected_strings(request))?
            .into_strings()
    }

    /// Reads a region of fixed-length or variable-length strings in row-major order.
    ///
    /// Uses the selection rules of [`read_raw_region`](Self::read_raw_region). For variable-length
    /// strings, reads the text referenced by the selected elements.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] through [`Error::Format`] if the dataset's datatype
    /// is not a string type. Returns errors from [`read_raw_region`](Self::read_raw_region),
    /// decoding strings, or reading global heap objects.
    ///
    /// # Examples
    ///
    /// ```
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("labels.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("labels")
    /// #     .with_vlen_strings(&["north", "south", "east", "west", "up", "down"])
    /// #     .with_shape(&[2, 3]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_engine::File;
    ///
    /// let file = File::open(&path)?;
    /// let dataset = file.dataset("labels")?;
    /// let labels = dataset.read_string_region([0..2, 1..3])?;
    /// assert_eq!(labels, ["south", "east", "up", "down"]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_string_region(&self, region: impl Into<Hyperslab>) -> Result<Vec<String>, Error> {
        let hyperslab = region.into();
        self.with_reader(|reader| {
            reader.read_selected_strings(RegionRequest::Hyperslab(&hyperslab))
        })?
        .into_strings()
    }

    /// Resolves each HDF5 object reference (`H5R_OBJECT`) in this dataset, in storage order, to
    /// an [`Object`].
    ///
    /// Each element stores a base-relative object-header address as defined in "Reference Encoding
    /// (Backward Compatibility)" of the [format specification, version 4.0][spec]. The reader
    /// decodes elements at the superblock's offset width (`2`, `4`, or `8` bytes), and also decodes
    /// 8-byte `H5T_STD_REF_OBJ` elements as written by HDF5 1.10 regardless of offset width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] through [`Error::Format`] if the dataset's datatype
    /// is not an object reference or its element width is neither the file's offset width nor
    /// 8 bytes. Returns [`FormatError::DataSizeMismatch`] if the raw data length is not a
    /// multiple of the element width. Returns [`FormatError::InvalidObjectReference`] if an
    /// element is zero, at or above the file's undefined address (`HADDR_UNDEF`), or if the
    /// object header at that address is not a [`Group`], [`Dataset`], or committed [`Datatype`].
    /// Propagates errors from reading the dataset's metadata, raw data, or target object headers.
    ///
    /// # Examples
    ///
    /// ```
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("refs.h5");
    /// # let mut builder = hdf5_pure_engine::FileBuilder::new();
    /// # builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// # builder.create_dataset("refs").with_path_references(&["values"]);
    /// # builder.write(&path)?;
    /// use hdf5_pure_engine::{File, Object};
    ///
    /// let file = File::open(&path)?;
    /// let objects = file.dataset("refs")?.dereference()?;
    /// match &objects[0] {
    ///     Object::Dataset(dataset) => assert_eq!(dataset.read::<i32>()?, [1, 2, 3]),
    ///     Object::Group(_) | Object::NamedDatatype(_) => unreachable!(),
    ///     _ => unreachable!(),
    /// }
    /// # drop(objects);
    /// # drop(file);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixd_encodedp
    pub fn dereference(&self) -> Result<Vec<Object>, Error> {
        #[cfg(feature = "fs")]
        if self.file.backend_kind == BackendKind::Swmr {
            // A SWMR writer runs unlocked beside its readers, so each target header is retried alone.
            return open_objects(
                self.with_reader(|reader: &DatasetReader<'_>| reader.read_object_references())?,
                |address| {
                    self.file.try_with_read_section(|section| {
                        FileInner::object_at_relative(&self.file, section, address)
                    })
                },
            );
        }
        self.with_reader(|reader| {
            open_objects(reader.read_object_references()?, |address| {
                FileInner::object_at_relative(&self.file, reader.section, address)
            })
        })
    }

    /// Decodes all elements of a compound dataset field by field.
    ///
    /// Built-in implementations support tuples of one through twelve
    /// [`hdf5_pure_core::H5CompoundField`] values, including numeric primitives,
    /// [`hdf5_pure_core::FixedAscii`], fixed-size arrays, and nested tuples. Decoding reads each
    /// field at the byte offset declared in the file's datatype, supporting padded compound
    /// records without inspecting Rust's tuple memory layout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the dataset datatype is not a compatible compound type or its
    /// raw bytes do not match the element size, or propagates errors from reading the dataset
    /// metadata and raw bytes.
    pub fn read_compound<T: H5Compound>(&self) -> Result<Vec<T>, Error> {
        let (bytes, datatype) = self.with_reader(|reader| {
            data::require_compound_size(reader.datatype()?)?;
            reader.with_prepared(|prepared| {
                let bytes = reader.read_bytes(&prepared.spec()?)?;
                Ok((bytes, Shared::clone(prepared.datatype)))
            })
        })?;
        Ok(data::decode_compound_slice(datatype.datatype(), &bytes)?)
    }

    /// Verifies this dataset's raw element bytes against its stored SHA-256 hash.
    ///
    /// Recomputes the SHA-256 digest of the dataset's raw bytes and compares it with the
    /// `_provenance_sha256` attribute written by
    /// [`DatasetBuilder::with_provenance`](crate::DatasetBuilder::with_provenance). Returns
    /// [`VerifyResult::NoHash`](crate::VerifyResult::NoHash) when `_provenance_sha256` is absent,
    /// has a datatype without an [`AttrValue`] representation, or is not a string, distinguishing
    /// those cases from a hash mismatch. Ignores unrelated attributes on the dataset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if the dataset is staged and not yet committed, or
    /// [`Error::CreationDiscarded`] if its staged creation was discarded. Returns
    /// [`Error::AttributeDecode`] if `_provenance_sha256` has a supported datatype whose value
    /// fails to decode. Propagates [`Error::Format`] and handle-resolution errors from resolving
    /// the dataset, searching attribute storage, parsing `_provenance_sha256`, or reading the
    /// dataset's raw bytes.
    #[cfg(feature = "provenance")]
    pub fn verify_provenance(&self) -> Result<crate::provenance::VerifyResult, Error> {
        use crate::provenance::{self, ATTR_SHA256, VerifyResult};

        let hashed = self.with_state(|section, state| {
            let Some(attr) = section.find_attribute(&state.header, ATTR_SHA256)? else {
                return Ok(None);
            };
            let value = match section.attribute_value(&attr.message) {
                Ok(value) => value,
                Err(Error::AttributeDatatypeUnsupported { .. }) => return Ok(None),
                Err(error) => return Err(error),
            };
            let Some(stored) = value.as_str() else {
                return Ok(None);
            };
            let reader = DatasetReader::stored(self, section, state);
            let bytes = reader.read_raw_bytes()?;
            Ok(Some((stored.trim_end_matches('\0').to_owned(), bytes)))
        })?;
        let Some((stored, bytes)) = hashed else {
            return Ok(VerifyResult::NoHash);
        };
        let computed = provenance::sha256_hex(&bytes);
        if computed == stored {
            Ok(VerifyResult::Ok)
        } else {
            Ok(VerifyResult::Mismatch { stored, computed })
        }
    }

    fn read_raw_selection(&self, request: RegionRequest<'_>) -> Result<Vec<u8>, Error> {
        self.with_reader(|reader| {
            reader.with_prepared(|prepared| {
                reader.read_region_bytes(&request.parse(&prepared.spec()?)?)
            })
        })
    }

    fn read_raw_selection_with_datatype(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<(Vec<u8>, Datatype), Error> {
        self.with_reader(|reader| {
            reader.with_prepared(|prepared| {
                let bytes = reader.read_region_bytes(&request.parse(&prepared.spec()?)?)?;
                Ok((bytes, prepared.datatype.datatype().clone()))
            })
        })
    }

    #[inline(never)]
    fn resolve_shape(&self) -> Result<Vec<u64>, Error> {
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.dimensions);
        }
        self.with_messages(|messages| Ok(messages.dataspace()?.dimensions().to_vec()))
    }

    #[inline(never)]
    fn resolve_maxshape(&self) -> Result<Option<Vec<MaxExtent>>, Error> {
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.maxshape);
        }
        self.with_messages(|messages| {
            Ok(messages
                .dataspace()?
                .extensible_max_dimensions()
                .map(<[MaxExtent]>::to_vec))
        })
    }

    #[inline(never)]
    fn resolve_datatype(&self) -> Result<Datatype, Error> {
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.datatype);
        }
        self.with_messages(|messages| Ok(messages.datatype()?.datatype().clone()))
    }

    #[inline(never)]
    fn resolve_element_size(&self) -> Result<u64, Error> {
        let width = self.file.widths.offsets;
        let size = if let Some(meta) = self.staged_meta()? {
            hdf5_pure_format::__private::stored_element_size(&meta.datatype, width)?
        } else {
            self.with_messages(|messages| Ok(messages.datatype()?.element_size_at(width)?))?
        };
        Ok(NonZeroU64::from(size).get())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn require_vlen_string(datatype: &Datatype) -> Result<(), FormatError> {
    if data::is_vlen_string_datatype(datatype) {
        Ok(())
    } else {
        Err(FormatError::TypeMismatch {
            expected: "variable-length string",
            actual: "non-variable-length string",
        })
    }
}

/// Returns `chunk_dimensions` truncated to the rank of `dataspace`, or `None` if it has no entry
/// beyond the rank.
fn strip_element_dimension(chunk_dimensions: &[u64], dataspace: &Dataspace) -> Option<Vec<u64>> {
    let rank = dataspace.dimensions().len();
    (chunk_dimensions.len() > rank).then(|| chunk_dimensions[..rank].to_vec())
}

fn open_objects(
    (bytes, width): (Vec<u8>, OffsetWidth),
    mut open: impl FnMut(RelativeAddress) -> Result<Object, Error>,
) -> Result<Vec<Object>, Error> {
    let element_size = usize::from(width.get());
    let mut objects = Vec::with_capacity(bytes.len() / element_size);
    for element in bytes.chunks_exact(element_size) {
        objects.push(open(RelativeAddress::new(
            hdf5_pure_format::__private::read_offset_width(element, 0, width)?,
        ))?);
    }
    Ok(objects)
}

fn find_message(header: &ObjectHeader, msg_type: MessageType) -> Result<&HeaderMessage, Error> {
    header
        .messages
        .iter()
        .find(|m| m.msg_type == msg_type)
        .ok_or(Error::MissingMessage(msg_type))
}

/// Returns the first `msg_type` message of `header` with its body.
///
/// # Errors
///
/// Returns [`Error::MissingMessage`] if the header has none.
fn find_message_body(
    header: &ObjectHeader,
    msg_type: MessageType,
) -> Result<(&HeaderMessage, BorrowedBody<'_>), Error> {
    header
        .message_bodies()
        .find(|(m, _)| m.msg_type == msg_type)
        .ok_or(Error::MissingMessage(msg_type))
}

/// The root-relative path of a child named `name` under `parent`, or `None` if
/// the parent has no resolvable path (reached by object reference).
///
/// Free-standing rather than a method on [`Group`] so the member iterators can
/// build child paths from a closure that outlives the borrow of the group they
/// came from.
///
/// A member whose name is no path component, such as the empty name a malformed file can store,
/// has no [`PathComponent`] for the iterators to pass, and they return its handle with `None` for a
/// path.
fn child_path_of(parent: Option<&ObjectPathBuf>, name: PathComponent<'_>) -> Option<ObjectPathBuf> {
    Some(parent?.join(&PathComponentBuf::from(name)))
}

fn repack_group_link_error(error: GroupLinkInspectionError) -> Error {
    match error {
        GroupLinkInspectionError::Dense(error) => repack_dense_link_error(error),
        GroupLinkInspectionError::Format(error)
        | GroupLinkInspectionError::Projection(LinkProjectionError::Format(error)) => error.into(),
        GroupLinkInspectionError::MixedCompactAndDense => {
            Error::RepackUnsupported("a group mixes compact and dense links".into())
        }
        GroupLinkInspectionError::MixedSymbolTableAndModern => Error::RepackUnsupported(
            "a group mixes symbol-table storage with modern link storage".into(),
        ),
        GroupLinkInspectionError::Projection(LinkProjectionError::UnsupportedKind(_)) => {
            Error::RepackUnsupported("a group's user-defined links cannot be reproduced".into())
        }
        GroupLinkInspectionError::RepeatedLinkInfo => {
            Error::RepackUnsupported("a group has repeated link-info messages".into())
        }
        GroupLinkInspectionError::Storage(error) => repack_link_error(error),
    }
}

fn repack_dense_link_error(error: DenseLinkInspectionError) -> Error {
    match error {
        DenseLinkInspectionError::CreationIndexEncoding => Error::RepackUnsupported(
            "a group's creation-order index uses an unsupported record encoding".into(),
        ),
        DenseLinkInspectionError::CreationIndexIncomplete => {
            Error::RepackUnsupported("a group's creation-order index omits links".into())
        }
        DenseLinkInspectionError::CreationIndexMismatch => Error::RepackUnsupported(
            "a group's creation-order index disagrees with its links".into(),
        ),
        DenseLinkInspectionError::DuplicateCreationIndex => {
            Error::RepackUnsupported("a group's links have repeated creation indexes".into())
        }
        DenseLinkInspectionError::Format(error)
        | DenseLinkInspectionError::Projection(LinkProjectionError::Format(error)) => error.into(),
        DenseLinkInspectionError::HeapFeaturesUnsupported => Error::RepackUnsupported(
            "a group's fractal heap uses filters, huge objects, or tiny objects".into(),
        ),
        DenseLinkInspectionError::HeapFlagsUnsupported => {
            Error::RepackUnsupported("a group's fractal heap uses unsupported flags".into())
        }
        DenseLinkInspectionError::ManagedObjectCountMismatch => Error::RepackUnsupported(
            "a group's heap and name index have different link counts".into(),
        ),
        DenseLinkInspectionError::ManagedObjectTooLarge => Error::RepackUnsupported(
            "a group's link exceeds the supported managed object size".into(),
        ),
        DenseLinkInspectionError::MissingNameIndex => {
            Error::RepackUnsupported("a dense group has no name index".into())
        }
        DenseLinkInspectionError::NameIndexEncoding => Error::RepackUnsupported(
            "a group's name index uses an unsupported record encoding".into(),
        ),
        DenseLinkInspectionError::NameIndexInconsistent => {
            Error::RepackUnsupported("a group's name index has inconsistent keys".into())
        }
        DenseLinkInspectionError::NonManagedHeapId => {
            Error::RepackUnsupported("a group's link uses a non-managed heap ID".into())
        }
        DenseLinkInspectionError::Projection(LinkProjectionError::UnsupportedKind(_)) => {
            Error::RepackUnsupported("a group's user-defined links cannot be reproduced".into())
        }
        DenseLinkInspectionError::Wire(error) => repack_link_error(error.into()),
    }
}

fn repack_link_error(error: LinkStorageError) -> Error {
    match error {
        LinkStorageError::Format(error) => error.into(),
        LinkStorageError::InvalidName(name) => Error::RepackUnsupported(format!(
            "a group has an invalid link name {:?}",
            String::from_utf8_lossy(&name)
        )),
        LinkStorageError::CreationOrderCounterRange { .. }
        | LinkStorageError::IndexingWithoutTracking => Error::RepackUnsupported(
            "a group's link creation-order policy cannot be reproduced".into(),
        ),
        LinkStorageError::CreationOrderCounter { .. }
        | LinkStorageError::CreationOrderExhausted
        | LinkStorageError::CreationOrderPresence
        | LinkStorageError::DuplicateCreationOrder(_)
        | LinkStorageError::DuplicateName(_)
        | LinkStorageError::ExternalValue
        | LinkStorageError::ExternalVersionFlags(_)
        | LinkStorageError::Flags(_)
        | LinkStorageError::InvalidTarget
        | LinkStorageError::LengthOverflow
        | LinkStorageError::NotHardLink
        | LinkStorageError::StorageAddresses
        | LinkStorageError::TargetLength(_)
        | LinkStorageError::TrailingBytes
        | LinkStorageError::UndefinedAddress => Error::RepackUnsupported(
            "a group's links or link-info metadata cannot be reproduced".into(),
        ),
    }
}

/// Returns the root-relative path an error reports an object by, and the empty string for a
/// handle reached by object reference, which has no path.
fn reported_path(path: Option<&ObjectPathBuf>) -> String {
    path.map_or_else(String::new, ObjectPathBuf::to_string)
}

// "Reference Encoding (Backward Compatibility)" of the format specification, version 4.0, defines
// an `H5R_OBJECT1` element as having the superblock's offset width (`H5T__ref_set_loc` in
// `H5Tref.c`, HDF5 1.12.3). `H5T__init_package` and `H5T_set_loc` in `H5T.c`, HDF5 1.10.11, keep
// `H5T_STD_REF_OBJ` at `sizeof(haddr_t)` (8 bytes) regardless of the offset width.
fn resolve_object_reference_width(
    element_size: NonZeroU32,
    file_offset_width: OffsetWidth,
) -> Result<OffsetWidth, FormatError> {
    let size = element_size.get();
    if size == u32::from(file_offset_width.get()) {
        Ok(file_offset_width)
    } else if size == u32::from(OffsetWidth::Eight.get()) {
        Ok(OffsetWidth::Eight)
    } else {
        let expected = match file_offset_width {
            OffsetWidth::Two => "2-byte or 8-byte object reference",
            OffsetWidth::Four => "4-byte or 8-byte object reference",
            OffsetWidth::Eight => "8-byte object reference",
        };
        Err(FormatError::TypeMismatch {
            expected,
            actual: "object reference with unsupported width",
        })
    }
}

/// Internal source-borrowing operations of [`File`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait FileExt {
    /// Calls `f` with the file's opened backend and image format.
    ///
    /// For an editable backend, locks the write engine for reading while `f` runs. Returns `None`
    /// after [`File::close`].
    fn borrow_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> Option<R>;
}

impl FileExt for File {
    fn borrow_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> Option<R> {
        self.inner
            .with_open_read_section(|section| f(section.source()))
    }
}

/// Crate-internal layout-inspection operations for [`Dataset`] in tests.
#[cfg(test)]
pub(crate) trait DatasetExt {
    /// Parses and returns the dataset's Data Layout message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the dataset header does not contain a Data Layout message or
    /// the message is malformed, and propagates handle-resolution and message-read errors.
    fn parsed_data_layout(&self) -> Result<DataLayout, Error>;
}

#[cfg(test)]
impl DatasetExt for Dataset {
    fn parsed_data_layout(&self) -> Result<DataLayout, Error> {
        self.data_layout()
    }
}

/// The reason [`Group::child_edit_path`] gives for a path that spells no link.
const NO_LINK_TO_WRITE: &str = "a write needs a link name, and this path holds none";

#[cfg(test)]
mod portable_tests;

#[cfg(test)]
#[cfg(feature = "fs")]
mod tests;
