//! Reading API: File, Dataset, and Group handles for reading HDF5 files.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use core::ops::{Range, RangeBounds};

use hdf5_pure_core::__private::DataspaceExt;
use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::MetadataBytesExt;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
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
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
#[cfg(test)]
use hdf5_pure_core::UserblockSize;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_core::VlenStringReadOptions;
use hdf5_pure_data::__private as read_execution;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::NumericDecoder;
use hdf5_pure_data::__private::NumericReadTarget;
use hdf5_pure_data::__private::RawReadSpec;
use hdf5_pure_data::__private::RawReadStorage;
use hdf5_pure_data::__private::ReadRegion;
use hdf5_pure_data::__private::RegionReadPlan;
use hdf5_pure_data::__private::RegionRequest;
use hdf5_pure_data::__private::{self as data, CheckedVlDescriptors, ElementDecoder};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutBody;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::FillValueMessage;
use hdf5_pure_format::__private::FillValueView;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkProjectionError;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::ObjectClass;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_format::__private::read;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::FileIdentity;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageBounds;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::OpeningMetadata;
#[cfg(feature = "fs")]
use hdf5_pure_metadata::__private::SharedTableSummary;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::chunk_index::ChunkFiltering;
use hdf5_pure_metadata::__private::global_heap;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v1::GroupEntry;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::group::v2::ChildLookup;
use hdf5_pure_metadata::__private::group::v2::storage::{
    DenseLinkInspectionError, GroupLinkInspectionError,
};
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
use hdf5_pure_metadata::__private::shared_message::SourceResolver;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_metadata::__private::superblock::LocatedSuperblock;

use self::sync::{ClosedFlag, HandleLock, RevisionCounter, SessionLock, Shared};
use crate::LinkPhaseChange;
use crate::appender::{BufferedAppender, OwnedBufferedAppender};
use crate::chunk_cache::{CachePass, ChunkCache, ChunkCacheConfig, ChunkCacheStats};
use crate::chunked_read::ChunkRead;
use crate::chunked_write::{PartialEdgeFiltering, PartialEdgeFilteringExt};
use crate::data_read;
use crate::edit::AppendBuilder;
use crate::edit::AppendGeometry;
use crate::edit::AppendOptions;
use crate::edit::AppendTarget;
#[cfg(any(feature = "fs", test))]
use crate::edit::OpeningSession;
use crate::edit::PersistedFreeSpacePolicy;
use crate::edit::StagedChild;
use crate::edit::StagedKind;
use crate::edit::StagedMeta;
use crate::edit::StagedObject;
use crate::edit::SyncPolicy;
use crate::edit::WriteEngine;
use crate::element::H5Element;
use crate::error::{Error, FormatError};
#[cfg(doc)]
use crate::file_create_properties::FileCreateProperties;
use crate::file_lock::{self, FileLocking, OpenIntent, OpenTarget, WriteMarkPolicy};
use crate::file_space_info::FileSpaceInfo;
use crate::file_writer::source::AttributeReconstruction;
use crate::filter_pipeline::FilterPipeline;
use crate::filter_pipeline::RetainedFilterPipeline;
use crate::free_sections::FreeSections;
use crate::free_sections::PersistedFreeSections;
use crate::free_sections::PersistedFreeSectionsExt;
use crate::free_sections::ReusableSpaceStats;
use crate::layout_info::{
    Chunk, ChunkExt, ChunkIndex, ChunkIndexExt, ContiguousStorage, Filter, FilterExt, Layout,
};
use crate::libver::LibVer;
use crate::link_phase_change::LinkPhaseChangeExt;
use crate::object_path::{LinkName, LinkNameBuf, ObjectPath, ObjectPathBuf};
use crate::source::BytesSource;
use crate::source::MetadataCacheConfig;
use crate::source::MetadataCacheStats;
use crate::source::MetadataCachingSource;
use crate::source::OpenedSource;
use crate::source::OriginalSource;
#[cfg(test)]
use crate::source::PhysicalView;
#[cfg(all(feature = "std", any(test, doc)))]
use crate::source::ReadSeekSource;
use crate::source::Source;
use crate::source::SourceReader;
use crate::source::ValidatedSource;
use crate::swmr_source::ChecksumMismatchError;
#[cfg(all(doc, feature = "fs"))]
use crate::swmr_source::SWMR_METADATA_READ_ATTEMPTS;
#[cfg(feature = "fs")]
use crate::swmr_source::SwmrSource;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};
use crate::types;
#[expect(
    deprecated,
    reason = "Dataset::dtype returns deprecated DType for compatibility"
)]
use crate::types::DType;

#[cfg(feature = "fs")]
mod fs;
mod opened_source;
mod parsed_header;
mod sync;

#[cfg(feature = "fs")]
pub use self::fs::is_hdf5;
pub(crate) use parsed_header::ParsedHeader;

#[cfg(all(test, feature = "fs"))]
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

    pub(crate) fn len(&self) -> u64 {
        #[cfg(feature = "std")]
        {
            self.file.source().len()
        }
        #[cfg(not(feature = "std"))]
        {
            match &self.backing {
                RawChunkBacking::Empty => 0,
                RawChunkBacking::InMemory(bytes) => ReadAt::len(bytes.as_slice()),
                RawChunkBacking::Streaming(source) => source.len(),
            }
        }
    }

    pub(crate) fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        #[cfg(feature = "std")]
        {
            self.file.source().read_at(offset, buf)
        }
        #[cfg(not(feature = "std"))]
        {
            match &self.backing {
                RawChunkBacking::Empty => BytesSource::new(&[]).read_at(offset, buf),
                RawChunkBacking::InMemory(bytes) => {
                    BytesSource::new(bytes.as_slice()).read_at(offset, buf)
                }
                RawChunkBacking::Streaming(source) => source.read_at(offset, buf),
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
    /// edit queues + append geometry cache) behind a lock, so owned handles can
    /// both read and mutate in place. Handle write methods route to the engine,
    /// and `File::commit` applies staged structural edits.
    ///
    /// Reads go through the session's handle-backed image through
    /// [`with_engine`](FileInner::with_engine). Boxed to keep the `Backend` enum small.
    #[cfg_attr(
        not(any(feature = "fs", test)),
        expect(
            dead_code,
            reason = "constructed by `reader::fs` and portable edit tests"
        )
    )]
    Edit(Box<SessionLock<WriteEngine>>),
}

impl Backend {
    fn positioned_source(&self) -> Option<&dyn Source> {
        match self {
            #[cfg(feature = "std")]
            Self::Streaming(source) => Some(source.as_ref()),
            #[cfg(not(feature = "std"))]
            Self::Streaming(source) => Some(source.as_source()),
            #[cfg(feature = "fs")]
            Self::Swmr(source) => Some(source.as_ref()),
            Self::InMemory(_) | Self::Edit(_) => None,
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

/// Where an object handle's header sits, and what that answer holds as of.
///
/// A handle names its object — by path, or by the address a reference gave it —
/// and this is a memo of what that name last resolved to. See
/// [`FileInner::locate`], which takes one, and the two counters it reads.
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
/// [`FileInner::locate`].
#[derive(Clone, Copy)]
struct Revisions {
    content: u64,
    address: u64,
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

/// Where a [`Dataset`] or [`Group`] handle stands with respect to the staged
/// set, worked out by [`FileInner::staged_standing`].
///
/// A handle names its object by path, and a path can mean an object in the
/// file, an object this session has staged, or — for a handle *born* onto a
/// staged creation — nothing at all, once that creation is withdrawn. The third
/// is why the handle carries a mark of its own: without one, a withdrawal is
/// indistinguishable from a commit, and the handle would silently start
/// answering for whatever the file holds at the path, which in the case that
/// produces it is the object the session is deleting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Standing {
    /// Resolve the path against the file, as a handle opened by name does.
    Live,
    /// A creation this session staged owns the path and no commit has written
    /// it: [`Error::NotCommitted`] for anything needing its bytes.
    Pending,
    /// This handle was made onto a staged creation that has since been
    /// withdrawn, by a deletion or by a discard of the staged set:
    /// [`Error::StagingWithdrawn`].
    Withdrawn,
}

/// A borrowed `Source` view over a [`File`]'s backend, used by the
/// streaming-capable read paths so one call site serves both backends.
pub(crate) enum SourceView<'a> {
    Mem(&'a [u8]),
    #[cfg(feature = "std")]
    Stream(&'a (dyn Source + Send + Sync)),
    #[cfg(not(feature = "std"))]
    Stream(&'a (dyn Source + Send)),
}

impl Source for SourceView<'_> {
    fn len(&self) -> u64 {
        match self {
            SourceView::Mem(b) => ReadAt::len(*b),
            SourceView::Stream(s) => s.len(),
        }
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        match self {
            SourceView::Mem(b) => BytesSource::new(*b).read_at(offset, buf),
            SourceView::Stream(s) => s.read_at(offset, buf),
        }
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        match self {
            SourceView::Mem(b) => BytesSource::new(*b).read_metadata_at(offset, len),
            SourceView::Stream(s) => s.read_metadata_at(offset, len),
        }
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        match self {
            SourceView::Mem(_) => Ok(0),
            SourceView::Stream(s) => s.metadata_origin(),
        }
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        match self {
            SourceView::Mem(bytes) => {
                let range = FileRange::new(PhysicalAddress::new(offset), len.to_u64())?;
                MetadataBytes::borrowed(range, range.slice(bytes)?)
            }
            SourceView::Stream(s) => s.read_metadata(offset, len),
        }
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        match self {
            // A whole-file buffer is already the cache, and holds no second one.
            SourceView::Mem(_) => None,
            SourceView::Stream(s) => s.metadata_cache_stats(),
        }
    }

    fn reset_metadata_cache_stats(&self) {
        match self {
            SourceView::Mem(_) => {}
            SourceView::Stream(s) => s.reset_metadata_cache_stats(),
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
/// - The locking policy (`H5Pset_file_locking`) applies to the read-write opens and to
///   `File::create_with_options`. Readers and the SWMR writer run without a lock by design, so
///   they ignore it.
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
/// | `H5Fopen(RDONLY)`, default sec2 | `File::open` / `open_with_options` | **Genuine (read-only, bounded)** | Positioned, on-demand metadata and chunk reads without a lock, keeping peak memory near one chunk. |
/// | user-supplied read driver (cf. `H5Pset_driver`) | [`File::from_source`](crate::File::from_source) / [`from_source_with_options`](crate::File::from_source_with_options), over the [`Source`] trait | **Genuine (read-only, bounded)** | The same on-demand reads over bytes that are not a path: an object store addressed by range request, or a sandboxed guest handed byte ranges by its host. A read that comes back short is rejected. |
/// | `H5Pset_fapl_core` / `H5Pset_file_image` | [`File::from_bytes`](crate::File::from_bytes) / [`FileBuilder::finish`](crate::FileBuilder::finish) | **Genuine** | Read an in-memory file image, or build one into a `Vec<u8>`. |
/// | `H5Fopen(RDWR)` | `File::open_rw` / `open_rw_with_options` | **Genuine (read-write)** | Reads, appends, and staged edits with [`commit`](crate::File::commit). Uses bounded positioned I/O for every file supported for editing, including files with a pre-v2 superblock, a userblock, or non-persistent PAGE allocation. Non-persistent PAGE commits place new allocations in fresh typed pages without reusing or reclaiming old space. |
/// | `H5F_ACC_SWMR_READ` / `H5F_ACC_SWMR_WRITE` | `File::open_swmr` / `open_swmr_writer` (`*_with_options`) | **Genuine** | No OS lock. The reader uses positioned I/O without buffering the whole file, refreshes the file length and superblock on demand, and applies configured metadata caches. The writer uses bounded positioned I/O, applies configured metadata caches, raises the superblock SWMR-write flag (a v3 superblock is required, as in the C library), and appends alone. |
/// | superblock status flags (`h5clear --status`) | checked by `File::open`, [`from_source`](crate::File::from_source), `open_rw`, `open_swmr`, and `open_swmr_writer`, and cleared by `File::clear_status_flags` | **Genuine** | Rejects a file marked as open for writing with [`Error::FileMarkedInUse`], as `H5Fopen` does. `File::open_swmr` follows a SWMR-marked file and rejects a half-set mark. Applies to version-3 superblocks only, matching libhdf5. [`File::from_bytes`](crate::File::from_bytes) and `mat::from_file` skip this check because they parse an in-memory buffer. |
/// | no C counterpart | [`with_write_mark_policy`](Self::with_write_mark_policy), [`WriteMarkPolicy`] | **Behavioral** | Whether a read-only open proceeds past a file marked open for write with write-access bit 0 set and SWMR-write bit 2 clear, which `File::open_swmr` rejects. `AllowSnapshot` accepts write-access alone and rejects files with SWMR-write set. The caller must ensure the writer has flushed ([`File::sync`](crate::File::sync) or a clean close). The snapshot open does not check this. It admits nothing else: a SWMR pair belongs to `File::open_swmr`, and `File::open_rw` and `File::open_swmr_writer` are rejected whatever it says. The default `Refuse` is what `H5Fopen` does (`H5F_open` in `H5Fint.c`, HDF5 2.2.0), and `H5Fopen` offers no override at all: `h5clear` is its one way through, and it edits the file. |
/// | `H5Pset_file_locking` + `HDF5_USE_FILE_LOCKING` | [`with_locking`](Self::with_locking), [`FileLocking`] | **Genuine** | Exclusive non-blocking advisory lock on read-write opens and on `File::create_with_options`, returning [`Error::FileLocked`] if another process, or a handle still open in this one, holds a lock. The environment-variable override recognizes the same values as the C library. Readers and the SWMR writer run without a lock by design and ignore the setting. |
/// | `H5Fget_libver_bounds` (read) | [`File::libver_bound`](crate::File::libver_bound) | **Read-only** | Reports the low library-version bound the superblock version implies. |
/// | `H5Pset_cache` (`rdcc`) / `H5Pset_chunk_cache` (`dapl`) | [`with_chunk_cache`](Self::with_chunk_cache), [`DatasetAccessProperties::with_chunk_cache`](crate::DatasetAccessProperties::with_chunk_cache) | **Genuine (all backends)** | A cache of decompressed chunks and parsed indexes, 1 MiB in 16 slots by default. `rdcc_nslots` and `rdcc_nbytes` map directly. There is no write coalescing, since a mutation clears the cache, and no `rdcc_w0`, for the reason below. [`Dataset::chunk_cache_stats`](crate::Dataset::chunk_cache_stats) reports what it did. |
/// | `H5Pset_mdc_config` | [`with_metadata_cache`](Self::with_metadata_cache), [`MetadataCacheConfig`] | **Behavioral (partial)** | A byte budget for a metadata-read LRU on positioned, custom-source, SWMR reader, SWMR writer, and read-write opens, off by default. [`File::metadata_cache_stats`](crate::File::metadata_cache_stats) reports what it did (`H5Fget_mdc_hit_rate` and `H5Fget_mdc_size`) and [`File::reset_metadata_cache_stats`](crate::File::reset_metadata_cache_stats) clears the counters (`H5Freset_mdc_hit_rate_stats`). Of `H5AC_cache_config_t` this is `max_size`, and [the metadata cache](#the-metadata-cache-h5pset_mdc_config) below covers what the other 29 fields would mean here. |
/// | no C counterpart | [`with_sync_policy`](Self::with_sync_policy), [`SyncPolicy`], [`File::sync`](crate::File::sync) | **Behavioral** | `Always` requests durability at publication barriers. `OnClose` defers durability until explicit synchronization or session closure, and holds freed space back from reuse, persisted manager updates, and truncation until synchronization runs or deferred frees reach 16 MiB. Immediate appends preserve allocation and reference ordering under both policies, including with explicit page buffering. Page-buffered staged commits can retain writes after returning. |
/// | `H5Pset_page_buffer_size` | [`with_page_buffer_size`](Self::with_page_buffer_size) | **Genuine** | A write buffer with a byte budget. Staged commit writes can remain buffered across operations. Immediate appends drain pending writes at allocation and reference publication boundaries. Requires `SyncPolicy::OnClose`, a version-3 superblock, a budget of at least one merge page, and persisted free space on PAGE files. SWMR writers reject it. The editor marks the file for the session lifetime. Off by default. |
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
/// ([#367](https://github.com/CramBL/hdf5-pure/issues/367)), so a hit costs about the same at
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
    locking: FileLocking,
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
            locking: FileLocking::Enabled,
            libver_bounds: None,
            sync_policy: SyncPolicy::Always,
            page_buffer_size: 0,
            write_mark_policy: WriteMarkPolicy::Refuse,
            persisted_free_space_policy: PersistedFreeSpacePolicy::Tolerant,
        }
    }

    /// Configure the bounded streaming metadata cache.
    #[doc(alias = "H5Pset_mdc_config")]
    pub const fn with_metadata_cache(mut self, metadata_cache: MetadataCacheConfig) -> Self {
        self.metadata_cache = metadata_cache;
        self
    }

    /// Configure the per-dataset raw chunk cache used by datasets opened from
    /// this file. This is the `H5Pset_cache`-style file-wide default.
    #[doc(alias = "H5Pset_cache")]
    pub const fn with_chunk_cache(mut self, chunk_cache: ChunkCacheConfig) -> Self {
        self.chunk_cache = chunk_cache;
        self
    }

    /// Set the OS advisory file-locking policy for the read-write opens and for
    /// `File::create_with_options`.
    ///
    /// Defaults to [`FileLocking::Enabled`]. Use [`FileLocking::Disabled`] only
    /// when an external mechanism already guarantees single-writer access, or
    /// [`FileLocking::BestEffort`] on a filesystem (such as some network mounts)
    /// where the OS lock is unavailable. Setting `HDF5_USE_FILE_LOCKING` in the
    /// environment overrides this, as in the C library.
    ///
    /// Readers and `File::open_swmr_writer` skip locking by design and ignore
    /// this.
    #[doc(alias = "H5Pset_file_locking")]
    pub const fn with_locking(mut self, locking: FileLocking) -> Self {
        self.locking = locking;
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
    pub const fn with_libver_bounds(mut self, low: LibVer, high: LibVer) -> Self {
        self.libver_bounds = Some((low, high));
        self
    }

    /// Selects the durability policy for a read-write editing session.
    ///
    /// The default is [`SyncPolicy::Always`]. [`SyncPolicy::OnClose`] defers durability until
    /// [`File::sync`] or session closure, and holds freed space back from reuse, persisted
    /// free-space manager updates, and truncation until synchronization runs or deferred frees reach
    /// 16 MiB. Immediate appends issue their writes in publication order under either policy,
    /// including with an explicit page buffer. Page-buffered staged commits can retain writes after
    /// returning.
    ///
    /// Read-only opens ignore this setting.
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
    /// - PAGE storage without persisted free space
    /// - A superblock older than version 3
    /// - [`SyncPolicy::Always`]
    /// - A SWMR writer
    ///
    /// `File::create_with_options` rejects an incompatible creation/access pair before
    /// writing the file. Read-only opens ignore this setting.
    #[doc(alias = "H5Pset_page_buffer_size")]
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
    ///   already holds;
    /// - the OS advisory lock, a separate guard with its own policy
    ///   ([`with_locking`](Self::with_locking)).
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

    /// Return the configured file-locking policy.
    pub const fn locking(&self) -> FileLocking {
        self.locking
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
    backend: Backend,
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
    /// Set by [`File::close`] to seal a read-write file: after it, a write
    /// through any surviving [`Dataset`]/[`Group`] handle or [`File`] clone
    /// returns [`Error::FileClosed`]. Reads still work. Only ever set on a
    /// `Backend::Edit` file.
    closed: ClosedFlag,
    /// How many times a write session has been given the chance to change this
    /// file's bytes, counted so an owned [`Dataset`] handle can tell that the
    /// object header it parsed no longer says what the file says.
    ///
    /// Advanced by every operation that reaches the write engine; see
    /// [`FileInner::with_engine_mut`], which is the only thing that advances
    /// either counter. Never advances for a read-only or streaming file, whose
    /// bytes cannot move under a handle at all.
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
        if self.closed.is_closed() {
            return;
        }
        let Backend::Edit(m) = &self.backend else {
            return;
        };
        m.with_mut(|session| {
            session.close_session(self.swmr_write).ok();
        });
    }
}

impl FileInner {
    /// Opens an HDF5 file from any [`Source`], reading metadata and chunks on
    /// demand as `FileInner::open` does.
    pub fn from_source<S: Source + Send + Sync + 'static>(source: S) -> Result<Self, Error> {
        Self::from_source_with_options(source, FileAccessProperties::new())
    }

    /// Open an HDF5 file from any [`Source`] with explicit access properties.
    pub fn from_source_with_options<S: Source + Send + Sync + 'static>(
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
        Ok(Self::from_parts(
            backend,
            access_mode,
            superblock,
            widths,
            opened,
            None,
            properties,
        ))
    }

    /// Open an HDF5 file from an in-memory byte vector.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, Error> {
        Self::from_bytes_with_options(data, FileAccessProperties::new())
    }

    /// Open an HDF5 file from an in-memory byte vector with explicit access properties.
    pub fn from_bytes_with_options(
        data: Vec<u8>,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        let (superblock, widths, opened) = Self::parse_superblock(data.as_slice())?;
        opened.require_complete(data.len() as u64)?;
        #[cfg(feature = "std")]
        let backend = Backend::InMemory(data);
        #[cfg(not(feature = "std"))]
        let backend = Backend::InMemory(Arc::new(data));
        Ok(Self::from_parts(
            backend,
            AccessMode::ReadOnly,
            superblock,
            widths,
            opened,
            None,
            properties,
        ))
    }

    /// Wraps an existing [`WriteEngine`] with a fresh extension-metadata read.
    ///
    /// # Errors
    ///
    /// Returns the configuration and address errors of
    /// [`from_opening_session`](Self::from_opening_session).
    #[cfg(any(test, doc))]
    fn from_rw_session(
        session: WriteEngine,
        properties: FileAccessProperties,
    ) -> Result<Self, Error> {
        Self::from_opening_session(OpeningSession::from_engine(session), properties)
    }

    /// Constructs a reader after configuring the opening session and consuming current metadata.
    ///
    /// # Errors
    ///
    /// Returns configuration errors from [`OpeningSession::into_reader_parts`] or address
    /// errors from [`ImageBounds::reconcile`].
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
        Ok(Self::from_parts(
            Backend::Edit(Box::new(SessionLock::new(session))),
            AccessMode::ReadWrite,
            superblock,
            widths,
            opened,
            extension,
            properties,
        ))
    }

    /// After the caller has confirmed a [`Backend::Edit`] backend, gate the
    /// mutation: refuse a sealed file with [`Error::FileClosed`], and in
    /// SWMR-writer mode refuse a staged edit (`staged = true`) with
    /// [`Error::SwmrStagedUnsupported`] — only immediate appends are allowed.
    fn check_mutable(&self, staged: bool) -> Result<(), Error> {
        if self.closed.is_closed() {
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
    /// This is the same gate the locking helpers apply before locking, split out
    /// so a public method taking a user closure can report a read-only or sealed
    /// file up front, run the closure with no lock held, and take the lock only
    /// to record the result (issue #200).
    fn check_staged_writable(&self) -> Result<(), Error> {
        match &self.backend {
            Backend::Edit(_) => self.check_mutable(true),
            _ => Err(Error::ReadOnly),
        }
    }

    /// Runs an operation against the editing session and updates handle revisions.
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
        let Backend::Edit(m) = &self.backend else {
            return Err(Error::ReadOnly);
        };
        self.check_mutable(matches!(change, Change::Relocating))?;
        let (out, change) = m.with_mut(|engine| {
            let root = engine.superblock().root_group_address();
            let out = f(engine);
            let change = if root == engine.superblock().root_group_address() {
                change
            } else {
                Change::Relocating
            };
            (out, change)
        });
        self.note(change);
        out
    }

    /// Record that an operation of kind `change` has run against this file.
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
    /// file's bytes. A [`Dataset`] handle whose header was parsed at this value
    /// still holds what the file holds.
    fn content_revision(&self) -> u64 {
        self.content_revision.load()
    }

    /// How many times a write session has been given the chance to move an
    /// object header. An address worked out at this value still names its
    /// object.
    fn address_revision(&self) -> u64 {
        self.address_revision.load()
    }

    /// Work out where a handle's object header sits now, and say what that
    /// answer holds as of.
    ///
    /// One rule, in the order it is written. An address nothing has moved since
    /// still names its object, whichever way the handle names it — which is what
    /// keeps an in-place append anywhere in the file from making every handle
    /// walk its path again. Past that, a handle opened by `path` looks its
    /// object up, which follows it wherever a commit put it, and one reached by
    /// object reference has no name to look up: `memo` held the only address it
    /// will ever have, and the bytes a relocated header vacates still parse as
    /// the object that left them, so there is nothing left to read.
    ///
    /// Both counters are read *before* the resolution, never after: a value
    /// taken afterwards could name a state the address predates, and a handle
    /// that memoized that pairing would go on answering from a header a commit
    /// had already moved. Taken beforehand, a concurrent change makes the
    /// pairing merely stale — which the next use notices, so long as it is the
    /// next *use*. A commit running on another thread between this read and the
    /// bytes it labels is not ordered against either, so a handle shared across
    /// threads can still serve one read from a header a concurrent commit had
    /// moved. What these counters order is a handle against edits already made,
    /// not against one in flight. The callers that classify what they resolved
    /// to — [`Dataset::resolved`], [`Group::header_address`] — parse that header
    /// in the same unordered window, so a commit landing inside it can also make
    /// a live handle report [`Error::NotADataset`] or
    /// [`Error::NotAGroup`] for an object whose kind
    /// never changed. That is the same staleness reporting itself instead of
    /// answering, which is the better half of the trade.
    fn locate(
        &self,
        path: Option<&ObjectPathBuf>,
        memo: Option<Resolution>,
    ) -> Result<Resolution, Error> {
        let revisions = self.revisions();
        // A handle with no memo has never resolved, so its path is walked until it has a physical
        // address to memoize.
        Ok(revisions.at(match (path, memo) {
            (_, Some(memo)) if revisions.address == memo.address_revision => memo.address,
            (Some(path), _) => self.resolve_path(&path.as_path())?,
            (None, _) => return Err(Error::StaleHandle),
        }))
    }

    /// [`locate`](Self::locate), reported as [`Error::NotCommitted`] when this
    /// session has the path *staged* rather than written, and as
    /// [`Error::StagingWithdrawn`] when the staging a handle was born onto is
    /// gone.
    ///
    /// Every handle onto a staged object comes through here, so the distinction
    /// between "there is no such object", "there is one, and `commit` has not
    /// written it yet" and "the one this handle names has been withdrawn" is
    /// made in one place rather than at each caller.
    ///
    /// The staged set is consulted *before* the file for a handle that has never
    /// resolved, because a staged creation can sit on a path the file still
    /// holds: a delete and a create in one commit replace the object there
    /// (issue #305), and until that commit runs the old bytes are still
    /// perfectly readable. Answering from them would hand the caller the object
    /// their handle was explicitly not opened onto.
    ///
    /// `birth` is the handle's own [`Standing`] input — `None` for one opened
    /// onto an object in the file. This question is keyed by path alone, so a
    /// born handle whose creation was withdrawn and replaced by one of the other
    /// kind at the same path reports `NotCommitted` here where
    /// [`staged_dataset_view`](Self::staged_dataset_view) tells it apart; both
    /// refuse, and neither answers from the file.
    fn locate_staged(
        &self,
        path: Option<&ObjectPathBuf>,
        memo: Option<Resolution>,
        birth: Option<u64>,
    ) -> Result<Resolution, Error> {
        if let (None, Some(named)) = (memo, path) {
            match self.staged_standing(named, birth) {
                Standing::Pending => return Err(Error::NotCommitted(named.to_string())),
                Standing::Withdrawn => return Err(Error::StagingWithdrawn(named.to_string())),
                Standing::Live => {}
            }
        }
        match self.locate(path, memo) {
            Err(Error::Format(FormatError::PathNotFound(missing))) => {
                match path.and_then(|named| self.staged_object(named)) {
                    Some(_) => Err(Error::NotCommitted(reported_path(path))),
                    None => Err(Error::Format(FormatError::PathNotFound(missing))),
                }
            }
            other => other,
        }
    }

    /// Run `f` against this file's write session, or `None` when there is none
    /// (a read-only file stages nothing, so it has nothing to be asked about).
    fn query_engine<R>(&self, f: impl FnOnce(&WriteEngine) -> R) -> Option<R> {
        match &self.backend {
            Backend::Edit(m) => Some(m.with(f)),
            _ => None,
        }
    }

    /// What this session has staged at `path`, if anything. See
    /// [`WriteEngine::staged_object`] for the rule.
    fn staged_object(&self, path: &ObjectPathBuf) -> Option<StagedObject> {
        self.query_engine(|e| e.staged_object(path)).flatten()
    }

    /// Where a handle naming `path` stands: whether the object it addresses is
    /// one the file holds, one this session has staged, or one whose staging has
    /// been withdrawn under it.
    ///
    /// `birth` is the session's [staged generation](WriteEngine::staged_generation)
    /// as of the moment the handle was made onto a staged creation, and `None`
    /// for every handle opened onto an object in the file. It is what separates
    /// the two ways a staged path can stop being staged, which otherwise look
    /// identical from here and which a handle must not confuse: the commit
    /// published it, or a [`Group::delete`] or a discard of the staged set
    /// withdrew it. A withdrawn creation can leave the file's own object at that
    /// path, and the handle must not resolve to it.
    ///
    /// Both halves come from one lock, so a commit cannot land between them and
    /// pair a generation with a staged set from the other side of it.
    ///
    /// A file with no write session stages nothing, so every handle onto one is
    /// live. That includes the `birth`-carrying arm, which such a file cannot
    /// produce: a handle holds its [`FileInner`] alive and a backend never
    /// changes under one, so the case is unreachable rather than merely unlikely.
    fn staged_standing(&self, path: &ObjectPathBuf, birth: Option<u64>) -> Standing {
        let Some((generation, discarded, staged)) = self.query_engine(|e| {
            (
                e.staged_generation(),
                birth.is_some_and(|birth| e.generation_discarded(birth)),
                e.staged_object(path).is_some(),
            )
        }) else {
            return Standing::Live;
        };
        match birth {
            Some(_) if discarded => Standing::Withdrawn,
            // A commit has taken this session's staged set since the handle was
            // made, so what it names is in the file (or was deleted from it
            // afterwards, which resolving the path reports).
            Some(birth) if birth != generation => Standing::Live,
            Some(_) if !staged => Standing::Withdrawn,
            _ if staged => Standing::Pending,
            _ => Standing::Live,
        }
    }

    /// What a dataset staged at `path` says about itself before it is written,
    /// for a handle whose staged generation at birth was `birth`.
    ///
    /// `Ok(None)` means the handle should read the file: either nothing is
    /// staged there, or a commit has published what was. The
    /// [`Error::StagingWithdrawn`] arm is [`staged_standing`](Self::staged_standing)'s,
    /// decided under the same lock — and told apart by *kind* here, since a
    /// dataset creation withdrawn and replaced by a group at the same path
    /// leaves nothing for this handle to answer from either.
    fn staged_dataset_view(
        &self,
        path: &ObjectPathBuf,
        birth: Option<u64>,
    ) -> Result<Option<StagedMeta>, Error> {
        let Some((generation, discarded, meta)) = self.query_engine(|e| {
            (
                e.staged_generation(),
                birth.is_some_and(|birth| e.generation_discarded(birth)),
                e.staged_dataset_meta(path),
            )
        }) else {
            return Ok(None);
        };
        match birth {
            Some(_) if discarded => Err(Error::StagingWithdrawn(path.to_string())),
            Some(birth) if birth != generation => Ok(None),
            Some(_) if meta.is_none() => Err(Error::StagingWithdrawn(path.to_string())),
            _ => Ok(meta),
        }
    }

    /// The session's staged generation now, for a handle being made onto a
    /// creation staged in it. `None` on a file with no write session, which
    /// stages nothing and so makes no such handle.
    fn staged_generation(&self) -> Option<u64> {
        self.query_engine(WriteEngine::staged_generation)
    }

    /// The direct children `parent` gains from this session's staged creations.
    fn staged_children(&self, parent: &ObjectPathBuf) -> StagedChildren {
        self.query_engine(|e| e.staged_children(parent))
            .unwrap_or_default()
    }

    /// The revisions to label a resolution that is about to be worked out with.
    fn revisions(&self) -> Revisions {
        Revisions {
            content: self.content_revision(),
            address: self.address_revision(),
        }
    }

    /// A `Source` view over the backend, for the streaming-capable paths.
    pub(crate) fn source(&self) -> SourceView<'_> {
        match &self.backend {
            Backend::InMemory(v) => SourceView::Mem(v.as_slice()),
            #[cfg(feature = "std")]
            Backend::Streaming(s) => SourceView::Stream(s.as_ref()),
            #[cfg(not(feature = "std"))]
            Backend::Streaming(s) => SourceView::Stream(s.as_source()),
            #[cfg(feature = "fs")]
            Backend::Swmr(s) => SourceView::Stream(s.as_ref()),
            // An editing session's bytes live behind a lock and cannot be lent out as a
            // borrowed view. Read paths that reach every backend use
            // [`with_source`](Self::with_source).
            Backend::Edit(_) => SourceView::Mem(&[]),
        }
    }

    /// Calls `f` with the backend's original byte-offset interface.
    ///
    /// Holds the write-engine lock for editable backends during the callback. The callback uses
    /// the supplied source for accesses to this backend.
    pub(crate) fn with_source<R>(&self, f: impl FnOnce(&dyn Source) -> R) -> R {
        match &self.backend {
            Backend::InMemory(v) => f(&BytesSource::new(v.as_slice())),
            #[cfg(feature = "std")]
            Backend::Streaming(s) => f(s.as_ref()),
            #[cfg(not(feature = "std"))]
            Backend::Streaming(s) => f(s.as_source()),
            #[cfg(feature = "fs")]
            Backend::Swmr(s) => f(s.as_ref()),
            Backend::Edit(m) => m.with(|core| f(core.image())),
        }
    }

    /// Calls `f` through [`with_source`](Self::with_source), retrying SWMR checksum mismatches.
    ///
    /// # Errors
    ///
    /// Propagates the error from `f` after any retry performed by
    /// [`retry_swmr_checksum`](Self::retry_swmr_checksum).
    fn try_with_source<R, E: ChecksumMismatchError>(
        &self,
        mut f: impl FnMut(&dyn Source) -> Result<R, E>,
    ) -> Result<R, E> {
        self.retry_swmr_checksum(|| self.with_source(&mut f))
    }

    /// Calls `f` through [`with_opened_source`](Self::with_opened_source), retrying SWMR checksum
    /// mismatches.
    ///
    /// # Errors
    ///
    /// Propagates the error from `f` after any retry performed by
    /// [`retry_swmr_checksum`](Self::retry_swmr_checksum).
    fn try_with_opened_source<R, E: ChecksumMismatchError>(
        &self,
        mut f: impl FnMut(&OpenedSource<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        self.retry_swmr_checksum(|| self.with_opened_source(&mut f))
    }

    /// Calls `f` with the original backend, image format, and current superblock, retrying SWMR
    /// checksum mismatches.
    ///
    /// Locks the write engine for editable backends during `f` and passes the engine's current
    /// superblock.
    ///
    /// # Errors
    ///
    /// Propagates the error from `f` after any retry performed by
    /// [`retry_swmr_checksum`](Self::retry_swmr_checksum).
    fn try_with_opened_source_and_superblock<R, E: ChecksumMismatchError>(
        &self,
        mut f: impl FnMut(&OpenedSource<'_>, &Superblock) -> Result<R, E>,
    ) -> Result<R, E> {
        self.retry_swmr_checksum(|| self.with_opened_source_and_superblock(&mut f))
    }

    /// Runs `f` once on non-SWMR backends and through [`SwmrSource::retry_checksum_read`] on a
    /// SWMR backend.
    ///
    /// # Errors
    ///
    /// Returns the error from `f` on non-SWMR backends, on the first error that is not a checksum
    /// mismatch, or after [`SWMR_METADATA_READ_ATTEMPTS`] checksum mismatches on a SWMR backend.
    fn retry_swmr_checksum<R, E: ChecksumMismatchError>(
        &self,
        mut f: impl FnMut() -> Result<R, E>,
    ) -> Result<R, E> {
        match &self.backend {
            #[cfg(feature = "fs")]
            Backend::Swmr(swmr) => swmr.retry_checksum_read(|_| f()),
            Backend::InMemory(_) | Backend::Streaming(_) | Backend::Edit(_) => f(),
        }
    }

    /// Runs `on_source` against the read-write session's file image while holding its lock.
    fn with_engine<R>(
        engine: &SessionLock<WriteEngine>,
        on_source: impl FnOnce(&dyn Source) -> R,
    ) -> R {
        engine.with(|core| on_source(core.image()))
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

    /// Constructs shared file state with a prepared table or a fresh best-effort table read.
    ///
    /// An unreadable extension, message, or shared-message table is represented by an absent table.
    fn from_parts(
        backend: Backend,
        access_mode: AccessMode,
        superblock: Superblock,
        widths: FormatWidths,
        opened: ImageBounds,
        extension: Option<OpeningMetadata>,
        access_properties: FileAccessProperties,
    ) -> Self {
        let mut file = FileInner {
            backend,
            access_mode,
            #[cfg(feature = "fs")]
            identity: None,
            superblock,
            widths,
            opened,
            sohm_table: None,
            access_properties,
            closed: ClosedFlag::new(false),
            content_revision: RevisionCounter::new(0),
            address_revision: RevisionCounter::new(0),
            swmr_write: false,
        };
        file.sohm_table = match extension {
            Some(extension) => extension.into_table(),
            None => file.read_sohm_table(),
        };
        file
    }

    /// Parses the File Space Info message from the superblock extension, or returns `None` if the
    /// file has no superblock extension or the extension holds no such message.
    ///
    /// # Errors
    ///
    /// Returns the error of the extension's address, its object header, or the message that does
    /// not parse, such as [`FormatError::InvalidFileSpacePageSize`] for a page size outside
    /// 512 bytes to 1 GiB.
    fn parse_file_space_info(&self) -> Result<Option<FileSpaceInfo>, FormatError> {
        if let Backend::Edit(engine) = &self.backend {
            return engine.with(WriteEngine::parse_file_space_info);
        }
        let Some(rel) = self.superblock.superblock_extension_address() else {
            return Ok(None);
        };
        if rel.is_undefined(self.widths.offsets) {
            return Ok(None);
        }
        let abs = self.address_map().to_physical(rel)?.get();
        let header = self.parse_header(abs)?;
        let Some((_, body)) = header
            .message_bodies()
            .find(|(msg, _)| msg.msg_type == MessageType::FILE_SPACE_INFO)
        else {
            return Ok(None);
        };
        body.decode::<FileSpaceInfo>(self.widths)
            .map(|decoded| Some(decoded.into_value()))
    }

    /// Reads the shared-message master table declared in the superblock extension.
    ///
    /// On a SWMR backend, retries checksum mismatches while reading the extension and table.
    /// Returns `None` if the extension, message, or table cannot be read. The caller can read
    /// objects with inline metadata when the shared-message table is unavailable.
    fn read_sohm_table(&self) -> Option<Box<hdf5_pure_format::__private::SohmTable>> {
        match &self.backend {
            #[cfg(feature = "fs")]
            Backend::Swmr(_) => self
                .try_with_opened_source(|source| {
                    let physical = source.physical_view();
                    let widths = physical.widths();
                    let Some(address) = self
                        .superblock
                        .superblock_extension_address()
                        .filter(|address| !address.is_undefined(widths.offsets))
                    else {
                        return Ok(None);
                    };
                    let address = physical.address_map().to_physical(address)?;
                    let Some(message) =
                        SharedTableSummary::read(physical, self.access_mode, address)?
                            .into_message()?
                    else {
                        return Ok(None);
                    };
                    hdf5_pure_format::__private::SohmTable::read_from_source(
                        &physical.stored(),
                        &message,
                        widths.offsets,
                    )
                    .map(|table| Some(Box::new(table)))
                })
                .ok()
                .flatten(),
            _ => self.with_opened_source(|source| {
                OpeningMetadata::read(source.physical_view(), self.access_mode, &self.superblock)
                    .into_table()
            }),
        }
    }

    /// Returns the physical object-header position reached through hard and soft links.
    ///
    /// Resolves stored addresses with the opened backend's context. For an editing session,
    /// traverses under the engine lock with the current root from the engine's superblock.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`group_v2::resolve_link_path`] and the backend metadata reads.
    fn resolve_path(&self, path: &ObjectPath<'_>) -> Result<u64, Error> {
        let access = self.access_mode();
        Ok(match &self.backend {
            Backend::Edit(m) => m.with(|core| {
                let source = core.opened_source();
                let physical = source.physical_view();
                match physical.resident() {
                    Some(bytes) => group_v2::resolve_read_path_any_from_bytes(
                        bytes,
                        access,
                        core.superblock(),
                        core.widths(),
                        path,
                    ),
                    None => {
                        group_v2::resolve_read_path_any(physical, access, core.superblock(), path)
                    }
                }
            })?,
            _ => self.try_with_opened_source(|source| {
                let physical = source.physical_view();
                match physical.resident() {
                    Some(bytes) => group_v2::resolve_read_path_any_from_bytes(
                        bytes,
                        access,
                        &self.superblock,
                        self.widths,
                        path,
                    ),
                    None => {
                        group_v2::resolve_read_path_any(physical, access, &self.superblock, path)
                    }
                }
                .map_err(Error::from)
            })?,
        })
    }

    /// Returns the current root's physical file position.
    ///
    /// Reads the editing session's superblock for [`Backend::Edit`], since a commit can relocate
    /// the root. Other backends use this file's cached superblock.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the root address plus the effective base exceeds
    /// [`u64::MAX`].
    fn edit_root_address(&self) -> Result<u64, FormatError> {
        if let Backend::Edit(m) = &self.backend {
            return m.with(|core| {
                core.address_map()
                    .to_physical(core.superblock().root_group_address())
                    .map(PhysicalAddress::get)
            });
        }
        self.address_map()
            .to_physical(self.superblock.root_group_address())
            .map(PhysicalAddress::get)
    }

    /// Returns the access properties this file was opened with.
    pub const fn access_properties(&self) -> FileAccessProperties {
        self.access_properties
    }

    /// What this file's metadata cache has done, or `None` where the backend
    /// holds none.
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.with_opened_source(|source| source.metadata_cache_stats())
    }

    /// Zero those counters, keeping the cached entries.
    fn reset_metadata_cache_stats(&self) {
        self.with_opened_source(|source| source.reset_metadata_cache_stats());
    }

    /// Returns a reference to the parsed superblock.
    pub fn superblock(&self) -> &Superblock {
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
    pub fn file_size(&self) -> u64 {
        match &self.backend {
            Backend::Edit(m) => m.with(|core| core.image().len()),
            #[cfg(feature = "fs")]
            Backend::Swmr(swmr) => swmr.refreshed_len(),
            _ => self.source().len(),
        }
    }

    /// The minimum library version required to read this file, derived from its
    /// superblock version (the *low bound* of HDF5's `H5Fget_libver_bounds`).
    ///
    /// A version 3 superblock, for example, reports [`LibVer::V110`] because it
    /// was introduced in HDF5 1.10.
    pub fn libver_bound(&self) -> LibVer {
        LibVer::from_superblock_version(self.superblock.version())
    }

    /// Parses the datatype of the Datatype message in `header`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingMessage`] if `header` has no Datatype message, and [`Error::Format`]
    /// if the message does not parse.
    fn header_datatype(&self, header: &ObjectHeader) -> Result<read::Datatype, Error> {
        Ok(self
            .message_body(find_message_body(header, MessageType::DATATYPE)?)?
            .as_body()
            .decode::<read::Datatype>(())?
            .into_value())
    }

    fn parse_header(&self, address: u64) -> Result<ObjectHeader, FormatError> {
        let access = self.access_mode();
        match &self.backend {
            Backend::InMemory(v) => hdf5_pure_metadata::__private::object_header::parse_with_base(
                v.as_slice(),
                access,
                address.to_usize()?,
                self.widths,
                self.address_map().effective_base(),
            ),
            #[cfg(feature = "std")]
            Backend::Streaming(s) => {
                hdf5_pure_metadata::__private::object_header::parse_from_source(
                    &SourceReader::new(s.as_ref()),
                    access,
                    address,
                    self.widths,
                    self.address_map().effective_base(),
                )
            }
            #[cfg(not(feature = "std"))]
            Backend::Streaming(s) => {
                hdf5_pure_metadata::__private::object_header::parse_from_source(
                    &SourceReader::new(s.as_source()),
                    access,
                    address,
                    self.widths,
                    self.address_map().effective_base(),
                )
            }
            #[cfg(feature = "fs")]
            Backend::Swmr(s) => s.retry_checksum_read(|source| {
                hdf5_pure_metadata::__private::object_header::parse_from_source(
                    &SourceReader::new(source),
                    access,
                    address,
                    self.widths,
                    self.address_map().effective_base(),
                )
            }),
            Backend::Edit(m) => Self::with_engine(m, |s| {
                hdf5_pure_metadata::__private::object_header::parse_from_source(
                    &SourceReader::new(s),
                    access,
                    address,
                    self.widths,
                    self.address_map().effective_base(),
                )
            }),
        }
    }

    /// Resolves a base-relative object-header address to a [`Dataset`] or [`Group`].
    fn object_at_relative(
        file: &Shared<FileInner>,
        revisions: Revisions,
        rel_addr: RelativeAddress,
    ) -> Result<Object, Error> {
        if rel_addr == RelativeAddress::ZERO
            || rel_addr >= RelativeAddress::undefined(file.widths.offsets)
        {
            return Err(FormatError::InvalidObjectReference(rel_addr.get()).into());
        }
        let abs = file.address_map().to_physical(rel_addr)?.get();
        let at = revisions.at(abs);
        let hdr = file.parse_header(abs)?;
        if hdr.has_message(MessageType::DATA_LAYOUT) {
            let chunk_cache = DatasetAccessProperties::new()
                .resolved_chunk_cache(file.access_properties.chunk_cache);
            Ok(Object::Dataset(Box::new(Dataset::new(
                file.clone(),
                at,
                hdr,
                chunk_cache,
                None,
            ))))
        } else if hdr.is_group() {
            Ok(Object::Group(Group::new(file.clone(), at, None)))
        } else {
            Err(FormatError::InvalidObjectReference(rel_addr.get()).into())
        }
    }

    /// Returns one entry per hard link in the group `hdr` describes.
    ///
    /// Borrows resident metadata or reads through the opened source's metadata operation.
    /// Each entry holds the child's stored address, which [`entry_address`](Self::entry_address)
    /// converts to a physical position.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for malformed group metadata, a non-group header, address
    /// resolution errors, or source metadata read errors.
    fn group_children(
        &self,
        hdr: &ObjectHeader,
        projection: group_v2::GroupEntryProjection,
    ) -> Result<Vec<GroupEntry>, Error> {
        let k = group_v1::group_leaf_node_k(&self.superblock);
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => group_v2::resolve_group_entries_from_bytes(
                    bytes,
                    self.access_mode,
                    hdr,
                    self.widths,
                    k,
                    projection,
                ),
                None => {
                    group_v2::resolve_group_entries(physical, self.access_mode, hdr, k, projection)
                }
            }
        })
        .map_err(Error::Format)
    }

    /// Reads Group Info, using defaults when `header` omits the message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::DuplicateGroupInfo`] for repeated messages.
    /// Propagates source read and Group Info parsing errors.
    fn group_info_of(&self, header: &ObjectHeader) -> Result<GroupInfo, Error> {
        let mut messages = header
            .message_bodies()
            .filter(|(message, _)| message.msg_type == MessageType::GROUP_INFO);
        let Some(entry) = messages.next() else {
            return Ok(GroupInfo::DEFAULT);
        };
        if messages.next().is_some() {
            return Err(FormatError::DuplicateGroupInfo.into());
        }
        Ok(LinkPhaseChange::stored_group_info(
            self.message_body(entry)?.as_body().bytes(),
            header.version,
        )?)
    }

    /// Reads encoded group links and their creation-order policy for reconstruction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RepackUnsupported`] for mixed or unsupported storage, repeated Link Info,
    /// inconsistent link metadata, or a compact group's nonempty Filter Pipeline message.
    /// Propagates source, address, and parsing errors.
    fn group_link_storage(&self, header: &ObjectHeader) -> Result<GroupLinkStorage, Error> {
        let inspection = self.try_with_opened_source(|source| {
            group_v2::storage::inspect_group_links(
                source.physical_view(),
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

    /// Returns the absolute file address of the object header `entry` names.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the base address cannot be added to it, which a
    /// crafted entry naming `HADDR_UNDEF` in a file with a userblock arranges.
    fn entry_address(&self, entry: &GroupEntry) -> Result<u64, FormatError> {
        self.address_map()
            .to_physical(entry.object_header_address)
            .map(PhysicalAddress::get)
    }

    /// Returns the parsed target of the child named `name`.
    ///
    /// Resolves stored addresses with the opened backend's context. Borrows resident metadata or
    /// reads through the source's metadata operation. Compact group lookups compare borrowed names
    /// and parse matching targets. `group_address` is relative to the original source's start.
    ///
    /// # Errors
    ///
    /// Returns errors from address resolution, source metadata reads, group metadata parsing,
    /// or link target parsing.
    fn group_child(
        &self,
        group_address: u64,
        name: LinkName<'_>,
    ) -> Result<ChildLookup, FormatError> {
        let k = group_v1::group_leaf_node_k(&self.superblock);
        let access = self.access_mode();
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => group_v2::find_child_target_from_bytes(
                    bytes,
                    access,
                    group_address,
                    self.widths,
                    k,
                    name,
                ),
                None => group_v2::find_child_target(physical, access, group_address, k, name),
            }
        })
    }

    fn attr_value_of(&self, attr: &AttributeMessage) -> Result<AttrValue, Error> {
        let (widths, base) = (self.widths, self.address_map());
        match &self.backend {
            Backend::Edit(m) => {
                Self::with_engine(m, |s| types::attr_to_value(attr, s, widths, base))
            }
            _ => self
                .retry_swmr_checksum(|| types::attr_to_value(attr, &self.source(), widths, base)),
        }
    }

    fn attr_message_of(
        &self,
        hdr: &ObjectHeader,
        name: &str,
    ) -> Result<Option<AttributeMessage>, Error> {
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => attribute::find_attribute_from_bytes(
                    bytes.stored()?,
                    self.access_mode(),
                    hdr,
                    self.widths,
                    self.sohm_table.as_deref(),
                    name,
                ),
                None => attribute::find_attribute(
                    physical,
                    self.access_mode(),
                    hdr,
                    self.sohm_table.as_deref(),
                    name,
                ),
            }
        })
        .map_err(Error::Format)
    }

    /// Reads supported attribute values through the object's storage backend.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AttributeDecode`] if decoding a supported value fails.
    /// Propagates errors from reading and parsing attribute metadata.
    fn attrs_of(&self, hdr: &ObjectHeader) -> Result<BTreeMap<String, AttrValue>, Error> {
        let (widths, base) = (self.widths, self.address_map());
        let attr_msgs = self.attr_messages_of(hdr)?;
        match &self.backend {
            Backend::Edit(m) => {
                Self::with_engine(m, |s| types::attrs_to_map(&attr_msgs, s, widths, base))
            }
            _ => self.retry_swmr_checksum(|| {
                types::attrs_to_map(&attr_msgs, &self.source(), widths, base)
            }),
        }
    }

    /// Returns the body of a header message, resolving a shared reference through the opened
    /// source.
    ///
    /// Borrows an inline body, and for a shared reference returns an owned body with the origin of
    /// its target: a record in another object header, or an exact object in the shared-message
    /// heap.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the reference or target message cannot be read.
    fn message_body<'m>(
        &self,
        (msg, body): (&HeaderMessage, BorrowedBody<'m>),
    ) -> Result<ResolvedBody<'m>, Error> {
        if !msg.flags.is_shared() {
            return Ok(ResolvedBody::Inline(body));
        }
        let reference = body.decode::<SharedMessageRef>(self.widths)?;
        let resolved = self.try_with_opened_source(|source| {
            SourceResolver::with_resident(
                source.physical_view(),
                self.access_mode(),
                self.sohm_table.as_deref(),
            )?
            .resolve(reference.value(), msg.msg_type)
        })?;
        Ok(ResolvedBody::Shared(resolved))
    }

    /// Returns the object-header address a *shared* header message refers to, as the message
    /// stores it, or `None` if the message stores its content inline or refers to the
    /// shared-message heap.
    ///
    /// [`Self::message_body`] answers what the message says; this answers which
    /// object says it. A rewrite needs both: the content to reproduce the type,
    /// and the address to tell which users share one committed object rather than
    /// each naming a type of their own. A heap-stored message has no such object
    /// — it is one anonymous copy rather than a named one — so it answers `None`
    /// and a rewrite spells the message out, which is what the file already
    /// means.
    pub(crate) fn shared_target_address(
        &self,
        msg: &hdf5_pure_format::__private::HeaderMessage,
    ) -> Result<Option<RelativeAddress>, Error> {
        if !msg.flags.is_shared() {
            return Ok(None);
        }
        Ok(SharedMessageRef::decode_prefix(&msg.data, self.widths)?
            .into_value()
            .object_header_address())
    }

    /// Reads an object's compact and dense attributes, resolving shared messages.
    ///
    /// Borrows resident metadata when available and uses the original source's metadata
    /// interface otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address resolution, a metadata read, or parsing fails.
    pub(crate) fn attr_messages_of(
        &self,
        hdr: &ObjectHeader,
    ) -> Result<Vec<hdf5_pure_format::__private::AttributeMessage>, Error> {
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => attribute::extract_attributes_full_from_bytes(
                    bytes.stored()?,
                    self.access_mode(),
                    hdr,
                    self.widths,
                    self.sohm_table.as_deref(),
                ),
                None => attribute::extract_attributes_full(
                    physical,
                    self.access_mode(),
                    hdr,
                    self.sohm_table.as_deref(),
                ),
            }
        })
        .map_err(Error::Format)
    }

    /// Reads attributes in name order with checked reconstruction metadata.
    ///
    /// # Errors
    ///
    /// Propagates source-read, attribute-decoding, and [`AttributeReconstruction::new`] errors.
    fn reconstruction_attributes_of(
        &self,
        header: &ObjectHeader,
    ) -> Result<AttributeReconstruction, Error> {
        let stored = self.try_with_opened_source(|source| {
            attribute::extract_stored_attributes(
                source.physical_view(),
                self.access_mode(),
                header,
                self.sohm_table.as_deref(),
            )
        })?;
        AttributeReconstruction::new(header, stored, self.widths.offsets)
    }

    /// Read a dataset's raw bytes for the given layout, dispatching on the backend.
    fn read_dataset_raw(
        &self,
        spec: RawReadSpec<'_>,
        cache: &ChunkCache,
    ) -> Result<Vec<u8>, FormatError> {
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => {
                    data_read::read_raw_data_cached(bytes.stored()?, spec, self.widths, cache)
                }
                None => data_read::read_raw_data_cached_from_source(
                    &physical.stored(),
                    spec,
                    self.widths,
                    cache,
                ),
            }
        })
    }

    fn read_dataset_region(
        &self,
        region: &ReadRegion<'_>,
        cache: &ChunkCache,
        pass: CachePass,
    ) -> Result<Vec<u8>, FormatError> {
        if region.is_whole() {
            return self.read_dataset_raw(region.spec(), cache);
        }
        self.try_with_opened_source(|source| {
            let physical = source.physical_view();
            match physical.resident() {
                Some(bytes) => {
                    read_region_framed(&bytes.stored()?, region, self.widths, cache, pass)
                }
                None => read_region_framed(&physical.stored(), region, self.widths, cache, pass),
            }
        })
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
            .finish()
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
    /// Returns [`Error::FileMarkedInUse`] if the version-3 superblock's status flags mark the image
    /// as open for writing.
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
        Ok(File {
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
        Ok(File {
            inner: Shared::new(FileInner::from_source_with_options(source, properties)?),
        })
    }

    /// Opens an HDF5 image from an in-memory byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TruncatedFile`] through [`Error::Format`] if `data` is shorter than
    /// the recorded EOF after relocation. Bytes after that position are permitted.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, Error> {
        Ok(File {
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
        Ok(File {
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
        self.inner
            .query_engine(WriteEngine::disk_bytes)
            .ok_or(Error::ReadOnly)?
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
        Ok(File {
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
    /// and the handle then reports [`Error::StagingWithdrawn`].
    ///
    /// Under the default [`SyncPolicy::Always`], the commit is durable when it returns and the
    /// editor releases eligible freed space for session reuse or truncation immediately. Under
    /// [`SyncPolicy::OnClose`], the writes have reached the operating system unless buffered by an
    /// explicit page buffer, and the editor holds freed space back until [`sync`](Self::sync),
    /// [`close`](Self::close), or an automatic synchronization at 16 MiB of deferred frees.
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
    /// Returns [`Error::EditUnsupported`] if the file or staged edits use an unsupported
    /// structure, such as copying a version 1 object or relocating an undersized header with
    /// multiple hard links. Returns [`Error::CopyScreenUnreadable`] if an in-file copy contains an
    /// unreadable message whose references cannot be screened against the same commit's deletions
    /// or relocations.
    pub fn commit(&self) -> Result<(), Error> {
        self.with_edit_session(Change::Relocating, |session| session.commit())
    }

    /// Discards every staged edit without applying it.
    ///
    /// Immediate [`Dataset::append`] calls are not staged, so their elements stay in the file.
    /// A handle onto a staged creation reports [`Error::StagingWithdrawn`] afterwards, and a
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
    /// Returns [`Error::ReadOnly`] if this file is read-only. The [`commit`](Self::commit) that
    /// applies the copy returns [`Error::EditUnsupported`] if the source reaches one object through
    /// more than one hard link, as an alias or a cycle does, or if a copied group contains a
    /// user-defined link, and [`Error::TraversalLimitExceeded`] if it reaches more objects or hard
    /// links than a copy reads.
    pub fn copy(&self, src: &str, dst: &str) -> Result<(), Error> {
        self.with_edit_session(Change::Relocating, |session| {
            session.copy(&ObjectPathBuf::parse(src), &ObjectPathBuf::parse(dst))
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
    /// Returns [`Error::EditUnsupported`] if `source` has a userblock, has different file
    /// widths, or uses source storage that cannot be reproduced, if traversing the source subtree
    /// reaches one object through more than one hard link (as an alias or a cycle does), if
    /// either path is the root, or if a live buffered appender overlaps `dst`. Returns
    /// [`Error::TraversalLimitExceeded`] if traversing the source subtree reaches more objects or
    /// hard links than a copy reads. Propagates source-read and preparation errors.
    pub fn copy_from(&self, source: &File, src: &str, dst: &str) -> Result<(), Error> {
        self.inner.check_staged_writable()?;
        let src = ObjectPathBuf::parse(src);
        let dst = ObjectPathBuf::parse(dst);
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

    /// Report whether this file has structural edits staged but not yet applied
    /// by [`commit`](Self::commit) — [`Dataset::write`]/`set_attr`/`remove_attr`,
    /// [`Dataset::append_staged`], [`Group::create_group`]/`create_dataset`/
    /// `delete`/`set_attr`/`remove_attr`, and [`copy`](Self::copy)/
    /// [`copy_from`](Self::copy_from). Immediate [`Dataset::append`]s are never
    /// staged and do not count. Always `false` for a read-only file.
    ///
    /// A `commit` that returns an error clears the staged edits, so this returns `false`
    /// afterwards, as it does after [`discard_staged_edits`](Self::discard_staged_edits).
    pub fn has_staged_edits(&self) -> bool {
        match &self.inner.backend {
            Backend::Edit(m) => m.with(WriteEngine::has_staged_edits),
            _ => false,
        }
    }

    /// Returns a snapshot of this writable session's logical size and reusable free bytes.
    ///
    /// Reports committed changes and immediate appends. Staged edits affect the statistics
    /// when applied by [`commit`](Self::commit). Under [`SyncPolicy::OnClose`], the editor
    /// excludes freed space until [`sync`](Self::sync) or an automatic synchronization at 16 MiB
    /// of deferred frees. Unused classic aggregate reservations are included in the reusable total.
    /// See [`ReusableSpaceStats::reusable_free_bytes`] for reservation and persistence semantics.
    ///
    /// Computes the values from cached counters without allocating or enumerating free sections.
    /// The counter work takes constant time with respect to the number of free sections.
    ///
    /// The method acquires the session lock. On some platforms, the first lock initializes mutex
    /// state and can allocate. After initialization, polling does not allocate. Acquiring the
    /// lock can wait for another operation on the same session.
    ///
    /// These values describe session state. They do not predict whether a particular write fits
    /// or how much physical storage is available. For section enumeration, use
    /// [`reusable_free_sections`](Self::reusable_free_sections).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file was opened read-only. Returns [`Error::Format`]
    /// with [`FormatError::OffsetOverflow`] if the reusable-byte sum exceeds [`u64::MAX`].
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
        match &self.inner.backend {
            Backend::Edit(engine) => Ok(engine.with(WriteEngine::reusable_space_stats)?),
            _ => Err(Error::ReadOnly),
        }
    }

    /// Issues pending writes and synchronizes file content and metadata to durable storage.
    ///
    /// Synchronization is durable under every [`SyncPolicy`], including [`SyncPolicy::OnClose`].
    /// In a session rejected with [`Error::AllocationPublicationUncertain`], the editor discards
    /// queued storage writes and rejects synchronization. Other pending writes are issued before
    /// synchronization. New staged edits remain pending for [`commit`](Self::commit).
    /// Elements held by a [`BufferedAppender`] or an [`OwnedBufferedAppender`] require the
    /// appender's buffer to be flushed first.
    /// Under [`SyncPolicy::OnClose`], synchronization also releases deferred freed space into the
    /// session's reusable free space and marks persistent free-space managers for update on the
    /// next [`commit`](Self::commit) or [`close`](Self::close). Under [`SyncPolicy::Always`], call
    /// [`commit`](Self::commit) before `sync` to include pending free-space manager changes from
    /// immediate tail retirement.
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
        self.with_edit_session(Change::Nothing, |session| session.force_sync())
    }

    /// Commits any staged edits and seals this file. The exclusive OS lock is
    /// released once the last handle derived from this file is also dropped.
    /// Dropping every handle without calling `close` discards the staged edits
    /// instead.
    ///
    /// After `close`, a write through any surviving [`Dataset`]/[`Group`] handle
    /// or [`File`] clone returns [`Error::FileClosed`], and
    /// reads still work. Under [`FileSpaceStrategy::Aggr`] or [`FileSpaceStrategy::FsmAggr`],
    /// an ordinary read-write session releases unused aggregate tails after publishing the shorter
    /// EOA with the current root, provided publication completed successfully. A persistent session
    /// returns unused interior aggregate spare through replacement free-space managers, subject
    /// to its free-section threshold. Under [`SyncPolicy::OnClose`], when deferred freed space is
    /// pending, `close` synchronizes pending writes and releases it before finalizing persisted
    /// free-space managers, unused aggregate tails, and file truncation with durability barriers,
    /// then synchronizes before clearing session status flags.
    /// A handle reached by [`Dataset::dereference`] reports
    /// [`Error::StaleHandle`] after the commit, while a handle opened by path
    /// re-resolves and keeps reading.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileClosed`] if another handle already closed the file. Returns
    /// `Error::Io` if writing, synchronizing, or truncating the file fails. Returns
    /// [`Error::Format`] if metadata geometry or address conversion is invalid. Errors from
    /// applying staged edits are returned as described in [`commit`](Self::commit). The failed
    /// commit clears the staged edits, and `close` does not seal the file.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    pub fn close(self) -> Result<(), Error> {
        if matches!(self.inner.backend, Backend::Edit(_)) {
            // SWMR mode stages nothing — the staged surface is refused — so there
            // is nothing to commit, and it persists no free space, so there is
            // nothing to re-home.
            let swmr = self.inner.swmr_write;
            if !swmr {
                self.commit()?;
            }
            // Finalization preserves object addresses while updating free-space managers,
            // aggregate tails, and status flags. Existing handles remain readable.
            self.with_edit_session(Change::InPlace, |session| session.close_session(swmr))?;
            self.inner.closed.mark_closed();
        }
        Ok(())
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
            state: HandleLock::new(None),
            path: Some(ObjectPathBuf::root()),
            staged_birth: None,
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
    /// Returns [`Error::NotADataset`] if the path names something that is not a
    /// dataset. Every intermediate component must be a group: if `a/b` is a dataset,
    /// resolving `a/b/c` returns [`Error::NotAGroup`] with `"a/b"`. Missing components and
    /// user-defined links return [`FormatError::PathNotFound`].
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, and [`FormatError::ExternalLinkUnsupported`] for an external target.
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
    pub fn dataset_with_options(
        &self,
        path: &str,
        properties: DatasetAccessProperties,
    ) -> Result<Dataset, Error> {
        let chunk_cache = properties.resolved_chunk_cache(self.inner.access_properties.chunk_cache);
        let path = ObjectPathBuf::parse(path);
        match self.inner.staged_object(&path).map(|o| o.kind) {
            Some(StagedKind::Dataset) => {
                return Ok(Dataset::pending(self.inner.clone(), chunk_cache, path));
            }
            Some(StagedKind::Group) => return Err(Error::NotADataset(path.to_string())),
            None => {}
        }
        let revisions = self.inner.revisions();
        let addr = self.inner.resolve_path(&path.as_path())?;
        let hdr = self.inner.parse_header(addr)?;
        if !hdr.has_message(MessageType::DATA_LAYOUT) {
            return Err(Error::NotADataset(path.to_string()));
        }
        Ok(Dataset::new(
            self.inner.clone(),
            revisions.at(addr),
            hdr,
            chunk_cache,
            Some(path),
        ))
    }

    /// Resolves a path and returns an owned [`Group`] handle.
    ///
    /// Hard and soft links are followed. Relative soft targets start at their containing
    /// group, and absolute targets start at the file root. External links are unsupported, and
    /// user-defined links are reported as missing.
    ///
    /// # Errors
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
    /// links, and [`FormatError::ExternalLinkUnsupported`] for an external target.
    pub fn group(&self, path: &str) -> Result<Group, Error> {
        let path = ObjectPathBuf::parse(path);
        match self.inner.staged_object(&path).map(|o| o.kind) {
            Some(StagedKind::Group) => {
                return Ok(Group::pending(self.inner.clone(), path));
            }
            Some(StagedKind::Dataset) => return Err(Error::NotAGroup(path.to_string())),
            None => {}
        }
        let revisions = self.inner.revisions();
        let addr = self.inner.resolve_path(&path.as_path())?;
        if !self.inner.parse_header(addr)?.is_group() {
            // Normalized, so that the same object refused here and refused by a
            // live handle below names itself the same way: a handle knows only
            // the normalized path it memoized.
            return Err(Error::NotAGroup(path.to_string()));
        }
        Ok(Group::new(
            self.inner.clone(),
            revisions.at(addr),
            Some(path),
        ))
    }

    /// Refreshes the file's length, superblock, and metadata cache to observe data appended by a
    /// concurrent writer.
    ///
    /// Uses positioned I/O to query the updated file length and re-validate the superblock
    /// without re-reading dataset storage. Invalidates cached metadata entries on success, and
    /// preserves the previous superblock, length, and metadata cache if refreshing fails.
    /// Transient superblock parse failures while a writer flushes are retried a bounded number of
    /// times. With a version-3 superblock, the physical file may be shorter than the recorded EOF
    /// while the writer extends it. Obtain new [`Dataset`] and [`Group`] handles after refreshing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SwmrUnsupported`] if the file was opened without `File::open_swmr` or
    /// `File::open_swmr_with_options`.
    /// Returns [`Error::HandlesOutstanding`] if an owned object handle or a clone of this file
    /// is alive.
    /// Returns `Error::Io` if querying the file's length fails, or [`Error::Format`] if
    /// superblock validation fails across all attempts.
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

    /// What this file's metadata cache has done, and what it is holding.
    ///
    /// [`FileAccessProperties::with_metadata_cache`] sets a byte budget before
    /// any read has happened; this is how a caller finds out whether it was the
    /// right one. See [`MetadataCacheStats`] for which figure answers which
    /// question. Together the two are the `hdf5-pure` counterpart of HDF5's
    /// `H5Fget_mdc_hit_rate` and `H5Fget_mdc_size`.
    ///
    /// Returns `None` when no metadata cache is active: an in-memory open
    /// ([`from_bytes`](Self::from_bytes)), or an on-demand open
    /// (`open`, `open_swmr`,
    /// `open_swmr_writer`, [`from_source`](Self::from_source), or
    /// `open_rw`) whose metadata cache is left disabled.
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
        Ok(self.inner.parse_file_space_info()?)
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
        if matches!(self.inner.backend, Backend::Edit(_)) {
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
        Ok(Some(self.inner.try_with_opened_source(|source| {
            PersistedFreeSections::read(source.physical_view(), stored_eof, &info)
                .map_err(Error::from)
        })?))
    }

    /// Returns the free sections currently reusable by this editing session.
    ///
    /// Reports committed changes and immediate in-place appends. Staged edits affect the report after
    /// [`commit`](Self::commit). Under [`SyncPolicy::OnClose`], the editor excludes freed space
    /// until [`sync`](Self::sync) or an automatic synchronization at 16 MiB of deferred frees.
    /// Sections use [`PhysicalAddress`] offsets from the beginning of the file, counting any
    /// userblock prefix.
    ///
    /// The report can include session aggregate reservations and space absent from persisted
    /// managers. Persisted manager contents are available through
    /// [`persisted_free_sections`](Self::persisted_free_sections) on a read-only handle.
    /// For the same session state, the byte total equals [`ReusableSpaceStats::reusable_free_bytes`].
    /// Adjacent sections can remain separate across page types.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnly`] if the file was opened read-only. Returns [`Error::Format`]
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
        match &self.inner.backend {
            Backend::Edit(engine) => Ok(engine.with(WriteEngine::reusable_free_sections)?),
            _ => Err(Error::ReadOnly),
        }
    }

    /// Returns the physical byte length of the backing store.
    ///
    /// This includes any userblock prefix and trailing bytes. For a SWMR reader, this is the
    /// length observed at open or during the last successful [`File::refresh`]. The encoded
    /// [`Superblock::eof_address`] may use a different coordinate frame if the image was relocated.
    pub fn file_size(&self) -> u64 {
        self.inner.file_size()
    }

    /// The minimum library version required to read this file, derived from its
    /// superblock version (the *low bound* of HDF5's `H5Fget_libver_bounds`).
    pub fn libver_bound(&self) -> LibVer {
        self.inner.libver_bound()
    }

    /// A `Source` view over the backend, for the streaming-capable paths.
    #[cfg(any(feature = "std", test))]
    pub(crate) fn source(&self) -> SourceView<'_> {
        self.inner.source()
    }

    /// Returns an owned [`RawChunkSource`] for streaming encoded chunks from this file's backing
    /// store.
    pub(crate) fn raw_chunk_source(&self) -> RawChunkSource {
        #[cfg(feature = "std")]
        {
            RawChunkSource { file: self.clone() }
        }
        #[cfg(not(feature = "std"))]
        {
            let backing = match &self.inner.backend {
                Backend::InMemory(bytes) => RawChunkBacking::InMemory(Arc::clone(bytes)),
                Backend::Streaming(streaming) => {
                    RawChunkBacking::Streaming(Arc::clone(&streaming.raw))
                }
                Backend::Edit(_) => RawChunkBacking::Empty,
            };
            RawChunkSource {
                backing,
                address_map: self.address_map(),
            }
        }
    }

    /// Calls `f` with the original backend and the opened image's format and address map.
    ///
    /// Holds the write-engine lock for editable backends during the callback. The callback uses
    /// the supplied source for accesses to this backend.
    #[cfg(test)]
    pub(crate) fn with_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> R {
        self.inner.with_opened_source(f)
    }

    /// Calls `f` with the original backend, image format, and current superblock, retrying SWMR
    /// checksum mismatches.
    ///
    /// Locks the write engine for editable backends during `f` and passes the engine's current
    /// superblock. On a SWMR backend, retries `f` on a checksum mismatch up to
    /// [`SWMR_METADATA_READ_ATTEMPTS`] attempts while invalidating cached metadata.
    ///
    /// # Errors
    ///
    /// Returns the error from `f` on non-SWMR backends, on the first error that is not a checksum
    /// mismatch, or after [`SWMR_METADATA_READ_ATTEMPTS`] checksum mismatches on a SWMR backend.
    pub(crate) fn with_opened_source_and_superblock<R>(
        &self,
        f: impl FnMut(&OpenedSource<'_>, &Superblock) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.inner.try_with_opened_source_and_superblock(f)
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
            ObjectClass::Group => self
                .inner
                .group_children(&parsed, group_v2::GroupEntryProjection::Discovery)?,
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
    /// For streaming sources, the reader retains Attribute, Attribute Info, and Group Info
    /// messages during a fresh parse. Uses default Group Info when the message is absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if `parsed` belongs to another
    /// source or address. Propagates object-header, attribute-reading, and Group Info parsing errors.
    pub(crate) fn attr_messages_and_group_info_at(
        &self,
        header: PhysicalAddress,
        parsed: Option<ParsedHeader>,
    ) -> Result<(AttributeReconstruction, GroupInfo), Error> {
        let parsed = parsed
            .map(|parsed| parsed.reuse(self, header))
            .transpose()?
            .flatten();
        let header = match (parsed, self.inner.backend.positioned_source()) {
            (Some(parsed), _) => parsed,
            (None, Some(source)) => self.inner.retry_swmr_checksum(|| {
                hdf5_pure_metadata::__private::object_header::parse_from_source_filtered(
                    &SourceReader::new(source),
                    self.inner.access_mode(),
                    header.get(),
                    self.inner.widths,
                    self.inner.address_map().effective_base(),
                    MessageFilter::Only(&mut |message_type, _| {
                        matches!(
                            message_type,
                            MessageType::ATTRIBUTE
                                | MessageType::ATTRIBUTE_INFO
                                | MessageType::GROUP_INFO
                        )
                    }),
                )
            })?,
            (None, None) => self.inner.parse_header(header.get())?,
        };
        Ok((
            self.inner.reconstruction_attributes_of(&header)?,
            self.inner.group_info_of(&header)?,
        ))
    }

    /// Returns a handle to the group whose object header is at `header`, which `path` identifies
    /// from the root group.
    pub(crate) fn group_at(&self, header: PhysicalAddress, path: ObjectPathBuf) -> Group {
        let at = self.inner.revisions().at(header.get());
        Group::new(Shared::clone(&self.inner), at, Some(path))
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
        parsed: Option<ParsedHeader>,
    ) -> Result<Dataset, Error> {
        let parsed = self.header_at(header, parsed)?;
        if ObjectClass::from(&parsed) != ObjectClass::Dataset {
            return Err(Error::NotADataset(path.to_string()));
        }
        let at = self.inner.revisions().at(header.get());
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
        parsed: Option<ParsedHeader>,
    ) -> Result<Datatype, Error> {
        Ok(self
            .inner
            .header_datatype(&self.header_at(header, parsed)?)?
            .into_datatype())
    }

    /// Reuses a current parsed header or reads it at `address`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if `parsed` belongs to another
    /// source or address. Propagates object-header parsing errors.
    fn header_at(
        &self,
        address: PhysicalAddress,
        parsed: Option<ParsedHeader>,
    ) -> Result<ObjectHeader, Error> {
        match parsed
            .map(|parsed| parsed.reuse(self, address))
            .transpose()?
            .flatten()
        {
            Some(header) => Ok(header),
            None => Ok(self.inner.parse_header(address.get())?),
        }
    }
}

// ---------------------------------------------------------------------------
// Object reference target
// ---------------------------------------------------------------------------

/// The resolved target of an HDF5 object reference (`H5R_OBJECT`): either a
/// group or a dataset.
///
/// Produced by [`Dataset::dereference`]. MATLAB `.mat` files use object
/// references pervasively — a cell array stores one reference per element, and
/// the `#subsystem#` machinery references its payloads — so resolving a
/// reference to the group or dataset it names is the foundation for reading
/// those structures.
///
/// The [`Dataset`](Object::Dataset) handle is boxed: it carries a parsed object
/// header and is much larger than a [`Group`](Object::Group) handle, so boxing
/// keeps `Object` (and a `Vec<Object>`) compact without a size disparity. The
/// `Box` derefs transparently, so `&obj_dataset` is usable wherever a
/// `&Dataset` is expected.
///
/// Non-exhaustive: a reference can name an object kind this crate does not yet
/// resolve — a committed (named) datatype is refused with
/// [`FormatError::InvalidObjectReference`]
/// today — so match with a `_` arm.
#[non_exhaustive]
pub enum Object {
    /// The reference points at a group's object header.
    Group(Group),
    /// The reference points at a dataset's object header.
    Dataset(Box<Dataset>),
}

impl fmt::Debug for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Object::Group(_) => f.write_str("Object::Group"),
            Object::Dataset(_) => f.write_str("Object::Dataset"),
        }
    }
}

/// An opened HDF5 attribute on a [`Group`] or [`Dataset`].
///
/// Returned by [`Group::attr`] and [`Dataset::attr`]. Holds the attribute's parsed [`Dataspace`],
/// its resolved [`Datatype`], its stored element bytes, and a handle to the open [`File`] for
/// reading variable-length string payloads from the global heap during [`value`](Self::value).
///
/// [`dataspace`](Self::dataspace) and [`datatype`](Self::datatype) inspect the metadata read when
/// the attribute was opened, including for datatypes that have no [`AttrValue`] representation.
/// [`value`](Self::value) decodes the stored element bytes on demand.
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
/// assert_eq!(attr.dataspace(), &Dataspace::simple(vec![3], None)?);
/// assert_eq!(attr.datatype(), &Datatype::f64());
/// assert_eq!(attr.value()?, AttrValue::F64Array(vec![0.1, 0.2, 0.3]));
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
#[derive(Clone)]
pub struct Attribute {
    file: Shared<FileInner>,
    message: AttributeMessage,
}

impl Attribute {
    fn new(file: Shared<FileInner>, message: AttributeMessage) -> Self {
        Self { file, message }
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

    /// Decodes the attribute's stored bytes into an [`AttrValue`].
    ///
    /// Resolves variable-length string payloads from the file's global heap when needed.
    ///
    /// # Errors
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
        self.file.attr_value_of(&self.message)
    }
}

impl fmt::Debug for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Attribute")
            .field("name", &self.message.name)
            .field("datatype", &self.message.datatype)
            .field("dataspace", &self.message.dataspace)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Group handle
// ---------------------------------------------------------------------------

/// A group that exists only as a staged edit, handed to
/// [`Group::create_group_with`]'s closure so a whole subtree — attributes,
/// nested groups, datasets — can be described in one call.
///
/// It is a convenience, not the only way in: [`Group::create_group`] and
/// [`Group::create_group_with`] both return a live [`Group`] handle onto the
/// staged group, and everything this offers can be staged through that handle
/// instead. Reach for the closure when the shape of the subtree is known at the
/// call, and for the handle when it is built up by code that takes a `&Group`.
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
    /// Stage an attribute on this group, applied with its creation on
    /// [`File::commit`].
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> &mut Self {
        self.ops.push(StagedOp::SetGroupAttr {
            path: self.path.clone(),
            name: name.to_string(),
            value,
        });
        self
    }

    /// Stages an empty subgroup of this group.
    ///
    /// `path` may have several components, which stages a group under this one, or begin with
    /// `/`, which stages it from the root group, both on the terms
    /// [`Group::create_group`] sets out. If `path` has no link name, such as `""`, `"."`, or
    /// `"/"`, the enclosing [`Group::create_group_with`] call returns [`Error::EditUnsupported`]
    /// and rolls back everything staged in the closure.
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
    /// name, `build` is not called, and the enclosing [`Group::create_group_with`] call returns
    /// [`Error::EditUnsupported`] and rolls back everything staged in the closure.
    pub fn create_group_with(
        &mut self,
        path: &str,
        build: impl FnOnce(&mut StagedGroup<'_>),
    ) -> &mut Self {
        let Some(child) = self.child_path(path) else {
            self.ops.push(StagedOp::MissingLinkName);
            return self;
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
    /// name, `build` is not called, and the enclosing [`Group::create_group_with`] call returns
    /// [`Error::EditUnsupported`] and rolls back everything staged in the closure.
    pub fn create_dataset(
        &mut self,
        path: &str,
        build: impl FnOnce(&mut DatasetBuilder),
    ) -> &mut Self {
        let Some(child) = self.child_path(path) else {
            self.ops.push(StagedOp::MissingLinkName);
            return self;
        };
        let mut builder = DatasetBuilder::new(path);
        build(&mut builder);
        self.ops.push(StagedOp::CreateDataset {
            path: child,
            builder: Box::new(builder),
        });
        self
    }

    fn child_path(&self, path: &str) -> Option<ObjectPathBuf> {
        let relative = ObjectPath::parse(path);
        if relative.components().is_empty() {
            return None;
        }
        Some(self.path.join_path(&relative))
    }
}

/// One edit recorded by a [`StagedGroup`] closure, replayed onto the writable
/// session after the closure returns.
///
/// The indirection is what keeps user code off the session lock: the closure
/// touches only this buffer, so calling back into the same [`File`] from inside
/// it is at worst wrongly ordered rather than a deadlock (issue #200).
enum StagedOp {
    CreateDataset {
        path: ObjectPathBuf,
        /// Boxed because a `DatasetBuilder` dwarfs the other variants, and a
        /// closure staging many groups would otherwise pay its size per entry.
        builder: Box<DatasetBuilder>,
    },
    CreateGroup(ObjectPathBuf),
    MissingLinkName,
    SetGroupAttr {
        path: ObjectPathBuf,
        name: String,
        value: AttrValue,
    },
}

impl StagedOp {
    /// Record this edit on the session. Applied in the order the closure made
    /// the calls, so a group is always staged before its own attributes and
    /// children.
    fn apply(self, session: &mut WriteEngine) -> Result<(), Error> {
        match self {
            StagedOp::CreateDataset { path, builder } => {
                session.stage_created_dataset(&path, *builder)
            }
            StagedOp::CreateGroup(path) => session.create_group(&path),
            StagedOp::MissingLinkName => Err(Error::EditUnsupported(NO_LINK_TO_WRITE)),
            StagedOp::SetGroupAttr { path, name, value } => {
                session.set_group_attr(&path, &name, value)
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
    state: HandleLock<Option<Resolution>>,
    /// Root-relative path of this group (the root group's own path has no
    /// components), used to address the group and its children for write
    /// operations on a read-write file, and to find it again after an edit moved
    /// it. `None` for a group reached by object reference
    /// ([`Dataset::dereference`]), which has no resolvable path.
    path: Option<ObjectPathBuf>,
    /// The session's staged generation when this handle was made onto a staged
    /// creation, and `None` for a handle opened onto a group in the file.
    ///
    /// It is what keeps such a handle from being retargeted at a different
    /// object: see [`Standing`] and [`FileInner::staged_standing`].
    staged_birth: Option<u64>,
}

impl Clone for Group {
    /// Clones share nothing but the open file: the clone is a second handle to
    /// the same group, resolved as of the same revision.
    fn clone(&self) -> Self {
        Self {
            file: Shared::clone(&self.file),
            state: HandleLock::new(self.state.read_with(|state| *state)),
            path: self.path.clone(),
            staged_birth: self.staged_birth,
        }
    }
}

impl fmt::Debug for Group {
    /// Reports the handle as it stands, without re-resolving: a `Debug` that
    /// read the file could fail, and one that failed would have nothing to
    /// print. `staged` is true for a group this session has created and not yet
    /// committed, which has no address to report.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_staged = self.state.read_with(Option::is_none);
        f.debug_struct("Group")
            .field("path", &self.path)
            .field("staged", &(self.staged_birth.is_some() && is_staged))
            .finish()
    }
}

impl Group {
    /// Build a handle for a group whose header was found at `at`.
    fn new(file: Shared<FileInner>, at: Resolution, path: Option<ObjectPathBuf>) -> Self {
        Self {
            file,
            state: HandleLock::new(Some(at)),
            path,
            staged_birth: None,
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
    /// The session's staged generation is taken here so that the handle can tell
    /// that commit from a *withdrawal* of the same staging, which leaves the
    /// path meaning whatever the file holds — see [`Standing`].
    fn pending(file: Shared<FileInner>, path: ObjectPathBuf) -> Self {
        Self {
            staged_birth: file.staged_generation(),
            file,
            state: HandleLock::new(None),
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
        let memo = self.state.read_with(|state| *state);
        if let Some(memo) = memo {
            if memo.address_revision == self.file.address_revision() {
                return Ok(memo.address);
            }
        }
        let at = self
            .file
            .locate_staged(self.path.as_ref(), memo, self.staged_birth)?;
        // An initial root handle takes its address from the superblock without reading a header.
        // Every other resolution is classified before it is memoized.
        let initial_root =
            memo.is_none() && self.path.as_ref().is_some_and(ObjectPathBuf::is_empty);
        if !initial_root && !self.file.parse_header(at.address)?.is_group() {
            // A path-less handle never reaches here: it failed the short-circuit
            // above, and `locate` answers `StaleHandle` for one whose address
            // memo it cannot reuse.
            return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
        }
        self.state.write_with(|state| {
            if state.is_none_or(|memo| at.address_revision >= memo.address_revision) {
                *state = Some(at);
            }
        });
        Ok(at.address)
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
    /// builder.create_group_with("records", |_| Ok(()))?;
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.root().link_phase_change()?, LinkPhaseChange::default());
    /// assert_eq!(file.group("records")?.link_phase_change()?, LinkPhaseChange::default());
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn link_phase_change(&self) -> Result<LinkPhaseChange, Error> {
        let header = self.file.parse_header(self.header_address()?)?;
        if !header.is_group() {
            return Err(Error::NotAGroup(reported_path(self.path.as_ref())));
        }
        Ok(LinkPhaseChange::from_group_phase_change(
            self.file.group_info_of(&header)?.phase_change(),
        ))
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
    pub fn datasets(&self) -> Result<Vec<String>, Error> {
        let (entries, staged) = self.children_and_staged()?;
        let members = staged_members(&staged, StagedKind::Dataset, &entries);
        let mut names = Vec::new();
        for entry in &entries {
            if superseded(&staged, &entry.name) {
                continue;
            }
            let hdr = self.file.parse_header(self.file.entry_address(entry)?)?;
            if hdr.has_message(MessageType::DATA_LAYOUT) {
                names.push(entry.name.clone());
            }
        }
        names.extend(members);
        Ok(names)
    }

    /// Open every dataset in this group, each paired with its name.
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
    /// sorted, with this session's staged datasets after them. Each handle is a
    /// snapshot taken when the iterator was built, so a [`File::commit`] that
    /// runs mid-walk is not reflected in the members still to come; re-open the
    /// group to see past it.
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
    pub fn iter_datasets(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = (String, Dataset)> + use<>, Error> {
        let revisions = self.file.revisions();
        let (entries, staged) = self.children_and_staged()?;
        // Taken before the entries are consumed below, since which staged
        // members survive depends on the names the file already holds.
        let staged_members = staged_members(&staged, StagedKind::Dataset, &entries);
        // A member is either an on-disk header this walk read, or a staged
        // creation with no header to read yet.
        let mut members: Vec<(String, Option<(u64, ObjectHeader)>)> = Vec::new();
        for entry in entries {
            if superseded(&staged, &entry.name) {
                continue;
            }
            let address = self.file.entry_address(&entry)?;
            let hdr = self.file.parse_header(address)?;
            if hdr.has_message(MessageType::DATA_LAYOUT) {
                members.push((entry.name, Some((address, hdr))));
            }
        }
        members.extend(staged_members.into_iter().map(|name| (name, None)));
        let file = Shared::clone(&self.file);
        let parent = self.path.clone();
        let chunk_cache = DatasetAccessProperties::new()
            .resolved_chunk_cache(self.file.access_properties.chunk_cache);
        Ok(members.into_iter().map(move |(name, on_disk)| {
            let path = LinkName::new(&name).and_then(|leaf| child_path_of(parent.as_ref(), leaf));
            let dataset = match on_disk {
                Some((address, header)) => Dataset::new(
                    Shared::clone(&file),
                    revisions.at(address),
                    header,
                    chunk_cache,
                    path,
                ),
                // Only a group with a path of its own reports staged children,
                // and a staged name is one path component, so a staged member
                // always has a path of its own.
                None => Dataset::pending(
                    Shared::clone(&file),
                    chunk_cache,
                    path.expect("a staged member is a link name under a parent with a path"),
                ),
            };
            (name, dataset)
        }))
    }

    /// The names of children that are committed (`H5Tcommit`) datatype objects:
    /// an object header carrying a datatype and neither data nor links.
    ///
    /// Such an object is the third kind HDF5 links into a group, and it appears
    /// in neither [`datasets`](Self::datasets) nor [`groups`](Self::groups) — so a
    /// walk that asks only for those two passes over one without noticing. Read
    /// the type itself with [`named_datatype`](Self::named_datatype).
    ///
    /// Lists hard-linked committed datatypes and skips soft, external, and user-defined links.
    pub fn named_datatypes(&self) -> Result<Vec<String>, Error> {
        let entries = self.children()?;
        let mut names = Vec::new();
        for entry in &entries {
            let hdr = self.file.parse_header(self.file.entry_address(entry)?)?;
            if hdr.is_named_datatype() {
                names.push(entry.name.clone());
            }
        }
        Ok(names)
    }

    /// Returns the datatype the committed (`H5Tcommit`) object `path` names holds.
    ///
    /// `path` resolves as it does for [`dataset`](Self::dataset), and its last component is a name
    /// [`named_datatypes`](Self::named_datatypes) reports for the group that holds it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link, [`Error::NotAGroup`] if an object along the way is not a group, and
    /// [`Error::NotANamedDatatype`] if `path` identifies an object of another kind, as `H5Topen`
    /// rejects one.
    pub fn named_datatype(&self, path: &str) -> Result<Datatype, Error> {
        Ok(self
            .file
            .header_datatype(&self.named_datatype_header(path)?)?
            .into_datatype())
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
    /// Returns [`FormatError::PathNotFound`], [`Error::NotAGroup`] and
    /// [`Error::NotANamedDatatype`] on the terms [`named_datatype`](Self::named_datatype) sets out,
    /// and
    /// [`FormatError::UnexpectedEof`] for an Object Reference Count message too short to hold its
    /// count.
    pub fn named_datatype_references(&self, path: &str) -> Result<u32, Error> {
        let hdr = self.named_datatype_header(path)?;
        if let Some(count) = hdr.reference_count {
            return Ok(count);
        }
        let Ok(entry) = find_message_body(&hdr, MessageType::OBJECT_REFERENCE_COUNT) else {
            return Ok(1);
        };
        // version(1) + count(4).
        let resolved = self.file.message_body(entry)?;
        let body = resolved.as_body().bytes();
        if body.len() < 5 {
            return Err(Error::Format(FormatError::UnexpectedEof {
                expected: 5,
                available: body.len(),
            }));
        }
        Ok(u32::from_le_bytes([body[1], body[2], body[3], body[4]]))
    }

    /// Returns the object header of the committed datatype `path` identifies.
    ///
    /// The one place the by-name datatype lookups classify what they reached, so
    /// that an object this rejects cannot be one
    /// [`named_datatypes`](Self::named_datatypes) would list. Reached the way
    /// [`group`](Self::group) and [`dataset`](Self::dataset) reach theirs, which
    /// looks each component up by name.
    fn named_datatype_header(&self, path: &str) -> Result<ObjectHeader, Error> {
        let relative = ObjectPath::parse(path);
        let address = self.resolve_path(&relative)?;
        let hdr = self.file.parse_header(address)?;
        if !hdr.is_named_datatype() {
            return Err(Error::NotANamedDatatype(self.root_relative(&relative)));
        }
        Ok(hdr)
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
    pub fn groups(&self) -> Result<Vec<String>, Error> {
        let (entries, staged) = self.children_and_staged()?;
        let members = staged_members(&staged, StagedKind::Group, &entries);
        let mut names = Vec::new();
        for entry in &entries {
            if superseded(&staged, &entry.name) {
                continue;
            }
            let hdr = self.file.parse_header(self.file.entry_address(entry)?)?;
            if hdr.is_group() {
                names.push(entry.name.clone());
            }
        }
        names.extend(members);
        Ok(names)
    }

    /// Open every subgroup of this group, each paired with its name.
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
    /// sorted, with this session's staged groups after them.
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
    pub fn iter_groups(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = (String, Group)> + use<>, Error> {
        let revisions = self.file.revisions();
        let (entries, staged) = self.children_and_staged()?;
        // Taken before the entries are consumed, as in `iter_datasets`.
        let staged_members = staged_members(&staged, StagedKind::Group, &entries);
        // `None` for a staged member, which has no address to resolve until the
        // commit places its header.
        let mut members: Vec<(String, Option<u64>)> = Vec::new();
        for entry in entries {
            if superseded(&staged, &entry.name) {
                continue;
            }
            // A `Group` handle carries no parsed header, so the header that
            // classified this child is dropped here rather than held for the
            // length of the walk.
            let address = self.file.entry_address(&entry)?;
            if self.file.parse_header(address)?.is_group() {
                members.push((entry.name, Some(address)));
            }
        }
        members.extend(staged_members.into_iter().map(|name| (name, None)));
        let file = Shared::clone(&self.file);
        let parent = self.path.clone();
        Ok(members.into_iter().map(move |(name, address)| {
            let path = LinkName::new(&name).and_then(|leaf| child_path_of(parent.as_ref(), leaf));
            let group = match address {
                Some(address) => Group::new(Shared::clone(&file), revisions.at(address), path),
                // As in `iter_datasets`: a staged member is one path component
                // under a group that has a path of its own.
                None => Group::pending(
                    Shared::clone(&file),
                    path.expect("a staged member is a link name under a parent with a path"),
                ),
            };
            (name, group)
        }))
    }

    /// Returns the supported attribute values, keyed by name.
    ///
    /// The reader selects the corresponding [`AttrValue`] variants for standard integer
    /// and float widths and string character sets. One-element arrays remain arrays.
    /// Use the [`AttrValue`] accessors when the exact representation is unimportant.
    ///
    /// Attributes whose datatypes have no [`AttrValue`] representation are omitted, including
    /// fixed-point types wider than 8 bytes and floating-point layouts other than 4-byte IEEE 754
    /// binary32 and 8-byte IEEE 754 binary64. Their datatypes are available through
    /// [`attr_datatypes`](Self::attr_datatypes), and individual attributes with their dataspaces
    /// through [`attr`](Self::attr).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AttributeDecode`] if decoding a supported value fails. The error
    /// identifies the attribute and retains the original [`FormatError`], also available
    /// through [`core::error::Error::source`]. Propagates errors from resolving the group,
    /// reading its metadata, or parsing attribute messages.
    pub fn attrs(&self) -> Result<BTreeMap<String, AttrValue>, Error> {
        let hdr = self.file.parse_header(self.header_address()?)?;
        self.file.attrs_of(&hdr)
    }

    /// Opens the attribute named `name` on this group, or returns `None` if absent.
    ///
    /// Searches compact and dense attribute storage for `name` without decoding unrelated
    /// attributes. Returns an [`Attribute`] handle whose [`Attribute::dataspace`],
    /// [`Attribute::datatype`], and [`Attribute::value`] methods inspect the attribute, including
    /// when its datatype has no [`AttrValue`] representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged group that has not been
    /// committed, or [`Error::StagingWithdrawn`] if its staged creation was discarded. Propagates
    /// [`Error::Format`] and handle-resolution errors from resolving the group, reading its
    /// metadata, searching attribute storage, or parsing the matched attribute message.
    pub fn attr(&self, name: &str) -> Result<Option<Attribute>, Error> {
        let hdr = self.file.parse_header(self.header_address()?)?;
        Ok(self
            .file
            .attr_message_of(&hdr, name)?
            .map(|message| Attribute::new(Shared::clone(&self.file), message)))
    }

    /// The exact on-disk [`Datatype`] of every attribute on this group, keyed by
    /// name — including compound field offsets, integer widths and enumeration
    /// members.
    ///
    /// [`attr_datatypes`](Self::attr_datatypes) returns stored datatypes, while
    /// [`attrs`](Self::attrs) returns decoded values. An [`AttrValue`] is a simplified
    /// representation of the value, so an attribute's byte order, bit precision, string
    /// padding, string width, and enumeration members are recoverable from the stored
    /// datatype. [`attrs`](Self::attrs) returns multi-dimensional values as flat sequences. Call
    /// [`attr`](Self::attr) and [`Attribute::dataspace`] to inspect an attribute's stored
    /// [`Dataspace`].
    ///
    /// **Every attribute message is reported, including the ones `attrs` omits**
    /// because no `AttrValue` can carry them, so a name missing from that map can
    /// be told from one the object does not have.
    ///
    /// A **committed** datatype — one created with `H5Tcommit`, what netCDF-4
    /// writes for a user-defined type and what h5py writes for
    /// `f["t"] = np.dtype(...)` — is stored as a reference to the type's own
    /// object header rather than inline, and is resolved to the type it names.
    /// What it does *not* carry is the name: two attributes sharing `/mytype`
    /// report the same [`Datatype`] as one that spells it out inline.
    ///
    /// A boolean attribute requires both accessors. By default, h5py stores boolean
    /// attributes as an 8-bit enumeration with `FALSE` and `TRUE` members (`_c_bool` in
    /// `h5t.pyx`, h5py 3.14.0). [`attrs`](Self::attrs) decodes the integer base, while the
    /// stored datatype preserves the enumeration members.
    ///
    /// # Errors
    ///
    /// Propagates errors from resolving the group, reading its metadata, or parsing
    /// attribute messages.
    pub fn attr_datatypes(&self) -> Result<BTreeMap<String, Datatype>, Error> {
        Ok(self
            .attr_messages()?
            .into_iter()
            .map(|a| (a.name, a.datatype))
            .collect())
    }

    /// Every attribute message on this group as it is encoded on disk, in the
    /// order the header holds them.
    ///
    /// [`attrs`](Self::attrs) decodes each into an [`AttrValue`], which loses the
    /// encoding; this keeps it. Repack copies from here so an attribute survives
    /// a rewrite unchanged, and falls back to the decoded map only where the
    /// bytes are not position-independent.
    pub(crate) fn attr_messages(
        &self,
    ) -> Result<Vec<hdf5_pure_format::__private::AttributeMessage>, Error> {
        let hdr = self.file.parse_header(self.header_address()?)?;
        self.file.attr_messages_of(&hdr)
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
    /// Returns [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link, [`Error::NotADataset`] if `path` identifies an object that is not a
    /// dataset, and [`Error::NotAGroup`] if an object along the way is not a group. Paths in these
    /// errors are relative to the root group, except through an object-reference handle, which has
    /// no path of its own.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, and [`FormatError::ExternalLinkUnsupported`] for an external target.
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
    /// Returns [`FormatError::PathNotFound`], [`Error::NotADataset`] and [`Error::NotAGroup`] on
    /// the terms [`dataset`](Self::dataset) sets out.
    pub fn dataset_with_options(
        &self,
        path: &str,
        properties: DatasetAccessProperties,
    ) -> Result<Dataset, Error> {
        let chunk_cache = properties.resolved_chunk_cache(self.file.access_properties.chunk_cache);
        let relative = ObjectPath::parse(path);
        let child = self.child_path(&relative);
        if let Some(child) = &child {
            match self.file.staged_object(child).map(|o| o.kind) {
                Some(StagedKind::Dataset) => {
                    return Ok(Dataset::pending(
                        self.file.clone(),
                        chunk_cache,
                        child.clone(),
                    ));
                }
                Some(StagedKind::Group) => return Err(Error::NotADataset(child.to_string())),
                None => {}
            }
        }
        let revisions = self.file.revisions();
        let address = self.resolve_path(&relative)?;
        let hdr = self.file.parse_header(address)?;
        if !hdr.has_message(MessageType::DATA_LAYOUT) {
            return Err(Error::NotADataset(self.root_relative(&relative)));
        }
        Ok(Dataset::new(
            self.file.clone(),
            revisions.at(address),
            hdr,
            chunk_cache,
            child,
        ))
    }

    /// Returns the subgroup `path` names, relative to this group.
    ///
    /// `path` resolves as it does for [`dataset`](Self::dataset). A relative `path` that spells no
    /// link, `""` or `"."`, identifies this group, and an absolute one, `"/"`, identifies the root
    /// group.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotAGroup`] if `path` identifies an object that is not a group, the way
    /// [`dataset`](Self::dataset) returns [`Error::NotADataset`] for the mirror case, and
    /// [`FormatError::PathNotFound`] if a component of `path` is missing or identifies a
    /// user-defined link.
    ///
    /// Returns [`FormatError::DanglingSoftLink`] if a soft target has a missing component,
    /// [`FormatError::SoftLinkTraversalLimit`] if resolution would follow more than 64 soft
    /// links, and [`FormatError::ExternalLinkUnsupported`] for an external target.
    pub fn group(&self, path: &str) -> Result<Group, Error> {
        let relative = ObjectPath::parse(path);
        let child = self.child_path(&relative);
        if let Some(child) = &child {
            match self.file.staged_object(child).map(|o| o.kind) {
                Some(StagedKind::Group) => {
                    return Ok(Group::pending(self.file.clone(), child.clone()));
                }
                Some(StagedKind::Dataset) => return Err(Error::NotAGroup(child.to_string())),
                None => {}
            }
        }
        let revisions = self.file.revisions();
        let address = self.resolve_path(&relative)?;
        if !self.file.parse_header(address)?.is_group() {
            return Err(Error::NotAGroup(self.root_relative(&relative)));
        }
        Ok(Group::new(self.file.clone(), revisions.at(address), child))
    }

    /// Returns the physical object-header position reached through hard and soft links.
    ///
    /// Resolves absolute paths from the root and relative paths from this group using
    /// [`FileInner::group_child`].
    ///
    /// # Errors
    ///
    /// Returns errors from [`header_address`](Self::header_address),
    /// [`group_v2::resolve_link_path`], and backend metadata reads.
    /// Returns [`Error::NotAGroup`] with an empty path if traversal encounters a non-group root.
    fn resolve_path(&self, path: &ObjectPath<'_>) -> Result<u64, Error> {
        let own = self.header_address()?;
        Ok(group_v2::resolve_link_path(
            self.file.edit_root_address()?,
            own,
            self.path.as_ref().unwrap_or(&ObjectPathBuf::root()),
            path,
            |address, name| self.file.group_child(address, name),
        )?)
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
    /// datasets, deletions and attributes can be staged through it, and
    /// [`group`](Self::group) finds it by name from the same session. `path` may have several
    /// components, and every group above the new one has to be in the file already or
    /// staged in this session: `create_group("a/b")` with no `a` anywhere stages it, and the
    /// commit rejects the whole batch (issue #533). Reading it
    /// — its attributes, or a member's data — reports
    /// [`Error::NotCommitted`] until the commit,
    /// after which the same handle answers for the group in the file. Deleting
    /// it before the commit withdraws the staging, and the handle then reports
    /// [`Error::StagingWithdrawn`] without
    /// answering for whatever else the path may name.
    ///
    /// A commit that fails before it publishes withdraws the group as a deletion
    /// does, and so does [`File::discard_staged_edits`].
    ///
    /// **The handle keeps the file's exclusive OS lock alive**, as every
    /// [`Group`] and [`Dataset`] handle does, so `let g = root.create_group(..)?`
    /// holds what `root.create_group(..)?;` used to drop and a reopen of the
    /// file fails until it goes. [`File::close`] states the rule.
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
    /// session already staged a *dataset* at is refused for the same reason —
    /// one name cannot mean two objects, and the handle would answer for
    /// whichever was staged first — while staging the same group twice is
    /// allowed and hands back another handle onto that one group, which is how
    /// attributes and children are added to a group already staged.
    /// [`delete`](Self::delete) withdraws a staged creation, which frees the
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
    pub fn create_group(&self, path: &str) -> Result<Group, Error> {
        self.create_group_with(path, |_| {})
    }

    /// Creates a subgroup at `path` within this group, configuring it through
    /// `build` (attributes, nested groups and datasets), staged until
    /// [`File::commit`], and returns a handle to it.
    ///
    /// The closure describes a whole subtree in one call, which is what makes it
    /// worth having over [`create_group`](Self::create_group) plus calls on the
    /// handle that returns; either way the new group is addressable by name
    /// before the commit, and the handle this returns is the same one
    /// [`group`](Self::group) would give back.
    ///
    /// The closure records into a buffer rather than into the file itself, and
    /// what it stages is applied together when it returns — so reading the same
    /// [`File`] from inside it sees the file as it was before this call, and
    /// everything it staged is addressable by name from the moment it returns.
    ///
    /// The handle this returns keeps the file's exclusive OS lock alive, as
    /// every [`Group`] and [`Dataset`] handle does; see [`File::close`].
    ///
    /// Requires a read-write file (`File::open_rw`), else
    /// [`Error::ReadOnly`]. Paths without a link name and name collisions are rejected on
    /// [`create_group`](Self::create_group)'s terms, for the group this creates
    /// and for everything the closure stages under it.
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
    pub fn create_group_with(
        &self,
        path: &str,
        build: impl FnOnce(&mut StagedGroup<'_>),
    ) -> Result<Group, Error> {
        let child = self.child_edit_path(path)?;
        let mut ops = vec![StagedOp::CreateGroup(child.clone())];
        build(&mut StagedGroup {
            ops: &mut ops,
            path: child.clone(),
        });
        self.apply_staged(ops)?;
        Ok(Group::pending(self.file.clone(), child))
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
    /// reads the dataset in the file. Deleting it before the commit withdraws the
    /// staging, and the handle then reports [`Error::StagingWithdrawn`] without
    /// answering for whatever else the path may name.
    ///
    /// A commit that fails before it publishes withdraws the dataset as a deletion
    /// does, and so does [`File::discard_staged_edits`].
    ///
    /// **The handle keeps the file's exclusive OS lock alive**, as every
    /// [`Group`] and [`Dataset`] handle does, so `let ds = root.create_dataset(..)?`
    /// holds what `root.create_dataset(..)?;` used to drop and a reopen of the
    /// file fails until it goes. [`File::close`] states the rule.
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
    /// withdraws a staged creation, which frees the name for another.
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
        let child = self.child_edit_path(path)?;
        let mut builder = DatasetBuilder::new(path);
        build(&mut builder);
        self.apply_staged(vec![StagedOp::CreateDataset {
            path: child.clone(),
            builder: Box::new(builder),
        }])?;
        Ok(Dataset::pending(
            self.file.clone(),
            DatasetAccessProperties::new()
                .resolved_chunk_cache(self.file.access_properties.chunk_cache),
            child,
        ))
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
    /// withdraws that staging instead — its attributes, appends and staged
    /// children go with it — since there is no link in the file to unlink. Where
    /// the deletion was part of a replacement, the plain deletion of the file's
    /// own object is what remains. A handle onto the withdrawn creation reports
    /// [`Error::StagingWithdrawn`] from then on:
    /// it names nothing, and the object the file holds at that path is the one
    /// this session is removing.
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
    pub fn delete(&self, path: &str) -> Result<(), Error> {
        self.with_child_session(path, |session, child| session.delete(child))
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
    /// file is a SWMR writer, [`Error::StagingWithdrawn`] if a staged creation was withdrawn, or
    /// [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this group's path.
    pub fn set_attr(&self, name: &str, value: AttrValue) -> Result<(), Error> {
        self.with_own_session(|session, path| session.set_group_attr(path, name, value))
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
    /// file is a SWMR writer, [`Error::StagingWithdrawn`] if a staged creation was withdrawn, or
    /// [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this group's path.
    pub fn remove_attr(&self, name: &str) -> Result<(), Error> {
        self.with_own_session(|session, path| session.remove_group_attr(path, name))
    }

    /// Runs `f` with the writable session and the root-relative path of the child `path`
    /// identifies.
    ///
    /// # Errors
    ///
    /// Returns what [`child_edit_path`](Self::child_edit_path) returns for `path`, and whatever
    /// `f` returns.
    fn with_child_session<R>(
        &self,
        path: &str,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let child = self.child_edit_path(path)?;
        self.file
            .with_engine_mut(Change::Relocating, |session| f(session, &child))
    }

    /// Refuse an edit staged *through* a handle whose own staged creation has
    /// been withdrawn.
    ///
    /// Every read through such a handle already reports it: they resolve the
    /// path, and [`FileInner::locate_staged`] is where that is decided. The
    /// staging calls resolve nothing — they address the file by path — so this
    /// is where they ask the same question, and without it an edit staged
    /// through a withdrawn group would land under whatever the file holds at its
    /// path.
    ///
    /// Costs nothing for a handle opened onto an object in the file: those carry
    /// no birth generation, so the session is never locked to answer.
    fn refuse_if_withdrawn(&self) -> Result<(), Error> {
        let Some(path) = self.path.as_ref().filter(|_| self.staged_birth.is_some()) else {
            return Ok(());
        };
        match self.file.staged_standing(path, self.staged_birth) {
            Standing::Withdrawn => Err(Error::StagingWithdrawn(path.to_string())),
            Standing::Live | Standing::Pending => Ok(()),
        }
    }

    /// Returns the root-relative path of the child `path` identifies, checked as the target of a
    /// staged edit, *without* taking the session lock.
    ///
    /// Paired with [`apply_staged`](Self::apply_staged): the checks run first so
    /// a read-only or sealed file is reported before any user closure runs, the
    /// closure then runs unlocked, and the lock is taken only to record what it
    /// built (issue #200).
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `path` spells no link, since a write addresses a
    /// link. Returns [`Error::ReadOnly`] if the
    /// file is read-only or
    /// this group has no path of its own, and the failures
    /// [`check_staged_writable`](FileInner::check_staged_writable) and
    /// [`refuse_if_withdrawn`](Self::refuse_if_withdrawn) report.
    fn child_edit_path(&self, path: &str) -> Result<ObjectPathBuf, Error> {
        self.file.check_staged_writable()?;
        self.refuse_if_withdrawn()?;
        let relative = ObjectPath::parse(path);
        if relative.components().is_empty() {
            // A write addresses a link, and a path that parses to no
            // components spells none. libhdf5 rejects the same call from
            // `H5L__delete_cb`, which reports a `"."` as a link it cannot
            // delete (`H5Lint.c`, HDF5 1.14.6).
            return Err(Error::EditUnsupported(NO_LINK_TO_WRITE));
        }
        self.child_path(&relative).ok_or(Error::ReadOnly)
    }

    /// Record already-built edits on the writable session, holding the lock only
    /// for the duration of the replay.
    ///
    /// The file is re-checked here because the closure that produced `ops` ran
    /// unlocked and could have closed the file in the meantime; staging into a
    /// sealed file would otherwise be silently accepted and then dropped.
    fn apply_staged(&self, ops: Vec<StagedOp>) -> Result<(), Error> {
        self.file.with_engine_mut(Change::Relocating, |session| {
            // All or nothing: one call can carry a whole subtree, and each op is
            // validated as it is staged, so a refusal partway must not leave the
            // ops before it recorded.
            session.stage_atomically(|s| {
                for op in ops {
                    op.apply(s)?;
                }
                Ok(())
            })
        })
    }

    /// Run `f` with the writable session and this group's *own* root-relative
    /// path (for attribute edits, which act on the group itself rather than a
    /// child). Returns [`Error::ReadOnly`] if the file is read-only or this
    /// group has no resolvable path, and [`Error::FileClosed`] once the file is
    /// sealed.
    fn with_own_session<R>(
        &self,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.refuse_if_withdrawn()?;
        let path = self.path.clone().ok_or(Error::ReadOnly)?;
        self.file
            .with_engine_mut(Change::Relocating, |session| f(session, &path))
    }

    fn children(&self) -> Result<Vec<GroupEntry>, Error> {
        let hdr = self.file.parse_header(self.header_address()?)?;
        self.file
            .group_children(&hdr, group_v2::GroupEntryProjection::Text)
    }

    /// This group's on-disk children, paired with the children the session has
    /// staged under it.
    ///
    /// A staged name supersedes an on-disk link of the same name: the two can
    /// coexist only as a replacement (issue #305), where the commit removes the
    /// link before adding the new object, and every by-name lookup already
    /// answers with the staged one. A group that is *itself* staged has no links
    /// on disk to enumerate, and its members are exactly what is staged under
    /// it.
    fn children_and_staged(&self) -> Result<(Vec<GroupEntry>, StagedChildren), Error> {
        let staged = match self.path.as_ref() {
            Some(path) => self.file.staged_children(path),
            // A group reached by object reference cannot name itself, so nothing
            // can have been staged under it by name either.
            None => Vec::new(),
        };
        match self.children() {
            Ok(entries) => Ok((entries, staged)),
            Err(Error::NotCommitted(_)) => Ok((Vec::new(), staged)),
            Err(e) => Err(e),
        }
    }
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
fn staged_members(staged: &[StagedChild], kind: StagedKind, entries: &[GroupEntry]) -> Vec<String> {
    staged
        .iter()
        .filter(|c| c.kind == kind)
        // Either the file has no link of this name, or the commit removes it.
        .filter(|c| c.replaces_link || !entries.iter().any(|e| e.name == c.name))
        .map(|c| c.name.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Dataset handle
// ---------------------------------------------------------------------------

/// A [`Dataset`] handle's memo: where its object header sits, what that header
/// says, and what both hold as of.
///
/// The handle names the dataset; this is a memo of what that name resolved to.
/// See [`Dataset::resolved`].
struct DatasetState {
    /// Where the header sits — [`Resolution::address`] is base-adjusted and
    /// file-absolute — and the revisions the address and the parse hold as of.
    at: Resolution,
    header: ObjectHeader,
}

/// A resolved dataset header and the file context needed to read its filter message.
pub(crate) struct DatasetFilterPipelineSource<'a> {
    file: &'a FileInner,
    state: Shared<DatasetState>,
}

impl DatasetFilterPipelineSource<'_> {
    /// Reads the pipeline and its original body, or returns [`None`] if the message is absent.
    ///
    /// For a shared message, retains the resolved body for copying into another file.
    ///
    /// # Errors
    ///
    /// Propagates errors from resolving a shared message or parsing the pipeline body.
    pub(crate) fn read(
        &self,
    ) -> Result<Option<(FilterPipeline, RetainedFilterPipeline<'_>)>, Error> {
        let Some(entry) = self
            .state
            .header
            .message_bodies()
            .find(|(message, _)| message.msg_type == MessageType::FILTER_PIPELINE)
        else {
            return Ok(None);
        };
        let body = self.file.message_body(entry)?;
        Ok(Some(RetainedFilterPipeline::from_resolved(body)?))
    }
}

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
    /// Where this dataset's object header sits and what it says, as of the file
    /// revision they were read at. Re-taken on first use after the file changes;
    /// see [`Dataset::resolved`].
    ///
    /// `None` for a dataset this session has *staged* and not yet committed:
    /// there is no header to read. Such a handle answers the metadata questions
    /// from what was staged and resolves its path on every other use, until a
    /// commit gives it a header to memoize.
    state: HandleLock<Option<Shared<DatasetState>>>,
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
    /// The session's staged generation when this handle was made onto a staged
    /// creation, and `None` for a handle opened onto a dataset in the file.
    ///
    /// It is what keeps such a handle from being retargeted at a different
    /// object: see [`Standing`] and [`FileInner::staged_standing`].
    staged_birth: Option<u64>,
}

impl Clone for Dataset {
    /// The clone is a second handle to the same dataset, sharing its chunk cache
    /// and resolved as of the same revision.
    fn clone(&self) -> Self {
        Self {
            file: Shared::clone(&self.file),
            state: HandleLock::new(self.state.read_with(Clone::clone)),
            chunk_cache: Shared::clone(&self.chunk_cache),
            chunk_cache_config: self.chunk_cache_config,
            path: self.path.clone(),
            staged_birth: self.staged_birth,
        }
    }
}

impl fmt::Debug for Dataset {
    /// Reports the memo as it stands, without re-resolving: a `Debug` that read
    /// the file could fail, and one that failed would have nothing to print.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.state.read_with(|state| match state.as_ref() {
            Some(state) => f
                .debug_struct("Dataset")
                .field("messages", &state.header.messages.len())
                .finish(),
            None => f.debug_struct("Dataset").field("staged", &true).finish(),
        })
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
            state: HandleLock::new(Some(Shared::new(DatasetState { at, header }))),
            chunk_cache: Shared::new(ChunkCache::with_config(chunk_cache_config)),
            chunk_cache_config,
            path,
            staged_birth: None,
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
    fn pending(
        file: Shared<FileInner>,
        chunk_cache_config: ChunkCacheConfig,
        path: ObjectPathBuf,
    ) -> Self {
        Self {
            staged_birth: file.staged_generation(),
            file,
            state: HandleLock::new(None),
            chunk_cache: Shared::new(ChunkCache::with_config(chunk_cache_config)),
            chunk_cache_config,
            path: Some(path),
        }
    }

    /// What this dataset's staged creation says about itself, `Ok(None)` once it
    /// is committed (or when it never was staged), and
    /// [`Error::StagingWithdrawn`] when the creation this handle was made onto
    /// has been withdrawn — the one answer that is neither the staged record nor
    /// the file, because the object the file holds at that path is not the one
    /// this handle was made onto.
    ///
    /// Only a handle with no memo can be pending: one that has resolved a header
    /// names an object the file already holds, so this costs a lock read rather
    /// than a session lock on the common path.
    fn staged_meta(&self) -> Result<Option<StagedMeta>, Error> {
        if self.state.read_with(Option::is_some) {
            return Ok(None);
        }
        let Some(path) = self.path.as_ref() else {
            return Ok(None);
        };
        self.file.staged_dataset_view(path, self.staged_birth)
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
        let live = self.file.content_revision();
        let memo = match self.state.read_with(|state| match state.as_ref() {
            Some(state) if state.at.content_revision == live => Ok(Shared::clone(state)),
            Some(state) => Err(Some(state.at)),
            None => Err(None),
        }) {
            Ok(state) => return Ok(state),
            Err(memo) => memo,
        };
        let at = self
            .file
            .locate_staged(self.path.as_ref(), memo, self.staged_birth)?;
        let header = self.file.parse_header(at.address)?;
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
        let fresh = Shared::new(DatasetState { at, header });
        self.chunk_cache.clear();
        self.state.write_with(|state| {
            if state
                .as_ref()
                .is_none_or(|memo| at.content_revision >= memo.at.content_revision)
            {
                *state = Some(Shared::clone(&fresh));
            }
        });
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
    /// Under [`SyncPolicy::Always`], eligible retired storage becomes reusable during the session
    /// immediately. Under [`SyncPolicy::OnClose`], the editor holds retired storage back until
    /// [`File::sync`], clean session closure, or an automatic synchronization at 16 MiB of
    /// deferred freed space. For persistent files, the editor publishes remaining free-space manager
    /// changes during [`File::commit`] or clean session closure, even when EOF is unchanged. Under
    /// [`SyncPolicy::Always`], call [`File::commit`] before [`File::sync`] to include pending
    /// manager updates in an explicit synchronization. The editor retains confirmed
    /// retirements if a later phase fails. After uncertain publication, the editor withholds
    /// possibly referenced allocations and may defer manager cleanup.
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
    /// metadata, allocation, encoding, and I/O errors.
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
    /// metadata, allocation, encoding, and I/O errors.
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
    /// are rejected. [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow) permits
    /// growing filtered lossy partial tails and repeated partial flushes. Rewrites can add
    /// quantization error to previously published tail values, with the interruption behavior
    /// described by [`append_with_options`](Self::append_with_options).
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
        self.file.check_mutable(false)?;
        self.file
            .with_engine_mut(Change::Nothing, |engine| engine.check_append_publication())
    }

    /// Register a live `BufferedAppender` on this dataset with the session, so a
    /// staged edit that would stop it from flushing is refused at the call that
    /// creates the conflict rather than in the appender's `Drop`.
    pub(crate) fn claim_for_appender(&self) -> Result<u64, Error> {
        let Backend::Edit(m) = &self.file.backend else {
            return Err(Error::ReadOnly);
        };
        m.with_mut(|engine| engine.claim_for_appender(self.path.as_ref()))
    }

    /// Release the claim taken by [`claim_for_appender`](Self::claim_for_appender).
    pub(crate) fn release_appender_claim(&self, token: u64) {
        if let Backend::Edit(m) = &self.file.backend {
            m.with_mut(|engine| engine.release_appender_claim(token));
        }
    }

    /// Whether this dataset's session is the SWMR writer, whose append rules are
    /// a strict subset of the ordinary ones. `false` for a read-only file, which
    /// has no session to ask.
    pub(crate) fn session_is_swmr(&self) -> bool {
        match &self.file.backend {
            Backend::Edit(m) => m.with(WriteEngine::is_swmr),
            _ => false,
        }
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
    /// committed, [`Error::StagingWithdrawn`] if its staged creation was withdrawn,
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
    /// a [`PartialEdgeFiltering`] policy, an attribute, a fill
    /// value, and [`with_path_references`](DatasetBuilder::with_path_references), whose
    /// element bytes are placeholder addresses only a newly created dataset can
    /// resolve. Set those when the dataset is created.
    ///
    /// [`with_vlen_strings`](DatasetBuilder::with_vlen_strings) is allowed: overwriting a
    /// variable-length-string dataset places a fresh global heap collection for the new strings
    /// and resolves the staged element references against it. Overwriting the same dataset again
    /// reclaims the collection the previous overwrite placed, so rotating its
    /// strings in a session does not grow the file without bound. An overwrite
    /// does not reclaim the collections the dataset held when the session
    /// opened: a collection can be shared between objects, and only this
    /// session's own placements are known not to be, so
    /// `repack` is what recovers those.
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
    /// committed, [`Error::StagingWithdrawn`] if its staged creation was withdrawn, or
    /// [`Error::EditUnsupported`] if the dataset uses external storage, overlaps a live
    /// [`BufferedAppender`], or if `build` sets an unsupported option.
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
        self.with_session_mut(|session, path| {
            if pending {
                session.stage_dataset_append_pending(path, builder)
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
    /// [`Error::StagingWithdrawn`] if its staged creation was withdrawn, [`Error::ReadOnly`] if
    /// the file is read-only or the handle has no path, [`Error::FileClosed`] if the file has
    /// been closed, [`Error::SwmrStagedUnsupported`] if the file is a SWMR writer, or
    /// [`Error::EditUnsupported`] if a live [`BufferedAppender`] overlaps this dataset's path.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> Result<(), Error> {
        self.refuse_if_pending()?;
        self.with_session_mut(|session, path| session.set_dataset_attr(path, name, value))
    }

    /// Stages removing an attribute from a committed dataset for the next [`File::commit`].
    ///
    /// The attribute must exist after earlier staged attribute operations are applied. See
    /// [`set_attr`](Self::set_attr) for the file-mode, hard-link, and storage rules.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this dataset was staged and not yet committed,
    /// [`Error::StagingWithdrawn`] if its staged creation was withdrawn, [`Error::ReadOnly`] if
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
                "this dataset's elements live in external files (H5Pset_external), which this \
engine does not write; writing them into the HDF5 file would leave it disagreeing with \
the external files about where the data is. Delete the dataset and create it again in \
the same commit to replace it",
            ));
        }
        Ok(())
    }

    /// Run `f` with the writable session and this dataset's path, then refresh
    /// the cached header so a later read on this handle reflects any immediate
    /// change (e.g. an append's new dimension). Returns [`Error::ReadOnly`] if
    /// the file is read-only or the handle has no resolvable path (reached by
    /// object reference).
    fn with_session_mut<R>(
        &mut self,
        f: impl FnOnce(&mut WriteEngine, &ObjectPathBuf) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let path = self.path.clone().ok_or(Error::ReadOnly)?;
        self.file
            .with_engine_mut(Change::Relocating, |session| f(session, &path))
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
    /// The cache is per-handle — though clones of one handle share it — so a
    /// freshly opened [`Dataset`] reports an empty snapshot until its first read.
    pub fn chunk_cache_stats(&self) -> ChunkCacheStats {
        // Notice any edit first, which is what drops the chunks it invalidated.
        // A snapshot taken before that would count chunks no read will ever be
        // served, and this exists to say what the cache is holding *for* a read.
        // An unresolvable handle has no live cache to report, and an empty
        // snapshot is the truthful answer for one.
        let _ = self.resolved();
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
        // Resolve first for the same reason [`Self::chunk_cache_stats`] does: an
        // edit drops the chunks it invalidated, and those belong in the
        // invalidation count of the window being reset, not the next one.
        let _ = self.resolved();
        self.chunk_cache.reset_stats();
    }

    /// Returns the shape (dimensions) of the dataset.
    ///
    /// A dataset this session has staged and not yet committed answers from what
    /// was staged, which includes the elements
    /// [`append_staged`](Self::append_staged) has folded into it.
    pub fn shape(&self) -> Result<Vec<u64>, Error> {
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.dimensions);
        }
        let ds = self.dataspace()?;
        Ok(ds.dimensions().to_vec())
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
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.maxshape);
        }
        Ok(self
            .dataspace()?
            .extensible_max_dimensions()
            .map(<[MaxExtent]>::to_vec))
    }

    /// Returns whether the dataset uses chunked storage.
    ///
    /// Filtered datasets are always chunked. Returns `false` when the layout cannot be read or is
    /// not chunked. A staged dataset returns the storage its builder selected.
    pub fn is_chunked(&self) -> bool {
        if let Ok(Some(meta)) = self.staged_meta() {
            return meta.chunked.is_some();
        }
        matches!(self.data_layout(), Ok(DataLayout::Chunked { .. }))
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
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.chunked.map(|chunked| chunked.chunk_shape));
        }
        let DataLayout::Chunked {
            chunk_dimensions, ..
        } = self.data_layout()?
        else {
            return Ok(None);
        };
        self.strip_element_dimension(&chunk_dimensions)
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
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta
                .filters
                .into_iter()
                .map(|spec| spec.kind.filter_id())
                .collect());
        }
        self.filter_pipeline_parsed()?
            .into_iter()
            .flat_map(FilterPipeline::into_filters)
            .map(|description| FilterId::try_from(description.filter_id))
            .collect::<Result<_, _>>()
            .map_err(Error::from)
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
        if let Some(meta) = self.staged_meta()? {
            return meta.layout();
        }
        Ok(match self.data_layout()? {
            DataLayout::Compact { data } => Layout::Compact {
                size: data.len() as u64,
            },
            DataLayout::Contiguous { address, size } => {
                let storage = if self.has_external_storage()? {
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
                chunk_shape: self
                    .strip_element_dimension(&chunk_dimensions)?
                    .unwrap_or_default(),
                index: ChunkIndex::from_layout(index),
                partial_edge_filtering: PartialEdgeFiltering::from_layout_flags(flags),
            },
            DataLayout::Virtual => Layout::Virtual,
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
        if let Some(meta) = self.staged_meta()? {
            return meta.chunk_index();
        }
        match self.data_layout()? {
            DataLayout::Chunked { index, .. } => Ok(Some(ChunkIndex::from_layout(index))),
            _ => Ok(None),
        }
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
        let dataspace = self.dataspace()?;
        let rank = dataspace.dimensions().len();
        let DataLayout::Chunked {
            flags,
            chunk_dimensions,
            ..
        } = self.data_layout()?
        else {
            return Err(FormatError::ChunkedReadError(
                "chunk enumeration requires a chunked dataset".into(),
            )
            .into());
        };
        let filters: Arc<[Filter]> = self.filter_pipeline()?.into();
        let addresses = self.file.address_map();
        self.raw_chunks()?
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
        if let Some(meta) = self.staged_meta()? {
            let width = self.file.widths.offsets;
            let datatype = &meta.datatype;
            return meta
                .filters
                .into_iter()
                .map(|spec| {
                    Filter::from_staged(spec, || {
                        hdf5_pure_format::__private::stored_element_size(datatype, width)
                    })
                })
                .collect::<Result<_, _>>()
                .map_err(Error::from);
        }
        self.filter_pipeline_parsed()?
            .into_iter()
            .flat_map(FilterPipeline::into_filters)
            .map(Filter::from_description)
            .collect::<Result<_, _>>()
            .map_err(Error::from)
    }

    fn strip_element_dimension(&self, chunk_dimensions: &[u64]) -> Result<Option<Vec<u64>>, Error> {
        let rank = self.dataspace()?.dimensions().len();
        if chunk_dimensions.len() <= rank {
            return Ok(None);
        }
        Ok(Some(chunk_dimensions[..rank].to_vec()))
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
        let size = if let Some(meta) = self.staged_meta()? {
            hdf5_pure_format::__private::stored_element_size(&meta.datatype, width)?
        } else {
            self.file
                .header_datatype(&self.resolved()?.header)?
                .element_size_at(width)?
        };
        Ok(u64::from(size.get()))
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
        let state = self.resolved()?;
        let Ok(entry) = find_message_body(&state.header, MessageType::FILL_VALUE)
            .or_else(|_| find_message_body(&state.header, MessageType::FILL_VALUE_OLD))
        else {
            return Ok(FillTime::IfSet);
        };
        let msg_type = entry.0.msg_type;
        let body = self.file.message_body(entry)?;
        let view = body
            .as_body()
            .decode::<FillValueView<'_>>(msg_type)?
            .into_value();
        Ok(view.fill_time())
    }

    /// Returns the dataset's parsed Fill Value message, or `None` when absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the Fill Value message is malformed.
    pub(crate) fn fill_value_message(&self) -> Result<Option<FillValueMessage>, Error> {
        let state = self.resolved()?;
        let Ok(entry) = find_message_body(&state.header, MessageType::FILL_VALUE)
            .or_else(|_| find_message_body(&state.header, MessageType::FILL_VALUE_OLD))
        else {
            return Ok(None);
        };
        let msg_type = entry.0.msg_type;
        let body = self.file.message_body(entry)?;
        let view = body
            .as_body()
            .decode::<FillValueView<'_>>(msg_type)?
            .into_value();
        Ok(Some(view.to_owned()))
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
        let Some(msg) = self.fill_value_message()? else {
            return Ok(None);
        };
        Ok(msg.into_value())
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
        let dt = self.datatype()?;
        let ds = self.dataspace()?;
        let dl = self.read_layout()?;
        let pipeline = self.filter_pipeline_parsed()?;
        // See `read_raw`: an unparseable fill value message is carried into the
        // read rather than failing it up front.
        let elem_size =
            hdf5_pure_format::__private::stored_element_size_usize(&dt, self.file.widths.offsets)?;
        let fill_msg = self.fill_value_message();
        let fill = FillPattern::from_message_result(&fill_msg, elem_size);
        let spec = RawReadSpec::parse_with_offset_width(
            &dl,
            &ds,
            &dt,
            pipeline.as_ref(),
            fill,
            self.file.widths.offsets,
        )?;

        // A window is cut by the *stored* element width, while a decoder slices
        // what it is handed by the width of the type it decodes — the base type,
        // for an enumeration. Those are the same width for every valid file, an
        // enumeration's size being its base's. A crafted file where they differ
        // must not get one verdict from a sweep and another from a whole read, so
        // it is read whole.
        let decoded_width = D::decoded_width(&dt);

        let n0 = ds.dimensions().first().copied().unwrap_or(1);
        let rows = typed_window_rows(&dl, &ds, elem_size)?.get();
        if n0 <= rows || decoded_width != spec.element_size()?.get() {
            // No reservation here: the decoder sizes the output from the bytes it
            // was handed, which is exact.
            let mut out = Vec::new();
            let raw = self.file.read_dataset_raw(spec, &self.chunk_cache)?;
            D::parse_decoder(&dt)?.append_values(&raw, &mut out)?;
            return Ok(out);
        }

        let values = ds.element_count()?.to_usize()?;
        self.read_row_band_decoded::<T, D>(spec, &dt, 0, n0, rows, values)
    }

    pub(crate) fn read_selection_decoded<T, D: ElementDecoder<T>>(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<Vec<T>, Error> {
        let dt = self.datatype()?;
        let ds = self.dataspace()?;
        let dl = self.read_layout()?;
        let pipeline = self.filter_pipeline_parsed()?;
        let elem_size =
            hdf5_pure_format::__private::stored_element_size_usize(&dt, self.file.widths.offsets)?;
        let fill_msg = self.fill_value_message();
        let fill = FillPattern::from_message_result(&fill_msg, elem_size);
        let spec = RawReadSpec::parse_with_offset_width(
            &dl,
            &ds,
            &dt,
            pipeline.as_ref(),
            fill,
            self.file.widths.offsets,
        )?;
        let region = request.parse(spec)?;
        let decoded_width = D::decoded_width(&dt);
        if let Some((start_row, end_row)) = region.row_span() {
            let row_count = end_row - start_row;
            let rows = typed_window_rows(&dl, &ds, elem_size)?.get();
            if row_count > rows && decoded_width == spec.element_size()?.get() {
                let values = region.byte_len() / elem_size;
                return self
                    .read_row_band_decoded::<T, D>(spec, &dt, start_row, end_row, rows, values);
            }
        }
        let raw = self
            .file
            .read_dataset_region(&region, &self.chunk_cache, CachePass::LRU)?;
        Ok(D::parse_decoder(&dt)?.decode_values(&raw)?)
    }

    fn read_row_band_decoded<T, D: ElementDecoder<T>>(
        &self,
        spec: RawReadSpec<'_>,
        dt: &Datatype,
        start_row: u64,
        end_row: u64,
        rows: u64,
        values: usize,
    ) -> Result<Vec<T>, Error> {
        // One pass for the whole sweep, not one per window: the sweep visits each
        // chunk exactly once, so a window that offered its chunks to a cache
        // already full would copy and evict with no later reader for either. The
        // cache ends up holding what a whole read would have left it — the
        // chunks reached first. See [`CachePass`].
        self.file.try_with_opened_source(|source| {
            let mut out = Vec::new();
            let pass = self.chunk_cache.begin_pass();
            let indexes = source.physical_view().stored();

            let mut chunks = matches!(spec.storage(), RawReadStorage::Chunked { .. })
                .then(|| ChunkRead::new(spec, self.file.widths, &self.chunk_cache, pass));
            let mut read_rows = |start, count| match &mut chunks {
                Some(chunks) => chunks.read_rows(&indexes, start, count),
                None => {
                    let region = ReadRegion::rows(spec, start, count)?;
                    read_region_framed(&indexes, &region, self.file.widths, &self.chunk_cache, pass)
                }
            };
            let first_window = match spec.storage() {
                RawReadStorage::Chunked {
                    chunk_dimensions, ..
                } => match chunk_dimensions.first().copied().filter(|&band| band > 0) {
                    Some(band) => rows - start_row % band,
                    None => rows,
                },
                RawReadStorage::Compact { .. }
                | RawReadStorage::Contiguous { .. }
                | RawReadStorage::ContiguousUnallocated
                | RawReadStorage::Virtual => rows,
            };
            let first_count = first_window.min(end_row - start_row);
            let decoder = {
                let raw = read_rows(start_row, first_count)?;
                // The reader returns errors from reading the first window before reserving output from
                // file dimensions. It uses `try_reserve` to return allocation errors if that capacity
                // is unavailable.
                out.try_reserve(values)
                    .map_err(|source| FormatError::AllocationFailed { values, source })?;
                let decoder = D::parse_decoder(dt)?;
                decoder.append_values(&raw, &mut out)?;
                decoder
            };
            let mut start = start_row + first_count;
            while start < end_row {
                let count = rows.min(end_row - start);
                let raw = read_rows(start, count)?;
                decoder.append_values(&raw, &mut out)?;
                start += count;
            }
            Ok(out)
        })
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
    pub fn read_string(&self) -> Result<Vec<String>, Error> {
        let dt = self.datatype()?;
        if data::is_vlen_string_datatype(&dt) {
            self.read_vlen_strings(VlenStringReadOptions::default())
        } else {
            let raw = self.read_raw()?;
            Ok(data_read::read_as_strings(&raw, &dt)?)
        }
    }

    /// Return the total bytes referenced by this VL string dataset.
    ///
    /// This is the payload equivalent of HDF5's `H5Dvlen_get_buf_size`: it
    /// excludes `Vec<String>` and `String` allocation metadata.
    pub fn vlen_string_payload_size(&self) -> Result<u64, Error> {
        let datatype = self.datatype()?;
        if !data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "VariableLength string",
                actual: "non-VariableLength string",
            }
            .into());
        }
        let dataspace = self.dataspace()?;
        let raw = self.read_raw()?;
        Ok(data::vlen_string_payload_size(
            &raw,
            dataspace.element_count()?,
            self.file.widths.offsets,
        )?)
    }

    /// Read a VL string dataset with explicit allocation limits.
    ///
    /// Both limits are checked before any string payload is materialized.
    pub fn read_vlen_strings(&self, options: VlenStringReadOptions) -> Result<Vec<String>, Error> {
        let descriptors = self.read_vlen_string_descriptors(options)?;
        Ok(self.file.try_with_source(|source| {
            let mut strings = Vec::with_capacity(descriptors.len());
            global_heap::visit_descriptor_payloads(
                &SourceReader::new(source),
                self.file.image_format(),
                descriptors.as_slice(),
                1,
                |payload| strings.push(data::decode_vl_string_owned(payload.into_bytes())),
            )?;
            Ok::<Vec<String>, FormatError>(strings)
        })?)
    }

    /// Visit a VL string dataset one element at a time.
    ///
    /// The string slice passed to `visitor` is valid only for the duration of
    /// that callback. This avoids retaining all decoded string payloads at once.
    ///
    /// On a read-write file (`File::open_rw`) the
    /// visitor runs while the file's engine lock is held, so it must not read
    /// or write through this file (or a clone / handle of it) — doing so
    /// deadlocks. Collect values and act on them after the call instead.
    pub fn visit_vlen_strings<F>(
        &self,
        options: VlenStringReadOptions,
        mut visitor: F,
    ) -> Result<(), Error>
    where
        F: FnMut(&str),
    {
        let descriptors = self.read_vlen_string_descriptors(options)?;
        self.file.try_with_source(|source| {
            Ok(global_heap::visit_descriptor_payloads(
                &SourceReader::new(source),
                self.file.image_format(),
                descriptors.as_slice(),
                1,
                |payload| visitor(&data::decode_vl_string_bytes(payload.as_bytes())),
            )?)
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
        let descriptors = self.read_vlen_string_descriptors(options)?;
        Ok(self.file.try_with_source(|source| {
            let mut objects = Vec::with_capacity(descriptors.len());
            global_heap::visit_descriptor_payloads(
                &SourceReader::new(source),
                self.file.image_format(),
                descriptors.as_slice(),
                1,
                |payload| objects.push(data::vl_byte_object(payload.into_bytes())),
            )?;
            Ok::<Vec<data::VlByteObject>, FormatError>(objects)
        })?)
    }

    fn read_vlen_string_descriptors(
        &self,
        options: VlenStringReadOptions,
    ) -> Result<CheckedVlDescriptors, Error> {
        let datatype = self.datatype()?;
        if !data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "VariableLength string",
                actual: "non-VariableLength string",
            }
            .into());
        }
        let count = self.dataspace()?.element_count()?;
        data::check_vlen_element_limit(options, count)?;
        let raw = self.read_raw()?;
        Ok(CheckedVlDescriptors::parse(
            &raw,
            count,
            self.file.widths.offsets,
            options,
        )?)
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
        let datatype = self.datatype()?;
        let Datatype::VariableLength(VariableLengthType::Sequence(sequence)) = &datatype else {
            return Err(FormatError::TypeMismatch {
                expected: "non-string VariableLength",
                actual: "non-VariableLength",
            }
            .into());
        };
        let base_type = sequence.element_type();
        if data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "non-string VariableLength",
                actual: "VariableLength string",
            }
            .into());
        }
        let element_size = base_type
            .stored_size(self.file.widths.offsets)?
            .get()
            .to_usize()?;
        let count = self.dataspace()?.element_count()?;
        data::check_vlen_element_limit(options, count)?;
        let raw = self.read_raw()?;
        let descriptors =
            CheckedVlDescriptors::parse(&raw, count, self.file.widths.offsets, options)?;
        let objects = self.file.try_with_source(|source| {
            let mut objects = Vec::with_capacity(descriptors.len());
            global_heap::visit_descriptor_payloads(
                &SourceReader::new(source),
                self.file.image_format(),
                descriptors.as_slice(),
                element_size,
                |payload| objects.push(data::vl_byte_object(payload.into_bytes())),
            )?;
            Ok::<Vec<data::VlByteObject>, FormatError>(objects)
        })?;
        Ok((objects, element_size))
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
        let raw = if n.is_zero() {
            Vec::new()
        } else {
            self.read_raw()?
        };
        let extracted = data::extract_embedded_vl_descriptors(&raw, slots, n, options)?;
        let objects = self.file.try_with_source(|source| {
            let mut objects = Vec::with_capacity(extracted.offsets.len());
            let reader = SourceReader::new(source);
            let format = self.file.image_format();
            for slot in &extracted.slots {
                global_heap::visit_descriptor_payloads(
                    &reader,
                    format,
                    slot.descriptors.as_slice(),
                    slot.element_size,
                    |payload| objects.push(data::vl_byte_object(payload.into_bytes())),
                )?;
            }
            Ok::<Vec<data::VlByteObject>, FormatError>(objects)
        })?;
        Ok(data::EmbeddedVlData {
            raw,
            offsets: extracted.offsets,
            objects,
        })
    }

    /// Returns the supported attribute values, keyed by name.
    ///
    /// See [`Group::attrs`] for value representations. Attributes whose datatypes have no
    /// [`AttrValue`] representation are omitted. Their datatypes are available through
    /// [`attr_datatypes`](Self::attr_datatypes), and individual attributes with their dataspaces
    /// through [`attr`](Self::attr).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AttributeDecode`] if decoding a supported value fails. The error
    /// identifies the attribute and retains the original [`FormatError`], also available
    /// through [`core::error::Error::source`]. Propagates errors from resolving the dataset,
    /// reading its metadata, or parsing attribute messages.
    pub fn attrs(&self) -> Result<BTreeMap<String, AttrValue>, Error> {
        self.file.attrs_of(&self.resolved()?.header)
    }

    /// Opens the attribute named `name` on this dataset, or returns `None` if absent.
    ///
    /// Searches compact and dense attribute storage for `name` without decoding unrelated
    /// attributes. Returns an [`Attribute`] handle whose [`Attribute::dataspace`],
    /// [`Attribute::datatype`], and [`Attribute::value`] methods inspect the attribute, including
    /// when its datatype has no [`AttrValue`] representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCommitted`] if this handle refers to a staged dataset that has not been
    /// committed, or [`Error::StagingWithdrawn`] if its staged creation was discarded. Propagates
    /// [`Error::Format`] and handle-resolution errors from resolving the dataset, reading its
    /// metadata, searching attribute storage, or parsing the matched attribute message.
    pub fn attr(&self, name: &str) -> Result<Option<Attribute>, Error> {
        Ok(self
            .file
            .attr_message_of(&self.resolved()?.header, name)?
            .map(|message| Attribute::new(Shared::clone(&self.file), message)))
    }

    /// The exact on-disk [`Datatype`] of every attribute on this dataset, keyed
    /// by name.
    ///
    /// See [`Group::attr_datatypes`] for what stored datatypes preserve that
    /// [`attrs`](Self::attrs) cannot, including how a boolean attribute is
    /// recognized. Note that this describes the *attributes*, not the dataset's
    /// own element type — that is [`datatype`](Self::datatype).
    ///
    /// Call [`attr`](Self::attr) and [`Attribute::dataspace`] to inspect an attribute's stored
    /// [`Dataspace`].
    ///
    /// # Errors
    ///
    /// Propagates errors from resolving the dataset, reading its metadata, or parsing
    /// attribute messages.
    pub fn attr_datatypes(&self) -> Result<BTreeMap<String, Datatype>, Error> {
        Ok(self
            .attr_messages()?
            .into_iter()
            .map(|a| (a.name, a.datatype))
            .collect())
    }

    /// Every attribute message on this dataset as it is encoded on disk, in the
    /// order the header holds them.
    ///
    /// See [`Group::attr_messages`] for why repack reads these rather than the
    /// decoded map.
    pub(crate) fn attr_messages(
        &self,
    ) -> Result<Vec<hdf5_pure_format::__private::AttributeMessage>, Error> {
        self.file.attr_messages_of(&self.resolved()?.header)
    }

    /// Reads this dataset's attributes with checked storage and creation metadata.
    ///
    /// # Errors
    ///
    /// Propagates object resolution, attribute-reading, and reconstruction-metadata errors.
    pub(crate) fn reconstruction_attributes(&self) -> Result<AttributeReconstruction, Error> {
        self.file
            .reconstruction_attributes_of(&self.resolved()?.header)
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
        if let Some(meta) = self.staged_meta()? {
            return Ok(meta.datatype);
        }
        let state = self.resolved()?;
        Ok(self.file.header_datatype(&state.header)?.into_datatype())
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
        let state = self.resolved()?;
        let entry = find_message_body(&state.header, MessageType::DATASPACE)?;
        Ok(DataspaceRecord::decode(
            self.file.message_body(entry)?.as_body(),
            self.file.widths.lengths,
        )?
        .into_shape())
    }

    pub(crate) fn data_layout(&self) -> Result<DataLayout, Error> {
        let state = self.resolved()?;
        let entry = find_message_body(&state.header, MessageType::DATA_LAYOUT)?;
        Ok(
            match DataLayout::inspect_body(
                self.file.message_body(entry)?.as_body(),
                self.file.widths,
            )? {
                DataLayoutBody::Complete(decoded) => decoded.into_value().into_layout(),
                DataLayoutBody::VirtualHeader(_) => DataLayout::Virtual,
            },
        )
    }

    pub(crate) fn filter_pipeline_parsed(&self) -> Result<Option<FilterPipeline>, Error> {
        Ok(self
            .filter_pipeline_source()?
            .read()?
            .map(|(pipeline, _)| pipeline))
    }

    /// Resolves the dataset header for reading its filter message.
    ///
    /// # Errors
    ///
    /// Propagates errors from resolving the dataset.
    pub(crate) fn filter_pipeline_source(&self) -> Result<DatasetFilterPipelineSource<'_>, Error> {
        Ok(DatasetFilterPipelineSource {
            file: &self.file,
            state: self.resolved()?,
        })
    }

    /// Whether this dataset's element bytes live in files outside this one
    /// (`H5Pset_external`, the External Data Files header message, type 7).
    ///
    /// Such a dataset carries a *contiguous* layout message whose data address
    /// is undefined — the same encoding a never-written dataset uses — so a
    /// caller that reads "no address" as "no storage" would call a dataset full
    /// of data empty. This crate does not follow the external files, so the only
    /// safe answer is to refuse: [`read_layout`](Self::read_layout) refuses a
    /// read of one rather than answering its fill value, and `repack` refuses to
    /// reproduce it without its data.
    pub(crate) fn has_external_storage(&self) -> Result<bool, Error> {
        Ok(self
            .resolved()?
            .header
            .messages
            .iter()
            .any(|m| m.msg_type == MessageType::EXTERNAL_DATA_FILES))
    }

    /// The data layout to read element bytes through, as opposed to the one
    /// [`layout`](Self::layout) reports.
    ///
    /// [`data_layout`](Self::data_layout) answers what the message records;
    /// this answers whether those bytes are reachable at all. The two differ for
    /// exactly one kind of dataset: an externally stored one, whose contiguous layout
    /// with no address is also what a never-written dataset carries, so reading
    /// it would answer the fill value for every element it holds. Introspection
    /// keeps answering — the address-less layout is the evidence a caller needs
    /// — while every path that turns a layout into bytes comes through here and
    /// refuses.
    fn read_layout(&self) -> Result<DataLayout, Error> {
        if self.has_external_storage()? {
            return Err(FormatError::UnsupportedExternalStorage.into());
        }
        self.data_layout()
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
        let DataLayout::Chunked {
            chunk_dimensions,
            index,
            ..
        } = self.data_layout()?
        else {
            return Err(Error::Format(crate::error::FormatError::ChunkedReadError(
                "chunk enumeration requires a chunked dataset".into(),
            )));
        };
        // An undefined index address means no storage is allocated yet.
        if index.address().is_none() {
            return Ok(Vec::new());
        }
        let dataspace = self.dataspace()?;
        let elem_size = self.element_size()?;
        // The chunk index stores base-relative addresses, in its root and in every internal
        // node, so the walk runs over a view of the file framed at the base. Every address it
        // reports stays in that frame.
        self.file.try_with_opened_source(|source| {
            let indexes = source.physical_view().stored();
            Ok(
                hdf5_pure_metadata::__private::chunk_index::collect_chunks_for_layout(
                    &indexes,
                    index,
                    &chunk_dimensions,
                    &dataspace,
                    elem_size,
                    self.file.widths,
                )?,
            )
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
    pub fn read_raw(&self) -> Result<Vec<u8>, Error> {
        let dt = self.datatype()?;
        let ds = self.dataspace()?;
        let dl = self.read_layout()?;
        // The data layout's on-disk addresses are left base-relative here;
        // `read_dataset_raw` applies the base address centrally (for both
        // contiguous and chunked layouts) by reading from a base-relative view of
        // the file.
        let pipeline = self.filter_pipeline_parsed()?;
        // A fill value message this parser cannot read does not, by itself,
        // make the dataset unreadable: it only decides what *unallocated*
        // storage looks like. Carry the uncertainty into the read and let it
        // fail there, and only there. `Dataset::fill_value` still reports the
        // parse error to a caller asking about the value.
        let elem_size =
            hdf5_pure_format::__private::stored_element_size_usize(&dt, self.file.widths.offsets)?;
        let fill_msg = self.fill_value_message();
        let fill = FillPattern::from_message_result(&fill_msg, elem_size);
        let spec = RawReadSpec::parse_with_offset_width(
            &dl,
            &ds,
            &dt,
            pipeline.as_ref(),
            fill,
            self.file.widths.offsets,
        )?;
        Ok(self.file.read_dataset_raw(spec, &self.chunk_cache)?)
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
        let (raw, datatype) = self.read_raw_selection_with_datatype(RegionRequest::Rows {
            start: rows.start_bound().cloned(),
            end: rows.end_bound().cloned(),
        })?;
        self.read_strings_from_raw(&raw, &datatype)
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
        let (raw, datatype) =
            self.read_raw_selection_with_datatype(RegionRequest::Hyperslab(&hyperslab))?;
        self.read_strings_from_raw(&raw, &datatype)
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
    /// object header at that address is neither a [`Group`] nor a [`Dataset`]. Propagates errors
    /// from reading the dataset's metadata, raw data, or target object headers.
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
    ///     Object::Group(_) => unreachable!(),
    ///     _ => unreachable!(),
    /// }
    /// # drop(objects);
    /// # drop(file);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixd_encodedp
    pub fn dereference(&self) -> Result<Vec<Object>, Error> {
        let dt = self.datatype()?;
        let Datatype::Reference(reference) = dt else {
            return Err(FormatError::TypeMismatch {
                expected: "object reference",
                actual: "non-reference datatype",
            }
            .into());
        };
        match reference.kind() {
            ReferenceKind::Object => {}
            ReferenceKind::DatasetRegion => {
                return Err(FormatError::TypeMismatch {
                    expected: "object reference",
                    actual: "dataset region reference",
                }
                .into());
            }
            _ => {
                return Err(FormatError::TypeMismatch {
                    expected: "object reference",
                    actual: "non-object reference",
                }
                .into());
            }
        }
        let reference_width =
            resolve_object_reference_width(reference.size(), self.file.widths.offsets)?;
        let elem_size = usize::from(reference_width.get());
        let raw = self.read_raw()?;
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        if !raw.len().is_multiple_of(elem_size) {
            return Err(FormatError::DataSizeMismatch {
                expected: elem_size,
                actual: raw.len(),
            }
            .into());
        }
        // Read after the element bytes the addresses came out of, which is the
        // one place these could be taken too late: a commit landing between that
        // read and this one would move the headers the addresses name, and a
        // handle labelled with the later revisions would call them current.
        let revisions = self.file.revisions();
        let mut out = Vec::with_capacity(raw.len() / elem_size);
        for chunk in raw.chunks_exact(elem_size) {
            let addr = RelativeAddress::new(hdf5_pure_format::__private::read_offset_width(
                chunk,
                0,
                reference_width,
            )?);
            out.push(FileInner::object_at_relative(&self.file, revisions, addr)?);
        }
        Ok(out)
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
        let datatype = self.datatype()?;
        data::require_compound_size(&datatype)?;
        let raw = self.read_raw()?;
        Ok(data::decode_compound_slice(&datatype, &raw)?)
    }

    /// Verify this dataset against its stored provenance hash.
    ///
    /// Recomputes the SHA-256 of the dataset's raw bytes and compares it with
    /// the `_provenance_sha256` attribute written by
    /// [`DatasetBuilder::with_provenance`](crate::DatasetBuilder::with_provenance).
    /// Returns [`VerifyResult::NoHash`](crate::VerifyResult::NoHash) when the
    /// dataset carries no provenance hash, so a missing hash is distinguishable
    /// from an actual mismatch.
    #[cfg(feature = "provenance")]
    pub fn verify_provenance(&self) -> Result<crate::provenance::VerifyResult, Error> {
        use crate::provenance::{self, ATTR_SHA256, VerifyResult};

        let attrs = self.attrs()?;
        let stored = match attrs.get(ATTR_SHA256).and_then(AttrValue::as_str) {
            Some(s) => s.trim_end_matches('\0').to_string(),
            None => return Ok(VerifyResult::NoHash),
        };

        let computed = provenance::sha256_hex(&self.read_raw()?);
        if computed == stored {
            Ok(VerifyResult::Ok)
        } else {
            Ok(VerifyResult::Mismatch { stored, computed })
        }
    }

    fn read_raw_selection(&self, request: RegionRequest<'_>) -> Result<Vec<u8>, Error> {
        let (raw, _datatype) = self.read_raw_selection_with_datatype(request)?;
        Ok(raw)
    }

    fn read_raw_selection_with_datatype(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<(Vec<u8>, Datatype), Error> {
        let datatype = self.datatype()?;
        let dataspace = self.dataspace()?;
        let layout = self.read_layout()?;
        let pipeline = self.filter_pipeline_parsed()?;
        let element_size = hdf5_pure_format::__private::stored_element_size_usize(
            &datatype,
            self.file.widths.offsets,
        )?;
        let fill_message = self.fill_value_message();
        let fill = FillPattern::from_message_result(&fill_message, element_size);
        let spec = RawReadSpec::parse_with_offset_width(
            &layout,
            &dataspace,
            &datatype,
            pipeline.as_ref(),
            fill,
            self.file.widths.offsets,
        )?;
        let region = request.parse(spec)?;
        let raw = self
            .file
            .read_dataset_region(&region, &self.chunk_cache, CachePass::LRU)?;
        Ok((raw, datatype))
    }

    fn read_strings_from_raw(&self, raw: &[u8], datatype: &Datatype) -> Result<Vec<String>, Error> {
        if !data::is_vlen_string_datatype(datatype) {
            return Ok(data_read::read_as_strings(raw, datatype)?);
        }
        let reference_size = VariableLengthDescriptor::serialized_size(self.file.widths.offsets);
        let elements = ElementCount::new((raw.len() / reference_size) as u64);
        let descriptors = CheckedVlDescriptors::parse(
            raw,
            elements,
            self.file.widths.offsets,
            VlenStringReadOptions::default(),
        )?;
        self.file
            .try_with_source(|source| -> Result<Vec<String>, Error> {
                let mut strings = Vec::with_capacity(descriptors.len());
                global_heap::visit_descriptor_payloads(
                    &SourceReader::new(source),
                    self.file.image_format(),
                    descriptors.as_slice(),
                    1,
                    |payload| strings.push(data::decode_vl_string_owned(payload.into_bytes())),
                )?;
                Ok(strings)
            })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn find_message(
    header: &ObjectHeader,
    msg_type: MessageType,
) -> Result<&hdf5_pure_format::__private::HeaderMessage, Error> {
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
/// has no [`LinkName`] for the iterators to pass, and they return its handle with `None` for a
/// path.
fn child_path_of(parent: Option<&ObjectPathBuf>, name: LinkName<'_>) -> Option<ObjectPathBuf> {
    Some(parent?.join(&LinkNameBuf::from(name)))
}

fn repack_group_link_error(error: GroupLinkInspectionError) -> Error {
    match error {
        GroupLinkInspectionError::Dense(error) => repack_dense_link_error(error),
        GroupLinkInspectionError::Format(error) => error.into(),
        GroupLinkInspectionError::MixedCompactAndDense => {
            Error::RepackUnsupported("a group mixes compact and dense links".into())
        }
        GroupLinkInspectionError::MixedSymbolTableAndModern => Error::RepackUnsupported(
            "a group mixes symbol-table storage with modern link storage".into(),
        ),
        GroupLinkInspectionError::Projection(LinkProjectionError::Format(error)) => error.into(),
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
        DenseLinkInspectionError::Format(error) => error.into(),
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
        DenseLinkInspectionError::Projection(LinkProjectionError::Format(error)) => error.into(),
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
        _ => Error::RepackUnsupported(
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
    /// For an editable backend, locks the write engine while `f` runs.
    fn borrow_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> R;
}

impl FileExt for File {
    fn borrow_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> R {
        self.inner.with_opened_source(f)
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
