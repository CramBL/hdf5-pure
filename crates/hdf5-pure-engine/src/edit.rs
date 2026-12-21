//! In-place editing of an existing HDF5 file (issue #32, Group C).
//!
//! The in-place edit engine opens an existing file and adds objects, overwrites dataset
//! values, or edits compact group attributes **in place**:
//! new data and object headers are allocated according to the file-space strategy, and
//! the object headers of the touched groups and their ancestors are rewritten so the
//! superblock points at the new root header. Nothing already in the file is moved, so the cost is
//! proportional to what you add, not to the file size — unlike the
//! read-everything-then-rebuild path through [`FileBuilder`](crate::FileBuilder).
//!
//! Both new datasets, new (sub)groups, and group attribute edits are supported,
//! at any existing group path. Adding into a nested group `/a/b` rewrites `b`'s
//! header (with the new link), then `a`'s header (repointing its link to `b`'s
//! new location), then the root's — "relocation up the tree". This is always
//! safe for *additions* because no surviving object is relocated except the
//! groups on the path being edited, and those are reachable only through links
//! this same commit rewrites (the root through the superblock); absolute
//! object-reference addresses to other objects stay valid.
//!
//! Deletion ([`Group::delete`](crate::Group::delete), the HDF5 `H5Ldelete`) is the mirror image:
//! the parent group's header is rebuilt without the removed link, relocated up
//! the tree the same way, and the unlinked object (and its subtree) is freed —
//! its blocks are returned to a session-local free list (see below). A deletion
//! and an addition at the *same* path in one commit is a **replacement** (issue
//! #305): the link is removed from the rebuilt parent before the new object's is
//! appended, and the one superblock write publishes both, so a rotating store
//! expresses a rotation as one commit and the path is never momentarily absent.
//! The original storage remains live until the superblock repoint. Under a strategy with
//! free-space managers, a later commit can reuse or truncate the released storage.
//! Object copy ([`File::copy`](crate::File::copy), the HDF5 `H5Ocopy`) deep-copies
//! a source subtree. The engine allocates fresh copies of every object, repoints internal
//! links and contiguous data addresses, and links the copy like an addition. The headers
//! are reproduced from their verbatim message bytes, so
//! datatypes, dataspaces, and attributes stay byte-exact. A chunked (and filtered)
//! dataset is copied with its chunk payloads and filter pipeline preserved
//! byte-for-byte, its index rebuilt at the new location. The same machinery,
//! [`File::copy_from`](crate::File::copy_from), copies an object **across two open files** — the
//! source being a separate [`File`](crate::File) reader rather than the file being
//! edited. Because the copy is byte-for-byte, the cross-file path refuses anything
//! that embeds a source-file absolute address (variable-length or reference data,
//! a committed datatype), which an in-file copy keeps valid by sharing the source
//! file's heaps and objects.
//!
//! Value overwrite ([`Dataset::write`](crate::Dataset::write), the HDF5 `H5Dwrite`) replaces
//! an existing dataset's values. The replacement's datatype and shape must
//! match the on-disk dataset. Contiguous, compact, and chunked (including filtered) datasets are
//! all supported, with chunk geometry and filter pipeline taken from the on-disk header. A
//! same-length contiguous overwrite writes straight into the existing data block without
//! rewriting the header when no other header changes apply, and without writing the superblock
//! when Phase 1 does not allocate. A chunked overwrite writes new chunks and a new chunk index,
//! updates the data-layout message, and reclaims the previous chunks and index. A compact overwrite
//! updates the inline data-layout message, and an unallocated or mismatched-length contiguous
//! overwrite allocates new storage and updates the data-layout message.
//!
//! When a commit stages edits without copies over version 1 or version 2 object headers
//! (excluding creations, deletions, and undersized relocations under non-persistent
//! [`FileSpaceStrategy::Page`]), each anchor-sized header updates at its existing address,
//! supporting targets with multiple hard links. Link edits on a symbol-table group require a
//! single hard link and convert its storage behind its header. Undersized single-link headers
//! relocate only themselves and repoint their parent links. Commits with copies, or creations,
//! deletions, or undersized headers under non-persistent `Page` allocation, relocate edited
//! headers and rebuild ancestors up to the root, which rejects non-root targets with multiple hard
//! links.
//!
//! # Scope
//!
//! Nonpersistent PAGE sessions support staged editing with bounded positioned I/O. Fixed-header
//! commits update headers at their existing addresses, write same-length contiguous overwrites
//! in place, and place new chunks, indexes, contiguous blocks, continuations, and dense storage
//! in fresh typed pages. Relocating commits append in fresh typed pages and relocate value
//! replacements, requiring supported attribute storage and a complete tree proved free of object
//! references. Nonpersistent PAGE sessions retain all old bytes except for superblock
//! publication, leave freed extents unavailable for reuse or truncation, and preserve the File
//! Space Info message. Immediate append, SWMR writing, and page buffering are unsupported.
//! Space reuse applies to other sessions.
//!
//! It is deliberately strict: rather than silently produce a degraded file, it
//! refuses with [`Error::EditUnsupported`] any case it cannot reproduce
//! faithfully. Requirements:
//!
//! - Address and length widths are independently 2, 4, or 8 bytes and remain unchanged during
//!   editing. A **userblock** (non-zero base address, as every MATLAB
//!   v7.3 `.mat` file has) is supported: addresses are read and written relative to the base and
//!   the userblock bytes are preserved verbatim. The engine applies every staged edit to a file
//!   with a userblock, paged or not: value overwrites, additions of contiguous and
//!   chunked/filtered datasets, in-place and relocating overwrites of every layout (with the old
//!   storage reclaimed), object deletion (with base-aware subtree reclaim), in-file copy,
//!   cross-file copy into a userblock destination, group creation, compact attributes, and
//!   free-space reuse. The engine counts a paged file's pages from the base address, so page 0
//!   holds the superblock. A cross-file copy requires a source without a userblock (see
//!   [`copy_from`](crate::File::copy_from)).
//!   Any superblock version (0–3) is accepted. On the fixed-header path, a symbol-table group
//!   keeps its symbol-table storage across attribute-only edits and converts to compact or dense
//!   link storage behind its header when its links change (requiring a single hard link), clearing
//!   any cached parent entry metadata and reclaiming the old symbol-table storage. On the
//!   relocating fallback path, a symbol-table group on the edited path is
//!   converted to a version 2 header and the superblock's root symbol-table entry is repointed.
//! - A group on an edited path may store links compactly or densely in an unfiltered
//!   managed fractal heap. Dense links are limited to 4096-byte encoded messages and seven-byte
//!   heap IDs. Link names must be valid UTF-8. The editor selects compact or dense storage from the
//!   final link count and the group's phase-change thresholds. It preserves link targets and name
//!   encodings across transitions. Continuation chunks are collapsed when the relocating path
//!   rewrites a header, while fixed-header edits preserve the header version and update or add
//!   continuations behind an anchor. On the relocating path, a version 1 group is converted to a
//!   version 2 header with its links and attributes, other group messages are omitted, and
//!   attributes the conversion cannot reproduce are rejected.
//! - An object that tracks **attribute creation order** is edited like any other: its 6-byte
//!   message records are walked and re-emitted, a new attribute takes the
//!   object's next creation index, an overwrite keeps the one it had, and a
//!   deletion leaves a gap rather than renumbering. A group that tracks **link**
//!   creation order works the same way: a link added to it takes the next index
//!   from the running maximum its Link Info message records, and a deletion
//!   leaves a gap there too. Storage transitions preserve the tracking and indexing policy,
//!   per-link indexes, and counter. Dense groups have a creation-order index when their policy
//!   enables indexing.
//! - Added datasets may be contiguous *or* chunked, with any filter the
//!   whole-file writer supports (deflate, shuffle, fletcher32, scale-offset,
//!   LZF, ZFP), and may declare extensible (maximum, optionally unlimited)
//!   dimensions. A chunked dataset's data and index — and any filtered chunks —
//!   are produced by the same builder the whole-file writer uses and placed according to
//!   the file-space strategy, so its object header is byte-identical to a freshly written
//!   one. A dataset may be empty (zero-element) under either storage, which is
//!   how an extensible dataset is created before the first
//!   [`append_staged`](crate::Dataset::append_staged) fills it: a contiguous one
//!   gets the undefined data address, a chunked one an index over zero chunks.
//!   A provenance dataset (`with_provenance`) is
//!   supported, its attributes computed the same way the whole-file writer
//!   computes them. A contiguous dataset may carry a variable-length-string
//!   payload (`with_vlen_strings`) or per-element object-reference targets
//!   (`with_path_references`); chunking either is not supported. A
//!   path-resolved reference may target any object this commit is not itself
//!   still writing (an ancestor group, a same-depth sibling group ordered
//!   later in the same commit, a copy destination or its interior, a
//!   `write_dataset` target, or an object this commit deletes) — targeting
//!   one of those is refused, up front and before any byte of the commit is
//!   written, rather than resolved to a stale or wrong address; a path that
//!   resolves nowhere at all becomes an undefined reference, matching the
//!   whole-file writer. Every
//!   added dataset must have a fixed-size datatype. Group, root, and **dataset**
//!   attribute edits (`set_group_attr` / `set_dataset_attr`) may be fixed-size or
//!   variable-length. The editor stores compact attributes in a fractal heap when an edit
//!   increases their count above the object's stored maximum, when that maximum is zero, or
//!   when a surviving message overflows the header's 2-byte size field. An omitted maximum
//!   defaults to eight.
//!   After a count decrease below the stored minimum, the editor returns dense attributes to
//!   compact storage if every remaining message fits. An omitted minimum defaults to six.
//!   The editor retains dense storage by count when the minimum is zero
//!   ([`attributes::plan_attr_ops`]). Dataset attribute edits update anchor-sized headers in place
//!   with multiple hard links supported, and relocate only undersized single-link headers.
//! - A new group's parent must already exist or be created in the same session
//!   (each level created explicitly); intermediate groups are not auto-created.
//! - Rows can be appended to an existing chunked, unlimited, Extensible-Array
//!   dataset **immediately and in place** with an in-place append (amortized O(1),
//!   crash-atomic, no `commit`), interleaved with the staged edits above. A
//!   target must satisfy the requirements of [`Dataset::append`](crate::Dataset::append).
//!   The first nonempty write initializes an eligible empty dataset's unallocated index.
//!   Unsupported targets return [`Error::AppendInPlaceUnsupported`].
//!
//! # Free-space reuse (issue #21)
//!
//! The reuse described below applies to persistent PAGE and other reusable-space sessions.
//!
//! Each commit vacates space: the object headers it rewrites are superseded, and
//! a deletion abandons its target's blocks. Under a strategy with free-space
//! managers, `H5F_FSPACE_STRATEGY_FSM_AGGR` or `H5F_FSPACE_STRATEGY_PAGE`, the
//! session records those regions in a free list and writes a later object into a
//! freed region that fits it, appending only where none does. It records a region
//! shorter than the file's threshold only where the region adjoins recorded free
//! space ([`FreeList::release_all`]), and drops it otherwise. A paged session
//! merges a region shorter than a page only with free space in the same page, and
//! a region of a page or more only with whole free pages or with the space it
//! cannot place (unclassified PAGE space). It records the free tail of a page it pads
//! whatever the threshold. When freed space and dropped regions form
//! a run reaching end-of-file, the commit truncates the file to where the run
//! starts, rounded up to a page boundary in a paged file. A paged session counts
//! a dropped region in that run only where the region spans a page or more. A
//! persisting commit retains free space for future managers
//! ([`FreeList::release_trailing_run`]). A commit that appends its managers retains the whole run.
//! Under `H5F_FSPACE_STRATEGY_AGGR` and `H5F_FSPACE_STRATEGY_NONE`, which have no
//! free-space managers, the session discards the regions it vacates.
//! Opening a file with malformed File Space Info returns the parse error.
//! Under `H5F_FSPACE_STRATEGY_AGGR`, staged edits
//! and immediate appends allocate from separate metadata and raw aggregates with
//! 2048-byte refill blocks. A clean close or drop releases unused
//! aggregate space at EOA after publishing the shorter EOA with the same root. An uncertain
//! publication prevents this cleanup. An ordinary read-write session under
//! `H5F_FSPACE_STRATEGY_FSM_AGGR`, including a file without a recorded strategy, tries reusable
//! free space before these aggregates for staged edits and nonpersistent appends. Persistent
//! appends release aggregate spare through manager publication and allocate exact extents.
//! During persistent staged edits, the editor excludes active aggregate spare from the managers
//! and releases surrendered spare through a manager rewrite. SWMR sessions under
//! `FSM_AGGR` and PAGE sessions use no classic aggregates.
//! The reuse is crash-safe: it only ever overwrites space
//! freed by an *earlier*, already-durable commit (never space the current commit
//! is mid-way through freeing), and truncation happens only after the superblock
//! recording the smaller end-of-file is itself durable. A commit that fails
//! before its repoint gives back what it drew, so a failed attempt costs the
//! session nothing.
//!
//! Immediate [`Dataset::append`](crate::Dataset::append) allocates provisional chunk and index
//! storage through [`crate::chunk_index_inplace::Store::allocate`]. In a persistent session, the
//! editor publishes replacement free-space managers before linking references to those allocations.
//! The editor excludes complete owned extents and the replacement managers' storage from recorded
//! free sections, and retains unused free space under the configured threshold policy. The object
//! root and unrelated staged edits are preserved. An interruption before publication leaves the
//! preceding managers authoritative. An interruption after publication can leave actual allocations
//! unreferenced. The editor cannot recover space stranded by an earlier writer without ownership
//! records.
//!
//! During persistent appends, the editor releases unused classic aggregate spare through manager
//! publication and allocates exact extents. Without persistence, the editor can reuse session free
//! space and classic aggregates. The SWMR writer allocates append-only because its readers may be
//! using earlier storage. Manager loading and serialization depend on the number of free sections.
//!
//! Staged commits place objects through [`WriteEngine::reserve`] and [`WriteEngine::place`],
//! including chunked dataset data and dense attribute heaps. The writer sizes relocatable
//! objects before placement and serializes their addresses after reservation.
//! A paged file (`H5F_FSPACE_STRATEGY_PAGE`) draws only from free
//! space of the page type it is placing, so reuse cannot make metadata and raw
//! data share a page — except from pages that are *wholly* free, which hold
//! nothing of either type to be mixed with and so may be opened for either page
//! type ([`SessionSpace::allocate`]). The free-space rewrite a commit
//! performs is placed through the same allocator where anything fits, rather than
//! at end-of-file (which on a paged file costs a page of its own), and that is
//! what keeps a delete-and-recreate workload from growing by a tail per commit
//! (issue #286 for the paged tail, issue #358 for the flat one).
//!
//! Reclaim is best-effort and conservative. Contiguous and chunked datasets
//! (chunk index plus chunk data) and whole group subtrees are reclaimed. Dense attribute and dense
//! group version 2 B-tree indexes are reclaimed when their owning storage becomes dead. The editor
//! also reclaims their fractal heaps where complete ownership is proven, including managed-space
//! manager headers, complete allocated section lists, and filtered huge-object allocations.
//! Logical sections within the heap are excluded from file-space reclamation. Unless a copy or
//! raw-bytes address write cleared session heap tracking, the editor reclaims session-local global
//! heap collections superseded by dataset overwrites and, on fixed-header commits, collections
//! placed for deleted or replaced datasets once their last hard link is removed. Pre-session
//! collections remain allocated. Storage whose allocations cannot be enumerated exhaustively, such
//! as a managed heap block with an active filter this crate does not decode, is
//! left as dead bytes. This avoids freeing a region that may still be in use. Under-reclaiming only
//! wastes space. Over-reclaiming could corrupt the file.
//!
//! On a paged file, the editor reuses sections from small metadata and raw managers according to
//! their page type. From a generic-large section, it reuses complete interior pages for either
//! page type and retains partial edges as unclassified. Other manager sections remain
//! unclassified and are excluded from allocation. The editor retains these fragments in the
//! persisted managers, preserving page separation where the type of a partial page is unknown
//! ([`WriteEngine::whole_index_is_eligible_for_raw`]).
//!
//! Space this editor vacates and cannot place is *dead* rather than lost
//! (dead PAGE space): out of use, not yet reusable. A page whose every byte is
//! free or dead holds nothing of either type, so it is promoted whole into the
//! free lists (whole-page promotion) - the same rule that lets
//! one page type claim a wholly free page from the other. That is what bounds a
//! paged file under delete-and-recreate churn: reclaim lands at page granularity
//! where the page type cannot be shown, rather than not at all (issue #388).
//!
//! Whether the free list outlives the session depends on how the file was
//! created. For the default (non-persisting) file it is **not** persisted: it is
//! forgotten on close, so reuse and shrinkage apply to churn within a session,
//! and a single delete-then-close shrinks the file only when the freed bytes
//! reach end-of-file. A file created with
//! `H5Pset_file_space_strategy(persist = true)` instead **persists** its free
//! space: `open` seeds the list from the on-disk free-space managers (the
//! `FSHD`/`FSSE` blocks the superblock-extension File Space Info message points
//! at), and each commit rewrites those managers, so freed regions survive
//! close/reopen and are reused across sessions — by this crate and the reference
//! C library alike. Such a commit *records* the freed space it keeps rather than
//! forgetting it; the blocks holding the managers go into space an earlier commit
//! freed, or past all live data when none fits, and the superblock is repointed
//! last, so a crash before the repoint leaves the prior file wholly intact.
//!
//! Freed space that reaches the end of the file is given back there too
//! (issue #418): the commit lowers the end-of-allocation to where the run starts,
//! drops those sections from the managers it writes, and truncates the file once
//! the smaller superblock is durable — page-aligned on a paged file, so the end
//! of allocation stays a whole number of pages. The writer retains a reserve for future
//! manager tails and trims only when it can release at least as much space as it retains
//! ([`FreeList::release_trailing_run`]). A commit whose own tail had to be appended
//! *above* the run it freed takes a second, tail-only rewrite to move the blocks
//! down into it ([`WriteEngine::shrink_to_the_trailing_free_run`]) — the delete
//! case, where the freed regions only become writable once the repoint that
//! freed them is durable. Whole-file compaction that reclaims every hole at once
//! is still the separate repack path.

#![allow(clippy::self_named_module_files)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
#[cfg(all(test, feature = "std"))]
use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use core::ops::Index;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::SuperblockExt;
#[cfg(any(feature = "fs", test))]
use hdf5_pure_core::__private::SuperblockStatusFlagsExt;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockStatusFlags;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private as datatype;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeader;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::SharedMessageTableMessage;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ExtensionMessages;
use hdf5_pure_metadata::__private::ExtensionSummary;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectHeaderChunk;
use hdf5_pure_metadata::__private::ObjectId;
#[cfg(any(feature = "fs", test))]
use hdf5_pure_metadata::__private::OpeningMetadata;
use hdf5_pure_metadata::__private::SharedTableSummary;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_space::__private as free_space;
use hdf5_pure_space::__private::AllocationClass;
#[cfg(doc)]
use hdf5_pure_space::__private::FreeList;
use hdf5_pure_space::__private::ReservationRequest;
use hdf5_pure_space::__private::{
    Extent as FreeExtent, FreeClass, ManagerKind, PageTransition, PageType, SessionSpace,
};

use self::aggregation::AggregateSpace;
use self::commit::PagePublicationSuperblocks;
use self::commit::PublicationState;
use self::commit::plan::InvalidatedAddresses;
#[cfg(all(test, feature = "std"))]
use self::commit::plan::Node;
use self::context::FileContext;
use self::dataset::FlatDataset;
#[cfg(doc)]
use self::dataset::{MovingWrite, WritePlan};
use self::free_snapshot::FreeSpaceSnapshot;
#[cfg(all(test, feature = "std"))]
use self::group::LinkCreationOrder;
pub(crate) use self::object_header::OhRegion;
use self::staging::StagedEdits;
use crate::error::{Error, FormatError};
#[cfg(any(feature = "fs", test))]
use crate::file_create_properties::FileCreateProperties;
use crate::file_lock;
use crate::file_space_info::DEFAULT_THRESHOLD;
use crate::file_space_info::FileSpaceInfo;
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::FileSpaceStrategy;
use crate::filter_pipeline::FilterPipeline;
use crate::free_sections::FreeSection;
use crate::free_sections::FreeSectionExt;
use crate::free_sections::FreeSections;
use crate::free_sections::FreeSectionsExt;
use crate::free_sections::PersistedManagerSet;
use crate::free_sections::ReusableSpaceStats;
use crate::free_space_manager;
use crate::free_space_manager::PersistedSections;
use crate::image::BufferedStorage;
use crate::image::{EditImage, PersistedHandle, StorageBackend, WriteBuffering};
#[cfg(any(feature = "fs", test))]
use crate::libver::LibVerExt;
use crate::libver::{LibVer, WritableTarget};
use crate::object_path::ObjectPathBuf;
use crate::source::MetadataCacheConfig;
use crate::source::OpenedSource;
use crate::source::OriginalSource;
use crate::source::PhysicalView;
use crate::source::Source;
use crate::source::SourceReader;
#[cfg(doc)]
use crate::type_builders::ObjectRefTarget;

pub(crate) use self::staging::{StagedChild, StagedKind, StagedMeta, StagedObject};

use self::block::{BlockRequest, EncodingDependency, PlannedBlock};

mod aggregation;
pub(crate) mod allocation;
mod analysis;
mod append;
mod array;
pub(crate) mod attributes;
mod block;
mod commit;
mod context;
mod copy;
mod dataset;
mod free_snapshot;
#[cfg(feature = "fs")]
mod fs;
mod global_heap_liveness;
mod group;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "std")]
mod group_inspection;
mod group_links;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "std")]
mod native_crosschecks;
pub(crate) mod object_header;
#[cfg(test)]
#[cfg(feature = "std")]
mod observations;
mod paged_persistence;
mod reclaim;
#[cfg(all(test, feature = "std"))]
pub(crate) use reclaim::test_util::{SpaceOwnership, storage_snapshot};
mod reservation;
pub(crate) mod retirement;
mod root_reclamation;
mod staging;
mod tail_recycling;
#[cfg(test)]
#[cfg(feature = "std")]
mod test_util;
#[cfg(all(test, feature = "std"))]
pub(crate) use test_util::open_observed_engine;

pub(crate) use self::append::AppendGeometry;
pub use self::append::AppendOptions;
pub(crate) use self::append::AppendTarget;
pub(crate) use self::append::LocatedState;
pub use self::append::{AppendBuilder, LossyTailReencoding};
#[cfg(all(test, feature = "std"))]
pub(crate) use self::append::{datatype_is_raw_appendable, locate_dataset_state};
pub(crate) use global_heap_liveness::GlobalHeapLiveness;

/// An undefined on-disk address (all bits set), HDF5's "no address" sentinel.
const UNDEF: u64 = u64::MAX;

/// The refusal both address-side reference screens report: an object reference
/// this commit writes names an object the same commit removes.
///
/// One constant because the screens differ only in where the address came from
/// — [`WriteEngine::resolve_reference_target`] takes it from a builder's
/// [`ObjectRefTarget::Raw`], [`screen_resolved_references`] reads it out of a
/// dataset's or an attribute's element bytes — and a caller must not be able to
/// tell them apart by the message. It is the address-side twin of the by-name refusal
/// `resolve_reference_target` reports for a path, and shares its second clause.
const REFERENCE_INTO_RECLAIMED_SPACE: &str = "a reference this commit writes holds the address of an object this commit deletes, or of \
     one under it; the reference would be left pointing at storage the delete can reclaim";

/// The refusal for the other half of [`InvalidatedAddresses`]: the object is
/// still there, but not at that address any more.
///
/// It can offer a way out, which the removal refusal cannot: the target still
/// exists, so a path names it. Whether the path *works* depends on which half of
/// [`InvalidatedAddresses::moved`] the target came from, which is why the message
/// names separate commits as well rather than promising the first.
/// [`WriteEngine::resolve_reference_target`] resolves a **dirty group** once this
/// commit has placed it, and reports "still writing" until then; a **relocating
/// dataset write** it refuses outright, by exact match against `write_targets`,
/// with no later point at which that changes.
const REFERENCE_TO_A_MOVED_OBJECT: &str = "a reference this commit writes holds the pre-commit address of an object this commit \
     rewrites elsewhere; name the target by path (`with_path_references`) so it resolves to \
     where the object lands, or use separate commits";

/// A shared-message (SOHM) index record does not always name a heap entry: where
/// libhdf5 shares a message written into an object header it
/// already holds open, the record names *that header* and the message stays
/// where it is. Such a record is a stored address like any other, and it is the
/// one no rewrite reaches — the index lives outside every object a commit
/// rebuilds, and this engine writes no shared-message indexes. A commit that
/// removed or moved the named header would leave the file's own index pointing
/// at bytes that are no longer there, which the next library to share a message
/// would follow.
const SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT: &str = "this file's shared-message (SOHM) index names an object header this commit \
     removes or rewrites elsewhere, and the index cannot be updated in place; \
     rewrite the file with `repack` instead";

/// Upper bound on the number of object headers walked when counting hard links
/// across the file (issue #77 / reclaim safety). Far beyond any real file; a
/// graph larger than this aborts the count, and the commit then leaves deleted
/// objects unreclaimed (a safe leak) rather than risk an unbounded walk.
const MAX_LINK_GRAPH_NODES: u32 = 1 << 24;

/// A live [`BufferedAppender`](crate::BufferedAppender)'s hold on a dataset.
///
/// The appender accepts elements into memory and is the only thing that can
/// write them, so any staged edit that would make its flush refuse turns
/// accepted data into lost data at drop time. The claim lets the engine refuse
/// that edit up front instead.
struct AppenderClaim {
    /// Identifies this claim for release; ids are never reused within a session.
    token: u64,
    /// The appender's dataset path, or `None` for a handle reached by object
    /// reference. Such a handle is named by object-header address, which *any*
    /// staged edit may move, so a path-less claim conflicts with everything —
    /// exactly the rule `append_prepare` already applies to that target.
    path: Option<ObjectPathBuf>,
}

impl AppenderClaim {
    /// Returns `true` if this claim covers the dataset `path` identifies, or if either side has
    /// no path.
    fn conflicts_with(&self, path: Option<&ObjectPathBuf>) -> bool {
        match (&self.path, path) {
            (Some(claimed), Some(candidate)) => claimed == candidate,
            _ => true,
        }
    }
}

/// The in-place write engine behind the owned read-write [`File`](crate::File)
/// (its `Backend::Edit`).
///
/// Reads and edits the file through an [`EditImage`], which owns the backing
/// store and controls how much of the file stays resident. It supports two commit
/// models: staged tree edits applied by [`commit`](Self::commit), and immediate
/// crash-atomic in-place appends (`append_inplace_gathered`).
pub struct WriteEngine {
    /// The file bytes this session reads and edits, behind the [`EditImage`]
    /// abstraction: reads go through its [`Source`] impl, and the write side —
    /// the end-of-file cursor, `append`, `write_at`, `truncate`, and the
    /// durability barriers — through its own primitives.
    ///
    /// Nothing in the engine assumes the whole file is resident, so reads and writes
    /// go through the store-backed image on demand.
    image: Box<dyn EditImage + Send>,
    context: FileContext,
    /// Every edit this session has staged and not yet applied. Held as one
    /// value so that [`commit`](WriteEngine::commit) can take the whole set out
    /// for the duration of an attempt and put it back when that attempt
    /// refuses; see [`StagedEdits`].
    staged: StagedEdits,
    /// Datasets with a live [`BufferedAppender`](crate::BufferedAppender), which
    /// holds accepted elements only it can write. A staged edit that would stop
    /// that appender from flushing is refused while the claim stands, rather
    /// than left to fail in the appender's `Drop`, where there is no caller to
    /// report it to and the buffer is simply lost. See `refuse_if_claimed`.
    appender_claims: Vec<AppenderClaim>,
    /// Monotonic id for the next claim, so releasing one is exact even when two
    /// appenders on different datasets are live at once.
    next_appender_token: u64,
    /// The reusable-space strategy established from the file's File Space Info at open.
    ///
    /// It owns the flat or PAGE free-space state and its threshold. Strategies without reusable
    /// free-space managers, and an unreadable strategy, use [`SessionSpace::Disabled`].
    ///
    /// Its extents are stored addresses, relative to the base address, as a free-space manager
    /// records them.
    space: SessionSpace,
    /// Classic aggregate windows for staged edits and nonpersistent immediate appends under
    /// [`FileSpaceStrategy::Aggr`] or [`FileSpaceStrategy::FsmAggr`].
    ///
    /// An ordinary read-write session without a recorded strategy uses FSM_AGGR with persistence
    /// disabled.
    aggregation: Option<AggregateSpace>,
    /// Allocator rollback and persisted-manager authority for immediate allocation batches.
    append_allocator: allocation::AppendAllocator,
    /// Whether this file has been *proved* to hold no object reference at all —
    /// the one thing that lets a commit skip the walk that repoints them
    /// (issue #324).
    ///
    /// Set by a walk that reaches every object and finds no reference-holding
    /// datatype; every later commit in this session then skips the walk
    /// outright, which matters because the walk is linear in the file's object
    /// count and the file that needs it is the exception.
    ///
    /// One bit rather than three states, because "not yet walked" and "walked
    /// and found one" are the same instruction to the caller: walk. Only the
    /// proof is worth carrying.
    ///
    /// The commit clears this flag if a staged dataset's datatype or one of its
    /// attribute datatypes contains object references, if a staged overwrite's
    /// datatype contains them, or if either copy collection is nonempty.
    /// Copies invalidate the cached result even when they contain no
    /// references. The in-place-only commit path returns before this check.
    proved_free_of_references: bool,
    /// Free-space persistence read from the file's superblock extension on
    /// `open` (the file-creation `H5Pset_file_space_strategy(persist = true)`
    /// setting). `None` for the default non-persisting file; when `Some`, every
    /// [`commit`](Self::commit) rewrites the on-disk free-space managers so the
    /// free list survives close/reopen.
    persist: Option<PersistState>,
    /// The first stored page boundary available to a non-persistent PAGE session.
    ///
    /// Set at open at or beyond both the recorded EOA and the physical extent. Such a session
    /// appends every allocation, retains freed extents, and publishes only through the superblock.
    fresh_page_boundary: Option<RelativeAddress>,
    /// Per-dataset geometry cache for the immediate O(1) in-place append
    /// ([`append_inplace_gathered`](Self::append_inplace_gathered)), keyed by the dataset's resolved
    /// **object-header address** (not its path, so two hard links to one dataset
    /// share one entry). Populated on the first append to a dataset and maintained
    /// across appends; cleared wholesale at the entry of every non-trivial
    /// [`commit`](Self::commit), since a commit can relocate a cached header or
    /// free the region it points into (see `commit`).
    located: SessionCache<ObjectId, Box<LocatedState>>,
    /// Complete source-ownership proof for finite chunk retirement, cached until a commit begins.
    chunk_ownership: Option<Box<reclaim::ExclusiveChunkOwners>>,
    /// Physical ranges of global heap collections placed by this session for variable-length
    /// overwrites, keyed by dataset path.
    ///
    /// A later overwrite can reclaim these collections while their ownership remains exclusive.
    /// [`invalidate_heap_provenance`](Self::invalidate_heap_provenance) clears the recorded
    /// ownership before an operation could share them. Collections present at open remain
    /// allocated during overwrites.
    vl_overwrite_heaps: BTreeMap<ObjectPathBuf, Vec<FileRange>>,
    /// Heap collections superseded by a value overwrite this commit is applying,
    /// freed once the commit's superblock repoint has landed — never before, so
    /// a mid-commit crash leaves the prior root reaching bytes that are still
    /// there. Drained into the commit's `to_free` list; cleared at commit entry,
    /// so an attempt that fails partway frees nothing on the next one.
    superseded_heaps: Vec<FileRange>,
    /// The bytes each same-length in-place overwrite of the commit in flight
    /// wrote over, so a commit that fails before its linearization point can put
    /// the dataset's values back (issue #344).
    ///
    /// Everything else a commit places is written where nothing reaches it until
    /// the superblock is repointed, so an attempt that stops short of the
    /// repoint is invisible. A same-length value overwrite is the exception:
    /// [`WritePlan::InPlace`] writes straight over the dataset's existing data
    /// block, which the *current* root already reaches, so there is no repoint
    /// to withhold and the new values are live the moment they land. This
    /// journal is how they are withheld anyway.
    ///
    /// Prior bytes are appended by [`write_inplace_journaled`](Self::write_inplace_journaled).
    /// Whole rollback through [`undo_inplace_writes`](Self::undo_inplace_writes) restores every
    /// entry. Scoped completion releases or restores its suffix while preserving earlier entries.
    /// Every [`commit`](Self::commit) that returns leaves it empty, and one that
    /// unwinds does not, which is why the next commit clears it on entry rather
    /// than trusting it.
    ///
    /// **It costs a full copy of every value being replaced, read back off the
    /// file first.** Measured on the bounded backing, whose contract is not to
    /// hold the file in memory: a same-length overwrite of a 4 MB dataset made
    /// its commit read 4,000,197 bytes where the same commit without the
    /// journal read 197, and held the 4 MB until the commit ended. That is the
    /// price of the guarantee and it is charged on the success path too, since
    /// whether the bytes will be needed is not known until the attempt ends.
    /// `a_bounded_commit_reads_the_value_it_is_replacing` states the rule so
    /// the number is in the repository rather than a surprise.
    ///
    /// The alternative — planning a same-length overwrite as a relocating write,
    /// as a variable-length one already is — would cost nothing here and was
    /// rejected for a harder reason than cost: a relocating write is refused for
    /// a dataset with more than one hard link
    /// ([`count_incoming_hard_links`](Self::count_incoming_hard_links)), so it
    /// would start refusing overwrites this engine accepts today.
    inplace_undo: Vec<(PhysicalAddress, Vec<u8>)>,
    /// True when this engine was opened for SWMR writing
    /// ([`open_swmr_writer`](Self::open_swmr_writer)): the append engine then
    /// enforces the SWMR subset (unfiltered, chunk-aligned) so a concurrent
    /// reader never observes a torn view. `false` for an ordinary edit session.
    swmr_mode: bool,
    /// Set by the first [`commit`](Self::commit) that does any work. A commit can
    /// relocate an object header, and nothing on disk distinguishes a relocated
    /// header from the intact bytes it vacated — the old header still parses, and
    /// its data-layout message still points at the live chunk index. An
    /// [`AppendTarget::Header`] captured before that commit would therefore append
    /// successfully *into the dead header*, growing its dataspace while the live
    /// dataset stayed put, and report `Ok`. A path is re-resolved on every append
    /// and so survives a commit; a raw address does not, so it is refused once one
    /// has run. A commit rolled back before publication restores the value this
    /// had, since it moves no header.
    committed: bool,
    /// Object-header address for each path an in-place append has resolved in
    /// this session. A single `Dataset::append` asks for the target's geometry
    /// and then appends to it, and a loop of appends repeats that; without this
    /// the path would be walked from the root on every one of those steps.
    ///
    /// An in-place append never moves an object header — that is why
    /// [`located`](Self::located) can be keyed by address and survive appends —
    /// so only a commit can stale an entry, and it clears both together.
    resolved: SessionCache<ObjectPathBuf, ObjectId>,
    /// Whether this session splits a large in-place append into batches so peak memory stays
    /// bounded by the batch budget.
    ///
    /// Enabled by [`open_rw_prepared`](Self::open_rw_prepared) and
    /// [`open_storage`](Self::open_storage), and disabled for SWMR writers. See
    /// [`batch_elems`](Self::batch_elems).
    batched_appends: bool,
    /// The on-disk format this session may write, resolved from the fapl's
    /// [`FileAccessProperties::with_libver_bounds`]. `None` — the default —
    /// means unconstrained: the session adds whatever the content needs, which
    /// is what lets a file the C library wrote under its own bounds be edited at
    /// all.
    ///
    /// When bounds are configured, the editor rejects newly added chunked storage, copied version
    /// 4 layout messages, and the relocation of a version 1 chunk B-tree under an upper bound below
    /// [`LibVer::V110`]. It rejects newly emitted native complex datatypes under an upper bound
    /// below [`LibVer::V200`]. It takes the layout message version of added contiguous datasets
    /// from the lower bound, and the superblock version stays the file's.
    ///
    /// [`FileAccessProperties::with_libver_bounds`]: crate::FileAccessProperties::with_libver_bounds
    libver_target: Option<WritableTarget>,
    /// The physical file length associated with the persisted free-space state.
    ///
    /// [`finalize_persist`](Self::finalize_persist) compares this length with the image length
    /// and checks aggregate state and [`fsm_dirty`](Self::fsm_dirty)
    /// before rewriting the managers.
    /// This field is used when [`persist`](Self::persist) is `Some`.
    fsm_len: u64,
    /// Whether confirmed immediate retirements require another manager publication.
    fsm_dirty: bool,
    /// The latest publication attempt's completion state and rollback eligibility.
    ///
    /// Non-persistent PAGE sessions retain an attempted state after an error. Before consuming
    /// another staged set, the editor completes a barrier and verifies the issued superblock.
    /// Explicit synchronization performs the same verification. Other publishers reset the
    /// state when beginning a new attempt.
    publication: PublicationState,
    /// Expected superblock encodings for an unresolved nonpersistent PAGE publication.
    page_publication_superblocks: Option<PagePublicationSuperblocks>,
    /// Whether a [`stage_atomically`](Self::stage_atomically) batch is open, so
    /// [`refuse_mid_batch`](Self::refuse_mid_batch) can keep
    /// [`StagedEdits::rewind`]'s truncation an exact undo.
    staging_batch: bool,
    /// How many times the staged set has left this session, consumed by a commit
    /// or discarded.
    ///
    /// It is what tells a handle born onto a staged creation
    /// ([`staged_generation`](Self::staged_generation)) which of two things has
    /// happened since: the object it names was published, so it addresses the
    /// file now — or the staging was withdrawn under it, and it names nothing.
    /// Both leave the staged set without an entry at its path, and reading them
    /// the same way is what let such a handle silently retarget onto whatever
    /// the file held at that path.
    ///
    /// Every [`commit`](Self::commit) advances it. A commit that fails before
    /// its publish discards the staged set, and so does
    /// [`discard_staged_edits`](Self::discard_staged_edits): both also record the
    /// generation they end in `discarded_generations`.
    staged_generation: u64,
    /// The generations whose staged set a commit that failed before its publish, or a discard,
    /// dropped.
    ///
    /// A handle born in one of them names nothing, where a handle born in any
    /// other earlier generation addresses the file.
    discarded_generations: BTreeSet<u64>,
    /// Superblock status flags this session raised on the file and holds for its
    /// lifetime — the SWMR pair, or the page buffer's crash mark — or `0` when it
    /// holds none.
    ///
    /// A clean commit publishes *this* rather than a literal zero. The zero was
    /// there to scrub a flag the file arrived carrying (one a crashed writer left
    /// behind), and it still does: this is `0` unless the session raised
    /// something itself. What it must not do is scrub a mark that is still
    /// standing for a reason, which a page-buffered session's is for every
    /// commit it makes (issue #308).
    ///
    /// Maintained only by [`set_consistency_flags`](Self::set_consistency_flags),
    /// which is the one place this crate writes that byte, so the field cannot
    /// drift from what is on the disk.
    held_status_flags: SuperblockStatusFlags,
    /// Who owns this session's `fsync` cadence, from the fapl's
    /// [`FileAccessProperties::with_sync_policy`]. Consulted by
    /// [`barrier`](Self::barrier) and [`barrier_data`](Self::barrier_data) —
    /// every durability point the write paths define — and by nothing else, so
    /// [`force_sync`](Self::force_sync) can serve an explicit
    /// [`File::sync`](crate::File::sync) whatever it says.
    ///
    /// [`FileAccessProperties::with_sync_policy`]: crate::FileAccessProperties::with_sync_policy
    sync_policy: SyncPolicy,
    durable_eof: u64,
    highest_superblock_eof_since_sync: u64,
}

/// The durability policy for a read-write editing session.
///
/// With ordinary buffering, successful commits and appends have issued their writes to the
/// operating system under either policy. Explicit
/// [page buffering](crate::FileAccessProperties::with_page_buffer_size) can retain staged commit
/// writes. Immediate appends drain every buffering mode at their publication boundaries.
///
/// [`File::sync`](crate::File::sync), clean closure, and dropping the last handle request
/// synchronization under either policy. The whole-file writer and `repack`
/// do not use this editing-session policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SyncPolicy {
    /// Requests durability at each publication barrier and during session closure.
    ///
    /// Append content is synchronized before references. An EOF change is synchronized with
    /// file metadata before a reference to the allocation is published. Physical metadata writes
    /// can tear if the storage device does not write them atomically.
    #[default]
    Always,
    /// Defers durability synchronization until explicit synchronization or session closure.
    ///
    /// Append publication drains pending writes before new references, including with an
    /// explicit page buffer. Successful appends therefore preserve ordering against process
    /// interruption. Power loss can lose or reorder writes retained by the operating system.
    /// Explicit page buffering can retain staged commit writes after the commit returns.
    ///
    /// The editor holds freed allocations from commits and immediate append retirements back from
    /// reuse, persisted free-space manager updates, and file truncation until a durability
    /// synchronization runs, protecting storage referenced by the last durable superblock. During
    /// commits, the editor skips root-header reclamation, flat manager tail recycling, and
    /// end-of-file aggregate release.
    ///
    /// [`File::sync`](crate::File::sync) synchronizes pending writes and releases deferred freed
    /// space into the session's reusable free space. Once deferred freed space reaches 16 MiB
    /// during a commit or immediate append, the editor synchronizes automatically. When deferred
    /// freed space is pending at [`File::close`](crate::File::close) or when dropping the last
    /// handle, teardown first synchronizes pending writes and releases that freed space before
    /// finalizing persisted free-space managers and tail truncation with durability barriers, then
    /// synchronizes before clearing session status flags. Delayed storage errors may be reported
    /// during that synchronization.
    OnClose,
}

/// The policy for recovering persisted free space during writable opening.
///
/// Configure this through
/// [`FileAccessProperties::with_persisted_free_space_policy`](crate::FileAccessProperties::with_persisted_free_space_policy).
/// The default is [`Tolerant`](Self::Tolerant). Read-only opening ignores this policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PersistedFreeSpacePolicy {
    /// Rejects persisted managers whose metadata cannot be read or parsed.
    ///
    /// Parses every defined manager and verifies header and section-list checksums before
    /// recovering reusable sections. Overlapping free sections,
    /// overlapping manager allocations, and extents beyond the logical end of file are rejected.
    Strict,
    /// Continues opening when persisted managers cannot be read or parsed.
    ///
    /// A manager parse failure prevents recovery of reusable sections. Invalid section extents
    /// are skipped.
    #[default]
    Tolerant,
}

/// Returns the rejection message if a file built from `create` cannot be opened read-write with
/// `page_buffer_size` and `sync_policy`.
///
/// [`File::create_with_options`](crate::File::create_with_options) writes a file and opens it
/// read-write. Checking incompatible combinations before writing avoids leaving a new file on
/// disk when opening would fail.
///
/// Checks `create`, `page_buffer_size`, and `sync_policy` against the page-buffer requirements in
/// [`set_page_buffer_size`](WriteEngine::set_page_buffer_size).
#[cfg(any(feature = "fs", test))]
pub(crate) fn create_would_refuse_reopen(
    create: &FileCreateProperties,
    page_buffer_size: usize,
    sync_policy: SyncPolicy,
) -> Option<&'static str> {
    // The page-buffer refusals `set_page_buffer_size` makes at open, restated as
    // the creation pair that would walk into them. They are phrased as something
    // to *add* to the properties in hand rather than as something to recreate the
    // file with, since the file does not exist yet (issues #288 and #308).
    if page_buffer_size != 0 {
        if sync_policy == SyncPolicy::Always {
            return Some(
                "a page buffer does nothing under the default SyncPolicy::Always, whose every \
                 barrier is an fsync that flushes it, so creating one this way would write the \
                 file and then fail to open it; add \
                 with_sync_policy(SyncPolicy::OnClose) to the access properties, or drop the \
                 page buffer",
            );
        }
        if create.file_space_settings().is_some_and(|settings| {
            settings.strategy() == FileSpaceStrategy::Page && !settings.persist()
        }) {
            return Some(
                "a page buffer on a paged file requires persisted free space, so creating one \
                 this way would write the file and then fail to open it; enable \
                 with_persistence(true) on FileSpaceSettings::page(), or drop the page buffer",
            );
        }
        // Under a lower bound below 1.10 the writer writes a version 2 superblock, even with
        // file-space settings. Its status-flags byte is one no library reads back, so the page
        // buffer could not mark the file. Without this check, the pair would write the file and
        // fail the open it promised.
        //
        // Unsatisfiable bounds are left to the builder, which reports which
        // format it can write; this is not the place to restate that.
        if matches!(
            crate::libver::LibVer::resolve_writable(create.libver_bounds()),
            Ok(v) if v < crate::libver::LibVer::V110
        ) {
            return Some(
                "a page buffer marks the file in a version-3 superblock, and these bounds \
                 write the 1.8 format, so creating one this way would write the file and then \
                 fail to open it; raise the lower bound of with_libver_bounds to LibVer::V110, \
                 or drop the page buffer",
            );
        }
        // An unpaged file has no page size of its own and merges within
        // `DEFAULT_GATHER_PAGE`, which is the same figure the format defaults
        // `H5Pset_file_space_page_size` to. This arm decides on its own now that
        // a budget below the session's own gather budget is honored rather than
        // refused (issue #391): a 2 KiB buffer on an unpaged create clears every
        // other check and is caught only here. It is written out rather than
        // folded into the paged arm's `unwrap_or` because the two constants are
        // free to move apart, and because a reader comparing this function
        // against `set_page_buffer_size` should find the same rule in both.
        let page_size = match create.file_space_settings() {
            Some(settings) if settings.strategy() == FileSpaceStrategy::Page => {
                settings.page_size().get()
            }
            _ => DEFAULT_GATHER_PAGE,
        };
        if (page_buffer_size as u64) < page_size {
            return Some(
                "a page buffer smaller than the file's file-space page size would be refused \
                 at open — so creating one this way would write the file and then fail to \
                 open it; raise with_page_buffer_size",
            );
        }
    }
    None
}

/// Selects storage for a persistent extension and its free-space managers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailPlacement {
    /// Uses reusable free space where the tail fits, or appends it at EOA.
    Anywhere,
    /// Reserves the current tail for recycling while publishing a replacement elsewhere.
    Preserve,
    /// Uses the reserved extent if the tail fits, or allocates elsewhere and returns the
    /// extent through ordinary threshold admission.
    Recycle(FreeExtent),
    /// Uses existing free space, or leaves the file unchanged.
    ReuseOnly,
}

/// Holds a physical reservation for [`WriteEngine::place`].
///
/// The caller can build a relocatable allocation for its reserved address before writing it.
#[derive(Clone, Copy, Debug)]
enum Placement {
    /// A reservation from a classic aggregate, including its physical end of allocation.
    Aggregated { addr: u64, len: u64, end: u64 },
    /// The end-of-file, with the page for the requested type already open.
    Appended { addr: u64, len: u64 },
    /// A region an earlier commit freed, already removed from its free list.
    Reused { addr: u64, len: u64 },
}

impl Placement {
    /// The absolute file address the bytes will occupy.
    fn address(self) -> u64 {
        match self {
            Placement::Aggregated { addr, .. }
            | Placement::Reused { addr, .. }
            | Placement::Appended { addr, .. } => addr,
        }
    }

    /// The reserved byte count, which the placed bytes must match exactly.
    fn len(self) -> u64 {
        match self {
            Placement::Aggregated { len, .. }
            | Placement::Reused { len, .. }
            | Placement::Appended { len, .. } => len,
        }
    }
}

/// Orders pending writes and applies the data-sync policy.
///
/// [`SyncPolicy::Always`] calls [`EditImage::sync_data`]. [`SyncPolicy::OnClose`] issues an
/// ordering barrier without forcing data to durable storage.
///
/// # Errors
///
/// Returns [`Error::Format`] if reading or representing a clean gap between pending writes fails,
/// or the image error if writing or synchronizing fails.
fn barrier_data(image: &mut dyn EditImage, sync_policy: SyncPolicy) -> Result<(), Error> {
    match sync_policy {
        SyncPolicy::Always => image.sync_data(),
        SyncPolicy::OnClose => image.ordering_barrier(),
    }
}

/// The default byte budget for gathering writes within one operation.
///
/// An explicit [page buffer](crate::FileAccessProperties::with_page_buffer_size) replaces this
/// budget and can retain staged commit writes across operations. Append publication drains both
/// modes. A smaller budget bounds pending bytes while increasing writes within long batches.
const WRITE_GATHER_BYTES: usize = 1 << 20;

/// Page the write gatherer merges within on a file that is not paged.
///
/// A non-paged file has no page size of its own, and this is the same figure
/// HDF5 defaults `H5Pset_file_space_page_size` to, so the merge quantum matches
/// what the file *would* have used had it been paged.
const DEFAULT_GATHER_PAGE: u64 = FileSpacePageSize::DEFAULT.get();

pub(crate) const DEFERRED_FREE_SYNC_LIMIT: ByteLength = ByteLength::new(16 * 1024 * 1024);

/// State for a file that persists its free space on disk. Carries the file's
/// fixed file-space parameters and the extents of the free-space-manager blocks
/// (and superblock extension) the *current* on-disk file uses, so the next
/// persisting commit can reclaim them when it writes fresh ones.
struct PersistState {
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
    /// Each block the next persisting commit frees: the superblock extension and free-space-manager
    /// blocks. A manager header or section list that does not parse is not among them.
    old_blocks: Vec<FreeExtent>,
}

/// Write-buffering mode configured at the end of [`WriteEngine::open_prepared_storage`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OpeningBuffering {
    /// Configures [`WriteBuffering::Operation`] with the session's gather page size.
    OperationGathered,
    /// Leaves the image unbuffered.
    #[cfg(feature = "fs")]
    Unbuffered,
}

/// An ordered cache that stores a single entry inline before promoting to a [`BTreeMap`].
///
/// Avoids allocating a map when a session caches at most one key. Calling [`clear`](Self::clear)
/// drops any allocated map and resets the cache to [`Self::Empty`].
#[derive(Default)]
enum SessionCache<K, V> {
    #[default]
    Empty,
    Many(BTreeMap<K, V>),
    One(K, V),
}

impl<K: Ord, V> SessionCache<K, V> {
    fn new() -> Self {
        Self::Empty
    }

    fn insert(&mut self, key: K, value: V) {
        match mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(key, value),
            Self::Many(mut map) => {
                map.insert(key, value);
                *self = Self::Many(map);
            }
            Self::One(existing_key, existing_value) => {
                if existing_key == key {
                    *self = Self::One(key, value);
                } else {
                    let mut map = BTreeMap::new();
                    map.insert(existing_key, existing_value);
                    map.insert(key, value);
                    *self = Self::Many(map);
                }
            }
        }
    }

    fn remove(&mut self, key: &K) -> Option<V> {
        match self {
            Self::Empty => None,
            Self::Many(map) => map.remove(key),
            Self::One(existing_key, _) if existing_key == key => {
                let Self::One(_, value) = mem::replace(self, Self::Empty) else {
                    return None;
                };
                Some(value)
            }
            Self::One(_, _) => None,
        }
    }

    fn clear(&mut self) {
        *self = Self::Empty;
    }

    fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    fn get(&self, key: &K) -> Option<&V> {
        match self {
            Self::Empty => None,
            Self::Many(map) => map.get(key),
            Self::One(existing, value) if existing == key => Some(value),
            Self::One(_, _) => None,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Many(map) => map.len(),
            Self::One(_, _) => 1,
        }
    }

    #[cfg(test)]
    fn first_key(&self) -> Option<&K> {
        match self {
            Self::Empty => None,
            Self::Many(map) => map.keys().next(),
            Self::One(key, _) => Some(key),
        }
    }
}

impl<K: Ord, V> Index<&K> for SessionCache<K, V> {
    type Output = V;

    fn index(&self, key: &K) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

/// Decoded opening messages and a separate extension-allocation result.
///
/// Allocation errors are deferred until strict manager recovery has completed. The caller uses
/// these results within the same unchanged source phase.
struct OpeningExtension {
    /// The physical extension address and first File Space Info message, if present.
    info: Option<(u64, FileSpaceInfo)>,
    /// Complete physical chunk ranges, or a deferred editor geometry error.
    ///
    /// Empty when persistence is absent or disabled.
    allocations: Result<Vec<FileRange>, Error>,
    /// The first Shared Message Table message, or its independent decoding error.
    shared_table: Result<Option<SharedMessageTableMessage>, FormatError>,
}

impl OpeningExtension {
    /// Prepares settings and allocation geometry during one extension traversal.
    ///
    /// Materializes allocation ranges only when the decoded settings enable persistence.
    ///
    /// # Errors
    ///
    /// Returns errors from [`WriteEngine::extension_summary`] and the first File Space Info
    /// decoding outcome. Allocation and Shared Message Table errors remain in the result.
    fn read(source: &(impl Source + ?Sized), context: &FileContext) -> Result<Self, FormatError> {
        let mut allocations = self::object_header::ExtensionAllocations::new();
        let summary = WriteEngine::extension_summary(
            source,
            context,
            Some(&mut |chunk| allocations.observe(chunk)),
        )?;
        let ExtensionMessages {
            file_space: info,
            shared_table,
        } = match summary {
            Some(summary) => summary.into_parts(),
            None => ExtensionMessages {
                file_space: Ok(None),
                shared_table: Ok(None),
            },
        };
        let info = info?.map(|(address, info)| (address.get(), info));
        let allocations = if info.as_ref().is_some_and(|(_, info)| info.persist()) {
            allocations.finish()
        } else {
            Ok(Vec::new())
        };
        Ok(Self {
            info,
            allocations,
            shared_table,
        })
    }
}

/// A writable session with pending metadata from its opening source phase.
///
/// The engine remains private while the pending outcome is retained.
/// Opening writes invalidate successful, absent, and failed outcomes before changing the source.
pub(crate) struct OpeningSession {
    session: WriteEngine,
    /// `None` when reader construction requires a fresh extension read.
    #[cfg_attr(
        not(any(feature = "fs", test)),
        expect(
            dead_code,
            reason = "read by `OpeningSession::into_reader_parts` under `fs` and tests"
        )
    )]
    shared_table: Option<Result<Option<SharedMessageTableMessage>, FormatError>>,
}

impl OpeningSession {
    /// Returns the engine and discards the pending opening outcome.
    #[cfg(any(test, doc))]
    pub(crate) fn into_engine(self) -> WriteEngine {
        self.session
    }

    /// Wraps an existing engine for a fresh metadata read during reader construction.
    #[cfg(any(test, doc))]
    pub(crate) fn from_engine(session: WriteEngine) -> Self {
        Self {
            session,
            shared_table: None,
        }
    }

    /// Configures the session and reads the table from any current pending message outcome.
    ///
    /// Invalidates the outcome before configuring a nonzero page buffer, which can write to
    /// the source. The reader reads the extension from the configured session when the metadata
    /// result is `None`.
    ///
    /// # Errors
    ///
    /// Returns errors from [`WriteEngine::set_libver_bounds`] or
    /// [`WriteEngine::set_page_buffer_size`].
    #[cfg(any(feature = "fs", test))]
    pub(crate) fn into_reader_parts(
        mut self,
        bounds: Option<(LibVer, LibVer)>,
        sync: SyncPolicy,
        page_buffer: usize,
    ) -> Result<(WriteEngine, Option<OpeningMetadata>), Error> {
        self.session.set_libver_bounds(bounds)?;
        self.session.set_sync_policy(sync);
        if page_buffer != 0 {
            // Discard the handoff before a source write, including references overlapping its bytes.
            self.shared_table = None;
        }
        self.session.set_page_buffer_size(page_buffer)?;
        let metadata = self.shared_table.map(|message| {
            OpeningMetadata::from_message(self.session.opened_source().physical_view(), message)
        });
        Ok((self.session, metadata))
    }
}

/// Parsed persistent managers and extension allocation ranges for allocator installation.
struct PersistedRecovery {
    managers: PersistedManagerSet,
    extension: Vec<FileRange>,
}

impl PersistedRecovery {
    /// Reads the complete manager set and adopts prepared physical extension ranges.
    ///
    /// Reports manager failures before the deferred extension-allocation result. Uses
    /// [`ProbingSource::finish`](crate::image::ProbingSource::finish) to preserve captured backend
    /// errors when discharging that result.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PersistedFreeSpace`] for a manager read or parse failure. Propagates
    /// the extension error through the source adapter. Returns [`Error::Format`] for invalid
    /// address arithmetic or a source shorter than the logical end of file.
    fn read<S: StorageBackend>(
        source: &crate::image::ProbingSource<'_, S>,
        context: &FileContext,
        info: &FileSpaceInfo,
        extension: Result<Vec<FileRange>, Error>,
    ) -> Result<Self, Error>
    where
        Error: From<S::Error>,
    {
        let addresses = context.address_map();
        let stored_eof = addresses.to_stored(PhysicalAddress::new(
            context.superblock().eof_address().get(),
        ))?;
        let managers = PersistedManagerSet::read(
            &PersistedHandle::from_probing_source(source),
            ImageFormat::new(context.widths(), addresses),
            stored_eof.get(),
            info,
        )?;
        let extension = source.finish(extension)?;
        if context.superblock().eof_address().get() > source.len() {
            return Err(FormatError::TruncatedFile {
                expected_eof: context.superblock().eof_address().get(),
                actual_len: source.len(),
            }
            .into());
        }
        Ok(Self {
            managers,
            extension,
        })
    }
}

impl WriteEngine {
    /// Opens a writable session over `storage` with a bounded metadata cache.
    ///
    /// Wraps `storage` in [`BufferedStorage`] using `cache`, enables operation-gathered writes
    /// and batched appends, and discards pending opening metadata. Does not take an OS file lock,
    /// and identifies the target as a byte source in status-flag errors.
    ///
    /// # Errors
    ///
    /// Returns the storage, metadata, free-space recovery, and configuration errors of
    /// `open_prepared_storage`.
    pub fn open_storage<S>(
        storage: S,
        cache: MetadataCacheConfig,
        policy: PersistedFreeSpacePolicy,
    ) -> Result<Self, Error>
    where
        S: StorageBackend + Send + 'static,
        Error: From<S::Error>,
    {
        let mut opened = Self::open_prepared_storage(
            storage,
            file_lock::OpenTarget::SOURCE,
            policy,
            OpeningBuffering::OperationGathered,
            |storage, len| Ok(Box::new(BufferedStorage::new(storage, len, cache))),
        )?;
        opened.session.batched_appends = true;
        Ok(opened.session)
    }

    /// Writes the consistency flags in the session's superblock and physical image.
    ///
    /// Adopts the flags in the file context after the write and data durability barrier succeed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the flags exceed the version's field width or the proposed
    /// superblock cannot be serialized. Returns the image error if writing or synchronizing fails.
    fn set_consistency_flags(&mut self, flags: SuperblockStatusFlags) -> Result<(), Error> {
        let mut superblock = self.context.superblock().clone();
        superblock.set_consistency_flags(flags)?;
        let publication = self.context.propose(superblock)?.encode()?;
        // A failed clear retains ownership of any mark the session may have written.
        if !flags.is_empty() {
            self.held_status_flags = flags;
        }
        self.write_at(self.context.signature().get(), publication.bytes())?;
        self.barrier_data()?;
        self.context.adopt(publication.into_proposed())?;
        self.held_status_flags = flags;
        Ok(())
    }

    /// Raise the page buffer's crash mark: superblock status-flag bit 0
    /// (`H5F_SUPER_WRITE_ACCESS`), the byte the C library raises for any writer
    /// and this crate otherwise raises only for a SWMR one.
    ///
    /// Why a page buffer is not offered without one is
    /// [`with_page_buffer_size`](crate::FileAccessProperties::with_page_buffer_size)'s
    /// to explain; what matters here is that two properties of *this* function
    /// are load-bearing, and neither is the [`SyncPolicy`]'s to skip:
    ///
    /// - It runs **before** the buffering mode changes, so no buffered write can
    ///   reach the disk ahead of it. Its caller states why nothing can fail in
    ///   between.
    /// - It is **fsynced**, unconditionally — the half no test here can see.
    ///   Reaching the operating system already covers a process that dies, and
    ///   this suite reproduces no power loss, so deleting the `sync_all` fails
    ///   nothing. It is there because power loss is exactly the case where the
    ///   buffer's held writes may be partly on the platter while a mark still in
    ///   the page cache is not. One `fsync` per session buys it.
    ///
    /// On failure, attempts to restore and synchronize the clear flags through the same handle.
    /// If that fails, opening the file can require
    /// [`File::clear_status_flags`](crate::File::clear_status_flags) despite the failed session.
    #[cfg(any(feature = "fs", test))]
    fn raise_crash_mark(&mut self) -> Result<(), Error> {
        let raised = self
            .set_consistency_flags(SuperblockStatusFlags::write_marked())
            .and_then(|()| self.image.sync_all());
        if raised.is_err() {
            self.set_consistency_flags(SuperblockStatusFlags::new())
                .ok();
            self.image.sync_all().ok();
        }
        raised
    }

    /// Take down whatever status flags this session raised, once everything they
    /// stood for is durable — the SWMR pair, or a page buffer's crash mark. A
    /// no-op for a session that raised none, which is every ordinary
    /// [`File::open_rw`](crate::File::open_rw) session.
    ///
    /// The whole byte goes to zero, so this cannot leave the half-set state
    /// [`check_status_flags`](crate::file_lock::check_status_flags) reports as
    /// flags in disagreement; that is why the guard asks whether anything is held
    /// rather than which bits are.
    ///
    /// Called from `File::close` and `FileInner::drop`, **after** their
    /// `force_sync`. The order is the whole point: clearing first and flushing
    /// second would leave a window in which the file's writes are still in memory
    /// and nothing on the disk says so, which is the state the flags exist to
    /// make unreachable. Nothing in this suite can tell the two orders apart —
    /// it takes a crash inside the window — so the argument is the reason, not a
    /// test.
    pub(crate) fn release_status_flags(&mut self) -> Result<(), Error> {
        if self.held_status_flags.is_empty() {
            return Ok(());
        }
        self.set_consistency_flags(SuperblockStatusFlags::new())?;
        self.image.sync_all()
    }

    /// Parses opening metadata from `storage` before constructing the editing image and pending
    /// handoff.
    ///
    /// Under [`PersistedFreeSpacePolicy::Strict`], reads the complete persisted manager set and
    /// extension allocation ranges before calling `build`, reporting backend read failures
    /// through `S::Error`. Calls `build` with `storage` and its physical length, seeds the
    /// session's free-space state, and configures write buffering from `buffering`.
    ///
    /// # Errors
    ///
    /// Returns errors converted from `S::Error` when querying `storage` length or reading opening
    /// metadata under [`PersistedFreeSpacePolicy::Strict`]. Returns [`Error::FileMarkedInUse`] if
    /// writer status flags are set, [`Error::EditUnsupported`] if the superblock is not at the
    /// base address, [`Error::PersistedFreeSpace`] for a strict manager read or parse failure,
    /// [`Error::InvalidSpaceOwnershipExtent`] for an invalid nonpersistent PAGE extent or
    /// ownership check, or [`Error::Format`] for invalid opening metadata or address arithmetic.
    /// Propagates errors returned by `build` and write-buffering configuration.
    fn open_prepared_storage<S>(
        storage: S,
        target: file_lock::OpenTarget<'_>,
        policy: PersistedFreeSpacePolicy,
        buffering: OpeningBuffering,
        build: impl FnOnce(S, u64) -> Result<Box<dyn EditImage + Send>, Error>,
    ) -> Result<OpeningSession, Error>
    where
        S: StorageBackend,
        Error: From<S::Error>,
    {
        let len = storage.len().map_err(Error::from)?;
        let probe = crate::image::ProbingSource::new(&storage, len);
        let located = match policy {
            PersistedFreeSpacePolicy::Strict => {
                probe.finish(superblock::read(&SourceReader::new(&probe)).map_err(Error::Format))
            }
            PersistedFreeSpacePolicy::Tolerant => {
                superblock::read(&SourceReader::new(&probe)).map_err(Error::Format)
            }
        }?;
        file_lock::check_status_flags(&located.superblock, file_lock::OpenIntent::Write, target)?;
        let context = FileContext::new(located)?;
        let superblock = context.superblock();
        let addresses = context.address_map();
        let sb_sig_off = context.signature().get();

        // `H5Fopen` rejects a page size outside 512 bytes to 1 GiB as well (`H5Ofsinfo.c` and
        // `H5Fsuper.c`, HDF5 2.2.0).
        let OpeningExtension {
            info: file_space_info,
            allocations,
            shared_table,
        } = match policy {
            PersistedFreeSpacePolicy::Strict => {
                probe.finish(OpeningExtension::read(&probe, &context).map_err(Error::Format))
            }
            PersistedFreeSpacePolicy::Tolerant => {
                OpeningExtension::read(&probe, &context).map_err(Error::Format)
            }
        }?;
        let (recovered, extension_allocations) = if policy == PersistedFreeSpacePolicy::Strict
            && let Some((_, info)) = file_space_info.as_ref().filter(|(_, info)| info.persist())
        {
            (
                Some(PersistedRecovery::read(
                    &probe,
                    &context,
                    info,
                    allocations,
                )?),
                None,
            )
        } else {
            (None, allocations.ok())
        };
        let fresh_page_boundary = if let Some((_, info)) = &file_space_info
            && info.strategy() == FileSpaceStrategy::Page
            && !info.persist()
        {
            let stored_eoa =
                addresses.to_stored(PhysicalAddress::new(superblock.eof_address().get()))?;
            let superblock_len = write::Superblock::new(superblock)?.encoded_size().to_u64();
            let superblock_end =
                sb_sig_off
                    .checked_add(superblock_len)
                    .ok_or(FormatError::OffsetOverflow {
                        offset: sb_sig_off,
                        length: superblock_len,
                    })?;
            if superblock.eof_address().get() < superblock_end {
                return Err(Error::InvalidSpaceOwnershipExtent {
                    address: sb_sig_off,
                    length: superblock_len,
                    previous_end: sb_sig_off,
                    logical_size: superblock.eof_address().get(),
                });
            }
            if superblock.eof_address().get() > len {
                return Err(FormatError::TruncatedFile {
                    expected_eof: superblock.eof_address().get(),
                    actual_len: len,
                }
                .into());
            }
            Some(Self::fresh_page_boundary(
                addresses,
                stored_eoa,
                len,
                info.settings().page_size(),
            )?)
        } else {
            None
        };

        let initial_eof = context.superblock().eof_address().get();
        let image = build(storage, len)?;

        let mut session = Self {
            image,
            context,
            staged: StagedEdits::default(),
            appender_claims: Vec::new(),
            next_appender_token: 0,
            // A file without a File Space Info message has the library's default strategy.
            space: SessionSpace::from_strategy(
                Some(FileSpaceStrategy::FsmAggr),
                ByteLength::new(DEFAULT_THRESHOLD),
                FileSpacePageSize::DEFAULT,
            ),
            aggregation: None,
            append_allocator: allocation::AppendAllocator::new(),
            proved_free_of_references: false,
            persist: None,
            fresh_page_boundary,
            located: SessionCache::new(),
            chunk_ownership: None,
            vl_overwrite_heaps: BTreeMap::new(),
            superseded_heaps: Vec::new(),
            inplace_undo: Vec::new(),
            swmr_mode: false,
            committed: false,
            resolved: SessionCache::new(),
            batched_appends: false,
            libver_target: None,
            fsm_len: len,
            fsm_dirty: false,
            publication: PublicationState::Ready,
            page_publication_superblocks: None,
            staging_batch: false,
            staged_generation: 0,
            discarded_generations: BTreeSet::new(),
            held_status_flags: SuperblockStatusFlags::new(),
            sync_policy: SyncPolicy::Always,
            durable_eof: initial_eof,
            highest_superblock_eof_since_sync: initial_eof,
        };
        // If the file persists its free space, seed the free list from the
        // on-disk managers and arm persistence for future commits.
        session.load_persisted_free_space(file_space_info, recovered, extension_allocations)?;
        if session.fresh_page_boundary.is_some() {
            session.check_space_ownership()?;
        }
        if buffering == OpeningBuffering::OperationGathered {
            let page_size = session.gather_page_size();
            session
                .image
                .set_write_buffering(WriteBuffering::Operation {
                    page_size,
                    max_bytes: WRITE_GATHER_BYTES,
                })?;
        }
        Ok(OpeningSession {
            session,
            shared_table: Some(shared_table),
        })
    }

    /// The page this session's writes are merged within: the file's own
    /// file-space page size when it is paged, and the format's default otherwise.
    fn gather_page_size(&self) -> u64 {
        self.space
            .page_size()
            .map_or(DEFAULT_GATHER_PAGE, FileSpacePageSize::get)
    }

    /// Configures session buffering with a byte budget of `max_bytes`.
    ///
    /// A zero budget preserves the default operation buffering. Immediate append publication
    /// drains either mode. Staged commits can retain dirty bytes across general ordering barriers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for a budget below the merge page size, a SWMR writer,
    /// nonpersistent PAGE storage, a superblock older than version 3, or [`SyncPolicy::Always`].
    /// Returns the image error if publishing the session's write-access mark or switching write
    /// buffering fails.
    #[cfg(any(feature = "fs", test))]
    pub(crate) fn set_page_buffer_size(&mut self, max_bytes: usize) -> Result<(), Error> {
        if max_bytes == 0 {
            return Ok(());
        }
        // A lock-free session's readers observe the order its writes become
        // visible in. `File::open_swmr_writer` refuses this property before it
        // raises the on-disk flag, which is the refusal a caller sees; this one is
        // here because the guarantee belongs to the engine that would break it,
        // and a SWMR session can otherwise clear every check below — an unpaged
        // version-3 file with an ample budget is exactly what SWMR writing wants.
        if self.swmr_mode {
            return Err(Error::EditUnsupported(
                "a SWMR writer cannot buffer its writes: its readers observe the order they \
                 become visible in",
            ));
        }
        // One page is the whole of the size rule, and a buffer that cannot hold
        // one drains on every page it touches.
        //
        // A budget below `WRITE_GATHER_BYTES` was refused alongside it until
        // issue #391, on the grounds that a page buffer *replaces* the byte
        // budget the session was already gathering under rather than adding to
        // it, so a smaller one is also the point at which one long run is flushed
        // and restarted. That cost is real — nothing here bypasses the gatherer
        // the way `H5PB_write` bypasses the C page buffer for I/O of a page or
        // more (issue #357) — but it is not this crate's trade to make. The
        // budget it replaces is a per-operation peak released at every barrier,
        // while this one is held across operations, so a smaller number lowers
        // both the peak and the residency, and a writer inside a tight memory cap
        // is entitled to spend the writes for that.
        let page_size = self.gather_page_size();
        if (max_bytes as u64) < page_size {
            return Err(Error::EditUnsupported(
                "a page buffer must be at least the file's file-space page size",
            ));
        }
        // A page buffer holds dirty pages across ordering barriers, and under
        // `Always` every barrier is an `fsync` that flushes it — so it would hold
        // nothing, and the caller would have paid the mark below for nothing in
        // return. It lives here with its three siblings rather than at the fapl,
        // because a refusal kept apart from the others is one
        // `create_would_refuse_reopen` forgets to restate, which is how this one
        // came to write the file before refusing it.
        if self.sync_policy == SyncPolicy::Always {
            return Err(Error::EditUnsupported(
                "a page buffer does nothing under SyncPolicy::Always, whose every barrier is \
                 an fsync that flushes it; pair with_page_buffer_size with \
                 with_sync_policy(SyncPolicy::OnClose), or drop it",
            ));
        }
        // Non-persistent PAGE commits require ordered publication without page buffering.
        //
        // Scoped to a paged file: an *unpaged* one commits and appends whether it
        // persists its free space or not, so there is nothing here to refuse. The
        // base address the mark's superblock rewrite needs is not this check's to
        // settle — `set_consistency_flags` converts the root address itself, and
        // is tested for a userblock file directly rather than through a caller.
        if self.space.is_paged() && self.persist.is_none() {
            return Err(Error::EditUnsupported(
                "a page buffer on a paged file needs its free space persisted: staged commits \
                 without persisted free space require ordered publication without page \
                 buffering; recreate the file with \
                 with_file_space_settings(FileSpaceSettings::page()\
                 .with_persistence(true)), or drop the \
                 page buffer",
            ));
        }
        // The crash mark below is the whole reason this property is offered at
        // all, and only a version-3 superblock carries one that anybody reads:
        // `check_status_flags` is gated there, matching where the C library gates
        // it. A version-2 paged file is reachable — `LibVer::V18` writes a
        // version-2 superblock and nothing about paged file space rules it out —
        // so this is a refusal rather than an assertion (issue #308).
        if self.context.superblock().version() != SuperblockVersion::Three {
            return Err(Error::EditUnsupported(
                "a page buffer marks the file for the life of the session, so that a session \
                 that crashes leaves one every reader refuses rather than one that reads \
                 clean; only a version-3 superblock carries a status-flags byte any library \
                 reads back, and this file's is older. Write or repack it with a lower \
                 library-version bound of LibVer::V110, or drop the page buffer",
            ));
        }
        // Before the mode change, and durable: from here on a write may sit in
        // memory across a barrier, and the file has to say so on the disk first.
        //
        // Nothing can fail between the two and leave the file marked with no
        // session behind it. `raise_crash_mark` ends in a `sync_all`, which
        // flushes, so the gatherer is empty when `set_write_buffering` flushes it
        // again — the one fallible step it takes.
        self.raise_crash_mark()?;
        self.image.set_write_buffering(WriteBuffering::Session {
            page_size,
            max_bytes,
        })
    }

    /// Configures reusable space and records allocations for persistent-manager rewrites.
    ///
    /// Installs checked recovery when supplied. Otherwise, reads every defined manager tolerantly.
    /// Excludes the entire manager set from reusable space if any manager read fails. After
    /// successful reads, omits invalid, overlapping, or out-of-bounds extents. Uses prepared
    /// extension ranges when available and omits unsupported extension allocations.
    /// A nonpersistent PAGE session starts with empty free lists. Files without File Space Info
    /// use the default `FSM_AGGR` strategy with separate metadata and raw aggregates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if checked recovery cannot be
    /// represented as allocator extents or canonical free lists.
    fn load_persisted_free_space(
        &mut self,
        file_space_info: Option<(u64, FileSpaceInfo)>,
        recovered: Option<PersistedRecovery>,
        extension_allocations: Option<Vec<FileRange>>,
    ) -> Result<(), Error> {
        let Some((_, info)) = file_space_info else {
            if let Ok(eoa) = self.end_of_allocation() {
                self.aggregation = Some(AggregateSpace::new(eoa));
            }
            return Ok(());
        };
        let page_size = info.settings().page_size();
        let threshold = ByteLength::new(info.threshold());
        let mut space = SessionSpace::from_strategy(Some(info.strategy()), threshold, page_size);
        if (info.strategy() == FileSpaceStrategy::Aggr
            || info.strategy() == FileSpaceStrategy::FsmAggr)
            && let Ok(eoa) = self.end_of_allocation()
        {
            self.aggregation = Some(AggregateSpace::new(eoa));
        }
        let paged = space.is_paged();
        if !info.persist() || !space.is_enabled() {
            self.space = space;
            return Ok(());
        }
        if let Some(recovered) = recovered {
            return self.install_persisted_free_space(info, recovered);
        }
        let widths = self.context.widths();
        let Ok(eoa) = self.end_of_allocation() else {
            self.space = space;
            return Ok(());
        };
        let managers: Vec<(
            Option<ManagerKind>,
            RelativeAddress,
            Result<PersistedSections, FormatError>,
        )> = info
            .manager_addrs()
            .iter()
            .enumerate()
            .filter_map(|(slot, &m)| match m {
                DecodedRelativeAddress::Defined(addr) => Some((slot, addr)),
                DecodedRelativeAddress::Undefined => None,
            })
            .map(|(slot, addr)| {
                let read = free_space_manager::read_persisted_sections(
                    self.opened_source().physical_view(),
                    &[DecodedRelativeAddress::Defined(addr)],
                );
                (
                    free_space_manager::manager_kind(info.strategy(), slot),
                    addr,
                    read,
                )
            })
            .collect();

        // Translate storage manager identity before the sections enter free-space policy. A parse
        // failure seeds nothing, so reusable state never describes only part of the persisted
        // manager set. Invalid, overlapping, or out-of-bounds section extents are skipped before
        // they enter the runtime strategy.
        if paged {
            if managers.iter().all(|(_, _, read)| read.is_ok()) {
                let mut tagged: Vec<(Option<ManagerKind>, FreeExtent)> = Vec::new();
                for (kind, _, read) in &managers {
                    let Ok((sections, _)) = read else {
                        continue;
                    };
                    for &section in sections {
                        let Some(extent) =
                            FreeExtent::new(section.addr, ByteLength::new(section.size))
                        else {
                            continue;
                        };
                        tagged.push((*kind, extent));
                    }
                }
                tagged.sort_unstable_by_key(|&(_, extent)| extent.start());
                let mut prev_end = RelativeAddress::ZERO;
                let admitted = tagged.into_iter().filter(|&(_, extent)| {
                    if extent.end() > eoa || extent.start() < prev_end {
                        return false;
                    }
                    prev_end = extent.end();
                    true
                });
                space = Self::recovered_space(info.strategy(), threshold, page_size, admitted)?;
            }
        } else if let Ok(mut sections) = managers.iter().try_fold(
            Vec::new(),
            |mut all, (_, _, read)| -> Result<_, &FormatError> {
                all.extend_from_slice(&read.as_ref()?.0);
                Ok(all)
            },
        ) {
            sections.sort_unstable_by_key(|section| section.addr);
            let mut prev_end = RelativeAddress::ZERO;
            let admitted = sections.into_iter().filter_map(|section| {
                let extent = FreeExtent::new(section.addr, ByteLength::new(section.size))?;
                if extent.end() > eoa || extent.start() < prev_end {
                    return None;
                }
                prev_end = extent.end();
                Some((Some(ManagerKind::Flat), extent))
            });
            space = Self::recovered_space(info.strategy(), threshold, page_size, admitted)?;
        }

        let mut old_blocks = Vec::new();
        if let Some(spans) = extension_allocations {
            old_blocks.extend(
                spans
                    .into_iter()
                    .filter_map(|range| self.stored_extent(range)),
            );
        }
        for (_, manager, read) in &managers {
            match read {
                Ok((_, blocks)) => {
                    old_blocks.extend(blocks.iter().filter_map(|range| self.stored_extent(*range)))
                }
                Err(_) => old_blocks.extend(self.manager_header_block(widths, *manager)),
            }
        }

        self.space = space;
        self.persist = Some(PersistState {
            strategy: info.strategy(),
            threshold,
            page_size,
            old_blocks,
        });
        Ok(())
    }

    /// Installs eligible sections and reclamation ranges from completed recovery.
    ///
    /// Retains metadata allocations even for manager roles the allocator does not admit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if checked recovery cannot be
    /// represented as allocator extents or canonical free lists.
    fn install_persisted_free_space(
        &mut self,
        info: FileSpaceInfo,
        recovered: PersistedRecovery,
    ) -> Result<(), Error> {
        let PersistedRecovery {
            managers,
            extension,
        } = recovered;
        let (report, allocations) = managers.into_parts();
        let old_blocks = extension
            .into_iter()
            .chain(allocations)
            .map(|range| {
                self.stored_extent(range).ok_or_else(|| {
                    FormatError::Internal(
                        "a checked metadata allocation has no stored extent".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut tagged = report
            .managers()
            .iter()
            .flat_map(|manager| {
                manager.free_sections().sections().iter().map(|section| {
                    FreeExtent::new(section.address(), ByteLength::new(section.length().get()))
                        .map(|extent| {
                            (
                                free_space_manager::manager_kind(info.strategy(), manager.slot()),
                                extent,
                            )
                        })
                        .ok_or_else(|| {
                            FormatError::Internal(
                                "a checked free section has no allocator extent".into(),
                            )
                        })
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        tagged.sort_unstable_by_key(|(_, extent)| extent.start());
        let page_size = info.settings().page_size();
        let threshold = ByteLength::new(info.threshold());
        let space = Self::recovered_space(info.strategy(), threshold, page_size, tagged)?;
        self.space = space;
        self.persist = Some(PersistState {
            strategy: info.strategy(),
            threshold,
            page_size,
            old_blocks,
        });
        Ok(())
    }

    /// Constructs session space from address-sorted sections admitted by recovery.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if admitted sections are unsorted
    /// or overlap.
    fn recovered_space(
        strategy: FileSpaceStrategy,
        threshold: ByteLength,
        page_size: FileSpacePageSize,
        sections: impl IntoIterator<Item = (Option<ManagerKind>, FreeExtent)>,
    ) -> Result<SessionSpace, Error> {
        SessionSpace::from_persisted(Some(strategy), threshold, page_size, sections).map_err(
            |error| {
                FormatError::Internal(format!(
                    "admitted free sections cannot form a free list: {error}"
                ))
                .into()
            },
        )
    }

    /// Returns the extent of the free-space manager header at the stored address `addr`, in stored
    /// addresses, or `None` if the read fails or the header does not parse.
    fn manager_header_block(
        &self,
        widths: FormatWidths,
        addr: RelativeAddress,
    ) -> Option<FreeExtent> {
        let len = hdf5_pure_format::__private::free_space_manager_header_len(widths);
        let at = self.context.address_map().to_physical(addr).ok()?;
        let fshd = self
            .image()
            .read_metadata_at(at.get(), len.to_usize().ok()?)
            .ok()?;
        FreeSpaceManagerHeader::parse(widths, &fshd)
            .ok()
            .and_then(|_| FreeExtent::new(addr, ByteLength::new(len)))
    }

    /// Converts a nonempty physical range to a stored-coordinate allocator extent.
    ///
    /// Returns `None` if the range is empty or begins below the effective address base.
    fn stored_extent(&self, range: FileRange) -> Option<FreeExtent> {
        FreeExtent::new(
            self.context.address_map().to_stored(range.start()).ok()?,
            ByteLength::new(range.length()),
        )
    }

    /// Returns the first stored page boundary at or beyond both extents.
    ///
    /// Physical positions are converted relative to the effective base before alignment.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if `physical_len` is below the effective base.
    /// Returns [`FormatError::OffsetOverflow`] if alignment or physical resolution exceeds
    /// [`u64::MAX`].
    fn fresh_page_boundary(
        addresses: AddressMap,
        eoa: RelativeAddress,
        physical_len: u64,
        page_size: FileSpacePageSize,
    ) -> Result<RelativeAddress, FormatError> {
        let start = addresses
            .to_stored(PhysicalAddress::new(physical_len))?
            .get()
            .max(eoa.get());
        let boundary =
            start
                .checked_next_multiple_of(page_size.get())
                .ok_or(FormatError::OffsetOverflow {
                    offset: start,
                    length: page_size.get(),
                })?;
        let boundary = RelativeAddress::new(boundary);
        addresses.to_physical(boundary)?;
        Ok(boundary)
    }

    /// Returns the end of the image as a stored address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if the image ends below the base address.
    fn end_of_allocation(&self) -> Result<RelativeAddress, FormatError> {
        self.context
            .address_map()
            .to_stored(PhysicalAddress::new(self.image.len()))
    }

    /// Reads the File Space Info message from the superblock extension.
    ///
    /// Returns the extension's physical position and the message, or `None` if either is absent.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the extension's absolute address exceeds `u64`,
    /// and the parser's error if the extension's object header or the message does not parse.
    fn extension_fsinfo(
        source: &(impl Source + ?Sized),
        context: &FileContext,
    ) -> Result<Option<(u64, FileSpaceInfo)>, FormatError> {
        Ok(Self::extension_summary(source, context, None)?
            .map(ExtensionSummary::into_file_space_info)
            .transpose()?
            .flatten()
            .map(|(address, info)| (address.get(), info)))
    }

    /// Resolves the extension address and reads its selected facts under a source borrow.
    ///
    /// Returns `None` when the superblock has no defined extension address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address resolution overflows, and header or
    /// source-read errors from [`ExtensionSummary::read`].
    fn extension_summary<'a, S: Source + ?Sized>(
        source: &'a S,
        context: &FileContext,
        observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<Option<ExtensionSummary<SourceReader<'a, S>>>, FormatError> {
        let superblock = context.superblock();
        let widths = context.widths();
        let base = context.address_map();
        if matches!(
            superblock.version(),
            SuperblockVersion::Zero | SuperblockVersion::One
        ) {
            return Ok(None); // no superblock extension exists before v2
        }
        let Some(ext_rel) = superblock.superblock_extension_address() else {
            return Ok(None);
        };
        if ext_rel.is_undefined(widths.offsets) {
            return Ok(None);
        }
        // The header is read at the extension's absolute file offset, which is the stored
        // address on a file without a userblock. The caller reads the strategy of a file with a
        // userblock as well, so the address is resolved here for both.
        let ext_addr = base.to_physical(ext_rel)?.get();
        ExtensionSummary::read(
            PhysicalView::with_format(SourceReader::new(source), ImageFormat::new(widths, base)),
            AccessMode::ReadWrite,
            PhysicalAddress::new(ext_addr),
            observer,
        )
        .map(Some)
    }

    /// Reserves exclusive appender access and returns its release token.
    ///
    /// `path` is [`None`] for a handle reached by object reference.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if another appender or staged edit conflicts with the
    /// claim. Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome is
    /// uncertain, or [`FormatError::Internal`] if an allocation batch remains provisional.
    pub(crate) fn claim_for_appender(
        &mut self,
        path: Option<&ObjectPathBuf>,
    ) -> Result<u64, Error> {
        self.check_append_publication()?;
        if self
            .appender_claims
            .iter()
            .any(|claim| claim.conflicts_with(path))
        {
            return Err(Error::EditUnsupported(
                "this dataset already has a live buffered appender; two of them would interleave \
                 their buffers a chunk at a time",
            ));
        }
        let blocked = match path {
            Some(p) => self.append_conflicts_with_pending(p),
            None => self.has_staged_edits() || self.committed,
        };
        if blocked {
            return Err(Error::EditUnsupported(
                "this session holds staged edits that would stop a buffered appender from \
                 flushing; commit or discard them before opening one",
            ));
        }
        let token = self.next_appender_token;
        self.next_appender_token += 1;
        self.appender_claims.push(AppenderClaim {
            token,
            path: path.cloned(),
        });
        Ok(token)
    }

    /// Drop a claim. Called from the appender's `Drop`, after its final flush.
    pub(crate) fn release_appender_claim(&mut self, token: u64) {
        self.appender_claims.retain(|c| c.token != token);
    }

    /// Refuse a staged edit at `path` that a live appender could not survive.
    ///
    /// An appender holds elements a caller has already been told were accepted,
    /// and only its own flush can write them; that flush goes through the
    /// immediate append path, which refuses a dataset with a staged edit on it or
    /// an ancestor. Left unchecked, staging such an edit turns accepted data into
    /// data lost silently in `Drop`. Refusing here moves the failure to the call
    /// that creates the conflict, where there is someone to report it to.
    fn refuse_if_claimed(&self, path: &ObjectPathBuf) -> Result<(), Error> {
        let conflicts = self.appender_claims.iter().any(|c| match &c.path {
            Some(p) => p.overlaps(path),
            None => true,
        });
        if conflicts {
            return Err(Error::EditUnsupported(
                "this dataset has a live buffered appender holding elements only its own flush \
                 can write, and this edit would stop that flush; finish or discard the appender \
                 first",
            ));
        }
        Ok(())
    }

    /// Whether this session is the SWMR writer, whose append rules are a strict
    /// subset of the ordinary ones (see `append_inplace_gathered`).
    pub(crate) fn is_swmr(&self) -> bool {
        self.swmr_mode
    }

    /// Returns a random-access [`Source`] view of this session's file image.
    ///
    /// Every read the edit engine performs goes through this view, keeping parsers independent of
    /// the concrete [`EditImage`] implementation.
    pub(crate) fn image(&self) -> &dyn Source {
        self.image.as_ref()
    }

    /// Borrows the session's original image with its format and address map.
    pub(crate) fn opened_source(&self) -> OpenedSource<'_> {
        OpenedSource::from_source(
            self.image(),
            ImageFormat::new(self.widths(), self.address_map()),
        )
    }

    /// Reads issued bytes for the complete image length, leaving pending writes buffered.
    ///
    /// # Errors
    ///
    /// Returns the read or conversion error if the image cannot be read through the disk handle.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn page_publication_snapshot(&self) -> Result<Vec<u8>, Error> {
        let mut bytes = vec![0; self.image.len().to_usize()?];
        self.image.read_disk_at(0, &mut bytes)?;
        Ok(bytes)
    }

    /// Returns this session's committed superblock with addresses in their encoded coordinates.
    ///
    /// A relocating commit updates the stored root address. A clone taken before that commit
    /// holds the previous root address.
    pub(crate) fn superblock(&self) -> &Superblock {
        self.context.superblock()
    }

    /// Parses the File Space Info message at the current published extension address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the extension's absolute address exceeds `u64`,
    /// and the parser's error if the extension's object header or the message does not parse.
    pub(crate) fn parse_file_space_info(&self) -> Result<Option<FileSpaceInfo>, FormatError> {
        Ok(Self::extension_fsinfo(self.image(), &self.context)?.map(|(_, info)| info))
    }

    /// Returns the address and length widths validated when this session opened the file.
    pub(crate) const fn widths(&self) -> FormatWidths {
        self.context.widths()
    }

    /// Returns the mapping between stored addresses and physical positions in this session.
    pub(crate) const fn address_map(&self) -> AddressMap {
        self.context.address_map()
    }

    /// Reads the shared-message master table if the superblock extension is readable.
    ///
    /// Returns `None` if the extension is absent, cannot be addressed or parsed, or has no
    /// Shared Message Table message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the table message is malformed or the declared table cannot
    /// be read.
    fn shared_message_table(
        &self,
    ) -> Result<Option<hdf5_pure_format::__private::SohmTable>, Error> {
        let widths = self.context.widths();
        let rel = match self.context.superblock().superblock_extension_address() {
            Some(rel) if !rel.is_undefined(widths.offsets) => rel,
            _ => return Ok(None),
        };
        let base = self.context.address_map();
        // Best-effort down to here, and strict past it. A superblock extension
        // this engine cannot parse is one nothing in this crate reads a shared
        // message through either, so it is treated as a file that shares none;
        // once the extension is readable and *says* the file shares messages,
        // failing to read the table is an error, because the screen below is
        // then the difference between a refusal and a corrupted index.
        let Ok(abs) = base.to_physical(rel).map(PhysicalAddress::get) else {
            return Ok(None);
        };
        let opened = self.opened_source();
        let Ok(summary) = SharedTableSummary::read(
            opened.physical_view(),
            AccessMode::ReadWrite,
            PhysicalAddress::new(abs),
        ) else {
            return Ok(None);
        };
        let Some(message) = summary.into_message()? else {
            return Ok(None);
        };
        Ok(Some(
            hdf5_pure_metadata::__private::sohm::read_table_from_source(
                &opened.physical_view().stored(),
                &message,
                widths.offsets,
            )?,
        ))
    }

    /// Rejects a commit that invalidates a shared-message record's object-header address.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a record refers to an invalidated header. Returns
    /// errors from [`Self::shared_message_table`] or
    /// [`read_index_records_from_source`](hdf5_pure_metadata::__private::sohm::read_index_records_from_source) if the
    /// table or index cannot be read.
    fn screen_shared_message_index(&self, invalidated: &InvalidatedAddresses) -> Result<(), Error> {
        if invalidated.is_empty() {
            return Ok(());
        }
        let Some(table) = self.shared_message_table()? else {
            return Ok(());
        };
        let opened = self.opened_source();
        let stored = opened.physical_view().stored();
        for index in &table.indexes {
            let records = hdf5_pure_metadata::__private::sohm::read_index_records_from_source(
                &stored,
                index,
                self.context.widths(),
            )?;
            screen_shared_message_records(&records, invalidated)?;
        }
        Ok(())
    }

    /// The format whose layout message version this session writes for the contiguous datasets
    /// it adds. It is the profile of the lower bound when the session has bounds, and the format
    /// of the superblock the session opened otherwise. A commit preserves the superblock version
    /// it found under either.
    ///
    /// Without bounds, and under a `low` of [`LibVer::V18`] or older, a contiguous dataset added
    /// to a 1.8 file has layout message version 3, which a 1.8 library reads. Version 4 has an
    /// identical body.
    ///
    /// It does not gate chunked storage. A chunked dataset needs the version 4 layout and a 1.10
    /// chunk index whatever the superblock says, since the only chunk indices this crate writes
    /// arrived in 1.10. Adding one to an older file makes that file need 1.10, unless a caller who needs
    /// the file to stay loadable by an old reader sets an upper bound below 1.10 through
    /// [`FileAccessProperties::with_libver_bounds`]. That sets
    /// [`libver_target`](Self::libver_target) and turns the addition into a rejection at commit.
    /// `crates/crosscheck/tests/main/edit.rs` covers the case of the unbounded session.
    ///
    /// [`FileAccessProperties::with_libver_bounds`]: crate::FileAccessProperties::with_libver_bounds
    pub(crate) fn libver(&self) -> LibVer {
        self.libver_target.map_or_else(
            || LibVer::from_superblock_version(self.context.superblock().version()),
            WritableTarget::profile,
        )
    }

    /// Constrain what this session may add, from the fapl's library-version
    /// bounds. See [`libver_target`](Self::libver_target).
    ///
    /// Resolved through [`LibVer::resolve_writable`], the same rule the
    /// whole-file writer applies, so bounds admitting no format this crate
    /// writes are refused here as they are there rather than silently ignored on
    /// the editing path.
    #[cfg(any(feature = "fs", test))]
    pub(crate) fn set_libver_bounds(
        &mut self,
        bounds: Option<(LibVer, LibVer)>,
    ) -> Result<(), Error> {
        let target = WritableTarget::parse(bounds)?;
        self.libver_target = bounds.map(|_| target);
        Ok(())
    }

    /// Rejects staged content that exceeds the session's upper library-version bound.
    ///
    /// Checks recursive datatypes against the upper bound and rejects chunked layouts if the
    /// upper bound is below HDF5 1.10.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if the upper bound is below
    /// [`LibVer::V200`] and a dataset or attribute datatype contains native complex content, or if
    /// a chunked or resizable dataset has an upper bound below [`LibVer::V110`].
    fn check_libver_admits<'a>(
        &self,
        datasets: impl IntoIterator<Item = &'a FlatDataset>,
    ) -> Result<(), Error> {
        let Some(target) = self.libver_target else {
            return Ok(());
        };
        for dataset in datasets {
            target.require_datatypes(
                core::iter::once(&dataset.dt)
                    .chain(dataset.attrs.iter().map(|attr| &attr.datatype)),
            )?;
            if dataset.chunk_options.is_chunked() || dataset.maxshape.is_some() {
                target.require_chunked_storage()?;
            }
        }
        Ok(())
    }

    /// Returns the logical size and reusable bytes from cached session counters.
    ///
    /// Includes unused classic aggregate reservations. Computes the total without enumerating
    /// free sections.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the byte sum exceeds [`u64::MAX`].
    pub(crate) fn reusable_space_stats(&self) -> Result<ReusableSpaceStats, FormatError> {
        FreeSpaceSnapshot::new(self).stats()
    }

    /// Returns sorted reusable sections at absolute physical offsets.
    ///
    /// Includes allocator-held reservations, committed changes, and immediate appends. Staged
    /// edits affect the report after [`commit`](Self::commit). On paged files, combines reusable
    /// metadata and raw-data lists while retaining boundaries between page types. Dead and
    /// unclassified space is excluded.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if resolving a stored address, computing a section
    /// end, or summing section lengths overflows. Returns [`FormatError::InvalidFreeSpaceManager`]
    /// if a section length is zero, or [`Error::OverlappingFreeSections`] if sections overlap.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::File;
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("session-space.h5");
    /// # FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let stats = file.reusable_space_stats()?;
    /// let sections = file.reusable_free_sections()?;
    /// println!(
    ///     "{} bytes on disk, {} reusable in {} free region(s)",
    ///     stats.logical_size(),
    ///     stats.reusable_free_bytes(),
    ///     sections.section_count(),
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[expect(
        rustdoc::private_doc_tests,
        reason = "rustdoc's test mode collects a private item, so this example is compiled and run by `cargo test --doc`"
    )]
    pub(crate) fn reusable_free_sections(&self) -> Result<FreeSections<PhysicalAddress>, Error> {
        FreeSections::new(
            self.reusable_ranges()
                .map(|range| {
                    let range = range?;
                    FreeSection::new(range.start(), range.length())
                })
                .collect::<Result<Vec<_>, FormatError>>()?,
        )
        .map_err(Error::from)
    }

    /// Returns physical reusable ranges, including allocator-held reservations.
    ///
    /// Reports aggregate spare when reusable allocation is disabled. With reusable allocation
    /// enabled, combines the free lists with aggregate spare, preserving
    /// page-type boundaries.
    /// Resolves stored ranges against the opened image's effective base.
    fn reusable_ranges(&self) -> impl Iterator<Item = Result<FileRange, FormatError>> + '_ {
        FreeSpaceSnapshot::new(self).ranges()
    }

    /// Returns whether the strategy permits immediate reuse outside SWMR writing.
    ///
    /// In persistent sessions, the editor publishes complete ownership before linking references.
    /// Without persistence, the editor reuses storage retired by earlier publications. The PAGE
    /// allocator preserves page classes through [`SessionSpace`]. The SWMR writer allocates
    /// append-only because concurrent readers can retain references to earlier storage.
    fn immediate_reuse_allowed(&self) -> bool {
        !self.swmr_mode && self.space.is_enabled()
    }

    /// Adopt the fapl's `fsync` cadence. Called once, on the funnel every
    /// read-write open passes through, before the session is handed out.
    #[cfg(any(feature = "fs", test))]
    pub(crate) fn set_sync_policy(&mut self, policy: SyncPolicy) {
        self.sync_policy = policy;
    }

    /// The cadence this session adopted. Nothing in the crate branches on this —
    /// [`barrier`](Self::barrier) does that — but the fapl reaching the engine is
    /// otherwise invisible from outside, and an entry point that forgot to pass
    /// it on would look exactly like one that did.
    #[cfg(test)]
    pub(crate) fn sync_policy(&self) -> SyncPolicy {
        self.sync_policy
    }

    /// Sets write buffering for a test session.
    ///
    /// Crash-prefix tests compare gathered and immediate output for the same workload.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EditImage::set_write_buffering`].
    #[cfg(test)]
    pub(crate) fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error> {
        self.image.set_write_buffering(mode)
    }

    /// The durability barrier a write path calls for, data and metadata both —
    /// issued unless this session's [`SyncPolicy`] leaves the `fsync` cadence to
    /// the application.
    ///
    /// Every such point routes through here rather than touching the image, so
    /// the policy is honored by construction at sites yet to be written.
    ///
    /// A barrier is an **ordering** point first and a durability point second,
    /// and only the second half is the policy's to skip. The writes gathered
    /// before it are issued here whatever the policy says, because the image
    /// issues gathered writes in address order: leave them gathered across a
    /// barrier and a commit's superblock — address 0 — goes to the disk *before*
    /// the content it names, which is the one order the whole tail is built to
    /// avoid. A write that then fails, or a process that dies mid-flush, would
    /// leave a superblock naming bytes that are not in the file, where before it
    /// left the previous file intact (issue #288).
    ///
    /// [`WriteBuffering::Session`] — an explicit page buffer — is the deliberate
    /// exception, and [`ordering_barrier`](EditImage::ordering_barrier)
    /// is what encodes that: it does nothing under that mode, which is precisely
    /// the guarantee such a caller is trading away. What that caller gets back is
    /// a file that *says* so — see [`raise_crash_mark`](Self::raise_crash_mark).
    ///
    /// The teardown barrier is deliberately *not* one of these points:
    /// [`File::close`](crate::File::close) and `FileInner::drop` write after the
    /// last barrier a caller could have asked for, so they take
    /// [`force_sync`](Self::force_sync) instead.
    fn barrier(&mut self) -> Result<(), Error> {
        // Exhaustive on purpose, here and at the two sites below: `SyncPolicy` is
        // sealed to the outside but not to this crate, so a policy added later
        // fails to compile at every durability point until someone decides what
        // it means there.
        match self.sync_policy {
            // `sync_all` issues the gathered writes on its way to the disk.
            SyncPolicy::Always => self.image.sync_all(),
            SyncPolicy::OnClose => self.image.ordering_barrier(),
        }
    }

    /// The data-only counterpart to [`barrier`](Self::barrier), for a write that
    /// does not move end-of-file and so needs no metadata flush. It orders the
    /// gathered writes for the same reason.
    fn barrier_data(&mut self) -> Result<(), Error> {
        barrier_data(self.image.as_mut(), self.sync_policy)
    }

    fn note_superblock_eof(&mut self, eof: u64) {
        self.highest_superblock_eof_since_sync = self.highest_superblock_eof_since_sync.max(eof);
    }

    fn record_durable_eof(&mut self) {
        let eof = self.context.superblock().eof_address().get();
        self.durable_eof = eof;
        self.highest_superblock_eof_since_sync = eof;
    }

    fn drain_deferred_frees(&mut self) -> Result<(), Error> {
        if !self.space.has_deferred_frees() {
            return Ok(());
        }
        let eoa = self.end_of_allocation()?;
        if self.space.drain_deferred(eoa) && self.persist.is_some() {
            self.fsm_dirty = true;
        }
        Ok(())
    }

    fn maybe_sync_deferred_frees(&mut self) -> Result<(), Error> {
        if self.sync_policy == SyncPolicy::OnClose
            && self.space.deferred_bytes() >= DEFERRED_FREE_SYNC_LIMIT
        {
            self.force_sync()?;
        }
        Ok(())
    }

    /// Pad a paged file to a page boundary if its tail page is partially filled,
    /// recording the padding as free space of the tail page's type. A no-op on a
    /// non-paged file or an already-aligned one.
    fn pad_to_page(&mut self) -> Result<(), Error> {
        let eoa = self.end_of_allocation()?;
        if let Some(transition @ PageTransition::Pad { extent, .. }) =
            self.space.page_padding(eoa)?
        {
            self.pad_page_extent(extent)?;
            self.space.record_page_padding(transition);
        }
        Ok(())
    }

    /// Writes one block of a persisting commit's tail, paged or flat, at the stored address `addr`
    /// its layout gave it.
    ///
    /// `region` is the tail's span of stored addresses, at the end of the file when the tail is
    /// appended and in space an earlier commit left when the tail reuses it. An appended block's
    /// `addr` resolves to the current end-of-file.
    ///
    /// Checks the block against its reserved span before writing. A reused reservation may
    /// adjoin live storage, so a block outside the span could corrupt a neighboring object.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SerializationError`] if the block extends outside `region`,
    /// [`FormatError::OffsetOverflow`] if stored or physical allocation geometry exceeds
    /// [`u64::MAX`], and the write's error if the write fails.
    fn write_tail_block(
        &mut self,
        region: FreeExtent,
        addr: RelativeAddress,
        bytes: &[u8],
    ) -> Result<(), Error> {
        let size = region
            .len()
            .nonzero()
            .ok_or_else(|| FormatError::Internal("a tail reservation is empty".into()))?;
        let request = BlockRequest::new(
            ReservationRequest::new(size, AllocationClass::Metadata),
            ByteLength::new(bytes.len().to_u64()),
            EncodingDependency::Allocation,
        )?;
        let block = PlannedBlock::within(self.context.address_map(), region, addr, request)?;
        self.write_planned_block(&block, bytes)
    }

    /// Writes a block after checking its complete allocation against the session's address width.
    ///
    /// # Errors
    ///
    /// Returns range errors from [`FileContext::require_range`], encoding-length errors from
    /// [`PlannedBlock::region`], or image-write errors.
    fn write_planned_block(&mut self, block: &PlannedBlock, bytes: &[u8]) -> Result<(), Error> {
        self.context.require_range(block.allocation())?;
        let region = block.region(bytes)?;
        let at = region.range().start();
        if at == PhysicalAddress::new(self.image.len()) {
            let written = self.append(region.bytes())?;
            debug_assert_eq!(
                written,
                at.get(),
                "an appended block must land at end-of-file"
            );
            return Ok(());
        }
        self.write_at(at.get(), region.bytes())
    }

    /// Writes a planned PAGE gap at the image end using bounded zero scratch.
    ///
    /// Resolves the stored extent against the effective base. The caller records the PAGE
    /// transition after this write succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the gap does not start at the image end, or
    /// [`FormatError::OffsetOverflow`] if its physical range exceeds [`u64::MAX`].
    /// Returns padding errors from [`Self::pad_zeros_to`].
    fn pad_page_extent(&mut self, extent: FreeExtent) -> Result<(), Error> {
        self.pad_extent_at_image_end(extent, "PAGE")
    }

    fn pad_eof_gap(&mut self, extent: FreeExtent) -> Result<(), Error> {
        self.pad_extent_at_image_end(extent, "alignment")
    }

    fn pad_extent_at_image_end(&mut self, extent: FreeExtent, label: &str) -> Result<(), Error> {
        let start = self.context.address_map().to_physical(extent.start())?;
        if self.image.len() != start.get() {
            return Err(FormatError::Internal(format!(
                "planned {label} padding does not begin at the image end"
            ))
            .into());
        }
        let range = FileRange::new(start, extent.len().get())?;
        self.pad_zeros_to(range.end().get())
    }

    /// Extends the image to `target` using bounded zero scratch.
    ///
    /// The caller passes a target at or beyond the current image length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `target` cannot be represented as a defined address at the
    /// session's width or if reading or representing a clean gap fails. Returns the image error
    /// if writing fails.
    fn pad_zeros_to(&mut self, target: u64) -> Result<(), Error> {
        let len = self.image.len();
        self.context
            .require_range(FileRange::new(PhysicalAddress::new(target), 0)?)?;
        if target > len {
            let range = FileRange::new(PhysicalAddress::new(len), target - len)?;
            self.image.fill_zeros(range)?;
        }
        debug_assert_eq!(self.image.len(), target);
        Ok(())
    }

    /// Appends `bytes` and returns their physical starting address.
    ///
    /// Checks the complete range and resulting EOA against the session's address width before
    /// writing.
    ///
    /// # Errors
    ///
    /// Returns range errors from [`FileRange::new`] or [`FileContext::require_range`], or
    /// image-append errors.
    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.context.require_range(FileRange::new(
            PhysicalAddress::new(self.image.len()),
            bytes.len() as u64,
        )?)?;
        self.image.append(bytes)
    }

    /// Overwrites bytes in place at `offset`. The caller guarantees the range
    /// already exists.
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.image.write_at(offset, bytes)
    }

    /// Ensure the next allocation begins in a page holding page type `ty`, on a
    /// paged file. A no-op on the common non-paged file.
    ///
    /// A paged file never mixes metadata and raw data within one page, so when the
    /// tail page holds the *other* type and is only partially filled it is first
    /// padded to a page boundary, the padding being recorded as free space of the
    /// outgoing type.
    ///
    /// Call this **before** reading the image's end-of-file ([`Source::len`]) to compute an
    /// address that will be embedded in the bytes being built: several callers
    /// (the chunk blob, the extensible-array index, the dense-attribute blob)
    /// build content whose interior addresses assume it lands at the current
    /// end-of-file, and padding inserted after that read would shift the landing
    /// address out from under them.
    fn begin_page(&mut self, ty: PageType) -> Result<(), Error> {
        let eoa = self.end_of_allocation()?;
        let Some(transition) = self.space.plan_transition(eoa, ty)? else {
            return Ok(());
        };
        if let PageTransition::Pad { extent, .. } = transition {
            self.pad_page_extent(extent)?;
        }
        self.space.record_transition(ty, transition);
        Ok(())
    }

    /// Writes `bytes` for `class`, reusing a free region where one fits.
    ///
    /// Equivalent to [`reserve`](Self::reserve) followed by [`place`](Self::place),
    /// for the callers whose bytes are already built.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if placement is invalid. Returns the write error if writing fails.
    fn alloc_or_append_typed(
        &mut self,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<u64, Error> {
        let at = self.reserve(bytes.len() as u64, class)?;
        self.place(at, bytes)
    }

    /// Reserves `len` bytes for `class` according to the active file-space strategy.
    ///
    /// The returned
    /// [`Placement`] must be handed to [`place`](Self::place) with exactly `len`
    /// bytes.
    ///
    /// Under [`FileSpaceStrategy::Aggr`], the reservation comes from the matching metadata
    /// or raw aggregate. Other strategies use reusable space or append at EOA.
    ///
    /// A relocatable object is sized before its addresses are assigned. The caller then
    /// builds its bytes for the returned address, as in
    /// [`place_relocatable`](Self::place_relocatable).
    ///
    /// Reuse draws from space freed by earlier publications or loaded from the persisted
    /// managers at open. Regions vacated by the current commit become reusable after its root
    /// publication. A failed write before publication therefore leaves the live tree intact.
    ///
    /// Persistent PAGE reservations use a matching page type or wholly free pages through
    /// [`SessionSpace::allocate`]. Reused reservations leave the tail page unchanged.
    /// Non-persistent PAGE sessions append at or beyond
    /// [`fresh_page_boundary`](Self::fresh_page_boundary).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address resolution, aggregate planning, or PAGE transition
    /// planning fails. Returns [`Error::AllocationPublicationUncertain`] if a nonempty reservation
    /// follows uncertain publication. Returns the write error if writing PAGE padding fails.
    fn reserve(&mut self, len: u64, class: AllocationClass) -> Result<Placement, Error> {
        self.reserve_with_page_type(len, class, class.into())
    }

    /// Reserves a physical allocation with an explicit PAGE placement type.
    ///
    /// An array chunk index stored beside chunk data shares its raw-data allocation,
    /// while a version 2 B-tree chunk index remains metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address resolution, aggregate planning, or PAGE transition
    /// planning fails. Returns [`Error::AllocationPublicationUncertain`] if a nonempty reservation
    /// follows uncertain publication. Returns the write error if writing PAGE padding fails.
    fn reserve_with_page_type(
        &mut self,
        len: u64,
        class: AllocationClass,
        page_type: PageType,
    ) -> Result<Placement, Error> {
        if let Some(size) = NonZeroByteLength::new(len) {
            return self
                .reserve_request(ReservationRequest::with_page_type(size, class, page_type));
        }
        self.context
            .require_range(FileRange::new(PhysicalAddress::new(self.image.len()), 0)?)?;
        self.begin_page(page_type)?;
        Ok(Placement::Appended {
            addr: self.image.len(),
            len,
        })
    }

    /// Write `bytes` at the address [`reserve`](Self::reserve) handed out,
    /// returning that address.
    ///
    /// The length is checked rather than asserted: a reused region is sized to the
    /// reservation and is followed by live bytes, so writing more than was reserved
    /// would silently destroy a neighboring object. That makes it the one internal
    /// miscount worth paying a comparison to catch in every build.
    fn place(&mut self, at: Placement, bytes: &[u8]) -> Result<u64, Error> {
        if bytes.len() as u64 != at.len() {
            return Err(Error::Format(FormatError::SerializationError(format!(
                "a placement reserved {} bytes but built {}",
                at.len(),
                bytes.len()
            ))));
        }
        match at {
            Placement::Aggregated { addr, end, .. } => {
                AggregateSpace::place(self.image.as_mut(), addr, bytes, end)?;
                Ok(addr)
            }
            Placement::Reused { addr, .. } => {
                self.write_at(addr, bytes)?;
                Ok(addr)
            }
            Placement::Appended { addr, .. } => {
                let written = self.append(bytes)?;
                debug_assert_eq!(
                    written, addr,
                    "an appended placement must land at end-of-file"
                );
                Ok(written)
            }
        }
    }

    /// Reserves `len` bytes, builds content for that address, and writes it.
    ///
    /// `build` receives a stored address relative to the file's base. The length must match the
    /// reservation exactly. Returns the physical address and the additional value produced by
    /// `build`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for invalid address conversion or a placement-length mismatch.
    /// Returns allocation, I/O, and `build` errors.
    fn place_relocatable<T>(
        &mut self,
        len: u64,
        class: AllocationClass,
        build: impl FnOnce(RelativeAddress) -> Result<(Vec<u8>, T), Error>,
    ) -> Result<(u64, T), Error> {
        let at = self.reserve(len, class)?;
        let (bytes, extra) = build(
            self.context
                .address_map()
                .to_stored(PhysicalAddress::new(at.address()))?,
        )?;
        let addr = self.place(at, &bytes)?;
        Ok((addr, extra))
    }

    /// Places heap collections and returns their base-relative addresses in the same order.
    ///
    /// Collections are allocated independently and may occupy noncontiguous regions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if allocation geometry or base-relative address conversion is
    /// invalid. Returns the image error if writing a collection or allocation padding fails.
    // `H5MF_aggr_vfd_alloc` in `H5MFaggr.c`, HDF5 2.2.0, assigns `H5FD_MEM_GHEAP`
    // to the raw-data aggregator.
    fn place_vl_collections(&mut self, collections: &[Vec<u8>]) -> Result<Vec<u64>, Error> {
        collections
            .iter()
            .map(|collection| {
                let addr = self.alloc_or_append_typed(collection, AllocationClass::Raw)?;
                Ok(self
                    .context
                    .address_map()
                    .to_stored(PhysicalAddress::new(addr))?
                    .get())
            })
            .collect()
    }

    /// Forget every heap collection this session recorded as exclusively one
    /// dataset's, because `staged` contains an edit that could name one of them
    /// a second time (issue #321).
    ///
    /// The provenance in [`vl_overwrite_heaps`](Self::vl_overwrite_heaps) says a
    /// collection was named once *when it was placed*. Two staged edits can
    /// falsify that afterwards, and both do it by re-emitting element bytes
    /// somebody else's references live in:
    ///
    /// - a **copy**, in-file or cross-file, which duplicates a dataset's element
    ///   references verbatim. This is not hypothetical: an in-file copy of a
    ///   variable-length dataset is exactly how two datasets come to name one
    ///   collection.
    /// - a **raw-bytes write** over a datatype that reaches a heap address
    ///   ([`datatype::datatype_holds_file_address`]). `with_raw_data` hands the engine
    ///   element bytes it does not interpret, so a caller that read them from
    ///   one dataset and wrote them to another has aliased whatever they named —
    ///   the same unscreened door issue #317 recorded for object references.
    ///
    /// Wholesale rather than per-path: what a copy's source references is not
    /// known without decoding it, and a proof that has to be argued per edit is
    /// the kind that goes stale. Reclaim is an optimization, and giving all of
    /// it up on a rare edit costs a leak, where keeping one entry too long costs
    /// a freed collection somebody still reads.
    fn invalidate_heap_provenance(&mut self, staged: &StagedEdits) {
        if self.vl_overwrite_heaps.is_empty() {
            return;
        }
        let aliasing_edit = !staged.copies().is_empty()
            || !staged.cross_copies().is_empty()
            // A dataset staged with element bytes of its own (`with_raw_data`)
            // rather than staging its strings here, whether it is being created
            // or overwritten.
            || staged.datasets()
                .iter()
                .any(|(_, fd)| {
                    !fd.storage.has_staged_vl_references()
                        && datatype::datatype_holds_file_address(&fd.dt)
                })
            || staged.writes().iter().any(|entry| {
                entry.op.elements_resolved() && datatype::datatype_holds_file_address(&entry.op.dt)
            });
        if aliasing_edit {
            self.vl_overwrite_heaps.clear();
            return;
        }
        // A deleted dataset's record would otherwise outlive it and be applied
        // to whatever later takes its path.
        for path in staged.deletes() {
            self.vl_overwrite_heaps
                .retain(|recorded, _| !recorded.overlaps(path));
        }
    }
}

/// Returns whether the physical ranges are nonempty, disjoint, and end at or before `eof`.
///
/// Sorts by start address after checking the endpoints. Adjacent ranges are allowed.
fn spans_disjoint_in_bounds(spans: &mut [FileRange], eof: u64) -> bool {
    if spans
        .iter()
        .any(|range| range.length() == 0 || range.end() > PhysicalAddress::new(eof))
    {
        return false;
    }
    spans.sort_unstable_by_key(|range| range.start());
    spans.windows(2).all(|pair| pair[0].precedes(pair[1]))
}

/// Retains nonempty, disjoint physical ranges ending at or before `eof`.
///
/// Sorts by start address and drops each range overlapping one already retained.
fn retain_disjoint_in_bounds(spans: &mut Vec<(FileRange, FreeClass)>, eof: u64) {
    spans.retain(|(range, _)| range.length() > 0 && range.end() <= PhysicalAddress::new(eof));
    spans.sort_unstable_by_key(|(range, _)| range.start());
    let mut previous: Option<FileRange> = None;
    spans.retain(|&(range, _)| {
        if previous.is_none_or(|previous| previous.precedes(range)) {
            previous = Some(range);
            true
        } else {
            false
        }
    });
}

/// Returns whether every filter in `pipeline` has a known encoder.
///
/// An in-place overwrite checks this classification before writing chunk data.
pub(crate) fn pipeline_reencodable(pipeline: &FilterPipeline) -> bool {
    hdf5_pure_filter::__private::filters_reencodable(&crate::filter_pipeline::FilterStepsRef::new(
        pipeline,
    ))
}

/// Returns whether the pipeline's filters guarantee preservation of element values.
///
/// Appending to a partial trailing chunk decodes committed values before writing
/// the expanded chunk. Lossy filters may change those values through this operation.
pub(crate) fn pipeline_lossless(pipeline: &FilterPipeline) -> bool {
    hdf5_pure_filter::__private::filters_lossless(&crate::filter_pipeline::FilterStepsRef::new(
        pipeline,
    ))
}

/// The shared rejection for re-encoding a lossy partial trailing chunk.
pub(crate) const LOSSY_TAIL_REFUSAL: &str = "this dataset's filter pipeline is lossy (ZFP, or float D-scale scale-offset), and its \
     length is not a whole multiple of the chunk length: growing that trailing chunk would \
     decode and re-encode values that are already committed, changing them. Append whole \
     chunks from a chunk-aligned length instead";

/// Reject a commit that removes or moves an object header the file's
/// shared-message (SOHM) index names.
///
/// A heap-stored record refers to no object, so it is not screened here: what a
/// commit does to it is a *reference count* that goes stale, which the engine
/// rejects at the point it would change one (see [`attributes::SHARED_ATTRIBUTE_MESSAGE`]).
/// This screens the other record shape, whose address would dangle.
fn screen_shared_message_records(
    records: &[hdf5_pure_format::__private::SohmRecord],
    invalidated: &InvalidatedAddresses,
) -> Result<(), Error> {
    for record in records {
        if let hdf5_pure_format::__private::SohmLocation::ObjectHeader { address, .. } =
            record.location
            && invalidated.refusal(address).is_some()
        {
            return Err(Error::EditUnsupported(
                SHARED_MESSAGE_INDEX_NAMES_A_MOVED_OBJECT,
            ));
        }
    }
    Ok(())
}

/// Reject a staged dataset whose element bytes already hold *resolved* object
/// references naming space this commit reclaims (issue #317).
///
/// This is the address-side half of the rule
/// [`WriteEngine::resolve_reference_target`] enforces on the path side. A target
/// named as a path is screened there, by name. A target supplied as an address -
/// `DatasetBuilder::with_reference_data`, or `with_raw_data` over a datatype that
/// holds a reference - never reaches that function at all, and before this screen
/// existed it was written straight through to disk.
///
/// Element bytes still carrying placeholders are unaffected: an unresolved slot
/// holds zero, which [`InvalidatedAddresses::refusal`] passes, and the target
/// that replaces it is screened by `resolve_reference_target` - by name
/// for a path, by address for a raw one. So this runs over every staged
/// dataset's `raw` without inspecting which builder filled it: the rule inspects the
/// serialized reference bytes directly, regardless of which builder method populated them.
fn screen_resolved_references(
    dt: &Datatype,
    raw: &[u8],
    invalidated: &InvalidatedAddresses,
) -> Result<(), Error> {
    if !datatype::datatype_holds_object_address(dt) {
        return Ok(());
    }
    // The datatype declares an object reference, so the walker must locate its byte offsets.
    // Rejects both an empty slot list and `None` because neither permits checking referenced
    // addresses against reclaimed regions.
    let Some(slots) = datatype::embedded_reference_slots(dt).filter(|slots| !slots.is_empty())
    else {
        return Err(Error::EditUnsupported(
            "a reference this commit writes sits in a datatype whose addresses this screen \
             cannot read — a width other than eight, a dataset-region reference, a \
             variable length of them, or a compound holding one beside a reference it can \
             read — so it cannot be checked against what this commit vacates; supply an \
             8-byte object reference (`with_reference_data`)",
        ));
    };
    // Non-empty slots mean the datatype has room for at least one 8-byte
    // address, so the element size is at least 8.
    for reference in slots.stored_references(raw) {
        let (_, stored) = reference?;
        if let Some(refusal) = invalidated.refusal(RelativeAddress::new(stored)) {
            return Err(Error::EditUnsupported(refusal));
        }
    }
    Ok(())
}

/// The engine as the target a [`reference_patch::Plan`] is applied to
/// (issue #324).
///
/// Deliberately the whole engine rather than the image alone: an object header
/// is republished as one checksummed write, so applying a plan reads as well as
/// writes, and both have to go through the same image the rest of the commit
/// used — the same write-gathering, the same pending-write overlay, the same
/// end-of-file bound.
///
/// [`reference_patch::Plan`]: crate::reference_patch::Plan
impl crate::reference_patch::PatchTarget for WriteEngine {
    fn read(&self, at: PhysicalAddress, len: usize) -> Result<Vec<u8>, Error> {
        self.image()
            .read_exact_at(at.get(), len)
            .map_err(Error::Format)
    }
    fn write(&mut self, at: PhysicalAddress, bytes: &[u8]) -> Result<(), Error> {
        self.image.write_at(at.get(), bytes)
    }
}

#[cfg(test)]
mod tests;
