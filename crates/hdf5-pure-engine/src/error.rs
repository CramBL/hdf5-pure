//! Errors from HDF5 file operations and their format and filter dependencies.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
#[cfg(feature = "fs")]
use alloc::format;
use alloc::string::String;
use alloc::string::ToString as _;
use alloc::vec::Vec;
use core::error::Error as CoreError;
use core::fmt;

pub(crate) use hdf5_pure_core::__private::OBJECT_HEADER_MESSAGE_MAX;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::EditStorageConflict;
pub(crate) use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::TraversalLimit;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::FileError;
use hdf5_pure_io::__private::StorageError;
use hdf5_pure_metadata::__private::TraversalError;
use hdf5_pure_metadata::__private::free_sections::FreeSectionsError;
pub use hdf5_pure_metadata::__private::group::v2::ResolveError;

// ---------------------------------------------------------------------------
// High-level Error type
// ---------------------------------------------------------------------------

/// Errors that can occur when using the high-level API.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An earlier editing operation has an unconfirmed allocation or publication outcome.
    ///
    /// The editor discards queued storage writes and rejects further appends, commits, and
    /// explicit synchronization in this session. Close and reopen the file before editing again.
    /// An interrupted file can fail to reopen.
    AllocationPublicationUncertain,
    /// The dataset or file is not a supported target for the fast, immediate
    /// in-place append (`Dataset::append`).
    ///
    /// Examples include a userblock or non-persistent
    /// [`FileSpaceStrategy::Page`](hdf5_pure_core::FileSpaceStrategy::Page) file, a dataset that is
    /// not rank 1, an unsupported chunk index kind, an append that exceeds a
    /// finite maximum dimension, a dataset reachable through more than one
    /// hard link, or a path an uncommitted staged edit in the same session will
    /// relocate or delete. Distinct from [`AppendUnsupported`](Self::AppendUnsupported)
    /// so a caller can catch this fast-path rejection and fall back to the staged
    /// `Dataset::append_staged`. The payload is a
    /// human-readable reason.
    ///
    /// A `Page` file supports in-place appends if it was created with
    /// [persisted free space](hdf5_pure_core::ManagedFileSpaceSettings::with_persistence).
    AppendInPlaceUnsupported(&'static str),
    /// The dataset or appended values are unsupported by
    /// `Dataset::append_staged`.
    ///
    /// A committed dataset must be rank 1, chunked, and indexed by a single chunk, Fixed Array,
    /// Extensible Array, or version 1 B-tree. With a version 1 B-tree, the committed length must
    /// also be a multiple of the chunk length unless the same commit overwrites the dataset.
    /// Appended values must fit the maximum first dimension. Unsupported filters, incompatible
    /// element datatypes, and sparse chunk grids can also cause this error. The payload is a
    /// human-readable reason.
    AppendUnsupported(&'static str),
    /// The attribute's datatype has no [`AttrValue`](hdf5_pure_core::AttrValue) representation.
    ///
    /// Returned by [`Attribute::value`](crate::Attribute::value) for datatypes such as compounds,
    /// opaques, fixed-point types wider than 8 bytes, and floating-point layouts other than
    /// 4-byte IEEE 754 binary32 and 8-byte IEEE 754 binary64.
    AttributeDatatypeUnsupported {
        /// The name of the attribute whose datatype is unsupported for value decoding.
        name: String,
        /// The stored datatype of the attribute.
        datatype: Datatype,
    },
    /// A supported attribute value could not be decoded.
    ///
    /// The original error is available through [`source`](core::error::Error::source).
    AttributeDecode {
        /// The name of the attribute whose value could not be decoded.
        name: String,
        /// The decoding or source-read failure.
        source: FormatError,
    },
    /// A commit failed after mutating live metadata or dataset storage.
    ///
    /// The editor discards queued storage writes and rejects further appends, commits, and
    /// explicit synchronization in this session with [`Self::AllocationPublicationUncertain`].
    /// Close and reopen the file before editing again. An interrupted file can fail to reopen.
    CommitInterrupted {
        /// The failure that interrupted the commit, returned by
        /// [`source`](core::error::Error::source).
        source: Box<Self>,
    },
    /// A deprecated variant for an unconfirmed restoration after an editing error.
    ///
    /// Editing commits do not produce this variant.
    #[deprecated(note = "no edit path produces this variant")]
    CommitPartiallyApplied {
        /// The original operation or completion error.
        refusal: Box<Self>,
        /// The restoration write or synchronization error, returned by
        /// [`source`](core::error::Error::source).
        restore: Box<Self>,
    },
    /// The copy screen could not read a message of an object this commit copies:
    /// a committed (shared) datatype that did not resolve, or an attribute that
    /// did not parse or resolve. Without it, the copy's elements cannot be
    /// checked against the space the same commit reclaims.
    CopyScreenUnreadable {
        /// The type of the message the screen stopped at.
        message: MessageType,
        /// The failure the resolve or the parse returned.
        source: FormatError,
    },
    /// A [`Dataset`](crate::Dataset) or [`Group`](crate::Group) handle was used after its staged
    /// creation was discarded. The payload is the handle's path.
    ///
    /// [`Group::delete`](crate::Group::delete) of the creation or of a staged group above it,
    /// [`File::discard_staged_edits`](crate::File::discard_staged_edits), and a commit that fails
    /// before it publishes discard a creation. Only a handle onto a staged creation returns this
    /// error. A handle onto a discarded creation keeps returning it after another object is
    /// created at its path. Open the path again to reach what is there.
    CreationDiscarded(String),
    /// The object does not track creation order.
    ///
    /// [`Group::links_in_order`](crate::Group::links_in_order) returns this variant for
    /// [`IterationOrder::CreationOrder`](hdf5_pure_core::IterationOrder::CreationOrder) on version
    /// 1 symbol-table groups and on groups whose link [`CreationOrder`](crate::CreationOrder)
    /// policy is [`CreationOrder::Untracked`](crate::CreationOrder::Untracked).
    /// [`Group::attrs_in_order`](crate::Group::attrs_in_order) and
    /// [`Dataset::attrs_in_order`](crate::Dataset::attrs_in_order) return it for
    /// [`IterationOrder::CreationOrder`](hdf5_pure_core::IterationOrder::CreationOrder) on version
    /// 1 object headers and on objects whose attribute [`CreationOrder`](crate::CreationOrder)
    /// policy is [`CreationOrder::Untracked`](crate::CreationOrder::Untracked). The payload is the
    /// object's path, or empty when the handle was opened by object reference.
    CreationOrderNotTracked(String),
    /// A physical bounds, overlap, or truncation conflict reported through [`EditStorageConflict`].
    ///
    /// The conflict is also available through [`core::error::Error::source`].
    EditStorageConflict(EditStorageConflict),
    /// The file or requested operation is outside the editor's supported formats or storage
    /// structures. The payload describes the unsupported case.
    EditUnsupported(&'static str),
    /// An operation was requested through a handle whose `File` has already been closed.
    ///
    /// After [`File::close`](crate::File::close), reads, writes, and
    /// [`File::refresh`](crate::File::refresh) through surviving handles return this error. After
    /// [`File::close_weak`](crate::File::close_weak), writes return this error while reads
    /// continue to work. Re-open the file to access or modify it again.
    FileClosed,
    /// An OS advisory lock could not be acquired, because another handle holds a conflicting one.
    ///
    /// `File::open` takes a shared lock. Editing, writing a whole file, and clearing superblock
    /// flags take an exclusive one. Each of those three is rejected while such a reader has the
    /// file open, and `File::open` is rejected while one of them holds it.
    ///
    /// The other handle belongs to another process, or is still open in this one, such as a
    /// [`Dataset`](crate::Dataset) that outlives [`File::close_weak`](crate::File::close_weak). A
    /// whole-file write such as `File::create` or `FileBuilder::write` returns `FileLocked` before
    /// it truncates the file, which stays unchanged. The lock is released once every handle that
    /// holds it is dropped, or when the holding process exits. Locking can be disabled per open or
    /// creation with [`FileLocking::Disabled`](crate::FileLocking::Disabled) or globally with
    /// `HDF5_USE_FILE_LOCKING=FALSE`. The payload describes the lock conflict.
    ///
    /// Status flags that a crashed writer set outlast its lock, and `File::clear_status_flags`
    /// clears them.
    FileLocked(String),
    /// The superblock status flags mark the file as open for writing.
    ///
    /// Ordinary and SWMR writers can leave these flags set after an interrupted session.
    /// The payload describes the flags and suggests one or two ways out. The options for a marked
    /// file are:
    ///
    /// - `File::open_swmr` follows a live SWMR writer
    /// - [`WriteMarkPolicy::AllowSnapshot`](crate::WriteMarkPolicy::AllowSnapshot), set with
    ///   [`with_write_mark_policy`](crate::FileAccessProperties::with_write_mark_policy), reads a
    ///   file marked by a non-SWMR writer, on the caller's assertion that the writer has called
    ///   [`File::sync`](crate::File::sync) or stopped after a flush
    /// - [`File::from_bytes`](crate::File::from_bytes) reads the bytes as they stand
    /// - `File::clear_status_flags` clears the flags after the writer has stopped, without
    ///   guaranteeing data integrity
    FileMarkedInUse(String),
    /// A format, filter, or file-operation error reported through [`FormatError`].
    Format(FormatError),
    /// Persisted free-section inspection was requested on a writable handle.
    ///
    /// `File::persisted_free_sections` requires a
    /// read-only handle.
    FreeSectionInspectionUnsupported,
    /// An operation that needs exclusive access to the open file (such as
    /// [`File::refresh`](crate::File::refresh)) was requested while owned [`Dataset`](crate::Dataset),
    /// [`Group`](crate::Group), [`Attribute`](crate::Attribute), [`Attrs`](crate::Attrs), or
    /// [`Links`](crate::Links) handles, an active
    /// [`Group::iter_datasets`](crate::Group::iter_datasets) iterator, or a clone of the
    /// [`File`](crate::File), remain alive. Drop them and retry.
    HandlesOutstanding,
    /// A deprecated variant for a global-heap compaction failure after tree publication.
    ///
    /// Editing commits do not produce this variant.
    #[deprecated(note = "no edit path produces this variant")]
    HeapCompactionFailed {
        /// The number of collection plans completed before the failure.
        completed: usize,
        /// The failed collection's restoration state and the editor's allocation availability.
        #[expect(
            deprecated,
            reason = "retains deprecated HeapCompactionState on deprecated Error::HeapCompactionFailed for compatibility"
        )]
        state: HeapCompactionState,
        /// The operation error, including [`Self::CommitPartiallyApplied`] if restoration failed.
        ///
        /// Also returned by [`core::error::Error::source`].
        source: Box<Self>,
    },
    /// A deprecated variant for a declared reference count below an object's known minimum.
    ///
    /// Editing commits do not produce this variant.
    #[deprecated(note = "no edit path produces this variant")]
    InconsistentReferenceCount {
        /// The absolute file offset of the object's header.
        address: u64,
        /// The original declared reference count, including an implicit count of one.
        observed: u32,
        /// The minimum count established from known original users.
        minimum: u64,
    },
    /// The allocation geometry of a reachable fractal heap is inconsistent.
    InvalidFractalHeapStorage {
        /// The stored address of the fractal-heap header.
        address: u64,
    },
    /// An identified storage extent overlaps another extent or exceeds the logical end of file.
    InvalidSpaceOwnershipExtent {
        /// The absolute file offset of the invalid extent.
        address: u64,
        /// The length of the invalid extent in bytes.
        length: u64,
        /// The end of the overlapped extent, if the invalid extent overlaps one.
        previous_end: u64,
        /// The end-of-file position stored in the superblock.
        logical_size: u64,
    },

    /// I/O error from the filesystem.
    #[cfg(feature = "std")]
    Io(std::io::Error),
    /// The file changed during collection iteration.
    ///
    /// An active [`Links`](crate::Links) iterator is invalidated when the caller stages or commits
    /// edits, or discards staged edits that existed when iteration began. An active
    /// [`Attrs`](crate::Attrs) iterator is invalidated by [`File::commit`](crate::File::commit) or a
    /// committing [`File::close_weak`](crate::File::close_weak). Immediate
    /// [`Dataset::append`](crate::Dataset::append) calls do not invalidate active iterators. After
    /// returning this error, the iterator yields [`None`] on subsequent steps. Create a new
    /// iterator (with [`Group::links`](crate::Group::links),
    /// [`Group::links_in_order`](crate::Group::links_in_order),
    /// [`Group::attrs`](crate::Group::attrs),
    /// [`Group::attrs_in_order`](crate::Group::attrs_in_order),
    /// [`Dataset::attrs`](crate::Dataset::attrs), or
    /// [`Dataset::attrs_in_order`](crate::Dataset::attrs_in_order)) to restart iteration.
    IteratorInvalidated,
    /// A required header message was not found.
    MissingMessage(MessageType),
    /// The object at this path is not a dataset.
    NotADataset(String),
    /// The object at `path` is not a group.
    ///
    /// Every intermediate component must be a group: if `a/b` is a dataset, resolving `a/b/c`
    /// through `File::group` or `File::dataset`
    /// returns `Error::NotAGroup("a/b")`. A missing component returns
    /// [`FormatError::PathNotFound`] instead.
    NotAGroup(String),
    /// The child at this name is not a committed (`H5Tcommit`) datatype. A
    /// name that resolves to nothing at all is [`FormatError::PathNotFound`]
    /// instead.
    NotANamedDatatype(String),
    /// The object named by the payload has been *staged* by this read-write
    /// session and not yet published by `File::commit`, so the
    /// operation would have had to read bytes that are not in the
    /// file.
    ///
    /// A staged creation is addressable as soon as it is staged: the handle
    /// `Group::create_group` / `Group::create_group_with` /
    /// `Group::create_dataset` returns - and the one a lookup for that
    /// path gives back - can stage further edits under it, and a staged dataset
    /// returns `Dataset::shape`, `Dataset::maxshape`,
    /// `Dataset::dtype`, `Dataset::datatype`,
    /// `Dataset::is_chunked`, `Dataset::filters` and
    /// `Dataset::filter_pipeline` from what was staged. Everything that reads the
    /// object's bytes reports this until
    /// the commit: element reads, attribute reads, and the edits that rewrite an
    /// existing object in place (`Dataset::append`,
    /// `Dataset::write`, `set_attr` on a dataset). Add the elements to
    /// the builder that stages the dataset instead - or, for a dataset,
    /// `Dataset::append_staged`, which folds them into the pending
    /// creation.
    NotCommitted(String),
    /// Two free sections overlap, including when their extents are identical.
    ///
    /// Addresses use the coordinate system of the inspected sections. Persisted sections use
    /// base-relative addresses, and session-reusable sections use absolute physical offsets.
    /// Adjacent sections with equal end and start addresses are permitted.
    OverlappingFreeSections {
        /// The start address of the overlapping section.
        address: u64,
        /// The length of the overlapping section in bytes.
        length: u64,
        /// The start address of the preceding section in address order.
        previous_address: u64,
        /// The length of the preceding section in bytes.
        previous_length: u64,
    },
    /// A persisted manager could not be read or parsed.
    ///
    /// Manager and section addresses are relative to the HDF5 base address. The cause is
    /// available through [`source`](core::error::Error::source).
    PersistedFreeSpace {
        /// The zero-based index in the File Space Info manager-address array.
        manager_slot: usize,
        /// The stored address of the manager header.
        header_address: RelativeAddress,
        /// The stored section-list address, if it was decoded and is defined.
        section_list_address: Option<RelativeAddress>,
        /// The stored start address and byte length of the offending section, if available.
        section: Option<(RelativeAddress, u64)>,
        /// The acquisition or parsing failure.
        source: Box<Self>,
    },
    /// A write (e.g. `Dataset::append`) was requested on a file opened
    /// read-only. Open it with `File::open_rw` to modify it in place.
    ReadOnly,
    /// The source of a repack was edited while the repack ran.
    ///
    /// `repack_into` and `repack_to_path` return this error if the editing session of the source,
    /// such as that of `File::open_rw`, commits staged edits or appends elements while the repack
    /// runs, including a commit or an append that fails after it changes an object. Discard any
    /// output written before the error, which can be incomplete or mix two versions of the source.
    ///
    /// A repack detects only the edits of that editing session, not changes by another process or
    /// to the bytes behind a [`Source`](hdf5_pure_core::Source).
    RepackSourceChanged,
    /// An object in the source file cannot be reproduced faithfully by
    /// `repack`, or the destination is the source file. The payload identifies the object or the
    /// destination, and the reason.
    RepackUnsupported(String),
    /// An array shape error from the `ndarray` integration: either the flat
    /// data could not be reshaped to the dataset's dimensions, or a requested
    /// static rank (e.g. `read_array::<_, Ix2>`) did not match the dataset's
    /// runtime rank. Only constructed when the `ndarray` feature is enabled.
    Shape(String),
    /// A handle is no longer valid after the file changed under it.
    ///
    /// Two handles return this error:
    ///
    /// - A [`Dataset`](crate::Dataset) or [`Group`](crate::Group) handle reached by object
    ///   reference ([`Dataset::dereference`](crate::Dataset::dereference)) stores only an
    ///   object-header address with no path to resolve again. Immediate
    ///   [`Dataset::append`](crate::Dataset::append) and [`File::sync`](crate::File::sync) keep
    ///   the handle valid. Staging an edit, calling [`File::commit`](crate::File::commit), or
    ///   calling a committing [`File::close_weak`](crate::File::close_weak) invalidates it.
    ///   Dereference again to obtain a current handle.
    /// - An [`Attribute`](crate::Attribute) handle reading variable-length string payloads in
    ///   [`Attribute::value`](crate::Attribute::value) checks the committed layout revision at
    ///   which it was opened, because global-heap collections can move or be reclaimed on commit.
    ///   Staged edits, [`File::discard_staged_edits`](crate::File::discard_staged_edits),
    ///   [`File::sync`](crate::File::sync), and immediate
    ///   [`Dataset::append`](crate::Dataset::append) keep the handle valid.
    ///   [`File::commit`](crate::File::commit) and a committing
    ///   [`File::close_weak`](crate::File::close_weak) invalidate it. Re-open the attribute to
    ///   decode its value.
    StaleHandle,
    /// The file or dataset is not a supported target for the SWMR append writer
    /// (such as a userblock, persisted free space, non-persistent PAGE allocation, a superblock
    /// older than version 3, or a dataset that is filtered, not rank-1 with an unlimited
    /// dimension, or not Extensible-Array indexed). The payload is a human-readable reason.
    SwmrAppendUnsupported(&'static str),
    /// A staged edit (`write` / `set_attr` / `create_*` / `delete` / `copy` /
    /// `commit`) was requested on a file opened with
    /// `File::open_swmr_writer`, which permits only immediate
    /// `Dataset::append`. Committing a structural edit would clear the
    /// SWMR-write flag out from under a concurrent reader, so the whole staged
    /// surface is rejected in SWMR-writer mode.
    SwmrStagedUnsupported,
    /// A SWMR operation (e.g. `File::refresh`) was requested on a file
    /// that was not opened for SWMR reading via `File::open_swmr`.
    SwmrUnsupported,
    /// An object graph holds more objects or hard links than a traversal of it reads, or nests
    /// groups deeper than a repack writes.
    ///
    /// `File::copy_from`, and the `File::commit` that applies a
    /// `File::copy`, return this for a source that reaches more objects or hard links
    /// than a copy reads. `repack`, `repack_into`, and
    /// `repack_to_path` return it for a source that reaches more than a repack reads, or
    /// that nests groups deeper than a repack writes once the links the drop paths name are
    /// removed.
    TraversalLimitExceeded {
        /// The count the graph exceeds.
        limit: TraversalLimit,
        /// The most objects or hard links the traversal reads, or the most levels of nested
        /// groups a repack writes.
        maximum: usize,
    },
    /// The object header at this path is not a group, dataset, or committed datatype.
    ///
    /// Returned by [`File::object`](crate::File::object) and
    /// [`Group::object`](crate::Group::object) when the resolved object header does not classify
    /// as a supported object kind. Contains the resolved object's path.
    UnknownObjectKind(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationPublicationUncertain => write!(
                f,
                "allocation publication is unconfirmed\n\
                 HINT: close and reopen the file before editing"
            ),
            Self::AttributeDatatypeUnsupported { name, datatype } => {
                write!(
                    f,
                    "attribute {name:?} has datatype {datatype}, which has no attribute value representation"
                )
            }
            Self::AttributeDecode { name, source } => {
                write!(f, "cannot decode attribute {name:?}: {source}")
            }
            #[expect(
                deprecated,
                reason = "formats deprecated Error::HeapCompactionFailed for compatibility"
            )]
            Self::HeapCompactionFailed {
                completed,
                state,
                source,
            } => {
                let state = match state {
                    HeapCompactionState::Restored => {
                        "the failed collection is unchanged or restored"
                    }
                    HeapCompactionState::Uncertain => {
                        "restoration or allocation permission is uncertain"
                    }
                };
                let mut hints = Hints::default();
                let source = hints.extract_from(source);
                write!(
                    f,
                    "global heap compaction failed after {completed} completed collections: {source}. {state}{hints}"
                )
            }
            #[cfg(feature = "std")]
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Format(e) => write!(f, "HDF5 format error: {e}"),
            #[expect(
                deprecated,
                reason = "formats deprecated Error::InconsistentReferenceCount for compatibility"
            )]
            Self::InconsistentReferenceCount {
                address,
                observed,
                minimum,
            } => write!(
                f,
                "object at {address} has reference count {observed}, below the known minimum {minimum}"
            ),
            Self::InvalidFractalHeapStorage { address } => {
                write!(f, "invalid fractal heap storage at {address}")
            }
            Self::InvalidSpaceOwnershipExtent {
                address,
                length,
                previous_end: _,
                logical_size,
            } => write!(
                f,
                "storage at {address} of length {length} overlaps other storage or exceeds the \
                 end of the file at {logical_size}"
            ),
            Self::NotADataset(path) => write!(f, "not a dataset: {path:?}"),
            Self::NotAGroup(path) => write!(f, "not a group: {path:?}"),
            Self::NotANamedDatatype(path) => write!(f, "not a named datatype: {path:?}"),
            Self::UnknownObjectKind(path) => write!(f, "unknown object kind: {path:?}"),
            Self::MissingMessage(mt) => write!(f, "missing required message: {mt}"),
            Self::Shape(msg) => write!(f, "array shape error: {msg}"),
            Self::SwmrUnsupported => {
                write!(f, "only a file opened for SWMR reading can be refreshed")
            }
            Self::HandlesOutstanding => write!(
                f,
                "operation needs exclusive file access\n\
                 HINT: drop all other handles to the file first"
            ),
            Self::FreeSectionInspectionUnsupported => {
                write!(
                    f,
                    "persisted free sections cannot be inspected on a writable handle"
                )
            }
            Self::ReadOnly => write!(
                f,
                "cannot write to a read-only file\n\
                 HINT: open it with open_rw"
            ),
            Self::StaleHandle => write!(
                f,
                "this handle is stale because the file changed after it was opened\n\
                 HINT: open the attribute or dereference the object again"
            ),
            Self::OverlappingFreeSections {
                address,
                length,
                previous_address,
                previous_length,
            } => write!(
                f,
                "the free section at {address}, {length} bytes long, overlaps the free section at {previous_address}, {previous_length} bytes long"
            ),
            Self::PersistedFreeSpace {
                manager_slot,
                header_address,
                source,
                ..
            } => write!(
                f,
                "persisted free-space manager in slot {manager_slot} at stored address {}: {source}",
                header_address.get()
            ),
            Self::NotCommitted(path) => write!(
                f,
                "{path:?} is staged and not written yet\n\
                 HINT: commit the staged edits first"
            ),
            Self::CreationDiscarded(path) => write!(
                f,
                "{path:?} does not exist because its creation was discarded before it was written\n\
                 HINT: open the path again to see what is there now"
            ),
            Self::CreationOrderNotTracked(path) => {
                write!(f, "creation order is not tracked for {path:?}")
            }
            Self::IteratorInvalidated => write!(
                f,
                "the file changed during iteration\n\
                 HINT: create a new iterator to restart iteration"
            ),
            Self::FileClosed => write!(
                f,
                "cannot write through a handle after the file was closed\n\
                 HINT: open the file again to modify it"
            ),
            Self::SwmrStagedUnsupported => write!(
                f,
                "a file opened for SWMR writing allows only immediate appends, not staged edits"
            ),
            Self::SwmrAppendUnsupported(reason) => {
                write!(f, "unsupported SWMR append target: {reason}")
            }
            Self::AppendUnsupported(reason) => {
                write!(f, "unsupported append target: {reason}")
            }
            Self::AppendInPlaceUnsupported(reason) => {
                write!(f, "unsupported in-place append target: {reason}")
            }
            Self::EditStorageConflict(conflict) => write!(f, "edit storage conflict: {conflict}"),
            Self::EditUnsupported(reason) => {
                write!(f, "unsupported in-place edit target: {reason}")
            }
            Self::CopyScreenUnreadable { message, source } => {
                let mut hints = Hints::default();
                hints.push("stage the copy and the deletions in separate commits");
                let source = hints.extract_from(source);
                write!(
                    f,
                    "a copy in this commit carries a {message} message that could not be read \
                     ({source}), so its elements cannot be screened against the same commit's \
                     deletions{hints}"
                )
            }
            Self::RepackSourceChanged => write!(
                f,
                "the source file changed during the repack\n\
                 HINT: repack it again while no edit changes it"
            ),
            Self::RepackUnsupported(reason) => {
                write!(f, "cannot repack faithfully: {reason}")
            }
            Self::FileLocked(reason) => write!(f, "file is locked: {reason}"),
            Self::FileMarkedInUse(reason) => write!(f, "file is marked in use: {reason}"),
            Self::TraversalLimitExceeded {
                limit: TraversalLimit::Depth,
                maximum,
            } => write!(
                f,
                "the object graph nests groups more than {maximum} levels deep, the most a \
                 repack writes"
            ),
            Self::TraversalLimitExceeded { limit, maximum } => write!(
                f,
                "the object graph holds more than {maximum} {limit}, the most a traversal reads"
            ),
            Self::CommitInterrupted { source } => {
                let mut hints = Hints::default();
                hints.push("close and reopen the file before editing");
                let source = hints.extract_from(source);
                write!(
                    f,
                    "commit failed after mutating live metadata: {source}{hints}"
                )
            }
            #[expect(
                deprecated,
                reason = "formats deprecated Error::CommitPartiallyApplied for compatibility"
            )]
            Self::CommitPartiallyApplied { refusal, restore } => {
                let mut hints = Hints::default();
                let refusal = hints.extract_from(refusal);
                let restore = hints.extract_from(restore);
                write!(
                    f,
                    "an operation failed ({refusal}) and restoration could not be confirmed ({restore}){hints}"
                )
            }
        }
    }
}

impl CoreError for Error {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            #[cfg(feature = "std")]
            Self::Io(e) => Some(e),
            Self::Format(e) => Some(e),
            Self::EditStorageConflict(conflict) => Some(conflict),
            Self::AttributeDecode { source, .. } => Some(source),
            Self::CopyScreenUnreadable { source, .. } => Some(source),
            Self::PersistedFreeSpace { source, .. } => Some(&**source),
            Self::CommitInterrupted { source } => Some(&**source),
            #[expect(
                deprecated,
                reason = "exposes source of deprecated Error::CommitPartiallyApplied for compatibility"
            )]
            Self::CommitPartiallyApplied { restore, .. } => Some(&**restore),
            #[expect(
                deprecated,
                reason = "exposes source of deprecated Error::HeapCompactionFailed for compatibility"
            )]
            Self::HeapCompactionFailed { source, .. } => Some(&**source),
            _ => None,
        }
    }
}

impl From<EditStorageConflict> for Error {
    fn from(error: EditStorageConflict) -> Self {
        Self::EditStorageConflict(error)
    }
}

impl From<FormatError> for Error {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

impl From<FreeSectionsError> for Error {
    fn from(error: FreeSectionsError) -> Self {
        match error {
            FreeSectionsError::Format(error) => Self::Format(error),
            FreeSectionsError::Overlap {
                address,
                length,
                previous_address,
                previous_length,
            } => Self::OverlappingFreeSections {
                address,
                length,
                previous_address,
                previous_length,
            },
        }
    }
}

impl<E> From<StorageError<E>> for Error
where
    Self: From<E>,
{
    fn from(error: StorageError<E>) -> Self {
        match error {
            StorageError::Backend(error) => Self::from(error),
            StorageError::Format(error) => Self::Format(error),
        }
    }
}

impl From<ResolveError> for Error {
    fn from(e: ResolveError) -> Self {
        match e {
            ResolveError::NotAGroup(path) => Self::NotAGroup(path),
            ResolveError::Format(e) => Self::Format(e),
            ResolveError::NotFound(path) => Self::Format(FormatError::PathNotFound(path)),
        }
    }
}

impl From<TraversalError<Self>> for Error {
    fn from(e: TraversalError<Self>) -> Self {
        match e {
            TraversalError::Expand(e) => e,
            TraversalError::LimitExceeded { limit, maximum } => {
                Self::TraversalLimitExceeded { limit, maximum }
            }
        }
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[cfg(feature = "fs")]
impl From<FileError<'_>> for Error {
    fn from(error: FileError<'_>) -> Self {
        match error {
            FileError::Io(error) => Self::Io(error),
            FileError::SameAsSource(path) => {
                Self::RepackUnsupported(format!("the destination {path:?} is the source file"))
            }
            FileError::WouldBlock(path) => Self::FileLocked(format!(
                "{path:?}: another process, or a handle still open in this one, holds a \
                 conflicting lock on the file\n\
                 HINT: close the other handle, or set HDF5_USE_FILE_LOCKING=FALSE to turn off \
                 locking"
            )),
        }
    }
}

/// The hints to write after a message, each once and in the order they were added.
#[derive(Default)]
struct Hints(Vec<String>);

impl Hints {
    /// Appends `hint` unless an equal hint is present.
    fn push(&mut self, hint: &str) {
        if !self.0.iter().any(|known| known == hint) {
            self.0.push(hint.to_owned());
        }
    }

    /// Returns the message of `error` without its hint lines, which are added to `self`.
    fn extract_from(&mut self, error: &impl fmt::Display) -> String {
        let message = error.to_string();
        let mut statements = Vec::new();
        for line in message.split('\n') {
            match line.strip_prefix(HINT_PREFIX) {
                Some(hint) => self.push(hint),
                None => statements.push(line),
            }
        }
        statements.join("\n")
    }
}

impl fmt::Display for Hints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|hint| write!(f, "\n{HINT_PREFIX}{hint}"))
    }
}

/// The text that starts a hint line in an error message.
const HINT_PREFIX: &str = "HINT: ";

/// A deprecated restoration and allocation state for [`Error::HeapCompactionFailed`].
///
/// Editing commits do not produce this type.
#[deprecated(note = "no edit path produces this type")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeapCompactionState {
    /// The failed collection is unchanged or restored, and allocation permission is available.
    Restored,
    /// Restoration or allocation permission could not be confirmed.
    ///
    /// Further appends, commits, and explicit synchronization in this editing session return
    /// [`Error::AllocationPublicationUncertain`].
    Uncertain,
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::string::ToString as _;
    use core::error::Error as CoreError;
    #[cfg(feature = "std")]
    use std::io::{Error as IoError, ErrorKind};
    #[cfg(feature = "fs")]
    use std::path::Path;

    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::MessageType;
    #[cfg(feature = "fs")]
    use hdf5_pure_fs::__private::FileError;
    use hdf5_pure_io::__private::StorageError;
    use rstest::rstest;

    use super::Error;
    #[expect(
        deprecated,
        reason = "verifies deprecated HeapCompactionState formatting and source for compatibility"
    )]
    use super::HeapCompactionState;

    #[test]
    fn storage_error_from_format_backend_and_format_layer_convert_to_format_error() {
        let backend = Error::from(StorageError::<FormatError>::Backend(
            FormatError::UnexpectedSourceEof {
                expected: 16,
                available: 8,
            },
        ));
        assert!(
            matches!(
                backend,
                Error::Format(FormatError::UnexpectedSourceEof {
                    expected: 16,
                    available: 8,
                })
            ),
            "{backend:?}"
        );

        let format = Error::from(StorageError::<FormatError>::Format(
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            },
        ));
        assert!(
            matches!(
                format,
                Error::Format(FormatError::OffsetOverflow {
                    offset: u64::MAX,
                    length: 1,
                })
            ),
            "{format:?}"
        );
    }

    #[test]
    fn commit_interrupted_formats_message_and_exposes_source() {
        let cause = FormatError::UnexpectedSourceEof {
            expected: 64,
            available: 32,
        };
        let error = Error::CommitInterrupted {
            source: Box::new(Error::Format(cause)),
        };
        assert_eq!(
            error.to_string(),
            "commit failed after mutating live metadata: HDF5 format error: unexpected source EOF: \
             need end position 64, source extent is 32\n\
             HINT: close and reopen the file before editing"
        );
        let source = CoreError::source(&error).unwrap();
        assert_eq!(
            source.to_string(),
            "HDF5 format error: unexpected source EOF: need end position 64, source extent is 32"
        );
    }

    #[expect(
        deprecated,
        reason = "verifies deprecated Error::HeapCompactionFailed formatting and source for compatibility"
    )]
    #[test]
    fn deprecated_heap_compaction_failed_formats_message_and_exposes_source() {
        let restored = Error::HeapCompactionFailed {
            completed: 1,
            state: HeapCompactionState::Restored,
            source: Box::new(Error::ReadOnly),
        };
        assert_eq!(
            restored.to_string(),
            "global heap compaction failed after 1 completed collections: cannot write to a \
             read-only file. the failed collection is unchanged or restored\n\
             HINT: open it with open_rw"
        );
        assert_eq!(
            CoreError::source(&restored).unwrap().to_string(),
            "cannot write to a read-only file\nHINT: open it with open_rw"
        );

        let uncertain = Error::HeapCompactionFailed {
            completed: 2,
            state: HeapCompactionState::Uncertain,
            source: Box::new(Error::ReadOnly),
        };
        assert_eq!(
            uncertain.to_string(),
            "global heap compaction failed after 2 completed collections: cannot write to a \
             read-only file. restoration or allocation permission is uncertain\n\
             HINT: open it with open_rw"
        );
        assert_eq!(
            CoreError::source(&uncertain).unwrap().to_string(),
            "cannot write to a read-only file\nHINT: open it with open_rw"
        );
    }

    #[expect(
        deprecated,
        reason = "verifies deprecated Error::CommitPartiallyApplied formatting and source for compatibility"
    )]
    #[test]
    fn deprecated_commit_partially_applied_formats_message_and_exposes_source() {
        let error = Error::CommitPartiallyApplied {
            refusal: Box::new(Error::EditUnsupported("rejected")),
            restore: Box::new(Error::ReadOnly),
        };
        assert_eq!(
            error.to_string(),
            "an operation failed (unsupported in-place edit target: rejected) and restoration \
             could not be confirmed (cannot write to a read-only file)\n\
             HINT: open it with open_rw"
        );
        assert_eq!(
            CoreError::source(&error).unwrap().to_string(),
            "cannot write to a read-only file\nHINT: open it with open_rw"
        );
    }

    #[rstest]
    #[case::distinct_hints(
        Error::FileClosed,
        "an operation failed (cannot write through a handle after the file was closed) and \
         restoration could not be confirmed (cannot write to a read-only file)\n\
         HINT: open the file again to modify it\n\
         HINT: open it with open_rw"
    )]
    #[case::equal_hints(
        Error::ReadOnly,
        "an operation failed (cannot write to a read-only file) and restoration \
         could not be confirmed (cannot write to a read-only file)\n\
         HINT: open it with open_rw"
    )]
    fn deprecated_commit_partially_applied_formats_each_distinct_hint_once(
        #[case] refusal: Error,
        #[case] expected: &str,
    ) {
        #[expect(
            deprecated,
            reason = "verifies deprecated Error::CommitPartiallyApplied formatting for compatibility"
        )]
        let error = Error::CommitPartiallyApplied {
            refusal: Box::new(refusal),
            restore: Box::new(Error::ReadOnly),
        };
        assert_eq!(error.to_string(), expected);
    }

    #[rstest]
    #[case::distinct_hint(
        Error::ReadOnly,
        "commit failed after mutating live metadata: cannot write to a read-only file\n\
         HINT: close and reopen the file before editing\n\
         HINT: open it with open_rw"
    )]
    #[case::equal_hint(
        Error::AllocationPublicationUncertain,
        "commit failed after mutating live metadata: allocation publication is unconfirmed\n\
         HINT: close and reopen the file before editing"
    )]
    fn commit_interrupted_formats_each_distinct_hint_once(
        #[case] source: Error,
        #[case] expected: &str,
    ) {
        let error = Error::CommitInterrupted {
            source: Box::new(source),
        };
        assert_eq!(error.to_string(), expected);
    }

    #[rstest]
    #[case::source_without_hint(
        "truncated",
        "a copy in this commit carries a datatype message that could not be read \
         (chunked read error: truncated), so its elements cannot be screened against the same \
         commit's deletions\n\
         HINT: stage the copy and the deletions in separate commits"
    )]
    #[case::source_with_hint(
        "truncated\nHINT: rewrite the file",
        "a copy in this commit carries a datatype message that could not be read \
         (chunked read error: truncated), so its elements cannot be screened against the same \
         commit's deletions\n\
         HINT: stage the copy and the deletions in separate commits\n\
         HINT: rewrite the file"
    )]
    fn copy_screen_unreadable_formats_hints_after_the_message(
        #[case] reason: &str,
        #[case] expected: &str,
    ) {
        let error = Error::CopyScreenUnreadable {
            message: MessageType::DATATYPE,
            source: FormatError::ChunkedReadError(reason.to_owned()),
        };
        assert_eq!(error.to_string(), expected);
    }

    #[rstest]
    #[case::file_closed(
        Error::FileClosed,
        "cannot write through a handle after the file was closed\n\
         HINT: open the file again to modify it"
    )]
    #[case::handles_outstanding(
        Error::HandlesOutstanding,
        "operation needs exclusive file access\n\
         HINT: drop all other handles to the file first"
    )]
    #[case::invalid_space_ownership_extent(
        Error::InvalidSpaceOwnershipExtent {
            address: 1024,
            length: 512,
            previous_end: 1280,
            logical_size: 2048,
        },
        "storage at 1024 of length 512 overlaps other storage or exceeds the end of the file at \
         2048"
    )]
    #[case::not_committed(
        Error::NotCommitted("results".to_owned()),
        "\"results\" is staged and not written yet\n\
         HINT: commit the staged edits first"
    )]
    #[case::repack_source_changed(
        Error::RepackSourceChanged,
        "the source file changed during the repack\n\
         HINT: repack it again while no edit changes it"
    )]
    #[case::stale_handle(
        Error::StaleHandle,
        "this handle is stale because the file changed after it was opened\n\
         HINT: open the attribute or dereference the object again"
    )]
    #[case::swmr_staged_unsupported(
        Error::SwmrStagedUnsupported,
        "a file opened for SWMR writing allows only immediate appends, not staged edits"
    )]
    #[case::swmr_unsupported(
        Error::SwmrUnsupported,
        "only a file opened for SWMR reading can be refreshed"
    )]
    fn error_formats_the_complete_message(#[case] error: Error, #[case] expected: &str) {
        assert_eq!(error.to_string(), expected);
    }

    #[rstest]
    #[case::not_a_dataset(
        Error::NotADataset("run\n1".to_owned()),
        r#"not a dataset: "run\n1""#
    )]
    #[case::not_a_group(
        Error::NotAGroup("run\n1".to_owned()),
        r#"not a group: "run\n1""#
    )]
    #[case::not_a_named_datatype(
        Error::NotANamedDatatype("run\n1".to_owned()),
        r#"not a named datatype: "run\n1""#
    )]
    #[case::not_committed(
        Error::NotCommitted("run\n1".to_owned()),
        "\"run\\n1\" is staged and not written yet\n\
         HINT: commit the staged edits first"
    )]
    fn error_formats_the_escaped_path(#[case] error: Error, #[case] expected: &str) {
        assert_eq!(error.to_string(), expected);
    }

    #[rstest]
    #[case::plain("results", r#""results""#)]
    #[case::newline("run\n1", r#""run\n1""#)]
    fn creation_discarded_formats_the_escaped_path_and_a_hint(
        #[case] path: &str,
        #[case] escaped: &str,
    ) {
        assert_eq!(
            Error::CreationDiscarded(path.to_owned()).to_string(),
            format!(
                "{escaped} does not exist because its creation was discarded before it was written\n\
                 HINT: open the path again to see what is there now"
            )
        );
    }

    #[expect(
        deprecated,
        reason = "verifies deprecated Error::InconsistentReferenceCount formatting for compatibility"
    )]
    #[test]
    fn deprecated_inconsistent_reference_count_formats_message() {
        let error = Error::InconsistentReferenceCount {
            address: 2048,
            observed: 1,
            minimum: 2,
        };
        assert_eq!(
            error.to_string(),
            "object at 2048 has reference count 1, below the known minimum 2"
        );
        assert!(CoreError::source(&error).is_none());
    }

    #[test]
    fn storage_error_from_engine_error_preserves_backend_variant() {
        let err = Error::from(StorageError::Backend(Error::ReadOnly));
        assert!(matches!(err, Error::ReadOnly), "{err:?}");
    }

    #[cfg(feature = "std")]
    #[test]
    fn storage_error_from_io_error_preserves_io_variant_and_kind() {
        let err = Error::from(StorageError::Backend(IoError::new(
            ErrorKind::PermissionDenied,
            "write denied",
        )));
        let Error::Io(error) = err else {
            panic!("expected Error::Io, got {err:?}");
        };
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        assert_eq!(error.to_string(), "write denied");
    }

    #[cfg(feature = "fs")]
    #[test]
    fn file_error_conversion_reports_the_locked_path_and_preserves_the_io_cause() {
        let locked = Error::from(FileError::WouldBlock(Path::new("sample.h5")));
        let Error::FileLocked(message) = locked else {
            panic!("expected Error::FileLocked, got {locked:?}");
        };
        assert_eq!(
            message,
            "\"sample.h5\": another process, or a handle still open in this one, holds a \
             conflicting lock on the file\n\
             HINT: close the other handle, or set HDF5_USE_FILE_LOCKING=FALSE to turn off locking"
        );

        let mapped = Error::from(FileError::Io(IoError::from_raw_os_error(13)));
        let Error::Io(io_error) = mapped else {
            panic!("expected Error::Io, got {mapped:?}");
        };
        assert_eq!(io_error.raw_os_error(), Some(13));
    }

    #[test]
    fn unknown_object_kind_formats_quoted_path_without_source() {
        let error = Error::UnknownObjectKind("a/b\nc".into());
        assert_eq!(error.to_string(), "unknown object kind: \"a/b\\nc\"");
        assert!(CoreError::source(&error).is_none());
    }

    #[test]
    fn iteration_errors_format_messages_without_source() {
        let untracked = Error::CreationOrderNotTracked("group/sub\nname".into());
        assert_eq!(
            untracked.to_string(),
            "creation order is not tracked for \"group/sub\\nname\""
        );
        assert!(CoreError::source(&untracked).is_none());

        let invalidated = Error::IteratorInvalidated;
        assert_eq!(
            invalidated.to_string(),
            "the file changed during iteration\n\
             HINT: create a new iterator to restart iteration"
        );
        assert!(CoreError::source(&invalidated).is_none());
    }
}
