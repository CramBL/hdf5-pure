//! [`ReadSection`], one access to a file's opened backend, and the [`FileInner`] methods that
//! lend one.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::string::ToString as _;
use alloc::vec::Vec;
use core::num::{NonZeroU16, NonZeroU64};

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Link;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_data::__private::{RawReadSpec, ReadRegion};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeContext;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GlobalHeapPayloadRef;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver as _;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::attribute::{
    self, DenseAttributeCursor, DenseAttributeOrder, StoredAttribute,
};
use hdf5_pure_metadata::__private::chunk_index::{self, ChunkInfo};
use hdf5_pure_metadata::__private::global_heap::{
    self, CachedGlobalHeapCollection, GlobalHeapCollectionCache,
};
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v1::{GroupEntry, V1GroupLinkCursor};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::group::v2::ChildLookup;
use hdf5_pure_metadata::__private::group::v2::DenseGroupLinkCursor;
use hdf5_pure_metadata::__private::group::v2::DenseLinkIndexKind;
use hdf5_pure_metadata::__private::group::v2::GroupEntryProjection;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
use hdf5_pure_metadata::__private::shared_message::SharedMessageCache;
use hdf5_pure_metadata::__private::shared_message::SourceResolver;

#[cfg(all(test, feature = "fs"))]
use super::BackendKind;
#[cfg(doc)]
use super::Group;
use super::dataset_state::DatasetState;
use super::header_messages::HeaderMessages;
use super::sync::CachedState;
use super::{Backend, FileInner, FoundObject, Resolution, Revisions, StagedChildren};
use crate::chunk_cache::{CachePass, ChunkCache};
use crate::data_read;
use crate::edit::CreationId;
use crate::edit::CreationState;
use crate::edit::StagedMeta;
use crate::edit::StagedObject;
use crate::edit::StagedTarget;
use crate::edit::WriteEngine;
use crate::error::{Error, FormatError};
use crate::file_writer::source::AttributeReconstruction;
use crate::object_path::{ObjectPath, ObjectPathBuf, PathComponent};
use crate::source::OpenedSource;
use crate::source::OriginalSource as _;
use crate::source::SourceReader;
use crate::types;

impl FileInner {
    pub(super) fn with_open_read_section<R>(
        &self,
        f: impl FnOnce(&ReadSection<'_>) -> R,
    ) -> Option<R> {
        #[cfg(all(test, feature = "fs"))]
        if self.backend_kind == BackendKind::Edit {
            super::session_observer::notify_acquisition();
        }
        self.backend.read_with(|slot| {
            let backend = slot.as_open()?;
            Some(self.with_backend_section(backend, true, f))
        })
    }

    /// Calls `f` with a section, under the session lock if the file has an editing session.
    pub(super) fn with_read_section<R>(
        &self,
        f: impl FnOnce(&ReadSection<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.with_open_read_section(f).ok_or(Error::FileClosed)?
    }

    /// Calls `f` with a section, and again with a new section after a SWMR checksum mismatch.
    pub(super) fn try_with_read_section<R>(
        &self,
        mut f: impl FnMut(&ReadSection<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        #[cfg(all(test, feature = "fs"))]
        if self.backend_kind == BackendKind::Edit {
            super::session_observer::notify_acquisition();
        }
        self.backend.read_with(|slot| {
            let Some(backend) = slot.as_open() else {
                return Err(Error::FileClosed);
            };
            match backend {
                #[cfg(feature = "fs")]
                Backend::Swmr(swmr) => swmr.retry_checksum_read(|source, last_attempt| {
                    let source = OpenedSource::from_source(source, self.image_format());
                    f(&self.new_read_section(source, &self.superblock, None, last_attempt))
                }),
                Backend::InMemory(_) | Backend::Streaming(_) | Backend::Edit(_) => {
                    self.with_backend_section(backend, true, &mut f)
                }
            }
        })
    }

    fn with_backend_section<R>(
        &self,
        backend: &Backend,
        last_attempt: bool,
        f: impl FnOnce(&ReadSection<'_>) -> R,
    ) -> R {
        let format = self.image_format();
        match backend {
            Backend::InMemory(bytes) => {
                let source = OpenedSource::from_bytes(bytes.as_slice(), format);
                f(&self.new_read_section(source, &self.superblock, None, last_attempt))
            }
            #[cfg(feature = "std")]
            Backend::Streaming(source) => {
                let source = OpenedSource::from_source(source.as_ref(), format);
                f(&self.new_read_section(source, &self.superblock, None, last_attempt))
            }
            #[cfg(not(feature = "std"))]
            Backend::Streaming(source) => {
                let source = OpenedSource::from_source(source.as_source(), format);
                f(&self.new_read_section(source, &self.superblock, None, last_attempt))
            }
            #[cfg(feature = "fs")]
            Backend::Swmr(source) => {
                let source = OpenedSource::from_source(source.as_ref(), format);
                f(&self.new_read_section(source, &self.superblock, None, last_attempt))
            }
            Backend::Edit(engine) => f(&self.new_read_section(
                engine.opened_source(),
                engine.superblock(),
                Some(engine),
                last_attempt,
            )),
        }
    }

    fn new_read_section<'a>(
        &'a self,
        source: OpenedSource<'a>,
        superblock: &'a Superblock,
        engine: Option<&'a WriteEngine>,
        last_attempt: bool,
    ) -> ReadSection<'a> {
        ReadSection {
            source,
            superblock,
            engine,
            access_mode: self.access_mode,
            sohm_table: self.sohm_table.as_deref(),
            revisions: self.revisions(),
            last_attempt,
        }
    }
}

/// What one read uses of a file: the opened backend, superblock, revisions, and editing session.
pub(super) struct ReadSection<'a> {
    source: OpenedSource<'a>,
    superblock: &'a Superblock,
    engine: Option<&'a WriteEngine>,
    access_mode: AccessMode,
    sohm_table: Option<&'a SohmTable>,
    /// Read under the session lock, if the file has one.
    revisions: Revisions,
    /// Whether a checksum mismatch in this section is final.
    last_attempt: bool,
}

impl<'a> ReadSection<'a> {
    pub(super) const fn source(&self) -> &OpenedSource<'a> {
        &self.source
    }

    pub(super) const fn superblock(&self) -> &'a Superblock {
        self.superblock
    }

    pub(super) const fn engine(&self) -> Option<&'a WriteEngine> {
        self.engine
    }

    pub(super) const fn revisions(&self) -> Revisions {
        self.revisions
    }

    pub(super) const fn is_last_attempt(&self) -> bool {
        self.last_attempt
    }

    pub(super) fn format_widths(&self) -> FormatWidths {
        self.source.format().widths()
    }

    /// Returns the parsers of `header`'s messages, which follow shared messages in this section.
    pub(super) fn messages<'s>(&'s self, header: &'s ObjectHeader) -> HeaderMessages<'s> {
        HeaderMessages::in_section(header, self)
    }

    /// Returns the physical position of the object header at `path`.
    pub(super) fn resolve_path(&self, path: &ObjectPath<'_>) -> Result<u64, Error> {
        let physical = self.source.physical_view();
        Ok(match physical.resident() {
            Some(bytes) => group_v2::resolve_read_path_any_from_bytes(
                bytes,
                self.access_mode,
                self.superblock,
                self.format_widths(),
                path,
            ),
            None => {
                group_v2::resolve_read_path_any(physical, self.access_mode, self.superblock, path)
            }
        }?)
    }

    /// Returns the current root's physical file position.
    pub(super) fn root_address(&self) -> Result<u64, FormatError> {
        self.source
            .address_map()
            .to_physical(self.superblock.root_group_address())
            .map(PhysicalAddress::get)
    }

    /// Returns the parsed target of the child named `name` in the group whose header is at the
    /// physical position `group_address`.
    pub(super) fn find_child(
        &self,
        group_address: u64,
        name: PathComponent<'_>,
    ) -> Result<ChildLookup, FormatError> {
        let k = group_v1::group_leaf_node_k(self.superblock);
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => group_v2::find_child_target_from_bytes(
                bytes,
                self.access_mode,
                group_address,
                self.format_widths(),
                k,
                name,
            ),
            None => group_v2::find_child_target(physical, self.access_mode, group_address, k, name),
        }
    }

    /// Returns one entry per hard link in the group `header` describes, with its stored address.
    pub(super) fn group_children(
        &self,
        header: &ObjectHeader,
        projection: GroupEntryProjection,
    ) -> Result<Vec<GroupEntry>, FormatError> {
        let k = group_v1::group_leaf_node_k(self.superblock);
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => group_v2::resolve_group_entries_from_bytes(
                bytes,
                self.access_mode,
                header,
                self.format_widths(),
                k,
                projection,
            ),
            None => {
                group_v2::resolve_group_entries(physical, self.access_mode, header, k, projection)
            }
        }
    }

    pub(super) fn find_group_link(
        &self,
        header: &ObjectHeader,
        name: &[u8],
    ) -> Result<Option<Link>, FormatError> {
        let k = group_v1::group_leaf_node_k(self.superblock);
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => group_v2::find_group_link_from_bytes(
                bytes,
                self.access_mode,
                header,
                self.format_widths(),
                k,
                name,
            ),
            None => group_v2::find_group_link(physical, self.access_mode, header, k, name),
        }
    }

    pub(super) fn open_dense_link_cursor(
        &self,
        heap_address: RelativeAddress,
        btree_address: RelativeAddress,
        index_kind: DenseLinkIndexKind,
    ) -> Result<DenseGroupLinkCursor, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => DenseGroupLinkCursor::open_from_bytes(
                bytes.stored()?,
                self.access_mode,
                self.format_widths(),
                heap_address,
                btree_address,
                index_kind,
            ),
            None => {
                let stored = physical.stored();
                DenseGroupLinkCursor::open(
                    &stored,
                    self.access_mode,
                    self.format_widths(),
                    heap_address,
                    btree_address,
                    index_kind,
                )
            }
        }
    }

    pub(super) fn next_dense_link(
        &self,
        cursor: &mut DenseGroupLinkCursor,
    ) -> Result<Option<Link>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => cursor.next_link_from_bytes(bytes.stored()?),
            None => {
                let stored = physical.stored();
                cursor.next_link(&stored)
            }
        }
    }

    pub(super) fn next_v1_link(
        &self,
        cursor: &mut V1GroupLinkCursor,
    ) -> Result<Option<Link>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => cursor.next_link_from_bytes(bytes),
            None => cursor.next_link(physical),
        }
    }

    pub(super) fn open_dense_attribute_cursor(
        &self,
        attr_info: &AttributeInfoMessage,
        heap_address: RelativeAddress,
        order: DenseAttributeOrder,
    ) -> Result<DenseAttributeCursor, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => DenseAttributeCursor::open_from_bytes(
                bytes.stored()?,
                self.access_mode,
                self.format_widths(),
                attr_info,
                heap_address,
                order,
            ),
            None => {
                let stored = physical.stored();
                DenseAttributeCursor::open(
                    &stored,
                    self.access_mode,
                    self.format_widths(),
                    attr_info,
                    heap_address,
                    order,
                )
            }
        }
    }

    pub(super) fn next_dense_attribute(
        &self,
        cursor: &mut DenseAttributeCursor,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => cursor.next_attribute_from_bytes(bytes.stored()?, self.sohm_table),
            None => cursor.next_attribute(physical, self.sohm_table),
        }
    }

    pub(super) fn next_back_dense_attribute(
        &self,
        cursor: &mut DenseAttributeCursor,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => cursor.next_back_attribute_from_bytes(bytes.stored()?, self.sohm_table),
            None => cursor.next_back_attribute(physical, self.sohm_table),
        }
    }

    pub(super) fn decode_compact_attribute(
        &self,
        bytes: &[u8],
        header_version: ObjectHeaderVersion,
        shared: bool,
        shared_cache: &mut SharedMessageCache,
    ) -> Result<AttributeMessage, FormatError> {
        let widths = self.format_widths();
        let body = BorrowedBody::object_header_record(bytes, header_version);
        let inner_resolver = SourceResolver::with_resident(
            self.source.physical_view(),
            self.access_mode,
            self.sohm_table,
        )?;
        let resolver = shared_cache.resolver(inner_resolver);
        let resolved_body;
        let attr_body = if shared {
            resolved_body = resolver.resolve_body(body, widths, MessageType::ATTRIBUTE)?;
            resolved_body.as_body()
        } else {
            body
        };
        attribute::decode_attribute(attr_body, AttributeContext::new(widths, &resolver))
    }

    /// Reads the attribute of `header` named `attr_name` from compact or dense storage.
    pub(super) fn find_attribute(
        &self,
        header: &ObjectHeader,
        attr_name: &str,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => attribute::find_attribute_from_bytes(
                bytes.stored()?,
                self.access_mode,
                header,
                self.format_widths(),
                self.sohm_table,
                attr_name,
            ),
            None => attribute::find_attribute(
                physical,
                self.access_mode,
                header,
                self.sohm_table,
                attr_name,
            ),
        }
    }

    /// Reads an object's compact and dense attributes, resolving shared messages.
    pub(super) fn attribute_messages(
        &self,
        header: &ObjectHeader,
    ) -> Result<Vec<AttributeMessage>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => attribute::extract_attributes_full_from_bytes(
                bytes.stored()?,
                self.access_mode,
                header,
                self.format_widths(),
                self.sohm_table,
            ),
            None => attribute::extract_attributes_full(
                physical,
                self.access_mode,
                header,
                self.sohm_table,
            ),
        }
    }

    /// Returns the attributes of `header` whose datatype has an [`AttrValue`] representation.
    pub(super) fn attribute_values(
        &self,
        header: &ObjectHeader,
    ) -> Result<BTreeMap<String, AttrValue>, Error> {
        types::attrs_to_map(
            &self.attribute_messages(header)?,
            &self.source,
            self.format_widths(),
            self.source.address_map(),
        )
    }

    /// Decodes `attr` into an [`AttrValue`], resolving variable-length payloads from this section.
    #[cfg(feature = "provenance")]
    pub(super) fn attribute_value(&self, attr: &AttributeMessage) -> Result<AttrValue, Error> {
        types::attr_to_value(
            attr,
            &self.source,
            self.format_widths(),
            self.source.address_map(),
        )
    }

    pub(super) fn resolve_vlen_payloads(
        &self,
        descriptors: &[VariableLengthDescriptor],
        global_heap_cache: Option<&CachedState<CachedGlobalHeapCollection>>,
        mut visit: impl FnMut(Option<Vec<u8>>),
    ) -> Result<(), FormatError> {
        let reader = SourceReader::new(&self.source);
        let format = ImageFormat::new(self.format_widths(), self.source.address_map());
        match global_heap_cache {
            Some(state) => {
                let mut cache = SharedGlobalHeapCache {
                    state,
                    revision: self.revisions().committed,
                };
                global_heap::visit_descriptor_payloads_cached(
                    &reader,
                    format,
                    descriptors,
                    1,
                    &mut cache,
                    |payload| visit(payload.into_bytes()),
                )
            }
            None => {
                global_heap::visit_descriptor_payloads(&reader, format, descriptors, 1, |payload| {
                    visit(payload.into_bytes())
                })
            }
        }
    }

    /// Reads attributes in name order with checked reconstruction metadata.
    pub(super) fn attribute_reconstruction(
        &self,
        header: &ObjectHeader,
    ) -> Result<AttributeReconstruction, Error> {
        let stored = attribute::extract_stored_attributes(
            self.source.physical_view(),
            self.access_mode,
            header,
            self.sohm_table,
        )?;
        AttributeReconstruction::new(header, stored, self.format_widths().offsets)
    }

    /// Reads the body of the `msg_type` message that `reference`, the body of a shared message,
    /// refers to.
    pub(super) fn shared_message_body(
        &self,
        msg_type: MessageType,
        reference: BorrowedBody<'_>,
    ) -> Result<ResolvedBody<'static>, Error> {
        let reference = reference.decode::<SharedMessageRef>(self.format_widths())?;
        let resolved = SourceResolver::with_resident(
            self.source.physical_view(),
            self.access_mode,
            self.sohm_table,
        )?
        .resolve(reference.value(), msg_type)?;
        Ok(ResolvedBody::Shared(resolved))
    }

    /// Parses the object header at the physical position `address`.
    pub(super) fn parse_header(&self, address: u64) -> Result<ObjectHeader, FormatError> {
        self.parse_header_filtered(address, MessageFilter::All)
    }

    pub(super) fn parse_header_filtered(
        &self,
        address: u64,
        filter: MessageFilter<'_>,
    ) -> Result<ObjectHeader, FormatError> {
        let base = self.source.address_map().effective_base();
        match self.source.resident_bytes() {
            Some(bytes) => object_header::parse_filtered(
                bytes,
                self.access_mode,
                address.to_usize()?,
                self.format_widths(),
                base,
                filter,
            ),
            None => object_header::parse_from_source_filtered(
                &SourceReader::new(&self.source),
                self.access_mode,
                address,
                self.format_widths(),
                base,
                filter,
            ),
        }
    }

    /// Returns the records of the allocated chunks in `index`, with base-relative addresses.
    pub(super) fn chunk_records(
        &self,
        state: &DatasetState,
        index: ChunkIndexLayout,
        chunk_dimensions: &[u64],
    ) -> Result<Vec<ChunkInfo>, Error> {
        // An undefined index address means no storage is allocated yet.
        if index.address().is_none() {
            return Ok(Vec::new());
        }
        let widths = self.format_widths();
        let messages = state.messages_in(self);
        let dataspace = messages.dataspace()?;
        let element_size = messages.datatype()?.element_size_at(widths.offsets)?;
        // The chunk index stores base-relative addresses, in its root and in every internal
        // node, so the walk runs over a view of the file framed at the base. Every address it
        // reports stays in that frame.
        Ok(chunk_index::collect_chunks_for_layout(
            &self.source.physical_view().stored(),
            index,
            chunk_dimensions,
            dataspace,
            NonZeroU64::from(element_size).get(),
            widths,
        )?)
    }

    pub(super) fn read_elements(
        &self,
        spec: &RawReadSpec<'_>,
        cache: &ChunkCache,
    ) -> Result<Vec<u8>, FormatError> {
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => {
                data_read::read_raw_data_cached(bytes.stored()?, spec, self.format_widths(), cache)
            }
            None => data_read::read_raw_data_cached_from_source(
                &physical.stored(),
                spec,
                self.format_widths(),
                cache,
            ),
        }
    }

    pub(super) fn read_region(
        &self,
        region: &ReadRegion<'_>,
        cache: &ChunkCache,
        pass: CachePass,
    ) -> Result<Vec<u8>, FormatError> {
        if region.is_whole() {
            return self.read_elements(region.spec(), cache);
        }
        let physical = self.source.physical_view();
        match physical.resident() {
            Some(bytes) => super::read_region_framed(
                &bytes.stored()?,
                region,
                self.format_widths(),
                cache,
                pass,
            ),
            None => super::read_region_framed(
                &physical.stored(),
                region,
                self.format_widths(),
                cache,
                pass,
            ),
        }
    }

    /// Works out where a handle's object header sits now, with the revisions
    /// that address belongs to.
    ///
    /// One rule, in the order it is written. An address nothing has moved since
    /// still refers to its object, whichever way the handle was opened. That
    /// keeps an in-place append anywhere in the file from making every handle
    /// walk its path again. Past that, a handle opened by `path` looks its
    /// object up, which follows it wherever a commit put it, and one reached by
    /// object reference has no name to look up: `memo` held the only address it
    /// will ever have, and the bytes a relocated header vacates still parse as
    /// the object that left them, so there is nothing left to read.
    ///
    /// The result is labeled with the section's revisions, which are read before
    /// the resolution. In an editing session they match the bytes the section
    /// reads.
    pub(super) fn locate(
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

    /// Returns what [`locate`](Self::locate) returns, unless the handle's creation is staged or
    /// discarded.
    ///
    /// Returns [`Error::NotCommitted`] if the handle's creation is staged, or if `locate` returns
    /// [`FormatError::PathNotFound`] for a path this session has staged, and
    /// [`Error::CreationDiscarded`] if the handle's creation was discarded.
    ///
    /// A handle that has never resolved has the state of its creation checked
    /// *before* the file is read, because a staged creation can sit on a path the
    /// file still holds: a delete and a create in one commit replace the object there
    /// (issue #305), and until that commit runs the old bytes are still
    /// perfectly readable. Reading them would hand the caller the object
    /// their handle was explicitly not opened onto.
    ///
    /// `creation` is `None` for a handle opened onto an object in the file.
    pub(super) fn locate_staged(
        &self,
        path: Option<&ObjectPathBuf>,
        memo: Option<Resolution>,
        creation: Option<CreationId>,
    ) -> Result<Resolution, Error> {
        if let (None, Some(named), Some(creation), Some(engine)) =
            (memo, path, creation, self.engine())
        {
            match engine.creation_state(creation) {
                CreationState::Committed => {}
                CreationState::Discarded => {
                    return Err(Error::CreationDiscarded(named.to_string()));
                }
                CreationState::Staged => return Err(Error::NotCommitted(named.to_string())),
            }
        }
        match self.locate(path, memo) {
            Err(Error::Format(FormatError::PathNotFound(missing))) => {
                match path.and_then(|named| self.staged_object(named)) {
                    Some(_) => Err(Error::NotCommitted(super::reported_path(path))),
                    None => Err(Error::Format(FormatError::PathNotFound(missing))),
                }
            }
            other => other,
        }
    }

    /// Returns what is staged at `path`, or else the header at the address `resolve` returns.
    pub(super) fn find_object(
        &self,
        path: Option<&ObjectPathBuf>,
        resolve: impl FnOnce() -> Result<u64, Error>,
    ) -> Result<FoundObject, Error> {
        if let Some(path) = path {
            if let Some(staged) = self.staged_object(path) {
                return Ok(match staged.target {
                    StagedTarget::Creation { kind, creation } => FoundObject::Staged {
                        kind,
                        creation,
                        path: path.clone(),
                    },
                    StagedTarget::CommittedDatatype(datatype) => {
                        FoundObject::StagedCommittedDatatype {
                            datatype,
                            path: path.clone(),
                        }
                    }
                    StagedTarget::SymbolicLink(_) => {
                        FoundObject::StagedSymbolicLink { path: path.clone() }
                    }
                });
            }
            if let Some(ancestor) = self.staged_symbolic_link_ancestor(path) {
                return Ok(FoundObject::StagedSymbolicLink { path: ancestor });
            }
            if let Some(ancestor) = self.staged_committed_datatype_ancestor(path) {
                return Err(Error::NotAGroup(ancestor.to_string()));
            }
        }
        let address = resolve()?;
        Ok(FoundObject::Stored {
            at: self.revisions().at(address),
            header: self.parse_header(address)?,
        })
    }

    pub(super) fn has_staged_creations(&self) -> bool {
        self.engine().is_some_and(WriteEngine::has_staged_creations)
    }

    pub(super) fn has_staged_edits(&self) -> bool {
        self.engine().is_some_and(WriteEngine::has_staged_edits)
    }

    /// What this session has staged at `path`, if anything. See
    /// [`WriteEngine::staged_object`] for the rule.
    pub(super) fn staged_object(&self, path: &ObjectPathBuf) -> Option<StagedObject> {
        self.engine()?.staged_object(path)
    }

    fn staged_symbolic_link_ancestor(&self, path: &ObjectPathBuf) -> Option<ObjectPathBuf> {
        self.engine()?.staged_symbolic_link_ancestor(path)
    }

    fn staged_committed_datatype_ancestor(&self, path: &ObjectPathBuf) -> Option<ObjectPathBuf> {
        self.engine()?.staged_committed_datatype_ancestor(path)
    }

    /// Returns the metadata of the dataset staged at `path` as `creation`, and `Ok(None)` once a
    /// commit has published it.
    pub(super) fn staged_dataset_view(
        &self,
        path: &ObjectPathBuf,
        creation: CreationId,
    ) -> Result<Option<StagedMeta>, Error> {
        let Some(engine) = self.engine() else {
            return Ok(None);
        };
        match engine.creation_state(creation) {
            CreationState::Committed => Ok(None),
            CreationState::Discarded => Err(Error::CreationDiscarded(path.to_string())),
            CreationState::Staged => Ok(engine.staged_dataset_meta(path)),
        }
    }

    /// The direct children `parent` gains from this session's staged creations.
    pub(super) fn staged_children(&self, parent: &ObjectPathBuf) -> StagedChildren {
        self.engine()
            .map(|engine| engine.staged_children(parent))
            .unwrap_or_default()
    }

    /// Returns the direct staged children of any committed path resolving to `group_address`.
    pub(super) fn staged_children_at(&self, group_address: u64) -> StagedChildren {
        self.engine()
            .map(|engine| {
                engine.staged_children_under_matching_parents(|parent| {
                    self.resolve_path(&parent.as_path()).ok() == Some(group_address)
                })
            })
            .unwrap_or_default()
    }
}

struct SharedGlobalHeapCache<'a> {
    state: &'a CachedState<CachedGlobalHeapCollection>,
    revision: u64,
}

impl GlobalHeapCollectionCache for SharedGlobalHeapCache<'_> {
    fn lookup(
        &self,
        collection: PhysicalAddress,
        index: NonZeroU16,
    ) -> Option<Result<GlobalHeapPayloadRef, FormatError>> {
        self.state.read_with_at(self.revision, |cached| {
            (cached.address() == collection).then(|| cached.lookup(index))
        })?
    }

    fn store(&mut self, collection: CachedGlobalHeapCollection) {
        self.state
            .store_if_current_or_newer(self.revision, collection);
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::__private::ReadAt as _;
    use hdf5_pure_core::AddressRange;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_core::UserblockSize;
    use hdf5_pure_format::__private::HDF5_SIGNATURE;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use hdf5_pure_metadata::__private::PhysicalBytes;
    use rstest::rstest;
    use test_util_hdf5::reader::ReadBackend;

    use super::*;
    use crate::FileBuilder;
    use crate::reader::File;
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    use crate::reader::FileAccessProperties;
    use crate::reader::test_util as reader_test_util;
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    use crate::source::{BytesSource, MetadataCacheConfig};
    use crate::source::{RangeReader as _, Source as _};

    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn opened_readers_establish_original_sources_and_their_effective_context(
        #[case] encoded_base: usize,
        #[case] signature: usize,
        #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("original-source.h5");
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(encoded_base as u64).unwrap());
        builder
            .create_dataset("values")
            .with_data::<i32>(&[9, 8, 7]);
        let original = builder.finish().unwrap();
        let expected = &original[encoded_base..encoded_base + HDF5_SIGNATURE.len()];
        let mut relocated = vec![0; signature];
        relocated.extend_from_slice(&original[encoded_base..]);
        std::fs::write(&path, &relocated).unwrap();
        let file = reader_test_util::open(&path, backend).unwrap();
        file.with_opened_source(|source| {
            assert_opened_views(
                source,
                signature,
                expected,
                matches!(backend, ReadBackend::Bytes),
            );
        });
        file.close().unwrap();
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::userblock(512)]
    fn writable_images_establish_original_sources_from_their_opened_engine(#[case] base: u64) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("opened-image.h5");
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(base).unwrap());
        builder
            .create_dataset("values")
            .with_data::<i32>(&[9, 8, 7]);
        builder.write(&path).unwrap();
        let image = std::fs::read(&path).unwrap();
        let base = usize::try_from(base).unwrap();
        let expected = &image[base..base + HDF5_SIGNATURE.len()];
        let file = File::open_rw(&path).unwrap();
        file.with_opened_source(|source| assert_opened_views(source, base, expected, false));
        file.close().unwrap();
    }

    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn opened_views_borrow_original_bytes_without_allocating(
        #[case] encoded_base: usize,
        #[case] effective_base: usize,
        #[values(false, true)] source_backed: bool,
    ) {
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(encoded_base as u64).unwrap());
        builder
            .create_dataset("values")
            .with_data::<u8>(&vec![17; 1_048_576]);
        let original = builder.finish().unwrap();
        let mut relocated = vec![0; effective_base];
        relocated.extend_from_slice(&original[encoded_base..]);
        let expected = relocated[effective_base..].to_vec();
        let pointer = relocated[effective_base..].as_ptr();
        let file = if source_backed {
            File::from_source_with_options(
                BytesSource::new(relocated),
                FileAccessProperties::new().with_metadata_cache(
                    MetadataCacheConfig::new(expected.len()).with_max_entry_bytes(expected.len()),
                ),
            )
        } else {
            File::from_bytes(relocated)
        }
        .unwrap();
        if source_backed {
            let stats = file.metadata_cache_stats().unwrap();
            assert!(stats.misses() > 0);
            assert_eq!((stats.hits(), stats.entries(), stats.bytes()), (0, 0, 0));
        } else {
            assert_eq!(file.metadata_cache_stats(), None);
        }
        let region = format!("opened_view_{encoded_base}_{effective_base}_{source_backed}");
        let copy_region = format!("{region}_copy");
        let construction_region = format!("{region}_construction");
        let reads_region = format!("{region}_reads");
        let (copy, control) = test_util::allocation::measure(&copy_region, || {
            core::hint::black_box(expected.clone())
        });
        assert_eq!(copy, expected);
        assert!(control.blocks > 0, "{control}");
        assert!(control.bytes >= expected.len() as u64, "{control}");
        drop(copy);
        let range = AddressRange::new(RelativeAddress::new(0), expected.len() as u64).unwrap();
        file.with_opened_source(|source| {
            let ((stored, resident), construction) =
                test_util::allocation::measure(&construction_region, || {
                    let physical = source.physical_view();
                    let resident = physical.resident().map(PhysicalBytes::stored);
                    (physical.stored(), resident)
                });
            assert_eq!(resident.is_none(), source_backed);
            let resident = resident.transpose().unwrap();
            let ((metadata, resident_reads), reads) =
                test_util::allocation::measure(&reads_region, || {
                    (
                        stored.read_range(range),
                        resident.as_ref().map(|resident| {
                            (resident.borrow_range(range), resident.read_range(range))
                        }),
                    )
                });
            let metadata = metadata.unwrap();
            assert_eq!(metadata.as_ref(), expected);
            assert_eq!(metadata.as_ptr(), pointer);
            assert_eq!(metadata.offset(), effective_base as u64);
            assert!(metadata.shared().is_none());
            if let Some((bytes, metadata)) = resident_reads {
                let bytes = bytes.unwrap();
                assert_eq!(bytes, expected);
                assert_eq!(bytes.as_ptr(), pointer);
                let metadata = metadata.unwrap();
                assert_eq!(metadata.as_ref(), expected);
                assert_eq!(metadata.as_ptr(), pointer);
                assert_eq!(metadata.offset(), effective_base as u64);
                assert!(metadata.shared().is_none());
            }
            assert_eq!(
                (
                    construction.blocks,
                    construction.bytes,
                    construction.peak_bytes,
                    construction.live_bytes,
                ),
                (0, 0, 0, 0),
                "{construction}",
            );
            assert_eq!(
                (
                    reads.blocks,
                    reads.bytes,
                    reads.peak_bytes,
                    reads.live_bytes
                ),
                (0, 0, 0, 0),
                "{reads}",
            );
        });
        file.close().unwrap();
    }

    fn assert_opened_views(
        source: &OpenedSource<'_>,
        signature: usize,
        expected: &[u8],
        resident: bool,
    ) {
        assert_eq!(
            source.address_map().effective_base().get(),
            signature as u64
        );
        let physical = source.physical_view();
        let bytes = physical.resident();
        assert_eq!(bytes.is_some(), resident);
        let stored = physical.stored();
        assert_eq!(stored.len(), source.len() - signature as u64);
        let range = AddressRange::new(RelativeAddress::new(0), expected.len() as u64).unwrap();
        let metadata = stored.read_range(range).unwrap();
        assert_eq!(metadata.as_ref(), expected);
        assert_eq!(metadata.offset(), signature as u64);
        if let Some(bytes) = bytes {
            let stored = bytes.stored().unwrap();
            let actual = stored.borrow_range(range).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                actual.as_ptr(),
                source.resident_bytes().unwrap()[signature..].as_ptr()
            );
            let metadata = stored.read_range(range).unwrap();
            assert_eq!(metadata.as_ptr(), actual.as_ptr());
            assert!(metadata.shared().is_none());
        }
    }
}
