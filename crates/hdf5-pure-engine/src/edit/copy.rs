//! Object-tree copies, source reads, and reference screening for staged edits.

use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::{AddressRange, PhysicalAddress};
use hdf5_pure_format::__private as datatype;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::ChunkedGeometry;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutBody;
use hdf5_pure_format::__private::DataLayoutInspection;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::InlineAttributeFields;
use hdf5_pure_format::__private::LayoutVersion;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessageView;
use hdf5_pure_format::__private::LinkProjectionError;
use hdf5_pure_format::__private::LinkTargetView;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::SharedLocation;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::{AttributeContext, DecodeFrame, DecodePrefix};
use hdf5_pure_metadata::__private::Expansion;
use hdf5_pure_metadata::__private::GraphObject;
use hdf5_pure_metadata::__private::HardLink;
use hdf5_pure_metadata::__private::ObjectGraph;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::ObjectTree;
use hdf5_pure_metadata::__private::TraversalBudget;
use hdf5_pure_metadata::__private::chunk_index;
use hdf5_pure_metadata::__private::shared_message::{ResolvedBody, SourceResolver};
use hdf5_pure_space::__private::AllocationClass;

use super::attributes::{self, DenseAttrSet};
use super::dataset::{self, ChunkGeometry};
use super::group;
use super::group_links;
use super::object_header::reference_count::HeaderCountError;
use super::object_header::{OhRegion, RegionRecord, TimestampUpdate};
use super::staging::StagedOp;
use super::{InvalidatedAddresses, WriteEngine};
use crate::chunked_read;
use crate::chunked_write::{ChunkMeta, ChunkProvider};
use crate::error::{Error, FormatError};
use crate::libver::WritableTarget;
use crate::object_path::ObjectPathBuf;
use crate::source::{OpenedSource, OriginalSource, Source};

pub(super) mod datatype_users;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "std")]
mod native_crosschecks;

impl WriteEngine {
    /// Stages a deep copy of a committed object for the next [`commit`](Self::commit).
    ///
    /// The source is read during the commit. The destination must be available, and the
    /// source subtree must use storage the editor can reproduce and reach each object through
    /// one hard link.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps either path.
    pub fn copy(&mut self, src: &ObjectPathBuf, dst: &ObjectPathBuf) -> Result<(), Error> {
        self.refuse_if_claimed(src)?;
        self.refuse_if_claimed(dst)?;
        self.staged
            .push(StagedOp::CopyObject(src.clone(), dst.clone()));
        Ok(())
    }

    /// Reads a source subtree into an owned [`CopyTree`] for cross-file staging.
    ///
    /// Resolves `src` against `superblock` under `access_mode` and verifies that every object in
    /// the subtree can be reproduced in another file. Runs without locking the destination engine,
    /// so the caller can read a buffered, streaming, or read-write `source` (including the
    /// destination file itself) before locking the destination to call
    /// [`stage_copy_from`](Self::stage_copy_from).
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `source` has a userblock (nonzero base address) or
    /// widths that differ from `destination_widths`, if `src` or `dst` is empty, if traversing the
    /// source subtree reaches one object through more than one hard link, or if the subtree uses
    /// storage that cannot be reproduced in another file. Returns [`Error::TraversalLimitExceeded`]
    /// if traversing the source subtree exceeds the copy traversal limit. Propagates
    /// path-resolution, read, and parse errors.
    pub(crate) fn prepare_copy_from(
        destination_widths: FormatWidths,
        source: &OpenedSource<'_>,
        superblock: &Superblock,
        access_mode: AccessMode,
        src: &ObjectPathBuf,
        dst: &ObjectPathBuf,
    ) -> Result<CopyTree, Error> {
        let source_widths = source.format().widths();
        require_copy_widths(destination_widths, source_widths)?;
        if !source.address_map().effective_base().is_zero() {
            return Err(Error::EditUnsupported(
                "cross-file copy requires the source file to have no userblock (base address 0)",
            ));
        }

        if src.is_empty() {
            return Err(Error::EditUnsupported("cannot copy the root group"));
        }
        if dst.is_empty() {
            return Err(Error::EditUnsupported("copy destination path is empty"));
        }

        let physical = source.physical_view();
        let src_addr = match physical.resident() {
            Some(bytes) => hdf5_pure_metadata::__private::group::v2::resolve_path_any_from_bytes(
                bytes,
                access_mode,
                superblock,
                source_widths,
                &src.as_path(),
            )?,
            None => hdf5_pure_metadata::__private::group::v2::resolve_path_any(
                physical,
                access_mode,
                superblock,
                &src.as_path(),
            )?,
        };
        Self::read_copy_subtree(
            source,
            access_mode,
            ObjectId::new(PhysicalAddress::new(src_addr)),
            SharedCopyMode::RejectForeign,
            source_widths,
        )
    }

    /// Stages a prepared [`CopyTree`] at `dst` for the next [`commit`](Self::commit).
    ///
    /// [`commit`](Self::commit) checks destination collisions and parent groups before
    /// publication.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `dst` is the root or if a live buffered appender
    /// overlaps `dst`.
    pub(crate) fn stage_copy_from(
        &mut self,
        dst: ObjectPathBuf,
        tree: CopyTree,
    ) -> Result<(), Error> {
        if dst.is_empty() {
            return Err(Error::EditUnsupported("copy destination path is empty"));
        }
        self.refuse_if_claimed(&dst)?;
        self.staged.push(StagedOp::CopyObjectFrom(dst, tree));
        Ok(())
    }

    /// Parses an object header and attribute storage for copying.
    ///
    /// Dense attributes are read into an owned set for replacement storage. Keeps every Link
    /// message in the retained header records, and records the byte offset of each hard link's
    /// address field and of a contiguous dataset's data address within them. Parses continuation
    /// fields at `widths` and clears [`MessageFlags::SHAREABLE`] on retained records. Under
    /// [`SharedCopyMode::InlineSharedHeap`], it resolves shared-heap messages and shared-heap
    /// attribute fields using the optional shared-message table, keeps committed datatype
    /// references, and reads dense attributes with that table. Under
    /// [`SharedCopyMode::RejectForeign`], it rejects shared messages, shared attribute fields, and
    /// datatypes holding file addresses. Screens reference datatypes before copying attribute
    /// values when offsets are narrower than eight bytes.
    ///
    /// The layout version 3 and 4 fields are defined in "The Data Layout Message" of the
    /// [format specification, version 4.0][layout]. The Link Info version 0 fields are defined
    /// in "The Link Info Message" of the [same specification][links].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the source uses external storage, an unsupported
    /// layout, dense link storage, or a Link message the editor cannot reproduce, if a message is
    /// disallowed under `shared_mode`, if a resolved body exceeds the message limit, or if an
    /// attribute holds a committed dataspace reference, if a dataset header contains Link messages,
    /// or if the object is neither a dataset nor a group. Returns
    /// [`FormatError::ReferenceWidthUnsupported`] for reference-bearing datatypes at two- or
    /// four-byte offset widths. Propagates metadata, attribute, resolver, and Link message read,
    /// parse, and storage-planning errors.
    ///
    /// [layout]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
    /// [links]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
    pub(super) fn read_object(
        src: &(impl OriginalSource + ?Sized),
        access_mode: AccessMode,
        addr: ObjectId,
        widths: FormatWidths,
        shared_mode: SharedCopyMode<'_>,
    ) -> Result<ObjModel, Error> {
        let base = src.address_map();
        let region = Self::gather_oh_messages(src, addr.header_address(), base, widths)?;

        reject_external_storage(&region)?;

        let mut dense = false;
        let mut p = 0;
        while let Some((msg_type, body, body_end)) = region.next_message(p)? {
            if msg_type == MessageType::ATTRIBUTE_INFO {
                let ai = hdf5_pure_format::__private::AttributeInfoMessage::decode_prefix(
                    &region[body..body_end],
                    widths.offsets,
                )?
                .into_value();
                if ai.fractal_heap_address().is_some() {
                    dense = true;
                }
            }
            p = body_end;
        }

        let resolver =
            SourceResolver::new(src.physical_view(), access_mode, shared_mode.shared_table());

        let mut layout: Option<(usize, usize)> = None; // (body offset in kept, body size)
        let mut has_link_info = false;
        let mut has_links = false;
        let mut links = Vec::new();
        let mut kept = region.empty_like();

        let mut p = 0;
        while let Some(record) = region.next_record(p)? {
            let msg_type = record.msg_type();
            let flags = record.flags();
            let creation_index = record.creation_index().unwrap_or(0);
            let body = record.body();

            if dense
                && matches!(
                    msg_type,
                    MessageType::ATTRIBUTE_INFO | MessageType::ATTRIBUTE
                )
            {
                // Use the rebuilt heap as the object's only attribute storage.
                p = record.body_range().end;
                continue;
            }

            if flags.is_shared() {
                match shared_mode {
                    SharedCopyMode::RejectForeign => {
                        kept.push_raw_record(
                            msg_type,
                            flags.difference(MessageFlags::SHAREABLE),
                            creation_index,
                            body,
                        )?;
                    }
                    SharedCopyMode::InlineSharedHeap(_) => {
                        push_resolved_shared_record(
                            &mut kept,
                            &record,
                            creation_index,
                            widths,
                            &resolver,
                        )?;
                    }
                }
                p = record.body_range().end;
                continue;
            }

            // Clearing `MessageFlags::SHAREABLE` matches `H5O__copy_header_real` in `H5Ocopy.c`,
            // release 2.2.0: the copied object is not indexed in the source shared-message table.
            let copied_flags = flags.difference(MessageFlags::SHAREABLE);
            match msg_type {
                MessageType::ATTRIBUTE => match shared_mode {
                    SharedCopyMode::RejectForeign => {
                        kept.push_raw_record(msg_type, copied_flags, creation_index, body)?;
                    }
                    SharedCopyMode::InlineSharedHeap(_) => {
                        push_inlined_attribute_record(
                            &mut kept,
                            copied_flags,
                            creation_index,
                            body,
                            widths,
                            &resolver,
                        )?;
                    }
                },
                MessageType::LINK_INFO => {
                    has_link_info = true;
                    let info = LinkInfoMessage::decode_prefix(body, widths.offsets)?.into_value();
                    if info.fractal_heap_address().is_some() {
                        return Err(Error::EditUnsupported(
                            "a group uses dense (fractal-heap) link storage (not supported in place yet)",
                        ));
                    }
                    kept.push_raw_record(msg_type, copied_flags, creation_index, body)?;
                }
                MessageType::LINK => {
                    has_links = true;
                    let wire = LinkMessageView::decode_frame(body, widths.offsets)
                        .map_err(group_links::storage_error)?;
                    kept.push_raw_record(msg_type, copied_flags, creation_index, body)?;
                    match wire.target() {
                        LinkTargetView::Hard {
                            object_header_address,
                            ..
                        } => {
                            // `LinkMessageView::decode_frame` rejects trailing bytes, so the
                            // address ends the body.
                            links.push(CopyLink {
                                addr_off: kept.len() - usize::from(widths.offsets.get()),
                                target: object_header_address,
                            });
                        }
                        LinkTargetView::Soft { .. } | LinkTargetView::External { .. } => {}
                        LinkTargetView::UserDefined { kind, .. } => {
                            return Err(group_links::storage_error(
                                LinkProjectionError::UnsupportedKind(kind),
                            ));
                        }
                    }
                }
                MessageType::DATA_LAYOUT => {
                    // Locate the data-address patch within the retained records.
                    kept.push_raw_record(msg_type, copied_flags, creation_index, body)?;
                    layout = Some((kept.len() - body.len(), body.len()));
                }
                _ => {
                    kept.push_raw_record(msg_type, copied_flags, creation_index, body)?;
                }
            }
            p = record.body_range().end;
        }

        if matches!(shared_mode, SharedCopyMode::RejectForeign) {
            reject_foreign_addresses(&kept)?;
        }
        require_copy_reference_widths(src, access_mode, &kept, shared_mode.shared_table())?;

        // Read dense attributes into owned messages and check that they can be serialized.
        let dense_attrs = if dense {
            let stored = attributes::read_object_attrs(
                src,
                access_mode,
                addr.header_address().get(),
                widths,
                shared_mode.shared_table(),
                |datatype| crate::attribute_request::require_reference_width(widths, datatype),
            )?;
            let set = attributes::dense_attr_set(&region, stored)?;
            DenseAttrSet::new(widths, set.attrs, set.creation, [])?
        } else {
            DenseAttrSet::default()
        };

        if let Some((lbody, lsize)) = layout {
            if has_links {
                return Err(Error::EditUnsupported(
                    "a dataset header holds link messages",
                ));
            }
            if lsize < 2 {
                return Err(Error::EditUnsupported("malformed data layout"));
            }
            let version = kept[lbody];
            if !(version == 3 || version == 4) {
                return Err(Error::EditUnsupported(
                    "an unsupported data-layout version cannot be copied in place yet",
                ));
            }
            let class = kept[lbody + 1];
            match class {
                0 => Ok(ObjModel::DatasetVerbatim {
                    region: kept,
                    dense_attrs,
                }),
                1 => {
                    let layout = DataLayout::decode_prefix(&kept[lbody..lbody + lsize], widths)?
                        .into_value()
                        .into_layout();
                    let DataLayout::Contiguous {
                        address,
                        size: data_size,
                    } = layout
                    else {
                        return Err(FormatError::Internal(
                            "a contiguous layout has another class".into(),
                        )
                        .into());
                    };
                    let data_addr =
                        address.unwrap_or_else(|| RelativeAddress::undefined(widths.offsets));
                    Ok(ObjModel::DatasetContiguous {
                        region: kept,
                        addr_off: lbody + 2,
                        data_addr,
                        data_size,
                        dense_attrs,
                    })
                }
                // Read stored chunks once the source is accepted as a tree, and rebuild their
                // index on write.
                2 => Ok(ObjModel::DatasetChunked {
                    region: kept,
                    dense_attrs,
                }),
                _ => Err(Error::EditUnsupported(
                    "an unsupported data-layout class cannot be copied in place yet",
                )),
            }
        } else if has_link_info {
            // Include the Group Info message required by subsequent link edits.
            group::ensure_group_info(&mut kept)?;
            Ok(ObjModel::Group {
                region: kept,
                links,
                dense_attrs,
            })
        } else {
            Err(Error::EditUnsupported(
                "an object is neither a contiguous/compact dataset nor a group",
            ))
        }
    }

    /// Captures a copyable object subtree in an owned [`CopyTree`].
    ///
    /// Preserves stored chunk bytes and filter masks. Under [`SharedCopyMode::InlineSharedHeap`],
    /// the reader writes shared-heap messages and shared-heap attribute fields inline while keeping
    /// committed datatype references. Under [`SharedCopyMode::RejectForeign`], it rejects shared
    /// messages, shared attribute fields, and references into the source file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the source reaches one object through more than one
    /// hard link, if a message is disallowed under `shared_mode`, if a resolved body exceeds the
    /// message limit, if an attribute holds a committed dataspace reference, or if the editor
    /// cannot reproduce the source storage, and [`Error::TraversalLimitExceeded`] if the source
    /// holds more objects or hard links than a copy reads. Propagates metadata, resolver, and
    /// payload read or parse errors.
    pub(super) fn read_copy_subtree(
        src: &OpenedSource<'_>,
        access_mode: AccessMode,
        addr: ObjectId,
        shared_mode: SharedCopyMode<'_>,
        widths: FormatWidths,
    ) -> Result<CopyTree, Error> {
        CopyReader {
            src: *src,
            access_mode,
            shared_mode,
            widths,
        }
        .read(COPY_BUDGET, addr)
    }

    /// Writes an owned copy subtree and returns its root object identity.
    ///
    pub(super) fn write_copy_subtree(
        &mut self,
        tree: &CopyTree,
        timestamp_update: TimestampUpdate,
    ) -> Result<ObjectId, Error> {
        let root = tree.emit(self, timestamp_update)?;
        Ok(ObjectId::resolve(self.context.address_map(), root)?)
    }
}

/// A source object's retained header records, child links, and storage locations.
///
/// Dense attributes are parsed into a separate owned set. Their Attribute Info and inline
/// Attribute records are excluded from the retained region for replacement storage.
pub(super) enum ObjModel {
    /// A compact dataset with its element bytes retained in the header region.
    DatasetVerbatim {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
    /// A contiguous dataset with its source data address and size.
    DatasetContiguous {
        region: OhRegion,
        /// The data address field's byte offset within `region`.
        addr_off: usize,
        data_addr: RelativeAddress,
        data_size: u64,
        dense_attrs: DenseAttrSet,
    },
    /// A chunked dataset whose payloads are read by [`WriteEngine::read_copy_subtree`].
    DatasetChunked {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
    /// A group with its Link messages in `region`.
    Group {
        region: OhRegion,
        /// The hard links in `region`, each with the stored address of its target in the source.
        links: Vec<CopyLink<RelativeAddress>>,
        dense_attrs: DenseAttrSet,
    },
}

/// An owned subtree prepared by [`WriteEngine::read_copy_subtree`].
///
/// Holds the header records, element bytes, and dense attributes of every object in the subtree,
/// which [`WriteEngine::write_copy_subtree`] writes. The source buffer can be released after
/// preparation.
///
/// The objects below the root are [`CopyNode`]s in one list, and a group's links target them by
/// [`CopyNodeId`], so a tree of any depth is checked, written, and dropped in constant stack
/// space.
pub(crate) struct CopyTree {
    /// Every node below the root, each after the nodes its links target.
    descendants: Vec<CopyNode>,
    root: CopyNode,
}

impl CopyTree {
    /// Screens copied datatypes, dense attributes, chunked storage, and data layout message
    /// versions against `target`, resolving shared records and fields through `shared_table`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if a datatype or layout exceeds the target
    /// ceiling, or [`FormatError::UnsupportedSohmReference`] if a retained datatype or attribute
    /// holds a shared-heap reference and `shared_table` is `None`. Returns
    /// [`Error::EditUnsupported`] if a data layout message is empty, and
    /// [`FormatError::InvalidLayoutVersion`] if its version is neither 3 nor 4. Propagates
    /// source-read, header-record, resolver, and datatype-parsing errors.
    pub(super) fn check_libver(
        &self,
        source: &(impl OriginalSource + ?Sized),
        target: WritableTarget,
        shared_table: Option<&SohmTable>,
    ) -> Result<(), Error> {
        for node in core::iter::once(&self.root).chain(&self.descendants) {
            if matches!(node, CopyNode::DatasetChunked { .. }) {
                target.require_chunked_storage()?;
            }
            let region = node.region();
            let layout = region.v2_layout().ok_or_else(|| {
                FormatError::Internal("copied object header must use version 2".into())
            })?;
            let resolver =
                SourceResolver::new(source.physical_view(), AccessMode::ReadWrite, shared_table);
            let mut position = 0;
            while let Some(record) = layout
                .next_message(region, position)
                .map_err(super::object_header::record_error)?
            {
                if let Some(datatype) = decode_record_datatype(
                    record.flags().is_shared(),
                    record.msg_type(),
                    record.body_with_origin(),
                    region.widths(),
                    &resolver,
                )? {
                    target.require_datatypes([&datatype])?;
                } else if record.msg_type() == MessageType::DATA_LAYOUT {
                    let &[version, ..] = record.body() else {
                        return Err(Error::EditUnsupported("malformed data layout"));
                    };
                    target.require_layout_version(LayoutVersion::try_from(version)?)?;
                }
                position = record.body_range().end;
            }
            for attribute in node.dense_attrs().attrs() {
                target.require_datatypes([&attribute.datatype])?;
            }
        }
        Ok(())
    }

    /// Screens retained headers and dense attributes at the copy's source widths.
    ///
    /// Counts committed-datatype uses with the root header's retained source widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a retained record is shared, a datatype contains
    /// variable-length values or references, or the committed-datatype inventory is incomplete
    /// or nonempty. Propagates header-record, datatype, attribute, and inventory errors.
    pub(in crate::edit) fn require_foreign_datatype_users_absent(&self) -> Result<(), Error> {
        let Self { descendants, root } = self;
        for node in core::iter::once(root).chain(descendants) {
            reject_foreign_addresses(node.region())?;
            reject_foreign_dense_attrs(node.dense_attrs().attrs())?;
        }
        let Some(users) = self.datatype_users(root.region().widths())? else {
            return Err(Error::EditUnsupported(
                "a foreign copy has an incomplete datatype inventory",
            ));
        };
        if users.users().next().is_some() {
            return Err(Error::EditUnsupported(
                "a foreign copy retains a committed datatype",
            ));
        }
        Ok(())
    }

    /// Returns whether any object of the copy has dense attribute storage.
    #[cfg(test)]
    pub(super) fn has_dense_attributes(&self) -> bool {
        core::iter::once(&self.root)
            .chain(&self.descendants)
            .any(|node| !node.dense_attrs().is_empty())
    }

    /// Places descendants before their parents and returns the copied root's stored address.
    ///
    /// Derives destination counts before placement, with one reference for the copied root.
    /// The caller publishes the returned root after successful placement.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] for invalid destination topology, or errors from
    /// [`CopyNode::emit`]. Earlier nodes may have been placed before an error.
    fn emit(
        &self,
        engine: &mut WriteEngine,
        timestamp_update: TimestampUpdate,
    ) -> Result<RelativeAddress, Error> {
        let counts = self.fresh_counts()?;
        let mut written = Vec::with_capacity(self.descendants.len());
        for (node, count) in self.descendants.iter().zip(counts) {
            written.push(node.emit(engine, &written, count, timestamp_update)?);
        }
        self.root.emit(
            engine,
            &written,
            FreshCopyCount(NonZeroU32::MIN),
            timestamp_update,
        )
    }

    /// Counts hard links within the copy for every descendant in stored order.
    ///
    /// Excludes the root, whose destination count is one. Uses destination links without reading
    /// source counts.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a link targets a missing descendant, a descendant has
    /// zero incoming links, or a destination count exceeds [`u32::MAX`].
    fn fresh_counts(&self) -> Result<Vec<FreshCopyCount>, Error> {
        let mut counts = vec![0_u32; self.descendants.len()];
        for node in self.descendants.iter().chain([&self.root]) {
            for link in node.links() {
                let count = counts.get_mut(link.target.index()).ok_or_else(|| {
                    FormatError::Internal("a copied link has no destination object".into())
                })?;
                *count = count.checked_add(1).ok_or_else(|| {
                    FormatError::Internal("a copied object's destination count overflows".into())
                })?;
            }
        }
        counts
            .into_iter()
            .map(|count| {
                NonZeroU32::new(count).map(FreshCopyCount).ok_or_else(|| {
                    FormatError::Internal("a copied descendant has no destination link".into())
                        .into()
                })
            })
            .collect()
    }

    /// Returns the nodes depth first, each group before its targets and the targets in link
    /// order.
    fn preorder(&self) -> impl Iterator<Item = &CopyNode> {
        let mut stack = vec![&self.root];
        core::iter::from_fn(move || {
            let node = stack.pop()?;
            stack.extend(node.links().iter().rev().map(|link| self.node(link.target)));
            Some(node)
        })
    }

    fn node(&self, id: CopyNodeId) -> &CopyNode {
        // `CopyTreeBuilder` asserts that each link targets a node it stored before, every
        // identifier is the index `push` stored a node at, and the builder never removes a node.
        &self.descendants[id.index()]
    }
}

/// Collects the nodes below the root of a [`CopyTree`].
#[derive(Default)]
pub(super) struct CopyTreeBuilder {
    nodes: Vec<CopyNode>,
}

impl CopyTreeBuilder {
    /// Stores `node` below the root and returns its identifier.
    ///
    /// # Panics
    ///
    /// Panics if a link of `node` targets a node this builder does not store.
    pub(super) fn push(&mut self, node: CopyNode) -> CopyNodeId {
        self.assert_links_stored(&node);
        self.nodes.push(node);
        CopyNodeId(self.nodes.len() - 1)
    }

    /// Returns the tree with `root` above the stored nodes.
    ///
    /// # Panics
    ///
    /// Panics if a link of `root` targets a node this builder does not store.
    pub(super) fn finish(self, root: CopyNode) -> CopyTree {
        self.assert_links_stored(&root);
        CopyTree {
            descendants: self.nodes,
            root,
        }
    }

    fn assert_links_stored(&self, node: &CopyNode) {
        assert!(
            node.links()
                .iter()
                .all(|link| link.target.index() < self.nodes.len()),
            "a copied group links an object the builder does not hold yet"
        );
    }
}

/// The index of a node among the descendants of a [`CopyTree`].
#[derive(Clone, Copy, Debug)]
pub(super) struct CopyNodeId(usize);

impl CopyNodeId {
    fn index(self) -> usize {
        self.0
    }
}

/// A positive count for a fresh destination object.
///
/// The copied root has one reference. Descendant counts equal the number of hard links to them
/// within the destination subtree.
struct FreshCopyCount(NonZeroU32);

impl FreshCopyCount {
    /// Sets the count in the destination's owned header records.
    ///
    /// Updates an existing count message or inserts a missing one when the destination count
    /// differs from the parsed or implicit count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for repeated, shared, or unsupported count messages, and
    /// [`Error::Format`] for invalid record framing or count update geometry.
    fn apply(self, region: &mut OhRegion) -> Result<(), Error> {
        region
            .reference_count_mut()
            .and_then(|projection| projection.set(self.0.get()))
            .map_err(|error| match error {
                HeaderCountError::Ambiguous => {
                    Error::EditUnsupported("a copied object has repeated reference-count messages")
                }
                HeaderCountError::Unsupported(_) => Error::EditUnsupported(
                    "a copied object has an unsupported reference-count message",
                ),
                HeaderCountError::Framing(error) => error.into(),
            })
    }
}

/// An object of a [`CopyTree`], with the header records and data the writer needs to copy it.
pub(super) enum CopyNode {
    /// Stored chunks with checked geometry and their verbatim filter-pipeline message.
    ///
    /// The copy writer rebuilds the index and layout while preserving payload bytes, sizes, and
    /// filter masks. Dense attributes are written into separate replacement storage.
    DatasetChunked {
        region: OhRegion,
        geometry: dataset::ChunkGeometry,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<Vec<u8>>,
        meta: Vec<ChunkMeta>,
        chunk_bytes: Vec<Vec<u8>>,
        dense_attrs: DenseAttrSet,
    },
    /// A contiguous dataset with optional allocated element storage.
    DatasetContiguous {
        region: OhRegion,
        /// The data address field's byte offset within `region`.
        addr_off: usize,
        /// The allocated data bytes, or `None` to preserve an undefined data address.
        data: Option<Vec<u8>>,
        dense_attrs: DenseAttrSet,
    },
    /// A compact dataset header with inline values and separately rebuilt dense attributes.
    DatasetVerbatim {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
    /// A group whose hard links target other nodes of the tree.
    Group {
        region: OhRegion,
        links: Vec<CopyLink<CopyNodeId>>,
        dense_attrs: DenseAttrSet,
    },
}

impl CopyNode {
    /// Places one copied object with references to the previously written descendants.
    ///
    /// Checks the retained region's widths against the destination before placement. Rebuilds a
    /// chunked layout from borrowed records using the retained geometry and finalizes dense
    /// attribute storage separately. Applies `count` to the owned header before serialization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the source and destination widths differ or a count
    /// message is repeated, shared, or unsupported. Returns [`FormatError::Internal`] if a child
    /// address is missing. Propagates errors from count projection, address patching, header
    /// encoding, dense attribute planning, and placement.
    fn emit(
        &self,
        engine: &mut WriteEngine,
        written: &[RelativeAddress],
        count: FreshCopyCount,
        timestamp_update: TimestampUpdate,
    ) -> Result<RelativeAddress, Error> {
        let widths = engine.context.widths();
        require_copy_widths(widths, self.region().widths())?;
        let mut region = match self {
            Self::DatasetContiguous {
                addr_off,
                data: Some(data),
                ..
            } => {
                let mut region = self.region().clone();
                let physical = engine.alloc_or_append_typed(data, AllocationClass::Raw)?;
                let address = engine
                    .context
                    .address_map()
                    .to_stored(PhysicalAddress::new(physical))?;
                hdf5_pure_format::__private::write_stored_address_at(
                    region.bytes_mut(),
                    *addr_off,
                    address,
                    widths.offsets,
                )?;
                region
            }
            Self::DatasetChunked {
                geometry,
                flags,
                pipeline_message,
                meta,
                chunk_bytes,
                ..
            } => {
                let layout = engine.place_verbatim_chunks(
                    geometry,
                    *flags,
                    pipeline_message.as_deref(),
                    meta,
                    &SliceChunkProvider {
                        chunks: chunk_bytes,
                    },
                )?;
                dataset::replace_layout_message(self.region(), layout.as_prepared())?
            }
            Self::Group { links, .. } => {
                let mut region = self.region().clone();
                for CopyLink { addr_off, target } in links {
                    let child = written.get(target.index()).copied().ok_or_else(|| {
                        FormatError::Internal(
                            "a copied group links an object that is not yet written".into(),
                        )
                    })?;
                    hdf5_pure_format::__private::write_stored_address_at(
                        region.bytes_mut(),
                        *addr_off,
                        child,
                        widths.offsets,
                    )?;
                }
                region
            }
            _ => self.region().clone(),
        };
        count.apply(&mut region)?;
        if let Some(plan) = self.dense_attrs().clone().into_plan()? {
            region.push_message(engine.place_dense_attrs(plan)?, MessageFlags::NONE, 0)?;
        }
        let header = super::object_header::build_v2_object_header_continuation_capable(
            &region,
            timestamp_update,
        )?;
        let address = engine.place_sector_aligned_object_header(&header)?;
        Ok(engine
            .context
            .address_map()
            .to_stored(address.header_address())?)
    }

    /// Returns the header records the copy keeps, without the Attribute Info and Attribute
    /// messages of dense attribute storage.
    fn region(&self) -> &OhRegion {
        match self {
            Self::DatasetChunked { region, .. }
            | Self::DatasetContiguous { region, .. }
            | Self::DatasetVerbatim { region, .. }
            | Self::Group { region, .. } => region,
        }
    }

    /// Returns the retained dense-attribute messages and their prepared geometry.
    fn dense_attrs(&self) -> &DenseAttrSet {
        match self {
            Self::DatasetChunked { dense_attrs, .. }
            | Self::DatasetContiguous { dense_attrs, .. }
            | Self::DatasetVerbatim { dense_attrs, .. }
            | Self::Group { dense_attrs, .. } => dense_attrs,
        }
    }

    /// Returns the hard links of a group, or an empty slice for a dataset.
    fn links(&self) -> &[CopyLink<CopyNodeId>] {
        match self {
            Self::DatasetChunked { .. }
            | Self::DatasetContiguous { .. }
            | Self::DatasetVerbatim { .. } => &[],
            Self::Group { links, .. } => links,
        }
    }

    /// Checks the references of this node against the addresses the commit invalidates.
    ///
    /// [`screen_copied_references`] calls this for every node of a tree.
    ///
    /// # Errors
    ///
    /// Returns the errors [`screen_copied_references`] documents.
    fn screen_references(
        &self,
        resolver: &impl SharedResolver,
        widths: FormatWidths,
        invalidated: &InvalidatedAddresses,
    ) -> Result<(), Error> {
        for attr in self.dense_attrs().attrs() {
            super::screen_resolved_references(&attr.datatype, &attr.raw_data, invalidated)?;
        }

        // Read the element datatype, compact data, and inline attributes in one record traversal.
        let region = self.region();
        let mut element_dt: Option<Datatype> = None;
        let mut compact: Option<Vec<u8>> = None;
        let mut p = 0;
        while let Some(record) = region.next_record(p)? {
            let shared = record.flags().is_shared();
            match record.msg_type() {
                MessageType::DATATYPE => {
                    // Resolve a committed datatype before parsing its encoding.
                    let committed;
                    let body = if shared {
                        committed = resolver
                            .resolve_body(record.body_with_origin(), widths, MessageType::DATATYPE)
                            .map_err(|source| Error::CopyScreenUnreadable {
                                message: MessageType::DATATYPE,
                                source,
                            })?;
                        committed.as_body()
                    } else {
                        record.body_with_origin()
                    };
                    let dt = body
                        .decode::<read::Datatype>(())?
                        .into_value()
                        .into_datatype();
                    element_dt = Some(dt);
                }
                MessageType::DATA_LAYOUT => {
                    if let Ok(DataLayoutBody::Complete(decoded)) =
                        DataLayout::inspect_body(record.body_with_origin(), widths)
                        && let DataLayout::Compact { data } = decoded.into_value().into_layout()
                    {
                        compact = Some(data);
                    }
                }
                MessageType::ATTRIBUTE => {
                    // Shared attribute records require resolving the whole message before screening.
                    if shared {
                        return Err(Error::EditUnsupported(
                            "a copy in this commit carries a shared (SOHM) attribute message, whose \
                             elements cannot be screened against the same commit's deletions; use \
                             separate commits",
                        ));
                    }
                    // Resolve the attribute's shared datatype and dataspace fields before screening.
                    let attr = hdf5_pure_metadata::__private::attribute::decode_attribute(
                        record.body_with_origin(),
                        AttributeContext::new(widths, resolver),
                    )
                    .map_err(|source| Error::CopyScreenUnreadable {
                        message: MessageType::ATTRIBUTE,
                        source,
                    })?;
                    super::screen_resolved_references(&attr.datatype, &attr.raw_data, invalidated)?;
                }
                _ => {}
            }
            p = record.body_range().end;
        }

        match self {
            // A declared reference requires readable compact element bytes.
            Self::DatasetVerbatim { .. } => match (&element_dt, &compact) {
                (Some(dt), Some(data)) => {
                    super::screen_resolved_references(dt, data, invalidated)?;
                }
                (Some(dt), None) if datatype::datatype_holds_object_address(dt) => {
                    return Err(Error::EditUnsupported(
                        "a compact object-reference dataset's elements could not be read to screen \
                         them against this commit's deletions; use separate commits",
                    ));
                }
                _ => {}
            },
            Self::DatasetContiguous { data, .. } => {
                // Skip unallocated storage before rejecting unsupported reference encodings.
                if let (Some(dt), Some(data)) = (&element_dt, data) {
                    super::screen_resolved_references(dt, data, invalidated)?;
                }
            }
            // Stored chunks are copied without decoding their element values.
            Self::DatasetChunked { .. } => {
                if element_dt
                    .as_ref()
                    .is_some_and(datatype::datatype_holds_object_address)
                {
                    return Err(Error::EditUnsupported(
                        "a chunked object-reference dataset cannot be copied in a commit that also \
                         deletes objects: its addresses live inside chunks this path does not \
                         decode; use separate commits",
                    ));
                }
            }
            Self::Group { .. } => {}
        }
        Ok(())
    }
}

/// A hard link of a copied group: the byte offset of its address field and its target.
///
/// The target is the stored address of the source object in [`ObjModel`] and a node of the tree
/// in [`CopyNode`]. The writer replaces the address at `addr_off` with the address of the
/// target's copy, and keeps the other bytes of the Link message.
pub(super) struct CopyLink<T> {
    /// The address field's byte offset within the group's `region`.
    pub(super) addr_off: usize,
    pub(super) target: T,
}

/// Selects whether a copy writes shared-heap messages inline or rejects shared and source-address records.
#[derive(Clone, Copy)]
pub(in crate::edit) enum SharedCopyMode<'a> {
    /// Writes shared-heap messages inline using the SOHM table and keeps committed datatype references.
    InlineSharedHeap(Option<&'a SohmTable>),
    /// Rejects shared messages, shared attribute fields, and datatypes holding file addresses.
    RejectForeign,
}

impl<'a> SharedCopyMode<'a> {
    fn shared_table(self) -> Option<&'a SohmTable> {
        match self {
            Self::InlineSharedHeap(table) => table,
            Self::RejectForeign => None,
        }
    }
}

/// Reads a source subtree into the nodes of a [`CopyTree`].
///
/// Resolves stored addresses with the effective address map of `src`.
pub(super) struct CopyReader<'a> {
    pub(super) src: OpenedSource<'a>,
    pub(super) access_mode: AccessMode,
    pub(super) shared_mode: SharedCopyMode<'a>,
    pub(super) widths: FormatWidths,
}

impl CopyReader<'_> {
    /// Reads the object at `addr` and the objects it reaches into a [`CopyTree`].
    ///
    /// The reader discovers the headers of the objects within `budget` first, and reads the
    /// payloads of the datasets only if the objects form a tree.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the source reaches one object through more than one
    /// hard link or the editor cannot reproduce the source storage, and
    /// [`Error::TraversalLimitExceeded`] if the source holds more objects or hard links than
    /// `budget` allows. Propagates metadata and payload read or parse errors.
    pub(super) fn read(&self, budget: TraversalBudget, addr: ObjectId) -> Result<CopyTree, Error> {
        self.build_copy_tree(self.discover(budget, addr)?)
    }

    /// Discovers the objects the object at `addr` reaches and returns them as an [`ObjectTree`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] with [`COPY_REPEATED_OBJECT`] if the objects do not form
    /// a tree, and [`Error::TraversalLimitExceeded`] if they exceed `budget`. Returns the errors
    /// [`expand`](Self::expand) returns.
    fn discover(
        &self,
        budget: TraversalBudget,
        addr: ObjectId,
    ) -> Result<ObjectTree<CopySource, usize>, Error> {
        ObjectGraph::discover(budget, addr, |id| self.expand(id))?
            .into_tree()
            .or(Err(Error::EditUnsupported(COPY_REPEATED_OBJECT)))
    }

    /// Reads the payloads of the datasets of `tree` into a [`CopyTree`] of one node per object,
    /// in the order of its descendants with the root last.
    ///
    /// # Errors
    ///
    /// Returns the errors [`node`](Self::node) returns.
    fn build_copy_tree(&self, tree: ObjectTree<CopySource, usize>) -> Result<CopyTree, Error> {
        let (descendants, root) = tree.into_parts();
        let mut nodes = CopyTreeBuilder::default();
        let mut ids = Vec::with_capacity(descendants.len());
        for object in descendants {
            let node = self.node(object, &ids)?;
            ids.push(nodes.push(node));
        }
        Ok(nodes.finish(self.node(root, &ids)?))
    }

    /// Reads the header and the dense attributes of the object `id` identifies, and the hard
    /// links it holds.
    ///
    /// The label of each hard link is the byte offset of its address field within the header
    /// records.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a cross-file copy reads an object with references
    /// into the source file, and [`Error::Format`] if a link's address overflows. Returns the
    /// errors [`WriteEngine::read_object`] returns.
    fn expand(&self, id: ObjectId) -> Result<Expansion<CopySource, usize>, Error> {
        let Self {
            src,
            access_mode,
            shared_mode,
            ..
        } = *self;
        let (source, links) = CopySource::split(WriteEngine::read_object(
            &src,
            access_mode,
            id,
            self.widths,
            shared_mode,
        )?);
        if matches!(shared_mode, SharedCopyMode::RejectForeign) {
            let (_, dense_attrs) = source.header();
            reject_foreign_dense_attrs(dense_attrs.attrs())?;
        }
        let links = links
            .into_iter()
            .map(|CopyLink { addr_off, target }| {
                Ok(HardLink {
                    label: addr_off,
                    target: ObjectId::resolve(src.address_map(), target)?,
                })
            })
            .collect::<Result<_, FormatError>>()?;
        Ok(Expansion {
            value: source,
            links,
        })
    }

    /// Builds the [`CopyNode`] of `object`, reading the data of a contiguous dataset and the
    /// stored chunks of a chunked one.
    ///
    /// The caller passes in `ids` the identifier of each node built before `object`, at the
    /// [`ObjectIndex`](hdf5_pure_metadata::__private::ObjectIndex) of its object.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the editor cannot reproduce the storage of a dataset
    /// or the storage extends past the source, and [`Error::Format`] if a link of `object` targets
    /// an object that is not in `ids`. Propagates payload read and parse errors.
    fn node(
        &self,
        object: GraphObject<CopySource, usize>,
        ids: &[CopyNodeId],
    ) -> Result<CopyNode, Error> {
        let Self {
            src,
            access_mode,
            shared_mode,
            widths,
        } = *self;
        let GraphObject { value, links } = object;
        Ok(match value {
            CopySource::DatasetVerbatim {
                region,
                dense_attrs,
            } => CopyNode::DatasetVerbatim {
                region,
                dense_attrs,
            },
            CopySource::DatasetContiguous {
                region,
                addr_off,
                data_addr,
                data_size,
                dense_attrs,
            } => {
                // Preserve an undefined data address without allocating a data block.
                let data = if data_addr.is_undefined(widths.offsets) {
                    None
                } else {
                    let start = src.address_map().to_physical(data_addr)?.get();
                    start
                        .checked_add(data_size)
                        .filter(|&e| e <= src.len())
                        .ok_or(Error::EditUnsupported("dataset data is out of bounds"))?;
                    let len = data_size.to_usize()?;
                    Some(src.read_exact_at(start, len)?)
                };
                CopyNode::DatasetContiguous {
                    region,
                    addr_off,
                    data,
                    dense_attrs,
                }
            }
            CopySource::DatasetChunked {
                region,
                dense_attrs,
            } => {
                let ChunkedHeaderParts {
                    dt,
                    ds,
                    layout,
                    pipeline_message,
                } = parse_chunked_header(
                    &src,
                    access_mode,
                    &region,
                    widths,
                    shared_mode.shared_table(),
                )?;
                let DataLayout::Chunked { index, flags, .. } = layout else {
                    return Err(Error::EditUnsupported("dataset is not chunked"));
                };
                if !index.enumerable() {
                    return Err(Error::EditUnsupported(
                        "a chunked dataset with a version-2 B-tree chunk index cannot be \
                         copied in place yet",
                    ));
                }
                let geometry =
                    ChunkedGeometry::with_offset_width(widths.offsets, &dt, &ds, &layout)?;

                let source = src.physical_view().stored();
                let infos = chunk_index::enumerate_chunks(&source, &layout, &ds, widths)?;
                let grid = chunked_read::plan_dense_grid(infos, ds.dimensions(), geometry.spatial)
                    .ok_or(Error::EditUnsupported(
                        "a chunked dataset with unallocated (sparse) chunks cannot be copied in place yet",
                    ))?;
                if grid.grid_order.is_empty() {
                    return Err(Error::EditUnsupported(
                        "an empty chunked dataset cannot be copied in place yet",
                    ));
                }

                let mut meta = Vec::with_capacity(grid.grid_order.len());
                let mut chunk_bytes = Vec::with_capacity(grid.grid_order.len());
                for ci in &grid.grid_order {
                    let len = ci.chunk_size.to_usize()?;
                    AddressRange::new(ci.address, ci.chunk_size.get())
                        .ok()
                        .filter(|range| range.end().get() <= source.len())
                        .ok_or(Error::EditUnsupported("chunk data is out of bounds"))?;
                    chunk_bytes.push(source.read_bytes(ci.address, len)?);
                    meta.push(ChunkMeta {
                        compressed_size: ci.chunk_size.get(),
                        filter_mask: ci.filter_mask,
                    });
                }

                let geometry = ChunkGeometry::new(&ds, geometry);
                CopyNode::DatasetChunked {
                    region,
                    geometry,
                    flags,
                    pipeline_message,
                    meta,
                    chunk_bytes,
                    dense_attrs,
                }
            }
            CopySource::Group {
                region,
                dense_attrs,
            } => CopyNode::Group {
                region,
                links: links
                    .into_iter()
                    .map(
                        |HardLink {
                             label: addr_off,
                             target,
                         }| {
                            let target = ids.get(target.get()).copied().ok_or_else(|| {
                                FormatError::Internal(
                                    "a copied group links an object that is not yet read".into(),
                                )
                            })?;
                            Ok(CopyLink { addr_off, target })
                        },
                    )
                    .collect::<Result<_, Error>>()?,
                dense_attrs,
            },
        })
    }
}

/// A source object's retained header records and storage locations, without the list of its hard
/// links.
///
/// [`CopyReader::expand`] splits it from an [`ObjModel`], and [`CopyReader::node`] reads its
/// payload into a [`CopyNode`].
enum CopySource {
    /// A chunked dataset whose stored chunks [`CopyReader::node`] reads.
    DatasetChunked {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
    /// A contiguous dataset with its source data address and size.
    DatasetContiguous {
        region: OhRegion,
        /// The data address field's byte offset within `region`.
        addr_off: usize,
        data_addr: RelativeAddress,
        data_size: u64,
        dense_attrs: DenseAttrSet,
    },
    /// A compact dataset with its element bytes retained in the header region.
    DatasetVerbatim {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
    /// A group with its Link messages in `region`.
    Group {
        region: OhRegion,
        dense_attrs: DenseAttrSet,
    },
}

impl CopySource {
    /// Splits `model` into the source object and the hard links of a group, each as the byte
    /// offset of its address field and the stored address of its target.
    fn split(model: ObjModel) -> (Self, Vec<CopyLink<RelativeAddress>>) {
        match model {
            ObjModel::DatasetVerbatim {
                region,
                dense_attrs,
            } => (
                Self::DatasetVerbatim {
                    region,
                    dense_attrs,
                },
                Vec::new(),
            ),
            ObjModel::DatasetContiguous {
                region,
                addr_off,
                data_addr,
                data_size,
                dense_attrs,
            } => (
                Self::DatasetContiguous {
                    region,
                    addr_off,
                    data_addr,
                    data_size,
                    dense_attrs,
                },
                Vec::new(),
            ),
            ObjModel::DatasetChunked {
                region,
                dense_attrs,
            } => (
                Self::DatasetChunked {
                    region,
                    dense_attrs,
                },
                Vec::new(),
            ),
            ObjModel::Group {
                region,
                links,
                dense_attrs,
            } => (
                Self::Group {
                    region,
                    dense_attrs,
                },
                links,
            ),
        }
    }

    /// Returns the retained header records and the dense attributes.
    fn header(&self) -> (&OhRegion, &DenseAttrSet) {
        match self {
            Self::DatasetChunked {
                region,
                dense_attrs,
            }
            | Self::DatasetContiguous {
                region,
                dense_attrs,
                ..
            }
            | Self::DatasetVerbatim {
                region,
                dense_attrs,
            }
            | Self::Group {
                region,
                dense_attrs,
            } => (region, dense_attrs),
        }
    }
}

/// Parsed dataset metadata with the filter pipeline preserved as stored bytes.
struct ChunkedHeaderParts {
    dt: hdf5_pure_core::Datatype,
    ds: Dataspace,
    layout: DataLayout,
    pipeline_message: Option<Vec<u8>>,
}

fn push_resolved_shared_record(
    kept: &mut OhRegion,
    record: &RegionRecord<'_>,
    creation_index: u16,
    widths: FormatWidths,
    resolver: &impl SharedResolver,
) -> Result<(), Error> {
    let msg_type = record.msg_type();
    let reference = record
        .body_with_origin()
        .decode::<SharedMessageRef>(widths)?
        .into_value();
    let flags_without_shareable = record.flags().difference(MessageFlags::SHAREABLE);
    let inlined_flags = flags_without_shareable.difference(MessageFlags::SHARED);
    match msg_type {
        MessageType::DATATYPE => match reference.location {
            SharedLocation::ObjectHeader(_) => {
                kept.push_raw_record(
                    msg_type,
                    flags_without_shareable,
                    creation_index,
                    record.body(),
                )?;
                Ok(())
            }
            SharedLocation::SohmHeap(_) => {
                let resolved = resolver.resolve(&reference, msg_type)?;
                push_inlined_message_body(
                    kept,
                    msg_type,
                    inlined_flags,
                    creation_index,
                    resolved.as_body().bytes(),
                )
            }
        },
        MessageType::DATASPACE
        | MessageType::FILL_VALUE_OLD
        | MessageType::FILL_VALUE
        | MessageType::FILTER_PIPELINE => match reference.location {
            SharedLocation::SohmHeap(_) => {
                let resolved = resolver.resolve(&reference, msg_type)?;
                push_inlined_message_body(
                    kept,
                    msg_type,
                    inlined_flags,
                    creation_index,
                    resolved.as_body().bytes(),
                )
            }
            SharedLocation::ObjectHeader(_) => Err(Error::EditUnsupported(
                "a copied object contains an unsupported committed header message",
            )),
        },
        MessageType::ATTRIBUTE => match reference.location {
            SharedLocation::SohmHeap(_) => {
                let resolved = resolver.resolve(&reference, msg_type)?;
                push_inlined_attribute_record(
                    kept,
                    inlined_flags,
                    creation_index,
                    resolved.as_body().bytes(),
                    widths,
                    resolver,
                )
            }
            SharedLocation::ObjectHeader(_) => Err(Error::EditUnsupported(
                "a copied object contains an unsupported committed header message",
            )),
        },
        _ => Err(Error::EditUnsupported(
            "a copied object contains an unsupported shared header message",
        )),
    }
}

fn push_inlined_attribute_record(
    kept: &mut OhRegion,
    flags: MessageFlags,
    creation_index: u16,
    body: &[u8],
    widths: FormatWidths,
    resolver: &impl SharedResolver,
) -> Result<(), Error> {
    match AttributeMessage::inline_shared_heap_fields(body, widths, resolver)? {
        InlineAttributeFields::Unchanged => {
            push_inlined_message_body(kept, MessageType::ATTRIBUTE, flags, creation_index, body)
        }
        InlineAttributeFields::Rewritten(rewritten) => push_inlined_message_body(
            kept,
            MessageType::ATTRIBUTE,
            flags,
            creation_index,
            &rewritten,
        ),
        InlineAttributeFields::UnsupportedCommittedDataspace => Err(Error::EditUnsupported(
            "a copied attribute contains an unsupported committed dataspace reference",
        )),
    }
}

fn push_inlined_message_body(
    kept: &mut OhRegion,
    msg_type: MessageType,
    flags: MessageFlags,
    creation_index: u16,
    body: &[u8],
) -> Result<(), Error> {
    if body.len() > crate::error::OBJECT_HEADER_MESSAGE_MAX {
        return Err(Error::EditUnsupported(
            "an inlined shared-message body exceeds the object-header message size limit",
        ));
    }
    kept.push_raw_record(msg_type, flags, creation_index, body)?;
    Ok(())
}

/// Parses the metadata required to copy stored chunks.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a required message is absent or the layout is not
/// chunked. Propagates header-record, datatype, dataspace, and layout parse errors.
fn parse_chunked_header(
    src: &(impl OriginalSource + ?Sized),
    access_mode: AccessMode,
    region: &OhRegion,
    widths: FormatWidths,
    shared_table: Option<&SohmTable>,
) -> Result<ChunkedHeaderParts, Error> {
    let mut datatype_record = None;
    let mut dataspace_record = None;
    let mut layout_record = None;
    let mut pipeline_record = None;
    let mut p = 0;
    while let Some(record) = region.next_record(p)? {
        let end = record.body_range().end;
        match record.msg_type() {
            MessageType::DATATYPE => datatype_record = Some(record),
            MessageType::DATASPACE => dataspace_record = Some(record),
            MessageType::DATA_LAYOUT => layout_record = Some(record),
            MessageType::FILTER_PIPELINE => pipeline_record = Some(record),
            _ => {}
        }
        p = end;
    }
    let datatype_record =
        datatype_record.ok_or(Error::EditUnsupported("dataset header has no datatype"))?;
    let dataspace_record =
        dataspace_record.ok_or(Error::EditUnsupported("dataset header has no dataspace"))?;
    let layout_record =
        layout_record.ok_or(Error::EditUnsupported("dataset header has no data layout"))?;
    let resolver = SourceResolver::new(src.physical_view(), access_mode, shared_table);
    let dt = resolve_record_body(
        datatype_record.flags().is_shared(),
        datatype_record.msg_type(),
        datatype_record.body_with_origin(),
        widths,
        &resolver,
    )?
    .as_body()
    .decode::<read::Datatype>(())?
    .into_value()
    .into_datatype();
    let ds_body = resolve_record_body(
        dataspace_record.flags().is_shared(),
        dataspace_record.msg_type(),
        dataspace_record.body_with_origin(),
        widths,
        &resolver,
    )?;
    let ds = DataspaceRecord::decode(ds_body.as_body(), widths.lengths)?.into_shape();
    let dl = match DataLayout::inspect_prefix(layout_record.body(), widths)? {
        DataLayoutInspection::Complete(parsed) => parsed.into_value().into_layout(),
        DataLayoutInspection::VirtualHeader(_) => {
            return Err(Error::EditUnsupported("dataset is not chunked"));
        }
    };
    if !matches!(dl, DataLayout::Chunked { .. }) {
        return Err(Error::EditUnsupported("dataset is not chunked"));
    }
    let pipeline_message = pipeline_record
        .map(|record| {
            Ok::<_, FormatError>(
                resolve_record_body(
                    record.flags().is_shared(),
                    record.msg_type(),
                    record.body_with_origin(),
                    widths,
                    &resolver,
                )?
                .into_bytes()
                .into_owned(),
            )
        })
        .transpose()?;
    Ok(ChunkedHeaderParts {
        dt,
        ds,
        layout: dl,
        pipeline_message,
    })
}

fn decode_record_datatype(
    is_shared: bool,
    msg_type: MessageType,
    body: BorrowedBody<'_>,
    widths: FormatWidths,
    resolver: &impl SharedResolver,
) -> Result<Option<Datatype>, FormatError> {
    match msg_type {
        MessageType::DATATYPE => {
            let resolved = resolve_record_body(is_shared, msg_type, body, widths, resolver)?;
            Ok(Some(
                resolved
                    .as_body()
                    .decode::<read::Datatype>(())?
                    .into_value()
                    .into_datatype(),
            ))
        }
        MessageType::ATTRIBUTE => {
            let resolved = resolve_record_body(is_shared, msg_type, body, widths, resolver)?;
            let datatype = AttributeMessage::parse_datatype_resolving(
                resolved.as_body().bytes(),
                widths,
                resolver,
            )?;
            Ok(Some(datatype.into_value()))
        }
        _ => Ok(None),
    }
}

fn resolve_record_body<'a>(
    is_shared: bool,
    msg_type: MessageType,
    body: BorrowedBody<'a>,
    widths: FormatWidths,
    resolver: &impl SharedResolver,
) -> Result<ResolvedBody<'a>, FormatError> {
    if is_shared {
        Ok(ResolvedBody::Shared(
            resolver.resolve_body(body, widths, msg_type)?,
        ))
    } else {
        Ok(ResolvedBody::Inline(body))
    }
}

/// Requires identical address and length widths for retained copy records.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if either width differs.
fn require_copy_widths(destination: FormatWidths, source: FormatWidths) -> Result<(), Error> {
    if destination != source {
        return Err(Error::EditUnsupported(
            "cross-file copy requires matching address and length widths",
        ));
    }
    Ok(())
}

/// Screens dataset and compact-attribute datatypes against `region`'s offset width before
/// reading values, resolving shared records and fields through `shared_table`.
///
/// Skips this inspection for eight-byte offsets. Dense attributes are screened during their read.
///
/// # Errors
///
/// Returns [`FormatError::ReferenceWidthUnsupported`] for reference-bearing datatypes with
/// two- or four-byte offsets, or [`FormatError::UnsupportedSohmReference`] if a retained
/// datatype or attribute holds a shared-heap reference and `shared_table` is `None`.
/// Propagates record, datatype, and resolver errors.
fn require_copy_reference_widths(
    source: &(impl OriginalSource + ?Sized),
    access_mode: AccessMode,
    region: &OhRegion,
    shared_table: Option<&SohmTable>,
) -> Result<(), Error> {
    let widths = region.widths();
    if widths.offsets == OffsetWidth::Eight {
        return Ok(());
    }
    let layout = region
        .v2_layout()
        .ok_or_else(|| FormatError::Internal("copied object header must use version 2".into()))?;
    let resolver = SourceResolver::new(source.physical_view(), access_mode, shared_table);
    let mut position = 0;
    while let Some(record) = layout
        .next_message(region, position)
        .map_err(super::object_header::record_error)?
    {
        if let Some(datatype) = decode_record_datatype(
            record.flags().is_shared(),
            record.msg_type(),
            record.body_with_origin(),
            widths,
            &resolver,
        )? {
            crate::attribute_request::require_reference_width(widths, &datatype)?;
        }
        position = record.body_range().end;
    }
    Ok(())
}

/// Rejects a header with an External Data Files message.
///
/// Both copy paths use this check because the editor reads dataset elements from the source
/// file only. `H5Pset_external` configures storage in other files.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if an External Data Files message is present or a record
/// extends past the region.
fn reject_external_storage(region: &OhRegion) -> Result<(), Error> {
    let mut p = 0;
    while let Some((msg_type, _, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::EXTERNAL_DATA_FILES {
            return Err(Error::EditUnsupported(
                "a dataset stores its elements in external files (H5Pset_external), \
                 which a copy cannot reproduce -- its data lives in files this crate \
                 does not read",
            ));
        }
        p = body_end;
    }
    Ok(())
}

/// Rejects source-file references in records prepared for a cross-file copy.
///
/// Checks shared records, shared attribute fields, and datatypes containing variable-length
/// values or references, including nested occurrences. In-file copies omit this check because
/// their source and destination share the same address space.
///
/// The message flags are defined in "Version 2 Data Object Header Prefix" of the [format
/// specification, version 4.0][spec].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a source-file reference is present or a record extends
/// past the region. Returns [`Error::Format`] for datatype or attribute parse errors.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub(super) fn reject_foreign_addresses(region: &OhRegion) -> Result<(), Error> {
    let mut p = 0;
    while let Some((msg_type, body, body_end)) = region.next_message(p)? {
        // The parsed record has a complete prefix, including the flags byte.
        if MessageFlags::new(region[p + 3]).is_shared() {
            return Err(Error::EditUnsupported(
                "a shared (committed/SOHM) object-header message cannot be copied to another file yet",
            ));
        }
        match msg_type {
            MessageType::DATATYPE => {
                let dt = read::Datatype::from_record(&region[body..body_end])?.into_datatype();
                if datatype::datatype_holds_file_address(&dt) {
                    return Err(Error::EditUnsupported(
                        "variable-length or reference datasets cannot be copied to another file yet",
                    ));
                }
            }
            MessageType::ATTRIBUTE => {
                // Shared datatype and dataspace fields are separate from a shared attribute record.
                if hdf5_pure_format::__private::AttributeMessage::shares_a_field(
                    &region[body..body_end],
                ) {
                    return Err(Error::EditUnsupported(
                        "an attribute with a committed (shared) datatype cannot be copied to another file yet",
                    ));
                }
                let attr = read::Attribute::decode_prefix(
                    &region[body..body_end],
                    AttributeContext::without_resolver(region.widths()),
                )?
                .into_value()
                .into_message();
                if datatype::datatype_holds_file_address(&attr.datatype) {
                    return Err(Error::EditUnsupported(
                        "variable-length or reference attributes cannot be copied to another file yet",
                    ));
                }
            }
            _ => {}
        }
        p = body_end;
    }
    Ok(())
}

/// Rejects source-file references in parsed dense attribute values.
///
/// Complements [`reject_foreign_addresses`], which reads the retained header records.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if an attribute datatype contains variable-length values
/// or references, including nested occurrences.
fn reject_foreign_dense_attrs(
    attrs: &[hdf5_pure_format::__private::AttributeMessage],
) -> Result<(), Error> {
    for attr in attrs {
        if datatype::datatype_holds_file_address(&attr.datatype) {
            return Err(Error::EditUnsupported(
                "variable-length or reference dense (fractal-heap) attributes cannot be copied to another file yet",
            ));
        }
    }
    Ok(())
}

/// Checks an in-file copy's references against addresses invalidated by the commit.
///
/// Checks contiguous and compact element bytes and inline and dense attribute values through
/// [`super::screen_resolved_references`]. Resolves committed datatype fields through `src`.
/// Chunk payloads are copied as stored, so a chunked dataset with object references is rejected
/// whenever `invalidated` is nonempty. Returns immediately if `invalidated` is empty.
///
/// The caller passes the session's original opened source as `src`. Message flags are
/// defined in "Version 2 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the copy contains shared attribute records, unreadable
/// compact reference elements, or chunked object references. Returns [`Error::CopyScreenUnreadable`]
/// if a shared datatype or an inline attribute cannot be read. Propagates record, datatype, and
/// reference screening errors.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub(super) fn screen_copied_references(
    tree: &CopyTree,
    widths: FormatWidths,
    invalidated: &InvalidatedAddresses,
    src: &(impl OriginalSource + ?Sized),
) -> Result<(), Error> {
    if invalidated.is_empty() {
        return Ok(());
    }
    // The resolver supports committed object headers without a shared-message table.
    let resolver = SourceResolver::new(src.physical_view(), AccessMode::ReadWrite, None);
    tree.preorder()
        .try_for_each(|node| node.screen_references(&resolver, widths, invalidated))
}

/// Provides stored chunk bytes from an owned copy in dense row-major order.
struct SliceChunkProvider<'a> {
    chunks: &'a [Vec<u8>],
}

impl ChunkProvider for SliceChunkProvider<'_> {
    fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
        let chunk = self.chunks.get(index).ok_or_else(|| {
            FormatError::ChunkedReadError("chunk index out of range for in-memory provider".into())
        })?;
        out.extend_from_slice(chunk);
        Ok(())
    }
}

/// The most objects and the most hard links a copy reads from its source.
const COPY_BUDGET: TraversalBudget = TraversalBudget::new(1 << 24, 1 << 24);

/// The reason [`Error::EditUnsupported`] gives for a copy source whose objects do not form a tree.
pub(super) const COPY_REPEATED_OBJECT: &str = "a copy source reaches one object through more than one hard link (an alias or a \
     cycle), which a copy cannot reproduce yet";

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
