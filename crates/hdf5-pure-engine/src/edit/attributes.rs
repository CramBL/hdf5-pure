//! Attribute edit preparation and compact and dense storage placement.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeCreationOrderIndex;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::AttributeInspection;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_BODY_MAX;
use hdf5_pure_format::__private::write::{self, HeaderMessage, HeaderMessageV1};
use hdf5_pure_format::__private::{AttributeContext, BorrowedBody, DecodePrefix as _};
use hdf5_pure_format::__private::{DenseAttrBlockKind, DenseAttrFixup, DenseAttrPlan, Encode as _};
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::attribute::StoredAttribute;
use hdf5_pure_metadata::__private::shared_message::SourceResolver;
use hdf5_pure_space::__private::{AllocationClass, ReservationRequest};

use super::WriteEngine;
use super::block::{BlockRequest, EncodingDependency};
use super::committed_datatypes::{
    AttrOwner, CommittedDatatypeRegistry, CommittedDatatypeUse, ResolvedCommittedDatatype,
};
use super::object_header::{HeaderRecordFormat, OhRegion, RegionRecord};
use super::staging::StagedOp;
use crate::attribute_policy::AttributePolicy;
use crate::attribute_policy::AttributeStorage;
use crate::attribute_request::AttributeName;
use crate::error::{Error, FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::file_writer::DenseAttrCreationOrder;
use crate::libver::WritableTarget;
use crate::object_path::ObjectPathBuf;
use crate::source::OriginalSource;
use crate::source::SourceReader;
use crate::type_builders;

#[cfg(test)]
#[cfg(feature = "std")]
pub(super) mod test_util;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
#[cfg(feature = "std")]
mod native_crosschecks;

impl WriteEngine {
    /// Stages an attribute addition or replacement for the next [`commit`](Self::commit).
    ///
    /// The group may be committed or staged. `plan_attr_ops` plans attribute storage
    /// when the commit rebuilds its header.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps `path`.
    pub fn set_group_attr(
        &mut self,
        path: &ObjectPathBuf,
        name: &str,
        value: AttrValue,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditGroupAttribute(
            path.clone(),
            AttrOp::Set {
                name: name.to_owned(),
                value,
                committed_datatype: None,
            },
        ));
        Ok(())
    }

    pub(crate) fn set_group_attr_committed(
        &mut self,
        path: &ObjectPathBuf,
        name: &str,
        value: AttrValue,
        committed_datatype: ObjectPathBuf,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditGroupAttribute(
            path.clone(),
            AttrOp::Set {
                name: name.to_owned(),
                value,
                committed_datatype: Some(Box::new(committed_datatype)),
            },
        ));
        Ok(())
    }

    /// Stages attribute removal from a group for the next [`commit`](Self::commit).
    ///
    /// The attribute must exist after earlier staged attribute operations are applied.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps `path`.
    pub fn remove_group_attr(&mut self, path: &ObjectPathBuf, name: &str) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditGroupAttribute(
            path.clone(),
            AttrOp::Remove {
                name: name.to_owned(),
            },
        ));
        Ok(())
    }

    /// Stages an attribute addition or replacement on a committed dataset.
    ///
    /// The next [`commit`](Self::commit) relocates the dataset header and requires a single
    /// hard link. To set attributes on a staged creation, use
    /// [`DatasetBuilder::set_attr`](crate::DatasetBuilder::set_attr) before staging it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps `path`.
    pub fn set_dataset_attr(
        &mut self,
        path: &ObjectPathBuf,
        name: &str,
        value: AttrValue,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditDatasetAttribute(
            path.clone(),
            AttrOp::Set {
                name: name.to_owned(),
                value,
                committed_datatype: None,
            },
        ));
        Ok(())
    }

    pub(crate) fn set_dataset_attr_committed(
        &mut self,
        path: &ObjectPathBuf,
        name: &str,
        value: AttrValue,
        committed_datatype: ObjectPathBuf,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditDatasetAttribute(
            path.clone(),
            AttrOp::Set {
                name: name.to_owned(),
                value,
                committed_datatype: Some(Box::new(committed_datatype)),
            },
        ));
        Ok(())
    }

    /// Stages attribute removal from a committed dataset.
    ///
    /// The attribute must exist after earlier staged attribute operations are applied.
    /// The next [`commit`](Self::commit) relocates the dataset header and requires a single
    /// hard link.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a live buffered appender overlaps `path`.
    pub fn remove_dataset_attr(&mut self, path: &ObjectPathBuf, name: &str) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        self.staged.push(StagedOp::EditDatasetAttribute(
            path.clone(),
            AttrOp::Remove {
                name: name.to_owned(),
            },
        ));
        Ok(())
    }

    /// Places a nonempty dense attribute set and adds its Attribute Info message to `region`.
    ///
    /// Resolves deferred updates within the geometry prepared before commit application.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if a prepared update cannot be resolved, the emitted length
    /// differs from its reservation, or allocation geometry is invalid.
    /// Returns `Error::Io` if writing the heap or allocation padding fails.
    pub(super) fn append_dense_attrs(
        &mut self,
        region: &mut OhRegion,
        set: DenseAttrSet,
    ) -> Result<(), Error> {
        let Some(plan) = set.into_plan()? else {
            return Ok(());
        };
        let info = self.place_dense_attrs(&plan)?;
        region.push_message(info, MessageFlags::NONE, 0)?;
        Ok(())
    }

    /// Writes dense attribute storage and returns its Attribute Info message.
    ///
    /// In paged files, reserves and writes each heap and index block separately, using raw-data
    /// space for huge-object payloads and metadata space for the remaining blocks. Complete
    /// blocks smaller than a page stay within one page. Blocks at least one page long start at
    /// a page boundary.
    /// Reserves one contiguous allocation for other strategies.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if heap addresses or allocation geometry are invalid, or the
    /// emitted length differs from its reservation. Returns
    /// [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain.
    /// Propagates allocation and address-conversion
    /// errors. Returns `Error::Io` if writing the heap, indexes, or allocation padding fails.
    pub(super) fn place_dense_attrs(
        &mut self,
        plan: &DenseAttrPlan,
    ) -> Result<AttributeInfoMessage, Error> {
        if !self.space.is_paged() {
            let (_, info) = self.place_relocatable(
                plan.blob_len(),
                AllocationClass::Metadata,
                |stored_base| {
                    let blob = plan.build(stored_base)?;
                    Ok((blob.blob, blob.attribute_info))
                },
            )?;
            return Ok(info);
        }
        let requests = plan
            .block_lengths()
            .zip(plan.block_kinds())
            .map(|(length, kind)| {
                NonZeroByteLength::new(length)
                    .map(|length| {
                        BlockRequest::complete(
                            ReservationRequest::new(
                                length,
                                match kind {
                                    DenseAttrBlockKind::HugeObject => AllocationClass::Raw,
                                    DenseAttrBlockKind::Metadata => AllocationClass::Metadata,
                                },
                            )
                            .for_block(),
                            EncodingDependency::Reservations,
                        )
                    })
                    .ok_or_else(|| FormatError::Internal("a dense attribute block is empty".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let base = self.context.address_map();
        let mut reservations = self.plan_blocks(&requests)?;
        let addresses = reservations
            .reservations()
            .iter()
            .map(|reservation| base.to_stored(reservation.range().start()))
            .collect::<Result<Vec<_>, _>>()?;
        let placement = plan.place(&addresses)?;
        let mut buffer = Vec::new();
        for (_, block) in placement.block_encodings()? {
            if let Some(bytes) = block.borrowed_bytes() {
                reservations.write_next(bytes)?;
            } else {
                buffer.resize(block.encoded_len(), 0);
                let written = block.encode_into(&mut buffer).map_err(FormatError::from)?;
                reservations.write_next(&buffer[..written])?;
            }
        }
        reservations.finish()?;
        Ok(*placement.attribute_info())
    }

    /// Places prepared attribute storage and appends its header records.
    ///
    /// Places new global heap collections and patches their references before appending
    /// compact records or building dense storage. An empty compact result requires no placement.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a compact record cannot be rewritten. Propagates
    /// attribute encoding, allocation, and write errors from the selected storage path.
    pub(super) fn place_edited_attrs(
        &mut self,
        region: &mut OhRegion,
        attrs: EditedAttrs,
        placed_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
    ) -> Result<(), Error> {
        let base = self.context.address_map();
        match attrs {
            EditedAttrs::Compact => Ok(()),
            EditedAttrs::RebuildCompact(mut compact) => {
                if let Some(fixups) = compact.fixups {
                    for CompactCommittedDatatypeFixup { range, path } in fixups.committed {
                        let target_id = placed_paths.get(&path).ok_or_else(|| {
                            FormatError::Internal(
                                "a staged committed datatype has not been placed".into(),
                            )
                        })?;
                        let stored = base.to_stored(target_id.header_address())?;
                        let reference =
                            write::SharedReference::object_header(region.widths().offsets, stored)?;
                        let data = compact.records.get_mut(range).ok_or_else(|| {
                            FormatError::Internal(
                                "a compact committed-datatype fixup extends past its records"
                                    .into(),
                            )
                        })?;
                        if data.len() != reference.encoded_len() {
                            return Err(FormatError::Internal(
                                "a resolved committed datatype reference changes its prepared \
                                 length"
                                    .into(),
                            )
                            .into());
                        }
                        reference.encode_into(data).map_err(FormatError::from)?;
                    }
                    for CompactAttrFixup { range, collections } in fixups.vl {
                        let addrs = self.place_vl_collections(&collections)?;
                        let data = compact.records.get_mut(range).ok_or_else(|| {
                            FormatError::Internal(
                                "a compact attribute fixup extends past its records".into(),
                            )
                        })?;
                        type_builders::patch_vl_refs_with_width(
                            region.widths().offsets,
                            data,
                            &addrs,
                        )?;
                    }
                }
                region.push_bytes(&compact.records);
                Ok(())
            }
            EditedAttrs::Dense(mut dense) => {
                if let Some(fixups) = dense.fixups.take() {
                    for (idx, path) in fixups.committed_datatypes {
                        let target_id = placed_paths.get(&path).ok_or_else(|| {
                            FormatError::Internal(
                                "a staged committed datatype has not been placed".into(),
                            )
                        })?;
                        let stored = base.to_stored(target_id.header_address())?;
                        dense.set.attrs[idx].datatype_location =
                            DatatypeLocation::Committed(stored);
                    }
                    for (idx, collections) in fixups.vl {
                        let addrs = self.place_vl_collections(&collections)?;
                        type_builders::patch_vl_refs_with_width(
                            region.widths().offsets,
                            &mut dense.set.attrs[idx].raw_data,
                            &addrs,
                        )?;
                    }
                }
                self.append_dense_attrs(region, dense.set)
            }
        }
    }
}

/// An attribute addition, replacement, or removal staged for a group or dataset.
pub(super) enum AttrOp {
    Set {
        name: String,
        value: AttrValue,
        committed_datatype: Option<Box<ObjectPathBuf>>,
    },
    Remove {
        name: String,
    },
}

/// Appends compact Attribute Info metadata if the region has inline attributes and no such message.
///
/// Preserves an existing Attribute Info message, including one naming dense storage.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or the next creation
/// index cannot be represented.
pub(super) fn ensure_attribute_info(region: &mut OhRegion) -> Result<(), Error> {
    if region.is_v1() {
        return Ok(());
    }
    let mut has_attrs = false;
    let mut p = 0;
    while let Some((msg_type, _body, body_end)) = region.next_message(p)? {
        match msg_type {
            MessageType::ATTRIBUTE_INFO => return Ok(()),
            MessageType::ATTRIBUTE => has_attrs = true,
            _ => {}
        }
        p = body_end;
    }
    if has_attrs {
        let info = compact_attribute_info(region)?;
        region.push_message(info, MessageFlags::NONE, 0)?;
    }
    Ok(())
}

/// A rewritten header region and the attribute storage prepared for commit application.
pub(super) struct AttrEdits {
    /// The header region before appending prepared attribute records.
    pub(super) region: OhRegion,
    /// Attribute storage awaiting placement.
    pub(super) attrs: EditedAttrs,
    /// Whether the edit replaces dense storage named by the pre-commit header.
    pub(super) replaces_dense_storage: bool,
    pub(super) released_committed_datatypes: Vec<RelativeAddress>,
}

/// Attribute storage prepared for commit application.
///
/// Compact edits combine retained inline records with prepared records to append.
/// Dense edits provide a complete replacement set.
#[derive(Clone)]
pub(super) enum EditedAttrs {
    /// Inline records already present in the header region, with no pending placement.
    Compact,
    /// A set to rebuild into a fresh fractal heap.
    Dense(DenseAttrEdit),
    /// Inline records to append after patching new global heap references.
    RebuildCompact(CompactAttrEdit),
}

/// Encoded inline records with deferred variable-length references.
#[derive(Clone)]
pub(super) struct CompactAttrEdit {
    /// Complete Attribute records in the destination header's layout.
    records: Vec<u8>,
    fixups: Option<Box<CompactAttrFixups>>,
}

#[derive(Clone)]
struct CompactAttrFixups {
    vl: Vec<CompactAttrFixup>,
    committed: Vec<CompactCommittedDatatypeFixup>,
}

impl CompactAttrEdit {
    fn new(
        records: Vec<u8>,
        vl: Vec<CompactAttrFixup>,
        committed: Vec<CompactCommittedDatatypeFixup>,
    ) -> Self {
        let fixups = (!vl.is_empty() || !committed.is_empty())
            .then(|| Box::new(CompactAttrFixups { vl, committed }));
        Self { records, fixups }
    }

    /// Returns the encoded records when no deferred heap updates remain, or `Err(self)` otherwise.
    pub(super) fn into_ready_records(self) -> Result<Vec<u8>, Self> {
        if self.fixups.is_none() {
            Ok(self.records)
        } else {
            Err(self)
        }
    }

    pub(super) fn records(&self) -> &[u8] {
        &self.records
    }

    #[cfg(test)]
    fn vl_fixups(&self) -> &[CompactAttrFixup] {
        self.fixups.as_deref().map_or(&[], |f| &f.vl)
    }
}

/// New global heap collections and their payload range in the encoded records.
#[derive(Clone)]
struct CompactAttrFixup {
    /// The raw-data range in [`CompactAttrEdit::records`].
    range: Range<usize>,
    /// Global heap collections to place before patching the range.
    collections: Vec<Vec<u8>>,
}

#[derive(Clone)]
struct CompactCommittedDatatypeFixup {
    range: Range<usize>,
    path: ObjectPathBuf,
}

impl Default for EditedAttrs {
    /// Creates a compact result with no pending placements.
    fn default() -> Self {
        Self::Compact
    }
}

/// Attribute messages and prepared geometry for replacement dense storage.
///
/// The default is an empty set without a heap. Cloning copies the messages and deferred
/// updates while sharing immutable heap and index geometry.
#[derive(Clone, Default)]
pub(super) struct DenseAttrSet {
    attrs: Vec<AttributeMessage>,
    /// Prepared storage, absent for the default empty set.
    prepared: Option<write::DenseAttrs>,
}

impl DenseAttrSet {
    /// Encodes the set with its creation metadata and deferred updates before placement.
    ///
    /// # Errors
    ///
    /// Returns the encoding, metadata, and update errors of [`write::DenseAttrs::with_widths`].
    pub(super) fn new(
        widths: FormatWidths,
        attrs: Vec<AttributeMessage>,
        creation: DenseAttrCreationOrder,
        fixups: impl IntoIterator<Item = DenseAttrFixup>,
    ) -> Result<Self, FormatError> {
        Ok(Self {
            prepared: Some(write::DenseAttrs::with_widths(
                widths, &attrs, creation, fixups,
            )?),
            attrs,
        })
    }

    /// Resolves deferred body updates into a dense-storage plan.
    ///
    /// Returns `None` for an empty set.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a nonempty set lacks prepared geometry. Propagates
    /// finalization errors from [`crate::file_writer::finalize_dense_attrs`].
    pub(super) fn into_plan(self) -> Result<Option<DenseAttrPlan>, FormatError> {
        let Self { attrs, prepared } = self;
        if attrs.is_empty() {
            return Ok(None);
        }
        crate::file_writer::finalize_dense_attrs(
            prepared.ok_or_else(|| {
                FormatError::Internal("a dense set has no prepared geometry".into())
            })?,
            &attrs,
        )
        .map(Some)
    }

    /// Returns the messages used to resolve the prepared updates during placement.
    pub(super) fn attrs(&self) -> &[AttributeMessage] {
        &self.attrs
    }

    /// Returns whether the set requires no attribute heap.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.attrs.is_empty()
    }
}

/// A dense replacement set with new global heap collections awaiting placement.
#[derive(Clone)]
pub(super) struct DenseAttrEdit {
    /// The complete attribute set and its creation-order metadata.
    set: DenseAttrSet,
    fixups: Option<Box<DenseAttrFixups>>,
}

#[derive(Clone)]
struct DenseAttrFixups {
    vl: Vec<(usize, Vec<Vec<u8>>)>,
    committed_datatypes: Vec<(usize, ObjectPathBuf)>,
}

impl DenseAttrEdit {
    fn new(
        set: DenseAttrSet,
        vl: Vec<(usize, Vec<Vec<u8>>)>,
        committed_datatypes: Vec<(usize, ObjectPathBuf)>,
    ) -> Self {
        let fixups = (!vl.is_empty() || !committed_datatypes.is_empty()).then(|| {
            Box::new(DenseAttrFixups {
                vl,
                committed_datatypes,
            })
        });
        Self { set, fixups }
    }
}

/// Prepares attribute edits and selects compact or dense storage for the result.
///
/// Applies operations in staged order and reports the first operation error. Compact edits
/// preserve records of attributes whose names are absent from `ops`. New variable-length
/// values are placed during commit application.
///
/// Uses [`AttributePolicy`] for count transitions and defaults. For a compact set, selects
/// dense storage when its count increases above the maximum, the maximum is zero, or a surviving
/// message exceeds the record size limit. A nonempty dense set becomes compact after its count
/// decreases below the minimum, provided every surviving message fits
/// [`OBJECT_HEADER_MESSAGE_MAX`]. Retains dense storage by count when the minimum is zero.
///
/// Reuses stored bodies for surviving attributes absent from `ops` when rebuilding compact
/// storage. Serializes dense replacements in version 3 format. Both rebuilds preserve creation
/// indexes and the next-index counter. An empty result requires no attribute storage.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if an edit cannot be reproduced, a required attribute is
/// absent, creation indexes are exhausted, or conversion to dense storage would prevent
/// reference patching. Returns [`FormatError::InvalidAttributePhaseChange`] if the stored
/// minimum dense count exceeds the maximum compact count. Propagates source-read, parsing,
/// and storage-planning errors.
#[cfg(any(test, doc))]
pub(super) fn plan_attr_ops(
    src: &(impl OriginalSource + ?Sized),
    region: &OhRegion,
    ops: &[&AttrOp],
) -> Result<AttrEdits, Error> {
    plan_attr_ops_with_target(src, region, ops, None)
}

#[cfg(any(test, doc))]
pub(super) fn plan_attr_ops_with_target(
    src: &(impl OriginalSource + ?Sized),
    region: &OhRegion,
    ops: &[&AttrOp],
    target: Option<WritableTarget>,
) -> Result<AttrEdits, Error> {
    plan_attr_ops_inner(src, region, ops, target, None)
}

pub(super) fn plan_attr_ops_with_committed(
    src: &(impl OriginalSource + ?Sized),
    region: &OhRegion,
    ops: &[&AttrOp],
    target: Option<WritableTarget>,
    committed: &mut CommittedDatatypeRegistry<'_>,
    owner: AttrOwner<'_>,
) -> Result<AttrEdits, Error> {
    plan_attr_ops_inner(src, region, ops, target, Some((committed, owner)))
}

fn plan_attr_ops_inner(
    src: &(impl OriginalSource + ?Sized),
    region: &OhRegion,
    ops: &[&AttrOp],
    target: Option<WritableTarget>,
    mut committed: Option<(&mut CommittedDatatypeRegistry<'_>, AttrOwner<'_>)>,
) -> Result<AttrEdits, Error> {
    let Some(prefix) = region.v2_prefix() else {
        // H5Oattribute.c (`H5O_attr_create`, `H5O__attr_open`, etc.), HDF5 1.8.23–2.2.0, checks
        // `oh->version > H5O_VERSION_1` before reading or writing Attribute Info / dense storage,
        // so version 1 headers store all attributes inline and cannot use dense attribute storage.
        let mut p = 0;
        while let Some((msg_type, _, end)) = region.next_message(p)? {
            if msg_type == MessageType::ATTRIBUTE_INFO {
                return Err(Error::EditUnsupported(
                    "a version 1 object header with an Attribute Info message cannot be edited \
                     in place",
                ));
            }
            p = end;
        }
        return plan_v1_compact_batch(region, ops, target, committed);
    };
    let policy = AttributePolicy::from_prefix(prefix.attribute_phase_change)?;
    let dense_now = region_uses_dense_attrs(region)?;
    let current = if dense_now {
        AttributeStorage::Dense
    } else {
        AttributeStorage::Compact
    };
    if current == AttributeStorage::Compact {
        return plan_compact_batch(src, region, ops, policy, target, committed);
    }

    // Reject flagged records before resolving attributes for a dense rebuild.
    if region_has_shared_attr(region)? {
        return Err(Error::EditUnsupported(SHARED_ATTRIBUTE_MESSAGE));
    }

    let (mut set, mut next_index) = read_attr_slots(src, region)?;
    let previous_count = set.len();
    let tracked = prefix.layout.tracks_creation_order();
    let mut released_committed_datatypes = Vec::new();
    for op in ops {
        match op {
            AttrOp::Set {
                name,
                value,
                committed_datatype,
            } => {
                let PreparedAttributeValue {
                    attribute,
                    collections,
                    committed_use,
                } = prepare_attribute_value(
                    region.widths(),
                    name,
                    value,
                    committed_datatype.as_deref(),
                    target,
                    committed.as_mut().map(|(reg, owner)| (&mut **reg, *owner)),
                )?;
                let attribute = SlotAttribute::Prepared {
                    attribute,
                    collections,
                    committed_use,
                };
                match set.get_mut(name) {
                    // Preserve the existing creation index on replacement.
                    Some(slot) => {
                        record_released_slot(
                            &slot.attribute,
                            region.widths(),
                            &mut released_committed_datatypes,
                        )?;
                        slot.attribute = attribute;
                    }
                    None => {
                        let creation_index = tracked.then_some(next_index);
                        if tracked {
                            next_index = bump_creation_index(next_index)?;
                        }
                        set.insert(
                            name.clone(),
                            AttributeSlot {
                                attribute,
                                creation_index,
                            },
                        );
                    }
                }
            }
            AttrOp::Remove { name } => {
                let Some(removed) = set.remove(name) else {
                    return Err(Error::EditUnsupported("attribute to remove was not found"));
                };
                record_released_slot(
                    &removed.attribute,
                    region.widths(),
                    &mut released_committed_datatypes,
                )?;
            }
        }
    }

    if let Some((registry, _)) = committed.as_mut() {
        for slot in set.values() {
            if let SlotAttribute::Prepared {
                committed_use: Some(use_ref),
                ..
            } = &slot.attribute
            {
                registry.register_use(use_ref)?;
            }
        }
    }

    if set.is_empty() {
        return Ok(AttrEdits {
            region: strip_attr_messages(region)?,
            attrs: EditedAttrs::default(),
            replaces_dense_storage: dense_now,
            released_committed_datatypes,
        });
    }
    if policy.select(current, previous_count, set.len(), true) == AttributeStorage::Compact
        && set
            .values()
            .all(|slot| slot.attribute.encoded_size() <= OBJECT_HEADER_MESSAGE_MAX)
    {
        return prepare_compact_attrs(
            region,
            set,
            next_index,
            dense_now,
            released_committed_datatypes,
        );
    }
    prepare_dense_attrs(
        region,
        set,
        next_index,
        dense_now,
        released_committed_datatypes,
    )
}

fn record_released_slot(
    attribute: &SlotAttribute,
    widths: FormatWidths,
    released: &mut Vec<RelativeAddress>,
) -> Result<(), FormatError> {
    if let SlotAttribute::Stored { message, .. } = attribute
        && let DatatypeLocation::Committed(address) = message.datatype_location
    {
        if address.is_undefined(widths.offsets) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: address.get(),
                offset_size: widths.offsets.get(),
            });
        }
        released.push(address);
    }
    Ok(())
}

fn record_released_compact_attr(
    body: &[u8],
    widths: FormatWidths,
    released: &mut Vec<RelativeAddress>,
) -> Result<(), FormatError> {
    if let Some(shared_ref) = AttributeMessage::shared_datatype_reference(body, widths)?
        && let Some(address) = shared_ref.object_header_address()
    {
        if address.is_undefined(widths.offsets) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: address.get(),
                offset_size: widths.offsets.get(),
            });
        }
        released.push(address);
    }
    Ok(())
}

/// A checked attribute value with any heap collections awaiting placement.
struct PreparedAttributeValue {
    attribute: MeasuredAttribute,
    collections: Option<Vec<Vec<u8>>>,
    committed_use: Option<CommittedDatatypeUse>,
}

/// Encodes an attribute value and prepares its variable-length storage at `widths`.
///
/// Retains heap collections separately for address resolution during commit application.
///
/// # Errors
///
/// Returns attribute-name and value-encoding errors, collection-size errors from
/// [`crate::attribute_request::validate_collections`], width-conversion errors from
/// [`crate::attribute_request::prepare_attribute_widths`], or errors from
/// [`write::AttributeBody::new`].
fn prepare_attribute_value(
    widths: FormatWidths,
    name: &str,
    value: &AttrValue,
    committed_datatype: Option<&ObjectPathBuf>,
    target: Option<WritableTarget>,
    committed: Option<(&mut CommittedDatatypeRegistry<'_>, AttrOwner<'_>)>,
) -> Result<PreparedAttributeValue, Error> {
    let mut message = AttributeName::try_from(name)?.build_value(value)?;
    if let Some(target) = target {
        target.require_datatypes([&message.datatype])?;
    }
    let committed_use = match committed_datatype {
        Some(path) => {
            let Some((registry, owner)) = committed else {
                return Err(FormatError::Internal(
                    "committed-datatype attribute planning requires a registry".into(),
                )
                .into());
            };
            let ResolvedCommittedDatatype { location, use_ref } =
                registry.resolve(path, &message.datatype, || owner.mismatch_user(name))?;
            message.datatype_location = location;
            Some(use_ref)
        }
        None => None,
    };
    let collections = hdf5_pure_core::__private::attr_var_len_strings(value)
        .map(type_builders::build_global_heap_collections)
        .transpose()?;
    if let Some(collections) = &collections {
        crate::attribute_request::validate_collections(widths, collections)?;
    }
    crate::attribute_request::prepare_attribute_widths(
        widths,
        core::slice::from_mut(&mut message),
    )?;
    Ok(PreparedAttributeValue {
        attribute: MeasuredAttribute::new(widths, message)?,
        collections,
        committed_use,
    })
}

/// Prepares the complete dense set from stored or edited attribute values.
///
/// # Errors
///
/// Returns the metadata, geometry, and update errors of [`write::DenseAttrs::with_widths`].
/// Propagates record parsing and attribute encoding errors.
fn prepare_dense_attrs(
    original: &OhRegion,
    set: BTreeMap<String, AttributeSlot>,
    next_index: u16,
    replaces_dense_storage: bool,
    released_committed_datatypes: Vec<RelativeAddress>,
) -> Result<AttrEdits, Error> {
    let layout = original.v2_layout().ok_or_else(|| {
        FormatError::Internal("dense attribute storage requires a version 2 object header".into())
    })?;
    let tracked = layout.tracks_creation_order();
    let region = strip_attr_messages(original)?;
    let mut attrs = Vec::with_capacity(set.len());
    let mut indices = Vec::with_capacity(set.len());
    let mut vl = Vec::new();
    let mut committed_datatypes = Vec::new();
    for (i, slot) in set.into_values().enumerate() {
        // Every tracked slot has a creation index read from storage or assigned during editing.
        // The untracked result omits `indices`.
        debug_assert!(
            !tracked || slot.creation_index.is_some(),
            "a tracked object's attribute must carry a creation index"
        );
        indices.push(slot.creation_index.unwrap_or_default());
        let (message, collections, committed_use) = slot.attribute.into_parts();
        if let Some(collections) = collections {
            vl.push((i, collections));
        }
        if let Some(CommittedDatatypeUse::Staged(path)) = committed_use {
            committed_datatypes.push((i, path));
        }
        attrs.push(message);
    }
    let creation = if tracked {
        DenseAttrCreationOrder::Tracked {
            indices,
            max: next_index,
            indexed: layout.indexes_creation_order(),
        }
    } else {
        DenseAttrCreationOrder::Untracked
    };
    let set = DenseAttrSet::new(
        original.widths(),
        attrs,
        creation,
        vl.iter()
            .map(|(attribute, _)| DenseAttrFixup::GlobalHeap {
                attribute: *attribute,
            })
            .chain(committed_datatypes.iter().map(|(attribute, _)| {
                DenseAttrFixup::CommittedDatatype {
                    attribute: *attribute,
                }
            })),
    )?;
    Ok(AttrEdits {
        region,
        attrs: EditedAttrs::Dense(DenseAttrEdit::new(set, vl, committed_datatypes)),
        replaces_dense_storage,
        released_committed_datatypes,
    })
}

fn plan_v1_compact_batch(
    original: &OhRegion,
    ops: &[&AttrOp],
    target: Option<WritableTarget>,
    mut committed: Option<(&mut CommittedDatatypeRegistry<'_>, AttrOwner<'_>)>,
) -> Result<AttrEdits, Error> {
    if ops.is_empty() {
        return Ok(AttrEdits {
            region: original.clone(),
            attrs: EditedAttrs::default(),
            replaces_dense_storage: false,
            released_committed_datatypes: Vec::new(),
        });
    }
    let mut batch = CompactBatch::parse(original)?;
    batch.target = target;
    for (order, op) in ops.iter().enumerate() {
        batch.apply(
            op,
            order,
            committed.as_mut().map(|(reg, owner)| (&mut **reg, *owner)),
        )?;
    }
    if batch.oversized {
        return Err(Error::EditUnsupported(
            "attribute is too large to encode in a version 1 object header",
        ));
    }
    batch.into_compact(committed.map(|(reg, _)| reg))
}

/// Applies ordered edits before selecting storage and reconstructing compact records.
///
/// # Errors
///
/// Returns the operation and storage-planning errors documented by [`plan_attr_ops`].
fn plan_compact_batch(
    src: &(impl OriginalSource + ?Sized),
    original: &OhRegion,
    ops: &[&AttrOp],
    policy: AttributePolicy,
    target: Option<WritableTarget>,
    mut committed: Option<(&mut CommittedDatatypeRegistry<'_>, AttrOwner<'_>)>,
) -> Result<AttrEdits, Error> {
    if ops.is_empty() {
        let count = compact_attr_count(original)?;
        if policy.select(AttributeStorage::Compact, count, count, true) == AttributeStorage::Compact
        {
            return Ok(AttrEdits {
                region: original.clone(),
                attrs: EditedAttrs::default(),
                replaces_dense_storage: false,
                released_committed_datatypes: Vec::new(),
            });
        }
    }
    let mut batch = CompactBatch::parse(original)?;
    batch.target = target;
    let previous_count = batch.count;
    for (order, op) in ops.iter().enumerate() {
        batch.apply(
            op,
            order,
            committed.as_mut().map(|(reg, owner)| (&mut **reg, *owner)),
        )?;
    }
    if !batch.oversized
        && policy.select(AttributeStorage::Compact, previous_count, batch.count, true)
            == AttributeStorage::Compact
    {
        return batch.into_compact(committed.map(|(reg, _)| reg));
    }
    batch.into_replacement(src, policy, previous_count, committed.map(|(reg, _)| reg))
}

/// Original record ranges and the latest staged value of each attribute name.
///
/// Creation indexes are updated as operations are applied. Unchanged original records are copied
/// during reconstruction, and new global heap references are patched during placement.
struct CompactBatch<'a> {
    /// The target bounds applied to newly prepared attribute values.
    target: Option<WritableTarget>,
    original: &'a OhRegion,
    records: Vec<CompactRecord>,
    names: BTreeMap<String, usize>,
    slots: Vec<CompactSlot>,
    /// The number of live records using each creation index.
    indices: BTreeMap<u16, usize>,
    counter: Option<u16>,
    /// Whether an operation assigned a new creation index.
    assigned: bool,
    /// Whether any staged value requires the full attribute-decoding path.
    oversized: bool,
    count: usize,
    /// The start of trailing bytes after the final complete record.
    tail: usize,
}

impl<'a> CompactBatch<'a> {
    /// Parses record boundaries and indexes attribute names and creation indexes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for malformed records or flagged attributes.
    /// Propagates attribute-name parsing errors.
    fn parse(original: &'a OhRegion) -> Result<Self, Error> {
        let mut batch = Self {
            target: None,
            original,
            records: Vec::new(),
            names: BTreeMap::new(),
            slots: Vec::new(),
            indices: BTreeMap::new(),
            counter: find_attribute_info(original)?
                .and_then(|(_, _, info)| info.max_creation_index()),
            assigned: false,
            oversized: false,
            count: 0,
            tail: 0,
        };
        let mut position = 0;
        while let Some(record) = original.next_record(position)? {
            let kind = record.msg_type();
            let range = record.range();
            let body = record.body_range().start;
            let end = range.end;
            let slot = if kind == MessageType::ATTRIBUTE {
                let name = parse_compact_attr_name_from_record(record)?;
                let index = match batch.names.get(&name).copied() {
                    Some(index) => index,
                    None => {
                        let index = batch.slots.len();
                        batch.names.insert(name, index);
                        batch.slots.push(CompactSlot {
                            value: CompactValue::Original,
                            indices: Vec::new(),
                            count: 0,
                            touched: false,
                            order: 0,
                        });
                        index
                    }
                };
                let slot = &mut batch.slots[index];
                if let Some(creation) = record.creation_index() {
                    slot.indices.push(creation);
                    *batch.indices.entry(creation).or_default() += 1;
                }
                slot.count += 1;
                batch.count += 1;
                Some(index)
            } else {
                None
            };
            batch.records.push(CompactRecord {
                range,
                kind,
                body,
                slot,
            });
            position = end;
        }
        batch.tail = position;
        Ok(batch)
    }

    /// Applies an operation and retains its position for final record ordering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a removed name is absent or creation indexes are
    /// exhausted. Propagates attribute-name and encoding errors.
    fn apply(
        &mut self,
        operation: &AttrOp,
        order: usize,
        committed: Option<(&mut CommittedDatatypeRegistry<'_>, AttrOwner<'_>)>,
    ) -> Result<(), Error> {
        let name = match operation {
            AttrOp::Set { name, .. } | AttrOp::Remove { name } => name,
        };
        let prepared = match operation {
            AttrOp::Set {
                name,
                value,
                committed_datatype,
            } => Some(prepare_attribute_value(
                self.original.widths(),
                name,
                value,
                committed_datatype.as_deref(),
                self.target,
                committed,
            )?),
            AttrOp::Remove { .. } => None,
        };
        let index = match self.names.get(name).copied() {
            Some(index) => index,
            None => {
                if prepared.is_none() {
                    return Err(Error::EditUnsupported("attribute to remove was not found"));
                }
                let index = self.slots.len();
                self.names.insert(name.clone(), index);
                self.slots.push(CompactSlot {
                    value: CompactValue::Removed,
                    indices: Vec::new(),
                    count: 0,
                    touched: false,
                    order,
                });
                index
            }
        };
        let slot = &mut self.slots[index];
        match prepared {
            Some(PreparedAttributeValue {
                attribute,
                collections,
                committed_use,
            }) => {
                let max_body = if self.original.is_v1() {
                    OBJECT_HEADER_V1_MESSAGE_BODY_MAX
                } else {
                    OBJECT_HEADER_MESSAGE_MAX
                };
                self.oversized |= attribute.encoded_size > max_body;
                if slot.count == 0
                    && self
                        .original
                        .v2_layout()
                        .is_some_and(MessageRecordLayout::tracks_creation_order)
                {
                    let derived = self
                        .indices
                        .last_key_value()
                        .map_or(0, |(&index, _)| u32::from(index) + 1);
                    let index = u32::from(self.counter.unwrap_or(0)).max(derived).narrow_or_else(|| {
                        Error::EditUnsupported("an object has assigned every attribute creation index its header can record")
                    })?;
                    self.counter = Some(bump_creation_index(index)?);
                    self.assigned = true;
                    slot.indices.push(index);
                    *self.indices.entry(index).or_default() += 1;
                } else if slot.indices.len() > 1 {
                    for index in slot.indices.drain(1..) {
                        if let Some(count) = self.indices.get_mut(&index) {
                            *count -= 1;
                            if *count == 0 {
                                self.indices.remove(&index);
                            }
                        }
                    }
                }
                self.count = self.count - slot.count + 1;
                slot.count = 1;
                slot.value = CompactValue::Prepared {
                    attribute: Box::new(attribute),
                    collections,
                    committed_use,
                };
            }
            None => {
                if slot.count == 0 {
                    return Err(Error::EditUnsupported("attribute to remove was not found"));
                }
                self.count -= slot.count;
                slot.count = 0;
                slot.value = CompactValue::Removed;
                for index in slot.indices.drain(..) {
                    if let Some(count) = self.indices.get_mut(&index) {
                        *count -= 1;
                        if *count == 0 {
                            self.indices.remove(&index);
                        }
                    }
                }
            }
        }
        slot.touched = true;
        slot.order = order;
        Ok(())
    }

    /// Copies unchanged records and prepares the surviving replacements for inline storage.
    ///
    /// # Errors
    ///
    /// Propagates Attribute Info record-splicing errors.
    fn into_compact(
        self,
        mut registry: Option<&mut CommittedDatatypeRegistry<'_>>,
    ) -> Result<AttrEdits, Error> {
        let Self {
            target: _,
            original,
            records,
            names: _,
            slots,
            indices: _,
            counter,
            assigned,
            oversized: _,
            count: _,
            tail,
        } = self;
        let mut region = original.with_bytes(Vec::with_capacity(original.len()));
        let mut released_committed_datatypes = Vec::new();
        let mut has_info = false;
        for CompactRecord {
            range,
            kind,
            body,
            slot,
        } in records
        {
            if slot.is_some_and(|index| slots[index].touched) {
                record_released_compact_attr(
                    &original[body..range.end],
                    original.widths(),
                    &mut released_committed_datatypes,
                )?;
                continue;
            }
            if kind == MessageType::ATTRIBUTE_INFO
                && assigned
                && let Ok(parsed) = AttributeInfoMessage::decode_prefix(
                    &original[body..range.end],
                    original.widths().offsets,
                )
            {
                let mut info = parsed.into_value();
                info.set_max_creation_index(counter);
                if original
                    .v2_layout()
                    .is_some_and(MessageRecordLayout::indexes_creation_order)
                    && !info.indexes_creation_order()
                {
                    info.set_creation_order_index(AttributeCreationOrderIndex::Undefined)?;
                }
                region.push_replaced_body(&original[range], info)?;
                has_info = true;
            } else {
                region.push_bytes(&original[range]);
            }
        }
        let mut surviving: Vec<_> = slots
            .into_iter()
            .filter(|slot| slot.touched && slot.count != 0)
            .collect();
        surviving.sort_unstable_by_key(|slot| slot.order);
        let mut records = Vec::new();
        let mut fixups = Vec::new();
        let mut committed_fixups = Vec::new();
        for slot in surviving {
            let CompactValue::Prepared {
                attribute,
                collections,
                committed_use,
            } = slot.value
            else {
                return Err(FormatError::Internal(
                    "a changed compact attribute has no prepared value".into(),
                )
                .into());
            };
            if let Some(use_ref) = &committed_use
                && let Some(reg) = registry.as_mut()
            {
                reg.register_use(use_ref)?;
            }
            let AppendedAttributeRanges { datatype, values } = attribute.append_record(
                &mut records,
                original.record_format(),
                slot.indices.first().copied().unwrap_or(0),
            )?;
            if let Some(collections) = collections {
                fixups.push(CompactAttrFixup {
                    range: values,
                    collections,
                });
            }
            if let Some(CommittedDatatypeUse::Staged(path)) = committed_use {
                committed_fixups.push(CompactCommittedDatatypeFixup {
                    range: datatype,
                    path,
                });
            }
        }
        records.extend_from_slice(&original[tail..]);
        if assigned && !has_info {
            let info = AttributeInfoMessage::compact(
                original.widths().offsets,
                counter,
                original
                    .v2_layout()
                    .is_some_and(MessageRecordLayout::indexes_creation_order),
            );
            region.push_message(info, MessageFlags::NONE, 0)?;
        }
        Ok(AttrEdits {
            region,
            attrs: EditedAttrs::RebuildCompact(CompactAttrEdit::new(
                records,
                fixups,
                committed_fixups,
            )),
            replaces_dense_storage: false,
            released_committed_datatypes,
        })
    }

    /// Decodes original attributes and prepares the final compact or dense set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if dense storage would prevent reference patching.
    /// Propagates source-read, attribute parsing, and storage-planning errors.
    fn into_replacement(
        self,
        src: &(impl OriginalSource + ?Sized),
        policy: AttributePolicy,
        previous_count: usize,
        mut registry: Option<&mut CommittedDatatypeRegistry<'_>>,
    ) -> Result<AttrEdits, Error> {
        let (mut stored, original_next) = read_attr_slots(src, self.original)?;
        let mut released_committed_datatypes = Vec::new();
        for CompactRecord {
            range, body, slot, ..
        } in &self.records
        {
            if slot.is_some_and(|index| self.slots[index].touched) {
                record_released_compact_attr(
                    &self.original[*body..range.end],
                    self.original.widths(),
                    &mut released_committed_datatypes,
                )?;
            }
        }
        let mut slots: Vec<_> = self.slots.into_iter().map(Some).collect();
        let mut set = BTreeMap::new();
        for (name, index) in self.names {
            let slot = slots[index].take().ok_or_else(|| {
                FormatError::Internal("a compact attribute slot was consumed twice".into())
            })?;
            let slot = match slot.value {
                CompactValue::Original => stored.remove(&name).ok_or_else(|| {
                    FormatError::Internal("an original compact attribute is absent".into())
                })?,
                CompactValue::Prepared {
                    attribute,
                    collections,
                    committed_use,
                } => {
                    if let Some(use_ref) = &committed_use
                        && let Some(reg) = registry.as_mut()
                    {
                        reg.register_use(use_ref)?;
                    }
                    AttributeSlot {
                        attribute: SlotAttribute::Prepared {
                            attribute: *attribute,
                            collections,
                            committed_use,
                        },
                        creation_index: slot.indices.first().copied(),
                    }
                }
                CompactValue::Removed => continue,
            };
            set.insert(name, slot);
        }
        if set.is_empty() {
            return Ok(AttrEdits {
                region: strip_attr_messages(self.original)?,
                attrs: EditedAttrs::default(),
                replaces_dense_storage: false,
                released_committed_datatypes,
            });
        }
        let next = self.counter.unwrap_or(original_next).max(original_next);
        if policy.select(AttributeStorage::Compact, previous_count, set.len(), true)
            == AttributeStorage::Compact
            && set
                .values()
                .all(|slot| slot.attribute.encoded_size() <= OBJECT_HEADER_MESSAGE_MAX)
        {
            return prepare_compact_attrs(
                self.original,
                set,
                next,
                false,
                released_committed_datatypes,
            );
        }
        prepare_dense_attrs(
            self.original,
            set,
            next,
            false,
            released_committed_datatypes,
        )
    }
}

/// A complete original record and its optional attribute-name slot.
struct CompactRecord {
    range: Range<usize>,
    kind: MessageType,
    body: usize,
    slot: Option<usize>,
}

/// The latest value and live creation indexes for one attribute name.
struct CompactSlot {
    value: CompactValue,
    indices: Vec<u16>,
    /// The number of live records for the name, including duplicate original records.
    count: usize,
    touched: bool,
    /// The position of the latest operation on this name.
    order: usize,
}

/// An unchanged original value, a prepared replacement, or a removed attribute.
enum CompactValue {
    Original,
    Prepared {
        attribute: Box<MeasuredAttribute>,
        collections: Option<Vec<Vec<u8>>>,
        committed_use: Option<CommittedDatatypeUse>,
    },
    Removed,
}

/// One attribute and its creation index.
struct AttributeSlot {
    attribute: SlotAttribute,
    /// The attribute's creation index, or `None` for an untracked object.
    creation_index: Option<u16>,
}

/// An attribute with its stored body, or with its measured compact body length and any global
/// heap collections awaiting placement.
enum SlotAttribute {
    Prepared {
        attribute: MeasuredAttribute,
        /// Global heap collections to place for a new variable-length value.
        collections: Option<Vec<Vec<u8>>>,
        committed_use: Option<CommittedDatatypeUse>,
    },
    Stored {
        message: AttributeMessage,
        body: Vec<u8>,
    },
}

impl SlotAttribute {
    fn message(&self) -> &AttributeMessage {
        match self {
            Self::Prepared { attribute, .. } => &attribute.message,
            Self::Stored { message, .. } => message,
        }
    }

    fn encoded_size(&self) -> usize {
        match self {
            Self::Prepared { attribute, .. } => attribute.encoded_size,
            Self::Stored { body, .. } => body.len(),
        }
    }

    fn into_message(self) -> AttributeMessage {
        self.into_parts().0
    }

    /// Returns the message and, for a prepared attribute, its global heap collections awaiting
    /// placement.
    fn into_parts(
        self,
    ) -> (
        AttributeMessage,
        Option<Vec<Vec<u8>>>,
        Option<CommittedDatatypeUse>,
    ) {
        match self {
            Self::Prepared {
                attribute,
                collections,
                committed_use,
            } => (attribute.message, collections, committed_use),
            Self::Stored { message, .. } => (message, None, None),
        }
    }
}

struct AppendedAttributeRanges {
    datatype: Range<usize>,
    values: Range<usize>,
}

/// An owned attribute with its compact body length at the destination file widths.
struct MeasuredAttribute {
    message: AttributeMessage,
    encoded_size: usize,
    widths: FormatWidths,
}

impl MeasuredAttribute {
    /// Checks compact encoding and records the body size without allocating a buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`write::AttributeBody::new`].
    fn new(widths: FormatWidths, message: AttributeMessage) -> Result<Self, FormatError> {
        let encoded_size = write::AttributeBody::new(&message, widths)?.encoded_size();
        Ok(Self {
            message,
            encoded_size,
            widths,
        })
    }

    /// Encodes the attribute directly into an appended object header record, and returns the
    /// range of its element bytes in `records`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if the body exceeds the record's
    /// size field, or [`FormatError::AllocationFailed`] if reserving space for the record fails.
    fn append_record(
        &self,
        records: &mut Vec<u8>,
        format: HeaderRecordFormat,
        creation_index: u16,
    ) -> Result<AppendedAttributeRanges, FormatError> {
        let Self {
            message,
            encoded_size: _,
            widths,
        } = self;
        let body = write::AttributeBody::new(message, *widths)?;
        let start = records.len();
        let (datatype, values) = match format {
            HeaderRecordFormat::V1 => {
                let record = HeaderMessageV1::new(MessageFlags::NONE, body)?;
                let datatype = record.datatype_range();
                let values = record.value_range();
                record.append_to(records)?;
                (datatype, values)
            }
            HeaderRecordFormat::V2(layout) => {
                let record = HeaderMessage::new(layout, MessageFlags::NONE, creation_index, body)?;
                let datatype = record.datatype_range();
                let values = record.value_range();
                record.append_to(records)?;
                (datatype, values)
            }
        };
        Ok(AppendedAttributeRanges {
            datatype: start + datatype.start..start + datatype.end,
            values: start + values.start..start + values.end,
        })
    }
}

/// Reads compact and dense attributes while retaining their encoded bodies.
///
/// Returns the attributes by name and the next creation index. Resolves shared datatype and
/// dataspace fields through `src` while retaining their stored encodings for compact emission.
///
/// # Errors
///
/// Returns [`FormatError::DuplicateAttributeName`] if names repeat, or
/// [`FormatError::UnsupportedMessage`] if an unknown message must be understood for writing.
/// Propagates source-read, parsing, and creation-metadata errors.
fn read_attr_slots(
    src: &(impl OriginalSource + ?Sized),
    region: &OhRegion,
) -> Result<(BTreeMap<String, AttributeSlot>, u16), Error> {
    let resolver = SourceResolver::new(src.physical_view(), AccessMode::ReadWrite, None);
    let mut stored = Vec::new();
    let mut bodies = Vec::new();
    let mut visit = |body: BorrowedBody<'_>, creation_index| {
        stored.push(StoredAttribute {
            message: attribute::decode_attribute(
                body,
                AttributeContext::new(region.widths(), &resolver),
            )?,
            creation_index,
        });
        bodies.push(body.bytes().to_vec());
        Ok(())
    };
    let mut position = 0;
    let mut info = None;
    while let Some(record) = region.next_record(position)? {
        if let Some(id) = record.msg_type().unknown_id()
            && record.flags().must_be_understood(AccessMode::ReadWrite)
        {
            return Err(FormatError::UnsupportedMessage(id).into());
        }
        match record.msg_type() {
            MessageType::ATTRIBUTE => visit(record.body_with_origin(), record.creation_index())?,
            MessageType::ATTRIBUTE_INFO if info.is_none() => {
                info = Some(
                    record
                        .body_with_origin()
                        .decode::<AttributeInfoMessage>(region.widths().offsets)?
                        .into_value(),
                );
            }
            _ => {}
        }
        position = record.body_range().end;
    }
    if let Some(info) = info
        && let Some(heap) = info.fractal_heap_address()
    {
        attribute::visit_dense_attribute_messages_from_source(
            &src.physical_view().stored(),
            AccessMode::ReadWrite,
            &info,
            heap,
            region.widths(),
            None,
            |_| true,
            |data, creation_index| visit(BorrowedBody::exact_object(data), creation_index),
        )?;
    }
    let existing = dense_attr_set(region, stored)?;
    let next = match &existing.creation {
        DenseAttrCreationOrder::Tracked { max, .. } => *max,
        DenseAttrCreationOrder::Untracked => 0,
    };
    let mut slots = BTreeMap::new();
    for (index, (msg, body)) in existing.attrs.into_iter().zip(bodies).enumerate() {
        let slot = AttributeSlot {
            attribute: SlotAttribute::Stored { message: msg, body },
            creation_index: existing.creation.index_at(index),
        };
        if let Some(previous) = slots.insert(slot.attribute.message().name.clone(), slot) {
            return Err(FormatError::DuplicateAttributeName(
                previous.attribute.into_message().name,
            )
            .into());
        }
    }
    Ok((slots, next))
}

/// Prepares inline records and Attribute Info metadata for the complete set.
///
/// Encodes each prepared attribute and copies each stored body byte for byte, with its creation
/// index, preserving the header's prefix properties and unrelated records. Stores undefined heap
/// and index addresses in Attribute Info and preserves its record metadata. Defers new global
/// heap references until placement.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a body exceeds [`OBJECT_HEADER_MESSAGE_MAX`]. Returns
/// [`FormatError::InvalidAttributeCreationCounter`] or
/// [`FormatError::DuplicateAttributeCreationIndex`] for invalid creation metadata. Propagates
/// record-splicing and allocation errors.
fn prepare_compact_attrs(
    original: &OhRegion,
    slots: BTreeMap<String, AttributeSlot>,
    next: u16,
    replaces_dense_storage: bool,
    released_committed_datatypes: Vec<RelativeAddress>,
) -> Result<AttrEdits, Error> {
    let layout = original.v2_layout().ok_or_else(|| {
        FormatError::Internal("compact attribute rebuild requires a version 2 object header".into())
    })?;
    let mut records = Vec::new();
    let mut fixups = Vec::new();
    let mut committed_fixups = Vec::new();
    let mut indices = BTreeSet::new();
    for slot in slots.into_values() {
        if slot.attribute.encoded_size() > OBJECT_HEADER_MESSAGE_MAX {
            return Err(Error::EditUnsupported(
                "attribute is too large to encode in place",
            ));
        }
        let creation_index = if layout.tracks_creation_order() {
            let index = slot.creation_index.ok_or_else(|| {
                FormatError::Internal("a tracked compact attribute has no creation index".into())
            })?;
            if index >= next {
                return Err(FormatError::InvalidAttributeCreationCounter { index, next }.into());
            }
            if !indices.insert(index) {
                return Err(FormatError::DuplicateAttributeCreationIndex(u32::from(index)).into());
            }
            index
        } else {
            0
        };
        match slot.attribute {
            SlotAttribute::Prepared {
                attribute,
                collections,
                committed_use,
            } => {
                let AppendedAttributeRanges { datatype, values } = attribute.append_record(
                    &mut records,
                    original.record_format(),
                    creation_index,
                )?;
                if let Some(collections) = collections {
                    fixups.push(CompactAttrFixup {
                        range: values,
                        collections,
                    });
                }
                if let Some(CommittedDatatypeUse::Staged(path)) = committed_use {
                    committed_fixups.push(CompactCommittedDatatypeFixup {
                        range: datatype,
                        path,
                    });
                }
            }
            SlotAttribute::Stored { body, .. } => HeaderMessage::raw(
                layout,
                MessageFlags::NONE,
                creation_index,
                MessageType::ATTRIBUTE,
                &body,
            )?
            .append_to(&mut records)?,
        }
    }
    let info = AttributeInfoMessage::compact(
        original.widths().offsets,
        layout.tracks_creation_order().then_some(next),
        layout.indexes_creation_order(),
    );
    let mut region = strip_attr_messages(original)?;
    if let Some((start, body, _)) = find_attribute_info(original)? {
        region.push_replaced_body(&original[start..body.end], info)?;
    } else {
        region.push_message(info, MessageFlags::NONE, 0)?;
    }
    Ok(AttrEdits {
        region,
        attrs: EditedAttrs::RebuildCompact(CompactAttrEdit::new(records, fixups, committed_fixups)),
        replaces_dense_storage,
        released_committed_datatypes,
    })
}

/// Returns whether an Attribute Info message identifies dense storage.
///
/// Treats an unparseable Attribute Info message as dense.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
fn region_uses_dense_attrs(region: &OhRegion) -> Result<bool, Error> {
    let mut p = 0;
    while let Some((msg_type, body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::ATTRIBUTE_INFO
            && !matches!(
                attribute::inspect_attribute_info_storage(
                    region.widths().offsets,
                    &region[body..body_end],
                ),
                Ok(AttributeStorage::Compact)
            )
        {
            return Ok(true);
        }
        p = body_end;
    }
    Ok(false)
}

/// Returns whether any Attribute record has nonzero message flags.
///
/// Both compact and dense editing reject such records because the editor cannot preserve
/// their flag semantics when rebuilding attributes.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
pub(super) fn region_has_shared_attr(region: &OhRegion) -> Result<bool, Error> {
    let mut p = 0;
    while let Some(record) = region.next_record(p)? {
        if record.msg_type() == MessageType::ATTRIBUTE && record.flags().get() != 0 {
            return Ok(true);
        }
        p = record.range().end;
    }
    Ok(false)
}

/// Copies the region without Attribute or Attribute Info records.
///
/// Preserves unrelated records and any trailing gap.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
fn strip_attr_messages(region: &OhRegion) -> Result<OhRegion, Error> {
    let mut out = Vec::with_capacity(region.len());
    let mut p = 0;
    while let Some((msg_type, _body, body_end)) = region.next_message(p)? {
        if !matches!(
            msg_type,
            MessageType::ATTRIBUTE | MessageType::ATTRIBUTE_INFO
        ) {
            out.extend_from_slice(&region[p..body_end]);
        }
        p = body_end;
    }
    if p < region.len() {
        out.extend_from_slice(&region[p..]);
    }
    Ok(region.with_bytes(out))
}

/// Reads an object's compact or dense attributes into owned messages.
///
/// Resolves shared messages through `shared_table` and heap addresses using the opened source's
/// effective address map. The caller checks whether the resulting set can be rebuilt after
/// applying any edits. Calls `inspect` after resolving each datatype and before parsing its
/// dataspace or copying its values.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the effective base exceeds the source length.
/// Propagates header parsing, attribute parsing, source-read, and inspection errors.
pub(super) fn read_object_attrs(
    src: &(impl OriginalSource + ?Sized),
    access_mode: AccessMode,
    addr: u64,
    widths: FormatWidths,
    shared_table: Option<&hdf5_pure_format::__private::SohmTable>,
    inspect: impl FnMut(&Datatype) -> Result<(), FormatError>,
) -> Result<Vec<StoredAttribute>, Error> {
    let base = src.address_map();
    let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
        &SourceReader::new(src),
        access_mode,
        addr,
        widths,
        base.effective_base(),
    )?;
    if base.effective_base().get() > src.len() {
        return Err(Error::EditUnsupported(
            "this file's userblock is larger than the file itself",
        ));
    }
    attribute::extract_stored_attributes_with(
        src.physical_view(),
        access_mode,
        &header,
        shared_table,
        inspect,
    )
    .map_err(Error::Format)
}

/// Combines stored attributes with the header's creation-order metadata.
///
/// Preserves stored creation indexes and advances the counter past them. Assigns missing
/// indexes from the next unused value. An untracked header requires no creation-order metadata.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or the next creation
/// index cannot be represented.
pub(super) fn dense_attr_set(
    region: &OhRegion,
    stored: Vec<StoredAttribute>,
) -> Result<StoredAttrSet, Error> {
    let layout = region.v2_layout().ok_or_else(|| {
        FormatError::Internal("dense attribute sets require a version 2 object header".into())
    })?;
    if !layout.tracks_creation_order() {
        return Ok(StoredAttrSet {
            attrs: stored.into_iter().map(|a| a.message).collect(),
            creation: DenseAttrCreationOrder::Untracked,
        });
    }
    let mut next = next_attr_creation_index(region)?;
    let mut attrs = Vec::with_capacity(stored.len());
    let mut indices = Vec::with_capacity(stored.len());
    for StoredAttribute {
        message,
        creation_index,
    } in stored
    {
        let index = match creation_index {
            Some(index) => index,
            None => {
                let index = next;
                next = bump_creation_index(next)?;
                index
            }
        };
        next = next.max(bump_creation_index(index)?);
        attrs.push(message);
        indices.push(index);
    }
    Ok(StoredAttrSet {
        attrs,
        creation: DenseAttrCreationOrder::Tracked {
            indices,
            max: next,
            indexed: layout.indexes_creation_order(),
        },
    })
}

/// Stored attribute messages combined with their header's creation-order metadata.
pub(super) struct StoredAttrSet {
    pub(super) attrs: Vec<AttributeMessage>,
    pub(super) creation: DenseAttrCreationOrder,
}

/// Returns the index after `index`.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if `index` is [`u16::MAX`].
fn bump_creation_index(index: u16) -> Result<u16, Error> {
    index.checked_add(1).ok_or(Error::EditUnsupported(
        "an object has assigned every attribute creation index its header can record",
    ))
}

/// Returns the highest creation index among the region's Attribute records.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
fn highest_attr_creation_index(region: &OhRegion) -> Result<Option<u16>, Error> {
    let mut highest = None;
    let mut p = 0;
    while let Some((msg_type, _body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::ATTRIBUTE {
            highest = highest.max(region.creation_index(p));
        }
        p = body_end;
    }
    Ok(highest)
}

/// Returns the larger of the recorded counter and one past the highest stored index.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or the next index
/// cannot be represented.
pub(super) fn next_attr_creation_index(region: &OhRegion) -> Result<u16, Error> {
    let recorded = find_attribute_info(region)?
        .and_then(|(_, _, info)| info.max_creation_index())
        .unwrap_or(0);
    let derived = highest_attr_creation_index(region)?.map_or(0, |i| u32::from(i) + 1);
    let next = u32::from(recorded).max(derived);
    next.narrow_or_else(|| {
        Error::EditUnsupported(
            "an object has assigned every attribute creation index its header can record",
        )
    })
}

/// Returns the first parsed Attribute Info message, with its record start and body range.
///
/// Returns `None` if every Attribute Info message is absent or unparseable.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
pub(super) fn find_attribute_info(
    region: &OhRegion,
) -> Result<Option<(usize, Range<usize>, AttributeInfoMessage)>, Error> {
    let mut p = 0;
    while let Some((msg_type, body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::ATTRIBUTE_INFO
            && let Ok(parsed) = AttributeInfoMessage::decode_prefix(
                &region[body..body_end],
                region.widths().offsets,
            )
        {
            return Ok(Some((p, body..body_end, parsed.into_value())));
        }
        p = body_end;
    }
    Ok(None)
}

/// Constructs compact Attribute Info metadata at the region's offset width.
///
/// Uses [`next_attr_creation_index`] for tracked headers and undefined addresses for dense
/// storage fields.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or the next creation
/// index cannot be represented.
fn compact_attribute_info(region: &OhRegion) -> Result<AttributeInfoMessage, Error> {
    let layout = region.v2_layout().ok_or_else(|| {
        FormatError::Internal("compact attribute info requires a version 2 object header".into())
    })?;
    Ok(AttributeInfoMessage::compact(
        region.widths().offsets,
        layout
            .tracks_creation_order()
            .then(|| next_attr_creation_index(region))
            .transpose()?,
        layout.indexes_creation_order(),
    ))
}

/// Counts inline Attribute records in a compact region.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region.
fn compact_attr_count(region: &OhRegion) -> Result<usize, Error> {
    let mut count = 0usize;
    let mut p = 0;
    while let Some((msg_type, _body, body_end)) = region.next_message(p)? {
        if msg_type == MessageType::ATTRIBUTE {
            count += 1;
        }
        p = body_end;
    }
    Ok(count)
}

fn parse_compact_attr_name_from_record(record: RegionRecord<'_>) -> Result<String, Error> {
    if record.flags().get() != 0 {
        return Err(Error::EditUnsupported(SHARED_ATTRIBUTE_MESSAGE));
    }
    AttributeMessage::parse_name(record.body())
        .map(AttributeInspection::into_value)
        .map_err(Error::Format)
}

/// Parses the name of an Attribute record with zero message flags.
///
/// The caller passes record and body bounds from the region's message parser. Version 2
/// record fields are defined in "Version 2 Data Object Header Prefix" of the [format
/// specification, version 4.0][spec].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the record has nonzero flags. Returns
/// [`Error::Format`] if the attribute name cannot be parsed.
///
/// # Panics
///
/// Panics if the flags byte is outside `region` or `body..body_end` is not a valid range in it.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[cfg(test)]
pub(super) fn parse_compact_attr_name(
    region: &[u8],
    msg_start: usize,
    body: usize,
    body_end: usize,
) -> Result<String, Error> {
    if region[msg_start + 3] != 0 {
        return Err(Error::EditUnsupported(SHARED_ATTRIBUTE_MESSAGE));
    }
    // Parse the name without resolving committed datatype or dataspace fields.
    AttributeMessage::parse_name(&region[body..body_end])
        .map(AttributeInspection::into_value)
        .map_err(Error::Format)
}

/// The error text for an Attribute record whose message flags prevent editing.
pub(super) const SHARED_ATTRIBUTE_MESSAGE: &str =
    "a target object has a shared attribute message (not editable in place yet)";

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
