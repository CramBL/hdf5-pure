use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec::Vec;

use hdf5_pure_core::Datatype;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::group::v2::ResolveError;
use hdf5_pure_metadata::__private::object_header;

use super::staging::StagedEdits;
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::{OpenedSource, OriginalSource as _, SourceReader};

pub(in crate::edit) enum RecordCommittedDatatypeRef {
    None,
    Referenced(RelativeAddress),
    SharedNonDatatypeObjectHeader,
    UndefinedTarget(RelativeAddress),
    UninspectableShared,
    UnknownNonShared,
}

pub(in crate::edit) fn inspect_record_committed_datatype(
    msg_type: MessageType,
    flags: MessageFlags,
    body: &[u8],
    widths: FormatWidths,
) -> Result<RecordCommittedDatatypeRef, FormatError> {
    if !msg_type.is_known() {
        return Ok(if flags.is_shared() {
            RecordCommittedDatatypeRef::UninspectableShared
        } else {
            RecordCommittedDatatypeRef::UnknownNonShared
        });
    }
    match msg_type {
        MessageType::DATATYPE if flags.is_shared() => Ok(classify_shared_datatype_ref(
            SharedMessageRef::decode_prefix(body, widths)?.into_value(),
            widths,
        )),
        MessageType::ATTRIBUTE if flags.is_shared() => {
            Ok(RecordCommittedDatatypeRef::UninspectableShared)
        }
        MessageType::ATTRIBUTE => Ok(
            match AttributeMessage::shared_datatype_reference(body, widths)? {
                Some(reference) => classify_shared_datatype_ref(reference, widths),
                None => RecordCommittedDatatypeRef::None,
            },
        ),
        _ if flags.is_shared() => Ok(
            match SharedMessageRef::decode_prefix(body, widths)?
                .into_value()
                .object_header_address()
            {
                Some(address) if address.is_undefined(widths.offsets) => {
                    RecordCommittedDatatypeRef::UndefinedTarget(address)
                }
                Some(_) => RecordCommittedDatatypeRef::SharedNonDatatypeObjectHeader,
                None => RecordCommittedDatatypeRef::None,
            },
        ),
        _ => Ok(RecordCommittedDatatypeRef::None),
    }
}

fn classify_shared_datatype_ref(
    reference: SharedMessageRef,
    widths: FormatWidths,
) -> RecordCommittedDatatypeRef {
    match reference.object_header_address() {
        Some(address) if address.is_undefined(widths.offsets) => {
            RecordCommittedDatatypeRef::UndefinedTarget(address)
        }
        Some(address) => RecordCommittedDatatypeRef::Referenced(address),
        None => RecordCommittedDatatypeRef::None,
    }
}

#[derive(Clone, Debug)]
pub(in crate::edit) enum CommittedDatatypeUse {
    Existing(PhysicalAddress),
    Staged(ObjectPathBuf),
}

pub(in crate::edit) struct ResolvedCommittedDatatype {
    pub(in crate::edit) location: DatatypeLocation,
    pub(in crate::edit) use_ref: CommittedDatatypeUse,
}

impl ResolvedCommittedDatatype {
    pub(in crate::edit) fn into_target(self) -> Result<DatasetCommittedTarget, FormatError> {
        match (self.location, self.use_ref) {
            (DatatypeLocation::Committed(stored), CommittedDatatypeUse::Existing(_)) => {
                Ok(DatasetCommittedTarget::Existing(stored))
            }
            (_, CommittedDatatypeUse::Staged(path)) => Ok(DatasetCommittedTarget::Staged(path)),
            _ => Err(FormatError::Internal(
                "resolved existing committed datatype has an inline location".into(),
            )),
        }
    }
}

pub(in crate::edit) enum DatasetCommittedTarget {
    Existing(RelativeAddress),
    Staged(ObjectPathBuf),
}

impl DatasetCommittedTarget {
    pub(in crate::edit) fn resolve(
        self,
        placed_paths: &BTreeMap<ObjectPathBuf, ObjectId>,
        base: AddressMap,
    ) -> Result<DatatypeLocation, Error> {
        let stored = match self {
            Self::Existing(stored) => stored,
            Self::Staged(path) => {
                let id = placed_paths.get(&path).ok_or_else(|| {
                    FormatError::Internal(
                        "a same-commit committed datatype has not been placed".into(),
                    )
                })?;
                base.to_stored(id.header_address())?
            }
        };
        Ok(DatatypeLocation::Committed(stored))
    }
}

#[derive(Clone, Copy)]
pub(in crate::edit) enum AttrOwner<'a> {
    Dataset(&'a ObjectPathBuf),
    Group(&'a ObjectPathBuf),
}

impl AttrOwner<'_> {
    pub(in crate::edit) fn mismatch_user(self, attr_name: &str) -> String {
        match self {
            Self::Group(path) if path.is_empty() => format!("root attribute {attr_name:?}"),
            Self::Group(path) => {
                format!("attribute {attr_name:?} of group {:?}", path.to_string())
            }
            Self::Dataset(path) => {
                format!("attribute {attr_name:?} of dataset {:?}", path.to_string())
            }
        }
    }
}

pub(in crate::edit) struct PlannedCommittedDatatype {
    pub(in crate::edit) path: ObjectPathBuf,
    pub(in crate::edit) datatype: Datatype,
    pub(in crate::edit) references: u32,
}

pub(in crate::edit) struct CommittedDatatypeRegistry<'a> {
    opened: &'a OpenedSource<'a>,
    superblock: &'a Superblock,
    widths: FormatWidths,
    staged_edits: &'a StagedEdits,
    staged: BTreeMap<ObjectPathBuf, StagedCommittedEntry<'a>>,
    existing: BTreeMap<ObjectPathBuf, ExistingCommittedEntry>,
    existing_increments: BTreeMap<PhysicalAddress, u32>,
}

impl<'a> CommittedDatatypeRegistry<'a> {
    pub(in crate::edit) fn new(
        opened: &'a OpenedSource<'a>,
        superblock: &'a Superblock,
        widths: FormatWidths,
        staged_edits: &'a StagedEdits,
    ) -> Self {
        let mut staged = BTreeMap::new();
        for entry in staged_edits.committed_datatypes() {
            staged.insert(
                entry.parent.join(&entry.name),
                StagedCommittedEntry {
                    datatype: &entry.datatype,
                    references: 1,
                },
            );
        }
        Self {
            opened,
            superblock,
            widths,
            staged_edits,
            staged,
            existing: BTreeMap::new(),
            existing_increments: BTreeMap::new(),
        }
    }

    pub(in crate::edit) fn resolve(
        &mut self,
        path: &ObjectPathBuf,
        expected: &Datatype,
        user: impl FnOnce() -> String,
    ) -> Result<ResolvedCommittedDatatype, Error> {
        if let Some(entry) = self.staged.get(path) {
            let committed = write::Datatype::new(entry.datatype, self.widths.offsets)?;
            if !committed.matches_datatype(expected)? {
                return Err(FormatError::CommittedDatatypeMismatch {
                    path: path.to_string(),
                    user: user(),
                }
                .into());
            }
            return Ok(ResolvedCommittedDatatype {
                location: DatatypeLocation::Committed(RelativeAddress::ZERO),
                use_ref: CommittedDatatypeUse::Staged(path.clone()),
            });
        }

        if path.is_empty()
            || self
                .staged_edits
                .deletes()
                .iter()
                .any(|deleted| path.starts_with(deleted))
        {
            return Err(FormatError::UnknownCommittedDatatype(path.to_string()).into());
        }

        if !self.existing.contains_key(path) {
            let entry = self.load_existing(path)?;
            self.existing.insert(path.clone(), entry);
        }
        let entry = self.existing.get(path).ok_or_else(|| {
            FormatError::Internal("a cached committed datatype disappeared".into())
        })?;
        let committed = write::Datatype::new(&entry.datatype, self.widths.offsets)?;
        if !committed.matches_datatype(expected)? {
            return Err(FormatError::CommittedDatatypeMismatch {
                path: path.to_string(),
                user: user(),
            }
            .into());
        }
        Ok(ResolvedCommittedDatatype {
            location: DatatypeLocation::Committed(entry.stored),
            use_ref: CommittedDatatypeUse::Existing(entry.physical),
        })
    }

    pub(in crate::edit) fn register_use(
        &mut self,
        use_ref: &CommittedDatatypeUse,
    ) -> Result<(), Error> {
        match use_ref {
            CommittedDatatypeUse::Staged(path) => {
                let entry = self.staged.get_mut(path).ok_or_else(|| {
                    FormatError::Internal("a resolved staged committed datatype is absent".into())
                })?;
                entry.references =
                    entry
                        .references
                        .checked_add(1)
                        .ok_or(Error::EditUnsupported(
                            "the planned reference count does not fit its stored field",
                        ))?;
            }
            CommittedDatatypeUse::Existing(physical) => {
                let count = self.existing_increments.entry(*physical).or_insert(0);
                *count = count.checked_add(1).ok_or(Error::EditUnsupported(
                    "the planned reference count does not fit its stored field",
                ))?;
            }
        }
        Ok(())
    }

    pub(in crate::edit) fn merge_increments(
        &self,
        stage_3a_increments: &mut BTreeMap<PhysicalAddress, u32>,
    ) -> Result<(), Error> {
        for (&physical, &delta) in &self.existing_increments {
            let entry = stage_3a_increments.entry(physical).or_insert(0);
            *entry = entry.checked_add(delta).ok_or(Error::EditUnsupported(
                "the planned reference count does not fit its stored field",
            ))?;
        }
        Ok(())
    }

    pub(in crate::edit) fn into_planned_staged(
        self,
    ) -> Result<Vec<PlannedCommittedDatatype>, Error> {
        let mut out = Vec::with_capacity(self.staged_edits.committed_datatypes().len());
        for staged in self.staged_edits.committed_datatypes() {
            let path = staged.parent.join(&staged.name);
            let entry = self.staged.get(&path).ok_or_else(|| {
                FormatError::Internal("a staged committed datatype is absent from registry".into())
            })?;
            out.push(PlannedCommittedDatatype {
                path,
                datatype: staged.datatype.clone(),
                references: entry.references,
            });
        }
        Ok(out)
    }

    fn load_existing(&self, path: &ObjectPathBuf) -> Result<ExistingCommittedEntry, Error> {
        let physical = self.opened.physical_view();
        let resolved = match physical.resident() {
            Some(bytes) => group_v2::resolve_path_any_from_bytes(
                bytes,
                AccessMode::ReadWrite,
                self.superblock,
                self.widths,
                &path.as_path(),
            ),
            None => group_v2::resolve_path_any(
                physical,
                AccessMode::ReadWrite,
                self.superblock,
                &path.as_path(),
            ),
        };
        let phys = match resolved {
            Ok(addr) => PhysicalAddress::new(addr),
            Err(
                ResolveError::Format(FormatError::PathNotFound(_))
                | ResolveError::NotAGroup(_)
                | ResolveError::NotFound(_),
            ) => {
                return Err(FormatError::UnknownCommittedDatatype(path.to_string()).into());
            }
            Err(error) => return Err(Error::from(error)),
        };

        let base = self.opened.address_map();
        let mut keep_classification = |msg_type: MessageType, _: BorrowedBody<'_>| {
            matches!(
                msg_type,
                MessageType::DATATYPE
                    | MessageType::DATA_LAYOUT
                    | MessageType::SYMBOL_TABLE
                    | MessageType::LINK_INFO
                    | MessageType::LINK
                    | MessageType::GROUP_INFO
            )
        };
        let header = object_header::parse_from_source_filtered(
            &SourceReader::new(self.opened),
            AccessMode::ReadWrite,
            phys.get(),
            self.widths,
            base.effective_base(),
            MessageFilter::Only(&mut keep_classification),
        )?;
        if !header.is_named_datatype() {
            return Err(FormatError::UnknownCommittedDatatype(path.to_string()).into());
        }
        let mut datatypes = header
            .message_bodies()
            .filter(|(msg, _)| msg.msg_type == MessageType::DATATYPE);
        let Some((msg, body)) = datatypes.next() else {
            return Err(FormatError::UnknownCommittedDatatype(path.to_string()).into());
        };
        if msg.flags.is_shared() || datatypes.next().is_some() {
            return Err(FormatError::UnknownCommittedDatatype(path.to_string()).into());
        }
        let datatype = body
            .decode::<read::Datatype>(())?
            .into_value()
            .into_datatype();
        let stored = base.to_stored(phys)?;
        Ok(ExistingCommittedEntry {
            physical: phys,
            stored,
            datatype,
        })
    }
}

struct StagedCommittedEntry<'a> {
    datatype: &'a Datatype,
    references: u32,
}

struct ExistingCommittedEntry {
    physical: PhysicalAddress,
    stored: RelativeAddress,
    datatype: Datatype,
}
