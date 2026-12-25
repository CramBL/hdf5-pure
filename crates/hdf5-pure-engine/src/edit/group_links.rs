//! Reads compact and dense group links with their encoded names, targets, and creation order.

use alloc::vec::Vec;

use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessageView;
use hdf5_pure_format::__private::LinkProjectionError;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::LinkWireError;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::Parsed;
use hdf5_pure_metadata::__private::group::v2::storage;
use hdf5_pure_metadata::__private::group::v2::storage::DenseLinkInspectionError;

use super::object_header::{OhRegion, V1_MESSAGE_ALIGNMENT};
use crate::error::{Error, FormatError};
use crate::source::OriginalSource;

/// Reads the group's links and checks their storage metadata for editing.
///
/// Derives dense-storage coordinates from the opened source's captured address map.
/// Reads metadata through the original source's metadata operation, preserving ownership,
/// physical ranges, and cache behavior.
///
/// Dense storage is limited to unfiltered managed objects with seven-byte heap IDs and
/// encoded links of at most 4096 bytes. Checks the name index and any creation-order index
/// against the link bodies and heap object count.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the region describes a dataset, link metadata is
/// inconsistent or unsupported, a link has a user-defined kind, or the Link Info message is absent.
/// Returns parsing and source-read errors from the object-header, heap, and index readers.
pub(super) fn inspect(
    source: &(impl OriginalSource + ?Sized),
    widths: FormatWidths,
    region: &OhRegion,
) -> Result<GroupLinkStorage, Error> {
    let mut info = None;
    let mut group_info = false;
    let mut links = Vec::new();
    let mut pos = 0;
    let is_v1 = region.is_v1();
    while let Some(record) = region.next_record(pos)? {
        match record.msg_type() {
            MessageType::LINK_INFO | MessageType::GROUP_INFO | MessageType::LINK
                if !record.flags().difference(MessageFlags::CONSTANT).is_empty() =>
            {
                return Err(Error::EditUnsupported(
                    "a group's link metadata has object-header flags this editor cannot reproduce",
                ));
            }
            MessageType::LINK_INFO => {
                if info.replace(record.body()).is_some() {
                    return Err(Error::EditUnsupported(
                        "a group has repeated link-info messages",
                    ));
                }
            }
            MessageType::GROUP_INFO => {
                if group_info {
                    return Err(Error::EditUnsupported(
                        "a group has repeated group-info messages",
                    ));
                }
                phase_change_for_version(region.version(), record.body())?;
                group_info = true;
            }
            MessageType::LINK => {
                let wire = if is_v1 {
                    let parsed = LinkMessageView::decode_prefix(record.body(), widths.offsets)
                        .map_err(|error| storage_error(LinkWireError::from(error)))?;
                    if has_v1_trailing_bytes(record.body(), parsed.consumed()) {
                        return Err(storage_error(LinkStorageError::TrailingBytes));
                    }
                    parsed.into_value()
                } else {
                    LinkMessageView::decode_frame(record.body(), widths.offsets)
                        .map_err(storage_error)?
                };
                links.push(OwnedLink::try_from(&wire).map_err(storage_error)?);
            }
            MessageType::SYMBOL_TABLE => {
                return Err(Error::EditUnsupported(
                    "a group mixes symbol-table storage with modern link storage",
                ));
            }
            MessageType::DATA_LAYOUT => {
                return Err(Error::EditUnsupported(
                    "a target path names a dataset, not a group",
                ));
            }
            _ => {}
        }
        pos = record.body_range().end;
    }
    let info_bytes = info.ok_or(Error::EditUnsupported(
        "a target group's object header has no link-info message",
    ))?;
    let storage = if is_v1 {
        let parsed = LinkInfoMessage::decode_prefix(info_bytes, widths.offsets)
            .map_err(|error| storage_error(LinkStorageError::from(error)))?;
        if has_v1_trailing_bytes(info_bytes, parsed.consumed()) {
            return Err(storage_error(LinkStorageError::TrailingBytes));
        }
        GroupLinkStorage::from_info(&parsed.into_value()).map_err(storage_error)?
    } else {
        GroupLinkStorage::parse(info_bytes, Vec::new(), widths.offsets).map_err(storage_error)?
    };
    let info = storage.info();
    if let Some(heap) = info.fractal_heap_address() {
        if !links.is_empty() {
            return Err(Error::EditUnsupported(
                "a group mixes compact and dense links",
            ));
        }
        links = storage::read_dense(&source.physical_view().stored(), widths, &info, heap)
            .map_err(dense_link_error)?;
    }
    storage.with_links(links).map_err(storage_error)
}

pub(super) fn phase_change_for_version(
    version: ObjectHeaderVersion,
    bytes: &[u8],
) -> Result<GroupPhaseChange, Error> {
    match version {
        ObjectHeaderVersion::One => {
            let parsed = GroupInfo::decode_prefix(bytes, ()).map_err(group_info_error)?;
            if has_v1_trailing_bytes(bytes, parsed.consumed()) {
                return Err(Error::EditUnsupported(
                    "a group's group-info message uses an unsupported encoding",
                ));
            }
            Ok(Parsed::into_value(parsed).phase_change())
        }
        ObjectHeaderVersion::Two => phase_change(bytes),
    }
}

fn has_v1_trailing_bytes(bytes: &[u8], consumed: usize) -> bool {
    bytes.len() - consumed >= V1_MESSAGE_ALIGNMENT
}

/// Reads the Group Info thresholds and converts parse errors for the editor.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the message has an unsupported encoding or its
/// minimum dense threshold exceeds its maximum compact threshold.
pub(super) fn phase_change(bytes: &[u8]) -> Result<GroupPhaseChange, Error> {
    GroupInfo::decode_frame(bytes, ())
        .map(|info| info.phase_change())
        .map_err(group_info_error)
}

pub(super) fn group_info_error(error: FormatError) -> Error {
    if matches!(error, FormatError::InvalidGroupInfoLength { expected, actual } if actual < expected)
    {
        Error::EditUnsupported("a group's group-info message is truncated")
    } else if matches!(error, FormatError::InvalidGroupInfoThresholds { .. }) {
        Error::EditUnsupported(
            "a group's minimum dense threshold exceeds its maximum compact threshold",
        )
    } else if matches!(
        error,
        FormatError::InvalidGroupInfoFlags(_)
            | FormatError::InvalidGroupInfoVersion(_)
            | FormatError::InvalidGroupInfoLength { .. }
            | FormatError::TrailingMetadataBytes { .. }
    ) {
        Error::EditUnsupported("a group's group-info message uses an unsupported encoding")
    } else {
        error.into()
    }
}

/// Maps a link projection or storage error to an editor error.
///
/// Propagates underlying [`FormatError`] values and reports unsupported link kinds,
/// creation-order policies, or storage metadata as [`Error::EditUnsupported`].
pub(super) fn storage_error(error: impl Into<LinkEditError>) -> Error {
    match error.into() {
        LinkEditError::Projection(LinkProjectionError::Format(error))
        | LinkEditError::Storage(LinkStorageError::Format(error)) => error.into(),
        LinkEditError::Projection(LinkProjectionError::UnsupportedKind(_)) => {
            Error::EditUnsupported("a group's user-defined links cannot be reproduced")
        }
        LinkEditError::Storage(
            LinkStorageError::CreationOrderCounterRange { .. }
            | LinkStorageError::IndexingWithoutTracking,
        ) => Error::EditUnsupported("a group's link creation-order policy cannot be reproduced"),
        LinkEditError::Storage(_) => {
            Error::EditUnsupported("a group's links or link-info metadata cannot be reproduced")
        }
    }
}

/// Maps a [`DenseLinkInspectionError`] to an editor error.
///
/// Propagates underlying [`FormatError`] values and reports unsupported or inconsistent dense
/// link structures as [`Error::EditUnsupported`].
fn dense_link_error(error: DenseLinkInspectionError) -> Error {
    match error {
        DenseLinkInspectionError::CreationIndexEncoding => Error::EditUnsupported(
            "a group's creation-order index uses an unsupported record encoding",
        ),
        DenseLinkInspectionError::CreationIndexIncomplete => {
            Error::EditUnsupported("a group's creation-order index omits links")
        }
        DenseLinkInspectionError::CreationIndexMismatch => {
            Error::EditUnsupported("a group's creation-order index disagrees with its links")
        }
        DenseLinkInspectionError::DuplicateCreationIndex => {
            Error::EditUnsupported("a group's links have repeated creation indexes")
        }
        DenseLinkInspectionError::Format(error) => error.into(),
        DenseLinkInspectionError::HeapFeaturesUnsupported => Error::EditUnsupported(
            "a group's fractal heap uses filters, huge objects, or tiny objects",
        ),
        DenseLinkInspectionError::HeapFlagsUnsupported => {
            Error::EditUnsupported("a group's fractal heap uses unsupported flags")
        }
        DenseLinkInspectionError::ManagedObjectCountMismatch => {
            Error::EditUnsupported("a group's heap and name index have different link counts")
        }
        DenseLinkInspectionError::ManagedObjectTooLarge => {
            Error::EditUnsupported("a group's link exceeds the supported managed object size")
        }
        DenseLinkInspectionError::MissingNameIndex => {
            Error::EditUnsupported("a dense group has no name index")
        }
        DenseLinkInspectionError::NameIndexEncoding => {
            Error::EditUnsupported("a group's name index uses an unsupported record encoding")
        }
        DenseLinkInspectionError::NameIndexInconsistent => {
            Error::EditUnsupported("a group's name index has inconsistent keys")
        }
        DenseLinkInspectionError::NonManagedHeapId => {
            Error::EditUnsupported("a group's link uses a non-managed heap ID")
        }
        DenseLinkInspectionError::Projection(error) => storage_error(error),
        DenseLinkInspectionError::Wire(error) => storage_error(error),
    }
}

/// A link projection or storage error converted by [`storage_error`].
pub(super) enum LinkEditError {
    Projection(LinkProjectionError),
    Storage(LinkStorageError),
}

impl From<LinkProjectionError> for LinkEditError {
    fn from(error: LinkProjectionError) -> Self {
        Self::Projection(error)
    }
}

impl From<LinkStorageError> for LinkEditError {
    fn from(error: LinkStorageError) -> Self {
        Self::Storage(error)
    }
}

impl From<LinkWireError> for LinkEditError {
    fn from(error: LinkWireError) -> Self {
        Self::Storage(error.into())
    }
}
