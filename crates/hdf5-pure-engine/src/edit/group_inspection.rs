//! Group inspection hooks for libhdf5 crosschecks.

use std::path::Path;

use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_metadata::__private::group::v2 as group_v2;

use crate::File;
use crate::edit::WriteEngine;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_lock::FileLocking;
use crate::object_path::ObjectPath;
use crate::source::OriginalSource as _;

/// A group's stored address, link metadata, and Group Info message body.
pub(super) struct GroupLinkInspection {
    /// The address used by hard links to this group.
    pub(super) object_header_address: RelativeAddress,
    /// Links with their encoded names, targets, and creation indexes.
    pub(super) links: GroupLinkStorage,
    /// The Group Info message body, including any stored phase-change thresholds.
    pub(super) group_info: Vec<u8>,
}

/// Opens a file and reads a group's links and storage metadata for crosschecks.
///
/// Resolves `group_path` through hard links.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the target is a dataset or its link metadata cannot
/// be reproduced by the editor. Returns opening, path-resolution, parsing, and source-read
/// errors from the editor. Returns [`FormatError::Internal`] if the inspected group has no
/// Group Info message.
pub(super) fn inspect_group_links(
    path: &Path,
    group_path: &str,
) -> Result<GroupLinkInspection, Error> {
    let engine = WriteEngine::open_with_locking(path, FileLocking::Enabled)?;
    let address = group_v2::resolve_path_any(
        engine.opened_source().physical_view(),
        AccessMode::ReadWrite,
        engine.superblock(),
        &ObjectPath::parse(group_path)?,
    )
    .map(PhysicalAddress::new)?;
    let widths = engine.widths();
    let chunks = super::object_header::read_header_chunks(
        &engine.image(),
        address,
        engine.address_map(),
        widths,
    )?;
    let info = if chunks.has_symbol_table()? {
        let region = chunks.to_region(widths)?;
        engine.convert_symbol_table_region(&region)?.info
    } else {
        let mut region = chunks.to_region(widths)?;
        let links = super::group_links::inspect(&engine.opened_source(), widths, &region)?;
        super::group::ensure_group_info(&mut region)?;
        super::group::GroupInfo { region, links }
    };
    let mut pos = 0;
    while let Some(record) = info.region.next_record(pos)? {
        if record.msg_type() == MessageType::GROUP_INFO {
            return Ok(GroupLinkInspection {
                object_header_address: engine.address_map().to_stored(address)?,
                links: info.links,
                group_info: record.body().to_vec(),
            });
        }
        pos = record.body_range().end;
    }
    Err(FormatError::Internal("inspected group has no Group Info message".into()).into())
}

/// Opens an editing session for the group-link crosschecks.
///
/// # Errors
///
/// Returns [`Error::Io`] if `path` cannot be opened for reading and writing. Returns locking,
/// format, and configuration errors from the editor.
pub(super) fn open_group_inspection(path: &Path) -> Result<File, Error> {
    File::open_rw(path)
}
