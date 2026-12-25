//! Uses of committed datatypes in prepared object copies.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use core::marker::PhantomData;
use core::num::NonZeroU64;

use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::SharedMessageRef;

use super::CopyTree;
use crate::edit::object_header;
use crate::error::{Error, FormatError};

impl CopyTree {
    /// Counts the committed-datatype references retained by this copy.
    ///
    /// The caller passes the widths of the copy's source. Examines retained header records and
    /// normalized dense attributes. Returns `None` for unknown records, whole shared attribute
    /// records, object-header references in whole shared non-datatype records, or undefined
    /// targets. Returns `Some` with zero targets for a complete empty inventory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a header record is truncated. Propagates other
    /// header-record, attribute, and shared-reference framing errors. Returns [`Error::Format`]
    /// with [`FormatError::Internal`] if a use count overflows.
    ///
    /// # Performance
    ///
    /// Traverses each retained node and header record at most once. Allocates lookup storage for
    /// committed targets and retains one ordered map of distinct targets and positive
    /// multiplicities. Initial copy reads, owned copy storage, and value decoding are separate costs.
    pub(in crate::edit) fn datatype_users(
        &self,
        widths: FormatWidths,
    ) -> Result<Option<CopiedDatatypeUsers<'_>>, Error> {
        let Self { descendants, root } = self;
        let mut users = BTreeMap::new();
        for node in core::iter::once(root).chain(descendants) {
            for attr in node.dense_attrs().attrs() {
                if let DatatypeLocation::Committed(address) = attr.datatype_location {
                    if address.is_undefined(widths.offsets) {
                        return Ok(None);
                    }
                    add_user(&mut users, address)?;
                }
            }
            let region = node.region();
            let Some(layout) = region.v2_layout() else {
                return Ok(None);
            };
            let mut pos = 0;
            while let Some(record) = layout
                .next_message(region, pos)
                .map_err(object_header::record_error)?
            {
                if !record.msg_type().is_known() {
                    return Ok(None);
                }
                let reference = match record.msg_type() {
                    MessageType::DATATYPE if record.flags().is_shared() => {
                        Some(SharedMessageRef::decode_prefix(record.body(), widths)?.into_value())
                    }
                    MessageType::ATTRIBUTE if record.flags().is_shared() => return Ok(None),
                    MessageType::ATTRIBUTE => {
                        AttributeMessage::shared_datatype_reference(record.body(), widths)?
                    }
                    _ if record.flags().is_shared() => {
                        if SharedMessageRef::decode_prefix(record.body(), widths)?
                            .into_value()
                            .object_header_address()
                            .is_some()
                        {
                            return Ok(None);
                        }
                        None
                    }
                    _ => None,
                };
                if let Some(address) = reference
                    .as_ref()
                    .and_then(SharedMessageRef::object_header_address)
                {
                    if address.is_undefined(widths.offsets) {
                        return Ok(None);
                    }
                    add_user(&mut users, address)?;
                }
                pos = record.body_range().end;
            }
        }
        Ok(Some(CopiedDatatypeUsers {
            users,
            copy: PhantomData,
        }))
    }
}

/// Complete committed-datatype use counts associated with an immutable [`CopyTree`].
///
/// The original copy remains immutably borrowed for the summary's lifetime. Source freshness,
/// allocation ownership, and count-write permission require separate proofs.
pub(in crate::edit) struct CopiedDatatypeUsers<'copy> {
    users: BTreeMap<RelativeAddress, NonZeroU64>,
    copy: PhantomData<&'copy CopyTree>,
}

impl CopiedDatatypeUsers<'_> {
    /// Returns distinct stored targets and their positive multiplicities in address order.
    pub(in crate::edit) fn users(
        &self,
    ) -> impl Iterator<Item = (RelativeAddress, NonZeroU64)> + '_ {
        self.users.iter().map(|(&address, &count)| (address, count))
    }
}

/// Adds one use of `address`, preserving positive multiplicities.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if the existing count overflows.
fn add_user(
    users: &mut BTreeMap<RelativeAddress, NonZeroU64>,
    address: RelativeAddress,
) -> Result<(), FormatError> {
    match users.entry(address) {
        Entry::Occupied(mut entry) => {
            let count = entry.get().checked_add(1).ok_or_else(|| {
                FormatError::Internal("copied datatype user count overflows".into())
            })?;
            entry.insert(count);
        }
        Entry::Vacant(entry) => {
            entry.insert(NonZeroU64::MIN);
        }
    }
    Ok(())
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
