use alloc::borrow::Cow;

use hdf5_pure_core::__private::{ReadAt, ResidentReadAt};
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_format::__private::SharedLocation;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver;
use hdf5_pure_format::__private::SohmTable;

use crate::object_header;
use crate::sohm;
use crate::view::PhysicalBytes;
use crate::view::PhysicalView;
use crate::view::StoredBytes;

/// The body of a header message, borrowed from its record or owned after resolving a shared
/// reference.
#[derive(Debug)]
pub enum ResolvedBody<'a> {
    /// The body stored in the message's own record.
    Inline(BorrowedBody<'a>),
    /// The body of the message a shared reference refers to.
    Shared(OwnedBody),
}

impl<'a> ResolvedBody<'a> {
    /// Borrows the body with its origin.
    pub fn as_body(&self) -> BorrowedBody<'_> {
        match self {
            Self::Inline(body) => *body,
            Self::Shared(body) => body.as_body(),
        }
    }

    /// Returns every byte of the body, borrowed for an inline body and owned for a resolved one.
    pub fn into_bytes(self) -> Cow<'a, [u8]> {
        match self {
            Self::Inline(body) => Cow::Borrowed(body.bytes()),
            Self::Shared(body) => Cow::Owned(body.into_bytes()),
        }
    }
}

/// Resolves shared messages by borrowing the resident image at stored addresses.
pub(crate) struct StoredResolver<'a> {
    source: StoredBytes<'a>,
    access_mode: AccessMode,
    widths: FormatWidths,
    sohm: Option<&'a SohmTable>,
}

impl<'a> StoredResolver<'a> {
    /// Creates a resolver that borrows resident object headers and heap metadata.
    ///
    /// `sohm` is the file's shared-message table. A heap reference requires this table.
    /// Read-write access requires complete validation of checksummed direct blocks for managed
    /// heap objects.
    pub(crate) fn new(
        source: StoredBytes<'a>,
        access_mode: AccessMode,
        widths: FormatWidths,
        sohm: Option<&'a SohmTable>,
    ) -> Self {
        Self {
            source,
            access_mode,
            widths,
            sohm,
        }
    }
}

impl SharedResolver for StoredResolver<'_> {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        let Self {
            source,
            access_mode,
            widths,
            sohm: table,
        } = *self;
        let addr = match reference.location {
            SharedLocation::SohmHeap(id) => {
                let table = table.ok_or(FormatError::UnsupportedSohmReference)?;
                return sohm::read_heap_message(source, access_mode, table, target, &id, widths)
                    .map(OwnedBody::exact_object);
            }
            SharedLocation::ObjectHeader(addr) => addr,
        };
        let header = object_header::parse(
            source.metadata_frame().bytes(),
            access_mode,
            addr.get().to_usize()?,
            widths,
        )?;
        select_shared_message(&header, target, addr.get())
    }
}

/// Resolves shared messages through a [`PhysicalView`] and its image format.
///
/// Reads object headers and heap objects through the underlying [`ReadAt`]. Heap
/// references require a [`SohmTable`]. Read-write access requires complete validation of
/// checksummed direct blocks for managed heap objects.
#[derive(Debug)]
pub struct SourceResolver<'a, R: ReadAt<PhysicalAddress> + Copy> {
    physical: PhysicalView<R>,
    resident: Option<StoredBytes<'a>>,
    access_mode: AccessMode,
    sohm: Option<&'a SohmTable>,
}

impl<'a, R: ReadAt<PhysicalAddress> + Copy> SourceResolver<'a, R> {
    /// Creates a resolver that reads metadata through `physical`.
    pub fn new(
        physical: PhysicalView<R>,
        access_mode: AccessMode,
        sohm: Option<&'a SohmTable>,
    ) -> Self {
        Self {
            physical,
            resident: None,
            access_mode,
            sohm,
        }
    }
}

impl<'a, R: ResidentReadAt<'a>> SourceResolver<'a, R> {
    /// Creates a resolver that borrows resident bytes when `physical` exposes them.
    ///
    /// Reads through `physical` when resident bytes are unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the effective base exceeds the resident
    /// image's byte length.
    pub fn with_resident(
        physical: PhysicalView<R>,
        access_mode: AccessMode,
        sohm: Option<&'a SohmTable>,
    ) -> Result<Self, FormatError> {
        Ok(Self {
            resident: physical.resident().map(PhysicalBytes::stored).transpose()?,
            ..Self::new(physical, access_mode, sohm)
        })
    }
}

impl<R: ReadAt<PhysicalAddress> + Copy> SharedResolver for SourceResolver<'_, R> {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        let Self {
            physical,
            resident,
            access_mode,
            sohm: table,
        } = *self;
        let widths = physical.widths();
        if let Some(resident) = resident {
            return StoredResolver::new(resident, access_mode, widths, table)
                .resolve(reference, target);
        }
        let address = match reference.location {
            SharedLocation::SohmHeap(id) => {
                let table = table.ok_or(FormatError::UnsupportedSohmReference)?;
                return sohm::read_heap_message_from_source(
                    &physical.stored(),
                    access_mode,
                    table,
                    target,
                    &id,
                    widths,
                )
                .map(OwnedBody::exact_object);
            }
            SharedLocation::ObjectHeader(address) => address,
        };
        let addresses = physical.address_map();
        let header = object_header::parse_from_source(
            &physical,
            access_mode,
            addresses.to_physical(address)?.get(),
            widths,
            addresses.effective_base(),
        )?;
        select_shared_message(&header, target, address.get())
    }
}

/// Copies the record body of the first inline message of `target_msg_type` in the target header,
/// origin included.
///
/// # Errors
///
/// Returns [`FormatError::SharedMessageMissing`] if the target header has no inline message of
/// that type.
pub(super) fn select_shared_message(
    target_header: &ObjectHeader,
    target_msg_type: MessageType,
    object_header_address: u64,
) -> Result<OwnedBody, FormatError> {
    target_header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == target_msg_type && !msg.flags.is_shared())
        .map(|(_, body)| body.to_owned_body())
        .ok_or(FormatError::SharedMessageMissing {
            object_header_address,
            message_type: target_msg_type.to_u16(),
        })
}
