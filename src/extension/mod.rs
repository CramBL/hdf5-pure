//! Decoded superblock-extension facts within an unchanged source phase.

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::ObjectHeaderChunk;
use hdf5_pure_format::__private::TypedBody;

use crate::access_mode::AccessMode;
use crate::address::MetadataContext;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::file_space_info::FileSpaceInfo;
use crate::message_type::MessageType;
use crate::metadata_acquisition::{AcquisitionMetadata, BorrowedAcquisition, ByteAcquisition};
use crate::object_header::MessageFilter;
use crate::object_header::ObjectHeader;
use crate::sohm;
use crate::sohm::SharedMessageTableMessage;
use crate::sohm::SohmTable;
use crate::source::PhysicalSource;
use crate::superblock::Superblock;
use crate::width::FormatWidths;

/// Independent first-message outcomes from one superblock-extension header parse.
///
/// Header parsing completes before a summary is returned. File Space Info and Shared Message
/// Table decoding errors are stored independently. Retaining the [`ByteAcquisition`] keeps the
/// image unchanged while the summary is in use.
pub(crate) struct ExtensionSummary<A: ByteAcquisition> {
    _source: A,
    address: PhysicalAddress,
    file_space: Result<Option<FileSpaceInfo>, FormatError>,
    shared_table: Result<Option<SharedMessageTableMessage>, FormatError>,
}

impl<A: ByteAcquisition> ExtensionSummary<A> {
    /// Reads the first File Space Info and Shared Message Table bodies during a complete parse.
    ///
    /// Decodes the selected bodies without retaining raw messages. An optional observer receives
    /// borrowed chunk views from the same traversal.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`read_header`]. Message-body errors remain
    /// separate outcomes in the returned summary.
    pub(crate) fn read(
        source: A,
        mode: AccessMode,
        address: PhysicalAddress,
        context: MetadataContext,
        observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<Self, FormatError> {
        Self::read_selected(
            source,
            mode,
            address,
            context,
            observer,
            FileSpaceRead::Decode,
        )
    }

    /// Selects File Space Info decoding while reading the complete extension header.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`read_header`].
    fn read_selected(
        source: A,
        mode: AccessMode,
        address: PhysicalAddress,
        context: MetadataContext,
        observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
        file_space_read: FileSpaceRead,
    ) -> Result<Self, FormatError> {
        let widths = context.widths();
        let mut file_space = None;
        let mut shared_table = SharedTableSummary { first: None };
        let mut capture = |kind, body: BorrowedBody<'_>| {
            if kind == MessageType::FILE_SPACE_INFO
                && file_space_read == FileSpaceRead::Decode
                && file_space.is_none()
            {
                file_space = Some(
                    body.decode::<FileSpaceInfo>(widths)
                        .map(TypedBody::into_value),
                );
            }
            shared_table.observe(widths, kind, body);
            false
        };
        read_header(&source, mode, address, context, observer, &mut capture)?;
        Ok(Self {
            _source: source,
            address,
            file_space: file_space.transpose(),
            shared_table: shared_table.into_message(),
        })
    }

    /// Returns the first File Space Info message with the extension's physical address.
    ///
    /// Returns `None` if that message is absent.
    ///
    /// # Errors
    ///
    /// Returns the retained decoding error from the first File Space Info body.
    pub(crate) fn into_file_space_info(
        self,
    ) -> Result<Option<(PhysicalAddress, FileSpaceInfo)>, FormatError> {
        Ok(self.file_space?.map(|info| (self.address, info)))
    }

    /// Returns independent message outcomes for the same unchanged source phase.
    ///
    /// Retains message-body errors separately from successful or absent messages. The caller
    /// keeps the source unchanged until dependent reads are complete.
    pub(crate) fn into_parts(self) -> ExtensionMessages {
        ExtensionMessages {
            file_space: self
                .file_space
                .map(|info| info.map(|info| (self.address, info))),
            shared_table: self.shared_table,
        }
    }

    /// Returns the first Shared Message Table message, or `None` if absent.
    ///
    /// # Errors
    ///
    /// Returns the retained decoding error from the first Shared Message Table body.
    fn into_shared_table(self) -> Result<Option<SharedMessageTableMessage>, FormatError> {
        self.shared_table
    }
}

/// Decoded first-message outcomes after a complete extension-header parse.
///
/// The caller uses both outcomes within the source phase of the originating
/// [`ExtensionSummary`].
pub(crate) struct ExtensionMessages {
    /// The extension's physical address and first File Space Info message, or its decoding error.
    pub(crate) file_space: Result<Option<(PhysicalAddress, FileSpaceInfo)>, FormatError>,
    /// The first Shared Message Table message, or its decoding error.
    pub(crate) shared_table: Result<Option<SharedMessageTableMessage>, FormatError>,
}

/// Shared-message metadata read before exposing an opened file to callers.
///
/// An absent or unreadable extension, message, or table is represented by an absent table.
pub(crate) struct OpeningMetadata {
    table: Option<Box<SohmTable>>,
}

impl OpeningMetadata {
    /// Reads the shared-message table without decoding File Space Info.
    ///
    /// Uses the resident parser when `physical` exposes resident bytes, and the acquisition parser
    /// otherwise. The image remains unchanged throughout this opening phase.
    pub(crate) fn read<'a>(
        physical: PhysicalSource<impl BorrowedAcquisition<'a>>,
        mode: AccessMode,
        superblock: &Superblock,
        widths: FormatWidths,
    ) -> Self {
        let message = superblock
            .superblock_extension_address
            .filter(|address| !address.is_undefined(widths.offsets))
            .and_then(|address| physical.addresses().resolve(address).ok())
            .and_then(|address| {
                SharedTableSummary::read_opened(physical, mode, address, widths).ok()
            })
            .and_then(|summary| summary.into_message().ok().flatten());
        Self::from_message(physical, Ok(message), widths)
    }

    /// Reads a table from a message outcome prepared in the same unchanged source phase.
    ///
    /// Skips the table read for an absent or failed message outcome. Represents table-read
    /// errors with an absent table.
    pub(crate) fn from_message<'a>(
        physical: PhysicalSource<impl BorrowedAcquisition<'a>>,
        message: Result<Option<SharedMessageTableMessage>, FormatError>,
        widths: FormatWidths,
    ) -> Self {
        let table = message
            .ok()
            .flatten()
            .and_then(|message| {
                match physical.resident() {
                    Some(bytes) => sohm::read_table(bytes.stored().ok()?, &message, widths.offsets),
                    None => {
                        sohm::read_table_from_source(&physical.stored(), &message, widths.offsets)
                    }
                }
                .ok()
            })
            .map(Box::new);
        Self { table }
    }

    /// Returns the parsed table, or `None` if it was absent or unreadable.
    pub(crate) fn into_table(self) -> Option<Box<SohmTable>> {
        self.table
    }
}

/// The first Shared Message Table outcome after a complete header parse.
///
/// A readable message-body error is retained for [`into_message`](Self::into_message), separately
/// from a failure to parse the header. The caller uses the result within its unchanged source phase.
pub(crate) struct SharedTableSummary {
    first: Option<Result<SharedMessageTableMessage, FormatError>>,
}

impl SharedTableSummary {
    /// Reads the shared-table outcome using the parser matching `physical`.
    ///
    /// Uses [`ObjectHeader::parse_filtered`] for resident bytes and
    /// [`read`](Self::read) otherwise, preserving their respective continuation-depth limits.
    ///
    /// # Errors
    ///
    /// Returns header or source-read errors from the selected parser, or
    /// [`FormatError::ValueTooLargeForPlatform`] if a resident address exceeds [`usize::MAX`].
    /// Message-body errors remain in the returned summary.
    fn read_opened<'a>(
        physical: PhysicalSource<impl BorrowedAcquisition<'a>>,
        mode: AccessMode,
        address: PhysicalAddress,
        widths: FormatWidths,
    ) -> Result<Self, FormatError> {
        let context = MetadataContext::new(widths, physical.addresses());
        let Some(resident) = physical.resident() else {
            return Self::read(physical.acquisition(), mode, address, context);
        };
        let mut summary = Self { first: None };
        let mut capture = |kind, body: BorrowedBody<'_>| {
            summary.observe(widths, kind, body);
            false
        };
        ObjectHeader::parse_filtered(
            resident.bytes(),
            mode,
            address.get().to_usize()?,
            widths,
            resident.addresses().effective_base(),
            MessageFilter::Only(&mut capture),
        )?;
        Ok(summary)
    }

    /// Reads the shared-table outcome while skipping File Space Info decoding.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`read_header`]. A message-body error remains
    /// in the returned summary for [`into_message`](Self::into_message).
    pub(crate) fn read(
        source: &(impl ByteAcquisition + ?Sized),
        mode: AccessMode,
        address: PhysicalAddress,
        context: MetadataContext,
    ) -> Result<Self, FormatError> {
        let summary = ExtensionSummary::read_selected(
            source,
            mode,
            address,
            context,
            None,
            FileSpaceRead::Skip,
        )?;
        Ok(Self {
            first: summary.into_shared_table().transpose(),
        })
    }

    /// Returns the first Shared Message Table message, or `None` if absent.
    ///
    /// # Errors
    ///
    /// Returns the retained decoding error from the first Shared Message Table body.
    pub(crate) fn into_message(self) -> Result<Option<SharedMessageTableMessage>, FormatError> {
        self.first.transpose()
    }

    /// Records the first Shared Message Table decoding outcome.
    fn observe(&mut self, widths: FormatWidths, kind: MessageType, body: BorrowedBody<'_>) {
        if kind == MessageType::SHARED_MESSAGE_TABLE && self.first.is_none() {
            self.first = Some(
                body.decode::<SharedMessageTableMessage>(widths.offsets)
                    .map(TypedBody::into_value),
            );
        }
    }
}

/// Whether the selected extension query decodes File Space Info.
#[derive(Eq, PartialEq)]
enum FileSpaceRead {
    Decode,
    Skip,
}

/// Reads a complete header with message filtering and optional chunk observations.
///
/// # Errors
///
/// Returns errors from [`ObjectHeader::parse_from_source_with_chunk_observer`] or
/// [`ObjectHeader::parse_from_source_filtered`].
fn read_header(
    source: &(impl ByteAcquisition + ?Sized),
    mode: AccessMode,
    address: PhysicalAddress,
    context: MetadataContext,
    observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    capture: &mut dyn FnMut(MessageType, BorrowedBody<'_>) -> bool,
) -> Result<(), FormatError> {
    let widths = context.widths();
    let effective_base = context.addresses().effective_base();
    match observer {
        Some(observer) => ObjectHeader::parse_from_source_with_chunk_observer(
            &AcquisitionMetadata(source),
            mode,
            address,
            widths,
            effective_base,
            MessageFilter::Only(capture),
            observer,
        ),
        None => ObjectHeader::parse_from_source_filtered(
            &AcquisitionMetadata(source),
            mode,
            address.get(),
            widths,
            effective_base,
            MessageFilter::Only(capture),
        ),
    }
    .map(|_| ())
}

#[cfg(test)]
mod tests;
