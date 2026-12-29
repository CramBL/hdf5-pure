use alloc::boxed::Box;

use hdf5_pure_core::__private::{ReadAt, ResidentReadAt};
use hdf5_pure_core::{FileSpaceInfo, FormatError, MessageType, PhysicalAddress, Superblock};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::SharedMessageTableMessage;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::TypedBody;

use crate::object_header;
use crate::object_header::ObjectHeaderChunk;
use crate::view::PhysicalView;

/// Independent first-message outcomes from one superblock-extension header parse.
///
/// Header parsing completes before a summary is returned. File Space Info and Shared Message
/// Table decoding errors are stored independently. Retaining the [`PhysicalView`] keeps the
/// image unchanged while the summary is in use.
#[derive(Debug)]
pub struct ExtensionSummary<R: ReadAt<PhysicalAddress>> {
    _view: PhysicalView<R>,
    address: PhysicalAddress,
    pub(super) file_space: Result<Option<FileSpaceInfo>, FormatError>,
    pub(super) shared_table: Result<Option<SharedMessageTableMessage>, FormatError>,
}

impl<R: ReadAt<PhysicalAddress>> ExtensionSummary<R> {
    /// Reads the first File Space Info and Shared Message Table bodies during a complete parse.
    ///
    /// Decodes the selected bodies without retaining raw messages. An optional observer receives
    /// borrowed chunk views from the same traversal.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`object_header::read_observed`]. Message-body errors remain
    /// separate outcomes in the returned summary.
    pub fn read(
        view: PhysicalView<R>,
        mode: AccessMode,
        address: PhysicalAddress,
        observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<Self, FormatError> {
        Self::read_selected(view, mode, address, observer, FileSpaceRead::Decode)
    }

    /// Selects File Space Info decoding while reading the complete extension header.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`read_header`].
    fn read_selected(
        view: PhysicalView<R>,
        mode: AccessMode,
        address: PhysicalAddress,
        observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
        file_space_read: FileSpaceRead,
    ) -> Result<Self, FormatError> {
        let widths = view.widths();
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
        read_header(&view, mode, address, observer, &mut capture)?;
        Ok(Self {
            _view: view,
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
    pub fn into_file_space_info(
        self,
    ) -> Result<Option<(PhysicalAddress, FileSpaceInfo)>, FormatError> {
        Ok(self.file_space?.map(|info| (self.address, info)))
    }

    /// Returns independent message outcomes for the same unchanged source phase.
    ///
    /// Retains message-body errors separately from successful or absent messages. The caller
    /// keeps the source unchanged until dependent reads are complete.
    pub fn into_parts(self) -> ExtensionMessages {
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
#[derive(Debug)]
pub struct ExtensionMessages {
    /// The extension's physical address and first File Space Info message, or its decoding error.
    pub file_space: Result<Option<(PhysicalAddress, FileSpaceInfo)>, FormatError>,
    /// The first Shared Message Table message, or its decoding error.
    pub shared_table: Result<Option<SharedMessageTableMessage>, FormatError>,
}

/// Shared-message metadata read before exposing an opened file to callers.
#[derive(Debug)]
pub struct OpeningMetadata {
    table: Option<Box<SohmTable>>,
}

impl OpeningMetadata {
    /// Reads the shared-message table without decoding File Space Info.
    ///
    /// Uses the resident parser when `physical` exposes resident bytes, and the reader parser
    /// otherwise. The image remains unchanged throughout this opening phase.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError`] if resolving the superblock extension address, parsing the
    /// extension header, decoding the Shared Message Table message, or reading the table fails.
    pub fn read<'a>(
        physical: PhysicalView<impl ResidentReadAt<'a>>,
        mode: AccessMode,
        superblock: &Superblock,
    ) -> Result<Self, FormatError> {
        let widths = physical.widths();
        let Some(address) = superblock
            .superblock_extension_address()
            .filter(|address| !address.is_undefined(widths.offsets))
        else {
            return Ok(Self { table: None });
        };
        let address = physical.address_map().to_physical(address)?;
        let message = SharedTableSummary::read_opened(physical, mode, address)?.into_message()?;
        Self::from_message(physical, Ok(message))
    }

    /// Reads a table from a message outcome prepared in the same unchanged source phase.
    ///
    /// Skips the table read for an absent message outcome.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError`] if `message` is an error or reading the shared-message table fails.
    pub fn from_message<'a>(
        physical: PhysicalView<impl ResidentReadAt<'a>>,
        message: Result<Option<SharedMessageTableMessage>, FormatError>,
    ) -> Result<Self, FormatError> {
        let widths = physical.widths();
        let table = match message? {
            Some(message) => {
                let table = match physical.resident() {
                    Some(bytes) => SohmTable::read(
                        bytes.stored()?.metadata_frame().bytes(),
                        &message,
                        widths.offsets,
                    )?,
                    None => {
                        SohmTable::read_from_source(&physical.stored(), &message, widths.offsets)?
                    }
                };
                Some(Box::new(table))
            }
            None => None,
        };
        Ok(Self { table })
    }

    /// Returns the parsed table, or `None` if absent.
    pub fn into_table(self) -> Option<Box<SohmTable>> {
        self.table
    }
}

/// The first Shared Message Table outcome after a complete header parse.
///
/// A readable message-body error is retained for [`into_message`](Self::into_message), separately
/// from a failure to parse the header. The caller uses the result within its unchanged source phase.
#[derive(Debug)]
pub struct SharedTableSummary {
    first: Option<Result<SharedMessageTableMessage, FormatError>>,
}

impl SharedTableSummary {
    /// Reads the shared-table outcome using the parser matching `physical`.
    ///
    /// Uses [`object_header::parse_filtered`] for resident bytes and
    /// [`read`](Self::read) otherwise, preserving their respective continuation-depth limits.
    ///
    /// # Errors
    ///
    /// Returns header or source-read errors from the selected parser, or
    /// [`FormatError::ValueTooLargeForPlatform`] if a resident address exceeds [`usize::MAX`].
    /// Message-body errors remain in the returned summary.
    fn read_opened<'a>(
        physical: PhysicalView<impl ResidentReadAt<'a>>,
        mode: AccessMode,
        address: PhysicalAddress,
    ) -> Result<Self, FormatError> {
        let Some(resident) = physical.resident() else {
            return Self::read(physical, mode, address);
        };
        let widths = physical.widths();
        let mut summary = Self { first: None };
        let mut capture = |kind, body: BorrowedBody<'_>| {
            summary.observe(widths, kind, body);
            false
        };
        object_header::parse_filtered(
            resident.bytes(),
            mode,
            address.get().to_usize()?,
            widths,
            resident.address_map().effective_base(),
            MessageFilter::Only(&mut capture),
        )?;
        Ok(summary)
    }

    /// Reads the shared-table outcome while skipping File Space Info decoding.
    ///
    /// # Errors
    ///
    /// Returns header and source-read errors from [`object_header::read_observed`]. A message-body error remains
    /// in the returned summary for [`into_message`](Self::into_message).
    pub fn read(
        view: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        mode: AccessMode,
        address: PhysicalAddress,
    ) -> Result<Self, FormatError> {
        let summary =
            ExtensionSummary::read_selected(view, mode, address, None, FileSpaceRead::Skip)?;
        Ok(Self {
            first: summary.into_shared_table().transpose(),
        })
    }

    /// Returns the first Shared Message Table message, or `None` if absent.
    ///
    /// # Errors
    ///
    /// Returns the retained decoding error from the first Shared Message Table body.
    pub fn into_message(self) -> Result<Option<SharedMessageTableMessage>, FormatError> {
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
#[derive(Clone, Copy, Eq, PartialEq)]
enum FileSpaceRead {
    Decode,
    Skip,
}

/// Reads a complete header with message filtering and optional chunk observations.
///
/// # Errors
///
/// Returns errors from [`object_header::parse_from_source_with_chunk_observer`] or
/// [`object_header::parse_from_source_filtered`].
fn read_header(
    view: &PhysicalView<impl ReadAt<PhysicalAddress>>,
    mode: AccessMode,
    address: PhysicalAddress,
    observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    capture: &mut dyn FnMut(MessageType, BorrowedBody<'_>) -> bool,
) -> Result<(), FormatError> {
    object_header::read_observed(
        view,
        mode,
        address,
        view.format(),
        MessageFilter::Only(capture),
        observer,
    )
    .map(|_| ())
}
