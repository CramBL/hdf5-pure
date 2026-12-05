use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;

use super::ObjectHeaderChunk;
use super::context::ParseContext;
use super::v1;
use super::v2;
use crate::access_mode::AccessMode;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::object_header::{MessageFilter, OHDR_SIGNATURE, ObjectHeader};
use crate::width::FormatWidths;

impl ObjectHeader {
    /// Parses the object header at `offset` in `data`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedMessage`] if a message record holds a type
    /// this parser cannot name and [`MessageFlags::must_be_understood`] returns
    /// `true` for `access_mode`.
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`], with positions in `data`, if the header or a
    /// continuation block extends past the end of `data`, and [`FormatError::OffsetOverflow`] if
    /// its end exceeds [`u64::MAX`].
    ///
    /// Returns [`FormatError::UnexpectedEof`] if a continuation body is too short to hold the
    /// address and length fields at the supplied widths, after checking record framing. In this
    /// case, `expected` is the combined field width and `available` is the body length.
    ///
    /// Also returns [`FormatError::UnexpectedEof`], with positions from the start of the chunk, if
    /// a version 1 chunk ends inside a record, or if a version 2 record has a complete prefix and
    /// its body extends into the chunk checksum or beyond it.
    ///
    /// Returns [`FormatError::UndefinedContinuationAddress`] if a complete continuation body
    /// stores an undefined address, in either header version.
    ///
    /// Returns [`FormatError::NestingDepthExceeded`] if a version 1 header exceeds 256 followed
    /// continuation references or 32 continuation hops after the root, or if a version 2 header
    /// exceeds 256 discovered continuation references. The parser counts repeated and zero-length
    /// targets separately, including when filtering removes every message.
    ///
    /// [`MessageFlags::must_be_understood`]: crate::message_flags::MessageFlags::must_be_understood
    pub fn parse(
        data: &[u8],
        access_mode: AccessMode,
        offset: usize,
        widths: FormatWidths,
    ) -> Result<ObjectHeader, FormatError> {
        Self::parse_with_base(data, access_mode, offset, widths, BaseAddress::ZERO)
    }

    /// Parses an object header, applying `base_address` to continuation offsets.
    ///
    /// Pass the absolute file position of the object header as `offset`. For either header
    /// version, the parser adds `base_address` to each stored continuation address before
    /// reading the chunk. It checks each message against `access_mode`, as in [`Self::parse`].
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns.
    pub fn parse_with_base(
        data: &[u8],
        access_mode: AccessMode,
        offset: usize,
        widths: FormatWidths,
        base_address: BaseAddress,
    ) -> Result<ObjectHeader, FormatError> {
        Self::parse_filtered(
            data,
            access_mode,
            offset,
            widths,
            base_address,
            MessageFilter::All,
        )
    }

    /// Parses an object header, keeping only the messages `filter` names.
    ///
    /// The header uses the same validation, checksum checks, and continuation
    /// traversal as [`parse_with_base`](Self::parse_with_base). The result differs
    /// only in which messages it carries. See [`MessageFilter`] for targeted
    /// parsing.
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns.
    pub fn parse_filtered(
        data: &[u8],
        access_mode: AccessMode,
        offset: usize,
        widths: FormatWidths,
        base_address: BaseAddress,
        filter: MessageFilter<'_>,
    ) -> Result<ObjectHeader, FormatError> {
        parse_from_source_observed(
            data,
            ParseContext {
                access_mode,
                widths,
                base_address,
            },
            PhysicalAddress::new(offset.to_u64()),
            filter,
            &mut None,
        )
    }

    /// Parses an object header from a [`ReadAt`] reader using bounded reads for each
    /// header and continuation chunk.
    ///
    /// Continuation offsets are resolved through `base_address` as in
    /// [`Self::parse_with_base`]. The parser reads individual chunks. Version 1 retains recursive
    /// ancestor buffers, and version 2 retains chunk 0 alongside the current continuation.
    /// Every message record is tested against `access_mode` as in [`parse`](Self::parse).
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns and the error `source` returns if a read
    /// fails.
    pub fn parse_from_source<S: ReadAt<PhysicalAddress> + ?Sized>(
        source: &S,
        access_mode: AccessMode,
        address: u64,
        widths: FormatWidths,
        base_address: BaseAddress,
    ) -> Result<ObjectHeader, FormatError> {
        Self::parse_from_source_filtered(
            source,
            access_mode,
            address,
            widths,
            base_address,
            MessageFilter::All,
        )
    }

    /// Parses an object header from a [`ReadAt`] reader, keeping only the messages `filter` names.
    ///
    /// The streaming counterpart of [`parse_filtered`](Self::parse_filtered).
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns and the error `source` returns if a read
    /// fails.
    pub fn parse_from_source_filtered<S: ReadAt<PhysicalAddress> + ?Sized>(
        source: &S,
        access_mode: AccessMode,
        address: u64,
        widths: FormatWidths,
        base_address: BaseAddress,
        filter: MessageFilter<'_>,
    ) -> Result<ObjectHeader, FormatError> {
        parse_from_source_observed(
            source,
            ParseContext {
                access_mode,
                widths,
                base_address,
            },
            PhysicalAddress::new(address),
            filter,
            &mut None,
        )
    }

    /// Parses an object header and observes each chunk's borrowed message region.
    ///
    /// `source` positions and `address` use physical file coordinates. Stored continuation
    /// addresses are resolved through `base_address`. Calls `observer` after acquiring each
    /// chunk and before parsing its message records. Version 1 continuations are visited
    /// depth-first, and version 2 continuations breadth-first.
    ///
    /// The observer borrows bytes from the active source buffer. The returned header retains
    /// only the messages selected by `filter`.
    /// The observer may have been called if parsing returns an error. The caller establishes
    /// allocation ownership and source freshness separately.
    ///
    /// # Errors
    ///
    /// Returns the parsing and source-read errors from
    /// [`parse_from_source_filtered`](Self::parse_from_source_filtered),
    /// and [`FormatError::OffsetOverflow`] if an observed physical range overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::PhysicalAddress;
    /// use hdf5_pure_core::__private::BaseAddressExt;
    /// use hdf5_pure_format::BaseAddress;
    /// use hdf5_pure_format::__private::{
    ///     AccessMode, FormatWidths, MessageFilter, ObjectHeader, ObjectHeaderPrefix,
    ///     ObjectHeaderVersion,
    /// };
    ///
    /// let bytes = ObjectHeaderPrefix::PLAIN.encode_header(&[]);
    /// let mut allocations = Vec::new();
    /// let header = ObjectHeader::parse_from_source_with_chunk_observer(
    ///     bytes.as_slice(),
    ///     AccessMode::ReadOnly,
    ///     PhysicalAddress::new(0),
    ///     FormatWidths::from_sizes(8, 8)?,
    ///     BaseAddress::ZERO,
    ///     MessageFilter::All,
    ///     &mut |chunk| {
    ///         assert!(chunk.records().bytes().is_empty());
    ///         allocations.push(chunk.allocation());
    ///     },
    /// )?;
    /// assert_eq!(header.version, ObjectHeaderVersion::Two);
    /// assert!(header.messages.is_empty());
    /// assert_eq!(allocations.len(), 1);
    /// assert_eq!(allocations[0].start(), PhysicalAddress::new(0));
    /// assert_eq!(allocations[0].length(), u64::try_from(bytes.len())?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse_from_source_with_chunk_observer<S: ReadAt<PhysicalAddress> + ?Sized>(
        source: &S,
        access_mode: AccessMode,
        address: PhysicalAddress,
        widths: FormatWidths,
        base_address: BaseAddress,
        filter: MessageFilter<'_>,
        observer: &mut dyn FnMut(ObjectHeaderChunk<'_>),
    ) -> Result<ObjectHeader, FormatError> {
        parse_from_source_observed(
            source,
            ParseContext {
                access_mode,
                widths,
                base_address,
            },
            address,
            filter,
            &mut Some(observer),
        )
    }
}

/// Dispatches the source parser with optional borrowed chunk observations.
///
/// # Errors
///
/// Returns source-read errors from [`ReadAt::read_into`] and the errors from
/// [`v1::parse_from_source`] or [`v2::parse_from_source`].
fn parse_from_source_observed<S: ReadAt<PhysicalAddress> + ?Sized>(
    source: &S,
    context: ParseContext,
    address: PhysicalAddress,
    mut filter: MessageFilter<'_>,
    observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
) -> Result<ObjectHeader, FormatError> {
    let mut sig = [0u8; 4];
    source.read_into(address, &mut sig)?;
    if sig == OHDR_SIGNATURE {
        v2::parse_from_source(source, context, address, filter, observer)
    } else {
        v1::parse_from_source(source, context, address, &mut filter, observer)
    }
}
