use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;

use super::{OBJECT_HEADER_PREFIX_MAX_LEN, ParsedObjectHeaderPrefix};
use crate::codec::{DecodePrefix, Parsed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::metadata_source::MetadataSource;
use crate::object_header::MessageFilter;
use crate::object_header::ObjectHeader;
use crate::object_header::ObjectHeaderChunk;
use crate::object_header::context::ParseContext;
use crate::object_header::v2::ObjectHeaderRootChunk;
use crate::object_header::v2::collector::HeaderCollector;

impl ObjectHeader {
    /// Parses a version 2 header and observes each chunk after checking its framing.
    ///
    /// Checksum verification follows the `checksum` feature. Calls the observer before checking
    /// message compatibility and filtering records. Continuations are visited breadth-first.
    ///
    /// # Errors
    ///
    /// Returns framing, message-compatibility, address-conversion, and source-read errors.
    pub(in crate::object_header) fn parse_v2_from_source<S: MetadataSource + ?Sized>(
        source: &S,
        context: ParseContext,
        address: u64,
        filter: MessageFilter<'_>,
        observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<ObjectHeader, FormatError> {
        let prefix = read_prefix(source, address)?;
        let image = source.read_metadata(address, prefix.chunk0_len()?)?;
        let root = ObjectHeaderRootChunk::with_prefix(prefix, &image)?;
        if let Some(observer) = observer.as_deref_mut() {
            observer(root.frame().observation(FileRange::new(
                PhysicalAddress::new(address),
                image.len().to_u64(),
            )?)?);
        }
        let mut collector = HeaderCollector::new(context, filter, root)?;
        while let Some(block) = collector.next_continuation()? {
            let bytes = source.read_metadata(block.address, block.length.to_usize()?)?;
            let chunk = block.parse(&bytes)?;
            if let Some(observer) = observer.as_deref_mut() {
                observer(chunk.observation(FileRange::new(
                    PhysicalAddress::new(block.address),
                    block.length,
                )?)?);
            }
            collector.ingest(chunk)?;
        }
        Ok(collector.finish())
    }
}

/// Reads the prefix of the header at `address` from one read of at most
/// [`OBJECT_HEADER_PREFIX_MAX_LEN`] bytes.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedSourceEof`], with positions in `source`, if `source` ends
/// inside the prefix, [`FormatError::OffsetOverflow`] if the end of the prefix exceeds
/// [`u64::MAX`], and the other errors of [`ParsedObjectHeaderPrefix::decode_prefix`].
fn read_prefix<S: MetadataSource + ?Sized>(
    source: &S,
    address: u64,
) -> Result<ParsedObjectHeaderPrefix, FormatError> {
    let head_len = OBJECT_HEADER_PREFIX_MAX_LEN
        .to_u64()
        .min(source.len().saturating_sub(address))
        .to_usize()?;
    let head = source.read_metadata(address, head_len)?;
    ParsedObjectHeaderPrefix::decode_prefix(&head, ())
        .map(Parsed::into_value)
        .map_err(|error| {
            // The head holds the longest prefix unless the source ends before it.
            if let FormatError::UnexpectedEof { expected, .. } = error {
                address.checked_add(expected.to_u64()).map_or(
                    FormatError::OffsetOverflow {
                        offset: address,
                        length: expected.to_u64(),
                    },
                    |expected| FormatError::UnexpectedSourceEof {
                        expected,
                        available: source.len(),
                    },
                )
            } else {
                error
            }
        })
}
