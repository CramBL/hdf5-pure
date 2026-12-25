//! Checked encoder for Fixed Array and Extensible Array chunk elements.

use core::num::{NonZeroU8, NonZeroUsize};

use super::element::{self, ChunkElementEncoding, MAX_ELEMENT_LEN};
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;

/// A checked [`element::ChunkElement`] serialized in a fixed-size inline buffer for [`Encode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkElement {
    bytes: [u8; MAX_ELEMENT_LEN],
    length: NonZeroU8,
}

impl ChunkElement {
    /// Checks `element` against `encoding` and serializes its wire bytes.
    ///
    /// For [`element::ChunkElement::Unallocated`], writes the undefined address, followed by zero
    /// bytes for the size and filter mask of a filtered index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if an occupied address exceeds
    /// `encoding.offsets()`, [`FormatError::DefinedAddressIsUndefined`] if it equals the
    /// undefined address marker, or [`FormatError::LengthTooLarge`] if `encoding` is filtered
    /// and the chunk's stored size exceeds `encoding.chunk_size_len()`.
    pub fn new(
        encoding: ChunkElementEncoding,
        element: element::ChunkElement,
    ) -> Result<Self, FormatError> {
        if let element::ChunkElement::Occupied(record) = &element {
            encoding.require_record_fits(record)?;
        }
        let mut encoded = Self {
            bytes: [0; MAX_ELEMENT_LEN],
            length: encoding.stride(),
        };
        encoding.write_checked_element(
            &mut encoded.bytes[..NonZeroUsize::from(encoding.stride()).get()],
            element,
        );
        Ok(encoded)
    }

    /// Returns the encoded element bytes.
    pub fn as_bytes(&self) -> &[u8] {
        let Self { bytes, length } = self;
        &bytes[..usize::from(length.get())]
    }
}

impl Encode for ChunkElement {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        NonZeroUsize::from(self.length).get()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let bytes = self.as_bytes();
        let available = output.len();
        let target = output
            .get_mut(..bytes.len())
            .ok_or_else(|| UnexpectedEof::new(bytes.len(), available))?;
        target.copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

impl Sealed for ChunkElement {}
