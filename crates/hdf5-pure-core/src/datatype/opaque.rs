use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::FormatError;

/// An opaque datatype with a positive element size and an optional tag.
///
/// A tag contains no NUL bytes. [`Self::new`] accepts tags up to 247 bytes so the
/// NUL-terminated property fits in the one-byte property length field. Decoded files may
/// preserve a 248-byte tag written without a terminator.
///
/// Class 5 of the datatype message is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpaqueType {
    size: NonZeroU32,
    tag: Vec<u8>,
}

impl OpaqueType {
    /// Constructs an opaque datatype with an empty tag.
    #[must_use]
    pub const fn untagged(size: NonZeroU32) -> Self {
        Self {
            size,
            tag: Vec::new(),
        }
    }

    /// Constructs an opaque datatype with the supplied element size and tag.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OpaqueTagTooLong`] if `tag` exceeds 247 bytes, or
    /// [`FormatError::InvalidOpaqueTagByte`] if `tag` contains a NUL byte.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_core::{FormatError, OpaqueType};
    ///
    /// let opaque = OpaqueType::new(NonZeroU32::new(16).unwrap(), b"raw-frame".to_vec())?;
    /// assert_eq!(opaque.size().get(), 16);
    /// assert_eq!(opaque.tag(), b"raw-frame");
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn new(size: NonZeroU32, tag: Vec<u8>) -> Result<Self, FormatError> {
        Self::from_tag(size, tag, OPAQUE_TAG_MAX_LEN)
    }

    /// Returns the size of one opaque element in bytes.
    #[must_use]
    pub const fn size(&self) -> NonZeroU32 {
        self.size
    }

    /// Returns the tag bytes, or an empty slice if untagged.
    #[must_use]
    pub fn tag(&self) -> &[u8] {
        &self.tag
    }

    fn from_tag(size: NonZeroU32, tag: Vec<u8>, max_len: usize) -> Result<Self, FormatError> {
        if tag.len() > max_len {
            return Err(FormatError::OpaqueTagTooLong { length: tag.len() });
        }
        if let Some(offset) = tag.iter().position(|&byte| byte == 0) {
            return Err(FormatError::InvalidOpaqueTagByte { offset, byte: 0 });
        }
        Ok(Self { size, tag })
    }
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private wire decoder helper behind #[doc(hidden)] __private"
)]
pub fn opaque_from_decoded(size: NonZeroU32, tag: Vec<u8>) -> Result<OpaqueType, FormatError> {
    OpaqueType::from_tag(size, tag, OPAQUE_TAG_DECODED_MAX_LEN)
}

// "The Datatype Message" of the format specification, version 4.0, defines the one-byte
// aligned tag property length. A terminated tag fits at most 247 bytes before its NUL.
const OPAQUE_TAG_MAX_LEN: usize = 247;
// `H5O__dtype_encode_helper` in `H5Odtype.c`, HDF5 2.2.0, writes aligned tags without a
// terminator, allowing up to 248 tag bytes in a 248-byte property.
const OPAQUE_TAG_DECODED_MAX_LEN: usize = 248;
