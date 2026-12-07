use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::VariableLengthType;
use crate::datatype::{CharacterSet, Datatype};

/// Raw bytes of one variable-length element, preserving the distinction between a null reference
/// and an empty heap object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum VlByteObject {
    /// Exact bytes read from a global heap object.
    Bytes(Vec<u8>),
    /// A null variable-length reference with no heap object.
    Null,
}

/// Raw element bytes, descriptor offsets, and resolved heap payloads for elements with embedded
/// variable-length fields.
pub(crate) struct EmbeddedVlData {
    /// Raw element bytes read from storage.
    pub raw: Vec<u8>,
    /// Byte offset of each descriptor in [`raw`](Self::raw), in the same order as
    /// [`objects`](Self::objects).
    pub offsets: Vec<usize>,
    /// Resolved heap payload for each descriptor in [`offsets`](Self::offsets).
    pub objects: Vec<VlByteObject>,
}

/// Returns `true` if `datatype` is a variable-length string or a variable-length sequence of
/// single-byte ASCII strings.
pub(crate) fn is_vlen_string_datatype(datatype: &Datatype) -> bool {
    let Datatype::VariableLength(kind) = datatype else {
        return false;
    };
    match kind {
        VariableLengthType::String(_) => true,
        VariableLengthType::Sequence { element_type } => matches!(
            element_type.as_ref(),
            Datatype::String {
                size: 1,
                charset: CharacterSet::Ascii,
                ..
            }
        ),
    }
}

/// Decodes an optional variable-length string payload as UTF-8, replacing invalid sequences and
/// mapping `None` to an empty string.
pub(crate) fn decode_vl_string_bytes(payload: Option<&[u8]>) -> Cow<'_, str> {
    match payload {
        None => Cow::Borrowed(""),
        Some(bytes) => String::from_utf8_lossy(bytes),
    }
}

/// Decodes an optional owned variable-length string payload as UTF-8, reusing the buffer when
/// valid and mapping `None` to an empty string.
pub(crate) fn decode_vl_string_owned(payload: Option<Vec<u8>>) -> String {
    match payload {
        None => String::new(),
        Some(bytes) => String::from_utf8(bytes)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()),
    }
}

/// Converts an optional payload buffer into a [`VlByteObject`].
pub(crate) fn vl_byte_object(payload: Option<Vec<u8>>) -> VlByteObject {
    match payload {
        None => VlByteObject::Null,
        Some(bytes) => VlByteObject::Bytes(bytes),
    }
}
