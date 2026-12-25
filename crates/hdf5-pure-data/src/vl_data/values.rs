use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::{CharacterSet, Datatype, VariableLengthType};

/// Raw bytes of one variable-length element, preserving the distinction between a null reference
/// and an empty heap object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VlByteObject {
    /// Exact bytes read from a global heap object.
    Bytes(Vec<u8>),
    /// A null variable-length reference with no heap object.
    Null,
}

/// Raw element bytes, descriptor offsets, and resolved heap payloads for elements with embedded
/// variable-length fields.
#[derive(Debug)]
pub struct EmbeddedVlData {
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
pub fn is_vlen_string_datatype(datatype: &Datatype) -> bool {
    let Datatype::VariableLength(kind) = datatype else {
        return false;
    };
    match kind {
        VariableLengthType::String(_) => true,
        VariableLengthType::Sequence(sequence) => matches!(
            sequence.element_type(),
            Datatype::String(string)
                if string.size().get() == 1 && string.charset() == CharacterSet::Ascii
        ),
    }
}

/// Decodes an optional variable-length string payload as UTF-8, replacing invalid sequences and
/// mapping `None` to an empty string.
pub fn decode_vl_string_bytes(payload: Option<&[u8]>) -> Cow<'_, str> {
    match payload {
        None => Cow::Borrowed(""),
        Some(bytes) => String::from_utf8_lossy(bytes),
    }
}

/// Decodes an optional owned variable-length string payload as UTF-8, reusing the buffer when
/// valid and mapping `None` to an empty string.
pub fn decode_vl_string_owned(payload: Option<Vec<u8>>) -> String {
    match payload {
        None => String::new(),
        Some(bytes) => String::from_utf8(bytes)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()),
    }
}

/// Converts an optional payload buffer into a [`VlByteObject`].
pub fn vl_byte_object(payload: Option<Vec<u8>>) -> VlByteObject {
    match payload {
        None => VlByteObject::Null,
        Some(bytes) => VlByteObject::Bytes(bytes),
    }
}
