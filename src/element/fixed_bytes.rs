//! Fixed byte-array elements with matching HDF5 array datatypes.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::convert::Narrow;
use crate::datatype::{self, Datatype};
use crate::error::FormatError;
use crate::type_builders;

use super::stored::{ElementDecoder, StoredElement};

impl<const N: usize> StoredElement for [u8; N] {
    type Decoder = ByteArrayDecoder<N>;

    fn stored_datatype() -> Result<Datatype, FormatError> {
        datatype::<N>()
    }

    fn append_encoded(data: &[Self], output: &mut Vec<u8>) {
        output.extend_from_slice(data.as_flattened());
    }

    fn borrowed_encoding(data: &[Self]) -> Option<Result<(&[u8], Datatype), FormatError>> {
        Some(datatype::<N>().map(|datatype| (data.as_flattened(), datatype)))
    }
}

/// Decodes one-dimensional unsigned-byte array elements into `[u8; N]` values.
pub(crate) struct ByteArrayDecoder<const N: usize> {
    _checked: (),
}

impl<const N: usize> ElementDecoder<[u8; N]> for ByteArrayDecoder<N> {
    fn parse_decoder(stored: &Datatype) -> Result<Self, FormatError> {
        let width = width::<N>()?;
        let compatible = match stored {
            Datatype::Array {
                base_type,
                dimensions,
            } => {
                dimensions.as_slice() == [width.get()]
                    && matches!(base_type.as_ref(), Datatype::FixedPoint(base)
                        if !base.layout().signed() && base.size().get() == 1
                            && base.layout().bit_offset() == 0 && base.layout().bit_precision() == 8)
            }
            _ => false,
        };
        if !compatible {
            return Err(FormatError::TypeMismatch {
                expected: "one-dimensional array of full-width unsigned bytes with matching width",
                actual: datatype::datatype_class_name(stored),
            });
        }
        Ok(Self { _checked: () })
    }

    fn decoded_width(datatype: &Datatype) -> u32 {
        datatype.type_size()
    }

    fn decode_scalar(&self, raw: &[u8]) -> Result<[u8; N], FormatError> {
        raw.try_into()
            .map_err(|_error| FormatError::DataSizeMismatch {
                expected: N,
                actual: raw.len(),
            })
    }

    fn append_values(&self, raw: &[u8], output: &mut Vec<[u8; N]>) -> Result<(), FormatError> {
        let (elements, remainder) = raw.as_chunks::<N>();
        if !remainder.is_empty() {
            return Err(FormatError::DataSizeMismatch {
                expected: raw.len() - remainder.len(),
                actual: raw.len(),
            });
        }
        output.extend_from_slice(elements);
        Ok(())
    }
}

fn datatype<const N: usize>() -> Result<Datatype, FormatError> {
    let width = width::<N>()?;
    Ok(Datatype::Array {
        base_type: Box::new(type_builders::make_u8_type()),
        dimensions: vec![width.get()],
    })
}

fn width<const N: usize>() -> Result<NonZeroU32, FormatError> {
    let width: u32 = N.narrow()?;
    NonZeroU32::new(width).ok_or(FormatError::ZeroSizedDatatype { class: ARRAY_CLASS })
}

/// The array class code in "The Datatype Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
const ARRAY_CLASS: u8 = 10;
