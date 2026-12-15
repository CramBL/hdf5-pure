//! Stored-value encoding and decoding for numeric scalars, fixed byte arrays, and fixed ASCII strings.

use alloc::vec::Vec;
use core::mem;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::FixedAsciiWidth;
use hdf5_pure_core::{
    CharacterSet, Datatype, DatatypeByteOrder, FixedAscii, FixedPointType, FloatingPointType,
    FormatError, StringPadding, StringType,
};

use crate::decode::NumericDecoder;
use crate::numeric;
use crate::primitive::NumericReadTarget;
use crate::primitive_bytes::PrimitiveBytes;

/// An element type that encodes to and decodes from stored HDF5 bytes without `std`.
///
/// Implemented for numeric scalars, fixed byte arrays ([`[u8; N]`](prim@array)), and
/// [`FixedAscii`] strings.
pub trait StoredElement: Copy {
    /// The decoder that parses stored datatypes and converts raw bytes into `Self`.
    type Decoder: ElementDecoder<Self>;

    /// Returns the datatype used to store elements of this type.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if a const element width is zero or exceeds [`u32::MAX`].
    fn stored_datatype() -> Result<Datatype, FormatError>;

    /// Appends the encoded bytes of `data` to `output`.
    fn append_encoded(data: &[Self], output: &mut Vec<u8>);

    /// Encodes `data` into a newly allocated byte buffer.
    fn encode_slice(data: &[Self]) -> Vec<u8> {
        let mut output = Vec::with_capacity(mem::size_of_val(data));
        Self::append_encoded(data, &mut output);
        output
    }

    /// Encodes a single element for storage as a fill value.
    fn encode_fill(self) -> Vec<u8> {
        Self::encode_slice(&[self])
    }

    /// Borrows `data` directly as encoded bytes when this type supports zero-copy encoding.
    ///
    /// Returns `None` when the caller must encode `data` into an output buffer.
    ///
    /// # Errors
    ///
    /// Returns `Some(Err(_))` if constructing the storage datatype fails.
    fn borrowed_encoding(_data: &[Self]) -> Option<Result<(&[u8], Datatype), FormatError>> {
        None
    }

    /// Decodes a single element from `raw` according to `datatype`.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` is incompatible with `Self`, if `raw` does not
    /// match one element width, or if `raw` contains invalid bytes for `Self`.
    fn decode_scalar(raw: &[u8], datatype: &Datatype) -> Result<Self, FormatError> {
        Self::Decoder::parse_decoder(datatype)?.decode_scalar(raw)
    }

    /// Decodes a flat slice of elements from `raw` according to `datatype`.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` is incompatible with `Self`, if `raw` ends with an
    /// incomplete element, or if `raw` contains invalid bytes for `Self`.
    fn decode_slice(raw: &[u8], datatype: &Datatype) -> Result<Vec<Self>, FormatError> {
        Self::Decoder::parse_decoder(datatype)?.decode_values(raw)
    }
}

/// Decodes raw HDF5 element bytes into typed values of `T`.
pub trait ElementDecoder<T>: Sized {
    /// Parses `datatype` and builds a decoder for `T`.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` is incompatible with `T` or its width is invalid.
    fn parse_decoder(datatype: &Datatype) -> Result<Self, FormatError>;

    /// Returns the element byte width the decoder expects for `datatype`.
    ///
    /// Windowed readers compare this width against the stored element width before streaming.
    fn decoded_width(datatype: &Datatype) -> u32;

    /// Decodes a single element from `raw`.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `raw` does not match one element width or contains invalid
    /// bytes for `T`.
    fn decode_scalar(&self, raw: &[u8]) -> Result<T, FormatError>;

    /// Decodes elements from `raw` and appends them to `output`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `raw` ends with an incomplete element or contains invalid
    /// bytes for `T`.
    fn append_values(&self, raw: &[u8], output: &mut Vec<T>) -> Result<(), FormatError>;

    /// Decodes elements from `raw` into a newly allocated vector.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `raw` ends with an incomplete element or contains invalid
    /// bytes for `T`.
    fn decode_values(&self, raw: &[u8]) -> Result<Vec<T>, FormatError> {
        let mut output = Vec::new();
        self.append_values(raw, &mut output)?;
        Ok(output)
    }
}

impl<T: NumericReadTarget> ElementDecoder<T> for NumericDecoder<T> {
    fn parse_decoder(datatype: &Datatype) -> Result<Self, FormatError> {
        Self::parse(datatype)
    }

    fn decoded_width(datatype: &Datatype) -> u32 {
        datatype.fixed_size().map_or(0, NonZeroU32::get)
    }

    fn decode_scalar(&self, raw: &[u8]) -> Result<T, FormatError> {
        self.scalar(raw)?.decode()
    }

    fn append_values(&self, raw: &[u8], output: &mut Vec<T>) -> Result<(), FormatError> {
        self.append(raw, output)
    }
}

macro_rules! impl_numeric_stored_element {
    ($($ty:ty => $datatype:expr),+ $(,)?) => {
        $(
            impl StoredElement for $ty {
                type Decoder = NumericDecoder<Self>;

                fn stored_datatype() -> Result<Datatype, FormatError> {
                    Ok($datatype)
                }

                fn append_encoded(data: &[Self], output: &mut Vec<u8>) {
                    <Self as PrimitiveBytes>::append_le(data, output);
                }
            }
        )+
    };
}

impl_numeric_stored_element!(
    f32 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    )),
    f64 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    )),
    i8 => Datatype::FixedPoint(FixedPointType::i8()),
    i16 => Datatype::FixedPoint(FixedPointType::i16()),
    i32 => Datatype::FixedPoint(FixedPointType::i32()),
    i64 => Datatype::FixedPoint(FixedPointType::i64()),
    u8 => Datatype::FixedPoint(FixedPointType::u8()),
    u16 => Datatype::FixedPoint(FixedPointType::u16()),
    u32 => Datatype::FixedPoint(FixedPointType::u32()),
    u64 => Datatype::FixedPoint(FixedPointType::u64()),
);

/// Decodes fixed-width, null-padded ASCII strings into [`FixedAscii<N>`] values.
pub struct AsciiDecoder<const N: usize> {
    width: FixedAsciiWidth<N>,
}

impl<const N: usize> ElementDecoder<FixedAscii<N>> for AsciiDecoder<N> {
    fn parse_decoder(stored: &Datatype) -> Result<Self, FormatError> {
        let width = FixedAsciiWidth::<N>::parse()?;
        if *stored != ascii_datatype_for_width(width) {
            return Err(FormatError::TypeMismatch {
                expected: "null-padded ASCII string with matching width",
                actual: numeric::datatype_class_name(stored),
            });
        }
        Ok(Self { width })
    }

    fn decoded_width(datatype: &Datatype) -> u32 {
        datatype.fixed_size().map_or(0, NonZeroU32::get)
    }

    fn decode_scalar(&self, raw: &[u8]) -> Result<FixedAscii<N>, FormatError> {
        self.width.decode_scalar(raw)
    }

    fn append_values(
        &self,
        raw: &[u8],
        output: &mut Vec<FixedAscii<N>>,
    ) -> Result<(), FormatError> {
        self.width.append_decoded(raw, output)
    }
}

impl<const N: usize> StoredElement for FixedAscii<N> {
    type Decoder = AsciiDecoder<N>;

    fn stored_datatype() -> Result<Datatype, FormatError> {
        Ok(ascii_datatype_for_width(FixedAsciiWidth::<N>::parse()?))
    }

    fn append_encoded(data: &[Self], output: &mut Vec<u8>) {
        output.reserve(mem::size_of_val(data));
        for value in data {
            output.extend_from_slice(value.as_bytes());
        }
    }
}

/// Builds the fixed-width, null-padded ASCII string datatype defined in "The Datatype Message" of
/// the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
fn ascii_datatype_for_width<const N: usize>(width: FixedAsciiWidth<N>) -> Datatype {
    Datatype::String(StringType::new(
        width.get(),
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ))
}
