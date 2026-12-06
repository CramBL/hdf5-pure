//! Checked numeric decode plans and fixed-point bit extraction.

use core::num::NonZeroU16;
use core::num::NonZeroU32;
use core::num::NonZeroUsize;

use hdf5_pure_core::{Datatype, FixedPointType, FloatingPointLayout, FormatError};
use hdf5_pure_format::__private::{FixedWidthByteOrder, StandardNumericLayout, StandardWidth};

/// A supported numeric encoding and its element width.
///
/// Fixed-point ranges are nonempty and fit within one to eight bytes. Floating-point encodings
/// are IEEE 754 binary32 or binary64. Byte order is little-endian or big-endian, and enumeration
/// sizes match their base types.
#[derive(Clone, Copy, Debug)]
pub struct NumericDecodePlan {
    element_size: NumericElementSize,
    encoding: NumericEncoding,
}

impl NumericDecodePlan {
    fn fixed_point(datatype: FixedPointType) -> Result<Self, FormatError> {
        let element_size = NumericElementSize::new(datatype.size())?;
        let order = FixedWidthByteOrder::try_from(datatype.byte_order())
            .map_err(|_order| FormatError::UnsupportedVaxByteOrder)?;
        let layout = datatype.layout();
        let signed = layout.signed();
        let bit_offset = layout.bit_offset();
        let precision = layout.precision();
        let width = match (element_size.get(), bit_offset, precision.get()) {
            (1, 0, 8) => Some(StandardWidth::OneByte),
            (2, 0, 16) => Some(StandardWidth::TwoBytes),
            (4, 0, 32) => Some(StandardWidth::FourBytes),
            (8, 0, 64) => Some(StandardWidth::EightBytes),
            _ => None,
        };
        let encoding = match width {
            Some(width) => NumericEncoding::StandardFixedPoint {
                signed,
                layout: StandardNumericLayout { width, order },
            },
            None => NumericEncoding::FixedPoint(FixedPointDecode {
                element_size,
                order,
                signed,
                bit_offset,
                precision,
            }),
        };
        Ok(Self {
            element_size,
            encoding,
        })
    }

    /// Returns the stored element width in bytes.
    pub const fn element_size(self) -> usize {
        self.element_size.get()
    }

    /// Returns the selected decoding representation for this datatype.
    pub const fn encoding(self) -> NumericEncoding {
        self.encoding
    }
}

impl TryFrom<&Datatype> for NumericDecodePlan {
    type Error = FormatError;

    /// Builds a decode plan for a fixed-point, floating-point, or enumeration datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NumericElementTooWide`] if the element width exceeds 8 bytes,
    /// [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds `usize::MAX`,
    /// [`FormatError::UnsupportedVaxByteOrder`] if the datatype uses VAX byte order,
    /// [`FormatError::UnsupportedFloatingPointLayout`] if a floating-point layout is neither
    /// IEEE 754 binary32 nor binary64, or [`FormatError::TypeMismatch`] for any other datatype.
    fn try_from(datatype: &Datatype) -> Result<Self, Self::Error> {
        #[expect(
            clippy::wildcard_enum_match_arm,
            reason = "Only fixed-point and floating-point datatypes have numeric decode plans"
        )]
        match effective_numeric(datatype) {
            Datatype::FixedPoint(numeric) => Self::fixed_point(*numeric),
            Datatype::FloatingPoint(numeric) => {
                let element_size = NumericElementSize::new(numeric.size())?;
                let order = FixedWidthByteOrder::try_from(numeric.byte_order())
                    .map_err(|_order| FormatError::UnsupportedVaxByteOrder)?;
                let encoding = match (
                    element_size.get(),
                    numeric.with_padding(false, false, false).layout(),
                ) {
                    (4, FloatingPointLayout::IEEE754_BINARY32) => NumericEncoding::Float32(order),
                    (8, FloatingPointLayout::IEEE754_BINARY64) => NumericEncoding::Float64(order),
                    _ => {
                        return Err(FormatError::UnsupportedFloatingPointLayout {
                            size: element_size.get(),
                            layout: numeric.layout(),
                        });
                    }
                };
                Ok(Self {
                    element_size,
                    encoding,
                })
            }
            other => Err(FormatError::TypeMismatch {
                expected: "numeric",
                actual: datatype_class_name(other),
            }),
        }
    }
}

/// The encodings supported by numeric reads, including fixed-point ranges within an element.
#[derive(Clone, Copy, Debug)]
pub enum NumericEncoding {
    /// A fixed-point bit range outside the standard 1-, 2-, 4-, and 8-byte integer layouts.
    FixedPoint(FixedPointDecode),
    /// An IEEE 754 binary32 floating-point value.
    Float32(FixedWidthByteOrder),
    /// An IEEE 754 binary64 floating-point value.
    Float64(FixedWidthByteOrder),
    /// A 1-, 2-, 4-, or 8-byte integer with zero bit offset and full-width precision.
    StandardFixedPoint {
        /// Whether the integer uses two's-complement signed representation.
        signed: bool,
        /// The element width and byte order.
        layout: StandardNumericLayout,
    },
}

/// A nonempty fixed-point bit range within the decode plan's element width.
#[derive(Clone, Copy, Debug)]
pub struct FixedPointDecode {
    element_size: NumericElementSize,
    order: FixedWidthByteOrder,
    signed: bool,
    bit_offset: u16,
    precision: NonZeroU16,
}

impl FixedPointDecode {
    /// Returns `true` if the bit range encodes a two's-complement signed integer.
    pub const fn signed(self) -> bool {
        self.signed
    }

    /// Extracts the bit range from one stored element as an unsigned integer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the element width.
    pub fn read_unsigned(self, bytes: &[u8]) -> Result<u64, FormatError> {
        let Self {
            element_size,
            order,
            signed: _,
            bit_offset,
            precision,
        } = self;
        if bytes.len() != element_size.get() {
            return Err(FormatError::DataSizeMismatch {
                expected: element_size.get(),
                actual: bytes.len(),
            });
        }
        let word = match order {
            FixedWidthByteOrder::LittleEndian => bytes
                .iter()
                .rev()
                .fold(0, |word, byte| (word << 8) | u64::from(*byte)),
            FixedWidthByteOrder::BigEndian => bytes
                .iter()
                .fold(0, |word, byte| (word << 8) | u64::from(*byte)),
        };
        let mask = u64::MAX >> (64 - precision.get());
        Ok((word >> bit_offset) & mask)
    }

    /// Extracts and sign-extends the bit range from one stored element.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the element width.
    pub fn read_signed(self, bytes: &[u8]) -> Result<i64, FormatError> {
        let shift = 64 - self.precision.get();
        Ok(i64::from_ne_bytes((self.read_unsigned(bytes)? << shift).to_ne_bytes()) >> shift)
    }
}

/// Returns the datatype that governs numeric decoding of `dt`.
///
/// Follows enumeration bases until it finds a datatype that is not an enumeration.
/// The numeric readers use that datatype's encoding to decode the stored values.
pub fn effective_numeric(mut dt: &Datatype) -> &Datatype {
    while let Datatype::Enumeration(datatype) = dt {
        dt = datatype.base_type();
    }
    dt
}

/// Returns the HDF5 datatype class name of `datatype` for [`FormatError::TypeMismatch`].
pub fn datatype_class_name(datatype: &Datatype) -> &'static str {
    match datatype {
        Datatype::FixedPoint(..) => "FixedPoint",
        Datatype::FloatingPoint(..) => "FloatingPoint",
        Datatype::String { .. } => "String",
        Datatype::Time(..) => "Time",
        Datatype::BitField(..) => "BitField",
        Datatype::Opaque { .. } => "Opaque",
        Datatype::Compound { .. } => "Compound",
        Datatype::Reference { .. } => "Reference",
        Datatype::Enumeration(_) => "Enumeration",
        Datatype::VariableLength(_) => "VariableLength",
        Datatype::Array { .. } => "Array",
        Datatype::Complex(_) => "Complex",
        _ => "Unknown",
    }
}

/// A numeric element size supported by the integer and floating-point readers.
///
/// The size is between one and eight bytes, inclusive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NumericElementSize(NonZeroUsize);

impl NumericElementSize {
    const MAX: usize = 8;

    /// Converts a datatype's element size to a supported numeric width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NumericElementTooWide`] for a size above eight bytes.
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the size does not fit in `usize`.
    fn new(size: NonZeroU32) -> Result<Self, FormatError> {
        #[expect(
            clippy::map_err_ignore,
            reason = "The semantics are fully communicated through the format error"
        )]
        let size =
            NonZeroUsize::try_from(size).map_err(|_| FormatError::ValueTooLargeForPlatform {
                value: size.get().into(),
                target: "usize",
            })?;

        if size.get() > Self::MAX {
            return Err(FormatError::NumericElementTooWide { size: size.get() });
        }

        Ok(Self(size))
    }

    /// Returns the element size in bytes.
    const fn get(self) -> usize {
        self.0.get()
    }
}
