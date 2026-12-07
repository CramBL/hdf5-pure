//! Compound and complex slice encoding and decoding.

use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use core::num::NonZeroUsize;

use hdf5_pure_core::{
    CompoundMember, CompoundType, Datatype, DatatypeByteOrder, DatatypeMemberName, FixedPointType,
    FloatingPointType, FormatError,
};
use hdf5_pure_format::__private::Narrow;

/// Encodes `values` into their compound [`Datatype`] and packed element bytes.
///
/// # Errors
///
/// Returns errors from [`CompoundType::datatype`] or [`require_compound_size`],
/// or [`FormatError::DataSizeMismatch`] if [`CompoundType::encode`] writes a
/// different number of bytes than the datatype's element size.
pub fn encode_compound_slice<T: CompoundType>(
    values: &[T],
) -> Result<(Datatype, Vec<u8>), FormatError> {
    let datatype = T::datatype()?;
    let element_size = require_compound_size(&datatype)?.get();
    let mut raw = Vec::with_capacity(values.len().saturating_mul(element_size));
    for value in values {
        let start = raw.len();
        value.encode(&mut raw);
        let actual = raw.len() - start;
        if actual != element_size {
            return Err(FormatError::DataSizeMismatch {
                expected: element_size,
                actual,
            });
        }
    }
    Ok((datatype, raw))
}

/// Decodes packed compound element bytes into a vector of `T`.
///
/// # Errors
///
/// Returns errors from [`require_compound_size`] or [`CompoundType::decode`],
/// or [`FormatError::DataSizeMismatch`] if `raw` contains an incomplete element.
pub fn decode_compound_slice<T: CompoundType>(
    datatype: &Datatype,
    raw: &[u8],
) -> Result<Vec<T>, FormatError> {
    let element_size = require_compound_size(datatype)?.get();
    if !raw.len().is_multiple_of(element_size) {
        return Err(FormatError::DataSizeMismatch {
            expected: element_size,
            actual: raw.len(),
        });
    }
    raw.chunks_exact(element_size)
        .map(|bytes| T::decode(datatype, bytes))
        .collect()
}

/// Returns the nonzero element byte size of a compound [`Datatype`].
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::Compound`],
/// [`FormatError::ValueTooLargeForPlatform`] if its size exceeds [`usize::MAX`], or
/// [`FormatError::InvalidCompoundSize`] if its size is zero.
pub fn require_compound_size(datatype: &Datatype) -> Result<NonZeroUsize, FormatError> {
    let Datatype::Compound { size, .. } = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "Compound",
            actual: "non-Compound",
        });
    };
    let element_size = size.to_usize()?;
    NonZeroUsize::new(element_size).ok_or(FormatError::InvalidCompoundSize)
}

/// A numeric scalar type that forms the components of a complex `{real, imag}` compound dataset.
///
/// Sealed to the ten built-in numeric primitives supported for complex pairs.
pub trait ComplexComponent: complex_component::Sealed + Copy {
    /// Returns the little-endian [`Datatype`] for one component.
    fn datatype() -> Datatype;

    /// Appends this component's little-endian bytes to `output`.
    fn append_le_bytes(self, output: &mut Vec<u8>);

    /// Decodes one little-endian component from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from
    /// [`core::mem::size_of::<Self>()`](core::mem::size_of).
    fn decode_le(bytes: &[u8]) -> Result<Self, FormatError>;
}

/// Encodes `(real, imag)` component pairs into a `{real, imag}` compound [`Datatype`] and
/// little-endian element bytes.
pub fn encode_complex_pairs<T: ComplexComponent>(data: &[(T, T)]) -> (Datatype, Vec<u8>) {
    let mut raw = Vec::with_capacity(mem::size_of_val(data));
    for &(re, im) in data {
        re.append_le_bytes(&mut raw);
        im.append_le_bytes(&mut raw);
    }
    (complex_pair_datatype::<T>(), raw)
}

fn complex_pair_datatype<T: ComplexComponent>() -> Datatype {
    let component = T::datatype();
    let width = component.type_size();
    Datatype::Compound {
        size: width * 2,
        members: vec![
            CompoundMember::new(DatatypeMemberName::from(c"real"), 0, component.clone()),
            CompoundMember::new(
                DatatypeMemberName::from(c"imag"),
                u64::from(width),
                component,
            ),
        ],
    }
}

mod complex_component {
    #[expect(
        unnameable_types,
        reason = "the private supertrait prevents implementations outside the supported numeric primitives"
    )]
    pub trait Sealed {}
}

macro_rules! impl_complex_component {
    ($($ty:ty => $datatype:expr),* $(,)?) => {
        $(
            impl complex_component::Sealed for $ty {}
            impl ComplexComponent for $ty {
                fn datatype() -> Datatype {
                    $datatype
                }
                fn append_le_bytes(self, output: &mut Vec<u8>) {
                    output.extend_from_slice(&self.to_le_bytes());
                }
                fn decode_le(bytes: &[u8]) -> Result<Self, FormatError> {
                    let array = bytes.try_into().map_err(|_error| FormatError::DataSizeMismatch {
                        expected: mem::size_of::<Self>(),
                        actual: bytes.len(),
                    })?;
                    Ok(Self::from_le_bytes(array))
                }
            }
        )*
    };
}

impl_complex_component! {
    f64 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    )),
    f32 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    )),
    i64 => Datatype::FixedPoint(FixedPointType::i64()),
    i32 => Datatype::FixedPoint(FixedPointType::i32()),
    i16 => Datatype::FixedPoint(FixedPointType::i16()),
    i8 => Datatype::FixedPoint(FixedPointType::i8()),
    u64 => Datatype::FixedPoint(FixedPointType::u64()),
    u32 => Datatype::FixedPoint(FixedPointType::u32()),
    u16 => Datatype::FixedPoint(FixedPointType::u16()),
    u8 => Datatype::FixedPoint(FixedPointType::u8()),
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem;

    use hdf5_pure_core::{CompoundType, Datatype, FixedPointType, FormatError};

    use crate::compound::{self, ComplexComponent};

    #[test]
    fn encode_and_decode_slice_round_trip_tuples() {
        let values: Vec<(i8, u64, f32)> = vec![(-5, 42, 1.5), (127, u64::MAX, -0.25)];
        let (datatype, raw) = compound::encode_compound_slice(&values).unwrap();
        assert_eq!(datatype.type_size(), 13);
        assert_eq!(raw.len(), 26);
        let decoded: Vec<(i8, u64, f32)> =
            compound::decode_compound_slice(&datatype, &raw).unwrap();
        assert_eq!(decoded, values);

        let empty: Vec<(i32, f64)> = Vec::new();
        let (empty_dt, empty_raw) = compound::encode_compound_slice(&empty).unwrap();
        assert!(empty_raw.is_empty());
        assert_eq!(
            compound::decode_compound_slice::<(i32, f64)>(&empty_dt, &empty_raw).unwrap(),
            empty
        );
    }

    #[test]
    fn encode_slice_rejects_non_compound_and_zero_size_datatypes() {
        struct NonCompound;
        impl CompoundType for NonCompound {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FixedPoint(FixedPointType::i32()))
            }
            fn encode(&self, _output: &mut Vec<u8>) {}
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        struct ZeroSizeCompound;
        impl CompoundType for ZeroSizeCompound {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::Compound {
                    size: 0,
                    members: Vec::new(),
                })
            }
            fn encode(&self, _output: &mut Vec<u8>) {}
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        assert_eq!(
            compound::encode_compound_slice(&[NonCompound]).unwrap_err(),
            FormatError::TypeMismatch {
                expected: "Compound",
                actual: "non-Compound",
            }
        );
        assert_eq!(
            compound::encode_compound_slice(&[ZeroSizeCompound]).unwrap_err(),
            FormatError::InvalidCompoundSize
        );
    }

    #[test]
    fn encode_slice_rejects_element_length_mismatch() {
        struct ShortEncoder;
        impl CompoundType for ShortEncoder {
            fn datatype() -> Result<Datatype, FormatError> {
                <(i32, i32)>::datatype()
            }
            fn encode(&self, output: &mut Vec<u8>) {
                output.extend_from_slice(&[1, 2, 3]);
            }
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        assert_eq!(
            compound::encode_compound_slice(&[ShortEncoder]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 8,
                actual: 3,
            }
        );
    }

    #[test]
    fn decode_slice_rejects_invalid_datatype_and_misaligned_bytes() {
        assert_eq!(
            compound::decode_compound_slice::<(i32,)>(
                &Datatype::FixedPoint(FixedPointType::i32()),
                &[0; 4],
            )
            .unwrap_err(),
            FormatError::TypeMismatch {
                expected: "Compound",
                actual: "non-Compound",
            }
        );

        let zero_compound = Datatype::Compound {
            size: 0,
            members: Vec::new(),
        };
        assert_eq!(
            compound::decode_compound_slice::<(i32,)>(&zero_compound, &[]).unwrap_err(),
            FormatError::InvalidCompoundSize
        );

        let datatype = <(i32, i16)>::datatype().unwrap();
        assert_eq!(
            compound::decode_compound_slice::<(i32, i16)>(&datatype, &[0; 7]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 6,
                actual: 7,
            }
        );
    }

    fn assert_complex_encoding<T>(pairs: &[(T, T)], expected_bytes: &[u8])
    where
        T: ComplexComponent,
    {
        let width = mem::size_of::<T>();
        let (datatype, raw) = compound::encode_complex_pairs(pairs);
        assert_eq!(datatype, super::complex_pair_datatype::<T>());
        let Datatype::Compound { size, members } = &datatype else {
            panic!("expected compound datatype, got {datatype:?}");
        };
        assert_eq!(*size, (width * 2) as u32);
        assert_eq!(members.len(), 2);
        assert_eq!(members[0].name.as_bytes(), b"real");
        assert_eq!(members[0].byte_offset, 0);
        assert_eq!(members[0].datatype, T::datatype());
        assert_eq!(members[1].name.as_bytes(), b"imag");
        assert_eq!(members[1].byte_offset, width as u64);
        assert_eq!(members[1].datatype, T::datatype());
        assert_eq!(raw, expected_bytes);
    }

    #[test]
    fn encode_complex_pairs_builds_real_imag_compound_and_le_bytes() {
        assert_complex_encoding::<f64>(&[], &[]);
        assert_complex_encoding(
            &[(1.5f64, -2.5f64), (0.0, 3.25)],
            &[
                1.5f64.to_le_bytes(),
                (-2.5f64).to_le_bytes(),
                0.0f64.to_le_bytes(),
                3.25f64.to_le_bytes(),
            ]
            .concat(),
        );
        assert_complex_encoding(
            &[(1.0f32, -0.5f32)],
            &[1.0f32.to_le_bytes(), (-0.5f32).to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-1i64, 2i64)],
            &[(-1i64).to_le_bytes(), 2i64.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-3i32, 4i32)],
            &[(-3i32).to_le_bytes(), 4i32.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-5i16, 6i16)],
            &[(-5i16).to_le_bytes(), 6i16.to_le_bytes()].concat(),
        );
        assert_complex_encoding(&[(-7i8, 8i8)], &[(-7i8).to_le_bytes()[0], 8]);
        assert_complex_encoding(
            &[(9u64, 10u64)],
            &[9u64.to_le_bytes(), 10u64.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(11u32, 12u32)],
            &[11u32.to_le_bytes(), 12u32.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(13u16, 14u16)],
            &[13u16.to_le_bytes(), 14u16.to_le_bytes()].concat(),
        );
        assert_complex_encoding(&[(15u8, 16u8)], &[15, 16]);
    }

    #[test]
    fn complex_component_decode_le_round_trips_and_rejects_wrong_length() {
        assert_eq!(f64::decode_le(&1.5f64.to_le_bytes()).unwrap(), 1.5);
        assert_eq!(i32::decode_le(&(-42i32).to_le_bytes()).unwrap(), -42);
        assert_eq!(
            f64::decode_le(&[0; 7]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 8,
                actual: 7,
            }
        );
    }
}
