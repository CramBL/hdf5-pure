//! Compound and complex slice encoding and decoding.

use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::{
    CompoundMember, CompoundType, Datatype, DatatypeByteOrder, DatatypeMemberName, FixedPointType,
    FloatingPointType, FormatError, H5Compound,
};
use hdf5_pure_format::__private::Narrow;

/// Encodes `values` into their compound [`Datatype`] and packed element bytes.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if the element size or total byte length
/// exceeds `usize::MAX`, or propagates errors from [`H5Compound::datatype`] and
/// [`H5Compound::encode`].
pub fn encode_compound_slice<T: H5Compound>(
    values: &[T],
) -> Result<(Datatype, Vec<u8>), FormatError> {
    let compound = T::datatype()?;
    let element_size = compound.size().get().to_usize()?;
    let total_bytes = values.len().checked_mul(element_size).ok_or_else(|| {
        FormatError::ValueTooLargeForPlatform {
            value: (values.len() as u64).saturating_mul(u64::from(compound.size().get())),
            target: "the address space",
        }
    })?;
    let mut raw = vec![0u8; total_bytes];
    for (value, slot) in values.iter().zip(raw.chunks_exact_mut(element_size)) {
        value.encode(slot)?;
    }
    Ok((Datatype::Compound(compound), raw))
}

/// Decodes packed compound element bytes into a vector of `T`.
///
/// Builds one decoder through [`H5Compound::decoder`] and reuses it for every element in `raw`.
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::Compound`],
/// [`FormatError::ValueTooLargeForPlatform`] if the element size exceeds `usize::MAX`, or
/// [`FormatError::DataSizeMismatch`] if `raw.len()` is not a multiple of the element size.
/// Propagates errors from [`H5Compound::decoder`] and [`H5Compound::decode`].
pub fn decode_compound_slice<T: H5Compound>(
    datatype: &Datatype,
    raw: &[u8],
) -> Result<Vec<T>, FormatError> {
    let Datatype::Compound(compound) = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "compound",
            actual: "non-compound",
        });
    };
    let element_size = compound.size().get().to_usize()?;
    if !raw.len().is_multiple_of(element_size) {
        return Err(FormatError::DataSizeMismatch {
            expected: element_size,
            actual: raw.len(),
        });
    }
    let decoder = T::decoder(compound)?;
    raw.chunks_exact(element_size)
        .map(|bytes| T::decode(&decoder, bytes))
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
    let Datatype::Compound(compound) = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "compound",
            actual: "non-compound",
        });
    };
    let element_size = compound.size().get().to_usize()?;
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

#[expect(
    clippy::expect_used,
    reason = "ComplexComponent is sealed to 1..=8-byte numeric primitives so two disjoint fields at 0 and width always form a valid compound"
)]
fn complex_pair_datatype<T: ComplexComponent>() -> Datatype {
    let component = T::datatype();
    let width = component
        .fixed_size()
        .expect("complex component is fixed-size")
        .get();
    let size = NonZeroU32::new(width * 2).expect("complex component size is nonzero");
    Datatype::Compound(
        CompoundType::new(
            size,
            vec![
                CompoundMember::new(DatatypeMemberName::from(c"real"), 0, component.clone()),
                CompoundMember::new(
                    DatatypeMemberName::from(c"imag"),
                    u64::from(width),
                    component,
                ),
            ],
        )
        .expect("real and imag fields are distinct and disjoint within twice the component width"),
    )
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
    use core::sync::atomic::{AtomicUsize, Ordering};

    use hdf5_pure_core::{
        CompoundType, Datatype, FixedPointType, FormatError, H5Compound, H5CompoundField,
    };

    use crate::compound::{self, ComplexComponent};

    #[test]
    fn encode_and_decode_slice_round_trip_tuples() {
        let values: Vec<(i8, u64, f32)> = vec![(-5, 42, 1.5), (127, u64::MAX, -0.25)];
        let (datatype, raw) = compound::encode_compound_slice(&values).unwrap();
        assert_eq!(datatype.fixed_size().unwrap().get(), 13);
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
    fn encode_slice_propagates_encode_error() {
        struct FailingEncoder;
        impl H5Compound for FailingEncoder {
            type Decoder = ();

            fn datatype() -> Result<CompoundType, FormatError> {
                <(i32, i32) as H5Compound>::datatype()
            }

            fn decoder(_datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
                Ok(())
            }

            fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
                Err(FormatError::DataSizeMismatch {
                    expected: output.len() + 1,
                    actual: output.len(),
                })
            }

            fn decode(_decoder: &Self::Decoder, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        assert_eq!(
            compound::encode_compound_slice(&[FailingEncoder]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 9,
                actual: 8,
            }
        );
    }

    #[test]
    fn decode_slice_constructs_decoder_once_across_elements() {
        static DECODER_CALLS: AtomicUsize = AtomicUsize::new(0);

        struct CountingRecord(i32);
        impl H5Compound for CountingRecord {
            type Decoder = <i32 as H5CompoundField>::Decoder;

            fn datatype() -> Result<CompoundType, FormatError> {
                <(i32,) as H5Compound>::datatype()
            }

            fn decoder(datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
                DECODER_CALLS.fetch_add(1, Ordering::Relaxed);
                i32::field_decoder(datatype.members()[0].datatype())
            }

            fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
                self.0.encode_field(output)
            }

            fn decode(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self(i32::decode_field(decoder, bytes)?))
            }
        }

        let (datatype, raw) = compound::encode_compound_slice(&[
            CountingRecord(1),
            CountingRecord(2),
            CountingRecord(3),
        ])
        .unwrap();
        DECODER_CALLS.store(0, Ordering::Relaxed);
        let decoded = compound::decode_compound_slice::<CountingRecord>(&datatype, &raw).unwrap();
        assert_eq!(
            decoded.iter().map(|record| record.0).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(DECODER_CALLS.load(Ordering::Relaxed), 1);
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
                expected: "compound",
                actual: "non-compound",
            }
        );

        let datatype = Datatype::from(<(i32, i16) as H5Compound>::datatype().unwrap());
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
        let Datatype::Compound(compound) = &datatype else {
            panic!("expected compound datatype, got {datatype:?}");
        };
        let members = compound.members();
        assert_eq!(compound.size().get(), (width * 2) as u32);
        assert_eq!(members.len(), 2);
        assert_eq!(members[0].name().as_bytes(), b"real");
        assert_eq!(members[0].byte_offset(), 0);
        assert_eq!(members[0].datatype(), &T::datatype());
        assert_eq!(members[1].name().as_bytes(), b"imag");
        assert_eq!(members[1].byte_offset(), width as u64);
        assert_eq!(members[1].datatype(), &T::datatype());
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
