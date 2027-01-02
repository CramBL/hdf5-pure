//! Complex scalar types and bulk complex-slice `serde` helpers.
//!
//! Each `Complex*` type serializes with a reserved `serde` struct name so the MAT v7.3 serializer
//! writes it as an HDF5 compound `{real, imag}` dataset with the matching `MATLAB_class`
//! attribute. The `*_array` functions serialize a slice of [`ComplexElement`] values as a single
//! native-endian byte payload.

use core::fmt;
use core::mem;
use core::slice;
use core::str;

use serde::de::{self, MapAccess, Unexpected, Visitor};
use serde::ser::SerializeStruct as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::value::ComplexTag;

/// Complex element types accepted by the bulk slice helpers in [`crate::complex`].
///
/// Implemented for every `Complex*` type in this crate ([`Complex64`], [`Complex32`], and the signed
/// and unsigned integer variants) and, with the `num-complex` feature enabled, for
/// `num_complex::Complex<T>` over the same ten scalar component types.
///
/// # Safety
///
/// An implementing type must have a guaranteed layout (`#[repr(C)]` or `#[repr(transparent)]`) of
/// two contiguous [`Self::Component`] fields (real part first, imaginary part second) with no
/// padding, uninitialized bytes, pointers, references, or interior mutability.
#[expect(
    unsafe_code,
    reason = "implementing types must uphold the padding-free two-component memory layout"
)]
pub unsafe trait ComplexElement: Copy {
    /// Scalar type of the real and imaginary parts.
    type Component;
}

macro_rules! complex_types {
    ($($name:ident => $scalar:ty, $sentinel:ident, $array_sentinel:ident,
       $array_fn:ident, $tag:ident $(, $eq:ident)?);* $(;)?) => {
        $(
            #[doc = concat!("Reserved `serde` struct name for [`", stringify!($name), "`].")]
            pub(crate) const $sentinel: &str =
                concat!("__hdf5_pure_mat_", stringify!($name), "__");

            #[doc = concat!(
                "Reserved `serde` newtype name for a contiguous slice of [`",
                stringify!($name),
                "`] serialized by [`",
                stringify!($array_fn),
                "`]."
            )]
            pub(crate) const $array_sentinel: &str =
                concat!("__hdf5_pure_mat_", stringify!($name), "_array__");

            #[doc = concat!("Complex number with `", stringify!($scalar), "` components.")]
            ///
            /// Uses `#[repr(C)]` with `re` followed by `im` so a slice works with the matching
            /// bulk helper in [`crate::complex`]. Serializes as a `{ real, imag }` struct under a
            /// reserved MAT struct name so [`crate::to_bytes`] and
            /// [`crate::to_bytes_with_options`] emit an HDF5 compound `{real, imag}` dataset with
            /// the component type's `MATLAB_class`.
            #[derive(Clone, Copy, Debug, $($eq,)? PartialEq)]
            #[repr(C)]
            pub struct $name {
                /// Real part.
                pub re: $scalar,
                /// Imaginary part.
                pub im: $scalar,
            }

            impl $name {
                /// Creates a complex number from its real and imaginary parts.
                #[must_use]
                pub const fn new(re: $scalar, im: $scalar) -> Self {
                    Self { re, im }
                }
            }

            impl Serialize for $name {
                fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                    let mut state = serializer.serialize_struct($sentinel, 2)?;
                    state.serialize_field("real", &self.re)?;
                    state.serialize_field("imag", &self.im)?;
                    state.end()
                }
            }

            impl<'de> Deserialize<'de> for $name {
                fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    struct ComplexVisitor;

                    impl<'de> Visitor<'de> for ComplexVisitor {
                        type Value = $name;

                        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                            f.write_str("a struct with fields `real` and `imag`")
                        }

                        fn visit_map<A: MapAccess<'de>>(
                            self,
                            mut map: A,
                        ) -> Result<$name, A::Error> {
                            let mut re: Option<$scalar> = None;
                            let mut im: Option<$scalar> = None;
                            while let Some(field) = map.next_key::<ComplexField>()? {
                                match field {
                                    ComplexField::Real => re = Some(map.next_value()?),
                                    ComplexField::Imag => im = Some(map.next_value()?),
                                    ComplexField::Unknown => {
                                        let _: de::IgnoredAny = map.next_value()?;
                                    }
                                }
                            }
                            Ok($name {
                                re: re.ok_or_else(|| de::Error::missing_field("real"))?,
                                im: im.ok_or_else(|| de::Error::missing_field("imag"))?,
                            })
                        }
                    }

                    deserializer.deserialize_struct(
                        $sentinel,
                        &["real", "imag"],
                        ComplexVisitor,
                    )
                }
            }

            #[doc = concat!(
                "Serializes a slice of complex `",
                stringify!($scalar),
                "` values as a single MAT v7.3 complex array."
            )]
            ///
            /// Intended for `#[serde(serialize_with = "...")]`. Emits a MAT-specific newtype
            /// struct containing raw native-endian bytes, bypassing per-element `serde` struct
            /// serialization. For an empty slice, the MAT v7.3 serializer preserves the component
            /// class and writes a `0x0` complex dataset. Other `serde` formats observe a raw byte
            /// string.
            ///
            /// # Panics
            ///
            #[doc = concat!(
                "Panics if `core::mem::size_of::<T>() != 2 * core::mem::size_of::<",
                stringify!($scalar),
                ">()`."
            )]
            ///
            /// # Errors
            ///
            /// Returns the serializer's error if serializing the newtype struct or byte slice
            /// fails.
            pub fn $array_fn<S, T>(data: &[T], serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
                T: ComplexElement<Component = $scalar>,
            {
                assert_eq!(
                    mem::size_of::<T>(),
                    2 * mem::size_of::<$scalar>(),
                    concat!(
                        "hdf5_pure_mat::complex::",
                        stringify!($array_fn),
                        ": ComplexElement impl has the wrong element size",
                    ),
                );
                #[expect(
                    unsafe_code,
                    reason = "reinterprets a slice of layout-checked complex values as bytes without copying"
                )]
                // SAFETY: `T: ComplexElement<Component = $scalar>` guarantees an initialized,
                // padding-free layout of two `$scalar` values, with size verified by the assertion
                // above. `u8` has alignment 1 and `data.as_ptr()` is valid for
                // `size_of_val(data)` bytes, including when `data` is empty.
                let raw: &[u8] = unsafe {
                    slice::from_raw_parts(data.as_ptr().cast::<u8>(), mem::size_of_val(data))
                };
                serializer.serialize_newtype_struct($array_sentinel, &RawComplexBytes(raw))
            }

            #[expect(
                unsafe_code,
                reason = "generated Complex* types use repr(C) with two contiguous scalar fields"
            )]
            // SAFETY: `$name` is `#[repr(C)]` with two `$scalar` fields (`re`, `im`) and no
            // padding.
            unsafe impl ComplexElement for $name {
                type Component = $scalar;
            }

            #[cfg(feature = "num-complex")]
            #[expect(
                unsafe_code,
                reason = "num_complex::Complex uses repr(C) with two contiguous scalar fields"
            )]
            // SAFETY: `num_complex::Complex<$scalar>` is `#[repr(C)]` with two `$scalar` fields
            // (`re`, `im`) and no padding.
            unsafe impl ComplexElement for num_complex::Complex<$scalar> {
                type Component = $scalar;
            }
        )*

        /// Returns the [`ComplexTag`] for a reserved scalar complex struct name, if recognized.
        pub(crate) fn complex_tag_for_sentinel(sentinel: &str) -> Option<ComplexTag> {
            match sentinel {
                $($sentinel => Some(ComplexTag::$tag),)*
                _ => None,
            }
        }

        /// Returns the [`ComplexTag`] for a reserved bulk complex-array newtype name, if
        /// recognized.
        pub(crate) fn complex_tag_for_array_sentinel(sentinel: &str) -> Option<ComplexTag> {
            match sentinel {
                $($array_sentinel => Some(ComplexTag::$tag),)*
                _ => None,
            }
        }
    };
}

complex_types! {
    Complex64 => f64, COMPLEX64_SENTINEL, COMPLEX64_ARRAY_SENTINEL, f64_array, F64;
    Complex32 => f32, COMPLEX32_SENTINEL, COMPLEX32_ARRAY_SENTINEL, f32_array, F32;
    ComplexI64 => i64, COMPLEX_I64_SENTINEL, COMPLEX_I64_ARRAY_SENTINEL, i64_array, I64, Eq;
    ComplexI32 => i32, COMPLEX_I32_SENTINEL, COMPLEX_I32_ARRAY_SENTINEL, i32_array, I32, Eq;
    ComplexI16 => i16, COMPLEX_I16_SENTINEL, COMPLEX_I16_ARRAY_SENTINEL, i16_array, I16, Eq;
    ComplexI8 => i8, COMPLEX_I8_SENTINEL, COMPLEX_I8_ARRAY_SENTINEL, i8_array, I8, Eq;
    ComplexU64 => u64, COMPLEX_U64_SENTINEL, COMPLEX_U64_ARRAY_SENTINEL, u64_array, U64, Eq;
    ComplexU32 => u32, COMPLEX_U32_SENTINEL, COMPLEX_U32_ARRAY_SENTINEL, u32_array, U32, Eq;
    ComplexU16 => u16, COMPLEX_U16_SENTINEL, COMPLEX_U16_ARRAY_SENTINEL, u16_array, U16, Eq;
    ComplexU8 => u8, COMPLEX_U8_SENTINEL, COMPLEX_U8_ARRAY_SENTINEL, u8_array, U8, Eq;
}

enum ComplexField {
    Imag,
    Real,
    Unknown,
}

impl<'de> Deserialize<'de> for ComplexField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ComplexFieldVisitor;

        impl Visitor<'_> for ComplexFieldVisitor {
            type Value = ComplexField;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string")
            }

            fn visit_str<E: de::Error>(self, field_name: &str) -> Result<ComplexField, E> {
                Ok(match field_name {
                    "real" => ComplexField::Real,
                    "imag" => ComplexField::Imag,
                    _ => ComplexField::Unknown,
                })
            }

            fn visit_bytes<E: de::Error>(self, field_name: &[u8]) -> Result<ComplexField, E> {
                match str::from_utf8(field_name) {
                    Ok(field_name) => self.visit_str(field_name),
                    Err(_) => Err(E::invalid_value(Unexpected::Bytes(field_name), &self)),
                }
            }
        }

        deserializer.deserialize_string(ComplexFieldVisitor)
    }
}

struct RawComplexBytes<'a>(&'a [u8]);

impl Serialize for RawComplexBytes<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::options::Options;
    use crate::ser::value::{Leaf, Value};
    use crate::ser::value_ser::ValueSerializer;
    use crate::value::ComplexVec;

    #[test]
    fn sentinel_maps_to_expected_complex_tag() {
        assert_eq!(
            complex_tag_for_sentinel(COMPLEX_I16_SENTINEL),
            Some(ComplexTag::I16)
        );
        assert_eq!(
            complex_tag_for_sentinel(COMPLEX64_SENTINEL),
            Some(ComplexTag::F64)
        );
        assert_eq!(complex_tag_for_sentinel("SomeUserStruct"), None);
    }

    #[test]
    fn array_helpers_serialize_nonempty_and_empty_slices() {
        let opts = Options::default();

        let pairs = [ComplexI16::new(1, -2), ComplexI16::new(3, -4)];
        assert_eq!(
            i16_array(&pairs, ValueSerializer::new(&opts)).unwrap(),
            Value::Leaf(Leaf::ComplexVec1D(ComplexVec::I16(vec![(1, -2), (3, -4)]))),
        );

        let empty: &[ComplexI16] = &[];
        assert_eq!(
            i16_array(empty, ValueSerializer::new(&opts)).unwrap(),
            Value::Leaf(Leaf::ComplexVec1D(ComplexVec::I16(Vec::new()))),
        );

        let wide = [Complex64::new(1.5, -2.5)];
        assert_eq!(
            f64_array(&wide, ValueSerializer::new(&opts)).unwrap(),
            Value::Leaf(Leaf::ComplexVec1D(ComplexVec::F64(vec![(1.5, -2.5)]))),
        );
    }

    #[cfg(feature = "num-complex")]
    macro_rules! num_complex_arrays {
        ($($test:ident => $component:ty, $helper:ident, $variant:ident,
            $class:literal, [$first:expr, $second:expr]),* $(,)?) => {
            $(
                #[rstest::rstest]
                #[case::empty(&[])]
                #[case::single(&[$first])]
                #[case::multiple(&[$first, $second])]
                fn $test(#[case] expected: &[($component, $component)]) {
                    use num_complex::Complex;

                    let values: Vec<Complex<$component>> = expected
                        .iter()
                        .map(|&(re, im)| Complex::new(re, im))
                        .collect();
                    let options = Options::default();
                    assert_eq!(
                        super::$helper(&values, ValueSerializer::new(&options)).unwrap(),
                        Value::Leaf(Leaf::ComplexVec1D(
                            ComplexVec::$variant(expected.to_vec())
                        )),
                    );

                    #[cfg(not(miri))]
                    {
                        use hdf5_pure_engine::File;

                        #[derive(Serialize)]
                        struct Capture<'a> {
                            samples: Samples<'a>,
                        }

                        struct Samples<'a>(&'a [Complex<$component>]);

                        impl Serialize for Samples<'_> {
                            fn serialize<S: Serializer>(
                                &self,
                                serializer: S,
                            ) -> Result<S::Ok, S::Error> {
                                super::$helper(self.0, serializer)
                            }
                        }

                        let bytes = crate::to_bytes(&Capture {
                            samples: Samples(&values),
                        })
                        .unwrap();
                        let file = File::from_bytes(bytes).unwrap();
                        let dataset = file.dataset("samples").unwrap();
                        let shape = if expected.is_empty() {
                            [0, 0]
                        } else {
                            [1, u64::try_from(expected.len()).unwrap()]
                        };
                        assert_eq!(dataset.shape().unwrap(), &shape);
                        assert_eq!(
                            dataset
                                .attr("MATLAB_class")
                                .unwrap()
                                .unwrap()
                                .value()
                                .unwrap()
                                .as_str(),
                            Some($class),
                        );
                        let expected_bytes: Vec<u8> = expected
                            .iter()
                            .flat_map(|(re, im)| {
                                re.to_le_bytes().into_iter().chain(im.to_le_bytes())
                            })
                            .collect();
                        assert_eq!(dataset.read_raw().unwrap(), expected_bytes);
                    }
                }
            )*
        };
    }

    #[cfg(feature = "num-complex")]
    num_complex_arrays! {
        num_complex_f64_arrays_preserve_components =>
            f64, f64_array, F64, "double", [(1.5, -2.5), (-3.25, 4.75)],
        num_complex_f32_arrays_preserve_components =>
            f32, f32_array, F32, "single", [(1.5, -2.5), (-3.25, 4.75)],
        num_complex_i64_arrays_preserve_components =>
            i64, i64_array, I64, "int64", [(i64::MIN, i64::MAX), (17, -31)],
        num_complex_i32_arrays_preserve_components =>
            i32, i32_array, I32, "int32", [(i32::MIN, i32::MAX), (17, -31)],
        num_complex_i16_arrays_preserve_components =>
            i16, i16_array, I16, "int16", [(i16::MIN, i16::MAX), (17, -31)],
        num_complex_i8_arrays_preserve_components =>
            i8, i8_array, I8, "int8", [(i8::MIN, i8::MAX), (17, -31)],
        num_complex_u64_arrays_preserve_components =>
            u64, u64_array, U64, "uint64", [(u64::MAX, 0), (17, 31)],
        num_complex_u32_arrays_preserve_components =>
            u32, u32_array, U32, "uint32", [(u32::MAX, 0), (17, 31)],
        num_complex_u16_arrays_preserve_components =>
            u16, u16_array, U16, "uint16", [(u16::MAX, 0), (17, 31)],
        num_complex_u8_arrays_preserve_components =>
            u8, u8_array, U8, "uint8", [(u8::MAX, 0), (17, 31)],
    }
}
