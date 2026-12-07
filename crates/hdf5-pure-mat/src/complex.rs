//! Complex number types and slice serialization helpers for MATLAB v7.3 files.
//!
//! MATLAB stores complex arrays as HDF5 compound `{real, imag}` datasets whose
//! `MATLAB_class` matches the component type. Each type in this module
//! serializes with a reserved struct name so a MAT serializer can emit the
//! matching compound dataset without widening the components.
//!
//! The `*_array` functions serialize a whole slice of [`ComplexElement`] values
//! as raw native-endian component bytes in a single newtype struct, avoiding
//! per-element serde struct dispatch on large captures.

use core::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::value::ComplexTag;

macro_rules! complex_types {
    ($($name:ident => $scalar:ty, $sentinel:ident, $array_sentinel:ident,
       $array_fn:ident, $tag:ident),* $(,)?) => {
        $(
            #[doc = concat!("Reserved struct name for [`", stringify!($name), "`].")]
            pub(crate) const $sentinel: &str =
                concat!("__hdf5_pure_mat_", stringify!($name), "__");

            #[doc = concat!(
                "Reserved newtype name for a slice serialized with [`",
                stringify!($array_fn),
                "`]."
            )]
            pub(crate) const $array_sentinel: &str =
                concat!("__hdf5_pure_mat_", stringify!($name), "_array__");

            #[doc = concat!("A complex number with `", stringify!($scalar), "` components.")]
            ///
            /// Uses `#[repr(C)]` with `re` followed by `im`, so a slice of this type
            /// satisfies [`ComplexElement`] for the matching array serializer.
            #[derive(Debug, Clone, Copy, PartialEq)]
            #[repr(C)]
            pub struct $name {
                /// Real component.
                pub re: $scalar,
                /// Imaginary component.
                pub im: $scalar,
            }

            impl $name {
                /// Creates a complex number from real and imaginary components.
                pub const fn new(re: $scalar, im: $scalar) -> Self {
                    Self { re, im }
                }
            }

            impl Serialize for $name {
                fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                    let mut s = serializer.serialize_struct($sentinel, 2)?;
                    s.serialize_field("real", &self.re)?;
                    s.serialize_field("imag", &self.im)?;
                    s.end()
                }
            }

            impl<'de> Deserialize<'de> for $name {
                fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    struct ComplexVisitor;

                    impl<'de> Visitor<'de> for ComplexVisitor {
                        type Value = $name;
                        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                            f.write_str(concat!(
                                stringify!($name),
                                " struct with fields `real` and `imag`"
                            ))
                        }
                        fn visit_map<A: MapAccess<'de>>(
                            self,
                            mut map: A,
                        ) -> Result<$name, A::Error> {
                            let mut re: Option<$scalar> = None;
                            let mut im: Option<$scalar> = None;
                            while let Some(key) = map.next_key::<String>()? {
                                match key.as_str() {
                                    "real" => re = Some(map.next_value()?),
                                    "imag" => im = Some(map.next_value()?),
                                    _ => {
                                        let _: serde::de::IgnoredAny = map.next_value()?;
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
                "Serializes a slice of `",
                stringify!($scalar),
                "` complex elements as raw native-endian component bytes."
            )]
            ///
            /// Intended for `#[serde(serialize_with = ...)]` on a complex vector or
            /// slice field.
            ///
            /// # Panics
            ///
            /// Panics if `size_of::<T>()` is not twice `size_of::<T::Component>()`.
            ///
            /// # Errors
            ///
            /// Returns any error produced by `serializer`.
            pub fn $array_fn<S, T>(data: &[T], serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
                T: ComplexElement<Component = $scalar>,
            {
                assert_eq!(
                    core::mem::size_of::<T>(),
                    2 * core::mem::size_of::<$scalar>(),
                    concat!(
                        "mat::complex::", stringify!($array_fn),
                        ": ComplexElement impl has the wrong element size",
                    ),
                );
                // SAFETY: `T: ComplexElement<Component = $scalar>` guarantees that every byte of
                // `T` is initialized data laid out as two `$scalar` values with no padding, and
                // the size assertion above checks the width. Reading as `u8` requires alignment 1,
                // the byte length comes from `size_of_val(data)`, and `as_ptr` is non-null even
                // for empty slices.
                let raw: &[u8] = unsafe {
                    core::slice::from_raw_parts(
                        data.as_ptr().cast::<u8>(),
                        core::mem::size_of_val(data),
                    )
                };
                serializer.serialize_newtype_struct($array_sentinel, &RawComplexBytes(raw))
            }

            // SAFETY: Declared `#[repr(C)]` above with two `$scalar` fields, real first, leaving
            // no padding between equal-width scalars.
            unsafe impl ComplexElement for $name {
                type Component = $scalar;
            }

            // SAFETY: `num_complex::Complex<T>` is `#[repr(C)]` with `re` followed by `im` and
            // no padding between equal-width scalars.
            #[cfg(feature = "num-complex")]
            unsafe impl ComplexElement for num_complex::Complex<$scalar> {
                type Component = $scalar;
            }
        )*

        /// Returns the [`ComplexTag`] for a scalar complex struct name, or `None`
        /// if `name` is unrecognized.
        #[cfg_attr(
            not(test),
            expect(
                dead_code,
                reason = "crate-internal sentinel lookup shared by the MAT serializer and deserializer"
            )
        )]
        pub(crate) fn complex_tag_for_sentinel(name: &str) -> Option<ComplexTag> {
            match name {
                $($sentinel => Some(ComplexTag::$tag),)*
                _ => None,
            }
        }

        /// Returns the [`ComplexTag`] for a complex array newtype name, or `None`
        /// if `name` is unrecognized.
        #[cfg_attr(
            not(test),
            expect(
                dead_code,
                reason = "crate-internal sentinel lookup shared by the MAT serializer and deserializer"
            )
        )]
        pub(crate) fn complex_tag_for_array_sentinel(name: &str) -> Option<ComplexTag> {
            match name {
                $($array_sentinel => Some(ComplexTag::$tag),)*
                _ => None,
            }
        }
    };
}

/// A complex element type whose in-memory layout is two contiguous components.
///
/// Implemented for every `Complex*` type in this module and, with the
/// `num-complex` feature enabled, for `num_complex::Complex<T>` over the same
/// scalar types.
///
/// # Safety
///
/// `Self` must have a guaranteed layout (`#[repr(C)]` or `#[repr(transparent)]`) of two
/// `Component` fields with the real component first, no padding, no uninitialized bytes, and no
/// interior mutability.
pub unsafe trait ComplexElement: Copy {
    /// The real and imaginary component type.
    type Component;
}

struct RawComplexBytes<'a>(&'a [u8]);

impl Serialize for RawComplexBytes<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

complex_types! {
    Complex64 => f64, COMPLEX64_SENTINEL, COMPLEX64_ARRAY_SENTINEL, f64_array, F64,
    Complex32 => f32, COMPLEX32_SENTINEL, COMPLEX32_ARRAY_SENTINEL, f32_array, F32,
    ComplexI64 => i64, COMPLEX_I64_SENTINEL, COMPLEX_I64_ARRAY_SENTINEL, i64_array, I64,
    ComplexI32 => i32, COMPLEX_I32_SENTINEL, COMPLEX_I32_ARRAY_SENTINEL, i32_array, I32,
    ComplexI16 => i16, COMPLEX_I16_SENTINEL, COMPLEX_I16_ARRAY_SENTINEL, i16_array, I16,
    ComplexI8 => i8, COMPLEX_I8_SENTINEL, COMPLEX_I8_ARRAY_SENTINEL, i8_array, I8,
    ComplexU64 => u64, COMPLEX_U64_SENTINEL, COMPLEX_U64_ARRAY_SENTINEL, u64_array, U64,
    ComplexU32 => u32, COMPLEX_U32_SENTINEL, COMPLEX_U32_ARRAY_SENTINEL, u32_array, U32,
    ComplexU16 => u16, COMPLEX_U16_SENTINEL, COMPLEX_U16_ARRAY_SENTINEL, u16_array, U16,
    ComplexU8 => u8, COMPLEX_U8_SENTINEL, COMPLEX_U8_ARRAY_SENTINEL, u8_array, U8,
}

#[cfg(test)]
mod tests {
    use core::fmt;

    use serde::ser::{self, Impossible, Serialize, Serializer};

    use super::*;
    use crate::value::ComplexVec;

    #[derive(Debug)]
    struct CaptureError(String);

    impl fmt::Display for CaptureError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for CaptureError {}

    impl ser::Error for CaptureError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct RawBytesCapture;

    impl Serializer for RawBytesCapture {
        type Ok = Vec<u8>;
        type Error = CaptureError;
        type SerializeSeq = Impossible<Vec<u8>, CaptureError>;
        type SerializeTuple = Impossible<Vec<u8>, CaptureError>;
        type SerializeTupleStruct = Impossible<Vec<u8>, CaptureError>;
        type SerializeTupleVariant = Impossible<Vec<u8>, CaptureError>;
        type SerializeMap = Impossible<Vec<u8>, CaptureError>;
        type SerializeStruct = Impossible<Vec<u8>, CaptureError>;
        type SerializeStructVariant = Impossible<Vec<u8>, CaptureError>;

        fn serialize_bytes(self, v: &[u8]) -> Result<Vec<u8>, CaptureError> {
            Ok(v.to_vec())
        }

        fn serialize_bool(self, _: bool) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_i8(self, _: i8) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_u32(self, _: u32) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_u64(self, _: u64) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_f32(self, _: f32) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_f64(self, _: f64) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_char(self, _: char) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_str(self, _: &str) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_none(self) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_unit(self) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<Vec<u8>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_seq(
            self,
            _: Option<usize>,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_tuple(
            self,
            _: usize,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_map(
            self,
            _: Option<usize>,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<Vec<u8>, CaptureError>, CaptureError> {
            Err(CaptureError("expected bytes".into()))
        }
    }

    struct ArraySentinelCapture;

    impl Serializer for ArraySentinelCapture {
        type Ok = ComplexVec;
        type Error = CaptureError;
        type SerializeSeq = Impossible<ComplexVec, CaptureError>;
        type SerializeTuple = Impossible<ComplexVec, CaptureError>;
        type SerializeTupleStruct = Impossible<ComplexVec, CaptureError>;
        type SerializeTupleVariant = Impossible<ComplexVec, CaptureError>;
        type SerializeMap = Impossible<ComplexVec, CaptureError>;
        type SerializeStruct = Impossible<ComplexVec, CaptureError>;
        type SerializeStructVariant = Impossible<ComplexVec, CaptureError>;

        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            name: &'static str,
            value: &T,
        ) -> Result<ComplexVec, CaptureError> {
            let tag = complex_tag_for_array_sentinel(name)
                .ok_or_else(|| CaptureError(format!("unknown array sentinel {name:?}")))?;
            let bytes = value.serialize(RawBytesCapture)?;
            ComplexVec::from_native_bytes(tag, &bytes).map_err(|err| CaptureError(err.to_string()))
        }

        fn serialize_bool(self, _: bool) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_i8(self, _: i8) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_u32(self, _: u32) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_u64(self, _: u64) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_f32(self, _: f32) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_f64(self, _: f64) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_char(self, _: char) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_str(self, _: &str) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_none(self) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_unit(self) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<ComplexVec, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_seq(
            self,
            _: Option<usize>,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_tuple(
            self,
            _: usize,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_map(
            self,
            _: Option<usize>,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Impossible<ComplexVec, CaptureError>, CaptureError> {
            Err(CaptureError("expected newtype struct".into()))
        }
    }

    #[test]
    fn each_sentinel_identifies_its_own_component_class() {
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
    fn the_array_helpers_read_their_slice_without_undefined_behavior() {
        let pairs = [ComplexI16::new(1, -2), ComplexI16::new(3, -4)];
        assert_eq!(
            i16_array(&pairs, ArraySentinelCapture).unwrap(),
            ComplexVec::I16(vec![(1, -2), (3, -4)]),
        );

        let none: &[ComplexI16] = &[];
        assert_eq!(
            i16_array(none, ArraySentinelCapture).unwrap(),
            ComplexVec::I16(Vec::new()),
        );

        let wide = [Complex64::new(1.5, -2.5)];
        assert_eq!(
            f64_array(&wide, ArraySentinelCapture).unwrap(),
            ComplexVec::F64(vec![(1.5, -2.5)]),
        );
    }

    #[cfg(feature = "num-complex")]
    macro_rules! num_complex_arrays {
        ($($test:ident => $component:ty, $helper:ident, $variant:ident,
            [$first:expr, $second:expr]),* $(,)?) => {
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
                    assert_eq!(
                        super::$helper(&values, ArraySentinelCapture).unwrap(),
                        ComplexVec::$variant(expected.to_vec()),
                    );
                }
            )*
        };
    }

    #[cfg(feature = "num-complex")]
    num_complex_arrays! {
        num_complex_f64_arrays_preserve_components =>
            f64, f64_array, F64, [(1.5, -2.5), (-3.25, 4.75)],
        num_complex_f32_arrays_preserve_components =>
            f32, f32_array, F32, [(1.5, -2.5), (-3.25, 4.75)],
        num_complex_i64_arrays_preserve_components =>
            i64, i64_array, I64, [(i64::MIN, i64::MAX), (17, -31)],
        num_complex_i32_arrays_preserve_components =>
            i32, i32_array, I32, [(i32::MIN, i32::MAX), (17, -31)],
        num_complex_i16_arrays_preserve_components =>
            i16, i16_array, I16, [(i16::MIN, i16::MAX), (17, -31)],
        num_complex_i8_arrays_preserve_components =>
            i8, i8_array, I8, [(i8::MIN, i8::MAX), (17, -31)],
        num_complex_u64_arrays_preserve_components =>
            u64, u64_array, U64, [(u64::MAX, 0), (17, 31)],
        num_complex_u32_arrays_preserve_components =>
            u32, u32_array, U32, [(u32::MAX, 0), (17, 31)],
        num_complex_u16_arrays_preserve_components =>
            u16, u16_array, U16, [(u16::MAX, 0), (17, 31)],
        num_complex_u8_arrays_preserve_components =>
            u8, u8_array, U8, [(u8::MAX, 0), (17, 31)],
    }
}
