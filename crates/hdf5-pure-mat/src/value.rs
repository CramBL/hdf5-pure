//! Typed scalar, numeric vector, and complex vector intermediates shared by MAT serialization.

use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::mem;

use crate::class::MatClass;
use crate::error::MatError;
use crate::transpose;

/// Typed numeric or logical scalar value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ScalarNum {
    Bool(bool),
    F32(f32),
    F64(f64),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
}

impl ScalarNum {
    pub(crate) fn tag(&self) -> ScalarTag {
        match self {
            Self::Bool(_) => ScalarTag::Bool,
            Self::F32(_) => ScalarTag::F32,
            Self::F64(_) => ScalarTag::F64,
            Self::I8(_) => ScalarTag::I8,
            Self::I16(_) => ScalarTag::I16,
            Self::I32(_) => ScalarTag::I32,
            Self::I64(_) => ScalarTag::I64,
            Self::U8(_) => ScalarTag::U8,
            Self::U16(_) => ScalarTag::U16,
            Self::U32(_) => ScalarTag::U32,
            Self::U64(_) => ScalarTag::U64,
        }
    }
}

/// Element class tag for [`ScalarNum`] and [`NumVec`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ScalarTag {
    Bool,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl ScalarTag {
    pub(crate) fn class(self) -> MatClass {
        match self {
            Self::Bool => MatClass::Logical,
            Self::F32 => MatClass::Single,
            Self::F64 => MatClass::Double,
            Self::I8 => MatClass::Int8,
            Self::I16 => MatClass::Int16,
            Self::I32 => MatClass::Int32,
            Self::I64 => MatClass::Int64,
            Self::U8 => MatClass::UInt8,
            Self::U16 => MatClass::UInt16,
            Self::U32 => MatClass::UInt32,
            Self::U64 => MatClass::UInt64,
        }
    }
}

/// Homogeneous vector of numeric or logical scalars.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum NumVec {
    Bool(Vec<bool>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl NumVec {
    pub(crate) fn with_capacity_for_tag(tag: ScalarTag, capacity: usize) -> Self {
        match tag {
            ScalarTag::Bool => Self::Bool(Vec::with_capacity(capacity)),
            ScalarTag::F32 => Self::F32(Vec::with_capacity(capacity)),
            ScalarTag::F64 => Self::F64(Vec::with_capacity(capacity)),
            ScalarTag::I8 => Self::I8(Vec::with_capacity(capacity)),
            ScalarTag::I16 => Self::I16(Vec::with_capacity(capacity)),
            ScalarTag::I32 => Self::I32(Vec::with_capacity(capacity)),
            ScalarTag::I64 => Self::I64(Vec::with_capacity(capacity)),
            ScalarTag::U8 => Self::U8(Vec::with_capacity(capacity)),
            ScalarTag::U16 => Self::U16(Vec::with_capacity(capacity)),
            ScalarTag::U32 => Self::U32(Vec::with_capacity(capacity)),
            ScalarTag::U64 => Self::U64(Vec::with_capacity(capacity)),
        }
    }

    pub(crate) fn push(&mut self, value: ScalarNum) -> Result<(), MatError> {
        match (self, value) {
            (Self::Bool(vec), ScalarNum::Bool(x)) => vec.push(x),
            (Self::F32(vec), ScalarNum::F32(x)) => vec.push(x),
            (Self::F64(vec), ScalarNum::F64(x)) => vec.push(x),
            (Self::I8(vec), ScalarNum::I8(x)) => vec.push(x),
            (Self::I16(vec), ScalarNum::I16(x)) => vec.push(x),
            (Self::I32(vec), ScalarNum::I32(x)) => vec.push(x),
            (Self::I64(vec), ScalarNum::I64(x)) => vec.push(x),
            (Self::U8(vec), ScalarNum::U8(x)) => vec.push(x),
            (Self::U16(vec), ScalarNum::U16(x)) => vec.push(x),
            (Self::U32(vec), ScalarNum::U32(x)) => vec.push(x),
            (Self::U64(vec), ScalarNum::U64(x)) => vec.push(x),
            _ => return Err(MatError::MixedSequenceElementTypes),
        }
        Ok(())
    }

    pub(crate) fn extend(&mut self, other: Self) -> Result<(), MatError> {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a.extend(b),
            (Self::F32(a), Self::F32(b)) => a.extend(b),
            (Self::F64(a), Self::F64(b)) => a.extend(b),
            (Self::I8(a), Self::I8(b)) => a.extend(b),
            (Self::I16(a), Self::I16(b)) => a.extend(b),
            (Self::I32(a), Self::I32(b)) => a.extend(b),
            (Self::I64(a), Self::I64(b)) => a.extend(b),
            (Self::U8(a), Self::U8(b)) => a.extend(b),
            (Self::U16(a), Self::U16(b)) => a.extend(b),
            (Self::U32(a), Self::U32(b)) => a.extend(b),
            (Self::U64(a), Self::U64(b)) => a.extend(b),
            _ => return Err(MatError::MixedSequenceElementTypes),
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn tag(&self) -> ScalarTag {
        match self {
            Self::Bool(_) => ScalarTag::Bool,
            Self::F32(_) => ScalarTag::F32,
            Self::F64(_) => ScalarTag::F64,
            Self::I8(_) => ScalarTag::I8,
            Self::I16(_) => ScalarTag::I16,
            Self::I32(_) => ScalarTag::I32,
            Self::I64(_) => ScalarTag::I64,
            Self::U8(_) => ScalarTag::U8,
            Self::U16(_) => ScalarTag::U16,
            Self::U32(_) => ScalarTag::U32,
            Self::U64(_) => ScalarTag::U64,
        }
    }

    pub(crate) fn into_scalars(self) -> Box<dyn Iterator<Item = ScalarNum>> {
        macro_rules! stream {
            ($v:expr, $ctor:path) => {
                Box::new($v.into_iter().map($ctor))
            };
        }
        match self {
            Self::Bool(v) => stream!(v, ScalarNum::Bool),
            Self::F32(v) => stream!(v, ScalarNum::F32),
            Self::F64(v) => stream!(v, ScalarNum::F64),
            Self::I8(v) => stream!(v, ScalarNum::I8),
            Self::I16(v) => stream!(v, ScalarNum::I16),
            Self::I32(v) => stream!(v, ScalarNum::I32),
            Self::I64(v) => stream!(v, ScalarNum::I64),
            Self::U8(v) => stream!(v, ScalarNum::U8),
            Self::U16(v) => stream!(v, ScalarNum::U16),
            Self::U32(v) => stream!(v, ScalarNum::U32),
            Self::U64(v) => stream!(v, ScalarNum::U64),
        }
    }
}

macro_rules! complex_kinds {
    ($($variant:ident => $ty:ty, $class:ident),* $(,)?) => {
        /// Component class tag for [`ComplexNum`] and [`ComplexVec`].
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub(crate) enum ComplexTag {
            $($variant,)*
        }

        impl ComplexTag {
            pub(crate) fn class(self) -> MatClass {
                match self {
                    $(Self::$variant => MatClass::$class,)*
                }
            }
        }

        /// Typed complex `(real, imag)` scalar value.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub(crate) enum ComplexNum {
            $($variant($ty, $ty),)*
        }

        impl ComplexNum {
            pub(crate) fn from_components(
                tag: ComplexTag,
                re: ScalarNum,
                im: ScalarNum,
            ) -> Option<Self> {
                match (tag, re, im) {
                    $((ComplexTag::$variant, ScalarNum::$variant(re), ScalarNum::$variant(im)) => {
                        Some(Self::$variant(re, im))
                    })*
                    _ => None,
                }
            }

            pub(crate) fn tag(&self) -> ComplexTag {
                match self {
                    $(Self::$variant(..) => ComplexTag::$variant,)*
                }
            }
        }

        /// Homogeneous vector of complex `(real, imag)` pairs.
        #[derive(Clone, Debug, PartialEq)]
        pub(crate) enum ComplexVec {
            $($variant(Vec<($ty, $ty)>),)*
        }

        impl ComplexVec {
            pub(crate) fn empty_with_tag(tag: ComplexTag) -> Self {
                match tag {
                    $(ComplexTag::$variant => Self::$variant(Vec::new()),)*
                }
            }

            pub(crate) fn with_capacity_for_tag(tag: ComplexTag, capacity: usize) -> Self {
                match tag {
                    $(ComplexTag::$variant => Self::$variant(Vec::with_capacity(capacity)),)*
                }
            }

            pub(crate) fn from_single(value: ComplexNum) -> Self {
                match value {
                    $(ComplexNum::$variant(re, im) => Self::$variant(vec![(re, im)]),)*
                }
            }

            /// Decodes contiguous native-endian `(real, imag)` pairs for `tag`.
            ///
            /// # Errors
            ///
            /// Returns [`MatError::Custom`] if `bytes.len()` is not a multiple of one pair's byte
            /// width.
            pub(crate) fn from_native_bytes(
                tag: ComplexTag,
                bytes: &[u8],
            ) -> Result<Self, MatError> {
                match tag {
                    $(ComplexTag::$variant => {
                        const WIDTH: usize = mem::size_of::<$ty>();
                        if !bytes.len().is_multiple_of(2 * WIDTH) {
                            return Err(MatError::Custom(format!(
                                "complex {} array payload of {} bytes is not a whole \
                                 number of {}-byte pairs",
                                ComplexTag::$variant.class().as_str(),
                                bytes.len(),
                                2 * WIDTH,
                            )));
                        }
                        let pairs: Vec<($ty, $ty)> = bytes
                            .chunks_exact(2 * WIDTH)
                            .map(|pair| {
                                let (re, im) = pair.split_at(WIDTH);
                                let mut re_bytes = [0u8; WIDTH];
                                let mut im_bytes = [0u8; WIDTH];
                                re_bytes.copy_from_slice(re);
                                im_bytes.copy_from_slice(im);
                                (<$ty>::from_ne_bytes(re_bytes), <$ty>::from_ne_bytes(im_bytes))
                            })
                            .collect();
                        Ok(Self::$variant(pairs))
                    })*
                }
            }

            pub(crate) fn push(&mut self, value: ComplexNum) -> Result<(), MatError> {
                match (self, value) {
                    $((Self::$variant(v), ComplexNum::$variant(re, im)) => v.push((re, im)),)*
                    _ => return Err(MatError::MixedSequenceElementTypes),
                }
                Ok(())
            }

            pub(crate) fn extend(&mut self, other: Self) -> Result<(), MatError> {
                match (self, other) {
                    $((Self::$variant(a), Self::$variant(b)) => a.extend(b),)*
                    _ => return Err(MatError::MixedSequenceElementTypes),
                }
                Ok(())
            }

            pub(crate) fn len(&self) -> usize {
                match self {
                    $(Self::$variant(v) => v.len(),)*
                }
            }

            pub(crate) fn tag(&self) -> ComplexTag {
                match self {
                    $(Self::$variant(_) => ComplexTag::$variant,)*
                }
            }

            pub(crate) fn into_pairs(self) -> Box<dyn Iterator<Item = ComplexNum>> {
                match self {
                    $(Self::$variant(v) => {
                        Box::new(v.into_iter().map(|(re, im)| ComplexNum::$variant(re, im)))
                    })*
                }
            }

            pub(crate) fn transposed(self, rows: usize, cols: usize) -> Self {
                match self {
                    $(Self::$variant(v) => {
                        Self::$variant(transpose::transpose_pairs(rows, cols, &v))
                    })*
                }
            }
        }
    };
}

complex_kinds! {
    F32 => f32, Single,
    F64 => f64, Double,
    I8 => i8, Int8,
    I16 => i16, Int16,
    I32 => i32, Int32,
    I64 => i64, Int64,
    U8 => u8, UInt8,
    U16 => u16, UInt16,
    U32 => u32, UInt32,
    U64 => u64, UInt64,
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn from_native_bytes_decodes_host_byte_order() {
        let pair = [1i16.to_ne_bytes(), (-2i16).to_ne_bytes()].concat();
        assert_eq!(
            ComplexVec::from_native_bytes(ComplexTag::I16, &pair).unwrap(),
            ComplexVec::I16(vec![(1, -2)]),
        );
    }

    #[test]
    fn from_native_bytes_rejects_partial_complex_pair() {
        let err = ComplexVec::from_native_bytes(ComplexTag::I16, &[0, 1, 2, 3, 4]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "complex int16 array payload of 5 bytes is not a whole number of 4-byte pairs"
        );
    }

    #[test]
    fn from_native_bytes_preserves_tag_for_empty_payload() {
        assert_eq!(
            ComplexVec::from_native_bytes(ComplexTag::U8, &[]).unwrap(),
            ComplexVec::U8(Vec::new()),
        );
    }
}
