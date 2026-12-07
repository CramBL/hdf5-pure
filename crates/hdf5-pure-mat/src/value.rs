//! Internal MATLAB value tree shared by the serde serializer and deserializer.

use crate::class::MatClass;
use crate::error::MatError;
use crate::transpose;

/// A scalar numeric or logical value.
#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ScalarNum {
    Bool(bool),
    F64(f64),
    F32(f32),
    I64(i64),
    I32(i32),
    I16(i16),
    I8(i8),
    U64(u64),
    U32(u32),
    U16(u16),
    U8(u8),
}

#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
impl ScalarNum {
    pub(crate) fn tag(&self) -> ScalarTag {
        match self {
            ScalarNum::Bool(_) => ScalarTag::Bool,
            ScalarNum::F64(_) => ScalarTag::F64,
            ScalarNum::F32(_) => ScalarTag::F32,
            ScalarNum::I64(_) => ScalarTag::I64,
            ScalarNum::I32(_) => ScalarTag::I32,
            ScalarNum::I16(_) => ScalarTag::I16,
            ScalarNum::I8(_) => ScalarTag::I8,
            ScalarNum::U64(_) => ScalarTag::U64,
            ScalarNum::U32(_) => ScalarTag::U32,
            ScalarNum::U16(_) => ScalarTag::U16,
            ScalarNum::U8(_) => ScalarTag::U8,
        }
    }
}

/// Element class tag for [`ScalarNum`] and [`NumVec`].
#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarTag {
    Bool,
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
}

#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
impl ScalarTag {
    pub(crate) fn class(self) -> MatClass {
        match self {
            ScalarTag::Bool => MatClass::Logical,
            ScalarTag::F64 => MatClass::Double,
            ScalarTag::F32 => MatClass::Single,
            ScalarTag::I64 => MatClass::Int64,
            ScalarTag::I32 => MatClass::Int32,
            ScalarTag::I16 => MatClass::Int16,
            ScalarTag::I8 => MatClass::Int8,
            ScalarTag::U64 => MatClass::UInt64,
            ScalarTag::U32 => MatClass::UInt32,
            ScalarTag::U16 => MatClass::UInt16,
            ScalarTag::U8 => MatClass::UInt8,
        }
    }
}

/// A homogeneous vector of numeric or logical scalars.
#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NumVec {
    Bool(Vec<bool>),
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I16(Vec<i16>),
    I8(Vec<i8>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
}

#[expect(
    dead_code,
    reason = "crate-internal value model shared by the MAT serializer and deserializer"
)]
impl NumVec {
    pub(crate) fn len(&self) -> usize {
        match self {
            NumVec::Bool(v) => v.len(),
            NumVec::F64(v) => v.len(),
            NumVec::F32(v) => v.len(),
            NumVec::I64(v) => v.len(),
            NumVec::I32(v) => v.len(),
            NumVec::I16(v) => v.len(),
            NumVec::I8(v) => v.len(),
            NumVec::U64(v) => v.len(),
            NumVec::U32(v) => v.len(),
            NumVec::U16(v) => v.len(),
            NumVec::U8(v) => v.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn get(&self, index: usize) -> Option<ScalarNum> {
        match self {
            NumVec::Bool(v) => v.get(index).copied().map(ScalarNum::Bool),
            NumVec::F64(v) => v.get(index).copied().map(ScalarNum::F64),
            NumVec::F32(v) => v.get(index).copied().map(ScalarNum::F32),
            NumVec::I64(v) => v.get(index).copied().map(ScalarNum::I64),
            NumVec::I32(v) => v.get(index).copied().map(ScalarNum::I32),
            NumVec::I16(v) => v.get(index).copied().map(ScalarNum::I16),
            NumVec::I8(v) => v.get(index).copied().map(ScalarNum::I8),
            NumVec::U64(v) => v.get(index).copied().map(ScalarNum::U64),
            NumVec::U32(v) => v.get(index).copied().map(ScalarNum::U32),
            NumVec::U16(v) => v.get(index).copied().map(ScalarNum::U16),
            NumVec::U8(v) => v.get(index).copied().map(ScalarNum::U8),
        }
    }

    pub(crate) fn into_scalars(self) -> Box<dyn Iterator<Item = ScalarNum>> {
        macro_rules! stream {
            ($v:expr, $ctor:path) => {
                Box::new($v.into_iter().map($ctor))
            };
        }
        match self {
            NumVec::Bool(v) => stream!(v, ScalarNum::Bool),
            NumVec::F64(v) => stream!(v, ScalarNum::F64),
            NumVec::F32(v) => stream!(v, ScalarNum::F32),
            NumVec::I64(v) => stream!(v, ScalarNum::I64),
            NumVec::I32(v) => stream!(v, ScalarNum::I32),
            NumVec::I16(v) => stream!(v, ScalarNum::I16),
            NumVec::I8(v) => stream!(v, ScalarNum::I8),
            NumVec::U64(v) => stream!(v, ScalarNum::U64),
            NumVec::U32(v) => stream!(v, ScalarNum::U32),
            NumVec::U16(v) => stream!(v, ScalarNum::U16),
            NumVec::U8(v) => stream!(v, ScalarNum::U8),
        }
    }

    pub(crate) fn tag(&self) -> ScalarTag {
        match self {
            NumVec::Bool(_) => ScalarTag::Bool,
            NumVec::F64(_) => ScalarTag::F64,
            NumVec::F32(_) => ScalarTag::F32,
            NumVec::I64(_) => ScalarTag::I64,
            NumVec::I32(_) => ScalarTag::I32,
            NumVec::I16(_) => ScalarTag::I16,
            NumVec::I8(_) => ScalarTag::I8,
            NumVec::U64(_) => ScalarTag::U64,
            NumVec::U32(_) => ScalarTag::U32,
            NumVec::U16(_) => ScalarTag::U16,
            NumVec::U8(_) => ScalarTag::U8,
        }
    }

    pub(crate) fn empty_with_tag(tag: ScalarTag) -> Self {
        match tag {
            ScalarTag::Bool => NumVec::Bool(Vec::new()),
            ScalarTag::F64 => NumVec::F64(Vec::new()),
            ScalarTag::F32 => NumVec::F32(Vec::new()),
            ScalarTag::I64 => NumVec::I64(Vec::new()),
            ScalarTag::I32 => NumVec::I32(Vec::new()),
            ScalarTag::I16 => NumVec::I16(Vec::new()),
            ScalarTag::I8 => NumVec::I8(Vec::new()),
            ScalarTag::U64 => NumVec::U64(Vec::new()),
            ScalarTag::U32 => NumVec::U32(Vec::new()),
            ScalarTag::U16 => NumVec::U16(Vec::new()),
            ScalarTag::U8 => NumVec::U8(Vec::new()),
        }
    }

    pub(crate) fn with_capacity_for_tag(tag: ScalarTag, cap: usize) -> Self {
        match tag {
            ScalarTag::Bool => NumVec::Bool(Vec::with_capacity(cap)),
            ScalarTag::F64 => NumVec::F64(Vec::with_capacity(cap)),
            ScalarTag::F32 => NumVec::F32(Vec::with_capacity(cap)),
            ScalarTag::I64 => NumVec::I64(Vec::with_capacity(cap)),
            ScalarTag::I32 => NumVec::I32(Vec::with_capacity(cap)),
            ScalarTag::I16 => NumVec::I16(Vec::with_capacity(cap)),
            ScalarTag::I8 => NumVec::I8(Vec::with_capacity(cap)),
            ScalarTag::U64 => NumVec::U64(Vec::with_capacity(cap)),
            ScalarTag::U32 => NumVec::U32(Vec::with_capacity(cap)),
            ScalarTag::U16 => NumVec::U16(Vec::with_capacity(cap)),
            ScalarTag::U8 => NumVec::U8(Vec::with_capacity(cap)),
        }
    }

    pub(crate) fn push(&mut self, v: ScalarNum) -> Result<(), MatError> {
        match (self, v) {
            (NumVec::Bool(vec), ScalarNum::Bool(x)) => vec.push(x),
            (NumVec::F64(vec), ScalarNum::F64(x)) => vec.push(x),
            (NumVec::F32(vec), ScalarNum::F32(x)) => vec.push(x),
            (NumVec::I64(vec), ScalarNum::I64(x)) => vec.push(x),
            (NumVec::I32(vec), ScalarNum::I32(x)) => vec.push(x),
            (NumVec::I16(vec), ScalarNum::I16(x)) => vec.push(x),
            (NumVec::I8(vec), ScalarNum::I8(x)) => vec.push(x),
            (NumVec::U64(vec), ScalarNum::U64(x)) => vec.push(x),
            (NumVec::U32(vec), ScalarNum::U32(x)) => vec.push(x),
            (NumVec::U16(vec), ScalarNum::U16(x)) => vec.push(x),
            (NumVec::U8(vec), ScalarNum::U8(x)) => vec.push(x),
            _ => return Err(MatError::MixedSequenceElementTypes),
        }
        Ok(())
    }

    pub(crate) fn extend(&mut self, other: NumVec) -> Result<(), MatError> {
        match (self, other) {
            (NumVec::Bool(a), NumVec::Bool(b)) => a.extend(b),
            (NumVec::F64(a), NumVec::F64(b)) => a.extend(b),
            (NumVec::F32(a), NumVec::F32(b)) => a.extend(b),
            (NumVec::I64(a), NumVec::I64(b)) => a.extend(b),
            (NumVec::I32(a), NumVec::I32(b)) => a.extend(b),
            (NumVec::I16(a), NumVec::I16(b)) => a.extend(b),
            (NumVec::I8(a), NumVec::I8(b)) => a.extend(b),
            (NumVec::U64(a), NumVec::U64(b)) => a.extend(b),
            (NumVec::U32(a), NumVec::U32(b)) => a.extend(b),
            (NumVec::U16(a), NumVec::U16(b)) => a.extend(b),
            (NumVec::U8(a), NumVec::U8(b)) => a.extend(b),
            _ => return Err(MatError::MixedSequenceElementTypes),
        }
        Ok(())
    }
}

macro_rules! complex_kinds {
    ($($variant:ident => $ty:ty, $class:ident),* $(,)?) => {
        /// Component class tag for [`ComplexNum`] and [`ComplexVec`].
        #[cfg_attr(
            not(test),
            expect(
                dead_code,
                reason = "crate-internal complex tag shared by the MAT serializer and deserializer"
            )
        )]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum ComplexTag {
            $($variant,)*
        }

        impl ComplexTag {
            #[cfg_attr(
                not(test),
                expect(
                    dead_code,
                    reason = "crate-internal complex tag shared by the MAT serializer and deserializer"
                )
            )]
            pub(crate) fn class(self) -> MatClass {
                match self {
                    $(ComplexTag::$variant => MatClass::$class,)*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex tag shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn from_class(class: MatClass) -> Option<Self> {
                match class {
                    $(MatClass::$class => Some(ComplexTag::$variant),)*
                    _ => None,
                }
            }
        }

        /// A complex scalar storing `(real, imag)` components.
        #[expect(
            dead_code,
            reason = "crate-internal complex scalar shared by the MAT serializer and deserializer"
        )]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) enum ComplexNum {
            $($variant($ty, $ty),)*
        }

        #[expect(
            dead_code,
            reason = "crate-internal complex scalar shared by the MAT serializer and deserializer"
        )]
        impl ComplexNum {
            pub(crate) fn tag(&self) -> ComplexTag {
                match self {
                    $(ComplexNum::$variant(..) => ComplexTag::$variant,)*
                }
            }

            pub(crate) fn components(self) -> (ScalarNum, ScalarNum) {
                match self {
                    $(ComplexNum::$variant(re, im) => {
                        (ScalarNum::$variant(re), ScalarNum::$variant(im))
                    })*
                }
            }

            pub(crate) fn from_components(
                tag: ComplexTag,
                re: ScalarNum,
                im: ScalarNum,
            ) -> Option<Self> {
                match (tag, re, im) {
                    $((ComplexTag::$variant, ScalarNum::$variant(re), ScalarNum::$variant(im)) => {
                        Some(ComplexNum::$variant(re, im))
                    })*
                    _ => None,
                }
            }

            pub(crate) fn from_real(tag: ComplexTag, re: ScalarNum) -> Option<Self> {
                match (tag, re) {
                    $((ComplexTag::$variant, ScalarNum::$variant(re)) => {
                        Some(ComplexNum::$variant(re, <$ty>::default()))
                    })*
                    _ => None,
                }
            }
        }

        /// A homogeneous vector of `(real, imag)` complex pairs.
        #[cfg_attr(
            not(test),
            expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )
        )]
        #[derive(Debug, Clone, PartialEq)]
        pub(crate) enum ComplexVec {
            $($variant(Vec<($ty, $ty)>),)*
        }

        impl ComplexVec {
            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn len(&self) -> usize {
                match self {
                    $(ComplexVec::$variant(v) => v.len(),)*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn tag(&self) -> ComplexTag {
                match self {
                    $(ComplexVec::$variant(_) => ComplexTag::$variant,)*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn empty_with_tag(tag: ComplexTag) -> Self {
                match tag {
                    $(ComplexTag::$variant => ComplexVec::$variant(Vec::new()),)*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn with_capacity_for_tag(tag: ComplexTag, cap: usize) -> Self {
                match tag {
                    $(ComplexTag::$variant => ComplexVec::$variant(Vec::with_capacity(cap)),)*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn from_single(n: ComplexNum) -> Self {
                match n {
                    $(ComplexNum::$variant(re, im) => ComplexVec::$variant(vec![(re, im)]),)*
                }
            }

            /// Decodes interleaved native-endian `(real, imag)` pairs from `bytes`.
            ///
            /// # Errors
            ///
            /// Returns [`MatError::Custom`] if `bytes.len()` is not a multiple of
            /// one pair's byte width for `tag`.
            #[cfg_attr(
                not(test),
                expect(
                    dead_code,
                    reason = "crate-internal complex array shared by the MAT serializer and deserializer"
                )
            )]
            pub(crate) fn from_native_bytes(
                tag: ComplexTag,
                bytes: &[u8],
            ) -> Result<Self, MatError> {
                match tag {
                    $(ComplexTag::$variant => {
                        const W: usize = core::mem::size_of::<$ty>();
                        if bytes.len() % (2 * W) != 0 {
                            return Err(MatError::Custom(format!(
                                "complex {} array payload of {} bytes is not a whole \
                                 number of {}-byte pairs",
                                ComplexTag::$variant.class().as_str(),
                                bytes.len(),
                                2 * W,
                            )));
                        }
                        let v: Vec<($ty, $ty)> = bytes
                            .chunks_exact(2 * W)
                            .map(|pair| {
                                let (re, im) = pair.split_at(W);
                                (
                                    <$ty>::from_ne_bytes(re.try_into().expect("half of a pair")),
                                    <$ty>::from_ne_bytes(im.try_into().expect("half of a pair")),
                                )
                            })
                            .collect();
                        Ok(ComplexVec::$variant(v))
                    })*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn into_pairs(self) -> Box<dyn Iterator<Item = ComplexNum>> {
                match self {
                    $(ComplexVec::$variant(v) => {
                        Box::new(v.into_iter().map(|(re, im)| ComplexNum::$variant(re, im)))
                    })*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn get(&self, index: usize) -> Option<ComplexNum> {
                match self {
                    $(ComplexVec::$variant(v) => {
                        v.get(index).map(|&(re, im)| ComplexNum::$variant(re, im))
                    })*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn push(&mut self, n: ComplexNum) -> Result<(), MatError> {
                match (self, n) {
                    $((ComplexVec::$variant(v), ComplexNum::$variant(re, im)) => v.push((re, im)),)*
                    _ => return Err(MatError::MixedSequenceElementTypes),
                }
                Ok(())
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn extend(&mut self, other: ComplexVec) -> Result<(), MatError> {
                match (self, other) {
                    $((ComplexVec::$variant(a), ComplexVec::$variant(b)) => a.extend(b),)*
                    _ => return Err(MatError::MixedSequenceElementTypes),
                }
                Ok(())
            }

            /// Removes and returns the first `n` pairs, keeping the remaining tail in `self`.
            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn split_off_front(&mut self, n: usize) -> ComplexVec {
                match self {
                    $(ComplexVec::$variant(v) => {
                        let tail = v.split_off(n);
                        ComplexVec::$variant(core::mem::replace(v, tail))
                    })*
                }
            }

            #[expect(
                dead_code,
                reason = "crate-internal complex array shared by the MAT serializer and deserializer"
            )]
            pub(crate) fn transposed(self, rows: usize, cols: usize) -> Self {
                match self {
                    $(ComplexVec::$variant(v) => {
                        ComplexVec::$variant(transpose::transpose_pairs(rows, cols, &v))
                    })*
                }
            }
        }
    };
}

complex_kinds! {
    F64 => f64, Double,
    F32 => f32, Single,
    I64 => i64, Int64,
    I32 => i32, Int32,
    I16 => i16, Int16,
    I8 => i8, Int8,
    U64 => u64, UInt64,
    U32 => u32, UInt32,
    U16 => u16, UInt16,
    U8 => u8, UInt8,
}

/// Decoded MATLAB value tree used between HDF5 variable readers and serde.
#[expect(
    dead_code,
    reason = "crate-internal value tree shared by the MAT reader and deserializer"
)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MatValue {
    Scalar(ScalarNum),
    Vec1D(NumVec),
    Matrix {
        rows: usize,
        cols: usize,
        vec: NumVec,
    },
    String(String),
    ComplexScalar(ComplexNum),
    ComplexVec1D(ComplexVec),
    ComplexMatrix {
        rows: usize,
        cols: usize,
        pairs: ComplexVec,
    },
    Struct(Vec<(String, MatValue)>),
    Cell(Vec<MatValue>),
    EmptyStructArray,
    StructArray {
        rows: usize,
        cols: usize,
        elements: Vec<Vec<(String, MatValue)>>,
    },
    Opaque {
        class_name: String,
        fields: Vec<(String, MatValue)>,
    },
}

#[expect(
    dead_code,
    reason = "crate-internal value tree shared by the MAT reader and deserializer"
)]
impl MatValue {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            MatValue::Scalar(_) => "scalar",
            MatValue::Vec1D(_) => "1-D vector",
            MatValue::Matrix { .. } => "2-D matrix",
            MatValue::String(_) => "string",
            MatValue::ComplexScalar(_) => "complex scalar",
            MatValue::ComplexVec1D(_) => "complex vector",
            MatValue::ComplexMatrix { .. } => "complex matrix",
            MatValue::Struct(_) => "struct",
            MatValue::Cell(_) => "cell array",
            MatValue::EmptyStructArray => "empty struct array",
            MatValue::StructArray { .. } => "struct array",
            MatValue::Opaque { .. } => "opaque object",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_bytes_decode_at_the_host_order() {
        let pair = [1i16.to_ne_bytes(), (-2i16).to_ne_bytes()].concat();
        assert_eq!(
            ComplexVec::from_native_bytes(ComplexTag::I16, &pair).unwrap(),
            ComplexVec::I16(vec![(1, -2)]),
        );
    }

    #[test]
    fn a_partial_pair_is_rejected_rather_than_truncated() {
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
    fn an_empty_payload_keeps_its_class() {
        assert_eq!(
            ComplexVec::from_native_bytes(ComplexTag::U8, &[]).unwrap(),
            ComplexVec::U8(Vec::new()),
        );
    }
}
