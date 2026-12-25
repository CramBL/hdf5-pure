//! Typed value intermediates shared by MAT v7.3 `serde` serialization and deserialization.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::mem;

use crate::class::MatClass;
use crate::error::MatError;
use crate::transpose;

/// Typed numeric or logical scalar value.
#[derive(Clone, Copy, Debug, PartialEq)]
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

    /// Returns the number as a `T` if `T` holds its exact value, and `None` otherwise.
    pub(crate) fn to_integer<T: Integer>(self) -> Option<T> {
        match self {
            Self::Bool(x) => Some(T::from(x)),
            Self::F32(x) => T::from_whole_f64(f64::from(x)),
            // MATLAB stores numbers as `double` by default: https://www.mathworks.com/help/releases/R2025a/matlab/matlab_prog/integers.html
            Self::F64(x) => T::from_whole_f64(x),
            Self::I8(x) => T::try_from(x).ok(),
            Self::I16(x) => T::try_from(x).ok(),
            Self::I32(x) => T::try_from(x).ok(),
            Self::I64(x) => T::try_from(x).ok(),
            Self::U8(x) => T::try_from(x).ok(),
            Self::U16(x) => T::try_from(x).ok(),
            Self::U32(x) => T::try_from(x).ok(),
            Self::U64(x) => T::try_from(x).ok(),
        }
    }

    /// Returns the number in the numeric type of `class` if that type holds its exact value.
    fn to_class(self, class: MatClass) -> Option<Self> {
        match class {
            MatClass::Double => self.to_exact_f64().map(Self::F64),
            MatClass::Single => self.to_exact_f32().map(Self::F32),
            MatClass::Int8 => self.to_integer().map(Self::I8),
            MatClass::Int16 => self.to_integer().map(Self::I16),
            MatClass::Int32 => self.to_integer().map(Self::I32),
            MatClass::Int64 => self.to_integer().map(Self::I64),
            MatClass::UInt8 => self.to_integer().map(Self::U8),
            MatClass::UInt16 => self.to_integer().map(Self::U16),
            MatClass::UInt32 => self.to_integer().map(Self::U32),
            MatClass::UInt64 => self.to_integer().map(Self::U64),
            MatClass::Cell | MatClass::Char | MatClass::Logical | MatClass::Struct => None,
        }
    }

    fn to_exact_f64(self) -> Option<f64> {
        match self {
            Self::F32(x) => Some(f64::from(x)),
            Self::F64(x) => Some(x),
            Self::Bool(_)
            | Self::I8(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::U8(_)
            | Self::U16(_)
            | Self::U32(_)
            | Self::U64(_) => {
                let integer = self.to_integer::<i128>()?;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "the round-trip check below rejects any integer that loses precision in f64"
                )]
                let nearest = integer as f64;
                (i128::from_whole_f64(nearest) == Some(integer)).then_some(nearest)
            }
        }
    }

    fn to_exact_f32(self) -> Option<f32> {
        let x = self.to_exact_f64()?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the comparison below excludes every number that the cast changes"
        )]
        let nearest = x as f32;
        (f64::from(nearest) == x || x.is_nan()).then_some(nearest)
    }
}

impl fmt::Display for ScalarNum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(x) => write!(f, "{x}"),
            Self::F32(x) => write!(f, "{x:?}"),
            Self::F64(x) => write!(f, "{x:?}"),
            Self::I8(x) => write!(f, "{x}"),
            Self::I16(x) => write!(f, "{x}"),
            Self::I32(x) => write!(f, "{x}"),
            Self::I64(x) => write!(f, "{x}"),
            Self::U8(x) => write!(f, "{x}"),
            Self::U16(x) => write!(f, "{x}"),
            Self::U32(x) => write!(f, "{x}"),
            Self::U64(x) => write!(f, "{x}"),
        }
    }
}

pub(crate) trait Integer:
    From<bool>
    + TryFrom<i8>
    + TryFrom<i16>
    + TryFrom<i32>
    + TryFrom<i64>
    + TryFrom<u8>
    + TryFrom<u16>
    + TryFrom<u32>
    + TryFrom<u64>
{
    fn from_whole_f64(x: f64) -> Option<Self>;
}

macro_rules! impl_integer {
    ($($ty:ty),+ $(,)?) => {
        #[expect(
            clippy::cast_lossless,
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            reason = "`x < above_max` excludes values cut to `MAX`, and `integer as f64 == x` rejects any value that the cast changes"
        )]
        const _: () = {
            $(
                impl Integer for $ty {
                    fn from_whole_f64(x: f64) -> Option<Self> {
                        let above_max = Self::MAX as f64 + 1.0;
                        let integer = x as Self;
                        (x < above_max && integer as f64 == x).then_some(integer)
                    }
                }
            )+
        };
    };
}

impl_integer!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128, usize);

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
    pub(crate) fn empty_with_tag(tag: ScalarTag) -> Self {
        match tag {
            ScalarTag::Bool => Self::Bool(Vec::new()),
            ScalarTag::F32 => Self::F32(Vec::new()),
            ScalarTag::F64 => Self::F64(Vec::new()),
            ScalarTag::I8 => Self::I8(Vec::new()),
            ScalarTag::I16 => Self::I16(Vec::new()),
            ScalarTag::I32 => Self::I32(Vec::new()),
            ScalarTag::I64 => Self::I64(Vec::new()),
            ScalarTag::U8 => Self::U8(Vec::new()),
            ScalarTag::U16 => Self::U16(Vec::new()),
            ScalarTag::U32 => Self::U32(Vec::new()),
            ScalarTag::U64 => Self::U64(Vec::new()),
        }
    }

    pub(crate) fn from_single(value: ScalarNum) -> Self {
        match value {
            ScalarNum::Bool(b) => Self::Bool(vec![b]),
            ScalarNum::F32(x) => Self::F32(vec![x]),
            ScalarNum::F64(x) => Self::F64(vec![x]),
            ScalarNum::I8(x) => Self::I8(vec![x]),
            ScalarNum::I16(x) => Self::I16(vec![x]),
            ScalarNum::I32(x) => Self::I32(vec![x]),
            ScalarNum::I64(x) => Self::I64(vec![x]),
            ScalarNum::U8(x) => Self::U8(vec![x]),
            ScalarNum::U16(x) => Self::U16(vec![x]),
            ScalarNum::U32(x) => Self::U32(vec![x]),
            ScalarNum::U64(x) => Self::U64(vec![x]),
        }
    }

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

    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<ScalarNum> {
        match self {
            Self::Bool(v) => v.get(index).copied().map(ScalarNum::Bool),
            Self::F32(v) => v.get(index).copied().map(ScalarNum::F32),
            Self::F64(v) => v.get(index).copied().map(ScalarNum::F64),
            Self::I8(v) => v.get(index).copied().map(ScalarNum::I8),
            Self::I16(v) => v.get(index).copied().map(ScalarNum::I16),
            Self::I32(v) => v.get(index).copied().map(ScalarNum::I32),
            Self::I64(v) => v.get(index).copied().map(ScalarNum::I64),
            Self::U8(v) => v.get(index).copied().map(ScalarNum::U8),
            Self::U16(v) => v.get(index).copied().map(ScalarNum::U16),
            Self::U32(v) => v.get(index).copied().map(ScalarNum::U32),
            Self::U64(v) => v.get(index).copied().map(ScalarNum::U64),
        }
    }

    /// Returns `None` for an empty vector, or if `class` cannot hold one of the elements.
    pub(crate) fn to_class(&self, class: MatClass) -> Option<Self> {
        let first = self.get(0)?.to_class(class)?;
        let mut converted = Self::with_capacity_for_tag(first.tag(), self.len());
        for index in 0..self.len() {
            converted.push(self.get(index)?.to_class(class)?).ok()?;
        }
        Some(converted)
    }

    pub(crate) fn transposed(self, rows: usize, cols: usize) -> Self {
        match self {
            Self::Bool(v) => Self::Bool(transpose::transpose_scalars(rows, cols, &v)),
            Self::F32(v) => Self::F32(transpose::transpose_scalars(rows, cols, &v)),
            Self::F64(v) => Self::F64(transpose::transpose_scalars(rows, cols, &v)),
            Self::I8(v) => Self::I8(transpose::transpose_scalars(rows, cols, &v)),
            Self::I16(v) => Self::I16(transpose::transpose_scalars(rows, cols, &v)),
            Self::I32(v) => Self::I32(transpose::transpose_scalars(rows, cols, &v)),
            Self::I64(v) => Self::I64(transpose::transpose_scalars(rows, cols, &v)),
            Self::U8(v) => Self::U8(transpose::transpose_scalars(rows, cols, &v)),
            Self::U16(v) => Self::U16(transpose::transpose_scalars(rows, cols, &v)),
            Self::U32(v) => Self::U32(transpose::transpose_scalars(rows, cols, &v)),
            Self::U64(v) => Self::U64(transpose::transpose_scalars(rows, cols, &v)),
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
            pub(crate) fn from_class(class: MatClass) -> Option<Self> {
                match class {
                    $(MatClass::$class => Some(Self::$variant),)*
                    MatClass::Cell | MatClass::Char | MatClass::Logical | MatClass::Struct => None,
                }
            }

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

            pub(crate) fn from_real(tag: ComplexTag, re: ScalarNum) -> Option<Self> {
                match (tag, re) {
                    $((ComplexTag::$variant, ScalarNum::$variant(re)) => {
                        Some(Self::$variant(re, <$ty>::default()))
                    })*
                    _ => None,
                }
            }

            pub(crate) fn components(self) -> (ScalarNum, ScalarNum) {
                match self {
                    $(Self::$variant(re, im) => {
                        (ScalarNum::$variant(re), ScalarNum::$variant(im))
                    })*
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

            /// Decodes `count` contiguous little-endian `(real, imag)` pairs for `tag` from the
            /// front of `bytes`.
            ///
            /// # Errors
            ///
            /// Returns [`MatError::Custom`] if `count` overflows the pair byte length or if
            /// `bytes` has fewer bytes than `count` pairs require.
            pub(crate) fn from_le_bytes(
                tag: ComplexTag,
                count: usize,
                bytes: &[u8],
            ) -> Result<Self, MatError> {
                match tag {
                    $(ComplexTag::$variant => {
                        const WIDTH: usize = mem::size_of::<$ty>();
                        let needed = count.checked_mul(2 * WIDTH).ok_or_else(|| {
                            MatError::Custom(format!(
                                "complex {} element count {count} overflows byte length",
                                ComplexTag::$variant.class().as_str(),
                            ))
                        })?;
                        let Some(slice) = bytes.get(..needed) else {
                            return Err(MatError::Custom(format!(
                                "complex {} raw bytes too short: need {needed}, have {}",
                                ComplexTag::$variant.class().as_str(),
                                bytes.len(),
                            )));
                        };
                        let pairs: Vec<($ty, $ty)> = slice
                            .chunks_exact(2 * WIDTH)
                            .map(|pair| {
                                let (re, im) = pair.split_at(WIDTH);
                                let mut re_bytes = [0u8; WIDTH];
                                let mut im_bytes = [0u8; WIDTH];
                                re_bytes.copy_from_slice(re);
                                im_bytes.copy_from_slice(im);
                                (<$ty>::from_le_bytes(re_bytes), <$ty>::from_le_bytes(im_bytes))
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

            pub(crate) fn get(&self, index: usize) -> Option<ComplexNum> {
                match self {
                    $(Self::$variant(v) => {
                        v.get(index).map(|&(re, im)| ComplexNum::$variant(re, im))
                    })*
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

        impl RemainingElements<ComplexVec> {
            /// Removes and returns up to `count` leading pairs.
            pub(crate) fn split_off_front(&mut self, count: usize) -> ComplexVec {
                let start = &mut self.start;
                match &mut self.values {
                    $(ComplexVec::$variant(v) => {
                        ComplexVec::$variant(split_off_front(v, start, count))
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

/// The elements of `values` from index `start` on, which a caller splits off from the front.
pub(crate) struct RemainingElements<V> {
    values: V,
    start: usize,
}

impl<V> RemainingElements<V> {
    pub(crate) fn new(values: V) -> Self {
        Self { values, start: 0 }
    }
}

impl RemainingElements<NumVec> {
    /// Removes and returns up to `count` leading elements.
    pub(crate) fn split_off_front(&mut self, count: usize) -> NumVec {
        let start = &mut self.start;
        match &mut self.values {
            NumVec::Bool(v) => NumVec::Bool(split_off_front(v, start, count)),
            NumVec::F32(v) => NumVec::F32(split_off_front(v, start, count)),
            NumVec::F64(v) => NumVec::F64(split_off_front(v, start, count)),
            NumVec::I8(v) => NumVec::I8(split_off_front(v, start, count)),
            NumVec::I16(v) => NumVec::I16(split_off_front(v, start, count)),
            NumVec::I32(v) => NumVec::I32(split_off_front(v, start, count)),
            NumVec::I64(v) => NumVec::I64(split_off_front(v, start, count)),
            NumVec::U8(v) => NumVec::U8(split_off_front(v, start, count)),
            NumVec::U16(v) => NumVec::U16(split_off_front(v, start, count)),
            NumVec::U32(v) => NumVec::U32(split_off_front(v, start, count)),
            NumVec::U64(v) => NumVec::U64(split_off_front(v, start, count)),
        }
    }
}

/// Removes and returns up to `count` leading elements of `values[*start..]`.
fn split_off_front<T: Copy>(values: &mut Vec<T>, start: &mut usize, count: usize) -> Vec<T> {
    let count = count.min(values.len() - *start);
    if *start == 0 && count >= values.len() - count {
        let tail = values.split_off(count);
        return mem::replace(values, tail);
    }
    let front = values[*start..][..count].to_vec();
    *start += count;
    // Freeing the front only once it is at least half of `values` keeps the total work linear.
    if *start >= values.len() - *start {
        values.drain(..mem::take(start));
        values.shrink_to_fit();
    }
    front
}

/// Decoded MAT v7.3 value tree produced by the reader before `serde` deserialization.
///
/// Matrices and struct arrays store their elements in row-major order after transposing from
/// MATLAB's column-major on-disk layout.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum MatValue {
    Cell(Vec<Self>),
    ComplexMatrix {
        rows: usize,
        cols: usize,
        pairs: ComplexVec,
    },
    ComplexScalar(ComplexNum),
    ComplexVec1D(ComplexVec),
    EmptyStructArray,
    Matrix {
        rows: usize,
        cols: usize,
        vec: NumVec,
    },
    Opaque {
        class_name: String,
        fields: Vec<(String, Self)>,
    },
    Scalar(ScalarNum),
    String(String),
    Struct(Vec<(String, Self)>),
    StructArray {
        rows: usize,
        cols: usize,
        elements: Vec<Vec<(String, Self)>>,
    },
    Vec1D(NumVec),
}

impl MatValue {
    /// Returns a description of this value's MATLAB kind for error messages.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Cell(_) => "cell array",
            Self::ComplexMatrix { .. } => "complex matrix",
            Self::ComplexScalar(_) => "complex scalar",
            Self::ComplexVec1D(_) => "complex vector",
            Self::EmptyStructArray => "empty struct array",
            Self::Matrix { .. } => "2-D matrix",
            Self::Opaque { .. } => "opaque object",
            Self::Scalar(_) => "scalar",
            Self::String(_) => "string",
            Self::Struct(_) => "struct",
            Self::StructArray { .. } => "struct array",
            Self::Vec1D(_) => "1-D vector",
        }
    }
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

    #[test]
    fn from_le_bytes_decodes_little_endian_pairs() {
        let pair = [1i16.to_le_bytes(), (-2i16).to_le_bytes()].concat();
        assert_eq!(
            ComplexVec::from_le_bytes(ComplexTag::I16, 1, &pair).unwrap(),
            ComplexVec::I16(vec![(1, -2)]),
        );
    }

    #[test]
    fn from_le_bytes_rejects_short_payload() {
        let err = ComplexVec::from_le_bytes(ComplexTag::I16, 2, &[0u8; 6]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, "complex int16 raw bytes too short: need 8, have 6");
    }

    #[test]
    fn from_le_bytes_rejects_overflowing_element_count() {
        let err = ComplexVec::from_le_bytes(ComplexTag::F64, usize::MAX, &[]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            format!(
                "complex double element count {} overflows byte length",
                usize::MAX
            )
        );
    }
}
