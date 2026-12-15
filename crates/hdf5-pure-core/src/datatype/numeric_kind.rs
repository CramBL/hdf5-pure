/// The standard numeric scalar kind of a [`Datatype`](crate::Datatype).
///
/// [`Datatype::numeric_kind`](crate::Datatype::numeric_kind) returns `Some` for little-endian or
/// big-endian IEEE 754 binary32 and binary64 floating-point datatypes and full-width, zero-offset
/// 8-, 16-, 32-, and 64-bit signed and unsigned integers.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{Datatype, FixedPointType, FloatingPointType, NumericKind};
///
/// let float = Datatype::from(FloatingPointType::f64());
/// let integer = Datatype::from(FixedPointType::i32());
/// assert_eq!(float.numeric_kind(), Some(NumericKind::F64));
/// assert_eq!(integer.numeric_kind(), Some(NumericKind::I32));
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NumericKind {
    /// Four-byte IEEE 754 binary32 floating-point number.
    F32,
    /// Eight-byte IEEE 754 binary64 floating-point number.
    F64,
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
}
