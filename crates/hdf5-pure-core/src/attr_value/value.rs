use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use crate::display;
use crate::error::FormatError;
use crate::fallible_alloc;

/// A typed HDF5 attribute value.
///
/// Each numeric variant specifies its storage width, and a value written from
/// one reads back as the same variant: an `I16` attribute is two bytes on disk
/// and reads back as `I16`, and an `F32` is four bytes and reads back as `F32`.
/// The accessors below read any integer as `i64` or `u64` and any float as
/// `f64`, so callers that only need the number need not match every width.
///
/// A fixed-width string keeps its width the same way. The plain string variants
/// size the datatype to the content. The `*Sized` variants declare a fixed byte
/// width so a slot keeps the same size across rewrites. The string accessors
/// span both forms, so callers that only need the text need not distinguish
/// them.
///
/// A variable-length string keeps its datatype the same way. The four
/// [`VarLenString`](AttrValue::VarLenString) and
/// [`VarLenAsciiString`](AttrValue::VarLenAsciiString) variants write the
/// standard `H5T_STRING` with `STRSIZE = H5T_VARIABLE`, which h5py and libhdf5
/// write and read. [`VarLenAsciiCharArray`](AttrValue::VarLenAsciiCharArray)
/// writes MATLAB's sequence of one-byte strings over identical element bytes.
/// Both store their strings in a global heap collection outside the attribute
/// message.
///
/// This enum is `#[non_exhaustive]` because variants are added as this crate
/// supports more attribute datatypes. Match a read-back value with a `_` arm.
/// Constructing the variants below is unaffected.
///
/// # HDF5 encodings
///
/// | Variant | HDF5 encoding |
/// |---|---|
/// | [`F32`](Self::F32) / [`F32Array`](Self::F32Array) | 32-bit float scalar / array |
/// | [`F64`](Self::F64) / [`F64Array`](Self::F64Array) | 64-bit float scalar / array |
/// | [`I8`](Self::I8) / [`I16`](Self::I16) / [`I32`](Self::I32) / [`I64`](Self::I64) | Signed integer scalar, at that width |
/// | [`I8Array`](Self::I8Array) / [`I16Array`](Self::I16Array) / [`I32Array`](Self::I32Array) / [`I64Array`](Self::I64Array) | Signed integer array, at that width |
/// | [`U8`](Self::U8) / [`U16`](Self::U16) / [`U32`](Self::U32) / [`U64`](Self::U64) | Unsigned integer scalar, at that width |
/// | [`U8Array`](Self::U8Array) / [`U16Array`](Self::U16Array) / [`U32Array`](Self::U32Array) / [`U64Array`](Self::U64Array) | Unsigned integer array, at that width |
/// | [`String`](Self::String) | UTF-8 null-padded string |
/// | [`StringArray`](Self::StringArray) | UTF-8 null-padded string array |
/// | [`AsciiString`](Self::AsciiString) | Fixed-width ASCII string |
/// | [`AsciiStringArray`](Self::AsciiStringArray) | Array of fixed-width ASCII strings (null-padded to the longest element) |
/// | [`VarLenAsciiCharArray`](Self::VarLenAsciiCharArray) | MATLAB's variable-length ASCII string array, a VLEN sequence of one-byte strings (stored in a global heap collection) |
/// | [`VarLenString`](Self::VarLenString) / [`VarLenStringArray`](Self::VarLenStringArray) | Variable-length UTF-8 string, scalar or array: `H5T_STRING` with `STRSIZE = H5T_VARIABLE` (stored in a global heap collection) |
/// | [`VarLenAsciiString`](Self::VarLenAsciiString) / [`VarLenAsciiStringArray`](Self::VarLenAsciiStringArray) | The same, with `CSET = ASCII` |
/// | [`StringSized`](Self::StringSized) / [`AsciiStringSized`](Self::AsciiStringSized) (and their `*ArraySized` forms) | Fixed-width string of a declared width, built by [`string_sized`](Self::string_sized) / [`ascii_string_sized`](Self::ascii_string_sized) and their array siblings |
///
/// [`AsciiStringArray`](Self::AsciiStringArray) and
/// [`VarLenAsciiCharArray`](Self::VarLenAsciiCharArray) exist for MATLAB interoperability (the
/// `MATLAB_fields` pattern). The [`VarLenString`](Self::VarLenString) family writes the standard
/// variable-length string datatype, which is the one h5py and the C library write and read.
///
/// # Reading attributes back
///
/// Decoding an attribute through `Attribute::value` yields the same enum. What the reader
/// normalizes is the layout inside a value's width: every numeric variant is little-endian at its
/// full precision and, for a float, in IEEE 754 layout, so a big-endian attribute reads correctly
/// and would be rewritten in this crate's own layout. An integer width with no Rust integer of its
/// own, 3 bytes say, comes back as [`I64`](Self::I64) / [`U64`](Self::U64). An enumeration
/// attribute decodes through its integer base type, the same view the numeric readers take of an
/// enum dataset, so its codes arrive and its member names do not, which is how an h5py `np.bool_`
/// attribute, stored as `enum[FALSE, TRUE]`, reads back as `0` or `1`. `repack` does not go
/// through `AttrValue`, so an attribute keeps whatever encoding it had when copied.
///
/// `Attribute::datatype` reports what that normalization drops: the
/// [`Datatype`](crate::Datatype) of every attribute yielded by `Group::attrs`, `Dataset::attrs`,
/// `Group::attr`, or `Dataset::attr`, including attributes whose datatypes have no `AttrValue`
/// representation. It reports for an attribute what `Dataset::datatype` reports for a dataset, and
/// it is what identifies a `np.bool_` attribute as boolean, where `AttrValue` gives an ordinary
/// one-byte integer. As `Dataset::datatype` does, it resolves a committed (shared) datatype to the
/// type it refers to, though neither reports that type's name. `Attribute::dataspace` exposes the
/// attribute's [`Dataspace`](crate::Dataspace) and rank.
///
/// # Examples
///
/// ```rust
/// use hdf5_pure_core::AttrValue;
///
/// let version = AttrValue::I64(2);
/// let unit = AttrValue::AsciiString("m/s".into());
/// let label = AttrValue::ascii_string_sized("ok", 64)?;
/// assert_eq!(version.as_i64(), Some(2));
/// assert_eq!(unit.as_str(), Some("m/s"));
/// assert_eq!(label.as_str(), Some("ok"));
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AttrValue {
    F32(f32),
    F32Array(Vec<f32>),
    F64(f64),
    F64Array(Vec<f64>),
    I8(i8),
    I8Array(Vec<i8>),
    I16(i16),
    I16Array(Vec<i16>),
    I32(i32),
    I32Array(Vec<i32>),
    I64(i64),
    I64Array(Vec<i64>),
    U8(u8),
    U8Array(Vec<u8>),
    U16(u16),
    U16Array(Vec<u16>),
    U32(u32),
    U32Array(Vec<u32>),
    U64(u64),
    /// Unsigned 64-bit integer array. Distinct from
    /// [`I64Array`](AttrValue::I64Array) because a value above [`i64::MAX`] has
    /// no `i64` to be stored as.
    U64Array(Vec<u64>),
    /// UTF-8 string attribute, sized to its own content (an empty one still
    /// takes one byte, the narrowest datatype HDF5 allows).
    String(String),
    /// UTF-8 string attribute of a declared byte width, constructed by
    /// [`string_sized`](AttrValue::string_sized). See
    /// [`AsciiStringSized`](AttrValue::AsciiStringSized), which uses the ASCII
    /// charset.
    #[non_exhaustive]
    StringSized {
        /// The string, without the padding that brings it up to `width`.
        value: String,
        /// The declared `STRSIZE`, in bytes.
        width: NonZeroU32,
    },
    /// Array of fixed-width UTF-8 strings, null-padded to the longest element.
    StringArray(Vec<String>),
    /// Array of fixed-width UTF-8 strings of a declared byte width, constructed
    /// by [`string_array_sized`](AttrValue::string_array_sized).
    #[non_exhaustive]
    StringArraySized {
        /// The strings, each without the padding that brings it up to `width`.
        values: Vec<String>,
        /// The declared `STRSIZE`, in bytes, shared by every element.
        width: NonZeroU32,
    },
    /// Fixed-width ASCII string attribute (charset = ASCII), sized to its own
    /// content (an empty one still takes one byte).
    AsciiString(String),
    /// Fixed-width ASCII string attribute of a declared byte width, constructed
    /// by [`ascii_string_sized`](AttrValue::ascii_string_sized).
    ///
    /// This is the `H5T_C_S1` + `H5Tset_size(N)` idiom: a slot of a chosen
    /// width holding a shorter string with trailing null padding, which keeps
    /// that width when the attribute is written again. The plain
    /// [`AsciiString`](AttrValue::AsciiString) takes the content's own length
    /// instead, so rewriting a 64-byte slot with a 2-byte string shrinks it.
    ///
    /// Read back as this variant only when the stored width is wider than the
    /// content implies. A slot sized to its content reads back as
    /// [`AsciiString`](AttrValue::AsciiString), which writes the same bytes.
    ///
    /// Construct this variant with
    /// [`ascii_string_sized`](AttrValue::ascii_string_sized), which rejects a
    /// zero width or a value longer than `width`. Reading the fields and
    /// matching with `..` are unaffected.
    #[non_exhaustive]
    AsciiStringSized {
        /// The string, without the padding that brings it up to `width`.
        value: String,
        /// The declared `STRSIZE`, in bytes.
        width: NonZeroU32,
    },
    /// Array of fixed-width ASCII strings (null-padded to the longest element).
    /// Compatible with MATLAB `MATLAB_fields` and matio.
    AsciiStringArray(Vec<String>),
    /// Array of fixed-width ASCII strings of a declared byte width, constructed
    /// by [`ascii_string_array_sized`](AttrValue::ascii_string_array_sized).
    #[non_exhaustive]
    AsciiStringArraySized {
        /// The strings, each without the padding that brings it up to `width`.
        values: Vec<String>,
        /// The declared `STRSIZE`, in bytes, shared by every element.
        width: NonZeroU32,
    },
    /// Array of variable-length ASCII **char sequences** in MATLAB's shape:
    /// `H5T_VLEN { H5T_STRING { STRSIZE = 1, NULLTERM, ASCII } }`. Each element
    /// is a sequence of one-byte strings, which MATLAB v7.3 and matio use for
    /// `MATLAB_fields` and its neighbors.
    ///
    /// For the standard variable-length string (`H5T_STRING` of variable size,
    /// as h5py and libhdf5 write), use
    /// [`VarLenAsciiStringArray`](AttrValue::VarLenAsciiStringArray) instead.
    /// Its element bytes are identical, and only the datatype differs. Both
    /// need a global heap collection in the file.
    VarLenAsciiCharArray(Vec<String>),
    /// A variable-length UTF-8 string: `H5T_STRING` with
    /// `STRSIZE = H5T_VARIABLE`, `NULLTERM`, `CSET = UTF-8`.
    ///
    /// This is the standard encoding written by h5py, libhdf5, and
    /// `DatasetBuilder::with_vlen_strings`, and h5py reads it as a `str`. The
    /// value lives in a global heap collection, and the attribute holds one
    /// 16-byte reference to it.
    ///
    /// [`String`](AttrValue::String) writes a fixed-width slot sized to the
    /// value instead, which readers generally accept too. Use this variant when
    /// the file's consumer requires a variable-length string specifically.
    VarLenString(String),
    /// Array of variable-length UTF-8 strings. The one-dimensional form of
    /// [`VarLenString`](AttrValue::VarLenString), with one heap reference per
    /// element.
    VarLenStringArray(Vec<String>),
    /// A variable-length ASCII string: `H5T_STRING` with
    /// `STRSIZE = H5T_VARIABLE`, `NULLTERM`, `CSET = ASCII`. This is the
    /// `H5Tcopy(H5T_C_S1)` plus `H5Tset_size(H5T_VARIABLE)` idiom, which h5py
    /// reads as `bytes`.
    ///
    /// The charset is the only difference from
    /// [`VarLenString`](AttrValue::VarLenString): the bytes written are the
    /// same, and this crate does not check that they are ASCII, exactly as
    /// [`AsciiString`](AttrValue::AsciiString) does not.
    VarLenAsciiString(String),
    /// Array of variable-length ASCII strings, in the standard
    /// `H5T_STRING`/`STRSIZE = H5T_VARIABLE` datatype. The one-dimensional form
    /// of [`VarLenAsciiString`](AttrValue::VarLenAsciiString).
    ///
    /// [`VarLenAsciiCharArray`](AttrValue::VarLenAsciiCharArray) writes MATLAB's
    /// sequence-of-one-byte-strings shape over the same element bytes.
    VarLenAsciiStringArray(Vec<String>),
}

/// Constructors for variants with a declared fixed string width.
///
/// Every other variant is written as a literal. These four constructors check
/// the declared byte width up front so `set_attr` entry points stay infallible.
/// The variants are `#[non_exhaustive]` so callers construct them through these
/// checked functions.
impl AttrValue {
    /// Constructs a fixed-width ASCII string attribute `width` bytes wide.
    ///
    /// The datatype is `H5T_STRING { STRSIZE = width, NULLPAD, ASCII }` (the
    /// `H5T_C_S1` plus `H5Tset_size(width)` slot), and the value is null-padded
    /// out to `width`. Writing the attribute again from another value of the
    /// same width keeps the slot size unchanged, while
    /// [`AsciiString`](AttrValue::AsciiString) resizes it to the new content.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
    /// [`FormatError::FixedStringTooLong`] if `value` exceeds `width` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AttrValue, FormatError};
    ///
    /// let value = AttrValue::ascii_string_sized("ok", 64)?;
    /// assert_eq!(value.as_str(), Some("ok"));
    /// assert!(matches!(
    ///     value,
    ///     AttrValue::AsciiStringSized { width, .. } if width.get() == 64
    /// ));
    ///
    /// assert!(matches!(
    ///     AttrValue::ascii_string_sized("far too long", 2),
    ///     Err(FormatError::FixedStringTooLong { index: 0, len: 12, width: 2 })
    /// ));
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn ascii_string_sized(value: impl Into<String>, width: u32) -> Result<Self, FormatError> {
        let value = value.into();
        let width = checked_fixed_width(core::slice::from_ref(&value), width)?;
        Ok(Self::AsciiStringSized { value, width })
    }

    /// Constructs an array of fixed-width ASCII strings, each `width` bytes wide.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
    /// [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
    /// The error reports the index of the first element that does not fit.
    pub fn ascii_string_array_sized(values: Vec<String>, width: u32) -> Result<Self, FormatError> {
        let width = checked_fixed_width(&values, width)?;
        Ok(Self::AsciiStringArraySized { values, width })
    }

    /// Constructs a fixed-width UTF-8 string attribute `width` bytes wide.
    ///
    /// `width` counts bytes, so a string with multi-byte characters uses more
    /// bytes than its character count. Values are never truncated.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
    /// [`FormatError::FixedStringTooLong`] if `value` exceeds `width` bytes.
    pub fn string_sized(value: impl Into<String>, width: u32) -> Result<Self, FormatError> {
        let value = value.into();
        let width = checked_fixed_width(core::slice::from_ref(&value), width)?;
        Ok(Self::StringSized { value, width })
    }

    /// Constructs an array of fixed-width UTF-8 strings, each `width` bytes wide.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
    /// [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
    pub fn string_array_sized(values: Vec<String>, width: u32) -> Result<Self, FormatError> {
        let width = checked_fixed_width(&values, width)?;
        Ok(Self::StringArraySized { values, width })
    }
}

/// Accessors that read a value without matching on its variant.
///
/// One logical value has several representations here. A single string is a
/// [`String`](AttrValue::String) or an [`AsciiString`](AttrValue::AsciiString)
/// depending on charset, and a one-element array of either represents the same
/// text. An integer spans four widths at two signednesses. Each accessor spans
/// every variant with that shape and returns `None` for the rest.
///
/// The prefix indicates the cost. `as_*` borrows or copies. `to_*` allocates fallibly,
/// which the numeric plurals do because narrower widths have no `&[i64]` or
/// `&[f64]` slice to borrow.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::AttrValue;
///
/// assert_eq!(AttrValue::AsciiString("double".into()).as_str(), Some("double"));
/// assert_eq!(AttrValue::StringArray(vec!["double".into()]).as_str(), Some("double"));
/// assert_eq!(AttrValue::F64(1.5).as_str(), None);
///
/// // A scalar reads as one element, without allocating.
/// let one = AttrValue::String("m/s".into());
/// assert_eq!(one.as_strings().unwrap(), ["m/s"]);
///
/// assert_eq!(AttrValue::I32(-7).to_i64s(), Ok(Some(vec![-7])));
/// ```
impl AttrValue {
    /// Returns the value as a string slice if it holds exactly one string.
    ///
    /// Spans both charsets, fixed-width and variable-length, scalar or one
    /// element. Returns `None` for a non-string value, or for an array whose
    /// length is not 1.
    pub fn as_str(&self) -> Option<&str> {
        // Narrows `as_strings` to one element so both methods share one list of
        // string variants: a scalar is viewed there as a one-element slice.
        match self.as_strings()? {
            [one] => Some(one),
            _ => None,
        }
    }

    /// Returns every string the value holds, viewing a scalar as one element.
    ///
    /// Borrows without copying by viewing a scalar as a one-element slice.
    /// Returns `None` for a non-string value. An empty array yields an empty
    /// slice, which is distinct from `None`.
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::String(s)
            | Self::AsciiString(s)
            | Self::StringSized { value: s, .. }
            | Self::AsciiStringSized { value: s, .. }
            | Self::VarLenString(s)
            | Self::VarLenAsciiString(s) => Some(core::slice::from_ref(s)),
            Self::StringArray(v)
            | Self::AsciiStringArray(v)
            | Self::VarLenAsciiCharArray(v)
            | Self::VarLenStringArray(v)
            | Self::VarLenAsciiStringArray(v)
            | Self::StringArraySized { values: v, .. }
            | Self::AsciiStringArraySized { values: v, .. } => Some(v),
            Self::F32(_)
            | Self::F32Array(_)
            | Self::F64(_)
            | Self::F64Array(_)
            | Self::I8(_)
            | Self::I8Array(_)
            | Self::I16(_)
            | Self::I16Array(_)
            | Self::I32(_)
            | Self::I32Array(_)
            | Self::I64(_)
            | Self::I64Array(_)
            | Self::U8(_)
            | Self::U8Array(_)
            | Self::U16(_)
            | Self::U16Array(_)
            | Self::U32(_)
            | Self::U32Array(_)
            | Self::U64(_)
            | Self::U64Array(_) => None,
        }
    }

    /// Returns the value as one `i64` if it holds exactly one integer that fits.
    ///
    /// Narrower signed and unsigned widths widen exactly. A value above
    /// [`i64::MAX`] yields `None` without wrapping. Use
    /// [`as_u64`](AttrValue::as_u64) to read it.
    pub fn as_i64(&self) -> Option<i64> {
        self.single_int()
    }

    /// Returns the value as one `u64` if it holds exactly one non-negative integer.
    ///
    /// Unsigned widths widen exactly. A negative value has no `u64`
    /// representation and yields `None`. Use [`as_i64`](AttrValue::as_i64) to
    /// read it.
    pub fn as_u64(&self) -> Option<u64> {
        self.single_int()
    }

    /// Returns every integer the value holds as `i64`, viewing a scalar as one
    /// element.
    ///
    /// Returns `None` for a non-integer value, and for an unsigned value with
    /// any element above [`i64::MAX`]. The range check applies per element so
    /// values never wrap. Read those through [`to_u64s`](AttrValue::to_u64s).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output vector fails.
    pub fn to_i64s(&self) -> Result<Option<Vec<i64>>, FormatError> {
        self.int_elements()
    }

    /// Returns every integer the value holds as `u64`, viewing a scalar as one
    /// element.
    ///
    /// Returns `None` for a non-integer value, and for a signed value with any
    /// negative element.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output vector fails.
    pub fn to_u64s(&self) -> Result<Option<Vec<u64>>, FormatError> {
        self.int_elements()
    }

    /// Returns the single integer this value holds as `T`, or `None` unless it
    /// holds a scalar or a one-element array.
    ///
    /// Every width goes through `i128`, which holds [`i64::MIN`] and
    /// [`u64::MAX`] alike, so widening is exact and the only narrowing is the
    /// conversion to `T`. One match over integer variants serves both
    /// [`as_i64`](AttrValue::as_i64) and [`as_u64`](AttrValue::as_u64).
    fn single_int<T: TryFrom<i128>>(&self) -> Option<T> {
        let one: i128 = match self {
            Self::I8(v) => (*v).into(),
            Self::I16(v) => (*v).into(),
            Self::I32(v) => (*v).into(),
            Self::I64(v) => (*v).into(),
            Self::U8(v) => (*v).into(),
            Self::U16(v) => (*v).into(),
            Self::U32(v) => (*v).into(),
            Self::U64(v) => (*v).into(),
            Self::I8Array(v) => single_element(v)?,
            Self::I16Array(v) => single_element(v)?,
            Self::I32Array(v) => single_element(v)?,
            Self::I64Array(v) => single_element(v)?,
            Self::U8Array(v) => single_element(v)?,
            Self::U16Array(v) => single_element(v)?,
            Self::U32Array(v) => single_element(v)?,
            Self::U64Array(v) => single_element(v)?,
            Self::F32(_)
            | Self::F32Array(_)
            | Self::F64(_)
            | Self::F64Array(_)
            | Self::String(_)
            | Self::StringSized { .. }
            | Self::StringArray(_)
            | Self::StringArraySized { .. }
            | Self::AsciiString(_)
            | Self::AsciiStringSized { .. }
            | Self::AsciiStringArray(_)
            | Self::AsciiStringArraySized { .. }
            | Self::VarLenAsciiCharArray(_)
            | Self::VarLenString(_)
            | Self::VarLenStringArray(_)
            | Self::VarLenAsciiString(_)
            | Self::VarLenAsciiStringArray(_) => return None,
        };
        T::try_from(one).ok()
    }

    /// Returns every integer this value holds as `T`, viewing a scalar as one
    /// element.
    ///
    /// Returns `None` for a non-integer value or when any element does not fit
    /// in `T`. The range check applies per element, rejecting the whole array
    /// without wrapping.
    ///
    /// Widths go through `i128` for the same reason as
    /// [`single_int`](AttrValue::single_int), converting each element once.
    fn int_elements<T: TryFrom<i128>>(&self) -> Result<Option<Vec<T>>, FormatError> {
        match self {
            Self::I8Array(v) => many_ints(v),
            Self::I16Array(v) => many_ints(v),
            Self::I32Array(v) => many_ints(v),
            Self::I64Array(v) => many_ints(v),
            Self::U8Array(v) => many_ints(v),
            Self::U16Array(v) => many_ints(v),
            Self::U32Array(v) => many_ints(v),
            Self::U64Array(v) => many_ints(v),
            Self::I8(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::U8(_)
            | Self::U16(_)
            | Self::U32(_)
            | Self::U64(_) => {
                let Some(value) = self.single_int() else {
                    return Ok(None);
                };
                Ok(Some(fallible_alloc::vec_from_array([value])?))
            }
            Self::F32(_)
            | Self::F32Array(_)
            | Self::F64(_)
            | Self::F64Array(_)
            | Self::String(_)
            | Self::StringSized { .. }
            | Self::StringArray(_)
            | Self::StringArraySized { .. }
            | Self::AsciiString(_)
            | Self::AsciiStringSized { .. }
            | Self::AsciiStringArray(_)
            | Self::AsciiStringArraySized { .. }
            | Self::VarLenAsciiCharArray(_)
            | Self::VarLenString(_)
            | Self::VarLenStringArray(_)
            | Self::VarLenAsciiString(_)
            | Self::VarLenAsciiStringArray(_) => Ok(None),
        }
    }

    /// Returns the value as one `f64` if it holds exactly one float.
    ///
    /// Integer variants are not converted and return `None`. Callers that
    /// accept either shape check both accessors.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(f64::from(*v)),
            Self::F64(v) => Some(*v),
            Self::F32Array(v) => match v.as_slice() {
                [only] => Some(f64::from(*only)),
                _ => None,
            },
            Self::F64Array(v) => match v.as_slice() {
                [only] => Some(*only),
                _ => None,
            },
            Self::I8(_)
            | Self::I8Array(_)
            | Self::I16(_)
            | Self::I16Array(_)
            | Self::I32(_)
            | Self::I32Array(_)
            | Self::I64(_)
            | Self::I64Array(_)
            | Self::U8(_)
            | Self::U8Array(_)
            | Self::U16(_)
            | Self::U16Array(_)
            | Self::U32(_)
            | Self::U32Array(_)
            | Self::U64(_)
            | Self::U64Array(_)
            | Self::String(_)
            | Self::StringSized { .. }
            | Self::StringArray(_)
            | Self::StringArraySized { .. }
            | Self::AsciiString(_)
            | Self::AsciiStringSized { .. }
            | Self::AsciiStringArray(_)
            | Self::AsciiStringArraySized { .. }
            | Self::VarLenAsciiCharArray(_)
            | Self::VarLenString(_)
            | Self::VarLenStringArray(_)
            | Self::VarLenAsciiString(_)
            | Self::VarLenAsciiStringArray(_) => None,
        }
    }

    /// Returns every float the value holds, viewing a scalar as one element.
    ///
    /// Returns `None` for a non-float value.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output vector fails.
    pub fn to_f64s(&self) -> Result<Option<Vec<f64>>, FormatError> {
        Ok(match self {
            Self::F32(v) => Some(fallible_alloc::vec_from_array([f64::from(*v)])?),
            Self::F32Array(v) => Some(fallible_alloc::collect_exact_size(
                v.iter().copied().map(f64::from),
            )?),
            Self::F64(v) => Some(fallible_alloc::vec_from_array([*v])?),
            Self::F64Array(v) => Some(fallible_alloc::copy_slice(v)?),
            Self::I8(_)
            | Self::I8Array(_)
            | Self::I16(_)
            | Self::I16Array(_)
            | Self::I32(_)
            | Self::I32Array(_)
            | Self::I64(_)
            | Self::I64Array(_)
            | Self::U8(_)
            | Self::U8Array(_)
            | Self::U16(_)
            | Self::U16Array(_)
            | Self::U32(_)
            | Self::U32Array(_)
            | Self::U64(_)
            | Self::U64Array(_)
            | Self::String(_)
            | Self::StringSized { .. }
            | Self::StringArray(_)
            | Self::StringArraySized { .. }
            | Self::AsciiString(_)
            | Self::AsciiStringSized { .. }
            | Self::AsciiStringArray(_)
            | Self::AsciiStringArraySized { .. }
            | Self::VarLenAsciiCharArray(_)
            | Self::VarLenString(_)
            | Self::VarLenStringArray(_)
            | Self::VarLenAsciiString(_)
            | Self::VarLenAsciiStringArray(_) => None,
        })
    }

    /// Returns the type name of this value, such as `"f64"` or `"ascii_string[]"`.
    ///
    /// This enum is `#[non_exhaustive]`, so a caller that reaches its `_` arm
    /// cannot match the variant directly. This method identifies every value,
    /// including variants added in future releases.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    ///
    /// assert_eq!(AttrValue::F64(1.5).type_name(), "f64");
    /// assert_eq!(AttrValue::AsciiStringArray(vec![]).type_name(), "ascii_string[]");
    /// ```
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::F32Array(_) => "f32[]",
            Self::F64(_) => "f64",
            Self::F64Array(_) => "f64[]",
            Self::I8(_) => "i8",
            Self::I8Array(_) => "i8[]",
            Self::I16(_) => "i16",
            Self::I16Array(_) => "i16[]",
            Self::I32(_) => "i32",
            Self::I32Array(_) => "i32[]",
            Self::I64(_) => "i64",
            Self::I64Array(_) => "i64[]",
            Self::U8(_) => "u8",
            Self::U8Array(_) => "u8[]",
            Self::U16(_) => "u16",
            Self::U16Array(_) => "u16[]",
            Self::U32(_) => "u32",
            Self::U32Array(_) => "u32[]",
            Self::U64(_) => "u64",
            Self::U64Array(_) => "u64[]",
            Self::String(_) => "string",
            Self::StringSized { .. } => "sized_string",
            Self::StringArray(_) => "string[]",
            Self::StringArraySized { .. } => "sized_string[]",
            Self::AsciiString(_) => "ascii_string",
            Self::AsciiStringSized { .. } => "sized_ascii_string",
            Self::AsciiStringArray(_) => "ascii_string[]",
            Self::AsciiStringArraySized { .. } => "sized_ascii_string[]",
            Self::VarLenAsciiCharArray(_) => "vlen_ascii_char[]",
            Self::VarLenString(_) => "vlen_string",
            Self::VarLenStringArray(_) => "vlen_string[]",
            Self::VarLenAsciiString(_) => "vlen_ascii_string",
            Self::VarLenAsciiStringArray(_) => "vlen_ascii_string[]",
        }
    }
}

impl fmt::Display for AttrValue {
    /// Formats the value without its variant name, such as `1.5`, `"meters"`,
    /// or `[1, 2, 3]`.
    ///
    /// Every string and float element formats through `Debug`, which quotes
    /// strings and keeps the decimal point on whole floats so `1.0` stays
    /// distinct from an integer. Long arrays are elided. Use `Debug` for the
    /// full value.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32(v) => write!(f, "{v:?}"),
            Self::F64(v) => write!(f, "{v:?}"),
            Self::I8(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::U8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::String(v)
            | Self::AsciiString(v)
            | Self::StringSized { value: v, .. }
            | Self::AsciiStringSized { value: v, .. }
            | Self::VarLenString(v)
            | Self::VarLenAsciiString(v) => write!(f, "{v:?}"),
            Self::F32Array(v) => write_elements(f, v),
            Self::F64Array(v) => write_elements(f, v),
            Self::I8Array(v) => write_elements(f, v),
            Self::I16Array(v) => write_elements(f, v),
            Self::I32Array(v) => write_elements(f, v),
            Self::I64Array(v) => write_elements(f, v),
            Self::U8Array(v) => write_elements(f, v),
            Self::U16Array(v) => write_elements(f, v),
            Self::U32Array(v) => write_elements(f, v),
            Self::U64Array(v) => write_elements(f, v),
            Self::StringArray(v)
            | Self::AsciiStringArray(v)
            | Self::VarLenAsciiCharArray(v)
            | Self::VarLenStringArray(v)
            | Self::VarLenAsciiStringArray(v)
            | Self::StringArraySized { values: v, .. }
            | Self::AsciiStringArraySized { values: v, .. } => write_elements(f, v),
        }
    }
}

/// Returns the strings stored in a global heap collection, or `None` for
/// inline attribute values.
///
/// Writers call this predicate to determine whether a value needs a global heap
/// collection built and its placeholder addresses patched afterwards. Centralizing
/// this check keeps every writer in sync with all variable-length variants.
pub fn attr_var_len_strings(value: &AttrValue) -> Option<&[String]> {
    match value {
        AttrValue::VarLenAsciiCharArray(v)
        | AttrValue::VarLenStringArray(v)
        | AttrValue::VarLenAsciiStringArray(v) => Some(v),
        AttrValue::VarLenString(s) | AttrValue::VarLenAsciiString(s) => {
            Some(core::slice::from_ref(s))
        }
        AttrValue::F32(_)
        | AttrValue::F32Array(_)
        | AttrValue::F64(_)
        | AttrValue::F64Array(_)
        | AttrValue::I8(_)
        | AttrValue::I8Array(_)
        | AttrValue::I16(_)
        | AttrValue::I16Array(_)
        | AttrValue::I32(_)
        | AttrValue::I32Array(_)
        | AttrValue::I64(_)
        | AttrValue::I64Array(_)
        | AttrValue::U8(_)
        | AttrValue::U8Array(_)
        | AttrValue::U16(_)
        | AttrValue::U16Array(_)
        | AttrValue::U32(_)
        | AttrValue::U32Array(_)
        | AttrValue::U64(_)
        | AttrValue::U64Array(_)
        | AttrValue::String(_)
        | AttrValue::StringSized { .. }
        | AttrValue::StringArray(_)
        | AttrValue::StringArraySized { .. }
        | AttrValue::AsciiString(_)
        | AttrValue::AsciiStringSized { .. }
        | AttrValue::AsciiStringArray(_)
        | AttrValue::AsciiStringArraySized { .. } => None,
    }
}

/// Validates a caller-supplied fixed-string byte width against `values`.
///
/// # Errors
///
/// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
/// [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
pub fn checked_fixed_width<S: AsRef<str>>(
    values: &[S],
    width: u32,
) -> Result<NonZeroU32, FormatError> {
    let width = NonZeroU32::new(width).ok_or(FormatError::ZeroFixedStringWidth)?;
    let limit = usize::try_from(width.get()).unwrap_or(usize::MAX);
    for (index, value) in values.iter().enumerate() {
        let len = value.as_ref().len();
        if len > limit {
            return Err(FormatError::FixedStringTooLong {
                index,
                len,
                width: width.get(),
            });
        }
    }
    Ok(width)
}

fn single_element<E: Into<i128> + Copy>(values: &[E]) -> Option<i128> {
    match values {
        [only] => Some((*only).into()),
        _ => None,
    }
}

/// Converts every element of an integer array to `T` for
/// [`AttrValue::int_elements`]. Returns `None` if any element does not fit in
/// `T`.
fn many_ints<T: TryFrom<i128>, E: Into<i128> + Copy>(
    values: &[E],
) -> Result<Option<Vec<T>>, FormatError> {
    let mut converted = fallible_alloc::vec_with_exact_capacity(values.len())?;
    for &element in values {
        let Ok(value) = T::try_from(element.into()) else {
            return Ok(None);
        };
        converted.push(value);
    }
    Ok(Some(converted))
}

/// A bracketed element list, elided past [`ATTR_DISPLAY_MAX_ELEMENTS`].
fn write_elements<T: fmt::Debug>(f: &mut fmt::Formatter<'_>, values: &[T]) -> fmt::Result {
    f.write_str("[")?;
    for (i, value) in values.iter().take(ATTR_DISPLAY_MAX_ELEMENTS).enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "{value:?}")?;
    }
    display::write_elided(f, values.len().saturating_sub(ATTR_DISPLAY_MAX_ELEMENTS))?;
    f.write_str("]")
}

/// How many array elements [`AttrValue`] writes before eliding the rest.
///
/// An attribute array can hold thousands of elements, and a message quoting one
/// has to stay readable. A matter of taste.
pub(super) const ATTR_DISPLAY_MAX_ELEMENTS: usize = 8;
