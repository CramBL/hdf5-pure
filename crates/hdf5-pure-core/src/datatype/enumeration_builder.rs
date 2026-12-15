use alloc::vec::Vec;

use super::definition::Datatype;
use super::enumeration::{EnumMember, EnumerationType};
use super::member_name::DatatypeMemberName;
use crate::FormatError;

/// Builder for constructing HDF5 enumeration datatypes over an integer base type.
///
/// Start with [`i32_based`](Self::i32_based) or [`u8_based`](Self::u8_based), or with
/// [`with_base`](Self::with_base) for any other integer type. Add members with
/// [`value(name, i32)`](Self::value), [`u8_value(name, u8)`](Self::u8_value),
/// [`i64_value(name, i64)`](Self::i64_value) for a value wider than an `i32`, or
/// [`raw_value(name, bytes)`](Self::raw_value) for one wider than an `i64`. Then call
/// [`build`](Self::build).
///
/// Pass names as strings or byte slices. [`build`](Self::build) preserves the name bytes and
/// rejects embedded NUL bytes.
///
/// # Examples
///
/// ```rust
/// use hdf5_pure_core::EnumTypeBuilder;
///
/// let dt = EnumTypeBuilder::i32_based()
///     .value("Red", 0)
///     .value("Green", 1)
///     .value("Blue", 2)
///     .build()?;
/// # assert_eq!(dt.fixed_size().unwrap().get(), 4);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
pub struct EnumTypeBuilder {
    base_type: Datatype,
    members: Vec<(Vec<u8>, PendingEnumValue)>,
}

/// A member value awaiting the base type's width, resolved by
/// [`EnumTypeBuilder::build`].
enum PendingEnumValue {
    /// An integer, encoded little-endian into the base type's size at build.
    Int(i64),
    /// Raw little-endian bytes, which must already match the base type's size.
    Raw(Vec<u8>),
}

impl EnumTypeBuilder {
    /// Create a new enum builder with i32 base type.
    pub fn i32_based() -> Self {
        Self::with_base(Datatype::i32())
    }

    /// Create a new enum builder with u8 base type.
    pub fn u8_based() -> Self {
        Self::with_base(Datatype::u8())
    }

    /// Creates an enum builder with a fixed-point base, such as
    /// [`Datatype::u16`] or [`Datatype::i64`].
    ///
    /// [`build`](Self::build) returns [`FormatError::EnumBaseNotInteger`] if
    /// `base_type` is not fixed point.
    pub fn with_base(base_type: Datatype) -> Self {
        Self {
            base_type,
            members: Vec::new(),
        }
    }

    /// Adds a named value, encoded little-endian into the base type's width.
    ///
    /// [`build`](Self::build) returns [`FormatError::EnumMemberValueRange`] if the value is out
    /// of range or the base is wider than eight bytes.
    pub fn value(self, name: impl AsRef<[u8]>, val: i32) -> Self {
        self.i64_value(name, i64::from(val))
    }

    /// Adds a named value from a `u8`.
    pub fn u8_value(self, name: impl AsRef<[u8]>, val: u8) -> Self {
        self.value(name, i32::from(val))
    }

    /// Adds a named value from an `i64`, encoded little-endian at the base type's width.
    ///
    /// [`build`](Self::build) returns [`FormatError::EnumMemberValueRange`] if
    /// the value is out of range or the base is wider than eight bytes.
    pub fn i64_value(mut self, name: impl AsRef<[u8]>, val: i64) -> Self {
        self.members
            .push((name.as_ref().to_vec(), PendingEnumValue::Int(val)));
        self
    }

    /// Adds a named value from its encoded bytes.
    ///
    /// Pass the bytes in the base type's byte order. [`build`](Self::build)
    /// returns [`FormatError::EnumMemberValueSize`] if `bytes` has a different
    /// length than the base type's size.
    pub fn raw_value(mut self, name: impl AsRef<[u8]>, bytes: &[u8]) -> Self {
        self.members.push((
            name.as_ref().to_vec(),
            PendingEnumValue::Raw(bytes.to_vec()),
        ));
        self
    }

    /// Builds an enumeration with member values of the base type's width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EnumBaseNotInteger`] if the base is not fixed point, or
    /// [`FormatError::EnumMemberValueSize`] if an encoded value has a different byte length
    /// than the base. Returns [`FormatError::EnumMemberValueRange`] if an integer value
    /// is out of range or the base is wider than eight bytes.
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the base width does not fit in
    /// [`usize`] and [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte.
    pub fn build(self) -> Result<Datatype, FormatError> {
        let Datatype::FixedPoint(base_type) = self.base_type else {
            return Err(FormatError::EnumBaseNotInteger);
        };
        let size = base_type.size().get();
        let width =
            usize::try_from(size).map_err(|_error| FormatError::ValueTooLargeForPlatform {
                value: u64::from(size),
                target: "usize",
            })?;
        let signed = base_type.layout().signed();

        let mut members = Vec::with_capacity(self.members.len());
        for (name, pending) in self.members {
            let name = DatatypeMemberName::try_from(name)?;
            let value = match pending {
                PendingEnumValue::Raw(bytes) => {
                    if bytes.len() != width {
                        return Err(FormatError::EnumMemberValueSize(name, size, bytes.len()));
                    }
                    bytes
                }
                PendingEnumValue::Int(value) => {
                    let bytes = value.to_le_bytes();
                    let Some(bytes) = bytes
                        .get(..width)
                        .filter(|_| int_fits(value, width, signed))
                    else {
                        return Err(FormatError::EnumMemberValueRange(name, value, size));
                    };
                    bytes.to_vec()
                }
            };
            members.push(EnumMember::new(name, value));
        }

        Ok(Datatype::Enumeration(EnumerationType::new(
            base_type, members,
        )?))
    }
}

/// Whether `v` is representable in `width` bytes under `signed`.
fn int_fits(v: i64, width: usize, signed: bool) -> bool {
    if width == 0 {
        return false;
    }
    if width >= 8 {
        // Every `i64` fits eight signed bytes. An unsigned eight-byte base needs
        // a non-negative value (larger magnitudes need `raw_value`).
        return signed || v >= 0;
    }
    let bits = width * 8;
    if signed {
        let min = -(1i64 << (bits - 1));
        let max = (1i64 << (bits - 1)) - 1;
        (min..=max).contains(&v)
    } else {
        let max = (1i64 << bits) - 1;
        (0..=max).contains(&v)
    }
}
