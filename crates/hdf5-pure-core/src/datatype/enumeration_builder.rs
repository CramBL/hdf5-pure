use alloc::boxed::Box;
use alloc::vec::Vec;

use super::byte_order::DatatypeByteOrder;
use super::enumeration::{EnumMember, EnumerationType};
use super::layout::FixedPointType;
use super::member_name::DatatypeMemberName;
use crate::FormatError;
use crate::fallible_alloc;

/// Builder for constructing HDF5 enumeration datatypes over a [`FixedPointType`] base.
///
/// Start with [`new`](Self::new) or [`EnumerationType::builder`] for any fixed-point base, or
/// with [`i32_based`](Self::i32_based) or [`u8_based`](Self::u8_based) for common bases. Add
/// members with the typed integer methods ([`i8_value`](Self::i8_value) through
/// [`u64_value`](Self::u64_value)) or with [`raw_value`](Self::raw_value) for pre-encoded bytes,
/// then call [`build`](Self::build).
///
/// Typed integer methods encode each value into the base type's bit offset, bit precision,
/// padding bits, signedness, and byte order on [`build`](Self::build). Pass names as strings or
/// byte slices. [`build`](Self::build) preserves the name bytes and rejects embedded NUL bytes.
///
/// # Examples
///
/// ```rust
/// use hdf5_pure_core::EnumTypeBuilder;
///
/// let enumeration = EnumTypeBuilder::i32_based()
///     .i32_value("Red", 0)
///     .i32_value("Green", 1)
///     .i32_value("Blue", 2)
///     .build()?;
/// # assert_eq!(enumeration.size().get(), 4);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Debug)]
pub struct EnumTypeBuilder {
    base_type: FixedPointType,
    members: Vec<(Vec<u8>, PendingEnumValue)>,
    error: Option<FormatError>,
}

#[derive(Clone, Debug)]
enum PendingEnumValue {
    Int(i128),
    Raw(Vec<u8>),
}

impl EnumTypeBuilder {
    /// Starts an enumeration builder over `base_type`.
    #[must_use]
    pub const fn new(base_type: FixedPointType) -> Self {
        Self {
            base_type,
            members: Vec::new(),
            error: None,
        }
    }

    /// Starts an enumeration builder over a little-endian `i32` base type.
    #[must_use]
    pub const fn i32_based() -> Self {
        Self::new(FixedPointType::i32())
    }

    /// Starts an enumeration builder over a `u8` base type.
    #[must_use]
    pub const fn u8_based() -> Self {
        Self::new(FixedPointType::u8())
    }

    /// Adds a named `i8` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn i8_value(self, name: impl AsRef<[u8]>, val: i8) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `i16` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn i16_value(self, name: impl AsRef<[u8]>, val: i16) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `i32` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn i32_value(self, name: impl AsRef<[u8]>, val: i32) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `i64` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn i64_value(self, name: impl AsRef<[u8]>, val: i64) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `u8` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn u8_value(self, name: impl AsRef<[u8]>, val: u8) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `u16` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn u16_value(self, name: impl AsRef<[u8]>, val: u16) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `u32` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn u32_value(self, name: impl AsRef<[u8]>, val: u32) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named `u64` value, encoded into the base type's layout on [`build`](Self::build).
    #[must_use]
    pub fn u64_value(self, name: impl AsRef<[u8]>, val: u64) -> Self {
        self.push_int(name, i128::from(val))
    }

    /// Adds a named value from its encoded bytes.
    ///
    /// Pass the bytes in the base type's byte order. [`build`](Self::build)
    /// returns [`FormatError::EnumMemberValueSize`] if `bytes` has a different
    /// length than the base type's size.
    #[must_use]
    pub fn raw_value(mut self, name: impl AsRef<[u8]>, bytes: &[u8]) -> Self {
        if self.error.is_none()
            && let Err(error) = self.push_raw_member(name.as_ref(), bytes)
        {
            self.error = Some(error);
        }
        self
    }

    /// Builds an enumeration with member values of the base type's width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EnumMemberValueSize`] if a raw value has a different byte length
    /// than the base type, [`FormatError::EnumMemberValueRange`] if an integer value is out of
    /// range for the base type's precision and signedness,
    /// [`FormatError::UnsupportedVaxByteOrder`] if an integer value is encoded for a VAX
    /// byte-order base type, [`FormatError::ValueTooLargeForPlatform`] if the base width does not
    /// fit in [`usize`], [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a
    /// NUL byte, or [`FormatError::AllocationFailed`] if reserving memory fails.
    pub fn build(self) -> Result<EnumerationType, FormatError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let size = self.base_type.size().get();
        let width =
            usize::try_from(size).map_err(|_error| FormatError::ValueTooLargeForPlatform {
                value: u64::from(size),
                target: "usize",
            })?;

        let mut members = fallible_alloc::vec_with_exact_capacity(self.members.len())?;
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
                    encode_fixed_point_member(self.base_type, width, value, &name)?
                }
            };
            members.push(EnumMember::new(name, value));
        }

        EnumerationType::new(self.base_type, members)
    }

    fn push_int(mut self, name: impl AsRef<[u8]>, value: i128) -> Self {
        if self.error.is_none()
            && let Err(error) = self.push_int_member(name.as_ref(), value)
        {
            self.error = Some(error);
        }
        self
    }

    fn push_raw_member(&mut self, name: &[u8], bytes: &[u8]) -> Result<(), FormatError> {
        let name = fallible_alloc::copy_slice(name)?;
        let bytes = fallible_alloc::copy_slice(bytes)?;
        fallible_alloc::push_vec(&mut self.members, (name, PendingEnumValue::Raw(bytes)))
    }

    fn push_int_member(&mut self, name: &[u8], value: i128) -> Result<(), FormatError> {
        let name = fallible_alloc::copy_slice(name)?;
        fallible_alloc::push_vec(&mut self.members, (name, PendingEnumValue::Int(value)))
    }
}

fn encode_fixed_point_member(
    base_type: FixedPointType,
    width: usize,
    value: i128,
    name: &DatatypeMemberName,
) -> Result<Vec<u8>, FormatError> {
    let layout = base_type.layout();
    let precision = layout.bit_precision().get();
    if !fits_fixed_point(value, layout.signed(), precision) {
        return Err(FormatError::EnumMemberValueRange(
            name.clone(),
            Box::new(value),
            base_type.size().get(),
        ));
    }

    let sig_start = u64::from(layout.bit_offset());
    let sig_end = sig_start + u64::from(precision);
    let low_padding = layout.low_padding();
    let high_padding = layout.high_padding();
    let unsigned_bits = value.cast_unsigned();

    let mut bytes = fallible_alloc::vec_with_exact_capacity(width)?;
    for byte_idx in 0..base_type.size().get() {
        let bit_base = u64::from(byte_idx) * 8;
        let byte = if bit_base + 8 <= sig_start {
            if low_padding { 0xFF } else { 0x00 }
        } else if bit_base >= sig_end {
            if high_padding { 0xFF } else { 0x00 }
        } else {
            let mut acc = 0u8;
            for bit_in_byte in 0u8..8 {
                let bit = bit_base + u64::from(bit_in_byte);
                let is_one = if bit < sig_start {
                    low_padding
                } else if bit < sig_end {
                    let value_bit = bit - sig_start;
                    if value_bit < 128 {
                        ((unsigned_bits >> value_bit) & 1) != 0
                    } else {
                        value < 0
                    }
                } else {
                    high_padding
                };
                if is_one {
                    acc |= 1u8 << bit_in_byte;
                }
            }
            acc
        };
        bytes.push(byte);
    }

    match base_type.byte_order() {
        DatatypeByteOrder::LittleEndian => {}
        DatatypeByteOrder::BigEndian => bytes.reverse(),
        DatatypeByteOrder::Vax => return Err(FormatError::UnsupportedVaxByteOrder),
    }
    Ok(bytes)
}

fn fits_fixed_point(value: i128, signed: bool, precision: u16) -> bool {
    if signed {
        if precision >= 128 {
            return true;
        }
        let min = -(1i128 << (precision - 1));
        let max = (1i128 << (precision - 1)) - 1;
        (min..=max).contains(&value)
    } else {
        if value < 0 {
            return false;
        }
        if precision >= 127 {
            return true;
        }
        let max = (1i128 << precision) - 1;
        value <= max
    }
}
