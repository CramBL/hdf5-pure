use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use super::definition::Datatype;
use super::enumeration_builder::EnumTypeBuilder;
use super::layout::FixedPointType;
use super::member_name::DatatypeMemberName;
use super::stored_size::DatatypeOffsets;
use crate::FormatError;

/// A name and its encoded value in an enumeration datatype.
///
/// Values of at most eight bytes are stored inline without a separate heap allocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnumMember {
    name: DatatypeMemberName,
    value: EnumValueBytes,
}

impl EnumMember {
    /// Constructs a named member and stores its value bytes as supplied.
    #[must_use]
    pub fn new(name: DatatypeMemberName, value: Vec<u8>) -> Self {
        Self {
            name,
            value: EnumValueBytes::from_vec(value),
        }
    }

    /// Constructs a named member by copying its value bytes from `value`.
    #[must_use]
    pub fn from_bytes(name: DatatypeMemberName, value: &[u8]) -> Self {
        Self {
            name,
            value: EnumValueBytes::from_slice(value),
        }
    }

    /// Returns the member's name.
    #[must_use]
    pub const fn name(&self) -> &DatatypeMemberName {
        &self.name
    }

    /// Returns the member's encoded value bytes.
    #[must_use]
    pub fn value(&self) -> &[u8] {
        self.value.as_slice()
    }
}

#[derive(Clone)]
enum EnumValueBytes {
    Heap(Box<[u8]>),
    Inline {
        bytes: [u8; INLINE_ENUM_VALUE_MAX],
        len: u8,
    },
}

impl EnumValueBytes {
    fn from_slice(value: &[u8]) -> Self {
        if value.len() <= INLINE_ENUM_VALUE_MAX {
            let mut bytes = [0u8; INLINE_ENUM_VALUE_MAX];
            #[expect(
                clippy::indexing_slicing,
                reason = "value.len() <= INLINE_ENUM_VALUE_MAX ensures the destination subslice is in bounds"
            )]
            bytes[..value.len()].copy_from_slice(value);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "value.len() <= INLINE_ENUM_VALUE_MAX (8) fits in u8"
            )]
            Self::Inline {
                bytes,
                len: value.len() as u8,
            }
        } else {
            Self::Heap(Box::from(value))
        }
    }

    fn from_vec(value: Vec<u8>) -> Self {
        if value.len() <= INLINE_ENUM_VALUE_MAX {
            Self::from_slice(&value)
        } else {
            Self::Heap(value.into_boxed_slice())
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { bytes, len } =>
            {
                #[expect(
                    clippy::indexing_slicing,
                    reason = "len is always at most INLINE_ENUM_VALUE_MAX (8)"
                )]
                &bytes[..usize::from(*len)]
            }
            Self::Heap(bytes) => bytes,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(bytes) => bytes.len(),
        }
    }
}

impl PartialEq for EnumValueBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for EnumValueBytes {}

impl fmt::Debug for EnumValueBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

const INLINE_ENUM_VALUE_MAX: usize = 8;

/// An enumeration whose named values have the stored width of its base datatype.
///
/// [Construction](Self::new) requires a fixed-point base. Decoding retains the stored base,
/// including supported floating-point datatypes. In libhdf5, `H5Tenum_create` requires an integer
/// base (`H5Tenum.c`, HDF5 2.2.0). The libhdf5 message decoder accepts other parent classes
/// when the parent and enumeration sizes agree (`H5O__dtype_decode_helper` in `H5Odtype.c`,
/// HDF5 2.2.0).
///
/// The writer preserves the member names and value bytes. The offset width of each variable-length
/// descriptor in a decoded base must match the destination's offset width. Equality compares the
/// base datatype, size, and members.
///
/// Class 8 of the datatype message is defined in "The Datatype Message" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug)]
pub struct EnumerationType {
    base_type: Box<Datatype>,
    size: NonZeroU32,
    members: Vec<EnumMember>,
    offsets: DatatypeOffsets,
}

impl EnumerationType {
    /// Starts a builder for an enumeration over `base_type`.
    ///
    /// Equivalent to [`EnumTypeBuilder::new`].
    #[must_use]
    pub const fn builder(base_type: FixedPointType) -> EnumTypeBuilder {
        EnumTypeBuilder::new(base_type)
    }

    /// Constructs an enumeration with a fixed-point base.
    ///
    /// Pass each value in the base type's byte order. Preserves the supplied bytes and
    /// member order, and accepts an empty member list.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EnumMemberValueSize`] if a value has a different byte length than
    /// the base type. The error reports the first such member.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{Datatype, DatatypeMemberName, EnumMember, EnumerationType, FixedPointType};
    ///
    /// let base = FixedPointType::u16();
    /// let name = DatatypeMemberName::new("active")?;
    /// let member = EnumMember::new(name, 1_u16.to_le_bytes().to_vec());
    /// let enumeration = EnumerationType::new(base, vec![member])?;
    /// assert_eq!(enumeration.base_type(), &Datatype::FixedPoint(base));
    /// assert_eq!(enumeration.size().get(), 2);
    /// assert_eq!(enumeration.members()[0].name().as_bytes(), b"active");
    /// assert_eq!(enumeration.members()[0].value(), [1, 0]);
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn new(base_type: FixedPointType, members: Vec<EnumMember>) -> Result<Self, FormatError> {
        Self::from_parts(
            Datatype::FixedPoint(base_type),
            base_type.size(),
            members,
            DatatypeOffsets::default(),
        )
    }

    /// Pairs a base with its established size and checks each value against that size.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EnumMemberValueSize`] for the first value whose width differs
    /// from `size`.
    fn from_parts(
        base_type: Datatype,
        size: NonZeroU32,
        mut members: Vec<EnumMember>,
        offsets: DatatypeOffsets,
    ) -> Result<Self, FormatError> {
        if let Some(index) = members
            .iter()
            .position(|member| u32::try_from(member.value.len()) != Ok(size.get()))
        {
            let EnumMember { name, value } = members.swap_remove(index);
            return Err(FormatError::EnumMemberValueSize(
                name,
                size.get(),
                value.len(),
            ));
        }
        Ok(Self {
            base_type: Box::new(base_type),
            size,
            members,
            offsets,
        })
    }

    /// Returns the datatype that describes each member's encoded value.
    pub const fn base_type(&self) -> &Datatype {
        &self.base_type
    }

    /// Returns the stored size of one value in bytes.
    pub const fn size(&self) -> NonZeroU32 {
        self.size
    }

    /// Borrows the members in the order supplied at construction.
    pub fn members(&self) -> &[EnumMember] {
        &self.members
    }
}

impl PartialEq for EnumerationType {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            base_type,
            size,
            members,
            offsets: _,
        } = self;
        *base_type == other.base_type && *size == other.size && *members == other.members
    }
}

impl Eq for EnumerationType {}

/// Constructs an enumeration whose value width matches the base's stored size.
///
/// Pass the expected width of each value in bytes and the offset widths of variable-length
/// descriptors in the base.
///
/// # Errors
///
/// Returns [`FormatError::EnumBaseSizeMismatch`] if `size` differs from the base's stored
/// size, or [`FormatError::EnumMemberValueSize`] for the first value whose width differs from `size`.
///
/// Returns [`FormatError::Internal`] if a descriptor width needed to compute the base size is
/// missing, or [`FormatError::LengthTooLarge`] if an array size exceeds the datatype size field.
pub fn enumeration_from_stored_parts(
    base_type: Datatype,
    size: NonZeroU32,
    offsets: DatatypeOffsets,
    members: Vec<EnumMember>,
) -> Result<EnumerationType, FormatError> {
    let base_size = offsets.stored_size(&base_type)?;
    if base_size != size {
        return Err(FormatError::EnumBaseSizeMismatch {
            size: size.get(),
            base_size: base_size.get(),
        });
    }
    EnumerationType::from_parts(base_type, size, members, offsets)
}

/// Returns the descriptor offset widths recorded when reading the enumeration's base.
///
/// The result is empty for an enumeration created with [`EnumerationType::new`].
pub const fn enumeration_base_offsets(datatype: &EnumerationType) -> DatatypeOffsets {
    datatype.offsets
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{EnumMember, EnumValueBytes, INLINE_ENUM_VALUE_MAX};
    use crate::DatatypeMemberName;

    #[test]
    fn enum_member_stores_up_to_eight_bytes_inline_and_longer_values_on_heap() {
        for len in 0..=INLINE_ENUM_VALUE_MAX {
            let bytes: Vec<u8> = (0..len)
                .map(|index| u8::try_from(index).unwrap() + 1)
                .collect();
            let from_slice = EnumMember::from_bytes(DatatypeMemberName::from(c"v"), &bytes);
            let from_vec = EnumMember::new(DatatypeMemberName::from(c"v"), bytes.clone());
            assert!(matches!(from_slice.value, EnumValueBytes::Inline { .. }));
            assert!(matches!(from_vec.value, EnumValueBytes::Inline { .. }));
            assert_eq!(from_slice.value(), bytes.as_slice());
            assert_eq!(from_vec.value(), bytes.as_slice());
            assert_eq!(from_slice, from_vec);
        }

        for len in [INLINE_ENUM_VALUE_MAX + 1, 16] {
            let bytes: Vec<u8> = (0..len)
                .map(|index| u8::try_from(index).unwrap() + 1)
                .collect();
            let from_slice = EnumMember::from_bytes(DatatypeMemberName::from(c"v"), &bytes);
            let from_vec = EnumMember::new(DatatypeMemberName::from(c"v"), bytes.clone());
            assert!(matches!(from_slice.value, EnumValueBytes::Heap(_)));
            assert!(matches!(from_vec.value, EnumValueBytes::Heap(_)));
            assert_eq!(from_slice.value(), bytes.as_slice());
            assert_eq!(from_vec.value(), bytes.as_slice());
            assert_eq!(from_slice, from_vec);
        }
    }
}
