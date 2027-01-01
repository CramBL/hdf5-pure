use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use super::compound::{self, CompoundType};
use super::compound_member::CompoundMember;
use super::definition::Datatype;
use super::member_name::DatatypeMemberName;
use crate::fallible_alloc;
use crate::{FormatError, OffsetWidth};

/// Builder for constructing HDF5 compound (struct) datatypes.
///
/// Fields are laid out contiguously in insertion order, and the builder computes their offsets.
/// Use [`field`](Self::field) for an arbitrary datatype. The typed helpers
/// [`f64_field`](Self::f64_field), [`f32_field`](Self::f32_field),
/// [`i8_field`](Self::i8_field), [`i16_field`](Self::i16_field), [`i32_field`](Self::i32_field),
/// [`i64_field`](Self::i64_field), [`u8_field`](Self::u8_field), [`u16_field`](Self::u16_field),
/// [`u32_field`](Self::u32_field), and [`u64_field`](Self::u64_field) append a named scalar
/// field. Pass field names as strings or byte slices.
///
/// For an `H5Tinsert`-style layout with explicit offsets and a fixed total size,
/// [`with_size`](Self::with_size) returns an [`ExplicitCompoundTypeBuilder`].
///
/// # Examples
///
/// ```rust
/// use hdf5_pure_core::CompoundTypeBuilder;
///
/// let compound = CompoundTypeBuilder::new()
///     .i32_field("id")
///     .f64_field("value")
///     .build()?;
/// # assert_eq!(compound.size().get(), 12);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct CompoundTypeBuilder {
    fields: Vec<(Vec<u8>, Datatype)>,
    error: Option<FormatError>,
}

impl CompoundTypeBuilder {
    /// Starts a builder with no fields.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fields: Vec::new(),
            error: None,
        }
    }

    /// Starts a builder with an explicit element size and field offsets.
    #[must_use]
    pub const fn with_size(size: NonZeroU32) -> ExplicitCompoundTypeBuilder {
        ExplicitCompoundTypeBuilder {
            size,
            fields: Vec::new(),
            deferred_error: None,
        }
    }

    /// Appends a field whose offset is the sum of the preceding field sizes.
    #[must_use]
    pub fn field(mut self, name: impl AsRef<[u8]>, datatype: impl Into<Datatype>) -> Self {
        if self.error.is_none()
            && let Err(error) = self.push_field(name.as_ref(), datatype.into())
        {
            self.error = Some(error);
        }
        self
    }

    /// Appends an `f64` field.
    #[must_use]
    pub fn f64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::f64())
    }

    /// Appends an `f32` field.
    #[must_use]
    pub fn f32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::f32())
    }

    /// Appends an `i32` field.
    #[must_use]
    pub fn i32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i32())
    }

    /// Appends an `i64` field.
    #[must_use]
    pub fn i64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i64())
    }

    /// Appends a `u8` field.
    #[must_use]
    pub fn u8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u8())
    }

    /// Appends an `i8` field.
    #[must_use]
    pub fn i8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i8())
    }

    /// Appends an `i16` field.
    #[must_use]
    pub fn i16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i16())
    }

    /// Appends a `u16` field.
    #[must_use]
    pub fn u16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u16())
    }

    /// Appends a `u32` field.
    #[must_use]
    pub fn u32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u32())
    }

    /// Appends a `u64` field.
    #[must_use]
    pub fn u64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u64())
    }

    /// Packs the fields in insertion order assuming eight-byte file offsets.
    ///
    /// For a file with a different offset width, use
    /// [`build_for_offset_width`](Self::build_for_offset_width).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EmptyCompoundType`] if there are no fields,
    /// [`FormatError::InvalidCompoundSize`] if the fields pack to zero bytes,
    /// [`FormatError::DuplicateCompoundField`] if two names have the same bytes,
    /// [`FormatError::LengthTooLarge`] if an array field's stored size exceeds [`u32::MAX`],
    /// [`FormatError::ValueTooLargeForRepresentation`] if the total size exceeds [`u32::MAX`] or
    /// the field count exceeds [`u16::MAX`],
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte, or
    /// [`FormatError::AllocationFailed`] if reserving memory fails.
    pub fn build(self) -> Result<CompoundType, FormatError> {
        self.build_for_offset_width(OffsetWidth::Eight)
    }

    /// Packs the fields in insertion order, sizing variable-length descriptors for `offset_width`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EmptyCompoundType`] if there are no fields,
    /// [`FormatError::InvalidCompoundSize`] if the fields pack to zero bytes,
    /// [`FormatError::DuplicateCompoundField`] if two names have the same bytes,
    /// [`FormatError::LengthTooLarge`] if an array field's stored size exceeds [`u32::MAX`],
    /// [`FormatError::ValueTooLargeForRepresentation`] if the total size exceeds [`u32::MAX`] or
    /// the field count exceeds [`u16::MAX`],
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte, or
    /// [`FormatError::AllocationFailed`] if reserving memory fails.
    pub fn build_for_offset_width(
        self,
        offset_width: OffsetWidth,
    ) -> Result<CompoundType, FormatError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.fields.is_empty() {
            return Err(FormatError::EmptyCompoundType);
        }
        let mut offset = 0u64;
        let mut members = fallible_alloc::vec_with_exact_capacity(self.fields.len())?;
        for (name_bytes, datatype) in self.fields {
            let name = DatatypeMemberName::try_from(name_bytes)?;
            let field_size = datatype.stored_size(offset_width)?.get();
            let next_offset = offset.checked_add(u64::from(field_size)).ok_or(
                FormatError::ValueTooLargeForRepresentation {
                    value: u64::MAX,
                    target: "u32",
                },
            )?;
            if u32::try_from(next_offset).is_err() {
                return Err(FormatError::ValueTooLargeForRepresentation {
                    value: next_offset,
                    target: "u32",
                });
            }
            members.push(CompoundMember::new(name, offset, datatype));
            offset = next_offset;
        }
        compound::check_unique_member_names(&members)?;
        let size = u32::try_from(offset).map_err(|_error| {
            FormatError::ValueTooLargeForRepresentation {
                value: offset,
                target: "u32",
            }
        })?;
        let size = NonZeroU32::new(size).ok_or(FormatError::InvalidCompoundSize)?;
        CompoundType::from_checked_parts(size, members)
    }

    fn push_field(&mut self, name: &[u8], datatype: Datatype) -> Result<(), FormatError> {
        let name_bytes = fallible_alloc::copy_slice(name)?;
        fallible_alloc::push_vec(&mut self.fields, (name_bytes, datatype))
    }
}

/// Builder for an HDF5 compound datatype with explicit field offsets and size.
///
/// Each [`field(name, byte_offset, datatype)`](Self::field) (and the typed
/// [`f64_field(name, byte_offset)`](Self::f64_field) and its siblings) places a field at a chosen
/// offset within the fixed total size given to [`CompoundTypeBuilder::with_size`].
/// Pass field names as strings or byte slices, as for [`CompoundTypeBuilder`].
///
/// # Examples
///
/// ```rust
/// use core::num::NonZeroU32;
/// use hdf5_pure_core::CompoundTypeBuilder;
///
/// let compound = CompoundTypeBuilder::with_size(NonZeroU32::new(16).unwrap())
///     .i32_field("id", 0)
///     .f64_field("value", 8)
///     .build()?;
/// # assert_eq!(compound.size().get(), 16);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Debug)]
pub struct ExplicitCompoundTypeBuilder {
    size: NonZeroU32,
    fields: Vec<CompoundMember>,
    deferred_error: Option<FormatError>,
}

impl ExplicitCompoundTypeBuilder {
    /// Adds a field at a byte offset from the start of the compound element.
    #[must_use]
    pub fn field(
        mut self,
        name: impl AsRef<[u8]>,
        byte_offset: u64,
        datatype: impl Into<Datatype>,
    ) -> Self {
        if self.deferred_error.is_some() {
            return self;
        }
        match DatatypeMemberName::new(name).and_then(|name| {
            fallible_alloc::push_vec(
                &mut self.fields,
                CompoundMember::new(name, byte_offset, datatype.into()),
            )
        }) {
            Ok(()) => {}
            Err(error) => self.deferred_error = Some(error),
        }
        self
    }

    /// Adds an `f64` field at an explicit byte offset.
    #[must_use]
    pub fn f64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::f64())
    }

    /// Adds an `f32` field at an explicit byte offset.
    #[must_use]
    pub fn f32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::f32())
    }

    /// Adds an `i32` field at an explicit byte offset.
    #[must_use]
    pub fn i32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i32())
    }

    /// Adds an `i64` field at an explicit byte offset.
    #[must_use]
    pub fn i64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i64())
    }

    /// Adds a `u8` field at an explicit byte offset.
    #[must_use]
    pub fn u8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u8())
    }

    /// Adds an `i8` field at an explicit byte offset.
    #[must_use]
    pub fn i8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i8())
    }

    /// Adds an `i16` field at an explicit byte offset.
    #[must_use]
    pub fn i16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i16())
    }

    /// Adds a `u16` field at an explicit byte offset.
    #[must_use]
    pub fn u16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u16())
    }

    /// Adds a `u32` field at an explicit byte offset.
    #[must_use]
    pub fn u32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u32())
    }

    /// Adds a `u64` field at an explicit byte offset.
    #[must_use]
    pub fn u64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u64())
    }

    /// Orders fields by byte offset and checks that their ranges are disjoint, assuming eight-byte
    /// file offsets.
    ///
    /// For a file with a different offset width, use
    /// [`build_for_offset_width`](Self::build_for_offset_width).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EmptyCompoundType`] if there are no fields,
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte,
    /// [`FormatError::DuplicateCompoundField`] if two names have the same bytes,
    /// [`FormatError::LengthTooLarge`] if an array field's stored size exceeds [`u32::MAX`],
    /// [`FormatError::CompoundFieldOutOfBounds`] if a field extends past the total size,
    /// [`FormatError::CompoundFieldOverlap`] if two fields overlap,
    /// [`FormatError::ValueTooLargeForRepresentation`] if the field count exceeds [`u16::MAX`], or
    /// [`FormatError::AllocationFailed`] if reserving memory fails.
    pub fn build(self) -> Result<CompoundType, FormatError> {
        self.build_for_offset_width(OffsetWidth::Eight)
    }

    /// Orders fields by byte offset and checks that their ranges are disjoint, sizing
    /// variable-length descriptors for `offset_width`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EmptyCompoundType`] if there are no fields,
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte,
    /// [`FormatError::DuplicateCompoundField`] if two names have the same bytes,
    /// [`FormatError::LengthTooLarge`] if an array field's stored size exceeds [`u32::MAX`],
    /// [`FormatError::CompoundFieldOutOfBounds`] if a field extends past the total size,
    /// [`FormatError::CompoundFieldOverlap`] if two fields overlap,
    /// [`FormatError::ValueTooLargeForRepresentation`] if the field count exceeds [`u16::MAX`], or
    /// [`FormatError::AllocationFailed`] if reserving memory fails.
    pub fn build_for_offset_width(
        mut self,
        offset_width: OffsetWidth,
    ) -> Result<CompoundType, FormatError> {
        if self.fields.is_empty() && self.deferred_error.is_none() {
            return Err(FormatError::EmptyCompoundType);
        }

        let mut seen_names = BTreeSet::new();
        for field in &self.fields {
            if !seen_names.insert(field.name().as_bytes()) {
                return Err(FormatError::DuplicateCompoundField(field.name().clone()));
            }
            let field_size = field.datatype().stored_size(offset_width)?.get();
            let end = field.byte_offset().checked_add(u64::from(field_size));
            if end.is_none_or(|end| end > u64::from(self.size.get())) {
                return Err(FormatError::CompoundFieldOutOfBounds {
                    name: field.name().clone(),
                    offset: field.byte_offset(),
                    field_size,
                    compound_size: self.size.get(),
                });
            }
        }
        if let Some(error) = self.deferred_error {
            return Err(error);
        }
        drop(seen_names);

        // Stable on purpose: two fields at one offset are rejected as an overlap
        // just below, and stability preserves declaration order in that error.
        self.fields.sort_by_key(CompoundMember::byte_offset);
        for fields in self.fields.windows(2) {
            let [first, second] = fields else {
                continue;
            };
            let first_end =
                first.byte_offset() + u64::from(first.datatype().stored_size(offset_width)?.get());
            if first_end > second.byte_offset() {
                return Err(FormatError::CompoundFieldOverlap {
                    first: first.name().clone(),
                    second: second.name().clone(),
                });
            }
        }

        CompoundType::from_checked_parts(self.size, self.fields)
    }
}
