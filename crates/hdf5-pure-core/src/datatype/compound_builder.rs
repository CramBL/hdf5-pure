use alloc::vec::Vec;
use core::num::NonZeroU32;

use super::compound::CompoundType;
use super::compound_member::CompoundMember;
use super::definition::Datatype;
use super::member_name::DatatypeMemberName;
use crate::{FormatError, OffsetWidth};

/// Builder for constructing HDF5 compound (struct) datatypes.
///
/// Fields are laid out contiguously in insertion order, and the builder computes their offsets.
/// Use [`field`](Self::field) for an arbitrary datatype. The typed helpers
/// [`f64_field`](Self::f64_field), [`f32_field`](Self::f32_field),
/// [`i8_field`](Self::i8_field), [`i16_field`](Self::i16_field), [`i32_field`](Self::i32_field),
/// [`i64_field`](Self::i64_field), [`u8_field`](Self::u8_field), [`u16_field`](Self::u16_field),
/// [`u32_field`](Self::u32_field) and [`u64_field`](Self::u64_field) add a named scalar field.
/// Pass field names as strings or byte slices.
///
/// For an `H5Tinsert`-style layout with explicit offsets and a fixed total size,
/// [`with_size`](Self::with_size) returns an [`ExplicitCompoundTypeBuilder`] instead.
///
/// # Examples
///
/// ```rust
/// use hdf5_pure_core::CompoundTypeBuilder;
///
/// let dt = CompoundTypeBuilder::new()
///     .i32_field("id")
///     .f64_field("value")
///     .build()?;
/// # assert_eq!(dt.fixed_size().unwrap().get(), 12);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
pub struct CompoundTypeBuilder {
    fields: Vec<(Vec<u8>, Datatype)>,
}

impl CompoundTypeBuilder {
    /// Starts a builder with no fields.
    pub fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Create a compound builder with an explicit total size and field offsets.
    pub fn with_size(size: u32) -> ExplicitCompoundTypeBuilder {
        ExplicitCompoundTypeBuilder {
            size,
            fields: Vec::new(),
            name_error: None,
        }
    }

    /// Appends a field whose offset is the sum of the preceding field sizes.
    pub fn field(mut self, name: impl AsRef<[u8]>, datatype: Datatype) -> Self {
        self.fields.push((name.as_ref().to_vec(), datatype));
        self
    }

    /// Add an f64 field.
    pub fn f64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::f64())
    }

    /// Add an f32 field.
    pub fn f32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::f32())
    }

    /// Add an i32 field.
    pub fn i32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i32())
    }

    /// Add an i64 field.
    pub fn i64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i64())
    }

    /// Add a u8 field.
    pub fn u8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u8())
    }

    /// Add an i8 field.
    pub fn i8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i8())
    }

    /// Add an i16 field.
    pub fn i16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::i16())
    }

    /// Add a u16 field.
    pub fn u16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u16())
    }

    /// Add a u32 field.
    pub fn u32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u32())
    }

    /// Add a u64 field.
    pub fn u64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, Datatype::u64())
    }

    /// Packs the fields in insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::EmptyCompoundType`] if there are no fields,
    /// [`FormatError::InvalidCompoundSize`] if the fields pack to zero bytes, or
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte.
    pub fn build(self) -> Result<Datatype, FormatError> {
        if self.fields.is_empty() {
            return Err(FormatError::EmptyCompoundType);
        }
        let mut offset = 0u64;
        let mut members = Vec::with_capacity(self.fields.len());
        for (name, dt) in self.fields {
            let sz = dt.stored_size(OffsetWidth::Eight)?.get();
            members.push(CompoundMember::new(
                DatatypeMemberName::try_from(name)?,
                offset,
                dt,
            ));
            offset += u64::from(sz);
        }
        let size = u32::try_from(offset).map_err(|_error| {
            FormatError::ValueTooLargeForRepresentation {
                value: offset,
                target: "u32",
            }
        })?;
        let size = NonZeroU32::new(size).ok_or(FormatError::InvalidCompoundSize)?;
        Ok(Datatype::Compound(CompoundType::new(size, members)?))
    }
}

impl Default for CompoundTypeBuilder {
    fn default() -> Self {
        Self::new()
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
/// use hdf5_pure_core::CompoundTypeBuilder;
///
/// let dt = CompoundTypeBuilder::with_size(16)
///     .i32_field("id", 0)
///     .f64_field("value", 8)
///     .build()?;
/// # assert_eq!(dt.fixed_size().unwrap().get(), 16);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
pub struct ExplicitCompoundTypeBuilder {
    size: u32,
    fields: Vec<CompoundMember>,
    name_error: Option<FormatError>,
}

impl ExplicitCompoundTypeBuilder {
    /// Adds a field at a byte offset from the start of the compound element.
    pub fn field(mut self, name: impl AsRef<[u8]>, byte_offset: u64, datatype: Datatype) -> Self {
        if self.name_error.is_some() {
            return self;
        }
        match DatatypeMemberName::new(name) {
            Ok(name) => self
                .fields
                .push(CompoundMember::new(name, byte_offset, datatype)),
            Err(error) => self.name_error = Some(error),
        }
        self
    }

    /// Add an f64 field at an explicit byte offset.
    pub fn f64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::f64())
    }

    /// Add an f32 field at an explicit byte offset.
    pub fn f32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::f32())
    }

    /// Add an i32 field at an explicit byte offset.
    pub fn i32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i32())
    }

    /// Add an i64 field at an explicit byte offset.
    pub fn i64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i64())
    }

    /// Add a u8 field at an explicit byte offset.
    pub fn u8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u8())
    }

    /// Add an i8 field at an explicit byte offset.
    pub fn i8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i8())
    }

    /// Add an i16 field at an explicit byte offset.
    pub fn i16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::i16())
    }

    /// Add a u16 field at an explicit byte offset.
    pub fn u16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u16())
    }

    /// Add a u32 field at an explicit byte offset.
    pub fn u32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u32())
    }

    /// Add a u64 field at an explicit byte offset.
    pub fn u64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, Datatype::u64())
    }

    /// Orders fields by byte offset and checks that their ranges are disjoint.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidCompoundSize`] for a zero total size,
    /// [`FormatError::EmptyCompoundType`] if there are no fields, or
    /// [`FormatError::DatatypeMemberNameContainsNul`] if a name contains a NUL byte.
    /// Returns [`FormatError::DuplicateCompoundField`] if two names have the same bytes,
    /// [`FormatError::CompoundFieldOutOfBounds`] if a field has zero size or exceeds the
    /// total size, or [`FormatError::CompoundFieldOverlap`] if two fields overlap.
    pub fn build(mut self) -> Result<Datatype, FormatError> {
        if self.size == 0 {
            return Err(FormatError::InvalidCompoundSize);
        }
        if self.fields.is_empty() && self.name_error.is_none() {
            return Err(FormatError::EmptyCompoundType);
        }

        for (index, field) in self.fields.iter().enumerate() {
            if self
                .fields
                .get(..index)
                .into_iter()
                .flatten()
                .any(|earlier| earlier.name() == field.name())
            {
                return Err(FormatError::DuplicateCompoundField(field.name().clone()));
            }
            let field_size = field.datatype().stored_size(OffsetWidth::Eight)?.get();
            let end = field.byte_offset().checked_add(u64::from(field_size));
            if end.is_none_or(|end| end > u64::from(self.size)) {
                return Err(FormatError::CompoundFieldOutOfBounds {
                    name: field.name().clone(),
                    offset: field.byte_offset(),
                    field_size,
                    compound_size: self.size,
                });
            }
        }
        if let Some(error) = self.name_error {
            return Err(error);
        }

        // Stable on purpose: two fields at one offset are rejected as an overlap
        // just below, and stability preserves declaration order in that error.
        self.fields.sort_by_key(CompoundMember::byte_offset);
        for fields in self.fields.windows(2) {
            let [first, second] = fields else {
                continue;
            };
            let first_end = first.byte_offset()
                + u64::from(first.datatype().stored_size(OffsetWidth::Eight)?.get());
            if first_end > second.byte_offset() {
                return Err(FormatError::CompoundFieldOverlap {
                    first: first.name().clone(),
                    second: second.name().clone(),
                });
            }
        }

        let size = NonZeroU32::new(self.size).ok_or(FormatError::InvalidCompoundSize)?;
        Ok(Datatype::Compound(CompoundType::new(size, self.fields)?))
    }
}
