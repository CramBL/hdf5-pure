//! Builder types for HDF5 datatypes, attributes, datasets, and groups.
//!
//! Extracted from `file_writer.rs` to keep modules under the line limit.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use core::slice;

use core::num::{NonZeroU16, NonZeroU32, NonZeroUsize};

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FillTime;
use hdf5_pure_data::__private::{self as data, ComplexComponent, PrimitiveBytes};
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::GLOBAL_HEAP_MAX_OBJECTS;
use hdf5_pure_format::__private::GLOBAL_HEAP_MIN_COLLECTION_SIZE;
use hdf5_pure_format::__private::GlobalHeapCollectionWriter;
use hdf5_pure_format::__private::VariableLengthDescriptor;

use crate::CompoundType;
use crate::DeflateLevel;
use crate::LinkPhaseChange;
use crate::VariableLengthType;
use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::attribute::AttributeMessage;
use crate::chunked_write::{ChunkMeta, ChunkOptions, ChunkProvider, FilterKind, StorageAllocation};
use crate::convert::Narrow;
use crate::data_layout::ChunkedLayoutFlags;
use crate::dataset_request::StagedFill;
use crate::dataspace::MaxExtent;
use crate::datatype::CharacterSet;
use crate::datatype::CompoundMember;
use crate::datatype::Datatype;
use crate::datatype::StringPadding;
use crate::datatype::byte_order::DatatypeByteOrder;
use crate::error::FormatError;
use crate::filter_pipeline::RetainedFilterPipeline;
use crate::object_path::LinkName;
use crate::object_path::LinkNameBuf;
use crate::object_path::ObjectPathBuf;
use crate::object_path::ObjectTarget;
use crate::scaleoffset::ScaleOffset;
use crate::shared_message::DatatypeLocation;
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;
use crate::{DatatypeMemberName, EnumMember, EnumerationType, FixedPointType, FloatingPointType};

#[cfg(feature = "ndarray")]
mod ndarray;
#[cfg(feature = "std")]
mod producer;
mod zfp;

#[cfg(feature = "std")]
pub(crate) use self::producer::{ContiguousProductionPlan, ProducedPayload};
#[cfg(feature = "std")]
pub use self::producer::{DatasetBlock, DatasetDataProducer};

pub fn make_f64_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    ))
}

pub fn make_f32_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    ))
}

pub fn make_i32_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::i32())
}

pub fn make_i64_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::i64())
}

pub fn make_u8_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::u8())
}

pub fn make_i8_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::i8())
}

pub fn make_i16_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::i16())
}

pub fn make_u16_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::u16())
}

pub fn make_u32_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::u32())
}

pub fn make_u64_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::u64())
}

pub fn make_object_reference_type() -> Datatype {
    Datatype::Reference {
        size: 8,
        ref_type: crate::datatype::ReferenceType::Object,
    }
}

/// Constructs a null-terminated variable-length string datatype.
///
/// The parent datatype is an unsigned one-byte integer in little-endian byte order.
pub fn make_vlen_string_type(charset: CharacterSet) -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        charset,
    ))
}

// ---- Compound / Enum type builders ----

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
/// use hdf5_pure::CompoundTypeBuilder;
///
/// let dt = CompoundTypeBuilder::new()
///     .i32_field("id")
///     .f64_field("value")
///     .build()?;
/// # assert_eq!(dt.type_size(), 12);
/// # Ok::<(), hdf5_pure::FormatError>(())
/// ```
pub struct CompoundTypeBuilder {
    fields: Vec<(Vec<u8>, Datatype)>,
}

impl CompoundTypeBuilder {
    /// Starts a builder with no fields.
    pub fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Appends a field whose offset is the sum of the preceding field sizes.
    pub fn field(mut self, name: impl AsRef<[u8]>, datatype: Datatype) -> Self {
        self.fields.push((name.as_ref().to_vec(), datatype));
        self
    }

    /// Add an f64 field.
    pub fn f64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_f64_type())
    }
    /// Add an f32 field.
    pub fn f32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_f32_type())
    }
    /// Add an i32 field.
    pub fn i32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_i32_type())
    }
    /// Add an i64 field.
    pub fn i64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_i64_type())
    }
    /// Add a u8 field.
    pub fn u8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_u8_type())
    }
    /// Add an i8 field.
    pub fn i8_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_i8_type())
    }
    /// Add an i16 field.
    pub fn i16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_i16_type())
    }
    /// Add a u16 field.
    pub fn u16_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_u16_type())
    }
    /// Add a u32 field.
    pub fn u32_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_u32_type())
    }
    /// Add a u64 field.
    pub fn u64_field(self, name: impl AsRef<[u8]>) -> Self {
        self.field(name, make_u64_type())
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
            let sz = dt.type_size();
            members.push(CompoundMember::new(
                DatatypeMemberName::try_from(name)?,
                offset,
                dt,
            ));
            offset += sz as u64;
        }
        if offset == 0 {
            return Err(FormatError::InvalidCompoundSize);
        }
        Ok(Datatype::Compound {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "accumulated compound size is stored in the 4-byte datatype size field"
            )]
            size: offset as u32,
            members,
        })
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
/// use hdf5_pure::CompoundTypeBuilder;
///
/// let dt = CompoundTypeBuilder::with_size(16)
///     .i32_field("id", 0)
///     .f64_field("value", 8)
///     .build()?;
/// # assert_eq!(dt.type_size(), 16);
/// # Ok::<(), hdf5_pure::FormatError>(())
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
        self.field(name, byte_offset, make_f64_type())
    }

    /// Add an f32 field at an explicit byte offset.
    pub fn f32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_f32_type())
    }

    /// Add an i32 field at an explicit byte offset.
    pub fn i32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_i32_type())
    }

    /// Add an i64 field at an explicit byte offset.
    pub fn i64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_i64_type())
    }

    /// Add a u8 field at an explicit byte offset.
    pub fn u8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_u8_type())
    }

    /// Add an i8 field at an explicit byte offset.
    pub fn i8_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_i8_type())
    }

    /// Add an i16 field at an explicit byte offset.
    pub fn i16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_i16_type())
    }

    /// Add a u16 field at an explicit byte offset.
    pub fn u16_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_u16_type())
    }

    /// Add a u32 field at an explicit byte offset.
    pub fn u32_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_u32_type())
    }

    /// Add a u64 field at an explicit byte offset.
    pub fn u64_field(self, name: impl AsRef<[u8]>, byte_offset: u64) -> Self {
        self.field(name, byte_offset, make_u64_type())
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
    pub fn build(mut self) -> Result<Datatype, crate::error::FormatError> {
        use crate::error::FormatError;

        if self.size == 0 {
            return Err(FormatError::InvalidCompoundSize);
        }
        if self.fields.is_empty() && self.name_error.is_none() {
            return Err(FormatError::EmptyCompoundType);
        }

        for (index, field) in self.fields.iter().enumerate() {
            if self.fields[..index]
                .iter()
                .any(|earlier| earlier.name == field.name)
            {
                return Err(FormatError::DuplicateCompoundField(field.name.clone()));
            }
            let field_size = field.datatype.type_size();
            let end = field.byte_offset.checked_add(u64::from(field_size));
            if field_size == 0 || end.is_none_or(|end| end > u64::from(self.size)) {
                return Err(FormatError::CompoundFieldOutOfBounds {
                    name: field.name.clone(),
                    offset: field.byte_offset,
                    field_size,
                    compound_size: self.size,
                });
            }
        }
        if let Some(error) = self.name_error {
            return Err(error);
        }

        // Stable on purpose: two fields at one offset are rejected as an overlap
        // just below, and stability is what makes that error name them in
        // declaration order rather than an arbitrary one.
        self.fields.sort_by_key(|field| field.byte_offset);
        for fields in self.fields.windows(2) {
            let first_end = fields[0].byte_offset + u64::from(fields[0].datatype.type_size());
            if first_end > fields[1].byte_offset {
                return Err(FormatError::CompoundFieldOverlap {
                    first: fields[0].name.clone(),
                    second: fields[1].name.clone(),
                });
            }
        }

        Ok(Datatype::Compound {
            size: self.size,
            members: self.fields,
        })
    }
}

impl CompoundTypeBuilder {
    /// Create a compound builder with an explicit total size and field offsets.
    pub fn with_size(size: u32) -> ExplicitCompoundTypeBuilder {
        ExplicitCompoundTypeBuilder {
            size,
            fields: Vec::new(),
            name_error: None,
        }
    }
}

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
/// use hdf5_pure::EnumTypeBuilder;
///
/// let dt = EnumTypeBuilder::i32_based()
///     .value("Red", 0)
///     .value("Green", 1)
///     .value("Blue", 2)
///     .build()?;
/// # assert_eq!(dt.type_size(), 4);
/// # Ok::<(), hdf5_pure::FormatError>(())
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
        Self::with_base(make_i32_type())
    }

    /// Create a new enum builder with u8 base type.
    pub fn u8_based() -> Self {
        Self::with_base(make_u8_type())
    }

    /// Creates an enum builder with a fixed-point base, such as
    /// [`make_u16_type`] or [`make_i64_type`].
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
        let width = size.to_usize()?;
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
        // Every `i64` fits eight signed bytes; an unsigned eight-byte base needs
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

/// One attribute specification per staged name, in first insertion order.
#[derive(Default)]
pub(crate) struct AttributeSpecs {
    entries: Vec<(String, AttrSpec)>,
    indices: BTreeMap<String, usize>,
}

impl AttributeSpecs {
    /// Replaces a complete specification at its first insertion position or appends a new name.
    pub(crate) fn insert(&mut self, name: String, spec: AttrSpec) {
        if let Some(&index) = self.indices.get(&name) {
            // Each index is the vector length before its entry is appended.
            // Entries are never removed.
            self.entries[index].1 = spec;
        } else {
            self.indices.insert(name.clone(), self.entries.len());
            self.entries.push((name, spec));
        }
    }

    /// Copies committed datatype targets with their attribute indices, in insertion order.
    pub(crate) fn committed_datatype_targets(&self) -> Vec<(usize, ObjectTarget)> {
        self.iter()
            .enumerate()
            .filter_map(|(index, (_, spec))| {
                spec.committed_datatype_target()
                    .map(|target| (index, target.clone()))
            })
            .collect()
    }

    /// Iterates over the index and strings of each variable-length string attribute, in first
    /// insertion order.
    pub(crate) fn var_len_strings(&self) -> impl Iterator<Item = (usize, &[String])> {
        self.iter()
            .enumerate()
            .filter_map(|(index, (_, spec))| Some((index, spec.var_len_strings()?)))
    }

    /// Iterates in first insertion order.
    pub(crate) fn iter(&self) -> slice::Iter<'_, (String, AttrSpec)> {
        self.entries.iter()
    }

    /// Returns the number of distinct staged names.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

impl<'a> IntoIterator for &'a AttributeSpecs {
    type Item = &'a (String, AttrSpec);
    type IntoIter = slice::Iter<'a, (String, AttrSpec)>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// ---- Attribute helper ----

/// How a builder holds one attribute until the writer turns it into bytes.
///
/// Most callers describe an attribute by *value* and let the writer choose an
/// encoding for it — that is [`Value`](AttrSpec::Value), and the encoding it
/// gets is whatever [`build_attr_message`] picks for the variant.
///
/// [`Verbatim`](AttrSpec::Verbatim) carries an already-encoded message instead,
/// so the datatype, dataspace and element bytes reach the file exactly as
/// given. Repack uses it to copy an attribute across without routing it through
/// [`AttrValue`], which is a decoded view and cannot express a byte order, a
/// sub-width precision, a rank above one, or a string's padding — every one of
/// which the value path would therefore rewrite (see [`AttrValue`]'s docs on
/// what a decode does not recover).
///
/// The element bytes are copied as-is, so a verbatim message is only correct for
/// a datatype whose bytes mean the same thing in another file: anything holding
/// a global-heap reference or an object address must not take this path, since
/// those addresses point into the *source*. Repack decides that with
/// `attr_bytes_are_position_independent`.
pub(crate) enum AttrSpec {
    /// A decoded value whose attribute refers to a committed datatype.
    CommittedValue {
        value: AttrValue,
        target: ObjectTarget,
    },
    /// A decoded value the writer encodes with [`build_attr_message`].
    Value(AttrValue),
    /// An already-encoded message, written as given except for its datatype location.
    Verbatim {
        message: AttributeMessage,
        /// The committed datatype target for the written message, or `None` to keep the datatype
        /// location of `message`.
        committed_datatype_target: Option<ObjectTarget>,
    },
    /// A message whose datatype and dataspace are given, but whose element bytes
    /// are global-heap references the writer builds and patches from `strings`.
    ///
    /// This is the middle ground a variable-length string attribute needs. Its
    /// datatype and dataspace *can* travel — they say "variable-length UTF-8",
    /// or "scalar" — while its element bytes cannot, because they address the
    /// source file's heap. `Verbatim` would carry a dangling address across, and
    /// `Value` would re-render the datatype from whichever variant the decode
    /// chose, losing a rank above one, a padding rule other than `NULLTERM`, and
    /// the arity of a scalar in MATLAB's sequence shape. Neither alone is
    /// faithful.
    ///
    /// `message.raw_data` must already be [`data::vl_string_reference_bytes`] over the
    /// same `strings`, so the placeholder count matches the heap objects the
    /// writer will place.
    VerbatimVarLen {
        message: AttributeMessage,
        strings: Vec<String>,
        /// The committed datatype target, as in [`Verbatim`](AttrSpec::Verbatim).
        committed_datatype_target: Option<ObjectTarget>,
    },
}

impl AttrSpec {
    /// Encodes a decoded value or copies an already-encoded attribute message.
    ///
    /// A copy with a committed datatype target refers to the undefined address, which the writer
    /// replaces after placing that datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length string
    /// exceeds [`u32::MAX`] bytes.
    pub(crate) fn to_message(&self, name: &str) -> Result<AttributeMessage, FormatError> {
        match self {
            Self::CommittedValue { value, .. } => {
                let mut message = build_attr_message(name, value)?;
                message.datatype_location = DatatypeLocation::Committed(StoredAddress::ZERO);
                Ok(message)
            }
            Self::Value(v) => build_attr_message(name, v),
            Self::Verbatim {
                message,
                committed_datatype_target,
            }
            | Self::VerbatimVarLen {
                message,
                committed_datatype_target,
                ..
            } => {
                let mut message = message.clone();
                if committed_datatype_target.is_some() {
                    message.datatype_location = DatatypeLocation::Committed(StoredAddress::ZERO);
                }
                Ok(message)
            }
        }
    }

    /// Returns the committed datatype target, or `None` if the message keeps its own datatype
    /// location.
    pub(crate) fn committed_datatype_target(&self) -> Option<&ObjectTarget> {
        match self {
            Self::CommittedValue { target, .. } => Some(target),
            Self::Value(_) => None,
            Self::Verbatim {
                committed_datatype_target,
                ..
            }
            | Self::VerbatimVarLen {
                committed_datatype_target,
                ..
            } => committed_datatype_target.as_ref(),
        }
    }

    /// The variable-length strings whose global-heap collections the writer must
    /// build and patch, or `None` when the attribute needs no heap.
    pub(crate) fn var_len_strings(&self) -> Option<&[String]> {
        match self {
            Self::CommittedValue { value, .. } | Self::Value(value) => {
                core_private::attr_var_len_strings(value)
            }
            Self::VerbatimVarLen { strings, .. } => Some(strings),
            Self::Verbatim { .. } => None,
        }
    }
}

/// Encodes a fixed-width string as a scalar [`AttributeMessage`].
#[cfg(feature = "provenance")]
pub(crate) fn fixed_string_scalar_attr(
    name: &str,
    value: &str,
    width: Option<NonZeroU32>,
    charset: CharacterSet,
) -> AttributeMessage {
    let encoded = data::encode_fixed_string_scalar(value, width, charset);
    AttributeMessage {
        name: name.to_string(),
        datatype: encoded.datatype,
        dataspace: encoded.dataspace,
        raw_data: encoded.raw_data,
        datatype_location: DatatypeLocation::Inline,
    }
}

/// Encodes an attribute value with its datatype and dataspace.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length string exceeds
/// [`u32::MAX`] bytes.
pub(crate) fn build_attr_message(
    name: &str,
    value: &AttrValue,
) -> Result<AttributeMessage, FormatError> {
    let encoded = data::encode_attr_value(value)?;
    Ok(AttributeMessage {
        name: name.to_string(),
        datatype: encoded.datatype,
        dataspace: encoded.dataspace,
        raw_data: encoded.raw_data,
        datatype_location: DatatypeLocation::Inline,
    })
}

/// Builds global heap collections for strings with eight-byte length fields.
///
/// # Errors
///
/// Returns the errors of [`build_global_heap_collections_from_bytes`].
pub(crate) fn build_global_heap_collections(
    strings: &[String],
) -> Result<Vec<Vec<u8>>, FormatError> {
    let objects: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
    build_global_heap_collections_from_bytes(&objects)
}

/// Builds global heap collections for raw byte objects with eight-byte length fields.
///
/// Preserves object order and bytes, including embedded NULs and non-UTF-8 payloads.
///
/// Objects are packed [`GLOBAL_HEAP_MAX_OBJECTS`] to a collection, so object `n` lives
/// in collection `n / GLOBAL_HEAP_MAX_OBJECTS` at 1-based index
/// `n % GLOBAL_HEAP_MAX_OBJECTS + 1`. [`patch_vl_refs_masked_with_width`] and
/// [`patch_vl_refs_with_width`] resolve references with that same rule, and
/// [`stage_vl_elements`] and [`build_attr_message`] write the matching indices.
///
/// # Errors
///
/// Returns the errors of [`build_global_heap_collections_with_width`] at the eight-byte width.
pub(crate) fn build_global_heap_collections_from_bytes(
    objects: &[&[u8]],
) -> Result<Vec<Vec<u8>>, FormatError> {
    build_global_heap_collections_with_width(objects, LengthWidth::Eight)
}

/// Builds collections in object order with `length_width`-byte length fields.
///
/// Splits objects at [`GLOBAL_HEAP_MAX_OBJECTS`] per collection.
///
/// # Errors
///
/// Returns [`FormatError::LengthTooLarge`] if a padded collection exceeds `length_width`,
/// [`FormatError::OffsetOverflow`] if collection geometry exceeds [`u64::MAX`],
/// [`FormatError::ValueTooLargeForPlatform`] if a collection exceeds the target's [`usize`]
/// range, or [`FormatError::AllocationFailed`] if reserving a collection buffer fails.
fn build_global_heap_collections_with_width(
    objects: &[&[u8]],
    length_width: LengthWidth,
) -> Result<Vec<Vec<u8>>, FormatError> {
    let mut collections = Vec::with_capacity(objects.len().div_ceil(GLOBAL_HEAP_MAX_OBJECTS));
    for objects in objects.chunks(GLOBAL_HEAP_MAX_OBJECTS) {
        collections.push(
            hdf5_pure_format::__private::encode_global_heap_collection(length_width, objects)
                .map_err(FormatError::from)?,
        );
    }
    Ok(collections)
}

/// A single element of a VL-string dataset being written: either a null
/// reference (no heap object) or a heap object carrying these exact bytes.
///
/// The two are distinct in the HDF5 model: a null reference reads back as a
/// null/empty element with no heap object, whereas a zero-length heap object
/// reads back as an empty string `""`. Carrying both lets a faithful rewrite
/// reproduce the source byte-for-byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VlStringElement {
    /// A null reference: length 0, undefined heap address, no heap object.
    Null,
    /// A heap object holding these exact bytes (possibly empty).
    Bytes(Vec<u8>),
}

/// 16-byte size of a single VL global-heap reference (offset_size = 8):
/// length(4) + collection address(8) + object index(4).
pub(crate) const VL_REF_SIZE: usize = 16;

/// Staged variable-length dataset/attribute element data: the element bytes
/// (carrying VL references with placeholder heap addresses) plus the global heap
/// collections holding the non-null elements' bytes.
///
/// The non-null elements' bytes become heap objects in order, packed
/// [`GLOBAL_HEAP_MAX_OBJECTS`] to a collection, and each reference stores its
/// object's 1-based index within its own collection — matching
/// [`build_global_heap_collections_from_bytes`]. Null elements carry a zero
/// address and object index 0, and are never patched so they read back as null.
/// The element bytes this accompanies are returned beside it rather than held
/// here: they are the dataset's data, and the builder's `data` field is where
/// they live. Carrying them in both places cost a copy of every reference in the
/// dataset for a field nothing read afterwards (issue #228).
///
/// `Clone` is for the overwrite path, whose plan is built from a *borrowed*
/// staged edit: the staged set has to survive a refused commit intact (issue
/// #316), so the plan cannot move the staging out of it. The copy is of the
/// heap collections — the string bytes themselves, not the fixed-width element
/// references beside them — and is made once per staged variable-length
/// overwrite.
#[derive(Clone)]
pub(crate) struct VlStringStaging {
    /// The serialized global heap collections holding the non-null objects, in
    /// the order their objects appear. Empty when there are no such objects.
    pub collections: Vec<Vec<u8>>,
    /// Byte offset within the element bytes of each reference that names a heap
    /// object and so needs its address patched once the collections are placed,
    /// in the same order as those objects. Null references are absent: their
    /// address must stay zero so they read back as null.
    pub patch_offsets: Vec<usize>,
}

/// Stages references and global-heap collections for variable-length element payloads.
///
/// `element_size` is 1 for strings and the base-type element size for sequences. Each reference
/// stores the payload's byte length divided by `element_size`, while the heap object stores the
/// complete payload.
///
/// # Errors
///
/// Returns the errors of [`stage_vl_payloads`] for an excessive base-element count, buffer
/// reservation failure, or collection geometry that exceeds its encoded or host width.
pub(crate) fn stage_vl_elements(
    elements: &[VlStringElement],
    element_size: NonZeroUsize,
) -> Result<(Vec<u8>, VlStringStaging), FormatError> {
    stage_vl_payloads(
        elements.iter().map(|e| match e {
            VlStringElement::Null => None,
            VlStringElement::Bytes(bytes) => Some(bytes.as_slice()),
        }),
        element_size,
    )
}

/// Stages references and global-heap collections from borrowed payloads.
///
/// Uses the reference layout described by [`data::vl_string_reference_bytes`] and the base-element
/// counts described by [`stage_vl_elements`]. The writer copies each payload into its heap
/// collection without an intermediate owned element.
///
/// # Errors
///
/// Returns the errors of [`stage_vl_payloads_with_widths`] at eight-byte address and length widths.
pub(crate) fn stage_vl_payloads<'a>(
    payloads: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    element_size: NonZeroUsize,
) -> Result<(Vec<u8>, VlStringStaging), FormatError> {
    stage_vl_payloads_with_widths(
        payloads,
        element_size,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
}

/// Stages variable-length references and heap collections at independent file widths.
///
/// References store a four-byte base-element count, a `widths.offsets`-byte heap address, and a
/// four-byte object index. Heap collection lengths use `widths.lengths`. Payload byte counts
/// are divided by `element_size` to obtain base-element counts. Null payloads have zero counts,
/// addresses, and indexes, and are omitted from the heap collections.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a base-element count exceeds
/// [`u32::MAX`], [`FormatError::OffsetOverflow`] if the reference byte count exceeds [`usize`], or
/// [`FormatError::AllocationFailed`] if reserving the reference buffer fails. Returns the errors
/// of [`build_global_heap_collections_with_width`] for collection encoding failures.
pub(crate) fn stage_vl_payloads_with_widths<'a>(
    payloads: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    element_size: NonZeroUsize,
    widths: FormatWidths,
) -> Result<(Vec<u8>, VlStringStaging), FormatError> {
    // Collect the non-null payloads in order; their positions become the heap
    // object indices, 1-based within each collection.
    let count = payloads.len();
    let mut objects: Vec<&[u8]> = Vec::new();
    let reference_size = VariableLengthDescriptor::serialized_size(widths.offsets);
    let capacity = count
        .checked_mul(reference_size)
        .ok_or(FormatError::OffsetOverflow {
            offset: count as u64,
            length: reference_size as u64,
        })?;
    let mut refs = Vec::new();
    refs.try_reserve_exact(capacity)
        .map_err(|source| FormatError::AllocationFailed {
            values: capacity,
            source,
        })?;
    let mut patch_offsets = Vec::with_capacity(count);
    let mut encoded = [0; VL_REF_SIZE];
    for element in payloads {
        let descriptor = match element {
            None => {
                // `H5VL__native_blob_specific` (`H5VLnative_blob.c`, HDF5 2.2.0) tests `addr == 0`
                // for `H5VL_BLOB_ISNULL`, not the all-ones undefined address.
                VariableLengthDescriptor::new(widths.offsets, 0, StoredAddress::new(0), 0)?
            }
            Some(bytes) => {
                patch_offsets.push(refs.len());
                let index = objects.len() % GLOBAL_HEAP_MAX_OBJECTS + 1;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "1-based heap object index is bounded by GLOBAL_HEAP_MAX_OBJECTS (u16::MAX)"
                )]
                let descriptor = VariableLengthDescriptor::new(
                    widths.offsets,
                    vl_element_count((bytes.len() / element_size).to_u64())?,
                    StoredAddress::new(0),
                    index as u32,
                )?;
                objects.push(bytes);
                descriptor
            }
        };
        let written = descriptor.encode_into(&mut encoded)?;
        refs.extend_from_slice(&encoded[..written]);
    }
    // A dataset of only null elements (or an empty dataset) references no heap
    // object, so it gets no collection at all — there is nothing to patch and a
    // 4096-byte empty GCOL would be dead weight.
    Ok((
        refs,
        VlStringStaging {
            collections: build_global_heap_collections_with_width(&objects, widths.lengths)?,
            patch_offsets,
        },
    ))
}

/// Converts a variable-length element count to its four-byte representation.
///
/// libhdf5 encodes this count in `H5T__vlen_disk_write` (`H5Tvlen.c`, HDF5 1.14.6).
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if `count` exceeds [`u32::MAX`].
fn vl_element_count(count: u64) -> Result<u32, FormatError> {
    count.narrow()
}

/// Stages the global-heap collections for a dataset whose datatype merely
/// *contains* variable-length members — a compound with a VL member, or an array
/// of such compounds — rather than being variable-length itself.
///
/// `raw` is the dataset's element bytes as read from the source, and `offsets`
/// gives the byte offset of every embedded VL reference within `raw`, in the same
/// order as `elements`. Each reference is rewritten in place: a null element is
/// zeroed outright, and a heap-backed one keeps the source's `length` field while
/// gaining the destination's object index. The addresses stay at zero until
/// [`patch_vl_refs_masked_with_width`] fills them in, exactly as for a top-level VL dataset.
///
/// # Errors
///
/// Returns the errors of [`build_global_heap_collections_from_bytes`] for collection encoding
/// failures.
pub(crate) fn stage_embedded_vl_elements(
    mut raw: Vec<u8>,
    offsets: &[usize],
    elements: &[VlStringElement],
) -> Result<(Vec<u8>, VlStringStaging), FormatError> {
    debug_assert_eq!(
        offsets.len(),
        elements.len(),
        "one staged payload per embedded variable-length reference"
    );
    let mut objects: Vec<&[u8]> = Vec::new();
    let mut patch_offsets = Vec::with_capacity(elements.len());
    for (&offset, element) in offsets.iter().zip(elements) {
        let slot = &mut raw[offset..offset + VL_REF_SIZE];
        let descriptor = match element {
            VlStringElement::Null => {
                VariableLengthDescriptor::new(OffsetWidth::Eight, 0, StoredAddress::new(0), 0)?
            }
            VlStringElement::Bytes(bytes) => {
                patch_offsets.push(offset);
                let source = VariableLengthDescriptor::decode_frame(slot, OffsetWidth::Eight)?;
                let index = objects.len() % GLOBAL_HEAP_MAX_OBJECTS + 1;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "1-based heap object index is bounded by GLOBAL_HEAP_MAX_OBJECTS (u16::MAX)"
                )]
                let descriptor = VariableLengthDescriptor::new(
                    OffsetWidth::Eight,
                    source.element_count(),
                    StoredAddress::new(0),
                    index as u32,
                )?;
                objects.push(bytes);
                descriptor
            }
        };
        descriptor.encode_into(slot)?;
    }
    Ok((
        raw,
        VlStringStaging {
            collections: build_global_heap_collections_from_bytes(&objects)?,
            patch_offsets,
        },
    ))
}

/// Writes placed collection addresses into consecutive variable-length references at `offsets`.
///
/// Collection order and object boundaries follow [`build_global_heap_collections_from_bytes`].
///
/// # Errors
///
/// Returns [`FormatError::DataSizeMismatch`] if `raw` is not a whole number of references, or
/// [`FormatError::Internal`] if a collection address is absent. Propagates defined-address and
/// buffer-range errors. Earlier patches remain written if a later patch fails.
pub(crate) fn patch_vl_refs_with_width(
    offsets: OffsetWidth,
    raw: &mut [u8],
    addresses: &[u64],
) -> Result<(), FormatError> {
    let reference_size = VariableLengthDescriptor::serialized_size(offsets);
    if !raw.len().is_multiple_of(reference_size) {
        return Err(FormatError::DataSizeMismatch {
            expected: reference_size,
            actual: raw.len(),
        });
    }
    for index in 0..raw.len() / reference_size {
        let address = addresses
            .get(index / GLOBAL_HEAP_MAX_OBJECTS)
            .ok_or_else(|| {
                FormatError::Internal("a variable-length collection address is absent".into())
            })?;
        hdf5_pure_format::__private::write_defined_stored_address_at(
            raw,
            index * reference_size + VL_COUNT_SIZE,
            StoredAddress::new(*address),
            offsets,
        )?;
    }
    Ok(())
}

/// Writes placed heap addresses into selected variable-length references at `offsets`.
///
/// The entries of `patches` identify reference starts in `raw`, in heap-object order.
/// Collection boundaries follow [`build_global_heap_collections_from_bytes`].
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if a collection address is absent, or
/// [`FormatError::OffsetOverflow`] if a patch position exceeds [`usize::MAX`]. Propagates
/// defined-address and buffer-range errors. Earlier patches remain written if a later patch fails.
pub(crate) fn patch_vl_refs_masked_with_width(
    offsets: OffsetWidth,
    raw: &mut [u8],
    patches: &[usize],
    addresses: &[u64],
) -> Result<(), FormatError> {
    for (ordinal, &offset) in patches.iter().enumerate() {
        let address = addresses
            .get(ordinal / GLOBAL_HEAP_MAX_OBJECTS)
            .ok_or_else(|| {
                FormatError::Internal("a variable-length collection address is absent".into())
            })?;
        let address_at = offset
            .checked_add(VL_COUNT_SIZE)
            .ok_or(FormatError::OffsetOverflow {
                offset: offset as u64,
                length: VL_COUNT_SIZE as u64,
            })?;
        hdf5_pure_format::__private::write_defined_stored_address_at(
            raw,
            address_at,
            StoredAddress::new(*address),
            offsets,
        )?;
    }
    Ok(())
}

/// Where an object of a set of global heap collections is: the position of its collection in the
/// set, and its 1-based index in that collection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeapLocation {
    pub(crate) collection: usize,
    pub(crate) index: NonZeroU16,
}

/// Global heap collections that the strings of several attributes share.
///
/// [`add`](Self::add) puts each string in the newest collection, and starts another once the
/// string does not fit the newest's [`GLOBAL_HEAP_MIN_COLLECTION_SIZE`] bytes. libhdf5 writes
/// collections of that size, so a reader that walks a collection to find one string reads no more
/// than it reads in a file libhdf5 writes, however many attributes share the collections.
pub(crate) struct SharedHeapCollections {
    /// The encoded collections before the newest.
    full: Vec<Vec<u8>>,
    /// The collection [`add`](Self::add) puts strings in, absent before the first string.
    newest: Option<GlobalHeapCollectionWriter>,
}

impl SharedHeapCollections {
    pub(crate) fn new() -> Self {
        Self {
            full: Vec::new(),
            newest: None,
        }
    }

    /// Adds `object` and returns where it is.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlobalHeapCollectionWriter::push`] and
    /// [`GlobalHeapCollectionWriter::finish`].
    pub(crate) fn add(&mut self, object: &[u8]) -> Result<HeapLocation, FormatError> {
        if let Some(newest) = &mut self.newest {
            if let Some(index) = newest.push(object)? {
                return Ok(HeapLocation {
                    collection: self.full.len(),
                    index,
                });
            }
        }
        let mut newest = Self::collection();
        let index = newest.push(object)?.ok_or_else(|| {
            FormatError::Internal("an empty global heap collection rejected an object".into())
        })?;
        if let Some(full) = self.newest.replace(newest) {
            self.full.push(full.finish()?);
        }
        Ok(HeapLocation {
            collection: self.full.len(),
            index,
        })
    }

    /// Returns the encoded collections, in the order of [`HeapLocation::collection`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlobalHeapCollectionWriter::finish`].
    pub(crate) fn finish(self) -> Result<Vec<Vec<u8>>, FormatError> {
        let Self { mut full, newest } = self;
        if let Some(newest) = newest {
            full.push(newest.finish()?);
        }
        Ok(full)
    }

    fn collection() -> GlobalHeapCollectionWriter {
        GlobalHeapCollectionWriter::new(
            LengthWidth::Eight,
            GLOBAL_HEAP_MIN_COLLECTION_SIZE.to_u64(),
        )
    }
}

/// Points each variable-length reference in `raw` at the object at the same position of
/// `locations`, whose collections are at `addresses`.
///
/// Each reference is a four-byte count, an `offsets`-wide collection address and a four-byte
/// object index.
///
/// # Errors
///
/// Returns [`FormatError::DataSizeMismatch`] if `raw` does not hold one reference per location,
/// [`FormatError::Internal`] if a collection address is absent, [`FormatError::AddressTooLarge`]
/// if an address does not fit `offsets`, or [`FormatError::DefinedAddressIsUndefined`] if an
/// address is the undefined address. Earlier patches remain written if a later patch fails.
pub(crate) fn patch_vl_refs_at(
    offsets: OffsetWidth,
    raw: &mut [u8],
    addresses: &[u64],
    locations: &[HeapLocation],
) -> Result<(), FormatError> {
    let reference_size = VariableLengthDescriptor::serialized_size(offsets);
    let expected = locations.len() * reference_size;
    if raw.len() != expected {
        return Err(FormatError::DataSizeMismatch {
            expected,
            actual: raw.len(),
        });
    }
    for (reference, location) in raw.chunks_exact_mut(reference_size).zip(locations) {
        let address = addresses.get(location.collection).ok_or_else(|| {
            FormatError::Internal("a variable-length collection address is absent".into())
        })?;
        let stored_address = StoredAddress::new(*address);
        let existing = VariableLengthDescriptor::decode_frame(reference, offsets)?;
        let updated = VariableLengthDescriptor::new(
            offsets,
            existing.element_count(),
            stored_address,
            u32::from(location.index.get()),
        )?;
        if stored_address.is_undefined(offsets) {
            return Err(FormatError::DefinedAddressIsUndefined {
                address: *address,
                offset_size: offsets.get(),
            });
        }
        updated.encode_into(reference)?;
    }
    Ok(())
}

/// The four-byte count preceding the heap ID in `H5T__vlen_disk_write`
/// (`H5Tvlen.c`, HDF5 2.2.0).
const VL_COUNT_SIZE: usize = 4;

// ---- Dataset builder ----

/// Configuration for SHINES provenance metadata.
#[cfg(feature = "provenance")]
#[derive(Debug, Clone)]
pub struct ProvenanceConfig {
    pub creator: String,
    pub timestamp: String,
    pub source: Option<String>,
}

/// Everything [`DatasetBuilder::with_raw_chunks_lazy`] needs to re-emit a chunked
/// dataset by copying its source chunks verbatim (no decode/re-encode): the
/// per-chunk sizes/masks (enough to plan the destination layout without reading
/// any bytes), a provider that yields each chunk's bytes on demand at write time,
/// the source filter-pipeline message and layout flags, and the chunk geometry.
/// Built by repack from a source [`Dataset`](crate::Dataset).
pub(crate) struct RawChunkPayload {
    /// Logical chunk dimensions (rank entries, not the trailing element size).
    pub(crate) chunk_dims: Vec<u64>,
    /// Datatype element size in bytes, proven non-zero.
    pub(crate) element_size: NonZeroUsize,
    /// The layout flags of the source, which the destination layout message stores.
    pub(crate) flags: ChunkedLayoutFlags,
    /// The verbatim source `FilterPipeline` message bytes, if the source had one.
    pub(crate) pipeline_message: Option<RetainedFilterPipeline<'static>>,
    /// Per-chunk sizes + filter masks in dense row-major grid order, one per slot.
    pub(crate) meta: Vec<ChunkMeta>,
    /// Yields each chunk's compressed bytes on demand during the write, so no
    /// more than one chunk's bytes are resident. Owns its source (e.g. an
    /// `Arc<File>`), so it carries no borrowed lifetime.
    ///
    /// Wrapped in [`AssertUnwindSafe`](core::panic::AssertUnwindSafe) so the
    /// boxed trait object does not strip `UnwindSafe` or `RefUnwindSafe` from
    /// `DatasetBuilder::raw_chunks` or the containing [`crate::FileBuilder`]
    /// and [`GroupBuilder`]. The assertion is sound:
    /// the provider performs only immutable reads and leaves no broken state on
    /// a panic. `ChunkProvider: Send + Sync` preserves `Send` and `Sync`.
    pub(crate) provider: core::panic::AssertUnwindSafe<Box<dyn ChunkProvider>>,
}

/// One element of an object-reference dataset written through the builder.
///
/// A reference identifies an object by path or source index, resolved to its destination
/// address during serialization, or stores a raw address verbatim.
/// The raw form preserves a null reference (address 0) or an undefined reference
/// (`HADDR_UNDEF`, all-ones) exactly, which a faithful rewrite (repack) needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ObjectRefTarget {
    /// Resolve to the destination address of the object at this path.
    Path(ObjectPathBuf),
    /// The address written into the element verbatim: zero for a null
    /// reference, and the undefined address for a reference to no object.
    Raw(StoredAddress),
    /// Resolves the destination address of the indexed source object during repacking.
    SourceIndex(usize),
}

/// One object-reference address to resolve during serialization, and where in
/// the dataset's element bytes it sits.
///
/// The offset is explicit rather than implied by a fixed stride so that a
/// reference embedded in a larger element — a compound member, or an array entry
/// — is rewritten in place alongside the fixed-size bytes around it. A dataset
/// whose datatype *is* an object reference simply has one patch every 8 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ObjectRefPatch {
    /// Byte offset of the 8-byte address within the dataset's element bytes.
    pub byte_offset: usize,
    /// What to write there.
    pub target: ObjectRefTarget,
}

/// Write a resolved object-reference address into a dataset's element bytes.
///
/// The offset comes from the datatype's own layout and `raw` is sized from the
/// same datatype, so a slot that does not fit means the two disagree — a bug in
/// whoever staged them, not input this can correct. The debug assertion catches
/// that in the test suite; in release the write is skipped rather than allowed to
/// corrupt a neighbouring field. Note what a skip leaves behind depends on the
/// caller: placeholder zeros (a null reference) for a dataset staged by
/// [`DatasetBuilder::with_object_references`], but the *source's* address for one
/// staged by [`DatasetBuilder::with_embedded_object_references`], whose buffer is
/// the source's element bytes. Neither is reachable without the assertion firing
/// first.
pub(crate) fn write_reference_address(raw: &mut [u8], byte_offset: usize, address: StoredAddress) {
    debug_assert!(
        byte_offset + 8 <= raw.len(),
        "object-reference slot at {byte_offset} does not fit {} element bytes",
        raw.len()
    );
    if let Some(slot) = raw.get_mut(byte_offset..byte_offset + 8) {
        slot.copy_from_slice(&address.get().to_le_bytes());
    }
}

/// Builder for datasets.
///
/// # Element types
///
/// `DatasetBuilder` exposes a typed method per supported element type. Each sets both the dataset's
/// data and its HDF5 datatype, and defaults the shape to the 1-D `[len]` unless
/// [`with_shape`](Self::with_shape) has already set one. All integer and float types are written
/// little-endian.
///
/// | Method | HDF5 type |
/// |---|---|
/// | [`with_data`](Self::with_data) (generic over [`H5Element`](crate::H5Element)) | Inferred from the element type |
/// | [`with_f64_data`](Self::with_f64_data) | IEEE 64-bit float |
/// | [`with_f32_data`](Self::with_f32_data) | IEEE 32-bit float |
/// | [`with_i8_data`](Self::with_i8_data) / [`with_i16_data`](Self::with_i16_data) / [`with_i32_data`](Self::with_i32_data) / [`with_i64_data`](Self::with_i64_data) | Signed integers |
/// | [`with_u8_data`](Self::with_u8_data) / [`with_u16_data`](Self::with_u16_data) / [`with_u32_data`](Self::with_u32_data) / [`with_u64_data`](Self::with_u64_data) | Unsigned integers |
/// | [`with_ascii_strings`](Self::with_ascii_strings) / [`with_strings`](Self::with_strings) (and their `_sized` forms) | Fixed-width strings, null-padded, ASCII or UTF-8 |
/// | [`with_vlen_strings`](Self::with_vlen_strings) | Variable-length UTF-8 strings (global heap) |
/// | [`with_complex32_data`](Self::with_complex32_data) | Compound `{real: f32, imag: f32}` |
/// | [`with_complex64_data`](Self::with_complex64_data) | Compound `{real: f64, imag: f64}` |
/// | [`with_compound_data`](Self::with_compound_data) | Arbitrary compound types (explicit datatype + raw bytes) |
/// | [`with_compound_values`](Self::with_compound_values) | Safely encoded numeric tuples (field by field) |
/// | [`with_enum_i32_data`](Self::with_enum_i32_data) / [`with_enum_u8_data`](Self::with_enum_u8_data) | Enumeration types |
/// | [`with_array_data`](Self::with_array_data) | Fixed-size array types |
/// | [`with_path_references`](Self::with_path_references) | Object references (resolved by path) |
/// | [`with_data_producer`](Self::with_data_producer) | Fixed-size, self-contained types (produced on demand by block) |
/// | [`with_dtype`](Self::with_dtype) + [`with_shape`](Self::with_shape) | Empty / zero-dimension datasets |
///
/// The generic [`with_data(&[T])`](Self::with_data) is the counterpart of the typed family, and it
/// dispatches to the matching `with_*_data` method on `T`. See the
/// [generic I/O guide](crate::_guide::generic_io).
///
/// ```rust
/// use hdf5_pure::FileBuilder;
///
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("temperature")
///     .with_f64_data(&[22.5, 23.1, 21.8])
///     .with_shape(&[3]);
/// # let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
/// # assert_eq!(file.dataset("temperature")?.read_f64()?, vec![22.5, 23.1, 21.8]);
/// # Ok::<(), hdf5_pure::Error>(())
/// ```
///
/// [`with_complex32_data`](Self::with_complex32_data) and
/// [`with_complex64_data`](Self::with_complex64_data) accept `&[(f32, f32)]` / `&[(f64, f64)]` and
/// store each pair as a two-field compound. [`with_compound_data`](Self::with_compound_data) takes
/// an explicit [`Datatype`], the raw element bytes, and the element count, so the caller is
/// responsible for the bytes matching the datatype's on-disk layout.
/// [`with_array_data`](Self::with_array_data) takes the array's base [`Datatype`], the array
/// dimensions, the raw element bytes, and the element count, and builds the [`Datatype::Array`]
/// itself. [`with_compound_values`](Self::with_compound_values) is the safe alternative for numeric
/// tuples: it encodes each field explicitly through the [`CompoundType`] trait without copying Rust
/// tuple padding. [`with_enum_i32_data`](Self::with_enum_i32_data) /
/// [`with_enum_u8_data`](Self::with_enum_u8_data) take a datatype (built with [`EnumTypeBuilder`])
/// plus the raw values.
///
/// One lower-level method sits under those,
/// [`with_raw_data(datatype, raw_data, num_elements)`](Self::with_raw_data), which writes an
/// explicit datatype and its raw bytes verbatim, and
/// [`with_compound_data`](Self::with_compound_data) delegates to it.
///
/// [`with_data_producer`](Self::with_data_producer) stages a [`DatasetDataProducer`] that
/// generates contiguous element bytes on demand during file emission, one block at a time.
///
/// [`with_unallocated_storage`](Self::with_unallocated_storage) declares a datatype and shape
/// without supplying element data. Chunk geometry, filters, maximum shape, and fill settings
/// can be configured separately.
pub struct DatasetBuilder {
    pub(crate) name: String,
    pub(crate) datatype: Option<Datatype>,
    pub(crate) shape: Option<Vec<u64>>,
    pub(crate) maxshape: Option<Vec<MaxExtent>>,
    /// Staged element bytes or an error to report when serializing the dataset.
    pub(crate) data: Option<Result<Vec<u8>, Box<FormatError>>>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) chunk_options: ChunkOptions,
    /// Encoded chunks, their optional filter-pipeline message, and their geometry for verbatim
    /// copying from a source file. The writer rejects a request that also stages element
    /// bytes, a producer, or unallocated storage.
    pub(crate) raw_chunks: Option<RawChunkPayload>,
    /// When set, this dataset is contiguous and its element bytes are produced
    /// at write time rather than staged in `data`, which stays `None`.
    #[cfg(feature = "std")]
    pub(crate) produced: Option<ProducedPayload>,
    /// When set, this dataset is an object-reference dataset whose element
    /// addresses are resolved (per-element by path, or written raw) during file
    /// serialization once every object's destination address is known.
    pub(crate) reference_targets: Option<Vec<ObjectRefPatch>>,
    /// When set, this dataset stores variable-length strings: `data` holds the
    /// 16-byte references with placeholder heap addresses, and this staging
    /// carries the global heap collection plus the mask of references to patch
    /// once the post-data cursor is known.
    pub(crate) vl_string_staging: Option<VlStringStaging>,
    /// A fill element with its typed or source-derived storage encoding, pending preparation.
    /// The parser checks its encoding and byte width against the final dataset datatype.
    /// `None` selects the library-default fill value.
    pub(crate) fill: Option<StagedFill>,
    /// The fill time policy for the dataset. `None` defaults to [`FillTime::IfSet`].
    pub(crate) fill_time: Option<FillTime>,
    /// Whether this dataset allocates storage at all. `Unallocated` declares the
    /// shape, datatype and fill value and writes no data region, which is what
    /// preserves a never-written dataset through a rewrite rather than
    /// materializing a grid of fill values (issue #293).
    pub(crate) allocation: StorageAllocation,
    /// The committed datatype target for this dataset's element type, or `None` to encode the
    /// type in the header.
    pub(crate) committed_datatype_target: Option<ObjectTarget>,
    #[cfg(feature = "provenance")]
    pub(crate) provenance: Option<ProvenanceConfig>,
}

impl DatasetBuilder {
    /// Write this dataset's element type as a reference to the committed
    /// datatype at `path` instead of encoding it in the dataset's own header.
    ///
    /// The dataset still declares its element type the usual way (through
    /// `with_*_data` or [`with_dtype`](Self::with_dtype)); this says where that
    /// type is *stored*. The two must agree — a dataset naming a committed type
    /// it does not match is refused when the file is written, because every
    /// reader would believe the committed one and read the element bytes wrong.
    ///
    /// `path` names a datatype committed with
    /// [`FileBuilder::commit_datatype`](crate::FileBuilder::commit_datatype) or
    /// [`GroupBuilder::commit_datatype`], and identifies it whichever way it is spelled, as it
    /// does for [`Group::dataset`](crate::Group::dataset).
    pub fn with_committed_datatype(&mut self, path: &str) -> &mut Self {
        self.with_committed_datatype_target(ObjectTarget::Path(ObjectPathBuf::parse(path)))
    }

    /// Sets the dataset's fill time policy.
    ///
    /// The caller chooses when the writer writes the fill value to storage: on
    /// allocation ([`FillTime::Alloc`]), never ([`FillTime::Never`]), or only
    /// when an explicit fill value is set ([`FillTime::IfSet`]). A dataset
    /// created without this call uses [`FillTime::IfSet`]. The field is defined
    /// in version 3 of "The Data Storage - Fill Value Message" of the [format
    /// specification, version 4.0][spec].
    ///
    /// libhdf5 sets this property with `H5Pset_fill_time`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder, FillTime};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("data")
    ///     .with_i32_data(&[1, 2, 3])
    ///     .with_fill_time(FillTime::Never);
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    ///
    /// let dataset = file.dataset("data").unwrap();
    /// assert_eq!(dataset.fill_time().unwrap(), FillTime::Never);
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
    pub fn with_fill_time(&mut self, fill_time: FillTime) -> &mut Self {
        self.fill_time = Some(fill_time);
        self
    }

    /// Stages an attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`.
    /// See [`Self::set_attr`] for replacement and ordering.
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) -> &mut Self {
        self.attrs
            .insert(name.to_string(), committed_attr_spec(value, path));
        self
    }

    pub fn with_f64_data(&mut self, data: &[f64]) -> &mut Self {
        self.datatype = Some(make_f64_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        f64::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_f32_data(&mut self, data: &[f32]) -> &mut Self {
        self.datatype = Some(make_f32_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        f32::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_i32_data(&mut self, data: &[i32]) -> &mut Self {
        self.datatype = Some(make_i32_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        i32::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_i64_data(&mut self, data: &[i64]) -> &mut Self {
        self.datatype = Some(make_i64_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        i64::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_u8_data(&mut self, data: &[u8]) -> &mut Self {
        self.datatype = Some(make_u8_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        u8::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_i8_data(&mut self, data: &[i8]) -> &mut Self {
        self.datatype = Some(make_i8_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        i8::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_i16_data(&mut self, data: &[i16]) -> &mut Self {
        self.datatype = Some(make_i16_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        i16::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_u16_data(&mut self, data: &[u16]) -> &mut Self {
        self.datatype = Some(make_u16_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        u16::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_u32_data(&mut self, data: &[u32]) -> &mut Self {
        self.datatype = Some(make_u32_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        u32::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    pub fn with_u64_data(&mut self, data: &[u64]) -> &mut Self {
        self.datatype = Some(make_u64_type());
        let mut bytes = Vec::with_capacity(core::mem::size_of_val(data));
        u64::append_le(data, &mut bytes);
        self.set_element_bytes(bytes);
        if self.shape.is_none() {
            self.shape = Some(vec![data.len() as u64]);
        }
        self
    }

    /// Write an object reference dataset. Each address is an 8-byte object-header
    /// address *relative to the file's base address*, which is the form HDF5
    /// stores and the form a reference read back out of a file carries. The two
    /// coincide on a file with no userblock; on one with a userblock — every
    /// MATLAB v7.3 `.mat` — an absolute offset here would be wrong by the
    /// userblock's size.
    ///
    /// The addresses are written as given — nothing here resolves them, and
    /// nothing checks that they name anything. Use
    /// [`with_path_references`](Self::with_path_references) to name targets by
    /// path and have the writer resolve them. In a
    /// [`File::open_rw`](crate::File::open_rw) session the addresses are checked
    /// at `commit` against the objects that commit deletes and the headers it
    /// rewrites elsewhere, so an address the commit is about to vacate is
    /// refused rather than written, with a message naming
    /// [`with_path_references`](Self::with_path_references) as the alternative.
    pub fn with_reference_data(&mut self, addresses: &[u64]) -> &mut Self {
        self.datatype = Some(make_object_reference_type());
        let mut b = Vec::with_capacity(addresses.len() * 8);
        for &addr in addresses {
            b.extend_from_slice(&addr.to_le_bytes());
        }
        self.set_element_bytes(b);
        if self.shape.is_none() {
            self.shape = Some(vec![addresses.len() as u64]);
        }
        self
    }

    /// Writes an object reference dataset whose elements refer to the objects `paths`
    /// identifies, each path from the root group, such as `"#refs#/child1"`.
    ///
    /// A whole-file write resolves each path to the address of the object it identifies, and
    /// every spelling of one path identifies one object, as it does for
    /// [`Group::dataset`](crate::Group::dataset). A path must identify an object of this
    /// file: the write emits the undefined address for every other path, which
    /// [`Dataset::dereference`](crate::Dataset::dereference) reports as
    /// [`FormatError::InvalidObjectReference`].
    ///
    /// A dataset staged on a file [`File::open_rw`](crate::File::open_rw) opened resolves its
    /// targets at [`File::commit`](crate::File::commit), which rejects a target it is still
    /// writing, and one it deletes, with [`Error::EditUnsupported`](crate::Error::EditUnsupported).
    pub fn with_path_references(&mut self, paths: &[&str]) -> &mut Self {
        let targets = paths
            .iter()
            .map(|path| ObjectRefTarget::Path(ObjectPathBuf::parse(path)))
            .collect();
        self.with_object_references(targets)
    }

    /// Write a complex32 (f32 real/imag pair) dataset.
    pub fn with_complex32_data(&mut self, data: &[(f32, f32)]) -> &mut Self {
        self.with_complex_data(data)
    }

    /// Write a complex64 (f64 real/imag pair) dataset.
    pub fn with_complex64_data(&mut self, data: &[(f64, f64)]) -> &mut Self {
        self.with_complex_data(data)
    }

    /// Write a compound (struct) dataset.
    pub fn with_compound_data(
        &mut self,
        datatype: Datatype,
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        self.with_raw_data(datatype, raw_data, num_elements)
    }

    /// Write a dataset from an explicit datatype and its raw element bytes.
    ///
    /// The lowest-level data entry point: `raw_data` is written verbatim as the
    /// dataset's storage, interpreted by `datatype`, so the caller is
    /// responsible for the bytes matching the datatype's on-disk layout (little
    /// endian, `num_elements` elements each of the datatype's size). It underpins
    /// the typed helpers and lets a captured `(datatype, bytes)` pair — for
    /// example from reading an existing dataset — be re-emitted without a typed
    /// helper. The shape defaults to `[num_elements]` unless
    /// [`with_shape`](Self::with_shape) sets it.
    pub fn with_raw_data(
        &mut self,
        datatype: Datatype,
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        self.datatype = Some(datatype);
        self.set_element_bytes(raw_data);
        if self.shape.is_none() {
            self.shape = Some(vec![num_elements]);
        }
        self
    }

    /// Replaces the staged element bytes and clears any deferred reference staging for the
    /// previous buffer.
    ///
    /// [`vl_string_staging`](Self::vl_string_staging) and
    /// [`reference_targets`](Self::reference_targets) record byte offsets in [`data`](Self::data),
    /// so every setter that replaces element bytes clears both before writing any new staging.
    fn set_element_bytes(&mut self, data: Vec<u8>) {
        self.data = Some(Ok(data));
        self.vl_string_staging = None;
        self.reference_targets = None;
    }

    /// Declares the datatype and shape without allocating element storage.
    ///
    /// Sets the current shape to `dims`, where an empty slice describes a scalar. Chunk
    /// geometry, maximum shape, filters, and fill settings can be configured separately.
    /// File builders and [`Group::create_dataset`](crate::Group::create_dataset) support these
    /// declarations in new and writable files.
    ///
    /// For a zero-element chunked dataset with one unlimited dimension, the writer also defers
    /// index allocation. The layout stores an undefined Extensible Array address until the first
    /// nonempty [`Dataset::append`](crate::Dataset::append) or buffered flush. Empty appends leave
    /// storage unallocated. Dataset creation checks the schema before allocating storage.
    ///
    /// File finalization and editor staging return [`FormatError::ConflictingDatasetStorage`]
    /// if element data or a data provider is also supplied. Element checksums require data for a
    /// nonempty dataset.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::Error;
    /// use hdf5_pure::File;
    /// use hdf5_pure::FileBuilder;
    /// use hdf5_pure::MaxExtent;
    ///
    /// fn main() -> Result<(), Error> {
    ///     let mut builder = FileBuilder::new();
    ///     builder
    ///         .create_dataset("temperature")
    ///         .with_unallocated_storage(hdf5_pure::make_f64_type(), &[100, 8])
    ///         .with_chunks(&[10, 8])
    ///         .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Fixed(8)])
    ///         .with_fill_value(-273.15_f64);
    ///     let file = File::from_bytes(builder.finish()?)?;
    ///     let dataset = file.dataset("temperature")?;
    ///     assert_eq!(dataset.shape()?, [100, 8]);
    ///     assert!(dataset.chunks()?.is_empty());
    ///     assert_eq!(dataset.read_f64_region(&[0, 0], &[1, 3])?, [-273.15; 3]);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// Creates an empty dataset and appends its first values:
    ///
    /// ```
    /// use hdf5_pure::File;
    /// use hdf5_pure::FileBuilder;
    /// use hdf5_pure::MaxExtent;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("temperature.h5");
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("temperature")
    ///     .with_unallocated_storage(hdf5_pure::make_f64_type(), &[0])
    ///     .with_chunks(&[512])
    ///     .with_maxshape(&[MaxExtent::Unlimited]);
    /// builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let mut dataset = file.dataset("temperature")?;
    /// assert_eq!(dataset.shape()?, [0]);
    /// assert!(dataset.chunks()?.is_empty());
    /// dataset.append(&[18.5_f64, 19.0])?;
    /// assert_eq!(dataset.read_f64()?, [18.5, 19.0]);
    /// drop(dataset);
    /// file.close()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_unallocated_storage(&mut self, datatype: Datatype, dims: &[u64]) -> &mut Self {
        self.datatype = Some(datatype);
        self.shape = Some(dims.to_vec());
        self.allocation = StorageAllocation::Unallocated;
        self
    }

    /// Safely encode a slice of compound values field by field.
    ///
    /// Encodes elements using the datatype returned by [`CompoundType::datatype`]. Each element
    /// appends exactly [`Datatype::type_size`] bytes. Built-in numeric tuple implementations
    /// encode fields in little-endian byte order. User-defined implementations follow their
    /// datatype's layout and size requirements. No Rust struct or tuple padding is copied
    /// into the file.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] if the datatype is not compound,
    /// [`FormatError::InvalidCompoundSize`] if the datatype size is zero, or
    /// [`FormatError::DataSizeMismatch`] if an encoded element length differs from the
    /// expected element size. Propagates errors from [`CompoundType::datatype`].
    pub fn with_compound_values<T: CompoundType>(
        &mut self,
        values: &[T],
    ) -> Result<&mut Self, crate::error::FormatError> {
        let (datatype, raw) = data::encode_compound_slice(values)?;
        Ok(self.with_compound_data(datatype, raw, values.len() as u64))
    }

    /// Write an enum dataset with i32 values.
    pub fn with_enum_i32_data(&mut self, datatype: Datatype, values: &[i32]) -> &mut Self {
        self.datatype = Some(datatype);
        let mut raw = Vec::with_capacity(values.len() * 4);
        i32::append_le(values, &mut raw);
        self.set_element_bytes(raw);
        if self.shape.is_none() {
            self.shape = Some(vec![values.len() as u64]);
        }
        self
    }

    /// Write an enum dataset with u8 values.
    pub fn with_enum_u8_data(&mut self, datatype: Datatype, values: &[u8]) -> &mut Self {
        self.datatype = Some(datatype);
        self.set_element_bytes(values.to_vec());
        if self.shape.is_none() {
            self.shape = Some(vec![values.len() as u64]);
        }
        self
    }

    /// Stages variable-length UTF-8 strings in global-heap objects.
    ///
    /// The shape defaults to `[values.len()]` unless [`with_shape`](Self::with_shape) sets it.
    /// For a multidimensional dataset, pass `values` in row-major order. Empty strings use
    /// zero-length heap objects.
    ///
    /// [`FileBuilder::finish`](crate::FileBuilder::finish) and related output methods report
    /// [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`] bytes.
    /// Replacing the element data clears a previously recorded error.
    pub fn with_vlen_strings(&mut self, values: &[&str]) -> &mut Self {
        // Staged straight from the caller's strings: owning each one first would
        // copy the whole payload for nothing (see [`stage_vl_payloads`]). Each
        // string reference stores the byte count.
        self.stage_vlen_result(
            make_vlen_string_type(CharacterSet::Utf8),
            values.len() as u64,
            stage_vl_payloads(values.iter().map(|s| Some(s.as_bytes())), NonZeroUsize::MIN),
        );
        self
    }

    /// Write a fixed-width ASCII string dataset, sized to the longest value.
    ///
    /// Each element uses the longest string's width, with a minimum of one
    /// byte. Shorter strings are padded with zero bytes. The datatype uses
    /// ASCII and `NULLPAD`. This matches the encoding
    /// [`AttrValue::AsciiStringArray`] writes as an attribute, though dataset
    /// and attribute dataspaces may differ.
    /// [`Dataset::read_string`](crate::Dataset::read_string) reads them back
    /// without the caller trimming anything.
    ///
    /// The shape defaults to `[values.len()]` unless
    /// [`with_shape`](Self::with_shape) sets it. Use
    /// [`with_ascii_strings_sized`](Self::with_ascii_strings_sized) to declare a
    /// width instead of deriving one, [`with_strings`](Self::with_strings) for
    /// UTF-8, and [`with_vlen_strings`](Self::with_vlen_strings) when elements
    /// should not share a width at all.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FixedStringTooLong`] if any string length exceeds [`u32::MAX`]
    /// bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("station")
    ///     .with_ascii_strings(&["north", "s", "east"])
    ///     .unwrap();
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    /// let ds = file.dataset("station").unwrap();
    /// assert_eq!(ds.read_string().unwrap(), ["north", "s", "east"]);
    /// ```
    pub fn with_ascii_strings(&mut self, values: &[&str]) -> Result<&mut Self, FormatError> {
        self.stage_fixed_strings(
            values,
            data::derived_string_width(values),
            CharacterSet::Ascii,
        )
    }

    /// Write a fixed-width ASCII string dataset of a width you declare.
    ///
    /// The width-deriving [`with_ascii_strings`](Self::with_ascii_strings) sizes
    /// the datatype to the values in hand, which is the wrong rule when the
    /// values in hand are not all the values: a dataset can be extended, and a
    /// later, longer string would have nowhere to go. Declaring the width is
    /// also how a rewrite reproduces a source dataset's own `STRSIZE`, and how a
    /// writer matches a column width that came from a schema rather than from
    /// data.
    ///
    /// A value longer than `width` is refused with
    /// [`FormatError::FixedStringTooLong`] rather than stored as a prefix, and a
    /// `width` of zero with [`FormatError::ZeroFixedStringWidth`], since no HDF5
    /// string datatype may be zero bytes wide. Shorter values are zero-padded,
    /// as `NULLPAD` declares.
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder, FormatError};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("station")
    ///     .with_ascii_strings_sized(&["north", "s"], 16)
    ///     .unwrap();
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    /// assert_eq!(
    ///     file.dataset("station").unwrap().read_string().unwrap(),
    ///     ["north", "s"]
    /// );
    ///
    /// // A value the declared width cannot hold is refused, not truncated.
    /// let mut fb = FileBuilder::new();
    /// assert!(matches!(
    ///     fb.create_dataset("station").with_ascii_strings_sized(&["north"], 2),
    ///     Err(FormatError::FixedStringTooLong { index: 0, .. })
    /// ));
    /// ```
    pub fn with_ascii_strings_sized(
        &mut self,
        values: &[&str],
        width: u32,
    ) -> Result<&mut Self, FormatError> {
        let width = data::checked_fixed_width(values, width)?;
        self.stage_fixed_strings(values, width, CharacterSet::Ascii)
    }

    /// Write a fixed-width UTF-8 string dataset, sized to the longest value.
    ///
    /// The UTF-8 counterpart of
    /// [`with_ascii_strings`](Self::with_ascii_strings), standing to it as
    /// [`AttrValue::StringArray`] stands to [`AttrValue::AsciiStringArray`]: the
    /// same encoding under a different charset bit. The width is a count of
    /// *bytes*, so a value with multi-byte characters takes more of it than its
    /// character count suggests.
    pub fn with_strings(&mut self, values: &[&str]) -> Result<&mut Self, FormatError> {
        self.stage_fixed_strings(
            values,
            data::derived_string_width(values),
            CharacterSet::Utf8,
        )
    }

    /// Write a fixed-width UTF-8 string dataset of a width you declare.
    ///
    /// The UTF-8 counterpart of
    /// [`with_ascii_strings_sized`](Self::with_ascii_strings_sized), refusing
    /// the same two ways. `width` counts bytes rather than characters, and a
    /// value is measured whole: this never splits one across the width boundary,
    /// because it never truncates at all.
    pub fn with_strings_sized(
        &mut self,
        values: &[&str],
        width: u32,
    ) -> Result<&mut Self, FormatError> {
        let width = data::checked_fixed_width(values, width)?;
        self.stage_fixed_strings(values, width, CharacterSet::Utf8)
    }

    /// Shared body of the fixed-width string entry points.
    ///
    /// The declared `STRSIZE` and the padding applied to every element come from
    /// the one `width` here, which is what keeps the datatype message and the
    /// element bytes describing the same thing. Other paddings (`NULLTERM`,
    /// `SPACEPAD`) and other charsets stay the business of
    /// [`with_raw_data`](Self::with_raw_data) with a hand-built
    /// [`Datatype::String`].
    fn stage_fixed_strings(
        &mut self,
        values: &[&str],
        width: NonZeroU32,
        charset: CharacterSet,
    ) -> Result<&mut Self, FormatError> {
        let (datatype, raw) = data::encode_fixed_string_values(values, width, charset)?;
        Ok(self.with_raw_data(datatype, raw, values.len() as u64))
    }

    /// Stages variable-length string payloads using byte-count references.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a payload exceeds
    /// [`u32::MAX`] bytes.
    fn stage_vlen_strings(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<(), FormatError> {
        // Each string reference stores the byte count.
        self.stage_vlen_elements(datatype, elements, NonZeroUsize::MIN)
    }

    /// Stages variable-length payloads and records their references and heap collections.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a base-element count exceeds
    /// [`u32::MAX`].
    fn stage_vlen_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
        element_size: NonZeroUsize,
    ) -> Result<(), FormatError> {
        let staged = stage_vl_elements(elements, element_size)?;
        self.stage_vlen(datatype, elements.len() as u64, staged);
        Ok(())
    }

    /// Records staged variable-length data or an error for file serialization.
    ///
    /// Replaces previous element data and clears its reference staging in either case.
    fn stage_vlen_result(
        &mut self,
        datatype: Datatype,
        num_elements: u64,
        staged: Result<(Vec<u8>, VlStringStaging), FormatError>,
    ) {
        match staged {
            Ok(staged) => self.stage_vlen(datatype, num_elements, staged),
            Err(error) => {
                self.datatype = Some(datatype);
                self.set_element_bytes(Vec::new());
                self.data = Some(Err(Box::new(error)));
                if self.shape.is_none() {
                    self.shape = Some(vec![num_elements]);
                }
            }
        }
    }

    /// Record staged variable-length element bytes and their heap collections on
    /// the builder.
    fn stage_vlen(
        &mut self,
        datatype: Datatype,
        num_elements: u64,
        (element_bytes, staging): (Vec<u8>, VlStringStaging),
    ) {
        self.datatype = Some(datatype);
        self.set_element_bytes(element_bytes);
        self.vl_string_staging = Some(staging);
        if self.shape.is_none() {
            self.shape = Some(vec![num_elements]);
        }
    }

    /// Write an array-typed dataset.
    pub fn with_array_data(
        &mut self,
        base_type: Datatype,
        array_dims: &[u32],
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        self.datatype = Some(Datatype::Array {
            base_type: Box::new(base_type),
            dimensions: array_dims.to_vec(),
        });
        self.set_element_bytes(raw_data);
        if self.shape.is_none() {
            self.shape = Some(vec![num_elements]);
        }
        self
    }

    /// Sets the dataset's dimensions.
    ///
    /// The shape and the staged element data have to agree on the element
    /// count. The writer returns [`FormatError::LogicalShapeDataMismatch`] if
    /// they differ. A shape with a zero dimension requires empty data, supplied
    /// as an empty slice or omitted when using [`with_dtype`](Self::with_dtype).
    pub fn with_shape(&mut self, shape: &[u64]) -> &mut Self {
        self.shape = Some(shape.to_vec());
        self
    }

    /// Set the datatype without providing data.
    /// Use with `with_shape` for empty/zero-dimension datasets.
    pub fn with_dtype(&mut self, dt: Datatype) -> &mut Self {
        self.datatype = Some(dt);
        self
    }

    /// Sets the maximum dimensions of a resizable dataset.
    ///
    /// A dimension the dataset grows along without bound is
    /// [`MaxExtent::Unlimited`]. The maximum shape has to have the rank of the
    /// shape and bound it in every dimension, or the write is rejected. At most
    /// one dimension may be unlimited: the chunk index for more than one is a
    /// version-2 B-tree, which this crate cannot write. [`MaxExtent::Fixed`] at
    /// the unlimited size, `u64::MAX`, is rejected as well, since it is written
    /// as [`MaxExtent::Unlimited`].
    ///
    /// With 2- or 4-byte lengths, the writer stores an unlimited dimension as
    /// [`MaxExtent::Fixed`] at the largest length the file holds, `0xffff` or
    /// `0xffff_ffff`, and the dataset reads back with that maximum. Only at
    /// eight-byte lengths is a dataset limited to one unlimited dimension. A
    /// chunk index has a slot for every chunk up to a fixed maximum, so a fine
    /// chunk shape along such a dimension is rejected where the unused slots of
    /// its index exceed the size the writer allows for them.
    ///
    /// A dataset with a maximum shape is stored chunked, and a zero-element
    /// shape has no size to derive chunk dimensions from, so name them with
    /// [`with_chunks`](Self::with_chunks).
    pub fn with_maxshape(&mut self, maxshape: &[MaxExtent]) -> &mut Self {
        self.maxshape = Some(maxshape.to_vec());
        self
    }

    /// Stages an attribute for this dataset.
    ///
    /// The writer replaces a staged attribute with the same name and preserves its first insertion
    /// position. The replacement includes its value and datatype information.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> &mut Self {
        self.attrs.insert(name.to_string(), AttrSpec::Value(value));
        self
    }

    /// Enable chunked storage with given chunk dimensions.
    pub fn with_chunks(&mut self, chunk_dims: &[u64]) -> &mut Self {
        self.chunk_options.chunk_dims = Some(chunk_dims.to_vec());
        self
    }

    /// Enables Deflate compression and chunked storage.
    ///
    /// [`DeflateLevel`] represents levels zero through nine. Numeric inputs can be converted
    /// through [`TryFrom`].
    ///
    /// Mutually exclusive with [`with_lzf`](Self::with_lzf), which fills the
    /// same byte-compressor slot, and with [`with_zfp`](Self::with_zfp), which
    /// replaces it: requesting either combination makes the write fail with a
    /// filter error. May follow [`with_shuffle`](Self::with_shuffle) or
    /// [`with_scale_offset`](Self::with_scale_offset).
    pub fn with_deflate(&mut self, level: DeflateLevel) -> &mut Self {
        self.chunk_options.set_filter(FilterKind::Deflate(level));
        self
    }

    /// Enable shuffle filter (usually combined with deflate or LZF).
    ///
    /// Mutually exclusive with the two filters that consume the raw elements
    /// themselves, [`with_scale_offset`](Self::with_scale_offset) and
    /// [`with_zfp`](Self::with_zfp): requesting shuffle alongside either makes
    /// the write fail with a filter error rather than dropping it.
    pub fn with_shuffle(&mut self) -> &mut Self {
        self.chunk_options.set_filter(FilterKind::Shuffle);
        self
    }

    /// Enable LZF compression (implies chunked if not already set).
    ///
    /// LZF (h5py filter id 32000) is a fast, lossless byte compressor with a
    /// lower compression ratio than deflate. h5py reads and writes it out of
    /// the box; the plain C library needs h5py's filter plugin. Usually
    /// combined with [`with_shuffle`](Self::with_shuffle); mutually exclusive
    /// with [`with_deflate`](Self::with_deflate), which fills the same
    /// byte-compressor slot, and with [`with_zfp`](Self::with_zfp), which
    /// replaces it — requesting either combination makes the write fail with a
    /// filter error.
    pub fn with_lzf(&mut self) -> &mut Self {
        self.chunk_options.set_filter(FilterKind::Lzf);
        self
    }

    /// Enable fletcher32 checksum.
    pub fn with_fletcher32(&mut self) -> &mut Self {
        self.chunk_options.set_filter(FilterKind::Fletcher32);
        self
    }

    /// Enable scale-offset compression (implies chunked if not already set).
    ///
    /// Scale-offset stores each chunk's values as offsets from the chunk
    /// minimum, packed into the fewest bits the chunk's range needs:
    ///
    /// * [`ScaleOffset::Integer`] is **lossless** for integer datasets. Pass
    ///   `0` to let the encoder choose the bit width per chunk (the usual
    ///   choice).
    /// * [`ScaleOffset::FloatDScale`] is **lossy** for float datasets: values
    ///   are rounded to the given number of decimal digits before packing.
    ///
    /// The datatype class/sign/byte-order are derived from the dataset's
    /// datatype when the file is written, so the mode must match the data
    /// (integer mode on `with_i*`/`with_u*` data, float mode on
    /// `with_f32`/`with_f64` data) or `finish()` / `write()` returns a
    /// [`FormatError`]. Scale-offset consumes the raw
    /// elements itself, so it is mutually exclusive with
    /// [`with_zfp`](Self::with_zfp) and [`with_shuffle`](Self::with_shuffle) —
    /// requesting either alongside it makes the write fail with a filter error
    /// — but it may be followed by [`with_deflate`](Self::with_deflate) or
    /// [`with_lzf`](Self::with_lzf). Files are readable by the reference HDF5
    /// library (filter id 6) and vice versa.
    pub fn with_scale_offset(&mut self, mode: ScaleOffset) -> &mut Self {
        self.chunk_options
            .set_filter(FilterKind::scale_offset(mode));
        self
    }

    /// Attach SHINES provenance metadata (SHA-256, creator, timestamp).
    ///
    /// The SHA-256 hash of the raw dataset bytes is computed automatically
    /// during file serialization and stored as `_provenance_sha256`.
    #[cfg(feature = "provenance")]
    pub fn with_provenance(
        &mut self,
        creator: &str,
        timestamp: &str,
        source: Option<&str>,
    ) -> &mut Self {
        self.provenance = Some(ProvenanceConfig {
            creator: creator.to_string(),
            timestamp: timestamp.to_string(),
            source: source.map(|s| s.to_string()),
        });
        self
    }
}

/// Crate-internal staging and inspection operations for [`DatasetBuilder`].
pub(crate) trait DatasetBuilderExt: Sized {
    /// Creates an empty builder for a dataset named `name`.
    fn new(name: &str) -> Self;

    /// Selects a committed datatype by path or source object index.
    ///
    /// [`DatasetBuilder::with_committed_datatype`] parses a path. Repacking identifies the source
    /// datatype by index, independently of its decoded link name.
    fn with_committed_datatype_target(&mut self, target: ObjectTarget) -> &mut Self;

    /// Stages an object-reference dataset from explicit per-element targets.
    ///
    /// Sets the datatype to the eight-byte object-reference type. The writer resolves each
    /// [`ObjectRefTarget::Path`] and [`ObjectRefTarget::SourceIndex`] to its destination address
    /// during serialization, and writes each [`ObjectRefTarget::Raw`] address unchanged. The shape
    /// defaults to `[targets.len()]` unless [`DatasetBuilder::with_shape`] sets it.
    fn with_object_references(&mut self, targets: Vec<ObjectRefTarget>) -> &mut Self;

    /// Stages a dataset whose datatype contains object references, such as a compound or array.
    ///
    /// `raw` holds the source's element bytes, and `patches` lists the addresses within `raw` that
    /// the writer resolves during serialization. Every other byte is written unchanged. The shape
    /// defaults to `[num_elements]` unless [`DatasetBuilder::with_shape`] sets it.
    fn with_embedded_object_references(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        patches: Vec<ObjectRefPatch>,
    ) -> &mut Self;

    /// Stages a complex dataset as a two-field `{real, imag}` compound with `real` at offset 0 and
    /// `imag` at `size_of::<T>()`.
    fn with_complex_data<T: ComplexComponent>(&mut self, data: &[(T, T)]) -> &mut Self;

    /// Stages a chunked dataset whose chunks are streamed verbatim from `provider` during output.
    ///
    /// `meta` lists each chunk's compressed size and filter mask in dense row-major chunk-grid
    /// order, and `provider` supplies each chunk's encoded bytes on demand during serialization.
    /// When `pipeline_message` is set, the writer writes those filter pipeline message bytes
    /// unchanged. The writer stores `flags` in the destination data layout message. The shape
    /// defaults to `dims` unless [`DatasetBuilder::with_shape`] sets it.
    #[allow(clippy::too_many_arguments)]
    fn with_raw_chunks_lazy(
        &mut self,
        datatype: Datatype,
        dims: &[u64],
        maxshape: Option<&[MaxExtent]>,
        chunk_dims: &[u64],
        element_size: NonZeroUsize,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<RetainedFilterPipeline<'static>>,
        meta: Vec<ChunkMeta>,
        provider: Box<dyn ChunkProvider>,
    ) -> &mut Self;

    /// Stages variable-length string payloads with their source datatype.
    ///
    /// Preserves the datatype, payload bytes, and distinction between null and empty elements.
    /// The shape defaults to `[elements.len()]` unless [`DatasetBuilder::with_shape`] sets it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] if `datatype` is not a variable-length string
    /// datatype, or [`FormatError::ValueTooLargeForRepresentation`] if a payload exceeds
    /// [`u32::MAX`] bytes.
    fn with_vlen_string_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<&mut Self, FormatError>;

    /// Stages variable-length sequence payloads with their source datatype.
    ///
    /// Preserves the base datatype and each payload's bytes. Each reference stores the number of
    /// base elements in its payload. The shape defaults to `[elements.len()]` unless
    /// [`DatasetBuilder::with_shape`] sets it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] if `datatype` is not a variable-length sequence
    /// datatype, [`FormatError::VlDataError`] if its base type has zero size, or
    /// [`FormatError::ValueTooLargeForRepresentation`] if a base-element count exceeds
    /// [`u32::MAX`].
    fn with_vlen_sequence_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<&mut Self, FormatError>;

    /// Stages a dataset whose datatype contains variable-length members, such as a compound or
    /// array.
    ///
    /// `raw` holds the source's element bytes, and `offsets` lists the byte offset of each
    /// embedded variable-length reference, paired in order with `elements`. The writer rewrites
    /// those references to point into this file's global heap during serialization. The shape
    /// defaults to `[num_elements]` unless [`DatasetBuilder::with_shape`] sets it.
    fn with_embedded_vlen_elements(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        offsets: &[usize],
        elements: &[VlStringElement],
    ) -> &mut Self;

    /// Attaches an encoded attribute message, written as given except for its datatype location.
    ///
    /// See [`DatasetBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::Verbatim`] for preserved metadata and supported datatypes.
    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> &mut Self;

    /// Attaches a variable-length string attribute with the datatype and dataspace of `message`,
    /// staging `strings` into a heap of this file's own.
    ///
    /// See [`DatasetBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::VerbatimVarLen`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`]
    /// bytes.
    fn set_attr_var_len_verbatim(
        &mut self,
        message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<&mut Self, FormatError>;

    /// Stages a producer-backed contiguous dataset from a precomputed
    /// [`ContiguousProductionPlan`].
    ///
    /// Callers that check the datatype and shape before creating or modifying a dataset construct
    /// the plan first and pass it here.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ConflictingDatasetStorage`],
    /// [`FormatError::DatasetProducerRequiresContiguousStorage`], or
    /// [`FormatError::DatasetProducerProvenanceUnsupported`] if incompatible storage, chunking,
    /// a maximum shape, or an element checksum is already configured on this builder.
    #[cfg(feature = "std")]
    fn with_planned_data_producer(
        &mut self,
        plan: ContiguousProductionPlan,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&mut Self, FormatError>;

    /// Returns the staged chunking and filter options.
    #[cfg(test)]
    fn chunk_options(&self) -> &ChunkOptions;

    /// Returns a mutable reference to the staged chunking and filter options.
    fn chunk_options_mut(&mut self) -> &mut ChunkOptions;

    /// Returns the staged attribute specifications.
    #[cfg(test)]
    fn attrs(&self) -> &AttributeSpecs;

    /// Returns the staged raw element bytes or deferred encoding error.
    #[cfg(test)]
    fn staged_data(&self) -> Option<&Result<Vec<u8>, Box<FormatError>>>;

    /// Returns the staged datatype, if set.
    #[cfg(test)]
    fn staged_datatype(&self) -> Option<&Datatype>;

    /// Returns the staged variable-length heap collections and patch locations, if any.
    #[cfg(test)]
    fn vl_string_staging(&self) -> Option<&VlStringStaging>;

    /// Replaces the staged fill value.
    fn set_fill(&mut self, fill: Option<StagedFill>);

    /// Replaces the staged object-reference patches.
    fn set_reference_targets(&mut self, targets: Option<Vec<ObjectRefPatch>>);
}

impl DatasetBuilderExt for DatasetBuilder {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            datatype: None,
            shape: None,
            maxshape: None,
            data: None,
            attrs: AttributeSpecs::default(),
            chunk_options: ChunkOptions::default(),
            raw_chunks: None,
            #[cfg(feature = "std")]
            produced: None,
            reference_targets: None,
            vl_string_staging: None,
            fill: None,
            fill_time: None,
            allocation: StorageAllocation::Allocated,
            committed_datatype_target: None,
            #[cfg(feature = "provenance")]
            provenance: None,
        }
    }

    fn with_committed_datatype_target(&mut self, target: ObjectTarget) -> &mut Self {
        self.committed_datatype_target = Some(target);
        self
    }

    fn with_object_references(&mut self, targets: Vec<ObjectRefTarget>) -> &mut Self {
        self.datatype = Some(make_object_reference_type());
        self.set_element_bytes(vec![0u8; targets.len() * 8]);
        if self.shape.is_none() {
            self.shape = Some(vec![targets.len() as u64]);
        }
        self.reference_targets = Some(
            targets
                .into_iter()
                .enumerate()
                .map(|(i, target)| ObjectRefPatch {
                    byte_offset: i * 8,
                    target,
                })
                .collect(),
        );
        self
    }

    fn with_embedded_object_references(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        patches: Vec<ObjectRefPatch>,
    ) -> &mut Self {
        self.datatype = Some(datatype);
        self.set_element_bytes(raw);
        if self.shape.is_none() {
            self.shape = Some(vec![num_elements]);
        }
        self.reference_targets = Some(patches);
        self
    }

    fn with_complex_data<T: ComplexComponent>(&mut self, data: &[(T, T)]) -> &mut Self {
        let (datatype, raw) = data::encode_complex_pairs(data);
        self.with_compound_data(datatype, raw, data.len() as u64)
    }

    fn with_raw_chunks_lazy(
        &mut self,
        datatype: Datatype,
        dims: &[u64],
        maxshape: Option<&[MaxExtent]>,
        chunk_dims: &[u64],
        element_size: NonZeroUsize,
        flags: ChunkedLayoutFlags,
        pipeline_message: Option<RetainedFilterPipeline<'static>>,
        meta: Vec<ChunkMeta>,
        provider: Box<dyn ChunkProvider>,
    ) -> &mut Self {
        self.datatype = Some(datatype);
        if self.shape.is_none() {
            self.shape = Some(dims.to_vec());
        }
        if let Some(ms) = maxshape {
            self.maxshape = Some(ms.to_vec());
        }
        self.chunk_options.chunk_dims = Some(chunk_dims.to_vec());
        self.raw_chunks = Some(RawChunkPayload {
            chunk_dims: chunk_dims.to_vec(),
            element_size,
            flags,
            pipeline_message,
            meta,
            provider: core::panic::AssertUnwindSafe(provider),
        });
        self
    }

    fn with_vlen_string_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<&mut Self, FormatError> {
        if !data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "VariableLength string",
                actual: "non-VariableLength string",
            });
        }
        self.stage_vlen_strings(datatype, elements)?;
        Ok(self)
    }

    fn with_vlen_sequence_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<&mut Self, FormatError> {
        let Datatype::VariableLength(VariableLengthType::Sequence {
            element_type: base_type,
        }) = &datatype
        else {
            return Err(FormatError::TypeMismatch {
                expected: "non-string VariableLength",
                actual: "non-VariableLength",
            });
        };
        if data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "non-string VariableLength",
                actual: "VariableLength string",
            });
        }
        let Some(element_size) = NonZeroUsize::new(base_type.type_size() as usize) else {
            return Err(FormatError::VlDataError(
                "non-string VL base type has zero size".into(),
            ));
        };
        self.stage_vlen_elements(datatype, elements, element_size)?;
        Ok(self)
    }

    fn with_embedded_vlen_elements(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        offsets: &[usize],
        elements: &[VlStringElement],
    ) -> &mut Self {
        let staged = stage_embedded_vl_elements(raw, offsets, elements);
        self.stage_vlen_result(datatype, num_elements, staged);
        self
    }

    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> &mut Self {
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::Verbatim {
                message,
                committed_datatype_target,
            },
        );
        self
    }

    fn set_attr_var_len_verbatim(
        &mut self,
        mut message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<&mut Self, FormatError> {
        message.raw_data = data::vl_string_reference_bytes(&strings)?;
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::VerbatimVarLen {
                message,
                strings,
                committed_datatype_target,
            },
        );
        Ok(self)
    }

    #[cfg(feature = "std")]
    fn with_planned_data_producer(
        &mut self,
        plan: ContiguousProductionPlan,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&mut Self, FormatError> {
        self.check_data_producer_compatible()?;
        self.datatype = Some(plan.datatype().clone());
        self.shape = Some(plan.shape().to_vec());
        self.produced = Some(ProducedPayload::new(plan, producer));
        Ok(self)
    }

    #[cfg(test)]
    fn chunk_options(&self) -> &ChunkOptions {
        &self.chunk_options
    }

    fn chunk_options_mut(&mut self) -> &mut ChunkOptions {
        &mut self.chunk_options
    }

    #[cfg(test)]
    fn attrs(&self) -> &AttributeSpecs {
        &self.attrs
    }

    #[cfg(test)]
    fn staged_data(&self) -> Option<&Result<Vec<u8>, Box<FormatError>>> {
        self.data.as_ref()
    }

    #[cfg(test)]
    fn staged_datatype(&self) -> Option<&Datatype> {
        self.datatype.as_ref()
    }

    #[cfg(test)]
    fn vl_string_staging(&self) -> Option<&VlStringStaging> {
        self.vl_string_staging.as_ref()
    }

    fn set_fill(&mut self, fill: Option<StagedFill>) {
        self.fill = fill;
    }

    fn set_reference_targets(&mut self, targets: Option<Vec<ObjectRefPatch>>) {
        self.reference_targets = targets;
    }
}

// ---- Group builder ----

/// Builder for HDF5 groups.
///
/// Datasets, subgroups, and attributes can be added in any order before
/// calling [`GroupBuilder::finish`]. A caller can therefore set an attribute
/// that depends on the group's children, such as a MATLAB struct whose
/// `MATLAB_fields` attribute lists every child dataset name:
///
/// ```rust
/// # use hdf5_pure::{FileBuilder, AttrValue};
/// let mut builder = FileBuilder::new();
/// let mut grp = builder.create_group("my_struct");
///
/// let mut fields = Vec::new();
/// for name in &["x", "y", "z"] {
///     fields.push(name.to_string());
///     grp.create_dataset(name).with_f64_data(&[0.0]);
/// }
///
/// // Attribute set after all children are created
/// grp.set_attr("MATLAB_fields", AttrValue::VarLenAsciiCharArray(fields));
/// builder.add_group(grp.finish());
/// ```
#[must_use = "finish the builder and add the group to its parent, or use create_group_with"]
pub struct GroupBuilder {
    /// The parsed link name, or the error to return when writing a detached group.
    name: Result<LinkNameBuf, FormatError>,
    link_phase_change: LinkPhaseChange,
    pub(crate) datasets: Vec<DatasetBuilder>,
    pub(crate) sub_groups: Vec<FinishedGroup>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) committed: Vec<CommittedDatatype>,
}

impl GroupBuilder {
    /// Initializes an empty detached builder with a parsed name or deferred name error.
    fn from_name(name: Result<LinkNameBuf, FormatError>) -> Self {
        Self {
            name,
            link_phase_change: LinkPhaseChange::default(),
            datasets: Vec::new(),
            sub_groups: Vec::new(),
            attrs: AttributeSpecs::default(),
            committed: Vec::new(),
        }
    }

    /// Sets this group's compact and dense link storage thresholds.
    ///
    /// The writer stores links compactly through the policy's maximum and uses dense storage
    /// above it. Empty groups use compact storage, including under
    /// [`LinkPhaseChange::AlwaysDense`].
    /// Each new group has the default policy until configured independently.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder, LinkPhaseChange};
    ///
    /// let policy = LinkPhaseChange::builder().max_compact::<2>().min_dense::<1>().build();
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("records", |group| {
    ///     group.with_link_phase_change(policy);
    ///     for index in 0..3 {
    ///         group.create_dataset(&format!("value_{index}")).with_i32_data(&[index]);
    ///     }
    ///     Ok(())
    /// })?;
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.group("records")?.link_phase_change()?, policy);
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_phase_change")]
    pub fn with_link_phase_change(&mut self, policy: LinkPhaseChange) -> &mut Self {
        self.link_phase_change = policy;
        self
    }

    /// Creates a dataset in this group under `name`, and returns the builder that configures
    /// its data, shape, and attributes.
    ///
    /// `name` is one link name: not empty, not `.`, and holding no `/`. The write reports
    /// [`FormatError::InvalidLinkName`] for a name that is not a component of an object path.
    pub fn create_dataset(&mut self, name: &str) -> &mut DatasetBuilder {
        self.datasets.push(DatasetBuilder::new(name));
        self.datasets.last_mut().unwrap()
    }

    /// Returns a builder for a group in this group under `name`. Call
    /// [`finish`](Self::finish) on it, then pass the result to
    /// [`add_group`](Self::add_group).
    ///
    /// `name` is one link name: not empty, not `.`, and holding no `/`. The write reports
    /// [`FormatError::InvalidLinkName`] for a name that is not a component of an object path.
    pub fn create_group(&mut self, name: &str) -> GroupBuilder {
        GroupBuilder::new(name)
    }

    /// Configures and attaches a subgroup under `name`.
    ///
    /// Calls `configure` once with a temporary builder, then attaches the finished group when
    /// `configure` succeeds. The writer attaches the group under `name`, including when the
    /// callback replaces the builder. If `configure` returns an error or panics, the writer leaves
    /// this group's staged subgroups unchanged.
    /// The writer checks staged datasets and attributes when writing the file.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if `name` is empty, is `.`, or contains `/`,
    /// before calling `configure`. Returns the callback's error if `configure` fails.
    #[doc = concat!(
        "\n# Examples\n\n```\n",
        include_str!("../../examples/attaching_groups.rs"),
        "\n```"
    )]
    pub fn create_group_with(
        &mut self,
        name: &str,
        configure: impl FnOnce(&mut GroupBuilder) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        self.sub_groups.push(Self::build_with(name, configure)?);
        Ok(())
    }

    /// Add a finished sub-group to this group.
    pub fn add_group(&mut self, group: FinishedGroup) {
        self.sub_groups.push(group);
    }

    /// Stages an attribute for this group.
    ///
    /// The writer replaces a staged attribute with the same name and preserves its first insertion
    /// position. The replacement includes its value and datatype information.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) {
        self.attrs.insert(name.to_string(), AttrSpec::Value(value));
    }

    /// Stages an attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`.
    /// See [`Self::set_attr`] for replacement and ordering.
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) {
        self.attrs
            .insert(name.to_string(), committed_attr_spec(value, path));
    }

    /// Commits `datatype` in this group under `name`, the way `H5Tcommit` does.
    ///
    /// See [`FileBuilder::commit_datatype`](crate::FileBuilder::commit_datatype)
    /// for what a committed datatype is and how datasets and attributes name one.
    /// The path they use is this group's path joined with `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and holding no `/`. The write reports
    /// [`FormatError::InvalidLinkName`] for a name that is not a component of an object path.
    pub fn commit_datatype(&mut self, name: &str, datatype: Datatype) {
        self.committed.push(CommittedDatatype {
            name: name.to_string(),
            datatype,
        });
    }

    /// Consume the builder, returning a FinishedGroup to add to FileWriter.
    pub fn finish(self) -> FinishedGroup {
        let Self {
            name,
            link_phase_change,
            datasets,
            sub_groups,
            attrs,
            committed,
        } = self;
        FinishedGroup {
            name,
            link_phase_change,
            datasets,
            sub_groups,
            attrs,
            committed,
        }
    }
}

/// Crate-internal construction and attribute staging for [`GroupBuilder`].
pub(crate) trait GroupBuilderExt: Sized {
    /// Creates a detached builder with a parsed name or deferred name error.
    fn new(name: &str) -> Self;

    /// Configures a detached group with a parsed name and finishes it after `configure` succeeds.
    ///
    /// The returned group's name is `name`, including when `configure` replaces the builder.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if `name` is empty, is `.`, or contains `/`,
    /// before calling `configure`. Returns the callback's error if `configure` fails.
    fn build_with(
        name: &str,
        configure: impl FnOnce(&mut Self) -> Result<(), FormatError>,
    ) -> Result<FinishedGroup, FormatError>;

    /// Attaches an encoded attribute message, written as given except for its datatype location.
    ///
    /// See [`GroupBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::Verbatim`] for preserved metadata and supported datatypes.
    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    );

    /// Attaches a variable-length string attribute with the datatype and dataspace of `message`,
    /// staging `strings` into a heap of this file's own.
    ///
    /// See [`GroupBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::VerbatimVarLen`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`]
    /// bytes.
    fn set_attr_var_len_verbatim(
        &mut self,
        message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError>;
}

impl GroupBuilderExt for GroupBuilder {
    fn new(name: &str) -> Self {
        Self::from_name(
            LinkNameBuf::new(name).ok_or_else(|| FormatError::InvalidLinkName(name.to_string())),
        )
    }

    fn build_with(
        name: &str,
        configure: impl FnOnce(&mut Self) -> Result<(), FormatError>,
    ) -> Result<FinishedGroup, FormatError> {
        let name =
            LinkName::new(name).ok_or_else(|| FormatError::InvalidLinkName(name.to_string()))?;
        let mut builder = Self::from_name(Ok(LinkNameBuf::from(name)));
        configure(&mut builder)?;
        if builder.name.as_ref().ok().map(LinkNameBuf::as_link_name) != Some(name) {
            builder.name = Ok(LinkNameBuf::from(name));
        }
        Ok(builder.finish())
    }

    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) {
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::Verbatim {
                message,
                committed_datatype_target,
            },
        );
    }

    fn set_attr_var_len_verbatim(
        &mut self,
        mut message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError> {
        message.raw_data = data::vl_string_reference_bytes(&strings)?;
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::VerbatimVarLen {
                message,
                strings,
                committed_datatype_target,
            },
        );
        Ok(())
    }
}

/// A finished group ready for the file writer.
#[must_use = "add the finished group to its parent"]
pub struct FinishedGroup {
    /// The parsed link name, or the error to return when writing a detached group.
    pub(crate) name: Result<LinkNameBuf, FormatError>,
    pub(crate) link_phase_change: LinkPhaseChange,
    pub(crate) datasets: Vec<DatasetBuilder>,
    pub(crate) sub_groups: Vec<FinishedGroup>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) committed: Vec<CommittedDatatype>,
}

/// The owned fields extracted from a [`FinishedGroup`] through [`FinishedGroupExt::into_parts`].
pub(crate) struct FinishedGroupParts {
    /// The parsed link name, or the error to return when writing a detached group.
    pub(crate) name: Result<LinkNameBuf, FormatError>,
    pub(crate) link_phase_change: LinkPhaseChange,
    pub(crate) datasets: Vec<DatasetBuilder>,
    pub(crate) sub_groups: Vec<FinishedGroup>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) committed: Vec<CommittedDatatype>,
}

/// Crate-internal inspection and destructuring for [`FinishedGroup`].
pub(crate) trait FinishedGroupExt: Sized {
    /// Returns the group's staged attribute specifications.
    fn attrs(&self) -> &AttributeSpecs;

    /// Consumes this group and returns its owned fields.
    fn into_parts(self) -> FinishedGroupParts;
}

impl FinishedGroupExt for FinishedGroup {
    fn attrs(&self) -> &AttributeSpecs {
        &self.attrs
    }

    fn into_parts(self) -> FinishedGroupParts {
        let Self {
            name,
            link_phase_change,
            datasets,
            sub_groups,
            attrs,
            committed,
        } = self;
        FinishedGroupParts {
            name,
            link_phase_change,
            datasets,
            sub_groups,
            attrs,
            committed,
        }
    }
}

/// A datatype to be written as its own named object, which datasets and
/// attributes then reference instead of encoding the type again.
pub(crate) struct CommittedDatatype {
    /// Link name within the owning group.
    pub(crate) name: String,
    pub(crate) datatype: Datatype,
}

/// Records a decoded attribute value and the path of its committed datatype.
///
/// The writer encodes the value during file serialization and checks it against the committed
/// datatype before placing objects. Variable-length strings use newly staged heap collections.
pub(crate) fn committed_attr_spec(value: AttrValue, path: &str) -> AttrSpec {
    AttrSpec::CommittedValue {
        value,
        target: ObjectTarget::Path(ObjectPathBuf::parse(path)),
    }
}

/// The value reserved for an unlimited maximum dimension.
///
/// `H5Screate_simple` rejects this value in current dimensions (`H5S.c`, HDF5 1.14.6).
pub(crate) const UNLIMITED_DIMENSION: u64 = u64::MAX;

/// The largest dataset rank accepted by the writer.
///
/// `H5Screate_simple` uses `H5S_MAX_RANK` for this bound (`H5S.c`, HDF5 1.14.6).
pub(crate) const MAX_DATASET_RANK: u8 = 32;

#[cfg(test)]
mod tests;
