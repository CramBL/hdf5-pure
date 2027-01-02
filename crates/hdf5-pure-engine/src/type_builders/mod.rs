//! Builder types for HDF5 datatypes, attributes, datasets, and groups.
//!
//! Extracted from `file_writer.rs` to keep modules under the line limit.

use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use core::fmt;
use core::slice;

use core::num::{NonZeroU16, NonZeroU32, NonZeroUsize};

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::ArrayType;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::H5Compound;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::ReferenceType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_core::SoftLink;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_data::__private::{self as data, ComplexComponent, PrimitiveBytes as _};
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GLOBAL_HEAP_MAX_OBJECTS;
use hdf5_pure_format::__private::GLOBAL_HEAP_MIN_COLLECTION_SIZE;
use hdf5_pure_format::__private::GlobalHeapCollectionWriter;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::VariableLengthDescriptor;

use crate::LinkPhaseChange;
use crate::chunked_write::{ChunkMeta, ChunkOptions, ChunkProvider, FilterKind};
use crate::creation_order::CreationOrder;
use crate::dataset_request::{PreparedBytes, PreparedElements, PreparedStorage, StagedFill};
use crate::error::FormatError;
use crate::filter_pipeline::RetainedFilterPipeline;
use crate::object_path::ObjectPathBuf;
use crate::object_path::ObjectTarget;
use crate::object_path::PathComponent;
use crate::object_path::PathComponentBuf;

mod contents;
mod group_contents;
mod link_order;
#[cfg(feature = "ndarray")]
mod ndarray;
mod producer;
#[cfg(test)]
pub(crate) mod test_util;
mod zfp;

pub(crate) use self::contents::{DatasetContents, ReplaceableKind};
pub(crate) use self::group_contents::{
    GroupContents, GroupLinkExtras, StagedSymbolicLink, StagedSymbolicTarget,
};
pub(crate) use self::link_order::{ChildLink, ChildLinkCounts, ChildLinkOrder};
pub use self::producer::ContiguousProductionPlan;
pub(crate) use self::producer::ProducedPayload;
pub use self::producer::{DatasetBlock, DatasetDataProducer};

#[deprecated(note = "use `Datatype::f64()` instead")]
pub fn make_f64_type() -> Datatype {
    Datatype::f64()
}

#[deprecated(note = "use `Datatype::f32()` instead")]
pub fn make_f32_type() -> Datatype {
    Datatype::f32()
}

#[deprecated(note = "use `Datatype::i32()` instead")]
pub fn make_i32_type() -> Datatype {
    Datatype::i32()
}

#[deprecated(note = "use `Datatype::i64()` instead")]
pub fn make_i64_type() -> Datatype {
    Datatype::i64()
}

#[deprecated(note = "use `Datatype::u8()` instead")]
pub fn make_u8_type() -> Datatype {
    Datatype::u8()
}

#[deprecated(note = "use `Datatype::i8()` instead")]
pub fn make_i8_type() -> Datatype {
    Datatype::i8()
}

#[deprecated(note = "use `Datatype::i16()` instead")]
pub fn make_i16_type() -> Datatype {
    Datatype::i16()
}

#[deprecated(note = "use `Datatype::u16()` instead")]
pub fn make_u16_type() -> Datatype {
    Datatype::u16()
}

#[deprecated(note = "use `Datatype::u32()` instead")]
pub fn make_u32_type() -> Datatype {
    Datatype::u32()
}

#[deprecated(note = "use `Datatype::u64()` instead")]
pub fn make_u64_type() -> Datatype {
    Datatype::u64()
}

pub(crate) fn make_object_reference_type() -> Datatype {
    Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    ))
}

/// Constructs a null-terminated variable-length string datatype.
///
/// The parent datatype is an unsigned one-byte integer in little-endian byte order.
pub(crate) fn make_vlen_string_type(charset: CharacterSet) -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        charset,
    ))
}

/// One attribute specification per staged name, in first insertion order.
#[derive(Debug, Default)]
pub struct AttributeSpecs {
    entries: Vec<(String, AttrSpec)>,
    indices: BTreeMap<String, usize>,
}

impl AttributeSpecs {
    /// Replaces a complete specification at its first insertion position or appends a new name.
    pub fn insert(&mut self, name: String, spec: AttrSpec) {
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
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if a committed datatype target path is invalid.
    pub fn committed_datatype_targets(&self) -> Result<Vec<(usize, ObjectTarget)>, FormatError> {
        let mut targets = Vec::new();
        for (index, (_, spec)) in self.iter().enumerate() {
            if let Some(target) = spec.committed_datatype_target()? {
                targets.push((index, target.clone()));
            }
        }
        Ok(targets)
    }

    /// Iterates over the index and strings of each variable-length string attribute, in first
    /// insertion order.
    pub fn var_len_strings(&self) -> impl Iterator<Item = (usize, &[String])> {
        self.iter()
            .enumerate()
            .filter_map(|(index, (_, spec))| Some((index, spec.var_len_strings()?)))
    }

    /// Iterates in first insertion order.
    pub fn iter(&self) -> slice::Iter<'_, (String, AttrSpec)> {
        self.entries.iter()
    }

    /// Returns the number of distinct staged names.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no attributes are staged.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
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
/// encoding for it: that is [`Value`](AttrSpec::Value), and the encoding it
/// gets is whatever `build_attr_message` picks for the variant.
///
/// [`Verbatim`](AttrSpec::Verbatim) carries an already-encoded message instead,
/// so the datatype, dataspace and element bytes reach the file exactly as
/// given. Repack uses it to copy an attribute across without routing it through
/// [`AttrValue`], which is a decoded view and cannot express a byte order, a
/// sub-width precision, a rank above one, or a string's padding, every one of
/// which the value path would therefore rewrite (see [`AttrValue`]'s docs on
/// what a decode does not recover).
///
/// The element bytes are copied as-is, so a verbatim message is only correct for
/// a datatype whose bytes mean the same thing in another file: anything holding
/// a global-heap reference or an object address must not take this path, since
/// those addresses point into the *source*. Repack decides that with
/// `attr_bytes_are_position_independent`.
#[derive(Debug)]
pub enum AttrSpec {
    /// A decoded value whose attribute refers to a committed datatype.
    CommittedValue {
        value: AttrValue,
        target: Result<ObjectTarget, Box<FormatError>>,
    },
    /// A decoded value the writer encodes with `build_attr_message`.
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
    /// datatype and dataspace *can* travel (they say "variable-length UTF-8",
    /// or "scalar"), while its element bytes cannot, because they address the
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
    pub fn to_message(&self, name: &str) -> Result<AttributeMessage, FormatError> {
        match self {
            Self::CommittedValue { value, target } => {
                if let Err(error) = target {
                    return Err(error.as_ref().clone());
                }
                let mut message = build_attr_message(name, value)?;
                message.datatype_location = DatatypeLocation::Committed(RelativeAddress::ZERO);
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
                    message.datatype_location = DatatypeLocation::Committed(RelativeAddress::ZERO);
                }
                Ok(message)
            }
        }
    }

    /// Returns the committed datatype target, or `None` if the message keeps its own datatype
    /// location.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if a committed datatype target path is invalid.
    pub fn committed_datatype_target(&self) -> Result<Option<&ObjectTarget>, FormatError> {
        match self {
            Self::CommittedValue { target, .. } => target
                .as_ref()
                .map(Some)
                .map_err(|error| error.as_ref().clone()),
            Self::Value(_) => Ok(None),
            Self::Verbatim {
                committed_datatype_target,
                ..
            }
            | Self::VerbatimVarLen {
                committed_datatype_target,
                ..
            } => Ok(committed_datatype_target.as_ref()),
        }
    }

    /// The variable-length strings whose global-heap collections the writer must
    /// build and patch, or `None` when the attribute needs no heap.
    pub fn var_len_strings(&self) -> Option<&[String]> {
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
        name: name.to_owned(),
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
        name: name.to_owned(),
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
/// Returns the errors of `build_global_heap_collections_from_bytes`.
pub(crate) fn build_global_heap_collections(
    strings: &[String],
) -> Result<Vec<Vec<u8>>, FormatError> {
    let objects: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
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
pub enum VlStringElement {
    /// A null reference: length 0, undefined heap address, no heap object.
    Null,
    /// A heap object holding these exact bytes (possibly empty).
    Bytes(Vec<u8>),
}

/// 16-byte size of a single VL global-heap reference (8-byte offsets):
/// length(4) + collection address(8) + object index(4).
pub(crate) const VL_REF_SIZE: usize = 16;

/// Staged variable-length dataset/attribute element data: the element bytes
/// (carrying VL references with placeholder heap addresses) plus the global heap
/// collections holding the non-null elements' bytes.
///
/// The non-null elements' bytes become heap objects in order, packed
/// [`GLOBAL_HEAP_MAX_OBJECTS`] to a collection, and each reference stores its
/// object's 1-based index within its own collection, matching
/// `build_global_heap_collections_from_bytes`. Null elements carry a zero
/// address and object index 0, and are never patched so they read back as null.
/// The element bytes are returned beside this value. A dataset stores both in [`PreparedBytes`].
#[derive(Debug)]
pub struct VlStringStaging {
    /// The serialized global heap collections holding the non-null objects, in
    /// the order their objects appear. Empty when there are no such objects.
    pub collections: Vec<Vec<u8>>,
    /// Byte offset within the element bytes of each reference that refers to a heap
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
    // Collect the non-null payloads in order. Their positions become the heap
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
                VariableLengthDescriptor::new(widths.offsets, 0, RelativeAddress::new(0), 0)?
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
                    RelativeAddress::new(0),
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
    // object, so it gets no collection at all: there is nothing to patch and a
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

/// Stages the global-heap collections for a dataset whose datatype
/// *contains* variable-length members (a compound with a VL member, or an array
/// of such compounds).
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
/// Returns the errors of `build_global_heap_collections_from_bytes` for collection encoding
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
                VariableLengthDescriptor::new(OffsetWidth::Eight, 0, RelativeAddress::new(0), 0)?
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
                    RelativeAddress::new(0),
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
/// Collection order and object boundaries follow `build_global_heap_collections_from_bytes`.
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
            RelativeAddress::new(*address),
            offsets,
        )?;
    }
    Ok(())
}

/// Writes placed heap addresses into selected variable-length references at `offsets`.
///
/// The entries of `patches` identify reference starts in `raw`, in heap-object order.
/// Collection boundaries follow `build_global_heap_collections_from_bytes`.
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
            RelativeAddress::new(*address),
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
        if let Some(newest) = &mut self.newest
            && let Some(index) = newest.push(object)?
        {
            return Ok(HeapLocation {
                collection: self.full.len(),
                index,
            });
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
        let stored_address = RelativeAddress::new(*address);
        let existing = VariableLengthDescriptor::decode_frame(reference, offsets)?;
        let updated = VariableLengthDescriptor::new(
            offsets,
            existing.element_count(),
            stored_address,
            NonZeroU32::from(location.index).get(),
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

/// Configuration for SHINES hash metadata.
#[cfg(feature = "provenance")]
#[derive(Debug, Clone)]
pub(crate) struct ProvenanceConfig {
    pub creator: String,
    pub timestamp: String,
    pub source: Option<String>,
}

/// Everything [`DatasetBuilderExt::with_raw_chunks_lazy`] needs to re-emit a chunked
/// dataset by copying its source chunks verbatim (no decode/re-encode): the
/// per-chunk sizes/masks (enough to plan the destination layout without reading
/// any bytes), a provider that yields each chunk's bytes on demand at write time,
/// the source filter-pipeline message and layout flags, and the chunk geometry.
/// Built by repack from a source `Dataset`.
pub(crate) struct RawChunkPayload {
    /// Logical chunk dimensions (rank entries, not the trailing element size).
    pub chunk_dims: Vec<u64>,
    /// Datatype element size in bytes, proven non-zero.
    pub element_size: NonZeroUsize,
    /// The layout flags of the source, which the destination layout message stores.
    pub flags: ChunkedLayoutFlags,
    /// The verbatim source `FilterPipeline` message bytes, if the source had one.
    pub pipeline_message: Option<RetainedFilterPipeline<'static>>,
    /// Per-chunk sizes + filter masks in dense row-major grid order, one per slot.
    pub meta: Vec<ChunkMeta>,
    /// Yields each chunk's compressed bytes on demand during the write, so no
    /// more than one chunk's bytes are resident. Owns its source (e.g. an
    /// `Arc<File>`), so it carries no borrowed lifetime.
    ///
    /// Wrapped in [`AssertUnwindSafe`](core::panic::AssertUnwindSafe) so the
    /// boxed trait object does not strip `UnwindSafe` or `RefUnwindSafe` from
    /// `DatasetBuilder::contents` or the containing [`crate::FileBuilder`]
    /// and [`GroupBuilder`]. The assertion is sound:
    /// the provider performs only immutable reads and keeps state consistent on
    /// a panic. `ChunkProvider: Send + Sync` preserves `Send` and `Sync`.
    pub provider: core::panic::AssertUnwindSafe<Box<dyn ChunkProvider>>,
}

impl fmt::Debug for RawChunkPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawChunkPayload")
            .field("chunk_dims", &self.chunk_dims)
            .finish_non_exhaustive()
    }
}

/// One element of an object-reference dataset written through the builder.
///
/// A reference identifies an object by path or source index, resolved to its destination
/// address during serialization, or stores a raw address verbatim.
/// The raw form preserves a null reference (address 0) or an undefined reference
/// (`HADDR_UNDEF`, all-ones) exactly, which a faithful rewrite (repack) needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectRefTarget {
    /// Resolve to the destination address of the object at this path.
    Path(ObjectPathBuf),
    /// The address written into the element verbatim: zero for a null
    /// reference, and the undefined address for a reference to no object.
    Raw(RelativeAddress),
    /// Resolves the destination address of the indexed source object during repacking.
    SourceIndex(usize),
}

/// One object-reference address to resolve during serialization, and where in
/// the dataset's element bytes it sits.
///
/// The offset is explicit so that a reference embedded in a larger element
/// (a compound member, or an array entry) is rewritten in place alongside the
/// fixed-size bytes around it. A dataset
/// whose datatype *is* an object reference simply has one patch every 8 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectRefPatch {
    /// Byte offset of the 8-byte address within the dataset's element bytes.
    pub byte_offset: usize,
    /// What to write there.
    pub target: ObjectRefTarget,
}

/// Write a resolved object-reference address into a dataset's element bytes.
///
/// The offset comes from the datatype's own layout and `raw` is sized from the
/// same datatype, so a slot that does not fit means the two disagree: a bug in
/// whoever staged them, not input this can correct. The debug assertion catches
/// that in the test suite. In release the write is skipped to avoid
/// corrupting a neighboring field. Note what a skip leaves behind depends on the
/// caller: placeholder zeros (a null reference) for a dataset staged by
/// [`DatasetBuilderExt::with_object_references`], but the *source's* address for one
/// staged by [`DatasetBuilderExt::with_embedded_object_references`], whose buffer is
/// the source's element bytes. Neither is reachable without the assertion firing
/// first.
pub(crate) fn write_reference_address(
    raw: &mut [u8],
    byte_offset: usize,
    address: RelativeAddress,
) {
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
/// [`with_data`](Self::with_data) writes any [`H5Element`](crate::H5Element) slice, covering
/// numeric scalars, fixed byte arrays, and [`FixedAscii`](hdf5_pure_core::FixedAscii) strings,
/// while dedicated setters cover strings, compound, enumeration, array, complex, and reference
/// types. Each setter sets both the dataset's data and its HDF5 datatype, and defaults the shape
/// to the 1-D `[len]` unless [`with_shape`](Self::with_shape) has already set one. All integer
/// and float types are written little-endian.
///
/// | Method | HDF5 type |
/// |---|---|
/// | [`with_data`](Self::with_data) (`f32`, `f64`, signed and unsigned 8/16/32/64-bit integers, `[u8; N]`, [`FixedAscii`](hdf5_pure_core::FixedAscii)) | Inferred from the element type |
/// | [`with_ascii_strings`](Self::with_ascii_strings) / [`with_strings`](Self::with_strings) (and their `_sized` forms) | Fixed-width strings, null-padded, ASCII or UTF-8 |
/// | [`with_vlen_strings`](Self::with_vlen_strings) / [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings) | Variable-length strings, UTF-8 or ASCII (global heap) |
/// | [`with_complex32_data`](Self::with_complex32_data) | Compound `{real: f32, imag: f32}` |
/// | [`with_complex64_data`](Self::with_complex64_data) | Compound `{real: f64, imag: f64}` |
/// | [`with_compound_data`](Self::with_compound_data) | Arbitrary compound types (explicit datatype + raw bytes) |
/// | [`with_compound_values`](Self::with_compound_values) | Safely encoded compound values and tuples (field by field) |
/// | [`with_enum_i32_data`](Self::with_enum_i32_data) / [`with_enum_u8_data`](Self::with_enum_u8_data) | Enumeration types |
/// | [`with_array_data`](Self::with_array_data) | Fixed-size array types |
/// | [`with_path_references`](Self::with_path_references) | Object references (resolved by path) |
/// | `with_data_producer` | Fixed-size, self-contained types (produced on demand by block) |
/// | [`with_data`](Self::with_data) / [`with_raw_data`](Self::with_raw_data) with no elements, and [`with_shape`](Self::with_shape) | Empty datasets |
///
/// ```rust
/// use hdf5_pure_engine::FileBuilder;
///
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("temperature")
///     .with_data(&[22.5, 23.1, 21.8])
///     .with_shape(&[3]);
/// let bytes = builder.finish()?;
/// assert_eq!(&bytes[..4], b"\x89HDF");
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
///
/// [`with_complex32_data`](Self::with_complex32_data) and
/// [`with_complex64_data`](Self::with_complex64_data) accept `&[(f32, f32)]` / `&[(f64, f64)]` and
/// store each pair as a two-field compound. [`with_compound_data`](Self::with_compound_data) takes
/// an explicit [`Datatype`], the raw element bytes, and the element count, so the caller is
/// responsible for the bytes matching the datatype's on-disk layout.
/// [`with_array_data`](Self::with_array_data) takes the array's base [`Datatype`], the array
/// dimensions, the raw element bytes, and the element count, and builds the [`Datatype::Array`]
/// itself. [`with_compound_values`](Self::with_compound_values) is the safe alternative for
/// [`H5Compound`] types and tuples of [`hdf5_pure_core::H5CompoundField`] values: it encodes each
/// field explicitly without copying Rust struct or tuple padding.
/// [`with_enum_i32_data`](Self::with_enum_i32_data) /
/// [`with_enum_u8_data`](Self::with_enum_u8_data) take a datatype (built with
/// [`hdf5_pure_core::EnumTypeBuilder`])
/// plus the raw values.
///
/// One lower-level method sits under those,
/// [`with_raw_data(datatype, raw_data, num_elements)`](Self::with_raw_data), which writes an
/// explicit datatype and its raw bytes verbatim, and
/// [`with_compound_data`](Self::with_compound_data) delegates to it.
/// [`FileBuilder`](crate::FileBuilder) rejects raw bytes of a datatype that contains
/// variable-length data or references, as described on [`with_raw_data`](Self::with_raw_data).
///
/// `with_data_producer` stages a `DatasetDataProducer` that
/// generates contiguous element bytes on demand during file emission, one block at a time.
///
/// [`with_unallocated_storage`](Self::with_unallocated_storage) declares a datatype and shape
/// without supplying element data. Chunk geometry, filters, maximum shape, and fill settings
/// can be configured separately.
pub struct DatasetBuilder {
    pub(crate) name: String,
    /// The datatype, storage, or deferred error that preparation reads, or `None` before a setter
    /// stages one.
    pub(crate) contents: Option<DatasetContents>,
    pub(crate) shape: Option<Vec<u64>>,
    pub(crate) maxshape: Option<Vec<MaxExtent>>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) chunk_options: ChunkOptions,
    /// A fill element with its typed or source-derived storage encoding, pending preparation.
    /// The parser checks its encoding and byte width against the final dataset datatype.
    /// `None` selects the library-default fill value.
    pub(crate) fill: Option<StagedFill>,
    /// The fill time policy for the dataset. `None` defaults to [`FillTime::IfSet`].
    pub(crate) fill_time: Option<FillTime>,
    /// The committed datatype target for this dataset's element type, or `None` to encode the
    /// type in the header.
    pub(crate) committed_datatype_target: Option<Result<ObjectTarget, Box<FormatError>>>,
    #[cfg(feature = "provenance")]
    pub(crate) provenance: Option<ProvenanceConfig>,
}

impl DatasetBuilder {
    /// Sets this dataset's element datatype to reference the committed datatype at `path`.
    ///
    /// The dataset still declares its element datatype through a data setter, such as
    /// [`with_data`](Self::with_data), or through
    /// [`with_unallocated_storage`](Self::with_unallocated_storage). The writer stores that
    /// datatype as a reference to the committed object.
    ///
    /// `path` is resolved from the file root, with an optional leading `/`. When creating a new
    /// file with [`FileBuilder`](crate::FileBuilder), the writer resolves `path` against datatypes
    /// staged with [`FileBuilder::commit_datatype`](crate::FileBuilder::commit_datatype) or
    /// [`GroupBuilder::commit_datatype`]. When creating a dataset in place with
    /// [`Group::create_dataset`](crate::Group::create_dataset) or
    /// [`StagedGroup::create_dataset`](crate::StagedGroup::create_dataset),
    /// [`File::commit`](crate::File::commit) resolves `path` against surviving or same-commit
    /// datatypes from [`Group::commit_datatype`](crate::Group::commit_datatype) or
    /// [`StagedGroup::commit_datatype`](crate::StagedGroup::commit_datatype).
    ///
    /// File finalization and [`File::commit`](crate::File::commit) return
    /// [`FormatError::UnknownCommittedDatatype`] if `path` does not identify a committed
    /// datatype, and [`FormatError::CommittedDatatypeMismatch`] if the dataset's declared
    /// datatype differs from it, including its serialized encoding. File finalization and editor
    /// staging return [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL
    /// byte. [`Dataset::write_staged`](crate::Dataset::write_staged) rejects this option with
    /// [`Error::EditUnsupported`](crate::Error::EditUnsupported).
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Datatype;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.commit_datatype("sample_t", Datatype::i32());
    /// builder
    ///     .create_dataset("values")
    ///     .with_data(&[1_i32, 2, 3])
    ///     .with_committed_datatype("sample_t");
    ///
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("values")?.read::<i32>()?, [1, 2, 3]);
    /// assert_eq!(file.root().named_datatype_references("sample_t")?, 2);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn with_committed_datatype(&mut self, path: &str) -> &mut Self {
        self.committed_datatype_target = Some(
            ObjectPathBuf::parse(path)
                .map(ObjectTarget::Path)
                .map_err(Box::new),
        );
        self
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
    /// use hdf5_pure_core::FillTime;
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("data")
    ///     .with_data(&[1, 2, 3])
    ///     .with_fill_time(FillTime::Never);
    /// let bytes = fb.finish().unwrap();
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
    pub fn with_fill_time(&mut self, fill_time: FillTime) -> &mut Self {
        self.fill_time = Some(fill_time);
        self
    }

    /// Stages an attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`, including its
    /// serialized encoding. The writer or [`File::commit`](crate::File::commit) resolves `path`
    /// from the file root, with an optional leading `/`, against committed datatypes staged in
    /// [`FileBuilder`](crate::FileBuilder) when writing a new file, or against surviving or
    /// same-commit committed datatypes when creating a dataset with
    /// [`Group::create_dataset`](crate::Group::create_dataset) or
    /// [`StagedGroup::create_dataset`](crate::StagedGroup::create_dataset).
    ///
    /// File finalization and [`File::commit`](crate::File::commit) return
    /// [`FormatError::UnknownCommittedDatatype`] if `path` does not identify a committed
    /// datatype, and [`FormatError::CommittedDatatypeMismatch`] if `value` disagrees with it. File
    /// finalization and editor staging return [`FormatError::InvalidLinkName`] if any component
    /// of `path` contains a NUL byte. [`Dataset::write_staged`](crate::Dataset::write_staged)
    /// rejects attributes with [`Error::EditUnsupported`](crate::Error::EditUnsupported).
    /// See [`Self::set_attr`] for replacement and ordering.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{AttrValue, Datatype};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.commit_datatype("sample_t", Datatype::i32());
    /// builder
    ///     .create_dataset("values")
    ///     .with_data(&[1_i32, 2, 3])
    ///     .set_attr_committed("tag", AttrValue::I32(7), "sample_t");
    ///
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(
    ///     file.dataset("values")?.attr("tag")?.unwrap().value()?,
    ///     AttrValue::I32(7)
    /// );
    /// assert_eq!(file.root().named_datatype_references("sample_t")?, 2);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) -> &mut Self {
        self.attrs
            .insert(name.to_owned(), committed_attr_spec(value, path));
        self
    }

    /// Sets the dataset's datatype to [`Datatype::f64`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<f64>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<f64>` instead")]
    pub fn with_f64_data(&mut self, data: &[f64]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::f32`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<f32>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<f32>` instead")]
    pub fn with_f32_data(&mut self, data: &[f32]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::i32`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<i32>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<i32>` instead")]
    pub fn with_i32_data(&mut self, data: &[i32]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::i64`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<i64>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<i64>` instead")]
    pub fn with_i64_data(&mut self, data: &[i64]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::u8`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<u8>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<u8>` instead")]
    pub fn with_u8_data(&mut self, data: &[u8]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::i8`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<i8>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<i8>` instead")]
    pub fn with_i8_data(&mut self, data: &[i8]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::i16`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<i16>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<i16>` instead")]
    pub fn with_i16_data(&mut self, data: &[i16]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::u16`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<u16>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<u16>` instead")]
    pub fn with_u16_data(&mut self, data: &[u16]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::u32`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<u32>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<u32>` instead")]
    pub fn with_u32_data(&mut self, data: &[u32]) -> &mut Self {
        self.with_data(data)
    }

    /// Sets the dataset's datatype to [`Datatype::u64`] and copies `data` in row-major order.
    ///
    /// Equivalent to [`with_data::<u64>`](Self::with_data).
    #[deprecated(note = "use `DatasetBuilder::with_data::<u64>` instead")]
    pub fn with_u64_data(&mut self, data: &[u64]) -> &mut Self {
        self.with_data(data)
    }

    /// Writes an object reference dataset from 8-byte object header addresses.
    ///
    /// Each address is *relative to the file's base address*, which is the form HDF5
    /// stores and the form a reference read back out of a file carries. The two
    /// coincide on a file with no userblock. On one with a userblock (every
    /// MATLAB v7.3 `.mat`), an absolute offset here would be wrong by the
    /// userblock's size.
    ///
    /// An address is valid only in the file that contains the object. For nonempty `addresses`,
    /// [`FileBuilder::finish`](crate::FileBuilder::finish) and the other output methods report
    /// [`FormatError::DatasetRawDataDatatypeUnsupported`]. Use
    /// [`with_path_references`](Self::with_path_references) to write references in a new file.
    ///
    /// The editor writes the addresses as given for a file from `File::open_rw` or
    /// `File::create` with 8-byte addresses, without checking that they refer to objects.
    /// `File::commit` returns [`Error::EditUnsupported`](crate::Error::EditUnsupported) for the
    /// address of an object that the same commit deletes or moves. In a file with 2- or 4-byte
    /// addresses, staging returns [`FormatError::ReferenceWidthUnsupported`].
    ///
    /// To refer to an object that a commit moves, write the reference in a later commit.
    pub fn with_reference_data(&mut self, addresses: &[u64]) -> &mut Self {
        let mut b = Vec::with_capacity(addresses.len() * 8);
        for &addr in addresses {
            b.extend_from_slice(&addr.to_le_bytes());
        }
        self.with_raw_data(make_object_reference_type(), b, addresses.len() as u64)
    }

    /// Writes an object reference dataset whose elements refer to the objects `paths`
    /// identifies, each path from the root group, such as `"#refs#/child1"`.
    ///
    /// The method sets the datatype to an 8-byte object reference. To store the references in
    /// arrays or compounds, call [`with_dtype`](Self::with_dtype) and
    /// [`with_shape`](Self::with_shape) afterwards. `with_dtype` is deprecated, and no other
    /// method writes path references in arrays or compounds.
    ///
    /// File finalization and editor staging return [`FormatError::InvalidLinkName`] if any
    /// component of a path in `paths` contains a NUL byte. They return
    /// [`FormatError::LogicalShapeDataMismatch`] if
    /// the elements do not take up 8 bytes per path in total. If they do and `paths` is
    /// nonempty, they return [`FormatError::DatasetReferenceTargetMismatch`] for a datatype that
    /// is not made up entirely of 8-byte object references.
    ///
    /// A whole-file write resolves each path to the address of the object it identifies, and
    /// every spelling of one path identifies one object, as it does for
    /// `Group::dataset`. A path must identify an object of this
    /// file: the write emits the undefined address for every other path, which
    /// `Dataset::dereference` reports as
    /// [`FormatError::InvalidObjectReference`].
    ///
    /// A dataset staged on a file `File::open_rw` opened resolves its
    /// targets at `File::commit`, which rejects a target it is still
    /// writing, and one it deletes, with [`Error::EditUnsupported`](crate::Error::EditUnsupported).
    pub fn with_path_references(&mut self, paths: &[&str]) -> &mut Self {
        let mut targets = Vec::with_capacity(paths.len());
        for path in paths {
            match ObjectPathBuf::parse(path) {
                Ok(parsed) => targets.push(ObjectRefTarget::Path(parsed)),
                Err(error) => return self.stage_elements(paths.len() as u64, Err(error)),
            }
        }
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

    /// Writes a compound dataset from an explicit datatype and its raw element bytes.
    ///
    /// The requirements of [`with_raw_data`](Self::with_raw_data) apply, including the
    /// restriction on members that contain variable-length data or references.
    pub fn with_compound_data(
        &mut self,
        datatype: Datatype,
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        self.with_raw_data(datatype, raw_data, num_elements)
    }

    /// Writes a dataset from an explicit datatype and its raw element bytes.
    ///
    /// The lowest-level data entry point: `raw_data` is written verbatim as the
    /// dataset's storage, interpreted by `datatype`, so the caller is
    /// responsible for the bytes matching the datatype's on-disk layout (little
    /// endian, `num_elements` elements each of the datatype's size). The shape
    /// defaults to `[num_elements]` unless [`with_shape`](Self::with_shape) sets it.
    ///
    /// A variable-length or reference element stores a file address, which is valid only in the
    /// file that the bytes come from. For nonempty `raw_data` of a datatype that contains
    /// variable-length data or references,
    /// [`FileBuilder::finish`](crate::FileBuilder::finish) and the other output methods report
    /// [`FormatError::DatasetRawDataDatatypeUnsupported`]. Use
    /// [`with_vlen_strings`](Self::with_vlen_strings) or
    /// [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings) to write variable-length
    /// strings and [`with_path_references`](Self::with_path_references) to write object
    /// references.
    ///
    /// The editor accepts raw bytes for a file from `File::open_rw` or `File::create`, and their
    /// addresses must be valid in that file. It accepts variable-length data without references.
    /// In a file with 8-byte addresses, it also accepts 8-byte object references stored directly
    /// in the element, including compound members and array entries. `File::commit` returns
    /// [`Error::EditUnsupported`](crate::Error::EditUnsupported) for other references. In a file
    /// with 2- or 4-byte addresses, staging any reference datatype returns
    /// [`FormatError::ReferenceWidthUnsupported`].
    pub fn with_raw_data(
        &mut self,
        datatype: Datatype,
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        self.stage_elements(num_elements, Ok((datatype, PreparedBytes::new(raw_data))))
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
    /// A later declaration replaces this one. Element data conflicts with it, in either order, and
    /// so does a producer that [`with_data_producer`](Self::with_data_producer) staged before it.
    /// File finalization and editor staging then return
    /// [`FormatError::ConflictingDatasetStorage`], or the first error if either call failed. No
    /// later call clears the error. Element checksums require data for a nonempty dataset.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{Datatype, MaxExtent};
    /// use hdf5_pure_engine::{Error, FileBuilder};
    ///
    /// fn main() -> Result<(), Error> {
    ///     let mut builder = FileBuilder::new();
    ///     builder
    ///         .create_dataset("temperature")
    ///         .with_unallocated_storage(Datatype::f64(), &[100, 8])
    ///         .with_chunks(&[10, 8])
    ///         .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(8)?]);
    ///     let bytes = builder.finish()?;
    ///     assert_eq!(&bytes[..4], b"\x89HDF");
    ///     Ok(())
    /// }
    /// ```
    ///
    /// Creates an empty dataset and appends its first values:
    ///
    /// ```
    /// use hdf5_pure_core::{Datatype, MaxExtent};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("temperature.h5");
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("temperature")
    ///     .with_unallocated_storage(Datatype::f64(), &[0])
    ///     .with_chunks(&[512])
    ///     .with_maxshape(&[MaxExtent::unlimited()]);
    /// builder.write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let mut dataset = file.dataset("temperature")?;
    /// assert_eq!(dataset.shape()?, [0]);
    /// assert!(dataset.chunks()?.is_empty());
    /// dataset.append(&[18.5_f64, 19.0])?;
    /// assert_eq!(dataset.read::<f64>()?, [18.5, 19.0]);
    /// drop(dataset);
    /// file.close()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_unallocated_storage(&mut self, datatype: Datatype, dims: &[u64]) -> &mut Self {
        self.shape = Some(dims.to_vec());
        self.stage_contents(DatasetContents::Staged {
            datatype,
            storage: PreparedStorage::Elements(PreparedElements::Unallocated),
        })
    }

    /// Encodes a slice of compound values field by field.
    ///
    /// Encodes each element into an exact-sized slice matching [`H5Compound::datatype`]. Built-in
    /// tuple implementations cover numeric primitives, [`hdf5_pure_core::FixedAscii`], fixed-size
    /// arrays, and nested tuples, encoding numeric fields in little-endian byte order. User-defined
    /// implementations follow their datatype's layout and size requirements. No Rust struct or
    /// tuple padding is copied into the file.
    ///
    /// File finalization and editor staging return [`FormatError::ValueTooLargeForPlatform`] if the
    /// element size or total byte length exceeds `usize::MAX`, or propagate errors from
    /// [`H5Compound::datatype`] and [`H5Compound::encode`]. A later data setter clears the error
    /// unless a declaration, such as [`with_unallocated_storage`](Self::with_unallocated_storage),
    /// or a data producer was also staged.
    pub fn with_compound_values<T: H5Compound>(&mut self, values: &[T]) -> &mut Self {
        self.stage_elements(
            values.len() as u64,
            data::encode_compound_slice(values)
                .map(|(datatype, raw)| (datatype, PreparedBytes::new(raw))),
        )
    }

    /// Write an enum dataset with i32 values.
    pub fn with_enum_i32_data(&mut self, datatype: Datatype, values: &[i32]) -> &mut Self {
        let mut raw = Vec::with_capacity(values.len() * 4);
        i32::append_le(values, &mut raw);
        self.with_raw_data(datatype, raw, values.len() as u64)
    }

    /// Write an enum dataset with u8 values.
    pub fn with_enum_u8_data(&mut self, datatype: Datatype, values: &[u8]) -> &mut Self {
        self.with_raw_data(datatype, values.to_vec(), values.len() as u64)
    }

    /// Stages variable-length UTF-8 strings in global-heap objects.
    ///
    /// The shape defaults to `[values.len()]` unless [`with_shape`](Self::with_shape) sets it.
    /// For a multidimensional dataset, pass `values` in row-major order. Empty strings use
    /// zero-length heap objects. Use
    /// [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings) for the ASCII character set.
    ///
    /// [`FileBuilder::finish`](crate::FileBuilder::finish) and related output methods report
    /// [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`] bytes.
    /// A later data setter clears the error unless a declaration, such as
    /// [`with_unallocated_storage`](Self::with_unallocated_storage), or a data producer was also
    /// staged.
    pub fn with_vlen_strings(&mut self, values: &[&str]) -> &mut Self {
        self.stage_vlen_strings_with_charset(values, CharacterSet::Utf8)
    }

    /// Stages variable-length ASCII strings in global-heap objects.
    ///
    /// The shape, the order of `values`, and the errors are those of
    /// [`with_vlen_strings`](Self::with_vlen_strings). Like
    /// [`with_ascii_strings`](Self::with_ascii_strings), the method does not check that the text
    /// is ASCII, and it writes the bytes of each string as given.
    pub fn with_vlen_ascii_strings(&mut self, values: &[&str]) -> &mut Self {
        self.stage_vlen_strings_with_charset(values, CharacterSet::Ascii)
    }

    /// Stages `values` without terminators under a null-terminated variable-length string datatype.
    fn stage_vlen_strings_with_charset(
        &mut self,
        values: &[&str],
        charset: CharacterSet,
    ) -> &mut Self {
        // Staged straight from the caller's strings: owning each one first would
        // copy the whole payload for nothing (see [`stage_vl_payloads`]). Each
        // string reference stores the byte count.
        self.stage_elements(
            values.len() as u64,
            stage_vl_payloads(values.iter().map(|s| Some(s.as_bytes())), NonZeroUsize::MIN).map(
                |(references, staging)| {
                    (
                        make_vlen_string_type(charset),
                        PreparedBytes::with_references(references, None, Some(staging)),
                    )
                },
            ),
        )
    }

    /// Writes a fixed-width ASCII string dataset, sized to the longest value.
    ///
    /// Each element uses the longest string's width, with a minimum of one
    /// byte. Shorter strings are padded with zero bytes. The datatype uses
    /// ASCII and `NULLPAD`. This matches the encoding
    /// [`AttrValue::AsciiStringArray`] writes as an attribute, though dataset
    /// and attribute dataspaces may differ.
    /// `Dataset::read_string` reads them back
    /// without the caller trimming anything.
    ///
    /// The shape defaults to `[values.len()]` unless
    /// [`with_shape`](Self::with_shape) sets it. Use
    /// [`with_ascii_strings_sized`](Self::with_ascii_strings_sized) to declare an
    /// explicit width, [`with_strings`](Self::with_strings) for
    /// UTF-8, and [`with_vlen_strings`](Self::with_vlen_strings) or
    /// [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings) when elements should not
    /// share a width at all.
    ///
    /// File finalization and editor staging return [`FormatError::FixedStringTooLong`] if any
    /// string exceeds [`u32::MAX`] bytes. A later data setter clears the error unless a
    /// declaration, such as [`with_unallocated_storage`](Self::with_unallocated_storage), or a
    /// data producer was also staged.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("station")
    ///     .with_ascii_strings(&["north", "s", "east"]);
    /// let bytes = fb.finish().unwrap();
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// ```
    pub fn with_ascii_strings(&mut self, values: &[&str]) -> &mut Self {
        self.stage_fixed_strings(
            values,
            Ok(data::derived_string_width(values)),
            CharacterSet::Ascii,
        )
    }

    /// Writes a fixed-width ASCII string dataset of a declared byte width.
    ///
    /// The width-deriving [`with_ascii_strings`](Self::with_ascii_strings) sizes
    /// the datatype to the values in hand, which is the wrong rule when the
    /// values in hand are not all the values: a dataset can be extended, and a
    /// later, longer string would have nowhere to go. Declaring the width is
    /// also how a rewrite reproduces a source dataset's own `STRSIZE`, and how a
    /// writer matches a column width taken from a schema.
    ///
    /// Shorter values are zero-padded, as `NULLPAD` declares.
    ///
    /// File finalization and editor staging return [`FormatError::ZeroFixedStringWidth`] if
    /// `width` is zero, or [`FormatError::FixedStringTooLong`] if any value exceeds `width` bytes.
    /// A later data setter clears the error unless a declaration, such as
    /// [`with_unallocated_storage`](Self::with_unallocated_storage), or a data producer was also
    /// staged.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::FormatError;
    /// use hdf5_pure_engine::{Error, FileBuilder};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("station")
    ///     .with_ascii_strings_sized(&["north", "s"], 16);
    /// let bytes = fb.finish().unwrap();
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    ///
    /// // A value exceeding the declared width is rejected.
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("station")
    ///     .with_ascii_strings_sized(&["north"], 2);
    /// assert!(matches!(
    ///     fb.finish(),
    ///     Err(Error::Format(FormatError::FixedStringTooLong { index: 0, .. }))
    /// ));
    /// ```
    pub fn with_ascii_strings_sized(&mut self, values: &[&str], width: u32) -> &mut Self {
        self.stage_fixed_strings(
            values,
            data::checked_fixed_width(values, width),
            CharacterSet::Ascii,
        )
    }

    /// Writes a fixed-width UTF-8 string dataset, sized to the longest value.
    ///
    /// The UTF-8 counterpart of
    /// [`with_ascii_strings`](Self::with_ascii_strings), standing to it as
    /// [`AttrValue::StringArray`] stands to [`AttrValue::AsciiStringArray`]: the
    /// same encoding under a different charset bit. The width is a count of
    /// *bytes*, so a value with multi-byte characters takes more of it than its
    /// character count suggests.
    ///
    /// File finalization and editor staging return [`FormatError::FixedStringTooLong`] if any
    /// string exceeds [`u32::MAX`] bytes. A later data setter clears the error unless a
    /// declaration, such as [`with_unallocated_storage`](Self::with_unallocated_storage), or a
    /// data producer was also staged.
    pub fn with_strings(&mut self, values: &[&str]) -> &mut Self {
        self.stage_fixed_strings(
            values,
            Ok(data::derived_string_width(values)),
            CharacterSet::Utf8,
        )
    }

    /// Writes a fixed-width UTF-8 string dataset of a declared byte width.
    ///
    /// The UTF-8 counterpart of
    /// [`with_ascii_strings_sized`](Self::with_ascii_strings_sized), rejecting
    /// the same two ways. `width` counts bytes (not characters), and a
    /// value is measured whole: this never splits one across the width boundary,
    /// because it never truncates at all.
    ///
    /// File finalization and editor staging return the same deferred errors as
    /// [`with_ascii_strings_sized`](Self::with_ascii_strings_sized). A later data setter clears
    /// the error unless a declaration, such as
    /// [`with_unallocated_storage`](Self::with_unallocated_storage), or a data producer was also
    /// staged.
    pub fn with_strings_sized(&mut self, values: &[&str], width: u32) -> &mut Self {
        self.stage_fixed_strings(
            values,
            data::checked_fixed_width(values, width),
            CharacterSet::Utf8,
        )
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
        width: Result<NonZeroU32, FormatError>,
        charset: CharacterSet,
    ) -> &mut Self {
        self.stage_elements(
            values.len() as u64,
            width
                .and_then(|width| data::encode_fixed_string_values(values, width, charset))
                .map(|(datatype, raw)| (datatype, PreparedBytes::new(raw))),
        )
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
        let (references, staging) = stage_vl_elements(elements, element_size)?;
        self.stage_elements(
            elements.len() as u64,
            Ok((
                datatype,
                PreparedBytes::with_references(references, None, Some(staging)),
            )),
        );
        Ok(())
    }

    /// Writes an array dataset from its base datatype, dimensions, and raw element bytes.
    ///
    /// The requirements of [`with_raw_data`](Self::with_raw_data) apply, including the
    /// restriction on a `base_type` that contains variable-length data or references.
    pub fn with_array_data(
        &mut self,
        base_type: Datatype,
        array_dims: &[u32],
        raw_data: Vec<u8>,
        num_elements: u64,
    ) -> &mut Self {
        match ArrayType::new(base_type, array_dims.to_vec()) {
            Ok(array) => self.with_raw_data(Datatype::Array(array), raw_data, num_elements),
            Err(error) => self.stage_elements(num_elements, Err(error)),
        }
    }

    /// Sets the dataset's dimensions.
    ///
    /// The shape and the staged element data have to agree on the element
    /// count. The writer returns [`FormatError::LogicalShapeDataMismatch`] if
    /// they differ. A shape with a zero dimension requires empty data, such as
    /// an empty slice passed to [`with_data`](Self::with_data).
    pub fn with_shape(&mut self, shape: &[u64]) -> &mut Self {
        self.shape = Some(shape.to_vec());
        self
    }

    /// Sets the dataset's datatype without converting the staged element bytes.
    ///
    /// The replacements take the datatype together with the contents:
    ///
    /// - for an empty dataset, an empty slice to [`with_data`](Self::with_data), or an empty
    ///   buffer to [`with_raw_data`](Self::with_raw_data) for a datatype known at run time, with
    ///   [`with_shape`](Self::with_shape)
    /// - for element bytes of another datatype, [`with_raw_data`](Self::with_raw_data)
    /// - for the datatype of a declaration without element data, the `datatype` argument of
    ///   [`with_unallocated_storage`](Self::with_unallocated_storage)
    /// - for variable-length ASCII strings,
    ///   [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings)
    ///
    /// No other method writes the references of
    /// [`with_path_references`](Self::with_path_references) in arrays or compounds, or the
    /// strings of [`with_vlen_strings`](Self::with_vlen_strings) under a datatype other than a
    /// null-terminated variable-length string.
    ///
    /// Called after a data setter, `with_dtype` replaces that setter's datatype. After
    /// [`with_path_references`](Self::with_path_references) with a nonempty path list, `dt` must
    /// be made up entirely of 8-byte object references.
    ///
    /// After [`with_vlen_strings`](Self::with_vlen_strings) or
    /// [`with_vlen_ascii_strings`](Self::with_vlen_ascii_strings) with a nonempty list, `dt`
    /// must be made up entirely of variable-length datatypes with a 1-byte base type. File
    /// finalization and editor staging return
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] for any other datatype, even if a
    /// later call to `with_dtype` replaces it. A later data setter clears the error unless a
    /// declaration, such as
    /// [`with_unallocated_storage`](Self::with_unallocated_storage), was also staged.
    #[deprecated(
        note = "use `with_data`, `with_raw_data`, `with_unallocated_storage` or `with_vlen_ascii_strings` instead"
    )]
    pub fn with_dtype(&mut self, dt: Datatype) -> &mut Self {
        if let Err(error) = self.require_vlen_strings_fit(&dt) {
            return self.stage_contents(DatasetContents::Invalid {
                replaced_by: Some(ReplaceableKind::ElementData),
                error,
            });
        }
        match &mut self.contents {
            Some(
                DatasetContents::DatatypeOnly(datatype) | DatasetContents::Staged { datatype, .. },
            ) => *datatype = dt,
            Some(DatasetContents::Invalid { .. }) => {}
            None => self.contents = Some(DatasetContents::DatatypeOnly(dt)),
        }
        self
    }

    /// Sets the maximum dimensions of a resizable dataset.
    ///
    /// A dimension the dataset grows along without bound is
    /// [`MaxExtent::unlimited()`]. The maximum shape has to have the rank of the
    /// shape and bound it in every dimension, or the write is rejected. At most
    /// one dimension may be unlimited: the chunk index for more than one is a
    /// version-2 B-tree, which this crate cannot write.
    ///
    /// With 2- or 4-byte lengths, the writer stores an unlimited dimension as
    /// a fixed [`MaxExtent`] at the largest length the file holds, `0xffff` or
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
        self.attrs.insert(name.to_owned(), AttrSpec::Value(value));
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
    /// same byte-compressor slot, and with `with_zfp`, which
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
    /// `with_zfp`: requesting shuffle alongside either makes
    /// the write fail with a filter error.
    pub fn with_shuffle(&mut self) -> &mut Self {
        self.chunk_options.set_filter(FilterKind::Shuffle);
        self
    }

    /// Enable LZF compression (implies chunked if not already set).
    ///
    /// LZF (h5py filter id 32000) is a fast, lossless byte compressor with a
    /// lower compression ratio than deflate. h5py reads and writes it out of
    /// the box. The plain C library needs h5py's filter plugin. Usually
    /// combined with [`with_shuffle`](Self::with_shuffle). Mutually exclusive
    /// with [`with_deflate`](Self::with_deflate), which fills the same
    /// byte-compressor slot, and with `with_zfp`, which
    /// replaces it. Requesting either combination makes the write fail with a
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

    /// Enables scale-offset compression, implying chunked storage if not already set.
    ///
    /// Scale-offset stores each chunk's values as offsets from the chunk minimum, packed into
    /// fixed-width bit fields:
    ///
    /// * [`ScaleOffset::Integer`] applies to integer datasets. Passing `0` is lossless and
    ///   computes the minimum bit width from each chunk's non-fill range. Passing the
    ///   datatype's full bit width is lossless pass-through. Passing a narrower positive width
    ///   packs offsets into that bit width and truncates offsets that do not fit. Values above
    ///   the datatype's bit width are rejected when the file is written.
    /// * [`ScaleOffset::FloatDScale`] is lossy for floating-point datasets: the encoder rounds
    ///   values to that decimal-digit precision before packing.
    ///
    /// The writer derives the datatype class, sign, and byte order from the dataset's datatype,
    /// so `mode` must match the data (integer mode for integer data, float mode for `f32` or
    /// `f64` data) or [`FileBuilder::finish`](crate::FileBuilder::finish) and
    /// `FileBuilder::write` return [`Error::Format`](crate::Error::Format). Scale-offset is
    /// mutually exclusive with `with_zfp` and [`with_shuffle`](Self::with_shuffle), and may be
    /// followed by [`with_deflate`](Self::with_deflate) or [`with_lzf`](Self::with_lzf). Files
    /// written with scale-offset (HDF5 filter ID 6) are interoperable with libhdf5.
    pub fn with_scale_offset(&mut self, mode: ScaleOffset) -> &mut Self {
        self.chunk_options
            .set_filter(FilterKind::scale_offset(mode));
        self
    }

    /// Attaches SHINES hash metadata (SHA-256, creator, timestamp).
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
            creator: creator.to_owned(),
            timestamp: timestamp.to_owned(),
            source: source.map(str::to_owned),
        });
        self
    }

    /// Stages the element bytes, or the error of building them, and defaults the shape to
    /// `[num_elements]`.
    pub(crate) fn stage_elements(
        &mut self,
        num_elements: u64,
        elements: Result<(Datatype, PreparedBytes), FormatError>,
    ) -> &mut Self {
        self.shape.get_or_insert_with(|| vec![num_elements]);
        self.stage_contents(match elements {
            Ok((datatype, bytes)) => DatasetContents::Staged {
                datatype,
                storage: PreparedStorage::Elements(PreparedElements::Bytes(bytes)),
            },
            Err(error) => DatasetContents::Invalid {
                replaced_by: Some(ReplaceableKind::ElementData),
                error,
            },
        })
    }

    /// Checks that `datatype` fits the staged variable-length references, if there are any.
    fn require_vlen_strings_fit(&self, datatype: &Datatype) -> Result<(), FormatError> {
        let Some(DatasetContents::Staged { storage, .. }) = &self.contents else {
            return Ok(());
        };
        if storage.has_staged_vl_references()
            && !storage.raw().is_empty()
            && !datatype_holds_only_variable_length_bytes(datatype)
        {
            return Err(FormatError::DatasetVariableLengthDatatypeMismatch {
                datatype: Box::new(datatype.clone()),
            });
        }
        Ok(())
    }
}

// `H5T__conv_vlen` (`H5Tconv_vlen.c`, HDF5 2.2.0) reads the stored count times the base type size.
fn datatype_holds_only_variable_length_bytes(datatype: &Datatype) -> bool {
    match datatype {
        Datatype::VariableLength(variable_length) => variable_length
            .base_type()
            .stored_size(OffsetWidth::Eight)
            .is_ok_and(|size| size.get() == 1),
        Datatype::Array(array) => datatype_holds_only_variable_length_bytes(array.base_type()),
        Datatype::Compound(compound) => {
            compound.members().iter().try_fold(0u64, |total, member| {
                let size = member.datatype().stored_size(OffsetWidth::Eight).ok()?;
                datatype_holds_only_variable_length_bytes(member.datatype())
                    .then_some(total + u64::from(size.get()))
            }) == Some(u64::from(compound.size().get()))
        }
        Datatype::FixedPoint(_)
        | Datatype::FloatingPoint(_)
        | Datatype::Time(_)
        | Datatype::String(_)
        | Datatype::BitField(_)
        | Datatype::Opaque(_)
        | Datatype::Reference(_)
        | Datatype::Enumeration(_)
        | Datatype::Complex(_)
        | _ => false,
    }
}

/// Internal staging and inspection operations of [`DatasetBuilder`] shared across workspace
/// crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait DatasetBuilderExt: Sized {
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
    ///
    /// `patches` lists the object references in `raw` whose addresses the writer resolves. An
    /// empty list is stored as `None`.
    fn with_embedded_vlen_elements(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        offsets: &[usize],
        elements: &[VlStringElement],
        patches: Vec<ObjectRefPatch>,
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
    fn with_planned_data_producer(
        &mut self,
        plan: ContiguousProductionPlan,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&mut Self, FormatError>;

    /// Returns the staged chunking and filter options.
    fn chunk_options(&self) -> &ChunkOptions;

    /// Returns a mutable reference to the staged chunking and filter options.
    fn chunk_options_mut(&mut self) -> &mut ChunkOptions;

    /// Returns the staged attribute specifications.
    fn attrs(&self) -> &AttributeSpecs;

    /// Returns the staged element bytes, or the deferred error of a failed or conflicting call.
    fn staged_data(&self) -> Option<Result<&Vec<u8>, &FormatError>>;

    /// Returns the staged datatype, or `None` if none is set or the builder holds a deferred error.
    fn staged_datatype(&self) -> Option<&Datatype>;

    /// Returns the staged variable-length heap collections, if any.
    fn staged_vl_collections(&self) -> Option<&[Vec<u8>]>;

    /// Replaces the staged fill value.
    fn set_fill(&mut self, fill: Option<StagedFill>);
}

impl DatasetBuilderExt for DatasetBuilder {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            contents: None,
            shape: None,
            maxshape: None,
            attrs: AttributeSpecs::default(),
            chunk_options: ChunkOptions::default(),
            fill: None,
            fill_time: None,
            committed_datatype_target: None,
            #[cfg(feature = "provenance")]
            provenance: None,
        }
    }

    fn with_committed_datatype_target(&mut self, target: ObjectTarget) -> &mut Self {
        self.committed_datatype_target = Some(Ok(target));
        self
    }

    fn with_object_references(&mut self, targets: Vec<ObjectRefTarget>) -> &mut Self {
        let num_elements = targets.len();
        let patches = targets
            .into_iter()
            .enumerate()
            .map(|(i, target)| ObjectRefPatch {
                byte_offset: i * 8,
                target,
            })
            .collect();
        self.with_embedded_object_references(
            make_object_reference_type(),
            vec![0u8; num_elements * 8],
            num_elements as u64,
            patches,
        )
    }

    fn with_embedded_object_references(
        &mut self,
        datatype: Datatype,
        raw: Vec<u8>,
        num_elements: u64,
        patches: Vec<ObjectRefPatch>,
    ) -> &mut Self {
        self.stage_elements(
            num_elements,
            Ok((
                datatype,
                PreparedBytes::with_references(raw, Some(patches), None),
            )),
        )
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
        if self.shape.is_none() {
            self.shape = Some(dims.to_vec());
        }
        if let Some(ms) = maxshape {
            self.maxshape = Some(ms.to_vec());
        }
        self.chunk_options.chunk_dims = Some(chunk_dims.to_vec());
        self.stage_contents(DatasetContents::Staged {
            datatype,
            storage: PreparedStorage::Chunks(RawChunkPayload {
                chunk_dims: chunk_dims.to_vec(),
                element_size,
                flags,
                pipeline_message,
                meta,
                provider: core::panic::AssertUnwindSafe(provider),
            }),
        })
    }

    fn with_vlen_string_elements(
        &mut self,
        datatype: Datatype,
        elements: &[VlStringElement],
    ) -> Result<&mut Self, FormatError> {
        if !data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "variable-length string",
                actual: "non-variable-length string",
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
        let Datatype::VariableLength(VariableLengthType::Sequence(sequence)) = &datatype else {
            return Err(FormatError::TypeMismatch {
                expected: "non-string variable-length",
                actual: "non-variable-length",
            });
        };
        let base_type = sequence.element_type();
        if data::is_vlen_string_datatype(&datatype) {
            return Err(FormatError::TypeMismatch {
                expected: "non-string variable-length",
                actual: "variable-length string",
            });
        }
        let element_size = base_type
            .stored_size(OffsetWidth::Eight)?
            .narrow::<NonZeroUsize>()?;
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
        patches: Vec<ObjectRefPatch>,
    ) -> &mut Self {
        // `PreparedBytes::elements_resolved` treats an empty list as unresolved.
        let patches = (!patches.is_empty()).then_some(patches);
        self.stage_elements(
            num_elements,
            stage_embedded_vl_elements(raw, offsets, elements).map(|(raw, staging)| {
                (
                    datatype,
                    PreparedBytes::with_references(raw, patches, Some(staging)),
                )
            }),
        )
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

    fn with_planned_data_producer(
        &mut self,
        plan: ContiguousProductionPlan,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&mut Self, FormatError> {
        self.check_data_producer_compatible()?;
        Ok(self.stage_planned_data_producer(plan, producer))
    }

    fn chunk_options(&self) -> &ChunkOptions {
        &self.chunk_options
    }

    fn chunk_options_mut(&mut self) -> &mut ChunkOptions {
        &mut self.chunk_options
    }

    fn attrs(&self) -> &AttributeSpecs {
        &self.attrs
    }

    fn staged_data(&self) -> Option<Result<&Vec<u8>, &FormatError>> {
        match self.contents.as_ref()? {
            DatasetContents::Invalid { error, .. } => Some(Err(error)),
            DatasetContents::Staged { storage, .. } => storage.element_buffer().map(Ok),
            DatasetContents::DatatypeOnly(_) => None,
        }
    }

    fn staged_datatype(&self) -> Option<&Datatype> {
        match self.contents.as_ref()? {
            DatasetContents::DatatypeOnly(datatype) | DatasetContents::Staged { datatype, .. } => {
                Some(datatype)
            }
            DatasetContents::Invalid { .. } => None,
        }
    }

    fn staged_vl_collections(&self) -> Option<&[Vec<u8>]> {
        match self.contents.as_ref()? {
            DatasetContents::Staged { storage, .. } => storage.staged_vl_collections(),
            DatasetContents::DatatypeOnly(_) | DatasetContents::Invalid { .. } => None,
        }
    }

    fn set_fill(&mut self, fill: Option<StagedFill>) {
        self.fill = fill;
    }
}

impl fmt::Debug for DatasetBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatasetBuilder")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .field("maxshape", &self.maxshape)
            .field("chunk_dims", &self.chunk_options.chunk_dims)
            .field("attributes", &self.attrs.len())
            .finish_non_exhaustive()
    }
}

// ---- Group builder ----

/// Builder for HDF5 groups.
///
/// Obtain a builder from [`FileBuilder::create_group`](crate::FileBuilder::create_group),
/// [`Self::create_group`], or the closure passed to
/// [`FileBuilder::create_group_with`](crate::FileBuilder::create_group_with) or
/// [`Self::create_group_with`].
///
/// Link names within a group must be unique across datasets, subgroups, committed datatypes, soft
/// links, and external links. The file writer returns [`FormatError::DuplicateLinkName`] when
/// producing output if two children in the same group share a name.
///
/// Datasets, subgroups, and attributes can be added in any order before
/// finalizing the file. A caller can therefore set an attribute
/// that depends on the group's children, such as a MATLAB struct whose
/// `MATLAB_fields` attribute lists every child dataset name:
///
/// ```rust
/// use hdf5_pure_core::AttrValue;
/// use hdf5_pure_engine::FileBuilder;
///
/// let mut builder = FileBuilder::new();
/// let grp = builder.create_group("my_struct");
///
/// let mut fields = Vec::new();
/// for name in &["x", "y", "z"] {
///     fields.push(name.to_string());
///     grp.create_dataset(name).with_data(&[0.0]);
/// }
///
/// // Attribute set after all children are created
/// grp.set_attr("MATLAB_fields", AttrValue::VarLenAsciiCharArray(fields));
/// let bytes = builder.finish()?;
/// assert_eq!(&bytes[..4], b"\x89HDF");
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
pub struct GroupBuilder {
    /// The parsed link name, or the error to return when writing a detached group.
    name: Result<PathComponentBuf, FormatError>,
    contents: GroupContents,
}

impl GroupBuilder {
    /// Initializes an empty detached builder with a parsed name or deferred name error.
    fn from_name(name: Result<PathComponentBuf, FormatError>) -> Self {
        Self {
            name,
            contents: GroupContents::default(),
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
    /// use hdf5_pure_engine::{FileBuilder, LinkPhaseChange};
    ///
    /// let policy = LinkPhaseChange::from_constants::<2, 1>();
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("records", |group| {
    ///     group.with_link_phase_change(policy);
    ///     for index in 0..3 {
    ///         group.create_dataset(&format!("value_{index}")).with_data(&[index]);
    ///     }
    /// });
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_phase_change")]
    pub fn with_link_phase_change(&mut self, policy: LinkPhaseChange) -> &mut Self {
        self.contents.set_link_phase_change(policy);
        self
    }

    /// Sets this group's link creation-order tracking and indexing policy.
    ///
    /// The default is [`CreationOrder::Untracked`]. Each new group has the default policy until
    /// configured independently.
    ///
    /// When tracking is enabled, the writer assigns zero-based creation-order values in the order
    /// links are attached to this group across [`Self::create_dataset`], [`Self::commit_datatype`],
    /// [`Self::create_group`], [`Self::create_group_with`], [`Self::create_soft_link`], and
    /// [`Self::create_external_link`]. If a [`Self::create_group_with`] callback panics, the
    /// writer leaves the creation-order counter unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{CreationOrder, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("records", |group| {
    ///     group.with_link_creation_order(CreationOrder::Indexed);
    ///     group.create_dataset("second").with_data(&[2]);
    ///     group.create_dataset("first").with_data(&[1]);
    /// });
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_creation_order")]
    pub fn with_link_creation_order(&mut self, order: CreationOrder) -> &mut Self {
        self.contents.set_link_creation_order(order);
        self
    }

    /// Creates a dataset in this group under `name`, and returns the builder that configures
    /// its data, shape, and attributes.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The write reports
    /// [`FormatError::InvalidLinkName`] for a name that is not a component of an object path, and
    /// [`FormatError::DuplicateLinkName`] if another child in this group has the same name.
    pub fn create_dataset(&mut self, name: &str) -> &mut DatasetBuilder {
        self.contents.create_dataset(name)
    }

    /// Creates and attaches a subgroup in this group under `name`, and returns a builder for
    /// configuring its children, attributes, and link policies.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// When producing output, the writer returns [`FormatError::InvalidLinkName`] for a name that
    /// is not a component of an object path, and [`FormatError::DuplicateLinkName`] if another
    /// child in this group has the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut builder = FileBuilder::new();
    /// let sensors = builder.create_group("sensors");
    /// let imu = sensors.create_group("imu");
    /// imu.create_dataset("accel").with_data(&[0.0, 0.0, 9.81]);
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_group(&mut self, name: &str) -> &mut Self {
        self.contents.create_group(name)
    }

    /// Configures and attaches a subgroup under `name`.
    ///
    /// Calls `configure` once with a temporary builder, then attaches the finished group. The
    /// writer attaches the group under `name`, including when `configure` replaces the builder.
    /// If `name` is empty, is `.`, or contains `/` or a NUL byte, the writer skips `configure` and
    /// returns [`FormatError::InvalidLinkName`] when producing output.
    ///
    /// If `configure` panics, the writer leaves this group's staged subgroups unchanged. When
    /// producing output, the writer checks link-name uniqueness, staged datasets, and attributes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("run", |run| {
    ///     run.set_attr("version", AttrValue::I32(1));
    ///     run.create_dataset("time").with_data(&[0.0, 1.0]);
    ///     run.create_group_with("sensor", |sensor| {
    ///         sensor.create_dataset("values").with_data(&[12, 15]);
    ///     });
    /// });
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), Error>(())
    /// ```
    pub fn create_group_with(
        &mut self,
        name: &str,
        configure: impl FnOnce(&mut Self),
    ) -> &mut Self {
        self.contents.create_group_with(name, configure);
        self
    }

    /// Stages an attribute for this group.
    ///
    /// The writer replaces a staged attribute with the same name and preserves its first insertion
    /// position. The replacement includes its value and datatype information.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> &mut Self {
        self.contents.set_attr(name, value);
        self
    }

    /// Stages an attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`.
    /// When producing output, the writer returns [`FormatError::InvalidLinkName`] if any
    /// component of `path` contains a NUL byte.
    /// See [`Self::set_attr`] for replacement and ordering.
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) -> &mut Self {
        self.contents.set_attr_committed(name, value, path);
        self
    }

    /// Commits `datatype` in this group under `name`, the way `H5Tcommit` does.
    ///
    /// See [`FileBuilder::commit_datatype`](crate::FileBuilder::commit_datatype)
    /// for what a committed datatype is and how datasets and attributes name one.
    /// The path they use is this group's path joined with `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The write reports
    /// [`FormatError::InvalidLinkName`] for a name that is not a component of an object path, and
    /// [`FormatError::DuplicateLinkName`] if another child in this group has the same name.
    pub fn commit_datatype(&mut self, name: &str, datatype: Datatype) -> &mut Self {
        self.contents.commit_datatype(name, datatype);
        self
    }

    /// Stages a soft link to `target` in this group under `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The writer stores `target` without resolving it, so dangling soft links are permitted. When
    /// producing output, the writer returns [`FormatError::InvalidLinkName`] for an invalid
    /// component and [`FormatError::DuplicateLinkName`] if another child in this group has the
    /// same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::SoftLink;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// let target = SoftLink::new("values")?;
    /// builder.create_group_with("group", |group| {
    ///     group.create_dataset("values").with_data(&[4_i32, 5]);
    ///     group.create_soft_link("alias", target);
    /// });
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("group/alias")?.read::<i32>()?, [4, 5]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_soft_link(&mut self, name: &str, target: SoftLink) -> &mut Self {
        self.contents.create_soft_link(name, target);
        self
    }

    /// Stages an external link to `target` in this group under `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The writer stores `target` without opening the external file. When producing output, the
    /// writer returns [`FormatError::InvalidLinkName`] for an invalid component and
    /// [`FormatError::DuplicateLinkName`] if another child in this group has the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{ExternalLink, LinkTarget};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// let target = ExternalLink::new("other.h5", "/values")?;
    /// builder.create_group_with("group", |group| {
    ///     group.create_external_link("external", target.clone());
    /// });
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let link = file.group("group")?.link("external")?;
    /// assert_eq!(
    ///     link.as_ref().map(|link| link.target()),
    ///     Some(&LinkTarget::External(target)),
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_external_link(&mut self, name: &str, target: ExternalLink) -> &mut Self {
        self.contents.create_external_link(name, target);
        self
    }

    /// Configures a detached group under `name`, skipping `configure` when `name` is invalid.
    pub(crate) fn build_with(name: &str, configure: impl FnOnce(&mut Self)) -> Self {
        let Some(name) = PathComponent::new(name) else {
            return Self::from_name(Err(FormatError::InvalidLinkName(name.to_owned())));
        };
        let mut builder = Self::from_name(Ok(PathComponentBuf::from(name)));
        configure(&mut builder);
        if builder
            .name
            .as_ref()
            .ok()
            .map(PathComponentBuf::as_component)
            != Some(name)
        {
            builder.name = Ok(PathComponentBuf::from(name));
        }
        builder
    }

    pub(crate) fn attrs(&self) -> &AttributeSpecs {
        &self.contents.attrs
    }

    pub(crate) fn into_parts(self) -> (Result<PathComponentBuf, FormatError>, GroupContents) {
        let Self { name, contents } = self;
        (name, contents)
    }
}

/// Internal construction and attribute-staging operations of [`GroupBuilder`] shared across
/// workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait GroupBuilderExt: Sized {
    /// Creates a detached builder with a parsed name or deferred name error.
    fn new(name: &str) -> Self;

    /// Attaches a detached subgroup to this group.
    fn add_group(&mut self, group: Self);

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
            PathComponentBuf::new(name)
                .ok_or_else(|| FormatError::InvalidLinkName(name.to_owned())),
        )
    }

    fn add_group(&mut self, group: Self) {
        self.contents.add_group(group);
    }

    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) {
        self.contents
            .set_attr_verbatim(message, committed_datatype_target);
    }

    fn set_attr_var_len_verbatim(
        &mut self,
        message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError> {
        self.contents
            .set_attr_var_len_verbatim(message, strings, committed_datatype_target)
    }
}

impl fmt::Debug for GroupBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("GroupBuilder");
        debug.field("name", &self.name);
        self.contents.format_debug_fields(&mut debug);
        debug.finish_non_exhaustive()
    }
}

/// A datatype written as its own named object that datasets and attributes
/// reference by address.
pub(crate) struct CommittedDatatype {
    /// Link name within the owning group.
    pub name: String,
    pub datatype: Datatype,
}

/// Records a decoded attribute value and the path of its committed datatype.
///
/// The writer encodes the value during file serialization and checks it against the committed
/// datatype before placing objects. Variable-length strings use newly staged heap collections.
pub(crate) fn committed_attr_spec(value: AttrValue, path: &str) -> AttrSpec {
    AttrSpec::CommittedValue {
        value,
        target: ObjectPathBuf::parse(path)
            .map(ObjectTarget::Path)
            .map_err(Box::new),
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
