use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::__private::ElementSize;
use hdf5_pure_core::{Datatype, FormatError, OffsetWidth, RelativeAddress, VlenStringReadOptions};
pub use hdf5_pure_format::__private::EmbeddedVlenSlots;
use hdf5_pure_format::__private::{
    self as format, DecodePrefix, Encode, GLOBAL_HEAP_MAX_OBJECTS, Narrow, VariableLengthDescriptor,
};

/// Parsed variable-length descriptors checked against [`VlenStringReadOptions`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedVlDescriptors {
    descriptors: Vec<VariableLengthDescriptor>,
    total_element_count: u64,
}

impl CheckedVlDescriptors {
    /// Parses `num_elements` variable-length descriptors from `raw_data` at `offset_width` and
    /// checks them against `options`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::VariableLengthElementLimitExceeded`] if `num_elements` exceeds
    /// [`VlenStringReadOptions::max_elements`], [`FormatError::VariableLengthByteLimitExceeded`]
    /// if the total element count exceeds [`VlenStringReadOptions::max_payload_bytes`],
    /// [`FormatError::OffsetOverflow`] if the serialized descriptor span or total element count
    /// overflows, [`FormatError::ValueTooLargeForPlatform`] if the span or element count exceeds
    /// [`usize::MAX`], [`FormatError::UnexpectedEof`] if `raw_data` is shorter than the
    /// descriptor span, and the errors of [`VariableLengthDescriptor::decode_prefix`].
    pub fn parse(
        raw_data: &[u8],
        num_elements: ElementCount,
        offset_width: OffsetWidth,
        options: VlenStringReadOptions,
    ) -> Result<Self, FormatError> {
        check_vlen_element_limit(options, num_elements)?;
        let elem_size =
            ElementSize::new(VariableLengthDescriptor::serialized_size(offset_width) as u64)
                .ok_or_else(|| {
                    FormatError::Internal("variable-length reference element size is zero".into())
                })?;
        let total = elem_size
            .byte_length(num_elements)
            .ok_or(FormatError::OffsetOverflow {
                offset: num_elements.get(),
                length: elem_size.get(),
            })?
            .to_usize()?;
        let descriptor_bytes = raw_data.get(..total).ok_or(FormatError::UnexpectedEof {
            expected: total,
            available: raw_data.len(),
        })?;

        let mut descriptors = Vec::with_capacity(num_elements.to_usize()?);
        for raw in descriptor_bytes.chunks_exact(elem_size.get().to_usize()?) {
            descriptors
                .push(VariableLengthDescriptor::decode_prefix(raw, offset_width)?.into_value());
        }
        Self::from_descriptors(descriptors, options)
    }

    fn from_descriptors(
        descriptors: Vec<VariableLengthDescriptor>,
        options: VlenStringReadOptions,
    ) -> Result<Self, FormatError> {
        let total_element_count = check_vlen_payload_bytes(options, &descriptors)?;
        Ok(Self {
            descriptors,
            total_element_count,
        })
    }

    /// Returns the parsed descriptors.
    pub fn as_slice(&self) -> &[VariableLengthDescriptor] {
        &self.descriptors
    }

    /// Returns the number of parsed descriptors.
    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    /// Returns `true` if there are no parsed descriptors.
    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    /// Returns the sum of element counts across all parsed descriptors.
    pub const fn total_element_count(&self) -> u64 {
        self.total_element_count
    }
}

/// Extracted descriptor offsets and per-slot descriptor batches for elements with embedded
/// variable-length fields.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddedVlDescriptors {
    /// Byte offset of each extracted descriptor in the raw element buffer, grouped by slot and
    /// then by element.
    pub offsets: Vec<usize>,
    /// Per-slot descriptor batches in the same slot order as [`offsets`](Self::offsets).
    pub slots: Vec<EmbeddedVlSlotDescriptors>,
}

/// Checked descriptors and base element size for one embedded variable-length slot across all
/// elements.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddedVlSlotDescriptors {
    /// Parsed descriptors for this slot, one per element.
    pub descriptors: CheckedVlDescriptors,
    /// Byte width of one base element in this slot's variable-length type.
    pub element_size: usize,
}

/// Extracts and checks embedded variable-length descriptors for `num_elements` elements in `raw`.
///
/// Checks `options` against `num_elements` and against each slot's descriptor batch, recording
/// each descriptor's byte offset in `raw`.
///
/// # Errors
///
/// Returns [`FormatError::VariableLengthElementLimitExceeded`] if `num_elements` exceeds
/// [`VlenStringReadOptions::max_elements`], [`FormatError::VariableLengthByteLimitExceeded`] if a
/// slot's total element count exceeds [`VlenStringReadOptions::max_payload_bytes`],
/// [`FormatError::ValueTooLargeForPlatform`] if `num_elements` exceeds [`usize::MAX`],
/// [`FormatError::OffsetOverflow`] if the element buffer size or a slot's total element count
/// overflows, [`FormatError::UnexpectedEof`] if `raw` is shorter than `num_elements` elements,
/// and the errors of [`VariableLengthDescriptor::decode_prefix`].
pub fn extract_embedded_vl_descriptors(
    raw: &[u8],
    slots: &EmbeddedVlenSlots,
    num_elements: ElementCount,
    options: VlenStringReadOptions,
) -> Result<EmbeddedVlDescriptors, FormatError> {
    check_vlen_element_limit(options, num_elements)?;
    let stride = slots.element_size();
    let count_usize = num_elements.to_usize()?;
    let needed = count_usize
        .checked_mul(stride)
        .ok_or(FormatError::OffsetOverflow {
            offset: num_elements.get(),
            length: stride as u64,
        })?;
    let elements = raw.get(..needed).ok_or(FormatError::UnexpectedEof {
        expected: needed,
        available: raw.len(),
    })?;

    if num_elements.is_zero() {
        return Ok(EmbeddedVlDescriptors {
            offsets: Vec::new(),
            slots: Vec::new(),
        });
    }
    let offset_width = slots.offset_width();
    let mut offsets = Vec::with_capacity(count_usize.saturating_mul(slots.len()));
    let mut slot_batches = Vec::with_capacity(slots.len());
    for (descriptor_range, element_size) in slots.slots_in(elements) {
        let mut descriptors = Vec::with_capacity(count_usize);
        for (index, element) in elements.chunks_exact(stride).enumerate() {
            descriptors.push(
                VariableLengthDescriptor::decode_prefix(
                    &element[descriptor_range.clone()],
                    offset_width,
                )?
                .into_value(),
            );
            offsets.push(index * stride + descriptor_range.start);
        }
        slot_batches.push(EmbeddedVlSlotDescriptors {
            descriptors: CheckedVlDescriptors::from_descriptors(descriptors, options)?,
            element_size,
        });
    }
    Ok(EmbeddedVlDescriptors {
        offsets,
        slots: slot_batches,
    })
}

/// Returns the total referenced payload size in bytes for `num_elements` variable-length string
/// descriptors in `raw_data`.
///
/// # Errors
///
/// Returns the errors of [`CheckedVlDescriptors::parse`].
pub fn vlen_string_payload_size(
    raw_data: &[u8],
    num_elements: ElementCount,
    offset_width: OffsetWidth,
) -> Result<u64, FormatError> {
    Ok(CheckedVlDescriptors::parse(
        raw_data,
        num_elements,
        offset_width,
        VlenStringReadOptions::default(),
    )?
    .total_element_count())
}

/// Plans the embedded variable-length descriptor slots of `datatype` at eight-byte offsets.
///
/// Returns `None` if [`format::embedded_vlen_slots`] returns `Ok(None)` or an error.
pub fn embedded_vlen_slots(datatype: &Datatype) -> Option<EmbeddedVlenSlots> {
    format::embedded_vlen_slots(datatype, OffsetWidth::Eight)
        .ok()
        .flatten()
}

/// Checks `num_elements` against the element limit in `options`.
///
/// # Errors
///
/// Returns [`FormatError::VariableLengthElementLimitExceeded`] if
/// [`VlenStringReadOptions::max_elements`] is set and `num_elements` exceeds it.
pub fn check_vlen_element_limit(
    options: VlenStringReadOptions,
    num_elements: ElementCount,
) -> Result<(), FormatError> {
    if let Some(limit) = options.max_elements()
        && num_elements > ElementCount::new(limit as u64)
    {
        return Err(FormatError::VariableLengthElementLimitExceeded {
            limit,
            actual: num_elements.get(),
        });
    }
    Ok(())
}

fn check_vlen_payload_bytes(
    options: VlenStringReadOptions,
    descriptors: &[VariableLengthDescriptor],
) -> Result<u64, FormatError> {
    let mut required = 0u64;
    for descriptor in descriptors {
        required = required
            .checked_add(u64::from(descriptor.element_count()))
            .ok_or(FormatError::OffsetOverflow {
                offset: required,
                length: u64::from(descriptor.element_count()),
            })?;
    }
    if let Some(limit) = options.max_payload_bytes()
        && required > limit as u64
    {
        return Err(FormatError::VariableLengthByteLimitExceeded { limit, required });
    }
    Ok(required)
}

/// Encodes one 16-byte global-heap reference per string with a placeholder collection address.
///
/// Each reference stores the string's byte count and its 1-based object index within a collection.
/// The writer replaces the placeholder addresses after placing those collections.
///
/// libhdf5 writes the count in `H5T__vlen_disk_write` (`H5Tvlen.c`, HDF5 1.14.6)
/// and the heap address and object index in `H5VL__native_blob_put`
/// (`H5VLnative_blob.c`, HDF5 1.14.6).
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`] bytes.
pub fn vl_string_reference_bytes(strings: &[String]) -> Result<Vec<u8>, FormatError> {
    const VL_REF_SIZE: usize = 16;

    let mut raw = Vec::with_capacity(strings.len() * VL_REF_SIZE);
    let mut encoded = [0; VL_REF_SIZE];
    for (i, s) in strings.iter().enumerate() {
        let element_count: u32 = s.len().to_u64().narrow()?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "1-based heap object index is bounded by GLOBAL_HEAP_MAX_OBJECTS (u16::MAX)"
        )]
        let descriptor = VariableLengthDescriptor::new(
            OffsetWidth::Eight,
            element_count,
            RelativeAddress::new(0),
            (i % GLOBAL_HEAP_MAX_OBJECTS + 1) as u32,
        )?;
        let written = descriptor.encode_into(&mut encoded)?;
        raw.extend_from_slice(&encoded[..written]);
    }
    Ok(raw)
}
