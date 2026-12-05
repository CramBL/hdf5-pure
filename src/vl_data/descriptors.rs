use alloc::vec::Vec;

use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::__private::ElementSize;
pub(crate) use hdf5_pure_format::__private::EmbeddedVlenSlots;
use hdf5_pure_format::__private::{self as format, DecodePrefix, VariableLengthDescriptor};

use crate::convert::Narrow;
use crate::datatype::Datatype;
use crate::error::FormatError;
use crate::vl_data::options::VlenStringReadOptions;
use crate::width::OffsetWidth;

/// Parsed variable-length descriptors checked against [`VlenStringReadOptions`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CheckedVlDescriptors {
    descriptors: Vec<VariableLengthDescriptor>,
    total_element_count: u64,
}

impl CheckedVlDescriptors {
    /// Parses `num_elements` variable-length descriptors from `raw_data` at `offset_width` and
    /// checks them against `options`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`VlenStringReadOptions::check_element_limit`] and
    /// [`VlenStringReadOptions::check_payload_bytes`], [`FormatError::OffsetOverflow`] if the
    /// serialized descriptor span overflows, [`FormatError::ValueTooLargeForPlatform`] if the
    /// span or element count exceeds [`usize::MAX`], [`FormatError::UnexpectedEof`] if `raw_data`
    /// is shorter than the descriptor span, and the errors of
    /// [`VariableLengthDescriptor::decode_prefix`].
    pub(crate) fn parse(
        raw_data: &[u8],
        num_elements: ElementCount,
        offset_width: OffsetWidth,
        options: VlenStringReadOptions,
    ) -> Result<Self, FormatError> {
        options.check_element_limit(num_elements)?;
        let elem_size =
            ElementSize::new(VariableLengthDescriptor::serialized_size(offset_width) as u64)
                .ok_or_else(|| FormatError::Internal("VL reference element size is zero".into()))?;
        let total = elem_size
            .byte_length(num_elements)
            .ok_or(FormatError::OffsetOverflow {
                offset: num_elements.get(),
                length: elem_size.get(),
            })?
            .to_usize()?;
        if raw_data.len() < total {
            return Err(FormatError::UnexpectedEof {
                expected: total,
                available: raw_data.len(),
            });
        }

        let mut descriptors = Vec::with_capacity(num_elements.to_usize()?);
        for raw in raw_data[..total].chunks_exact(elem_size.get().to_usize()?) {
            descriptors
                .push(VariableLengthDescriptor::decode_prefix(raw, offset_width)?.into_value());
        }
        Self::from_descriptors(descriptors, options)
    }

    fn from_descriptors(
        descriptors: Vec<VariableLengthDescriptor>,
        options: VlenStringReadOptions,
    ) -> Result<Self, FormatError> {
        let total_element_count = options.check_payload_bytes(&descriptors)?;
        Ok(Self {
            descriptors,
            total_element_count,
        })
    }

    /// Returns the parsed descriptors.
    pub(crate) fn as_slice(&self) -> &[VariableLengthDescriptor] {
        &self.descriptors
    }

    /// Returns the number of parsed descriptors.
    pub(crate) fn len(&self) -> usize {
        self.descriptors.len()
    }

    /// Returns the sum of element counts across all parsed descriptors.
    pub(crate) const fn total_element_count(&self) -> u64 {
        self.total_element_count
    }
}

/// Extracted descriptor offsets and per-slot descriptor batches for elements with embedded
/// variable-length fields.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EmbeddedVlDescriptors {
    /// Byte offset of each extracted descriptor in the raw element buffer, grouped by slot and
    /// then by element.
    pub(crate) offsets: Vec<usize>,
    /// Per-slot descriptor batches in the same slot order as [`offsets`](Self::offsets).
    pub(crate) slots: Vec<EmbeddedVlSlotDescriptors>,
}

/// Checked descriptors and base element size for one embedded variable-length slot across all
/// elements.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EmbeddedVlSlotDescriptors {
    /// Parsed descriptors for this slot, one per element.
    pub(crate) descriptors: CheckedVlDescriptors,
    /// Byte width of one base element in this slot's variable-length type.
    pub(crate) element_size: usize,
}

/// Extracts and checks embedded variable-length descriptors for `num_elements` elements in `raw`.
///
/// Checks `options` against `num_elements` and against each slot's descriptor batch, recording
/// each descriptor's byte offset in `raw`.
///
/// # Errors
///
/// Returns the errors of [`VlenStringReadOptions::check_element_limit`] and
/// [`VlenStringReadOptions::check_payload_bytes`], [`FormatError::ValueTooLargeForPlatform`] if
/// `num_elements` exceeds [`usize::MAX`], [`FormatError::OffsetOverflow`] if the element buffer
/// size overflows `usize`, [`FormatError::UnexpectedEof`] if `raw` holds fewer than
/// `num_elements` elements, and the errors of [`VariableLengthDescriptor::decode_prefix`].
pub(crate) fn extract_embedded_vl_descriptors(
    raw: &[u8],
    slots: &EmbeddedVlenSlots,
    num_elements: ElementCount,
    options: VlenStringReadOptions,
) -> Result<EmbeddedVlDescriptors, FormatError> {
    options.check_element_limit(num_elements)?;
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
pub(crate) fn vlen_string_payload_size(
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
pub(crate) fn embedded_vlen_slots(datatype: &Datatype) -> Option<EmbeddedVlenSlots> {
    format::embedded_vlen_slots(datatype, OffsetWidth::Eight)
        .ok()
        .flatten()
}
