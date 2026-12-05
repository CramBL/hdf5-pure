use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::VariableLengthDescriptor;

use crate::address::{AddressMap, ImageFormat};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::global_heap::collection::{GlobalHeapId, GlobalHeapReader};

/// Resolves `descriptors` and passes each object payload to `visit` in order.
///
/// Resolves each descriptor's stored collection address through `format` and reads its first
/// `element_count * element_size` bytes from `source` through [`GlobalHeapReader`]. Passes
/// [`GlobalHeapPayload::Null`] for a null reference without reading `source`.
///
/// # Errors
///
/// Returns the errors of [`GlobalHeapReference::resolve`],
/// [`GlobalHeapObjectRef::payload_byte_len`], and [`GlobalHeapReader::read`].
pub(crate) fn visit_descriptor_payloads(
    source: &(impl ReadAt<PhysicalAddress> + ?Sized),
    format: ImageFormat,
    descriptors: &[VariableLengthDescriptor],
    element_size: usize,
    mut visit: impl FnMut(GlobalHeapPayload),
) -> Result<(), FormatError> {
    visit_descriptor_payloads_dyn(&source, format, descriptors, element_size, &mut visit)
}

fn visit_descriptor_payloads_dyn(
    source: &dyn ReadAt<PhysicalAddress>,
    format: ImageFormat,
    descriptors: &[VariableLengthDescriptor],
    element_size: usize,
    visit: &mut dyn FnMut(GlobalHeapPayload),
) -> Result<(), FormatError> {
    let addresses = format.address_map();
    let mut heap = GlobalHeapReader::new(
        source,
        format.widths().lengths,
        descriptors.iter().filter_map(|&descriptor| {
            GlobalHeapReference::resolve(descriptor, addresses)
                .ok()
                .and_then(GlobalHeapReference::id)
        }),
    );
    for &descriptor in descriptors {
        let payload = match GlobalHeapReference::resolve(descriptor, addresses)? {
            GlobalHeapReference::Null => GlobalHeapPayload::Null,
            GlobalHeapReference::Object(object) => {
                let byte_len = object.payload_byte_len(element_size)?;
                GlobalHeapPayload::Bytes(heap.read(object.id(), byte_len)?)
            }
        };
        visit(payload);
    }
    Ok(())
}

/// The raw payload resolved from one [`VariableLengthDescriptor`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum GlobalHeapPayload {
    /// Bytes read from a global heap object.
    Bytes(Vec<u8>),
    /// A null descriptor with no global heap object.
    Null,
}

impl GlobalHeapPayload {
    /// Returns the payload bytes, or `None` for [`Self::Null`].
    pub(crate) fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(bytes) => Some(bytes),
            Self::Null => None,
        }
    }

    /// Consumes the payload and returns its bytes, or `None` for [`Self::Null`].
    pub(crate) fn into_bytes(self) -> Option<Vec<u8>> {
        match self {
            Self::Bytes(bytes) => Some(bytes),
            Self::Null => None,
        }
    }
}

/// A resolved global heap reference from a [`VariableLengthDescriptor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GlobalHeapReference {
    /// A null reference with a zero element count and a zero or undefined collection address.
    Null,
    /// A reference to a global heap object.
    Object(GlobalHeapObjectRef),
}

impl GlobalHeapReference {
    /// Resolves `descriptor` against `addresses` into a null reference or a
    /// [`GlobalHeapObjectRef`].
    ///
    /// A descriptor with a zero element count and either a zero or undefined collection address
    /// resolves to [`Self::Null`]. A descriptor with a non-zero element count and an undefined
    /// collection address is rejected. Otherwise the collection address is resolved through
    /// `addresses`, and the object index is narrowed to a non-zero `u16`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::VlDataError`] if `descriptor` has a non-zero element count and an
    /// undefined collection address, or if its object index exceeds [`u16::MAX`], the errors of
    /// [`AddressMap::to_physical`] if resolving the collection address overflows, and
    /// [`FormatError::GlobalHeapObjectNotFound`] if the object index is zero.
    pub(crate) fn resolve(
        descriptor: VariableLengthDescriptor,
        addresses: AddressMap,
    ) -> Result<Self, FormatError> {
        let stored_collection = descriptor.collection_address();
        let element_count = descriptor.element_count();
        let undefined = stored_collection.is_undefined(descriptor.offset_width());
        if element_count == 0 && (undefined || stored_collection.get() == 0) {
            return Ok(Self::Null);
        }
        if undefined {
            return Err(FormatError::VlDataError(
                "non-empty VL element has an undefined heap address".into(),
            ));
        }
        let collection = addresses.to_physical(stored_collection)?;
        let object_index = descriptor.object_index();
        let index: u16 = object_index.narrow_or_else(|| {
            FormatError::VlDataError(format!(
                "global heap object index {object_index} does not fit u16"
            ))
        })?;
        let index = NonZeroU16::new(index).ok_or(FormatError::GlobalHeapObjectNotFound {
            collection_address: collection.get(),
            index,
        })?;
        Ok(Self::Object(GlobalHeapObjectRef {
            id: GlobalHeapId { collection, index },
            element_count,
        }))
    }

    /// Returns the global heap ID, or `None` for [`Self::Null`].
    pub(crate) const fn id(self) -> Option<GlobalHeapId> {
        match self {
            Self::Null => None,
            Self::Object(object) => Some(object.id),
        }
    }
}

/// A resolved reference to one global heap object and its descriptor element count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GlobalHeapObjectRef {
    id: GlobalHeapId,
    element_count: u32,
}

impl GlobalHeapObjectRef {
    /// Returns the resolved global heap ID.
    pub(crate) const fn id(self) -> GlobalHeapId {
        self.id
    }

    /// Returns the descriptor's element count.
    #[cfg(test)]
    pub(crate) const fn element_count(self) -> u32 {
        self.element_count
    }

    /// Returns the payload byte length for `element_size` bytes per base element.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if multiplying the element count by
    /// `element_size` overflows `u64`.
    pub(crate) fn payload_byte_len(self, element_size: usize) -> Result<u64, FormatError> {
        u64::from(self.element_count)
            .checked_mul(element_size as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset: u64::from(self.element_count),
                length: element_size as u64,
            })
    }
}
