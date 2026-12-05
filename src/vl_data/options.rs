use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_format::__private::VariableLengthDescriptor;

use crate::error::FormatError;

/// Allocation limits for reading variable-length strings.
///
/// Limits are checked before any string payload is materialized. The payload
/// byte limit counts referenced string bytes. Allocation metadata for the
/// vector and strings is excluded.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VlenStringReadOptions {
    max_elements: Option<usize>,
    max_payload_bytes: Option<usize>,
}

impl VlenStringReadOptions {
    /// Creates options with no limits.
    pub const fn new() -> Self {
        Self {
            max_elements: None,
            max_payload_bytes: None,
        }
    }

    /// Sets the maximum number of VL elements that may be read.
    pub const fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = Some(max_elements);
        self
    }

    /// Sets the maximum total string payload size in bytes.
    pub const fn with_max_payload_bytes(mut self, max_payload_bytes: usize) -> Self {
        self.max_payload_bytes = Some(max_payload_bytes);
        self
    }

    /// Returns the configured element limit.
    pub const fn max_elements(&self) -> Option<usize> {
        self.max_elements
    }

    /// Returns the configured payload-byte limit.
    pub const fn max_payload_bytes(&self) -> Option<usize> {
        self.max_payload_bytes
    }

    /// Checks `num_elements` against the configured element limit.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::VariableLengthElementLimitExceeded`] if [`Self::max_elements`] is
    /// set and `num_elements` exceeds it.
    pub(crate) fn check_element_limit(self, num_elements: ElementCount) -> Result<(), FormatError> {
        if let Some(limit) = self.max_elements
            && num_elements > ElementCount::new(limit as u64)
        {
            return Err(FormatError::VariableLengthElementLimitExceeded {
                limit,
                actual: num_elements.get(),
            });
        }
        Ok(())
    }

    /// Sums the element counts of `descriptors` and checks the total against the payload-byte
    /// limit.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum overflows `u64`, and
    /// [`FormatError::VariableLengthByteLimitExceeded`] if [`Self::max_payload_bytes`] is set and
    /// the sum exceeds it.
    pub(crate) fn check_payload_bytes(
        self,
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
        if let Some(limit) = self.max_payload_bytes
            && required > limit as u64
        {
            return Err(FormatError::VariableLengthByteLimitExceeded { limit, required });
        }
        Ok(required)
    }
}
