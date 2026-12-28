//! Sorted free-space section maps, enumeration counts, and oracle errors.

use alloc::collections::BTreeSet;

/// A sorted list of positive, disjoint sections within a base-relative allocation boundary.
///
/// Adjacent sections retain their individual boundaries.
#[derive(Debug)]
pub struct SectionMap {
    sections: Vec<(u64, u64)>,
    bytes: u64,
}

impl SectionMap {
    /// Sorts sections by address and length while preserving each section boundary.
    ///
    /// Each pair contains a base-relative stored address and a byte length. `boundary` is the
    /// allocation end in the same coordinate system. `source` identifies the enumerator in errors.
    ///
    /// # Errors
    ///
    /// Returns [`OracleError::Extent`] if a section is empty, overlaps another section, extends
    /// beyond `boundary`, or overflows an address or byte total. Duplicate sections overlap.
    pub fn new(
        source: &'static str,
        mut sections: Vec<(u64, u64)>,
        boundary: u64,
    ) -> Result<Self, OracleError> {
        sections.sort_unstable();
        let mut end = 0;
        let mut bytes = 0u64;
        for (index, &(address, length)) in sections.iter().enumerate() {
            let fail = |reason| OracleError::Extent {
                source,
                index,
                address,
                length,
                boundary,
                reason,
            };
            if length == 0 {
                return Err(fail(ExtentError::ZeroLength));
            }
            let next = address
                .checked_add(length)
                .ok_or_else(|| fail(ExtentError::AddressOverflow))?;
            if address < end {
                return Err(fail(ExtentError::Overlap));
            }
            if next > boundary {
                return Err(fail(ExtentError::OutOfBounds));
            }
            bytes = bytes
                .checked_add(length)
                .ok_or_else(|| fail(ExtentError::ByteSumOverflow))?;
            end = next;
        }
        Ok(Self { sections, bytes })
    }

    /// Returns the complete sections in ascending address and length order.
    pub fn sections(&self) -> &[(u64, u64)] {
        &self.sections
    }

    /// Returns the checked sum of the section lengths in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Compares exact section boundaries with the reference library's map.
    ///
    /// # Errors
    ///
    /// Returns [`OracleError::Mismatch`] if either an address or a length differs. The error
    /// includes the first unequal index and every missing or extra section relative to `c`.
    pub fn compare(&self, c: &Self) -> Result<(), OracleError> {
        if self.sections == c.sections {
            return Ok(());
        }
        let rust_set = self.sections.iter().copied().collect::<BTreeSet<_>>();
        let c_set = c.sections.iter().copied().collect::<BTreeSet<_>>();
        Err(OracleError::Mismatch {
            first: self
                .sections
                .iter()
                .zip(&c.sections)
                .position(|(a, b)| a != b)
                .unwrap_or(self.sections.len().min(c.sections.len())),
            missing: c_set.difference(&rust_set).copied().collect(),
            extra: rust_set.difference(&c_set).copied().collect(),
        })
    }
}

/// An observation failure or an exact section-map mismatch.
#[derive(Debug)]
pub enum OracleError {
    /// The C section buffer could not be allocated.
    Allocation {
        /// The number of section records in the failed allocation.
        count: usize,
    },
    /// A C API call failed.
    C {
        operation: &'static str,
        source: libhdf5::Error,
    },
    /// The file bytes differed after observation.
    ChangedBytes,
    /// The enumeration returned a different section count from its initial count query.
    Enumeration {
        /// The count from the initial buffer-size query.
        expected: usize,
        /// The count from the record enumeration.
        actual: usize,
    },
    /// A section map contained an invalid extent.
    Extent {
        /// The enumerator that supplied the section.
        source: &'static str,
        /// The section's index after sorting.
        index: usize,
        address: u64,
        length: u64,
        /// The base-relative end of allocated storage.
        boundary: u64,
        reason: ExtentError,
    },
    /// A filesystem operation failed.
    Io(std::io::Error),
    /// The Rust and C maps differed at a section boundary.
    Mismatch {
        /// The first unequal index in sorted order, or the first absent row.
        first: usize,
        /// The reference sections absent from the Rust map.
        missing: Vec<(u64, u64)>,
        /// The Rust sections absent from the reference map.
        extra: Vec<(u64, u64)>,
    },
    /// The libraries reported different creation properties.
    Properties {
        /// The settings decoded by Rust.
        rust: String,
        /// The settings returned by the C library.
        c: String,
    },
    /// A Rust file operation failed.
    Rust(hdf5_pure_engine::Error),
    /// A reported size was inconsistent with the base address or physical file length.
    Size {
        base: u64,
        rust: u64,
        c: u64,
        physical: u64,
    },
}

/// The invalid address, length, or relationship between adjacent sorted sections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtentError {
    /// The section end exceeds the address range.
    AddressOverflow,
    /// The sum of the section lengths exceeds the byte-count range.
    ByteSumOverflow,
    /// The section extends beyond the allocation boundary.
    OutOfBounds,
    /// The section overlaps its predecessor, including an identical section.
    Overlap,
    /// The section has no bytes.
    ZeroLength,
}

/// Requires the second enumeration call to return the initially reported section count.
///
/// # Errors
///
/// Returns [`OracleError::C`] if `actual` reports a C API failure, or
/// [`OracleError::Enumeration`] if the nonnegative count differs from `expected`.
pub fn enumeration_complete(expected: usize, actual: isize) -> Result<(), OracleError> {
    let actual = enumeration_count(actual)?;
    if expected != actual {
        return Err(OracleError::Enumeration { expected, actual });
    }
    Ok(())
}

/// Converts a C section count while preserving an API failure as an error.
///
/// The caller must hold the C library lock while obtaining and converting the count, so the C
/// error stack belongs to the failed `H5Fget_free_sections` call.
///
/// # Errors
///
/// Returns [`OracleError::C`] if `count` is negative or cannot fit in [`usize`].
pub fn enumeration_count(count: isize) -> Result<usize, OracleError> {
    usize::try_from(count).map_err(|_error| c_error("H5Fget_free_sections"))
}

pub(super) fn c_error(operation: &'static str) -> OracleError {
    OracleError::C {
        operation,
        source: libhdf5::Error::query().unwrap_or_else(|source| source),
    }
}
