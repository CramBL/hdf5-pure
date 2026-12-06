//! Fixed-width ASCII elements with null padding.

use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::str;

use crate::convert::Narrow;
use crate::error::FormatError;

/// A null-padded ASCII string with `N` bytes of storage.
///
/// Every stored byte is ASCII. The width must be nonzero and fit in [`u32`]. Embedded null
/// bytes are preserved. [`as_bytes`](Self::as_bytes) includes the padding, and
/// [`as_str`](Self::as_str) removes trailing null bytes.
///
/// The writer stores [`H5Element`](crate::H5Element) values of this type with a fixed-width HDF5
/// string datatype, [`CharacterSet::Ascii`](crate::CharacterSet::Ascii), and
/// [`StringPadding::NullPad`](crate::StringPadding::NullPad). Typed reads require that datatype
/// and the same width, including for an empty dataset, and reject non-ASCII stored bytes.
///
/// # Examples
///
/// ```
/// use hdf5_pure::{File, FileBuilder, FixedAscii};
///
/// let values = [FixedAscii::<4>::new("ab")?, FixedAscii::new("wxyz")?];
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("labels").with_data(&values);
/// let file = File::from_bytes(builder.finish()?)?;
/// let labels = file.dataset("labels")?.read::<FixedAscii<4>>()?;
/// assert_eq!(labels, values);
/// assert_eq!(labels[0].as_bytes(), b"ab\0\0");
/// assert_eq!(labels[0].as_str(), "ab");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FixedAscii<const N: usize> {
    bytes: [u8; N],
}

impl<const N: usize> FixedAscii<N> {
    /// Copies ASCII bytes into the fixed-width storage and pads the remainder with nulls.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroFixedStringWidth`] if `N` is zero, or
    /// [`FormatError::ValueTooLargeForRepresentation`] if `N` exceeds [`u32::MAX`]. Returns
    /// [`FormatError::FixedStringTooLong`] if `value` exceeds `N` bytes, or
    /// [`FormatError::InvalidAscii`] if a byte is outside ASCII, with its zero-based offset
    /// in `value`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::FixedAscii;
    ///
    /// let text = FixedAscii::<4>::new("ab")?;
    /// let bytes = FixedAscii::<4>::new(b"ab")?;
    /// assert_eq!(text, bytes);
    /// assert_eq!(text.as_bytes(), b"ab\0\0");
    /// # Ok::<(), hdf5_pure::FormatError>(())
    /// ```
    pub fn new(value: impl AsRef<[u8]>) -> Result<Self, FormatError> {
        let width = FixedAsciiWidth::<N>::parse()?;
        let value = value.as_ref();
        if value.len() > N {
            return Err(FormatError::FixedStringTooLong {
                index: 0,
                len: value.len(),
                width: width.get().get(),
            });
        }
        require_ascii(value)?;
        let mut bytes = [0; N];
        bytes[..value.len()].copy_from_slice(value);
        Ok(Self { bytes })
    }

    /// Returns the stored bytes, including trailing null padding.
    pub fn as_bytes(&self) -> &[u8; N] {
        &self.bytes
    }

    /// Returns the text without trailing null bytes, preserving embedded null bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::FixedAscii;
    ///
    /// let value = FixedAscii::<5>::new(b"a\0b\0")?;
    /// assert_eq!(value.as_str(), "a\0b");
    /// # Ok::<(), hdf5_pure::FormatError>(())
    /// ```
    pub fn as_str(&self) -> &str {
        let len = self
            .bytes
            .iter()
            .rposition(|byte| *byte != 0)
            .map_or(0, |index| index + 1);
        // The private bytes are populated only after ASCII validation, and ASCII is valid UTF-8.
        str::from_utf8(&self.bytes[..len]).expect("validated ASCII")
    }
}

/// A checked nonzero HDF5 string width for [`FixedAscii<N>`].
#[derive(Clone, Copy, Debug)]
pub(super) struct FixedAsciiWidth<const N: usize> {
    width: NonZeroU32,
}

impl<const N: usize> FixedAsciiWidth<N> {
    pub(super) fn parse() -> Result<Self, FormatError> {
        let width: u32 = N.narrow()?;
        let width = NonZeroU32::new(width).ok_or(FormatError::ZeroFixedStringWidth)?;
        Ok(Self { width })
    }

    pub(super) fn get(self) -> NonZeroU32 {
        self.width
    }

    pub(super) fn decode_scalar(self, raw: &[u8]) -> Result<FixedAscii<N>, FormatError> {
        let bytes: &[u8; N] = raw
            .try_into()
            .map_err(|_error| FormatError::DataSizeMismatch {
                expected: N,
                actual: raw.len(),
            })?;
        require_ascii(bytes)?;
        Ok(FixedAscii { bytes: *bytes })
    }

    pub(super) fn append_decoded(
        self,
        raw: &[u8],
        output: &mut Vec<FixedAscii<N>>,
    ) -> Result<(), FormatError> {
        let (elements, remainder) = raw.as_chunks::<N>();
        if !remainder.is_empty() {
            return Err(FormatError::DataSizeMismatch {
                expected: raw.len() - remainder.len(),
                actual: raw.len(),
            });
        }
        require_ascii(raw)?;
        output.extend(elements.iter().map(|&bytes| FixedAscii { bytes }));
        Ok(())
    }
}

fn require_ascii(bytes: &[u8]) -> Result<(), FormatError> {
    if let Some((index, &byte)) = bytes.iter().enumerate().find(|(_, byte)| !byte.is_ascii()) {
        return Err(FormatError::InvalidAscii { index, byte });
    }
    Ok(())
}
