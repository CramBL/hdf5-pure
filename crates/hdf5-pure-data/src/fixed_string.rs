//! Fixed-length string decoding and element-width helpers.

use alloc::string::String;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

use hdf5_pure_core::{Datatype, FormatError, StringPadding};

use crate::numeric;

/// Decodes fixed-length strings from raw bytes.
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::String`],
/// [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds [`usize::MAX`],
/// or [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
pub fn read_as_strings(src: &[u8], datatype: &Datatype) -> Result<Vec<String>, FormatError> {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "Only fixed-length string datatypes decode as fixed-width strings"
    )]
    match datatype {
        Datatype::String { size, padding, .. } => {
            let Ok(size_usize) = usize::try_from(*size) else {
                return Err(FormatError::ValueTooLargeForPlatform {
                    value: u64::from(*size),
                    target: "usize",
                });
            };
            let Some(elem_size) = NonZeroUsize::new(size_usize) else {
                return Ok(Vec::new());
            };
            if !src.len().is_multiple_of(elem_size.get()) {
                return Err(FormatError::DataSizeMismatch {
                    expected: 0,
                    actual: src.len(),
                });
            }
            let mut result = Vec::with_capacity(src.len() / elem_size);
            for chunk in src.chunks_exact(elem_size.get()) {
                result.push(decode_fixed_string(chunk, padding));
            }
            Ok(result)
        }
        _ => Err(FormatError::TypeMismatch {
            expected: "String",
            actual: numeric::datatype_class_name(datatype),
        }),
    }
}

fn decode_fixed_string(bytes: &[u8], padding: &StringPadding) -> String {
    let end = match padding {
        StringPadding::NullTerminate => bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len()),
        StringPadding::NullPad => bytes.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1),
        StringPadding::SpacePad => bytes.iter().rposition(|&b| b != b' ').map_or(0, |p| p + 1),
    };
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Returns `stored` when it is nonzero and wider than [`derived_string_width`] for `values`.
pub fn declared_string_width<S: AsRef<str>>(values: &[S], stored: u32) -> Option<NonZeroU32> {
    let stored = NonZeroU32::new(stored)?;
    (stored > derived_string_width(values)).then_some(stored)
}

/// Returns the byte width derived from `values`, at least 1 byte.
pub fn derived_string_width<S: AsRef<str>>(values: &[S]) -> NonZeroU32 {
    fixed_string_size(values.iter().map(|s| s.as_ref().len()).max().unwrap_or(0))
}

/// Converts a byte length to a nonzero `u32`, clamping zero to 1 and overflow to [`u32::MAX`].
fn fixed_string_size(len: usize) -> NonZeroU32 {
    NonZeroU32::new(u32::try_from(len).unwrap_or(u32::MAX)).unwrap_or(NonZeroU32::MIN)
}
