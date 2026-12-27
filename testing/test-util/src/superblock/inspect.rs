//! Superblock location and field readers for test files.

use std::path::Path;

use crate::bytes;

use super::format::{SIGNATURE, VERSION_0, VERSION_1, VERSION_2, VERSION_3};
use super::v0;

/// Reads the superblock version byte from the HDF5 file at `path`.
///
/// Searches for [`SIGNATURE`] at byte offset 0, 512, and successive powers of two.
///
/// # Panics
///
/// Panics if `path` cannot be read, does not have a format signature at a valid userblock offset,
/// or ends before the version byte.
#[track_caller]
pub fn version(path: impl AsRef<Path>) -> u8 {
    let (file, at) = read_and_locate_superblock(path.as_ref());
    version_at(&file, at)
}

/// Reads the File Consistency Flags field from the superblock of the HDF5 file at `path`.
///
/// Returns the four-byte field for superblock versions 0 and 1, or the one-byte field
/// zero-extended to [`u32`] for versions 2 and 3. The layouts are defined in "Format Signature
/// and Superblock" of the [format specification, version 4.0][spec].
///
/// # Panics
///
/// Panics if `path` cannot be read, does not have a format signature at a valid userblock offset,
/// has a superblock version above 3, or ends before the flags field.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[track_caller]
pub fn consistency_flags(path: impl AsRef<Path>) -> u32 {
    let path = path.as_ref();
    let (file, at) = read_and_locate_superblock(path);
    match version_at(&file, at) {
        // Signature(8) + version(1) + free-space version(1) + root symbol-table entry version(1) +
        // reserved(1) + shared-header-message version(1) + size of offsets(1) + size of lengths(1)
        // + reserved(1) + group leaf node K(2) + group internal node K(2), as defined in "Format
        // Signature and Superblock" of the format specification, version 4.0.
        0 | 1 => bytes::u32_at(
            &file,
            at + SIGNATURE.len() + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 2 + 2,
        ),
        // Signature(8) + version(1) + size of offsets(1) + size of lengths(1) precede the one-byte
        // flags field in superblock versions 2 and 3, in the same section.
        2 | 3 => u32::from(bytes::u8_at(&file, at + SIGNATURE.len() + 1 + 1 + 1)),
        other => panic!("{path:?}: superblock version {other} has no consistency-flags field"),
    }
}

/// Returns the encoded base-relative root address from the superblock at `at`.
///
/// Reads the root address from superblock versions 0 through 3, defined in "Format Signature and
/// Superblock" of the [format specification, version 4.0][spec].
///
/// # Panics
///
/// Panics if the superblock version is above 3, the encoded offset width is outside 1 to 8,
/// or `file` ends inside the fields read.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
pub fn root_header_address(file: &[u8], at: usize) -> u64 {
    match version_at(file, at) {
        VERSION_0 | VERSION_1 => v0::Fields::read(file, at).root_header_address,
        VERSION_2 | VERSION_3 => {
            let width = usize::from(bytes::u8_at(file, at + SIGNATURE.len() + VERSION_FIELD_LEN));
            bytes::uint_at(
                file,
                at + SIGNATURE.len() + DIRECT_PREFIX_LEN + DIRECT_ROOT_ADDRESS_INDEX * width,
                width,
            )
        }
        version => panic!("unexpected superblock version {version}"),
    }
}

/// Returns the version byte of the superblock beginning at `at` in `file`.
///
/// # Panics
///
/// Panics if `file` ends before the version byte following [`SIGNATURE`].
#[track_caller]
pub fn version_at(file: &[u8], at: usize) -> u8 {
    // The version byte follows the signature ("Format Signature and Superblock", version 4.0).
    bytes::u8_at(file, at + SIGNATURE.len())
}

#[track_caller]
fn read_and_locate_superblock(path: &Path) -> (Vec<u8>, usize) {
    let file = crate::read_file(path);
    // "Format Signature and Superblock" of the format specification, version 4.0, defines the
    // valid superblock offsets as 0, 512, and successive powers of two.
    let at = core::iter::once(0)
        .chain((0..).map(|doubling| 512usize << doubling))
        .take_while(|at| *at < file.len())
        .find(|at| {
            file.get(*at..)
                .is_some_and(|rest| rest.starts_with(SIGNATURE))
        })
        .unwrap_or_else(|| {
            panic!(
                "{path:?}: no HDF5 signature at offset 0, 512 or a doubling of it in {} bytes",
                file.len()
            )
        });
    (file, at)
}

// Field offsets in superblock versions 2 and 3 ("Format Signature and Superblock", version 4.0):
// 1-byte version, 4-byte prefix (version, widths, flags), and root address after base, extension,
// and EOF addresses.
const VERSION_FIELD_LEN: usize = 1;
const DIRECT_PREFIX_LEN: usize = 4;
const DIRECT_ROOT_ADDRESS_INDEX: usize = 3;
