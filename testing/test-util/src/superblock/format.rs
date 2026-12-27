//! Superblock signature, version constants, and width encoding.

/// Converts an offset or length field width to its single-byte superblock encoding.
///
/// # Panics
///
/// Panics if `width` exceeds [`u8::MAX`].
#[track_caller]
pub(crate) fn width_byte(width: usize) -> u8 {
    u8::try_from(width).expect("a superblock field width is one to eight bytes")
}

/// The eight-byte HDF5 format signature (`\x89HDF\r\n\x1a\n`).
pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Superblock version 0.
pub const VERSION_0: u8 = 0;
/// Superblock version 1.
pub const VERSION_1: u8 = 1;
/// Superblock version 2.
pub const VERSION_2: u8 = 2;
/// Superblock version 3.
pub const VERSION_3: u8 = 3;
