//! Superblock constants, inspection helpers, and fixture builders.
//!
//! Superblock layouts are defined in "Format Signature and Superblock" of the [format
//! specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super

mod format;
mod inspect;
pub mod v0;
pub mod v2;

pub(crate) use self::format::width_byte;
pub use self::format::{SIGNATURE, VERSION_0, VERSION_1, VERSION_2, VERSION_3};
pub use self::inspect::{consistency_flags, root_header_address, version, version_at};

#[cfg(test)]
mod tests;
