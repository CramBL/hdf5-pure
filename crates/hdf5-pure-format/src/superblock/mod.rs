//! The superblock parser and writer.
//!
//! A caller locates a superblock by reading the bytes of each range the parser returns and passing
//! them back: [`SuperblockLocator`] returns the range of each candidate address,
//! [`SuperblockSignature`] the range of the fields that fix the superblock's length, and
//! [`SuperblockRef`] the range of the whole superblock. A caller with the superblock's bytes in
//! memory can decode [`Superblock`] through [`DecodePrefix`] or [`DecodeFrame`].
//!
//! The superblock is defined in "Format Signature and Superblock" of the [format specification,
//! version 4.0][spec].
//!
//! [`DecodeFrame`]: crate::codec::DecodeFrame
//! [`DecodePrefix`]: crate::codec::DecodePrefix
//! [`Superblock`]: hdf5_pure_core::Superblock
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super

mod parse;
pub(crate) mod write;

pub use self::parse::{
    SuperblockCandidate, SuperblockCandidateRead, SuperblockLocator, SuperblockRef,
    SuperblockSignature,
};
pub use self::write::{ModernSuperblockLayout, serialize_superblock};

#[cfg(test)]
mod tests;
