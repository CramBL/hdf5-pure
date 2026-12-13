//! SHINES provenance: SHA-256 content hashing, provenance attributes, and
//! data-integrity verification.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::provenance::ATTR_SHA256;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::provenance::Provenance;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::provenance::sha256_hex;
#[cfg(feature = "std")]
pub use hdf5_pure_engine::VerifyResult;
