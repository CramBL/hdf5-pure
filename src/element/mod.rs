//! Stored-value element conversion and typed dataset I/O.

#[cfg(feature = "std")]
mod facade;
mod fixed_ascii;
mod fixed_bytes;
mod stored;
#[cfg(test)]
mod tests;

#[cfg(feature = "std")]
pub use self::facade::H5Element;
#[cfg(feature = "std")]
pub use self::fixed_ascii::FixedAscii;
#[cfg(feature = "std")]
pub(crate) use self::stored::ElementDecoder;
pub(crate) use self::stored::StoredElement;
