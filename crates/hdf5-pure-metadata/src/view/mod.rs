//! Physical- and stored-coordinate views over byte readers and resident images.

mod bytes;
mod reader;

pub use self::bytes::StoredBytes;
pub use self::reader::PhysicalBytes;
pub use self::reader::PhysicalView;
pub use self::reader::RangeReader;
pub use self::reader::StoredView;

#[cfg(test)]
mod tests;
