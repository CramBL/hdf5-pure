//! Global heap image builders and native libhdf5 fixtures.

#[cfg(feature = "libhdf5")]
pub mod attributes;
#[cfg(feature = "libhdf5")]
mod fixtures;
mod image;

#[cfg(feature = "libhdf5")]
pub use self::fixtures::{STRING_COUNT, create_libhdf5_file, strings};
pub use self::image::{
    Fixture, Form, REFERENCE_SIZE, UNDEFINED_ADDRESS, array_of, dataset_messages, hard_link,
    object_reference, reference, vlen_sequence, vlen_string, with_integer,
};
