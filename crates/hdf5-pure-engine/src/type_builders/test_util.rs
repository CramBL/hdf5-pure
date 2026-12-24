//! Test doubles for the tests of dataset staging and preparation.

use alloc::vec::Vec;

use hdf5_pure_core::FormatError;

use crate::chunked_write::ChunkProvider;
use crate::type_builders::{DatasetBlock, DatasetDataProducer};

/// A chunk provider and data producer whose reads return an error.
pub(crate) struct UnreadProvider;

impl ChunkProvider for UnreadProvider {
    fn chunk_bytes(&self, _: usize, _: &mut Vec<u8>) -> Result<(), FormatError> {
        Err(FormatError::Internal("the provider was read".into()))
    }
}

impl DatasetDataProducer for UnreadProvider {
    fn block_bytes(&self, _: DatasetBlock, _: &mut Vec<u8>) -> Result<(), FormatError> {
        Err(FormatError::Internal("the provider was read".into()))
    }
}
