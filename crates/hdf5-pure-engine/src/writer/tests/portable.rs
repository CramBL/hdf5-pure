use alloc::vec::Vec;
use core::panic::{RefUnwindSafe, UnwindSafe};

use hdf5_pure_core::{AttrValue, PhysicalAddress, UserblockSize};
use hdf5_pure_io::__private::{ByteWriter, EmissionError};
use hdf5_pure_metadata::__private::superblock;

use super::super::{FileBuilder, FileBuilderExt as _};

#[test]
fn file_builder_finish_and_finish_to_writer_emit_identical_bytes() {
    let buffered = sample_builder().finish().unwrap();
    let located = superblock::read(buffered.as_slice()).unwrap();
    assert_eq!(
        located.superblock.base_address().get(),
        UserblockSize::MIN.get()
    );
    assert_eq!(
        located.superblock.eof_address().get(),
        buffered.len() as u64
    );
    assert_eq!(&buffered[..6], b"engine");

    let mut streamed = LimitedWriter {
        bytes: Vec::new(),
        limit: None,
    };
    sample_builder().finish_to_writer(&mut streamed).unwrap();
    assert_eq!(streamed.bytes, buffered);
}

#[test]
fn file_builder_finish_to_writer_propagates_custom_writer_error() {
    let total = sample_builder().finish().unwrap().len();
    let limit = total / 2;
    let mut bounded = LimitedWriter {
        bytes: Vec::new(),
        limit: Some(limit),
    };
    let error = sample_builder().finish_to_writer(&mut bounded).unwrap_err();
    let EmissionError::Writer(error) = error else {
        panic!("expected EmissionError::Writer, got {error:?}");
    };
    assert_eq!(error, WriterLimitError(limit));
}

#[test]
fn file_builder_preserves_auto_traits() {
    fn assert_auto_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    assert_auto_traits::<FileBuilder>();
}

fn sample_builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_userblock_content(b"engine");
    builder.set_attr("version", AttrValue::I64(2));
    builder
        .create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0]);
    builder
        .create_group_with("nested", |group| {
            group.create_dataset("counts").with_data::<i32>(&[3, 4]);
            Ok(())
        })
        .unwrap();
    builder
}

struct LimitedWriter {
    bytes: Vec<u8>,
    limit: Option<usize>,
}

impl ByteWriter for LimitedWriter {
    type Error = WriterLimitError;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        if let Some(limit) = self.limit
            && self.bytes.len().saturating_add(bytes.len()) > limit
        {
            return Err(WriterLimitError(limit));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn put_zeros(&mut self, len: usize) -> Result<(), Self::Error> {
        if let Some(limit) = self.limit
            && self.bytes.len().saturating_add(len) > limit
        {
            return Err(WriterLimitError(limit));
        }
        self.bytes.resize(self.bytes.len() + len, 0);
        Ok(())
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.bytes.len() as u64)
    }
}

#[derive(Debug, Eq, PartialEq)]
struct WriterLimitError(usize);
