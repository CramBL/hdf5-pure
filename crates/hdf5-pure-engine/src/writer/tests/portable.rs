use alloc::vec::Vec;
use core::panic::{RefUnwindSafe, UnwindSafe};

use hdf5_pure_core::{
    AttrValue, ExternalLink, LinkTarget, PhysicalAddress, SoftLink, UserblockSize,
};
use hdf5_pure_io::__private::{ByteWriter, EmissionError};
use hdf5_pure_metadata::__private::superblock;

use super::super::{FileBuilder, FileBuilderExt as _};
use crate::creation_order::CreationOrder;
use crate::file_create_properties::FileCreateProperties;
use crate::link_phase_change::LinkPhaseChange;
use crate::reader::File;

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

#[test]
fn file_builder_root_group_link_policy_setters_match_create_properties_in_no_std() {
    let custom_phase_change = LinkPhaseChange::from_constants::<12, 4>();

    let mut via_setters = FileBuilder::new();
    via_setters
        .with_root_group_link_phase_change(custom_phase_change)
        .with_root_group_link_creation_order(CreationOrder::Indexed);
    via_setters.create_dataset("second").with_data::<i32>(&[2]);
    via_setters.create_dataset("first").with_data::<i32>(&[1]);
    let setter_bytes = via_setters.finish().unwrap();

    let mut via_properties = FileBuilder::new();
    via_properties.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(custom_phase_change)
            .with_root_group_link_creation_order(CreationOrder::Indexed),
    );
    via_properties
        .create_dataset("second")
        .with_data::<i32>(&[2]);
    via_properties
        .create_dataset("first")
        .with_data::<i32>(&[1]);
    let property_bytes = via_properties.finish().unwrap();

    assert_eq!(setter_bytes, property_bytes);

    let file = File::from_bytes(setter_bytes).unwrap();
    assert_eq!(
        file.root().link_phase_change().unwrap(),
        custom_phase_change
    );
    assert_eq!(
        file.root().link_creation_order().unwrap(),
        CreationOrder::Indexed
    );
}

#[test]
fn file_and_group_builder_symbolic_links_work_in_no_std() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data::<i32>(&[11, 22]);
    builder.create_soft_link("root_soft", SoftLink::new("/values").unwrap());
    builder.create_external_link(
        "root_ext",
        ExternalLink::new("other.h5", "/values").unwrap(),
    );
    builder.create_group_with("nested", |group| {
        group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
        group.create_soft_link("to_root", SoftLink::new("/values").unwrap());
        group.create_external_link("ext", ExternalLink::new("sibling.h5", "/v").unwrap());
    });

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("root_soft").unwrap().read::<i32>().unwrap(),
        [11, 22]
    );
    assert_eq!(
        file.dataset("nested/to_root")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [11, 22]
    );
    assert_eq!(
        file.root().link("root_ext").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/values").unwrap())
    );
    assert_eq!(
        file.group("nested")
            .unwrap()
            .link("ext")
            .unwrap()
            .unwrap()
            .target(),
        &LinkTarget::External(ExternalLink::new("sibling.h5", "/v").unwrap())
    );
}

fn sample_builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_userblock_content(b"engine");
    builder.set_attr("version", AttrValue::I64(2));
    builder
        .create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0]);
    builder.create_group_with("nested", |group| {
        group.create_dataset("counts").with_data::<i32>(&[3, 4]);
    });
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
