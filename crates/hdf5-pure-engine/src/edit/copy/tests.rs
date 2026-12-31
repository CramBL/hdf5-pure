use core::num::NonZeroU32;

use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MessageType as CoreMessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags as FormatMessageFlags;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util::attribute::{self, Attribute};
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::dense_attributes;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags;
use test_util::object_header::MessageType;
use test_util::object_header::v2;
use test_util::sohm;
use test_util::widths::Widths;

use super::super::attributes::DenseAttrSet;
use super::super::object_header::OhRegion;
use super::{
    CopyLink, CopyNode, CopyNodeId, CopyTree, FreshCopyCount, ObjModel, SharedCopyMode, WriteEngine,
};
use crate::FileBuilder;
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::BytesSource;
use crate::source::OpenedSource;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod allocation;

#[rstest]
#[case::root(vec![], vec![], vec![])]
#[case::child(vec![vec![]], vec![0], vec![1])]
#[case::aliases(vec![vec![]], vec![0, 0], vec![2])]
#[case::nested(vec![vec![], vec![0]], vec![1], vec![1, 1])]
fn fresh_copy_counts_follow_destination_links(
    #[case] descendants: Vec<Vec<usize>>,
    #[case] root: Vec<usize>,
    #[case] expected: Vec<u32>,
) {
    let tree = CopyTree {
        descendants: descendants.into_iter().map(group_node).collect(),
        root: group_node(root),
    };
    assert_eq!(
        tree.fresh_counts()
            .unwrap()
            .into_iter()
            .map(|count| count.0.get())
            .collect::<Vec<_>>(),
        expected
    );
}

#[rstest]
#[case::unlinked(vec![vec![]], vec![], "a copied descendant has no destination link")]
#[case::missing(vec![], vec![0], "a copied link has no destination object")]
fn fresh_copy_counts_reject_incomplete_destination_topology(
    #[case] descendants: Vec<Vec<usize>>,
    #[case] root: Vec<usize>,
    #[case] expected: &str,
) {
    let tree = CopyTree {
        descendants: descendants.into_iter().map(group_node).collect(),
        root: group_node(root),
    };
    let Err(error) = tree.fresh_counts() else {
        panic!("an incomplete topology must be rejected");
    };
    assert!(
        matches!(&error, Error::Format(FormatError::Internal(reason)) if reason == expected),
        "{error:?}"
    );
}

#[rstest]
#[case::implicit(vec![], 1, None)]
#[case::inserted(vec![], 2, None)]
#[case::explicit(vec![Message::reference_count(2)], 1, None)]
#[case::excess(vec![Message::reference_count(u32::MAX)], 1, None)]
#[case::repeated(vec![Message::reference_count(2), Message::reference_count(2)], 1, Some("a copied object has repeated reference-count messages"))]
#[case::shared(vec![Message::reference_count(2).with_flags(MessageFlags::SHARED)], 1, Some("a copied object has an unsupported reference-count message"))]
#[case::version(vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[1, 2, 0, 0, 0])], 1, Some("a copied object has an unsupported reference-count message"))]
#[case::short(vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[0, 2])], 1, Some("a copied object has an unsupported reference-count message"))]
fn fresh_copy_counts_replace_only_supported_destination_counts(
    #[case] messages: Vec<Message>,
    #[case] count: u32,
    #[case] expected: Option<&str>,
) {
    let source = OhRegion::new(
        crate::file_writer::WIDTHS,
        v2::message_records(&messages, v2::HeaderFlags::default()),
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    let original = source.clone();
    let mut destination = source.clone();
    let result = FreshCopyCount(NonZeroU32::new(count).unwrap()).apply(&mut destination);
    if let Some(expected) = expected {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::EditUnsupported(reason) if reason == expected),
            "{error:?}"
        );
        assert_eq!(&destination[..], &original[..]);
    } else {
        result.unwrap();
        assert_eq!(destination.reference_count_mut().unwrap().count(), count);
    }
    assert_eq!(&source[..], &original[..]);
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
fn dense_copy_inspects_datatypes_before_short_values(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[values(false, true)] reference: bool,
) {
    let datatype = if reference {
        datatype::object_reference(u32::from(offsets.get()))
    } else {
        datatype::f64_le()
    };
    let message = Attribute::new("value", &datatype, &dataspace::scalar(), &[]).build();
    let bytes = dense_attributes::one_message(
        &message,
        Widths::new(usize::from(offsets.get()), usize::from(lengths.get())),
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("short-attribute.h5");
    std::fs::write(&path, &bytes).unwrap();
    let source = BytesSource::new(bytes.as_slice());
    let located = superblock::read(bytes.as_slice()).unwrap();
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let object = WriteEngine::read_object(
        &OpenedSource::from_source(&source, ImageFormat::new(located.widths, addresses)),
        AccessMode::ReadOnly,
        ObjectId::new(
            addresses
                .to_physical(located.superblock.root_group_address())
                .unwrap(),
        ),
        located.widths,
        SharedCopyMode::InlineSharedHeap(None),
    );
    let Err(error) = object else {
        panic!("a short dense attribute must be rejected");
    };
    if reference {
        assert!(
            matches!(error, Error::Format(FormatError::ReferenceWidthUnsupported { offset_size }) if offset_size == offsets.get()),
            "{error:?}"
        );
    } else {
        assert!(
            matches!(error, Error::Format(FormatError::UnexpectedEof { expected, available }) if expected == message.len() + size_of::<f64>() && available == message.len()),
            "{error:?}"
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    directory.close().unwrap();
}

#[rstest]
#[case::resident(true)]
#[case::streaming(false)]
fn prepare_copy_from_reads_subtree_from_opened_source(#[case] resident: bool) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data::<i32>(&[11, 22]);
    let bytes = builder.finish().unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let format = ImageFormat::new(
        located.widths,
        AddressMap::from_effective_base(located.superblock.base_address()),
    );
    let source = BytesSource::new(bytes.as_slice());
    let opened = if resident {
        OpenedSource::from_bytes(&bytes, format)
    } else {
        OpenedSource::from_source(&source, format)
    };

    let tree = WriteEngine::prepare_copy_from(
        located.widths,
        &opened,
        &located.superblock,
        AccessMode::ReadOnly,
        &ObjectPathBuf::parse("values").unwrap(),
        &ObjectPathBuf::parse("copied").unwrap(),
    )
    .unwrap();
    assert!(tree.descendants.is_empty());
    let CopyNode::DatasetContiguous {
        data: Some(data), ..
    } = tree.root
    else {
        panic!("expected a contiguous dataset copy");
    };
    let expected: Vec<u8> = [11_i32, 22]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(data, expected);
}

#[rstest]
#[case::mismatched_widths(
    FormatWidths::from_sizes(4, 8).unwrap(),
    0,
    "values",
    "copied",
    "cross-file copy requires matching address and length widths",
)]
#[case::userblock(
    FormatWidths::EIGHT,
    512,
    "values",
    "copied",
    "cross-file copy requires the source file to have no userblock (base address 0)"
)]
#[case::root_source(FormatWidths::EIGHT, 0, "", "copied", "cannot copy the root group")]
#[case::empty_destination(FormatWidths::EIGHT, 0, "values", "", "copy destination path is empty")]
fn prepare_copy_from_rejects_invalid_source_or_paths(
    #[case] destination_widths: FormatWidths,
    #[case] userblock: u64,
    #[case] src: &str,
    #[case] dst: &str,
    #[case] expected: &str,
) {
    let mut builder = FileBuilder::new();
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    builder.create_dataset("values").with_data::<i32>(&[11, 22]);
    let bytes = builder.finish().unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let opened = OpenedSource::from_bytes(
        &bytes,
        ImageFormat::new(
            located.widths,
            AddressMap::from_effective_base(located.superblock.base_address()),
        ),
    );

    let Err(error) = WriteEngine::prepare_copy_from(
        destination_widths,
        &opened,
        &located.superblock,
        AccessMode::ReadOnly,
        &ObjectPathBuf::parse(src).unwrap(),
        &ObjectPathBuf::parse(dst).unwrap(),
    ) else {
        panic!("invalid cross-file copy request must be rejected");
    };
    assert!(
        matches!(error, Error::EditUnsupported(reason) if reason == expected),
        "{error:?}"
    );
}

#[rstest]
#[case::same_file(SharedCopyMode::InlineSharedHeap(None))]
#[case::cross_file(SharedCopyMode::RejectForeign)]
fn read_object_clears_shareable_flag_while_preserving_other_flags(
    #[case] mode: SharedCopyMode<'static>,
) {
    let header = v2::Header::new()
        .message(
            Message::new(MessageType::DATATYPE, &datatype::f64_le())
                .with_flags(MessageFlags::CONSTANT | MessageFlags::SHAREABLE),
        )
        .message(
            Message::new(MessageType::DATASPACE, &dataspace::scalar())
                .with_flags(MessageFlags::SHAREABLE),
        )
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::compact(&1.0_f64.to_le_bytes()),
        ))
        .build();
    let source = BytesSource::new(header.as_slice());
    let opened = OpenedSource::from_source(
        &source,
        ImageFormat::new(
            crate::file_writer::WIDTHS,
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
    );
    let ObjModel::DatasetVerbatim { region, .. } = WriteEngine::read_object(
        &opened,
        AccessMode::ReadWrite,
        ObjectId::new(PhysicalAddress::new(0)),
        crate::file_writer::WIDTHS,
        mode,
    )
    .unwrap() else {
        panic!("expected a compact dataset");
    };
    let mut flags = Vec::new();
    let mut pos = 0;
    while let Some(record) = region.next_record(pos).unwrap() {
        flags.push((record.msg_type(), record.flags()));
        pos = record.body_range().end;
    }
    assert_eq!(
        flags,
        vec![
            (CoreMessageType::DATATYPE, FormatMessageFlags::CONSTANT),
            (CoreMessageType::DATASPACE, FormatMessageFlags::NONE),
            (CoreMessageType::DATA_LAYOUT, FormatMessageFlags::NONE),
        ]
    );
}

#[rstest]
#[case::shared_non_shareable_message(
    Message::new(
        MessageType::OBJECT_REFERENCE_COUNT,
        &sohm::heap_reference([1; sohm::HEAP_ID_LEN]),
    )
    .with_flags(MessageFlags::SHARED),
    "a copied object contains an unsupported shared header message"
)]
#[case::committed_dataspace(
    Message::new(MessageType::DATASPACE, &datatype::committed_reference(0x320))
        .with_flags(MessageFlags::SHARED),
    "a copied object contains an unsupported committed header message"
)]
#[case::committed_attribute(
    Message::new(MessageType::ATTRIBUTE, &datatype::committed_reference(0x320))
        .with_flags(MessageFlags::SHARED),
    "a copied object contains an unsupported committed header message"
)]
#[case::attribute_with_committed_dataspace(
    Message::new(
        MessageType::ATTRIBUTE,
        &Attribute::new(
            "label",
            &datatype::f64_le(),
            &datatype::committed_reference(0x320),
            &1.0_f64.to_le_bytes(),
        )
        .flags(attribute::Flags::SHARED_DATASPACE)
        .build(),
    ),
    "a copied attribute contains an unsupported committed dataspace reference"
)]
fn read_object_rejects_unsupported_shared_records(
    #[case] message: Message,
    #[case] expected: &str,
) {
    let header = v2::Header::new()
        .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
        .message(Message::new(MessageType::DATASPACE, &dataspace::scalar()))
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::compact(&1.0_f64.to_le_bytes()),
        ))
        .message(message)
        .build();
    let source = BytesSource::new(header.as_slice());
    let opened = OpenedSource::from_source(
        &source,
        ImageFormat::new(
            crate::file_writer::WIDTHS,
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
    );
    let Err(error) = WriteEngine::read_object(
        &opened,
        AccessMode::ReadWrite,
        ObjectId::new(PhysicalAddress::new(0)),
        crate::file_writer::WIDTHS,
        SharedCopyMode::InlineSharedHeap(None),
    ) else {
        panic!("unsupported shared record must be rejected");
    };
    assert!(
        matches!(error, Error::EditUnsupported(reason) if reason == expected),
        "{error:?}"
    );
}

#[test]
fn push_inlined_message_body_rejects_oversized_body() {
    let mut region = OhRegion::default();
    let oversized = vec![0_u8; crate::error::OBJECT_HEADER_MESSAGE_MAX + 1];
    let error = super::push_inlined_message_body(
        &mut region,
        CoreMessageType::DATASPACE,
        FormatMessageFlags::NONE,
        0,
        &oversized,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            Error::EditUnsupported(
                "an inlined shared-message body exceeds the object-header message size limit"
            )
        ),
        "{error:?}"
    );
}

fn group_node(targets: Vec<usize>) -> CopyNode {
    CopyNode::Group {
        region: OhRegion::default(),
        links: targets
            .into_iter()
            .map(|target| CopyLink {
                addr_off: 0,
                target: CopyNodeId(target),
            })
            .collect(),
        dense_attrs: DenseAttrSet::default(),
    }
}
