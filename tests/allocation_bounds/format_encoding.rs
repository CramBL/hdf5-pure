use hdf5_pure::OffsetWidth;
use hdf5_pure::RelativeAddress;
use hdf5_pure_core::__private::SuperblockStatus;
use hdf5_pure_core::{BaseAddress, PhysicalAddress};
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::ModernSuperblockLayout;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::write;
use hdf5_pure_format::__private::{
    LinkMessage, LinkMessageV1, LinkMessageView, LinkStorageError, LinkTargetView, LinkWireError,
};
use rstest::rstest;
use test_util::allocation;
use test_util::dataspace;
use test_util::link_message::{HardLink, SymbolicLink};
use test_util::superblock::VERSION_3;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

#[test]
fn superblock_preparation_and_stack_encoding_allocate_nothing() {
    let widths = FormatWidths::from_sizes(2, 8).unwrap();
    let (bytes, written) =
        allocation::assert_no_allocations("superblock_stack_encoding", 1024, || {
            let layout = ModernSuperblockLayout::new(widths);
            let superblock = write::Superblock::from_fields(
                layout,
                SuperblockStatus::Three(0x80),
                BaseAddress::new(512),
                Some(RelativeAddress::new(64)),
                PhysicalAddress::new(4096),
                RelativeAddress::new(96),
            )
            .unwrap();
            let mut bytes = [0xa5; write::Superblock::MAX_ENCODED_SIZE];
            let written = superblock.write_into(&mut bytes).unwrap();
            (bytes, written)
        });
    let expected = Superblock::new(Widths::new(2, 8))
        .version(VERSION_3)
        .consistency_flags(0x80)
        .base_address(512)
        .extension_address(64)
        .eof_address(4096)
        .root_header_address(96)
        .build();
    assert_eq!(written, expected.len());
    assert_eq!(&bytes[..written], expected);
    assert_eq!(&bytes[written..], vec![0xa5; bytes.len() - written]);
}

#[test]
fn parsing_ten_thousand_hard_link_messages_has_bounded_allocations() {
    const LINK_COUNT: usize = 10_000;
    allocation::assert_profiler_active("hard_link_messages_control", 1_024);

    let mut encoded_links = Vec::with_capacity(LINK_COUNT);
    let mut expected = Vec::with_capacity(LINK_COUNT);
    for index in 0..LINK_COUNT {
        let name = format!("link_{index:05}");
        let address = (u64::try_from(index).unwrap() + 1) * 64;
        encoded_links.push(HardLink::new(&name, address).build(Widths::EIGHT));
        expected.push((name.into_bytes(), RelativeAddress::new(address)));
    }

    let info_bytes = LinkInfoMessage::compact(OffsetWidth::Eight, None, false)
        .to_bytes()
        .unwrap();

    let (storage, measured) = allocation::measure("hard_link_messages_parse_and_assemble", || {
        let mut links = Vec::with_capacity(LINK_COUNT);
        for data in &encoded_links {
            links.push(OwnedLink::parse(data, OffsetWidth::Eight).unwrap());
        }
        GroupLinkStorage::parse(&info_bytes, links, OffsetWidth::Eight).unwrap()
    });

    assert_eq!(storage.links().len(), LINK_COUNT);
    for (link, (name, address)) in storage.links().iter().zip(&expected) {
        assert_eq!(link.name(), name);
        assert_eq!(
            link.target(),
            &OwnedLinkTarget::Hard {
                object_header_address: *address
            }
        );
    }

    let retained_floor = u64::try_from(
        LINK_COUNT * size_of::<OwnedLink>()
            + expected.iter().map(|(name, _)| name.len()).sum::<usize>(),
    )
    .unwrap();
    assert!(measured.blocks > LINK_COUNT as u64, "{measured}");
    assert!(measured.blocks <= 2 * LINK_COUNT as u64, "{measured}");
    assert!(measured.live_bytes >= retained_floor, "{measured}");
    assert!(measured.live_bytes <= 84 * LINK_COUNT as u64, "{measured}");
    assert!(measured.peak_bytes >= measured.live_bytes, "{measured}");
    assert!(measured.peak_bytes <= 120 * LINK_COUNT as u64, "{measured}");
    assert!(measured.bytes >= measured.peak_bytes, "{measured}");
    assert!(measured.bytes <= 120 * LINK_COUNT as u64, "{measured}");
}

#[rstest]
#[case::inline(None, "inline_attribute_body")]
#[case::committed(Some(0x1234), "committed_attribute_body")]
fn prepared_attribute_body_allocates_only_for_owned_output(
    #[case] address: Option<u64>,
    #[case] region: &str,
) {
    use hdf5_pure_core::Dataspace;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::{AttributeMessage, DatatypeLocation};
    use hdf5_pure_format::LengthWidth;
    use test_util::attribute::{UnpaddedAttribute, UnpaddedVersion};
    use test_util::datatype::leaf::{Leaf, Version};

    let dimensions = [1024];
    let raw_data = vec![0x17; usize::try_from(dimensions[0]).unwrap() * 4];
    let datatype_bytes = Leaf::LittleInteger.bytes(Version::One);
    let datatype = read::Datatype::from_record(&datatype_bytes)
        .unwrap()
        .into_datatype();
    let message = AttributeMessage {
        name: "array".into(),
        datatype,
        dataspace: Dataspace::simple(dimensions.to_vec(), None).unwrap(),
        raw_data,
        datatype_location: address.map_or(DatatypeLocation::Inline, |address| {
            DatatypeLocation::Committed(RelativeAddress::new(address))
        }),
    };
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Two,
    };
    let wire_widths = Widths::new(8, 2);
    let dataspace = dataspace::VersionTwo::simple(wire_widths, &dimensions, None).build();
    let expected = match address {
        None => UnpaddedAttribute::inline(
            UnpaddedVersion::Two,
            &message.name,
            &datatype_bytes,
            &dataspace,
            &message.raw_data,
        ),
        Some(address) => UnpaddedAttribute::committed(
            UnpaddedVersion::Two,
            &message.name,
            address,
            wire_widths,
            &dataspace,
            &message.raw_data,
        ),
    }
    .build();

    let (owned, measured) = allocation::measure(&format!("{region}_owned"), || {
        write::AttributeBody::new(&message, widths)
            .unwrap()
            .to_bytes()
            .unwrap()
    });
    assert_eq!(measured.blocks, 1, "{measured}");
    assert_eq!(
        measured.bytes,
        u64::try_from(expected.len()).unwrap(),
        "{measured}"
    );
    assert_eq!(measured.live_bytes, measured.bytes, "{measured}");
    assert_eq!(owned, expected);

    let mut output = vec![0xa5; expected.len()];
    let (written, measured) = allocation::measure(&format!("{region}_bounded"), || {
        write::AttributeBody::new(&message, widths)
            .unwrap()
            .write_into(&mut output)
            .unwrap()
    });
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(written, expected.len());
    assert_eq!(output, expected);
}

#[test]
fn borrowed_external_link_decoding_allocates_nothing() {
    let object_path = [0xff; 2048];
    let bytes = SymbolicLink::external_bytes("x", b"source.h5", &object_path).build();
    let (control, measured) = allocation::measure("borrowed_link_control", || {
        core::hint::black_box(object_path.to_vec())
    });
    assert!(measured.blocks > 0, "{measured}");
    assert_eq!(measured.live_bytes, 2048, "{measured}");
    drop(control);

    let (view, measured) = allocation::measure("borrowed_link_decode", || {
        LinkMessageView::parse_prefix(&bytes, OffsetWidth::Eight).unwrap()
    });
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(view.name_bytes(), b"x");
    assert_eq!(
        view.target(),
        LinkTargetView::External {
            filename: b"source.h5",
            object_path: &object_path,
        },
    );
    assert_eq!(view.consumed(), bytes.len());
}

#[test]
fn exact_owned_link_decoding_rejects_trailing_bytes_before_allocating() {
    let mut bytes = SymbolicLink::external("x", "source.h5", "/target").build();
    let (link, control) = allocation::measure("owned_link_exact_control", || {
        LinkMessageV1::parse(&bytes, OffsetWidth::Eight).unwrap()
    });
    assert!(control.blocks > 0, "{control}");
    assert_eq!(link.name().as_bytes(), b"x");
    bytes.push(0xa5);
    let ((wire, storage), measured) = allocation::measure("owned_link_trailing_bytes", || {
        (
            LinkMessageV1::parse(&bytes, OffsetWidth::Eight),
            OwnedLink::parse(&bytes, OffsetWidth::Eight),
        )
    });
    assert_eq!(wire.unwrap_err(), LinkWireError::TrailingBytes);
    assert_eq!(storage.unwrap_err(), LinkStorageError::TrailingBytes);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
}

#[test]
fn borrowed_external_link_encoding_allocates_nothing() {
    let object_path = [0xff; 2048];
    let bytes = SymbolicLink::external_bytes("x", b"source.h5", &object_path).build();
    let view = LinkMessageView::parse_prefix(&bytes, OffsetWidth::Eight).unwrap();
    let (control, measured) = allocation::measure("borrowed_link_encode_control", || {
        core::hint::black_box(bytes.clone())
    });
    assert!(measured.blocks > 0, "{measured}");
    assert_eq!(
        measured.live_bytes,
        u64::try_from(bytes.len()).unwrap(),
        "{measured}"
    );
    drop(control);
    let mut output = vec![0; bytes.len()];
    let (written, measured) = allocation::measure("borrowed_link_encode", || {
        view.encoding(OffsetWidth::Eight)
            .unwrap()
            .write_into(&mut output)
            .unwrap()
    });
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(written, bytes.len());
    assert_eq!(output, bytes);
}

#[test]
fn filter_pipeline_preparation_and_bounded_encoding_allocate_nothing() {
    let (version, filters, expected) = named_filter_pipeline();
    let (control, measured) = allocation::measure("filter_pipeline_bounded_control", || {
        core::hint::black_box(expected.clone())
    });
    assert!(measured.blocks > 0, "{measured}");
    assert_eq!(
        measured.live_bytes,
        u64::try_from(expected.len()).unwrap(),
        "{measured}"
    );
    drop(control);

    let mut output = vec![0xa5; expected.len()];
    let (written, measured) = allocation::measure("filter_pipeline_bounded", || {
        write::FilterPipeline::new(version, &filters)
            .unwrap()
            .write_into(&mut output)
            .unwrap()
    });
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(written, expected.len());
    assert_eq!(output, expected);
}

#[test]
fn owned_filter_pipeline_encoding_allocates_only_the_output() {
    use hdf5_pure_format::__private::FilterPipeline;

    let (version, filters, expected) = named_filter_pipeline();
    let pipeline = FilterPipeline::new(version, filters).unwrap();
    let (output, measured) = allocation::measure("filter_pipeline_owned", || pipeline.to_bytes());
    assert_eq!(measured.blocks, 1, "{measured}");
    assert_eq!(
        measured.bytes,
        u64::try_from(expected.len()).unwrap(),
        "{measured}"
    );
    assert_eq!(measured.live_bytes, measured.bytes, "{measured}");
    assert_eq!(output, expected);
}

fn named_filter_pipeline() -> (
    u8,
    Vec<hdf5_pure_format::__private::FilterDescription>,
    Vec<u8>,
) {
    use hdf5_pure_format::__private::FilterDescription;
    use test_util::filter_pipeline::{Pipeline, Version};

    let name = "filter".repeat(200);
    let mut fixture = Pipeline::new(Version::One);
    fixture.push(300, Some(&name), 0x83, &[7]).unwrap();
    fixture
        .push(301, Some("second"), 0x40, &[0, u32::MAX])
        .unwrap();
    let filters = fixture
        .filters()
        .iter()
        .map(|filter| FilterDescription {
            filter_id: filter.id(),
            name: filter.name().map(str::to_owned),
            flags: u16::from(filter.flags()),
            client_data: filter.client_data().to_vec(),
        })
        .collect();
    (fixture.version().byte(), filters, fixture.build())
}

#[test]
fn prepared_dataspace_uses_only_the_destination_allocation() {
    use hdf5_pure_core::Dataspace;
    use hdf5_pure_format::{LengthWidth, MaxExtent};
    use test_util::dataspace;
    use test_util::widths::Widths;

    let dimensions = [3, 5];
    let maximum_dimensions = [7, u64::MAX];
    let dataspace = Dataspace::simple(
        dimensions.to_vec(),
        Some(vec![MaxExtent::fixed(7).unwrap(), MaxExtent::unlimited()]),
    )
    .unwrap();
    let expected =
        dataspace::VersionTwo::simple(Widths::EIGHT, &dimensions, Some(&maximum_dimensions))
            .build();

    let (owned, measured) = allocation::measure("dataspace_owned", || {
        write::Dataspace::new(&dataspace, LengthWidth::Eight)
            .unwrap()
            .to_bytes()
    });
    assert_eq!(measured.blocks, 1, "{measured}");
    assert_eq!(
        measured.bytes,
        u64::try_from(expected.len()).unwrap(),
        "{measured}"
    );
    assert_eq!(measured.live_bytes, measured.bytes, "{measured}");
    assert_eq!(owned, expected);

    let mut output = vec![0xa5; expected.len()];
    let (written, measured) = allocation::measure("dataspace_bounded", || {
        write::Dataspace::new(&dataspace, LengthWidth::Eight)
            .unwrap()
            .write_into(&mut output)
            .unwrap()
    });
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(written, expected.len());
    assert_eq!(output, expected);
}

#[test]
fn direct_link_conversion_omits_a_temporary_body_allocation() {
    let bytes = SymbolicLink::external("x", "source.h5", &"/target".repeat(256)).build();
    let link = LinkMessage::parse(&bytes, OffsetWidth::Eight).unwrap();
    let (via_wire, wire) = allocation::measure("own_link_via_wire", || {
        let encoded = link.serialize(OffsetWidth::Eight).unwrap();
        OwnedLink::parse(&encoded, OffsetWidth::Eight).unwrap()
    });
    let (direct, measured) = allocation::measure("own_link_directly", || {
        OwnedLink::from_text(&link, OffsetWidth::Eight).unwrap()
    });
    assert_eq!(direct, via_wire);
    assert_eq!(direct.serialize(OffsetWidth::Eight).unwrap(), bytes);
    assert!(measured.blocks > 0, "{measured}");
    assert_eq!(measured.blocks + 1, wire.blocks, "{measured}, {wire}");
    assert_eq!(
        measured.bytes + u64::try_from(bytes.len()).unwrap(),
        wire.bytes,
        "{measured}, {wire}"
    );
    assert_eq!(measured.live_bytes, wire.live_bytes, "{measured}, {wire}");
}
