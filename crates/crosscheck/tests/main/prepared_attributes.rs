#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{
    DatatypeByteOrder, FloatingPointType, FormatError, LengthWidth, MaxExtent, OffsetWidth,
    RelativeAddress,
};
use hdf5_pure_format::__private::{
    AttributeMessage, Dataspace, DatatypeLocation, Encode, FormatWidths, write,
};
use hdf5_pure_format::Datatype;
use libhdf5::types::{FloatSize, TypeDescriptor};
use rstest::rstest;
use test_util::image::Image;
use test_util::link_info::{self, CreationIndex, Width};
use test_util::link_message::HardLink;
use test_util::object_header::v2::Header;
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util::{data_layout, dataspace, datatype};
use test_util_hdf5::lock;

#[rstest]
#[case::version_1("inline_v1", Placement::Version1)]
#[case::version_2("inline_v2", Placement::Inline)]
#[case::version_3("température", Placement::Inline)]
#[case::committed_datatype("committed", Placement::CommittedDatatype)]
#[case::shared_dataspace("shared_space", Placement::SharedDataspace)]
#[case::symbol_table_entry_dataspace("legacy_space", Placement::SymbolTableEntryDataspace)]
fn libhdf5_reads_prepared_attributes(#[case] name: &str, #[case] placement: Placement) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prepared_attributes.h5");
    std::fs::write(&path, image(name, placement)).unwrap();

    let _guard = lock::libhdf5_guard();
    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.attr_names().unwrap(), [name]);
    let attribute = dataset.attr(name).unwrap();
    assert_eq!(
        attribute.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Float(FloatSize::U8)
    );
    assert_eq!(attribute.shape(), [VALUES.len()]);
    assert_eq!(attribute.read_raw::<f64>().unwrap(), VALUES);
    drop(attribute);
    drop(dataset);
    file.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum Placement {
    Version1,
    Inline,
    CommittedDatatype,
    SharedDataspace,
    SymbolTableEntryDataspace,
}

fn image(name: &str, placement: Placement) -> Vec<u8> {
    let superblock = Superblock::new(Widths::EIGHT);
    let mut image = Image::starting_with(&superblock.build());
    let committed_datatype = address(
        image.append(
            &Header::new()
                .message(Message::new(MessageType::DATATYPE, &datatype::f64_le()))
                .build(),
        ),
    );
    let shared_dataspace = address(
        image.append(
            &Header::new()
                .message(Message::new(
                    MessageType::DATASPACE,
                    &dataspace::VersionTwo::simple(Widths::EIGHT, &[2], Some(&[5])).build(),
                ))
                .build(),
        ),
    );
    let attribute = AttributeMessage {
        name: name.into(),
        datatype: Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
            DatatypeByteOrder::LittleEndian,
        )),
        dataspace: Dataspace::simple(vec![2], Some(vec![MaxExtent::Fixed(5)])).unwrap(),
        raw_data: VALUES.map(f64::to_le_bytes).concat(),
        datatype_location: match placement {
            Placement::CommittedDatatype => {
                DatatypeLocation::Committed(RelativeAddress::new(committed_datatype))
            }
            Placement::Version1
            | Placement::Inline
            | Placement::SharedDataspace
            | Placement::SymbolTableEntryDataspace => DatatypeLocation::Inline,
        },
    };
    let body = prepare(&attribute, placement, shared_dataspace)
        .unwrap()
        .to_bytes()
        .unwrap();
    let dataset = Header::new().messages([
        Message::new(
            MessageType::DATASPACE,
            &dataspace::VersionTwo::scalar().build(),
        ),
        Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        Message::new(MessageType::DATA_LAYOUT, &data_layout::compact(&[0; 8])),
        Message::new(MessageType::ATTRIBUTE, &body),
    ]);
    let dataset_address = address(image.append(&dataset.build()));
    let link_info = link_info::Body::new(Width::Eight, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build();
    let root = Header::new().messages([
        Message::new(MessageType::LINK_INFO, &link_info),
        Message::new(
            MessageType::LINK,
            &HardLink::new("values", dataset_address).build(Widths::EIGHT),
        ),
    ]);
    let root_address = address(image.append(&root.build()));
    image.place(
        0,
        &superblock
            .root_header_address(root_address)
            .eof_address(address(image.as_bytes().len()))
            .build(),
    );
    image.build()
}

fn prepare(
    attribute: &AttributeMessage,
    placement: Placement,
    shared_dataspace: u64,
) -> Result<write::AttributeBody<'_>, FormatError> {
    match placement {
        Placement::Version1 => write::AttributeBody::v1(attribute, WIDTHS),
        Placement::Inline | Placement::CommittedDatatype => {
            write::AttributeBody::new(attribute, WIDTHS)
        }
        Placement::SharedDataspace => write::AttributeBody::new(attribute, WIDTHS)?
            .with_shared_dataspace(write::SharedReference::object_header(
                WIDTHS.offsets,
                RelativeAddress::new(shared_dataspace),
            )?),
        Placement::SymbolTableEntryDataspace => write::AttributeBody::new(attribute, WIDTHS)?
            .with_shared_dataspace(write::SharedReference::symbol_table_entry(
                WIDTHS,
                0,
                RelativeAddress::new(shared_dataspace),
            )?),
    }
}

fn address(offset: usize) -> u64 {
    u64::try_from(offset).unwrap()
}

const VALUES: [f64; 2] = [21.5, -3.25];

const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
