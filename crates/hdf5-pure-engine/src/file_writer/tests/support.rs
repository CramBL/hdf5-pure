use hdf5_pure_core::{PhysicalAddress, Superblock};
use hdf5_pure_data::__private::{self as data, FillPattern, RawReadSpec, WholeReadPlan};
use hdf5_pure_format::__private::{
    AccessMode, AttributeContext, DataLayout, DataspaceFormatExt as _, DecodePrefix as _,
    MessageRecordLayout, ObjectHeader, read,
};
use hdf5_pure_metadata::__private::{
    AddressMap, PhysicalBytes, StoredBytes, attribute, group, object_header, superblock,
};
use test_util::dataspace::VersionTwo;
use test_util::object_header::Message as FixtureMessage;
use test_util::object_header::MessageFlags as FixtureFlags;
use test_util::object_header::MessageType as FixtureType;
use test_util::object_header::v2::{Header, HeaderFlags};
use test_util::widths::Widths;

use super::super::*;
use crate::object_path::ObjectPath;

/// A [`ByteWriter`] that records written slices by physical offset without allocating zero-filled
/// runs.
pub(super) struct SparseWriter {
    pub(super) position: u64,
    pub(super) chunks: Vec<(u64, Vec<u8>)>,
}

impl ByteWriter for SparseWriter {
    type Error = FormatError;

    fn put(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        self.chunks.push((self.position, bytes.to_vec()));
        self.position += bytes.len() as u64;
        Ok(())
    }

    fn put_zeros(&mut self, len: usize) -> Result<(), FormatError> {
        self.position += len as u64;
        Ok(())
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.position)
    }
}

pub(super) fn test_dataset_space() -> Dataspace {
    Dataspace::simple(vec![3], None).unwrap()
}

pub(super) fn test_dataset_header(
    dt: &Datatype,
    location: &DatatypeLocation,
    ds: &Dataspace,
) -> Vec<u8> {
    let prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0),
        ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
    };
    let header = HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
        .with_widths(FormatWidths {
            offsets: OffsetWidth::Two,
            lengths: LengthWidth::Two,
        })
        .with_prefix(prefix);
    build_dataset_oh(
        dt,
        location,
        ds,
        contiguous_data_layout(LibVer::V18, RelativeAddress::new(0x4321), 3, header.widths)
            .unwrap(),
        &[],
        None,
        FillTime::IfSet,
        None,
        header,
    )
    .unwrap()
}

pub(super) fn expected_dataset_header(location: &DatatypeLocation) -> Vec<u8> {
    let datatype = match location {
        DatatypeLocation::Inline => FixtureMessage::new(FixtureType::DATATYPE, &UNSIGNED_BYTE)
            .with_flags(FixtureFlags::CONSTANT),
        DatatypeLocation::Committed(_) => {
            FixtureMessage::new(FixtureType::DATATYPE, &[2, 2, 0x34, 0x12])
                .with_flags(FixtureFlags::CONSTANT | FixtureFlags::SHARED)
        }
    };
    let dataspace = VersionTwo::simple(Widths::new(2, 2), &[3], None).build();
    Header::new()
        .flags(HeaderFlags::TRACKS_CREATION_ORDER)
        .message(datatype)
        .message(FixtureMessage::new(FixtureType::DATASPACE, &dataspace))
        .message(
            FixtureMessage::new(FixtureType::FILL_VALUE, &[3, 0x0a])
                .with_flags(FixtureFlags::CONSTANT),
        )
        .message(FixtureMessage::new(
            FixtureType::DATA_LAYOUT,
            &[3, 1, 0x21, 0x43, 3, 0],
        ))
        .build()
}

pub(super) fn expected_committed_datatype_header(references: u32) -> Vec<u8> {
    let mut header = Header::new().message(
        FixtureMessage::new(FixtureType::DATATYPE, &UNSIGNED_BYTE)
            .with_flags(FixtureFlags::CONSTANT | FixtureFlags::FORBID_SHARING),
    );
    if references > 1 {
        header = header.message(
            FixtureMessage::reference_count(references).with_flags(FixtureFlags::FORBID_SHARING),
        );
    } else {
        header = header.message(FixtureMessage::new(FixtureType::NIL, &[]));
    }
    header.build()
}

pub(super) fn parse_file(bytes: &[u8]) -> (Superblock, ObjectHeader) {
    let sb = superblock::read(bytes).unwrap().superblock;
    let oh = object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        AddressMap::from_effective_base(sb.base_address())
            .to_physical(sb.root_group_address())
            .unwrap()
            .get()
            .to_usize()
            .unwrap(),
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    (sb, oh)
}

pub(super) fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

pub(super) fn extract_attributes(
    header: &ObjectHeader,
    widths: FormatWidths,
) -> Result<Vec<AttributeMessage>, FormatError> {
    let mut attrs = Vec::new();
    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            attrs.push(attribute::decode_attribute(
                body,
                AttributeContext::without_resolver(widths),
            )?);
        }
    }
    Ok(attrs)
}

pub(super) fn root_attribute_body(
    bytes: &[u8],
    superblock: &Superblock,
    root: ObjectHeader,
    storage: AttributeStorage,
    name: &str,
) -> Vec<u8> {
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let info = root
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::ATTRIBUTE_INFO)
        .unwrap();
    let info = AttributeInfoMessage::decode_prefix(&info.data, widths.offsets)
        .unwrap()
        .into_value();
    match storage {
        AttributeStorage::Compact => {
            assert_eq!(info.fractal_heap_address(), None);
            let record = root
                .messages
                .into_iter()
                .filter(|message| message.msg_type == MessageType::ATTRIBUTE)
                .find(|message| {
                    AttributeMessage::parse_name(&message.data).unwrap().value() == name
                })
                .unwrap();
            assert_eq!(record.flags, MessageFlags::NONE);
            record.data
        }
        AttributeStorage::Dense => {
            let source = PhysicalBytes::new(
                bytes,
                AddressMap::from_effective_base(superblock.base_address()),
            )
            .stored()
            .unwrap();
            let mut body = None;
            attribute::visit_dense_attribute_messages_from_source(
                &source,
                AccessMode::ReadOnly,
                &info,
                info.fractal_heap_address().unwrap(),
                widths,
                None,
                |_| true,
                |bytes, _| {
                    if AttributeMessage::parse_name(bytes)?.value() == name {
                        assert!(body.replace(bytes.to_vec()).is_none());
                    }
                    Ok(())
                },
            )
            .unwrap();
            body.unwrap()
        }
    }
}

pub(super) fn read_dataset_f64(bytes: &[u8], path: &str) -> Vec<f64> {
    let sb = superblock::read(bytes).unwrap().superblock;
    let physical = PhysicalBytes::new(bytes, AddressMap::from_effective_base(sb.base_address()));
    let addr = group::v2::resolve_path_any_from_bytes(
        physical,
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let hdr = object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let dt_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATATYPE)
        .unwrap()
        .data;
    let ds_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATASPACE)
        .unwrap()
        .data;
    let dl_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATA_LAYOUT)
        .unwrap()
        .data;
    let dt = read::Datatype::from_record(dt_data)
        .unwrap()
        .into_datatype();
    let ds = Dataspace::from_record(ds_data, sb.length_size()).unwrap();
    let dl = DataLayout::decode_prefix(
        dl_data,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap()
    .into_value()
    .into_layout();
    let spec = RawReadSpec::parse(&dl, &ds, &dt, None, FillPattern::ZERO).unwrap();
    let raw = match data::plan_whole_read(&spec).unwrap() {
        WholeReadPlan::Ready(bytes) => bytes,
        WholeReadPlan::Contiguous { range, .. } => physical
            .stored()
            .unwrap()
            .borrow_range(range)
            .unwrap()
            .to_vec(),
        WholeReadPlan::Chunked => panic!("expected contiguous storage for {path:?}"),
    };
    data::read_as_f64(&raw, &dt).unwrap()
}

/// Returns a string attribute value too long to share a global heap collection with another,
/// so that each takes a collection, and a file space page, of its own.
pub(super) fn unshared_string(name: &str) -> AttrValue {
    AttrValue::VarLenString(format!("{name}-{}", "x".repeat(2_100)))
}

const UNSIGNED_BYTE: [u8; 12] = [0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0];
