use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{
    AttrValue, Datatype, FillTime, FormatError, LengthWidth, OffsetWidth, PhysicalAddress,
    StoredAddress,
};
use hdf5_pure_format::__private::{
    Dataspace, DatatypeLocation, FormatWidths, MessageRecordLayout, ObjectHeaderPrefix,
};
use hdf5_pure_io::__private::ByteWriter;
use test_util::dataspace::VersionTwo;
use test_util::object_header::Message as FixtureMessage;
use test_util::object_header::MessageFlags as FixtureFlags;
use test_util::object_header::MessageType as FixtureType;
use test_util::object_header::v2::{Header, HeaderFlags};
use test_util::widths::Widths;

use super::super::*;
use crate::LibVer;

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
        StoredAddress::new(0x4321),
        3,
        &[],
        None,
        FillTime::IfSet,
        None,
        LibVer::V18,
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
    }
    header.build()
}

/// Returns a string attribute value too long to share a global heap collection with another,
/// so that each takes a collection, and a file space page, of its own.
pub(super) fn unshared_string(name: &str) -> AttrValue {
    AttrValue::VarLenString(format!("{name}-{}", "x".repeat(2_100)))
}

const UNSIGNED_BYTE: [u8; 12] = [0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0];
