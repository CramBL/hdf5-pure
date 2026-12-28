use test_util::btree::v2 as btree_v2;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame};
use test_util::widths::Widths;

use super::*;
use crate::address::RelativeAddress;
use crate::error::FormatError;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

#[test]
fn header_size_follows_file_widths() {
    assert_eq!(
        btree_v2_header_size(OffsetWidth::Four, LengthWidth::Four),
        30
    );
    assert_eq!(
        btree_v2_header_size(OffsetWidth::Four, LengthWidth::Eight),
        34
    );
    assert_eq!(
        btree_v2_header_size(OffsetWidth::Eight, LengthWidth::Eight),
        38
    );
}

#[test]
fn a_header_parses_to_its_fields() {
    let data = btree_v2::Header::new(5, 11, 0x1000, 3).build(Widths::EIGHT);
    let hdr = BTreeV2Header::decode_frame(&data, EIGHT_BYTE_WIDTHS).unwrap();
    assert_eq!(hdr.tree_type, 5);
    assert_eq!(hdr.node_size, 512);
    assert_eq!(hdr.record_size, 11);
    assert_eq!(hdr.depth, 0);
    assert_eq!(hdr.root_node_address, RelativeAddress::new(0x1000));
    assert_eq!(hdr.num_records_in_root, 3);
    assert_eq!(hdr.total_records, 3);
}

#[test]
fn a_header_without_bthd_is_an_invalid_signature() {
    let data = btree_v2::Header::new(5, 11, 0, 0).build(Widths::EIGHT);
    let frame = ChecksummedFrame::new(&data);
    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"X", update, |mutated| {
            let err = BTreeV2Header::decode_frame(mutated, EIGHT_BYTE_WIDTHS).unwrap_err();
            assert_eq!(err, FormatError::InvalidBTreeV2Signature);
        });
    }
}

#[test]
fn a_header_of_version_1_is_an_invalid_version() {
    let data = btree_v2::Header::new(5, 11, 0, 0).build(Widths::EIGHT);
    let frame = ChecksummedFrame::new(&data);
    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_versions(4, [1], update, |version, mutated| {
            let err = BTreeV2Header::decode_frame(mutated, EIGHT_BYTE_WIDTHS).unwrap_err();
            assert_eq!(err, FormatError::InvalidBTreeV2Version(version));
        });
    }
}

const EIGHT_BYTE_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
