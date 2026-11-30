use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{LengthWidth, OffsetWidth, StoredAddress};
use hdf5_pure_format::__private::{DecodePrefix, FormatWidths, SharedLocation, SharedMessageRef};
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::shared_message::Reference;
use test_util::widths::Widths;

#[rstest]
fn a_version_1_reference_consumes_its_reserved_bytes_and_both_addresses(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::SymbolTableEntry {
        type_byte: 0xa5,
        local_heap_address: 0x1111,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(
        consumed,
        8 + usize::from(lengths.get()) + usize::from(offsets.get())
    );
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version: 1,
            ref_type: COMMITTED,
            location: SharedLocation::ObjectHeader(StoredAddress::new(ADDRESS)),
        }
    );
}

#[rstest]
#[case::version_2_type_0(2, 0)]
#[case::version_2_committed(2, COMMITTED)]
#[case::version_3_committed(3, COMMITTED)]
#[case::version_3_type_3(3, 3)]
fn an_address_reference_consumes_its_header_and_address(
    #[case] version: u8,
    #[case] ref_type: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::ObjectHeader {
        version,
        ref_type,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(consumed, 2 + usize::from(offsets.get()));
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version,
            ref_type,
            location: SharedLocation::ObjectHeader(StoredAddress::new(ADDRESS)),
        }
    );
}

#[rstest]
#[case::version_2(2)]
#[case::version_3(3)]
fn a_heap_reference_consumes_its_header_and_heap_id(
    #[case] version: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::Heap {
        version,
        ref_type: HEAP,
        heap_id: HEAP_ID,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(consumed, 10);
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version,
            ref_type: HEAP,
            location: SharedLocation::SohmHeap(HEAP_ID),
        }
    );
}

#[rstest]
#[case::in_the_reserved_bytes(5)]
#[case::in_the_address(13)]
fn a_truncated_version_1_reference_reports_its_whole_extent(#[case] available: usize) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let reference = Reference::SymbolTableEntry {
        type_byte: 0,
        local_heap_address: 0x1111,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    assert_eq!(
        SharedMessageRef::decode_prefix(&reference[..available], widths).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: reference.len(),
            available,
        }
    );
}

fn decode_before_tail(reference: &[u8], widths: FormatWidths) -> (SharedMessageRef, usize) {
    let input = [reference, TAIL.as_slice()].concat();
    SharedMessageRef::decode_prefix(&input, widths)
        .unwrap()
        .into_parts()
}

fn fixture_widths(FormatWidths { offsets, lengths }: FormatWidths) -> Widths {
    Widths::new(usize::from(offsets.get()), usize::from(lengths.get()))
}

const ADDRESS: u64 = 0x1234;
const HEAP_ID: [u8; 8] = [0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44];
const TAIL: [u8; 5] = [0xa5, 0x5a, 0x00, 0x7e, 0xff];
// Section `subsec_fmt4_dataobject_hdr_msg`, version 4.0, assigns type 1 to the shared-message heap
// and type 2 to another object header.
const HEAP: u8 = 1;
const COMMITTED: u8 = 2;
