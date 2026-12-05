use super::ExtensibleArrayHeader;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

#[test]
fn header_serialized_size() {
    // 12 fixed + 6*8 stats + 8 address + 4 checksum = 72
    assert_eq!(
        ExtensibleArrayHeader::serialized_size(FormatWidths::EIGHT),
        72
    );
    // 12 fixed + 6*4 stats + 4 address + 4 checksum = 44
    assert_eq!(
        ExtensibleArrayHeader::serialized_size(FormatWidths {
            offsets: OffsetWidth::Four,
            lengths: LengthWidth::Four,
        }),
        44
    );
}
