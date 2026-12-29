#![cfg(test)]

use hdf5_pure_format::__private::{AttributeContext, DecodePrefix as _, ObjectHeaderVersion, read};
use rstest::rstest;
use test_util::object_header::v1;
use test_util_hdf5::native::attribute_versions::{self, NativeAttribute, Storage};

use crate::access_mode::AccessMode;
use crate::address::{AddressMap, ImageFormat};
use crate::convert::Narrow as _;
use crate::extension::OpeningMetadata;
use crate::message_type::MessageType;
use crate::shared_message::SourceResolver;
use crate::source::BytesSource;
use crate::source::OpenedSource;
use crate::source::OriginalSource as _;
use crate::superblock;

// Each case lists the first two bytes of every attribute message libhdf5 writes: the version, and
// the flags byte, which version 1 reserves as zero.
#[rstest]
#[case::earliest(
    Storage::Earliest,
    ObjectHeaderVersion::One,
    v1::MESSAGE_ALIGNMENT,
    [("inline", [1, 0]), ("empty", [1, 0]), ("committed", [2, 1]), ("é", [3, 0])]
)]
#[case::shared_messages(
    Storage::SharedMessages,
    ObjectHeaderVersion::One,
    v1::MESSAGE_ALIGNMENT,
    [("inline", [2, 3]), ("empty", [2, 3]), ("committed", [2, 3]), ("é", [3, 3])]
)]
#[case::v18(
    Storage::V18,
    ObjectHeaderVersion::Two,
    1,
    [("inline", [3, 0]), ("empty", [3, 0]), ("committed", [3, 1]), ("é", [3, 0])]
)]
fn native_attributes_end_at_their_values(
    #[case] storage: Storage,
    #[case] header_version: ObjectHeaderVersion,
    #[case] record_alignment: usize,
    #[case] prefixes: [(&str, [u8; 2]); 4],
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("attribute-versions.h5");
    let native = attribute_versions::write(&path, storage);
    let image = std::fs::read(&path).unwrap();
    let bytes = BytesSource::new(image.as_slice());
    let located = superblock::read(image.as_slice()).unwrap();
    let widths = located.widths;
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let source = OpenedSource::from_source(&bytes, ImageFormat::new(widths, addresses));
    let root = addresses
        .to_physical(located.superblock.root_group_address())
        .unwrap()
        .get();
    let header = crate::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        root.to_usize().unwrap(),
        widths,
    )
    .unwrap();
    assert_eq!(header.version, header_version);
    let table = OpeningMetadata::read(
        source.physical_view(),
        AccessMode::ReadOnly,
        &located.superblock,
    )
    .unwrap()
    .into_table();
    let resolver = SourceResolver::new(
        source.physical_view(),
        AccessMode::ReadOnly,
        table.as_deref(),
    );

    let mut observed = Vec::new();
    for message in header
        .messages
        .iter()
        .filter(|message| message.msg_type == MessageType::ATTRIBUTE)
    {
        assert!(!message.flags.is_shared());
        let (decoded, consumed) =
            read::Attribute::decode_prefix(&message.data, AttributeContext::new(widths, &resolver))
                .unwrap()
                .into_parts();
        let (attribute, fields) = decoded.into_parts();
        assert_eq!(
            message.data.len(),
            consumed.next_multiple_of(record_alignment)
        );
        assert_eq!(fields.values().end, consumed);
        let NativeAttribute {
            name,
            values,
            storage_size,
        } = native
            .iter()
            .find(|native| native.name == attribute.name)
            .unwrap();
        assert_eq!(fields.values().len().to_u64(), *storage_size, "{name:?}");
        assert_eq!(attribute.raw_data, *values, "{name:?}");
        observed.push((*name, [message.data[0], message.data[1]]));
    }
    observed.sort_unstable();
    let mut expected = prefixes.to_vec();
    expected.sort_unstable();
    assert_eq!(observed, expected);
}
