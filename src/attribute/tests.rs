#[cfg(feature = "std")]
use core::cell::RefCell;

#[cfg(feature = "std")]
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_data::__private as data_read;
use hdf5_pure_format::__private::AttributeContext;
#[cfg(feature = "std")]
use hdf5_pure_format::__private::AttributeRecord;
#[cfg(feature = "std")]
use hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_NAME;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderVersion;
#[cfg(feature = "std")]
use rstest::rstest;
#[cfg(feature = "std")]
use test_util::btree::v2 as btree_v2;
#[cfg(feature = "std")]
use test_util::bytes as test_bytes;
#[cfg(feature = "std")]
use test_util::checksum as test_checksum;
use test_util::dataspace;
use test_util::datatype;
#[cfg(feature = "std")]
use test_util::fractal_heap as heap_fixture;
#[cfg(feature = "std")]
use test_util::widths::Widths;

use super::*;
use crate::access_mode::AccessMode;
use crate::address::AddressMap;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
#[cfg(feature = "std")]
use crate::address::DecodedRelativeAddress;
use crate::address::ImageFormat;
use crate::address::RelativeAddress;
use crate::address::RelativeAddressExt;
#[cfg(feature = "std")]
use crate::attribute_info::AttributeCreationOrderIndex;
use crate::attribute_info::AttributeInfoMessage;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::fractal_heap::FractalHeapHeader;
use crate::fractal_heap::test_source::ObservedSource;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::ObjectHeader;
#[cfg(feature = "std")]
use crate::sohm::SohmTable;
use crate::source;
#[cfg(feature = "std")]
use crate::source::BytesSource;
#[cfg(feature = "std")]
use crate::source::MetadataCacheConfig;
#[cfg(feature = "std")]
use crate::source::MetadataCachingSource;
#[cfg(feature = "std")]
use crate::source::Source;
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

// "Fractal Heap" of the format specification, version 4.0, defines tiny heap ID type 2
// in bits 4 and 5. Zero length bits encode a one-byte object.
#[cfg(feature = "std")]
const TINY_ID_TAG: u8 = 0x20;

#[cfg(feature = "std")]
const WIDTHS: Widths = Widths::EIGHT;
#[cfg(feature = "std")]
const NAME_RECORD_SIZE: u16 = AttributeRecord::name_record_size(8);

/// Extracts all compact attribute messages from `header`.
///
/// Only used by tests. The reader uses [`extract_attributes_full_from_bytes`], which also
/// reads dense storage. Gated so it is not shipped as dead code.
///
/// # Errors
///
/// Returns the errors of [`decode_attribute`].
pub(crate) fn extract_attributes(
    header: &ObjectHeader,
    widths: FormatWidths,
) -> Result<Vec<AttributeMessage>, FormatError> {
    let mut attrs = Vec::new();
    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            attrs.push(decode_attribute(
                body,
                AttributeContext::without_resolver(widths),
            )?);
        }
    }
    Ok(attrs)
}

#[cfg(feature = "std")]
fn shared_dense_record_fixture() -> (Vec<u8>, AttributeInfoMessage, FormatWidths) {
    let mut header = heap_fixture::Header::new(0xFFFF).build(WIDTHS);
    test_bytes::set_u16_at(&mut header, 5, 8);
    let len = header.len();
    test_checksum::restamp(&mut header, 0, len);
    let mut image = vec![0; 0x500];
    image[..header.len()].copy_from_slice(&header);
    let info = place_one_name_record(
        &mut image,
        &[TINY_ID_TAG, b'a', 0, 0, 0, 0, 0, 0],
        MessageFlags::SHARED,
        Some(42),
    );
    (image, info, FormatWidths::from_sizes(8, 8).unwrap())
}

#[cfg(feature = "std")]
fn place_one_name_record(
    image: &mut [u8],
    heap_id: &[u8],
    flags: MessageFlags,
    creation_index: Option<u16>,
) -> AttributeInfoMessage {
    let record = btree_v2::attribute_name_record(
        heap_id,
        flags.get(),
        creation_index.map_or(0, u32::from),
        9,
    );
    let index =
        btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, NAME_RECORD_SIZE, 0x300, 1).build(WIDTHS);
    let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);
    image[0x200..0x200 + index.len()].copy_from_slice(&index);
    image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
    AttributeInfoMessage::new(
        OffsetWidth::Eight,
        creation_index,
        DecodedRelativeAddress::Defined(RelativeAddress::new(0)),
        DecodedRelativeAddress::Defined(RelativeAddress::new(0x200)),
        AttributeCreationOrderIndex::Absent,
    )
    .unwrap()
}

#[cfg(feature = "std")]
fn attribute_shared_table(heap_address: Option<RelativeAddress>) -> SohmTable {
    SohmTable {
        indexes: vec![crate::sohm::SohmIndexHeader {
            message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
            min_message_size: 1,
            list_max: 50,
            btree_min: 40,
            message_count: 1,
            kind: hdf5_pure_format::__private::SohmIndexKind::List,
            index_address: None,
            heap_address,
        }],
    }
}

#[cfg(feature = "std")]
#[rstest]
#[case::borrowed(false)]
#[case::owned(true)]
fn dense_visits_preserve_metadata_owners_ranges_and_cache_admission(
    #[case] owned: bool,
    #[values(0, 512)] base: usize,
) {
    let (image, info, widths) = shared_dense_record_fixture();
    let mut physical = vec![0; base];
    physical.extend_from_slice(&image);
    let borrowed = BytesSource::new(&physical);
    let mut allocating = CountingSource::new(physical.clone());
    allocating.origin = 37;
    let source: &dyn Source = if owned { &allocating } else { &borrowed };
    let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(4096));
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
    let stored = source::stored_view(&cached, addresses);
    let table = attribute_shared_table(Some(RelativeAddress::new(0)));
    let mut observed = Vec::new();
    let mut visit = || {
        visit_dense_attribute_messages_from_source(
            &stored,
            AccessMode::ReadOnly,
            &info,
            RelativeAddress::new(0),
            widths,
            Some(&table),
            |_| true,
            |data, order| {
                observed.push((data.to_vec(), order));
                Ok(())
            },
        )
    };
    visit().unwrap();
    visit().unwrap();
    assert_eq!(
        observed,
        [(b"a".to_vec(), Some(42)), (b"a".to_vec(), Some(42))]
    );
    let stats = cached.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries()),
        if owned { (8, 4, 4) } else { (0, 12, 0) }
    );
    let len = btree_v2::NODE_PREFIX + usize::from(NAME_RECORD_SIZE) + test_checksum::CHECKSUM;
    let metadata = stored
        .read_metadata(RelativeAddress::new(0x300), len)
        .unwrap();
    assert_eq!(metadata.as_ref(), &image[0x300..0x300 + len]);
    assert_eq!(
        metadata.offset(),
        (base + 0x300) as u64 + if owned { 37 } else { 0 }
    );
    assert_eq!(metadata.shared().is_some(), owned);
    if !owned {
        assert_eq!(metadata.as_ptr(), physical[base + 0x300..].as_ptr());
    }
    let retained = metadata.shared();
    drop(metadata);
    drop(cached);
    if let Some(retained) = retained {
        assert_eq!(retained.as_ref(), &image[0x300..0x300 + len]);
        assert_eq!(retained.offset(), (base + 0x300 + 37) as u64);
    }
}

/// A [`Source`] that records where each read started, so tests can check
/// how often a walk read a particular structure.
#[cfg(feature = "std")]
struct CountingSource {
    inner: BytesSource<Vec<u8>>,
    reads: RefCell<Vec<u64>>,
    origin: u64,
}

#[cfg(feature = "std")]
impl CountingSource {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            inner: BytesSource::new(bytes),
            reads: RefCell::new(Vec::new()),
            origin: 0,
        }
    }
}

#[cfg(feature = "std")]
impl Source for CountingSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.reads.borrow_mut().push(offset);
        self.inner.read_at(offset, buf)
    }
}

/// A file whose root stores `count` attributes, each too large for a
/// managed heap object, so every one of them resolves through the heap's
/// huge-object B-tree.
fn file_with_huge_attributes(count: usize) -> Vec<u8> {
    let mut builder = crate::FileBuilder::new();
    for i in 0..count {
        builder.set_attr(
            &format!("a{i}"),
            crate::AttrValue::StringArray(vec![format!("{i:0700}"); 100]),
        );
    }
    builder.create_dataset("x").with_f64_data(&[1.0]);
    builder.finish().unwrap()
}

/// A file whose root stores `count` attributes small enough to be managed
/// heap objects, without any huge objects.
fn file_with_managed_attributes(count: usize) -> Vec<u8> {
    let mut builder = crate::FileBuilder::new();
    for i in 0..count {
        builder.set_attr(&format!("a{i}"), crate::AttrValue::I64(i as i64));
    }
    builder.create_dataset("x").with_f64_data(&[1.0]);
    builder.finish().unwrap()
}

/// The root group's object header, its dense-attribute heap address, and the
/// file's format widths.
fn dense_attribute_root(bytes: &[u8]) -> (ObjectHeader, RelativeAddress, FormatWidths) {
    let crate::superblock::LocatedSuperblock {
        superblock, widths, ..
    } = crate::superblock::read(bytes).unwrap();
    let root = crate::object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        AddressMap::from_effective_base(superblock.base_address)
            .to_physical(superblock.root_group_address)
            .unwrap()
            .get()
            .to_usize()
            .unwrap(),
        widths,
    )
    .unwrap();
    let info = root
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::ATTRIBUTE_INFO)
        .map(|(_, body)| {
            body.decode::<AttributeInfoMessage>(widths.offsets)
                .unwrap()
                .into_value()
        })
        .expect("this many attributes are stored densely");
    let fh_addr = info
        .fractal_heap_address()
        .expect("dense storage names its heap");
    (root, fh_addr, widths)
}

#[test]
fn a_dense_attribute_walk_requests_its_huge_index_once() {
    const COUNT: usize = 6;
    let bytes = file_with_huge_attributes(COUNT);
    let (root, fh_addr, widths) = dense_attribute_root(&bytes);
    let heap =
        FractalHeapHeader::parse_at(&bytes, fh_addr.get().to_usize().unwrap(), widths).unwrap();
    assert_eq!(heap.huge_objects_count, COUNT as u64);
    let source = ObservedSource::new(&bytes);
    let streamed = extract_stored_attributes(
        source::physical_view(
            &source,
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        AccessMode::ReadOnly,
        &root,
        None,
    )
    .unwrap();
    let walk_resident = || {
        extract_attributes_full_from_bytes(
            source::zero_base_bytes(&bytes),
            AccessMode::ReadOnly,
            &root,
            widths,
            None,
        )
        .unwrap()
    };
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let buffered = {
        let (attrs, work) =
            test_util::allocation::measure("resident_dense_attributes", walk_resident);
        // Count allocations across the complete walk. Rebuilding the
        // tracker for each attribute can leave peak memory nearly unchanged.
        assert!((COUNT as u64..=72).contains(&work.blocks), "{work}");
        attrs
    };
    #[cfg(not(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let buffered = walk_resident();
    let streamed = streamed
        .into_iter()
        .map(|attr| attr.message)
        .collect::<Vec<_>>();
    assert_eq!(streamed.len(), COUNT);
    assert_eq!(streamed, buffered);
    assert_eq!(source.reads_at(heap.btree_huge_objects_address.get()), 1);
}

#[test]
fn a_managed_dense_walk_ignores_an_unreadable_huge_tracker() {
    // Enough attributes to force dense storage, none of them large enough to
    // exceed the heap's managed-object limit.
    const COUNT: usize = 40;
    let mut bytes = file_with_managed_attributes(COUNT);
    let (root, fh_addr, widths) = dense_attribute_root(&bytes);
    let at = fh_addr.get().to_usize().unwrap();
    let mut heap = FractalHeapHeader::parse_at(&bytes, at, widths).unwrap();
    assert_eq!(heap.huge_objects_count, 0);
    let tracker = bytes.len() as u64;
    bytes.extend_from_slice(&[0; 64]);
    heap.btree_huge_objects_address = RelativeAddress::new(tracker);
    let header = heap.serialize(widths.offsets, widths.lengths).unwrap();
    bytes[at..at + header.len()].copy_from_slice(&header);

    let buffered = extract_attributes_full_from_bytes(
        source::zero_base_bytes(&bytes),
        AccessMode::ReadOnly,
        &root,
        widths,
        None,
    )
    .unwrap();
    let source = ObservedSource::new(&bytes);
    let streamed = extract_stored_attributes(
        source::physical_view(
            &source,
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        ),
        AccessMode::ReadOnly,
        &root,
        None,
    )
    .unwrap();

    let streamed = streamed
        .into_iter()
        .map(|attr| attr.message)
        .collect::<Vec<_>>();
    assert_eq!(streamed.len(), COUNT);
    assert_eq!(streamed, buffered);
    for value in 0..COUNT as i64 {
        let name = format!("a{value}");
        let attribute = streamed.iter().find(|attr| attr.name == name).unwrap();
        assert_eq!(attribute.raw_data, value.to_le_bytes());
    }
    assert_eq!(source.reads_at(tracker), 0);
}

#[test]
fn extract_attributes_from_header() {
    let mut msgs = Vec::new();
    for i in 0..3 {
        let name = format!("attr{}\0", i);
        let dt_bytes = datatype::f64_le();
        let ds_bytes = dataspace::scalar();

        let mut attr_data = Vec::new();
        attr_data.push(2); // version
        attr_data.push(0);
        attr_data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        attr_data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        attr_data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        attr_data.extend_from_slice(name.as_bytes());
        attr_data.extend_from_slice(&dt_bytes);
        attr_data.extend_from_slice(&ds_bytes);
        attr_data.extend_from_slice(&((i as f64) * 1.0).to_le_bytes());

        msgs.push(crate::object_header::HeaderMessage {
            msg_type: MessageType::ATTRIBUTE,
            size: attr_data.len(),
            flags: MessageFlags::NONE,
            creation_order: None,
            data: attr_data,
        });
    }

    let header = ObjectHeader {
        version: ObjectHeaderVersion::Two,
        prefix: Some(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS),
        messages: msgs,
        reference_count: None,
        flags: 0,
        access_time: None,
        modification_time: None,
        change_time: None,
        birth_time: None,
    };

    let attrs = extract_attributes(&header, TEST_WIDTHS).unwrap();
    assert_eq!(attrs.len(), 3);
    assert_eq!(attrs[0].name, "attr0");
    assert_eq!(attrs[1].name, "attr1");
    assert_eq!(attrs[2].name, "attr2");
}

#[test]
fn read_as_f64_scalar() {
    let name = b"v\0";
    let dt_bytes = datatype::f64_le();
    let ds_bytes = dataspace::scalar();

    let mut data = Vec::new();
    data.push(2);
    data.push(0);
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(&3.14f64.to_le_bytes());

    let attr = parse(&data).unwrap();
    let vals = data_read::read_as_f64(&attr.raw_data, &attr.datatype).unwrap();
    assert_eq!(vals, vec![3.14]);
}

#[test]
fn read_as_string_fixed() {
    let name = b"s\0";
    let dt_bytes = datatype::fixed_string(5);
    let ds_bytes = dataspace::scalar();

    let mut data = Vec::new();
    data.push(2);
    data.push(0);
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(b"world");

    let attr = parse(&data).unwrap();
    let strs = data_read::read_as_strings(&attr.raw_data, &attr.datatype).unwrap();
    assert_eq!(strs, vec!["world"]);
}

#[test]
fn read_as_strings_array() {
    let name = b"arr\0";
    let dt_bytes = datatype::fixed_string(4);
    let ds_bytes = dataspace::v1(1, dataspace::Flags::NONE, &[2], None);

    let mut data = Vec::new();
    data.push(2);
    data.push(0);
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
    data.extend_from_slice(name);
    data.extend_from_slice(&dt_bytes);
    data.extend_from_slice(&ds_bytes);
    data.extend_from_slice(b"abcdEFGH");

    let attr = parse(&data).unwrap();
    let strs = data_read::read_as_strings(&attr.raw_data, &attr.datatype).unwrap();
    assert_eq!(strs, vec!["abcd", "EFGH"]);
}

fn parse(data: &[u8]) -> Result<AttributeMessage, FormatError> {
    decode_attribute(
        BorrowedBody::exact_object(data),
        AttributeContext::without_resolver(TEST_WIDTHS),
    )
}

const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
