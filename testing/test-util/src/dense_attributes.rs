//! Independent file images with dense attributes on a dataset or the root group.
//!
//! [`Fixture`] uses eight-byte addresses and lengths and little-endian numeric values.
//! [`one_message`] embeds a caller-supplied body at selected file widths. Both use version 2
//! superblocks and object headers, with a fractal heap and version 2 B-tree name index.

use crate::attribute;
use crate::attribute::Attribute;
use crate::attribute_info::{AttributeInfo, CreationOrderIndex, Width};
use crate::btree::v2 as btree_v2;
use crate::bytes;
use crate::checksum;
use crate::data_layout;
use crate::dataspace;
use crate::dataspace::Flags;
use crate::dataspace::Kind;
use crate::datatype;
use crate::datatype::Class;
use crate::fractal_heap;
use crate::image::Image;
use crate::link_message::CharacterSet;
use crate::link_message::HardLink;
use crate::object_header::Message;
use crate::object_header::MessageType;
use crate::object_header::v2;
use crate::superblock::v2::Superblock;
use crate::widths::Widths;

/// A fixed hierarchy with dense scalar [`f64`] attributes.
#[derive(Clone, Copy, Debug)]
pub enum Fixture {
    /// Fifty attributes on the dataset `data`.
    Dataset,
    /// Twenty attributes on the root group, beside the dataset `values`.
    Root,
}

impl Fixture {
    /// Encodes the hierarchy and its dense attributes as an independent file image.
    pub fn build(self) -> Vec<u8> {
        let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
        let (dataset_attributes, root_attributes) = match self {
            Self::Dataset => (Some(dense_storage(&mut image, self)), None),
            Self::Root => (None, Some(dense_storage(&mut image, self))),
        };
        let (link_name, datatype, raw) = match self {
            Self::Dataset => (
                "data",
                datatype::f64_le(),
                [1.0f64, 2.0, 3.0]
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            Self::Root => {
                let mut datatype =
                    datatype::header(Class::FIXED_POINT, DATATYPE_VERSION, SIGNED_I32, 4);
                datatype.extend_from_slice(&0u16.to_le_bytes());
                datatype.extend_from_slice(&32u16.to_le_bytes());
                (
                    "values",
                    datatype,
                    [10i32, 20, 30]
                        .into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect(),
                )
            }
        };
        let address = image.append(&raw) as u64;
        let dataset = v2::Header::new()
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(1, Flags::NONE, Kind::SIMPLE, &[3], None),
                ),
                Message::new(MessageType::DATATYPE, &datatype),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::contiguous(address, raw.len() as u64),
                ),
            ])
            .messages(dataset_attributes);
        let dataset = image.append(&dataset.build()) as u64;
        let mut link_info = vec![LINK_INFO_VERSION, NO_FLAGS];
        link_info.extend_from_slice(&u64::MAX.to_le_bytes());
        link_info.extend_from_slice(&u64::MAX.to_le_bytes());
        let root = v2::Header::new()
            .messages([
                Message::new(MessageType::LINK_INFO, &link_info),
                Message::new(MessageType::GROUP_INFO, &[GROUP_INFO_VERSION, NO_FLAGS]),
                Message::new(
                    MessageType::LINK,
                    &HardLink::new(link_name, dataset).build(Widths::EIGHT),
                ),
            ])
            .messages(root_attributes);
        let root = image.append(&root.build()) as u64;
        image.place(
            0,
            &Superblock::new(Widths::EIGHT)
                .root_header_address(root)
                .eof_address(image.as_bytes().len() as u64)
                .build(),
        );
        image.build()
    }

    /// Returns the number of attributes on the selected owner.
    pub fn attribute_count(self) -> u16 {
        match self {
            Self::Dataset => 50,
            Self::Root => 20,
        }
    }

    /// Returns the attribute names and scalar values in increasing index order.
    pub fn attributes(self) -> impl Iterator<Item = (String, f64)> {
        (0..self.attribute_count()).map(move |index| match self {
            Self::Dataset => (format!("attr_{index:03}"), f64::from(index) * 1.5),
            Self::Root => (format!("root_attr_{index:02}"), f64::from(index) * 2.0),
        })
    }
}

/// Builds `data = [1.0, 2.0, 3.0]` as [`f64`] values with fifty dense attributes.
///
/// Attributes `attr_000` through `attr_049` store their index multiplied by 1.5
/// as scalar [`f64`] values.
pub fn dense_attrs() -> Vec<u8> {
    Fixture::Dataset.build()
}

/// Builds twenty dense root attributes beside `values = [10, 20, 30]` as [`i32`] values.
///
/// Attributes `root_attr_00` through `root_attr_19` store their index multiplied
/// by 2.0 as scalar [`f64`] values.
pub fn dense_attrs_root() -> Vec<u8> {
    Fixture::Root.build()
}

/// Encodes a root group with one dense attribute body and independently selected file widths.
///
/// Stores `message` unchanged in a managed heap object, allowing malformed attribute bodies.
/// The name index uses `value` as the attribute name.
///
/// # Panics
///
/// Panics if `message` exceeds 64 bytes or a file-width field cannot represent the fixture.
pub fn one_message(message: &[u8], widths: Widths) -> Vec<u8> {
    let mut image = Image::starting_with(&Superblock::new(widths).build());
    let heap = fractal_heap::Header::new(0)
        .heap_id_length(HEAP_ID_LENGTH)
        .managed_object_count(1);
    let heap_at = image.append(&heap.build(widths));
    let prefix = heap.direct_block(heap_at as u64, &[], widths).len();
    let id = heap.managed_id(
        u16::try_from(prefix).unwrap(),
        u8::try_from(message.len()).unwrap(),
    );
    let mut block = heap.direct_block(heap_at as u64, message, widths);
    block.resize(usize::try_from(heap.direct_block_size()).unwrap(), 0);
    let block_at = image.append(&block);
    image.place(
        heap_at,
        &fractal_heap::Header::new(block_at as u64)
            .heap_id_length(HEAP_ID_LENGTH)
            .managed_object_count(1)
            .build(widths),
    );
    let record = btree_v2::attribute_name_record(&id, NO_FLAGS, 0, checksum::lookup3(b"value"));
    let mut leaf = btree_v2::leaf(ATTRIBUTE_NAME_INDEX, core::slice::from_ref(&record));
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf_at = image.append(&leaf);
    let index = image.append(
        &btree_v2::Header::new(
            ATTRIBUTE_NAME_INDEX,
            u16::try_from(record.len()).unwrap(),
            leaf_at as u64,
            1,
        )
        .node_size(BTREE_NODE_SIZE as u32)
        .build(widths),
    );
    let mut link_info = vec![LINK_INFO_VERSION, NO_FLAGS];
    bytes::push_undefined_address(&mut link_info, widths.offset);
    bytes::push_undefined_address(&mut link_info, widths.offset);
    let root = image.append(
        &v2::Header::new()
            .messages([
                Message::new(MessageType::LINK_INFO, &link_info),
                Message::new(MessageType::GROUP_INFO, &[GROUP_INFO_VERSION, NO_FLAGS]),
                Message::new(
                    MessageType::ATTRIBUTE_INFO,
                    &attribute::info(Some(heap_at as u64), Some(index as u64), widths),
                ),
            ])
            .build(),
    );
    image.place(
        0,
        &Superblock::new(widths)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

#[derive(Clone, Copy, Debug)]
pub struct RawDenseAttributeEntry<'a> {
    pub name: &'a str,
    pub body: &'a [u8],
    pub creation_order: u32,
}

#[expect(
    clippy::missing_panics_doc,
    reason = "workspace-private test helper has no doc comment"
)]
pub fn raw_entries(
    target: Fixture,
    header_flags: v2::HeaderFlags,
    max_creation_index: Option<u16>,
    entries: &[RawDenseAttributeEntry<'_>],
) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let heap_at = image.as_bytes().len();
    let placeholder = fractal_heap::Header::new(0)
        .heap_id_length(HEAP_ID_LENGTH)
        .max_managed_object_size(MAX_MANAGED_SIZE)
        .starting_block_size(DIRECT_BLOCK_SIZE as u64)
        .max_direct_block_size(MAX_DIRECT_BLOCK_SIZE)
        .max_heap_size(HEAP_OFFSET_BITS);
    image.append(&vec![0u8; placeholder.build(Widths::EIGHT).len()]);
    let prefix = placeholder.direct_block_prefix_len(Widths::EIGHT);
    let mut objects = Vec::new();
    let mut records = Vec::with_capacity(entries.len());
    for entry in entries {
        let id = placeholder.encode_managed_id(
            u64::try_from(prefix + objects.len()).unwrap(),
            u64::try_from(entry.body.len()).unwrap(),
        );
        records.push(btree_v2::attribute_name_record(
            &id,
            NO_FLAGS,
            entry.creation_order,
            checksum::lookup3(entry.name.as_bytes()),
        ));
        objects.extend_from_slice(entry.body);
    }
    records.sort_by_key(|record| bytes::u32_at(record, HASH_AT));
    let mut block = placeholder.direct_block(heap_at as u64, &objects, Widths::EIGHT);
    assert!(block.len() <= DIRECT_BLOCK_SIZE);
    block.resize(DIRECT_BLOCK_SIZE, 0);
    let block_at = u64::try_from(image.append(&block)).unwrap();
    let heap = fractal_heap::Header::new(block_at)
        .heap_id_length(HEAP_ID_LENGTH)
        .max_managed_object_size(MAX_MANAGED_SIZE)
        .managed_object_count(u64::try_from(entries.len()).unwrap())
        .starting_block_size(DIRECT_BLOCK_SIZE as u64)
        .max_direct_block_size(MAX_DIRECT_BLOCK_SIZE)
        .max_heap_size(HEAP_OFFSET_BITS);
    image.place(heap_at, &heap.build(Widths::EIGHT));

    let mut leaf = btree_v2::leaf(ATTRIBUTE_NAME_INDEX, &records);
    assert!(leaf.len() <= BTREE_NODE_SIZE);
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf_at = u64::try_from(image.append(&leaf)).unwrap();
    let index_at = u64::try_from(
        image.append(
            &btree_v2::Header::new(
                ATTRIBUTE_NAME_INDEX,
                ATTRIBUTE_RECORD_SIZE,
                leaf_at,
                u16::try_from(entries.len()).unwrap(),
            )
            .node_size(BTREE_NODE_SIZE as u32)
            .build(Widths::EIGHT),
        ),
    )
    .unwrap();
    let info_msg = Message::new(
        MessageType::ATTRIBUTE_INFO,
        &AttributeInfo::new(
            Width::Eight,
            max_creation_index,
            Some(heap_at as u64),
            Some(index_at),
            CreationOrderIndex::Absent,
        )
        .build(),
    );

    let (dataset_flags, root_flags, dataset_attr, root_attr) = match target {
        Fixture::Dataset => (
            header_flags | v2::HeaderFlags::CHUNK_SIZE_WIDTH,
            v2::HeaderFlags::CHUNK_SIZE_WIDTH,
            Some(info_msg),
            None,
        ),
        Fixture::Root => (
            v2::HeaderFlags::CHUNK_SIZE_WIDTH,
            header_flags | v2::HeaderFlags::CHUNK_SIZE_WIDTH,
            None,
            Some(info_msg),
        ),
    };
    let dataset_at = u64::try_from(
        image.append(
            &v2::Header::new()
                .flags(dataset_flags)
                .messages([
                    Message::new(MessageType::DATASPACE, &dataspace::scalar()),
                    Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                    Message::new(
                        MessageType::DATA_LAYOUT,
                        &data_layout::compact(&1.0f64.to_le_bytes()),
                    ),
                ])
                .messages(dataset_attr)
                .build(),
        ),
    )
    .unwrap();
    let mut link_info = vec![LINK_INFO_VERSION, NO_FLAGS];
    link_info.extend_from_slice(&u64::MAX.to_le_bytes());
    link_info.extend_from_slice(&u64::MAX.to_le_bytes());
    let root_at = u64::try_from(
        image.append(
            &v2::Header::new()
                .flags(root_flags)
                .messages([
                    Message::new(MessageType::LINK_INFO, &link_info),
                    Message::new(
                        MessageType::LINK,
                        &HardLink::new("data", dataset_at).build(Widths::EIGHT),
                    ),
                ])
                .messages(root_attr)
                .build(),
        ),
    )
    .unwrap();
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .root_header_address(root_at)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

/// A selected corruption of the dataset fixture's dense-attribute leaf.
#[derive(Clone, Copy, Debug)]
pub enum NodeCorruption {
    /// A one-bit change to the stored checksum.
    Checksum,
    /// Client type 11 (filtered chunks), with the selected [`ChecksumUpdate`].
    ClientType(ChecksumUpdate),
    /// The internal-node signature in place of the leaf signature.
    Signature,
    /// Encoded version 1.
    Version,
}

impl NodeCorruption {
    /// Returns [`dense_attrs`] with the selected leaf corruption.
    ///
    /// Recomputes the checksum for [`Self::Signature`] and [`Self::Version`]. For
    /// [`Self::ClientType`], applies its [`ChecksumUpdate`].
    pub fn build(self) -> Vec<u8> {
        let mut image = dense_attrs();
        let leaf = bytes::sole_signature(&image, btree_v2::LEAF_SIGNATURE);
        let encoded_len = btree_v2::NODE_PREFIX
            + usize::from(Fixture::Dataset.attribute_count()) * usize::from(ATTRIBUTE_RECORD_SIZE)
            + size_of::<u32>();
        let update = match self {
            Self::Checksum => {
                image[leaf + encoded_len - size_of::<u32>()] ^= 1;
                ChecksumUpdate::Keep
            }
            Self::ClientType(update) => {
                image[leaf + btree_v2::LEAF_SIGNATURE.len() + 1] = FILTERED_CHUNK_INDEX;
                update
            }
            Self::Signature => {
                image[leaf..leaf + btree_v2::LEAF_SIGNATURE.len()]
                    .copy_from_slice(btree_v2::INTERNAL_SIGNATURE);
                ChecksumUpdate::Recompute
            }
            Self::Version => {
                image[leaf + btree_v2::LEAF_SIGNATURE.len()] = 1;
                ChecksumUpdate::Recompute
            }
        };
        if update == ChecksumUpdate::Recompute {
            checksum::restamp(&mut image, leaf, encoded_len);
        }
        image
    }
}

/// The checksum choice for a deliberately malformed node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChecksumUpdate {
    /// Retains the original checksum.
    Keep,
    /// Recomputes the checksum over the active node encoding.
    Recompute,
}

fn dense_storage(image: &mut Image, fixture: Fixture) -> Message {
    let datatype = datatype::f64_le();
    let dataspace = dataspace::scalar();
    let mut objects = Vec::new();
    let mut records: Vec<_> = fixture
        .attributes()
        .enumerate()
        .map(|(index, (name, value))| {
            let attribute = Attribute::new(&name, &datatype, &dataspace, &value.to_le_bytes())
                .character_set(CharacterSet::ASCII.0)
                .build();
            let mut record = vec![MANAGED_ID];
            record.extend_from_slice(
                &((DIRECT_BLOCK_PREFIX + objects.len()) as u64).to_le_bytes()[..HEAP_OFFSET_WIDTH],
            );
            // Each scalar attribute has fewer than 64 bytes.
            record.extend_from_slice(&u16::try_from(attribute.len()).unwrap().to_le_bytes());
            record.push(NO_FLAGS);
            // The fixture has at most fifty attributes.
            record.extend_from_slice(&u32::try_from(index).unwrap().to_le_bytes());
            record.extend_from_slice(&checksum::lookup3(name.as_bytes()).to_le_bytes());
            objects.extend_from_slice(&attribute);
            record
        })
        .collect();
    records.sort_by_key(|record| bytes::u32_at(record, HASH_AT));
    let heap_at = image.append(&heap_header(0, objects.len(), fixture.attribute_count()));
    let mut block = fractal_heap::DIRECT_BLOCK_SIGNATURE.to_vec();
    block.push(HEAP_VERSION);
    block.extend_from_slice(&(heap_at as u64).to_le_bytes());
    block.extend_from_slice(&[0; HEAP_OFFSET_WIDTH]);
    block.extend_from_slice(&objects);
    assert!(block.len() <= DIRECT_BLOCK_SIZE);
    block.resize(DIRECT_BLOCK_SIZE, 0);
    let block = image.append(&block) as u64;
    image.place(
        heap_at,
        &heap_header(block, objects.len(), fixture.attribute_count()),
    );
    let mut leaf = btree_v2::leaf(ATTRIBUTE_NAME_INDEX, &records);
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf = image.append(&leaf) as u64;
    let index = image.append(
        &btree_v2::Header::new(
            ATTRIBUTE_NAME_INDEX,
            ATTRIBUTE_RECORD_SIZE,
            leaf,
            fixture.attribute_count(),
        )
        .node_size(BTREE_NODE_SIZE as u32)
        .build(Widths::EIGHT),
    ) as u64;
    Message::new(
        MessageType::ATTRIBUTE_INFO,
        &attribute::info(Some(heap_at as u64), Some(index), Widths::EIGHT),
    )
}

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines the header's
// field order and accounting for a single unfiltered managed direct block.
fn heap_header(block: u64, used: usize, count: u16) -> Vec<u8> {
    let mut header = fractal_heap::SIGNATURE.to_vec();
    header.push(HEAP_VERSION);
    header.extend_from_slice(&HEAP_ID_LENGTH.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.push(NO_FLAGS);
    header.extend_from_slice(&MAX_MANAGED_SIZE.to_le_bytes());
    for field in [
        0,
        u64::MAX,
        (DIRECT_BLOCK_SIZE - DIRECT_BLOCK_PREFIX - used) as u64,
        u64::MAX,
        DIRECT_BLOCK_SIZE as u64,
        DIRECT_BLOCK_SIZE as u64,
        DIRECT_BLOCK_SIZE as u64,
        u64::from(count),
        0,
        0,
        0,
        0,
    ] {
        header.extend_from_slice(&field.to_le_bytes());
    }
    header.extend_from_slice(&4u16.to_le_bytes());
    header.extend_from_slice(&(DIRECT_BLOCK_SIZE as u64).to_le_bytes());
    header.extend_from_slice(&MAX_DIRECT_BLOCK_SIZE.to_le_bytes());
    header.extend_from_slice(&HEAP_OFFSET_BITS.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&block.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    checksum::append(&mut header);
    header
}

// Section `subsec_fmt4_boot_super`, version 4.0, defines the length of a
// version 2 superblock with eight-byte addresses and lengths.
const SUPERBLOCK_SIZE: usize = 48;

// Section `subsubsec_fmt4_dataobject_hdr_msg_dtmessage`, version 4.0.
const DATATYPE_VERSION: u8 = 1;
const SIGNED_I32: [u8; 3] = [0x08, 0, 0];

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines the version,
// flags and managed ID encoding. These heap offsets occupy five bytes.
const HEAP_VERSION: u8 = 0;
const NO_FLAGS: u8 = 0;
const MANAGED_ID: u8 = 0;
const HEAP_ID_LENGTH: u16 = 8;
const HEAP_OFFSET_BITS: u16 = 40;
const HEAP_OFFSET_WIDTH: usize = 5;
const DIRECT_BLOCK_PREFIX: usize = 4 + 1 + 8 + HEAP_OFFSET_WIDTH;
const DIRECT_BLOCK_SIZE: usize = 4096;
const MAX_MANAGED_SIZE: u32 = 512;
const MAX_DIRECT_BLOCK_SIZE: u64 = 65_536;

// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, defines type 8 records:
// heap ID, flags, creation order, and name hash.
const ATTRIBUTE_NAME_INDEX: u8 = 8;
const ATTRIBUTE_RECORD_SIZE: u16 = 17;
const HASH_AT: usize = 8 + 1 + 4;
const BTREE_NODE_SIZE: usize = 1024;

// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, defines type 11 for filtered chunk indexes.
const FILTERED_CHUNK_INDEX: u8 = 11;

// Section `subsubsec_fmt4_dataobject_hdr_msg_linkinfo`, version 4.0.
const LINK_INFO_VERSION: u8 = 0;

// Section `subsubsec_fmt4_dataobject_hdr_msg_groupinfo`, version 4.0.
const GROUP_INFO_VERSION: u8 = 0;
