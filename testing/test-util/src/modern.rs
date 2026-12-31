//! Independent file images with compact or dense link-message groups.
//!
//! Each image has a version 3 superblock, version 2 object headers, eight-byte
//! addresses and lengths, and little-endian contiguous numeric datasets.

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
use crate::link_message::SymbolicLink;
use crate::object_header::Message;
use crate::object_header::MessageType;
use crate::object_header::v2;
use crate::superblock::v2::Superblock;
use crate::widths::Widths;

/// A fixed hierarchy with compact or dense link storage.
#[derive(Clone, Copy, Debug)]
pub enum Fixture {
    /// The compact group `sensors` with temperature and humidity datasets.
    Groups,
    /// A dense root group with twenty datasets.
    ManyLinks,
}

impl Fixture {
    /// Encodes the hierarchy as an independent file image.
    pub fn build(self) -> Vec<u8> {
        match self {
            Self::Groups => v2_groups(),
            Self::ManyLinks => v2_many_links(),
        }
    }
}

/// Builds compact groups containing `sensors/temperature` and `sensors/humidity`.
///
/// The temperature dataset stores `[22.5, 23.1, 21.8]` as [`f64`] values, and
/// the humidity dataset stores `[45, 50, 55]` as [`i32`] values.
pub fn v2_groups() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let temperature = dataset(&mut image, Values::F64(&[22.5, 23.1, 21.8]));
    let humidity = dataset(&mut image, Values::I32(&[45, 50, 55]));
    let sensors = compact_group(
        &mut image,
        &[("temperature", temperature), ("humidity", humidity)],
    );
    let root = compact_group(&mut image, &[("sensors", sensors)]);
    finish(image, root)
}

/// Builds a dense root group with datasets `dataset_000` through `dataset_019`.
///
/// Each dataset contains its index as one [`f64`] value. The links are stored in
/// a fractal heap with a version 2 B-tree name index.
///
/// # Panics
///
/// Panics if a link offset or length does not fit its field.
pub fn v2_many_links() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let links: Vec<_> = (0..20)
        .map(|index| {
            (
                format!("dataset_{index:03}"),
                dataset(&mut image, Values::F64(&[f64::from(index)])),
            )
        })
        .collect();
    let mut objects = Vec::new();
    let mut records: Vec<_> = links
        .iter()
        .map(|(name, address)| {
            let link = HardLink::new(name, *address).build(Widths::EIGHT);
            let mut record = checksum::lookup3(name.as_bytes()).to_le_bytes().to_vec();
            record.push(MANAGED_ID);
            // Twenty fixed-size links occupy less than the 1024-byte block.
            record.extend_from_slice(
                &u32::try_from(DIRECT_BLOCK_PREFIX + objects.len())
                    .unwrap()
                    .to_le_bytes(),
            );
            // Each ASCII name has eleven bytes, so the encoded link fits u16.
            record.extend_from_slice(&u16::try_from(link.len()).unwrap().to_le_bytes());
            objects.extend_from_slice(&link);
            record
        })
        .collect();
    records.sort_by_key(|record| bytes::u32_at(record, 0));
    let heap = image.as_bytes().len() as u64;
    let placeholder = heap_header(0, objects.len());
    image.append(&placeholder);
    let mut block = fractal_heap::DIRECT_BLOCK_SIGNATURE.to_vec();
    block.push(HEAP_VERSION);
    block.extend_from_slice(&heap.to_le_bytes());
    block.extend_from_slice(&0u32.to_le_bytes());
    block.extend_from_slice(&objects);
    block.resize(DIRECT_BLOCK_SIZE, 0);
    let block = image.append(&block) as u64;
    image.place(heap as usize, &heap_header(block, objects.len()));
    let mut leaf = btree_v2::leaf(LINK_NAME_INDEX, &records);
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf = image.append(&leaf) as u64;
    let index = image.append(
        &btree_v2::Header::new(LINK_NAME_INDEX, LINK_RECORD_SIZE, leaf, 20).build(Widths::EIGHT),
    ) as u64;
    let root = image.append(&group_header(Some((heap, index))).build()) as u64;
    finish(image, root)
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test helper is called only by workspace tests"
)]
pub fn dense_group_with_checksummed_direct_block(block_size: usize) -> Vec<u8> {
    assert!(
        block_size.is_power_of_two(),
        "direct block size must be a power of two, got {block_size}"
    );
    let block_size_u64 = u64::try_from(block_size).expect("direct block size fits u64");
    let first_row_bits = block_size_u64.trailing_zeros() + 1;
    let max_heap_size = u16::try_from(first_row_bits.max(16)).unwrap();

    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let first_dataset = dataset(&mut image, Values::I32(&[42]));
    let tail_dataset = dataset(&mut image, Values::I32(&[99]));
    let first_link = HardLink::new("first", first_dataset).build(Widths::EIGHT);
    let tail_link = HardLink::new("tail", tail_dataset).build(Widths::EIGHT);

    let make_header = |root_block_address| {
        fractal_heap::Header::new(root_block_address)
            .heap_id_length(HEAP_ID_LENGTH)
            .direct_blocks_checksummed(true)
            .max_managed_object_size(MAX_MANAGED_SIZE)
            .managed_space(block_size_u64)
            .allocated_managed_space(block_size_u64)
            .managed_object_count(2)
            .table_width(2)
            .starting_block_size(block_size_u64)
            .max_direct_block_size(block_size_u64)
            .max_heap_size(max_heap_size)
            .starting_root_rows(1)
    };
    let placeholder = make_header(0);
    let heap_at = image.append(&placeholder.build(Widths::EIGHT)) as u64;

    let first_offset = placeholder.direct_block_prefix_len(Widths::EIGHT);
    let tail_offset = block_size
        .checked_sub(tail_link.len())
        .expect("tail link fits in direct block");
    assert!(
        first_offset + first_link.len() <= tail_offset,
        "direct block of {block_size} bytes is too small for fixture links"
    );
    let block = fractal_heap::DirectBlock::new(&placeholder, heap_at, block_size)
        .object(&first_link)
        .object_at(tail_offset, &tail_link)
        .build(Widths::EIGHT);
    let block_at = image.append(&block) as u64;
    image.place(
        usize::try_from(heap_at).unwrap(),
        &make_header(block_at).build(Widths::EIGHT),
    );

    let mut records: Vec<Vec<u8>> = [
        ("first", first_offset, first_link.len()),
        ("tail", tail_offset, tail_link.len()),
    ]
    .into_iter()
    .map(|(name, offset, len)| {
        let mut record = checksum::lookup3(name.as_bytes()).to_le_bytes().to_vec();
        record.extend_from_slice(
            &placeholder
                .encode_managed_id(u64::try_from(offset).unwrap(), u64::try_from(len).unwrap()),
        );
        record
    })
    .collect();
    records.sort_by_key(|record| bytes::u32_at(record, 0));

    let mut leaf = btree_v2::leaf(LINK_NAME_INDEX, &records);
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf_at = image.append(&leaf) as u64;
    let index_at = image.append(
        &btree_v2::Header::new(LINK_NAME_INDEX, LINK_RECORD_SIZE, leaf_at, 2).build(Widths::EIGHT),
    ) as u64;
    let root = image.append(&group_header(Some((heap_at, index_at))).build()) as u64;
    finish(image, root)
}

/// Builds a compact group `g` with hard, soft, and external links that track creation order.
///
/// In creation order, `g` links the dataset `d`, the group `σ` with the dataset `v`, the soft
/// links `absolute` to `/target`, `relative` to `d`, and `dangling` to `missing`, the external
/// link `external` to `/values` in `other.h5`, and the soft link `λ` to `σ/v`. The names `σ` and
/// `λ` are UTF-8. The root group links `g` and the dataset `target`.
pub fn v2_symbolic_links() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let target = dataset(&mut image, Values::I32(&[99]));
    let data = dataset(&mut image, Values::I32(&[1, 2]));
    let value = dataset(&mut image, Values::I32(&[5]));
    let subgroup = compact_group(&mut image, &[("v", value)]);
    let links = [
        HardLink::new("d", data)
            .creation_order(0)
            .build(Widths::EIGHT),
        HardLink::new("σ", subgroup)
            .creation_order(1)
            .character_set(CharacterSet::UTF8)
            .build(Widths::EIGHT),
        SymbolicLink::soft("absolute", "/target")
            .creation_order(2)
            .build(),
        SymbolicLink::soft("relative", "d")
            .creation_order(3)
            .build(),
        SymbolicLink::soft("dangling", "missing")
            .creation_order(4)
            .build(),
        SymbolicLink::external("external", "other.h5", "/values")
            .creation_order(5)
            .build(),
        SymbolicLink::soft("λ", "σ/v")
            .creation_order(6)
            .character_set(CharacterSet::UTF8)
            .build(),
    ];
    let mut info = vec![LINK_INFO_VERSION, TRACKS_LINK_CREATION_ORDER];
    // `H5G_obj_insert` (`H5Gobj.c`, HDF5 2.2.0) stores the next creation index as the maximum.
    info.extend_from_slice(&7u64.to_le_bytes());
    bytes::push_undefined_address(&mut info, Widths::EIGHT.offset);
    bytes::push_undefined_address(&mut info, Widths::EIGHT.offset);
    let group = image.append(
        &v2::Header::new()
            .messages([
                Message::new(MessageType::LINK_INFO, &info),
                Message::new(MessageType::GROUP_INFO, &[GROUP_INFO_VERSION, NO_FLAGS]),
            ])
            .messages(
                links
                    .iter()
                    .map(|link| Message::new(MessageType::LINK, link)),
            )
            .build(),
    ) as u64;
    let root = compact_group(&mut image, &[("target", target), ("g", group)]);
    finish(image, root)
}

/// Builds a dense group `g` with twelve links stored as indexed huge heap objects.
///
/// Each name is `d{index}_` followed by 5,000 `x` characters. Each dataset contains
/// its index, from 0 through 11, as one [`i32`] value. The heap has separate
/// version 2 B-tree indexes for link names and huge objects, with no managed blocks.
///
/// # Panics
///
/// Panics if an object ID does not fit its field.
pub fn huge_links_12() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let mut huge_records = Vec::new();
    let mut huge_bytes = 0;
    let mut name_records: Vec<_> = (0..12)
        .map(|index| {
            let name = format!("d{index}_{}", "x".repeat(5000));
            let dataset = dataset(&mut image, Values::I32(&[index]));
            let link = HardLink::new(&name, dataset)
                .name_size_width(2)
                .build(Widths::EIGHT);
            huge_bytes += link.len() as u64;
            let address = image.append(&link) as u64;
            let mut huge = address.to_le_bytes().to_vec();
            huge.extend_from_slice(&(link.len() as u64).to_le_bytes());
            let id = u64::try_from(index + 1).unwrap();
            huge.extend_from_slice(&id.to_le_bytes());
            huge_records.push(huge);
            let mut record = checksum::lookup3(name.as_bytes()).to_le_bytes().to_vec();
            record.push(HUGE_ID);
            bytes::push_uint(&mut record, id, HUGE_KEY_SIZE);
            record
        })
        .collect();
    name_records.sort_by_key(|record| bytes::u32_at(record, 0));
    let huge_index = HugeIndex::Objects.append(&mut image, &huge_records);
    let heap = image.append(&huge_heap_header(huge_index, huge_bytes)) as u64;
    let name_index = HugeIndex::Links.append(&mut image, &name_records);
    let group = image.append(&group_header(Some((heap, name_index))).build()) as u64;
    let root = compact_group(&mut image, &[("g", group)]);
    finish(image, root)
}

enum HugeIndex {
    Links,
    Objects,
}

impl HugeIndex {
    fn append(self, image: &mut Image, records: &[Vec<u8>]) -> u64 {
        let (kind, record_size) = match self {
            Self::Links => (LINK_NAME_INDEX, LINK_RECORD_SIZE),
            Self::Objects => (HUGE_OBJECT_INDEX, HUGE_RECORD_SIZE),
        };
        let mut leaf = btree_v2::leaf(kind, records);
        leaf.resize(BTREE_NODE_SIZE, 0);
        let leaf = image.append(&leaf) as u64;
        image.append(&btree_v2::Header::new(kind, record_size, leaf, 12).build(Widths::EIGHT))
            as u64
    }
}

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines the huge-only
// heap's accounting and block geometry.
fn huge_heap_header(index: u64, huge_bytes: u64) -> Vec<u8> {
    let mut header = fractal_heap::SIGNATURE.to_vec();
    header.push(HEAP_VERSION);
    header.extend_from_slice(&HUGE_HEAP_ID_LENGTH.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.push(NO_FLAGS);
    header.extend_from_slice(&HUGE_MAX_MANAGED.to_le_bytes());
    for field in [13, index, 0, u64::MAX, 0, 0, 0, 0, huge_bytes, 12, 0, 0] {
        header.extend_from_slice(&field.to_le_bytes());
    }
    header.extend_from_slice(&4u16.to_le_bytes());
    header.extend_from_slice(&512u64.to_le_bytes());
    header.extend_from_slice(&MAX_DIRECT_BLOCK_SIZE.to_le_bytes());
    header.extend_from_slice(&HEAP_OFFSET_BITS.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&u64::MAX.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    checksum::append(&mut header);
    header
}

fn finish(mut image: Image, root: u64) -> Vec<u8> {
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .version(SUPERBLOCK_VERSION)
            .root_header_address(root)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

fn compact_group(image: &mut Image, links: &[(&str, u64)]) -> u64 {
    image.append(
        &group_header(None)
            .messages(links.iter().map(|(name, address)| {
                Message::new(
                    MessageType::LINK,
                    &HardLink::new(name, *address).build(Widths::EIGHT),
                )
            }))
            .build(),
    ) as u64
}

fn group_header(dense: Option<(u64, u64)>) -> v2::Header {
    let (heap, index) = dense.unwrap_or((u64::MAX, u64::MAX));
    let mut info = vec![LINK_INFO_VERSION, NO_FLAGS];
    info.extend_from_slice(&heap.to_le_bytes());
    info.extend_from_slice(&index.to_le_bytes());
    v2::Header::new().messages([
        Message::new(MessageType::LINK_INFO, &info),
        Message::new(MessageType::GROUP_INFO, &[GROUP_INFO_VERSION, NO_FLAGS]),
    ])
}

fn dataset(image: &mut Image, values: Values<'_>) -> u64 {
    let (datatype, raw, count) = match values {
        Values::F64(values) => (
            datatype::f64_le(),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            values.len(),
        ),
        Values::I32(values) => {
            let mut datatype =
                datatype::header(Class::FIXED_POINT, DATATYPE_VERSION, SIGNED_I32, 4);
            datatype.extend_from_slice(&0u16.to_le_bytes());
            datatype.extend_from_slice(&32u16.to_le_bytes());
            (
                datatype,
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                values.len(),
            )
        }
    };
    let address = image.append(&raw) as u64;
    image.append(
        &v2::Header::new()
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(1, Flags::NONE, Kind::SIMPLE, &[count as u64], None),
                ),
                Message::new(MessageType::DATATYPE, &datatype),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::contiguous(address, raw.len() as u64),
                ),
            ])
            .build(),
    ) as u64
}

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines this single direct
// block's accounting, four-byte heap offsets, and two-byte managed lengths.
fn heap_header(block: u64, used: usize) -> Vec<u8> {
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
        20,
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

#[derive(Clone, Copy)]
enum Values<'a> {
    F64(&'a [f64]),
    I32(&'a [i32]),
}

// Section `subsec_fmt4_boot_super`, version 4.0, defines the version 3 superblock
// and its length with eight-byte addresses and lengths.
const SUPERBLOCK_VERSION: u8 = 3;
const SUPERBLOCK_SIZE: usize = 48;

// Section `subsubsec_fmt4_dataobject_hdr_msg_linkinfo`, version 4.0.
const LINK_INFO_VERSION: u8 = 0;
const NO_FLAGS: u8 = 0;
const TRACKS_LINK_CREATION_ORDER: u8 = 0x01;

// Section `subsubsec_fmt4_dataobject_hdr_msg_groupinfo`, version 4.0.
const GROUP_INFO_VERSION: u8 = 0;

// Section `subsubsec_fmt4_dataobject_hdr_msg_dtmessage`, version 4.0, defines
// the signed flag, little-endian byte order, and datatype version.
const SIGNED_I32: [u8; 3] = [0x08, 0, 0];
const DATATYPE_VERSION: u8 = 1;

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines the version,
// managed ID, and prefix with eight-byte addresses and four-byte heap offsets.
const HEAP_VERSION: u8 = 0;
const MANAGED_ID: u8 = 0;
const HEAP_ID_LENGTH: u16 = 7;
const HEAP_OFFSET_BITS: u16 = 32;
const DIRECT_BLOCK_PREFIX: usize = 4 + 1 + 8 + 4;
const DIRECT_BLOCK_SIZE: usize = 1024;
const MAX_MANAGED_SIZE: u32 = 512;
const MAX_DIRECT_BLOCK_SIZE: u64 = 65_536;

// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, defines type 5 records
// as a four-byte name hash and seven-byte heap ID.
const LINK_NAME_INDEX: u8 = 5;
const LINK_RECORD_SIZE: u16 = 11;
const BTREE_NODE_SIZE: usize = 512;

// Section `subsec_fmt4_infra_fractalheap`, version 4.0, defines the huge-ID
// type bits and the maximum managed object size field.
const HUGE_ID: u8 = 0x10;
const HUGE_MAX_MANAGED: u32 = 4096;

// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, defines type 1's
// address, length and ID, and type 5's name hash followed by the heap ID.
const HUGE_OBJECT_INDEX: u8 = 1;
const HUGE_RECORD_SIZE: u16 = 24;
// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, defines seven-byte
// heap IDs for type 5 group link records.
const HUGE_HEAP_ID_LENGTH: u16 = 7;

// H5HF__huge_init in H5HFhuge.c, HDF5 2.2.0, uses the smaller of the heap-ID
// payload and sizeof(hsize_t), leaving six key bytes in a seven-byte ID.
const HUGE_KEY_SIZE: usize = 6;

#[cfg(test)]
mod tests {
    use crate::bytes;
    use crate::fractal_heap;
    use crate::modern;

    #[test]
    fn dense_group_with_checksummed_direct_block_encodes_a_checksummed_heap() {
        let image = modern::dense_group_with_checksummed_direct_block(1024);
        assert!(fractal_heap::has_fractal_heap(&image));
        assert_eq!(fractal_heap::managed_object_count(&image), 2);
        assert_eq!(fractal_heap::root_indirect_rows(&image), 0);
        let header_at = fractal_heap::header_offsets(&image)[0];
        assert_eq!(
            bytes::u8_at(&image, header_at + 9),
            fractal_heap::DIRECT_BLOCKS_CHECKSUMMED
        );
        assert!(bytes::find_signature(&image, fractal_heap::DIRECT_BLOCK_SIGNATURE).is_some());
    }

    #[test]
    #[should_panic(expected = "direct block size must be a power of two")]
    fn dense_group_with_checksummed_direct_block_rejects_non_power_of_two_size() {
        modern::dense_group_with_checksummed_direct_block(1000);
    }
}
