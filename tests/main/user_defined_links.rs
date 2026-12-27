use hdf5_pure::{Datatype, Error, File, FormatError, RepackOptions};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::bytes;
use test_util::checksum;
use test_util::data_layout;
use test_util::dataspace::{self, Flags, Kind};
use test_util::datatype::{self, Class};
use test_util::fractal_heap;
use test_util::image::Image;
use test_util::link_message::{HardLink, SymbolicLink, UserDefinedLink};
use test_util::object_header::{Message, MessageType, v2};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
#[case::minimum_empty(65, b"")]
#[case::hdf5_test_class(187, b"opaque")]
#[case::maximum_binary(255, b"\x00\xff\x80\x00")]
fn group_listings_skip_and_lookups_report_user_defined_links_missing(
    #[case] kind: u8,
    #[case] payload: &[u8],
    #[values(false, true)] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let ud_link = UserDefinedLink::new(b"ud", kind, payload).unwrap().build();
    let image = build_group_with_extra_link("ud", &ud_link, dense);
    let file = backend.open_image(image).unwrap();
    let root = file.root();

    assert_eq!(root.groups().unwrap(), vec!["sub"]);
    let iter_groups: Vec<String> = root.iter_groups().unwrap().map(|(name, _)| name).collect();
    assert_eq!(iter_groups, vec!["sub"]);

    assert_eq!(root.datasets().unwrap(), vec!["ds"]);
    let iter_datasets: Vec<(String, Vec<i32>)> = root
        .iter_datasets()
        .unwrap()
        .map(|(name, dataset)| (name, dataset.read::<i32>().unwrap()))
        .collect();
    assert_eq!(iter_datasets, vec![(String::from("ds"), vec![42])]);

    assert_eq!(root.named_datatypes().unwrap(), vec!["dt"]);

    assert_eq!(
        root.group("sub").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(root.dataset("ds").unwrap().read::<i32>().unwrap(), vec![42]);
    assert_eq!(root.named_datatype("dt").unwrap(), Datatype::i32());

    assert_path_not_found(root.group("ud").err().unwrap(), "ud");
    assert_path_not_found(root.dataset("ud").err().unwrap(), "ud");
    assert_path_not_found(root.named_datatype("ud").unwrap_err(), "ud");
    assert_path_not_found(root.dataset("ud/child").err().unwrap(), "ud");

    drop(root);
    file.close().unwrap();
}

#[rstest]
#[case::soft_to_dataset(SymbolicLink::soft("symbolic", "/ds"))]
#[case::soft_to_group(SymbolicLink::soft("symbolic", "/sub"))]
#[case::soft_to_missing_object(SymbolicLink::soft("symbolic", "/missing"))]
#[case::external(SymbolicLink::external("symbolic", "other.h5", "/ds"))]
fn group_listings_skip_soft_and_external_links(
    #[case] link: SymbolicLink<'static>,
    #[values(false, true)] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let image = build_group_with_extra_link("symbolic", &link.build(), dense);
    let file = backend.open_image(image).unwrap();
    let root = file.root();

    assert_eq!(root.groups().unwrap(), ["sub"]);
    assert_eq!(root.datasets().unwrap(), ["ds"]);
    assert_eq!(root.named_datatypes().unwrap(), ["dt"]);
    let iter_groups: Vec<String> = root.iter_groups().unwrap().map(|(name, _)| name).collect();
    assert_eq!(iter_groups, ["sub"]);
    let iter_datasets: Vec<String> = root
        .iter_datasets()
        .unwrap()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(iter_datasets, ["ds"]);

    drop(root);
    file.close().unwrap();
}

#[rstest]
#[case::minimum_reserved(2)]
#[case::maximum_reserved(63)]
fn group_listings_and_lookups_reject_reserved_link_classes(
    #[case] kind: u8,
    #[values(false, true)] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut reserved_link = UserDefinedLink::new(b"bad", 65, b"x").unwrap().build();
    reserved_link[LINK_TYPE_OFFSET] = kind;
    let image = build_group_with_extra_link("bad", &reserved_link, dense);
    let file = backend.open_image(image).unwrap();
    let root = file.root();

    assert_invalid_link_type(&root.groups().unwrap_err(), kind);
    assert_invalid_link_type(&root.datasets().unwrap_err(), kind);
    assert_invalid_link_type(&root.named_datatypes().unwrap_err(), kind);
    assert_invalid_link_type(&root.iter_groups().err().unwrap(), kind);
    assert_invalid_link_type(&root.iter_datasets().err().unwrap(), kind);
    assert_invalid_link_type(&root.dataset("bad").err().unwrap(), kind);
    assert_invalid_link_type(&root.group("bad").err().unwrap(), kind);

    drop(root);
    file.close().unwrap();
}

#[rstest]
fn group_listings_and_lookups_reject_truncated_user_defined_link(
    #[values(false, true)] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut truncated = UserDefinedLink::new(b"ud", 187, b"abcd").unwrap().build();
    truncated.truncate(truncated.len() - 2);
    let image = build_group_with_extra_link("ud", &truncated, dense);
    let file = backend.open_image(image).unwrap();
    let root = file.root();

    let list_err = root.datasets().unwrap_err();
    assert!(
        matches!(list_err, Error::Format(FormatError::UnexpectedEof { .. })),
        "expected UnexpectedEof, got {list_err:?}"
    );
    let lookup_err = root.dataset("ud").err().unwrap();
    assert!(
        matches!(lookup_err, Error::Format(FormatError::UnexpectedEof { .. })),
        "expected UnexpectedEof, got {lookup_err:?}"
    );

    drop(root);
    file.close().unwrap();
}

#[rstest]
fn repack_rejects_group_with_user_defined_link_and_leaves_destination_absent(
    #[values(false, true)] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    let ud_link = UserDefinedLink::new(b"ud", 187, b"opaque").unwrap().build();
    std::fs::write(&src, build_group_with_extra_link("ud", &ud_link, dense)).unwrap();

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::default()).unwrap_err();
    let Error::RepackUnsupported(reason) = err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(reason, "a group's user-defined links cannot be reproduced");
    assert!(!dst.exists());
    dir.close().unwrap();
}

#[test]
fn copy_rejects_compact_subgroup_with_user_defined_link() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copy_ud.h5");
    let ud_link = UserDefinedLink::new(b"ud", 187, b"opaque").unwrap().build();
    std::fs::write(&path, build_file_with_compact_subgroup_user_link(&ud_link)).unwrap();

    let file = session::open_rw(&path).unwrap();
    file.copy("sub", "copied").unwrap();
    let err = file.commit().unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(reason, "a group's user-defined links cannot be reproduced");
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn deleting_compact_subgroup_with_user_defined_link_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete_ud.h5");
    let ud_link = UserDefinedLink::new(b"ud", 187, b"opaque").unwrap().build();
    std::fs::write(&path, build_file_with_compact_subgroup_user_link(&ud_link)).unwrap();

    let file = session::open_rw(&path).unwrap();
    file.root().delete("sub").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().groups().unwrap(), Vec::<String>::new());
    assert_eq!(reopened.root().datasets().unwrap(), vec!["keep"]);
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

fn assert_path_not_found(err: Error, expected: &str) {
    let Error::Format(FormatError::PathNotFound(path)) = err else {
        panic!("expected PathNotFound({expected:?}), got {err:?}");
    };
    assert_eq!(path, expected);
}

fn assert_invalid_link_type(err: &Error, expected: u8) {
    let Error::Format(FormatError::InvalidLinkType(kind)) = err else {
        panic!("expected InvalidLinkType({expected}), got {err:?}");
    };
    assert_eq!(*kind, expected);
}

fn build_group_with_extra_link(extra_name: &str, extra_body: &[u8], dense: bool) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let i32_dt = i32_datatype_message();

    let ds_addr = append_i32_dataset(&mut image, &i32_dt, 42);

    let sub_header = v2::Header::new()
        .message(Message::new(MessageType::LINK_INFO, &compact_link_info()))
        .build();
    let sub_addr = image.append(&sub_header) as u64;

    let dt_header = v2::Header::new()
        .message(Message::new(MessageType::DATATYPE, &i32_dt))
        .build();
    let dt_addr = image.append(&dt_header) as u64;

    let link_bodies = vec![
        ("sub", HardLink::new("sub", sub_addr).build(Widths::EIGHT)),
        ("ds", HardLink::new("ds", ds_addr).build(Widths::EIGHT)),
        ("dt", HardLink::new("dt", dt_addr).build(Widths::EIGHT)),
        (extra_name, extra_body.to_vec()),
    ];

    let root_addr = if dense {
        append_dense_group(&mut image, &link_bodies)
    } else {
        let mut header =
            v2::Header::new().message(Message::new(MessageType::LINK_INFO, &compact_link_info()));
        for (_, body) in &link_bodies {
            header = header.message(Message::new(MessageType::LINK, body));
        }
        image.append(&header.build()) as u64
    };

    finish_image(image, root_addr)
}

fn build_file_with_compact_subgroup_user_link(ud_body: &[u8]) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_SIZE]);
    let i32_dt = i32_datatype_message();

    let keep_addr = append_i32_dataset(&mut image, &i32_dt, 7);
    let leaf_addr = append_i32_dataset(&mut image, &i32_dt, 99);

    let sub_header = v2::Header::new()
        .message(Message::new(MessageType::LINK_INFO, &compact_link_info()))
        .message(Message::new(
            MessageType::GROUP_INFO,
            &[GROUP_INFO_VERSION, 0],
        ))
        .message(Message::new(
            MessageType::LINK,
            &HardLink::new("leaf", leaf_addr).build(Widths::EIGHT),
        ))
        .message(Message::new(MessageType::LINK, ud_body))
        .build();
    let sub_addr = image.append(&sub_header) as u64;

    let root_header = v2::Header::new()
        .message(Message::new(MessageType::LINK_INFO, &compact_link_info()))
        .message(Message::new(
            MessageType::GROUP_INFO,
            &[GROUP_INFO_VERSION, 0],
        ))
        .message(Message::new(
            MessageType::LINK,
            &HardLink::new("keep", keep_addr).build(Widths::EIGHT),
        ))
        .message(Message::new(
            MessageType::LINK,
            &HardLink::new("sub", sub_addr).build(Widths::EIGHT),
        ))
        .build();
    let root_addr = image.append(&root_header) as u64;

    finish_image(image, root_addr)
}

fn append_i32_dataset(image: &mut Image, i32_dt: &[u8], value: i32) -> u64 {
    let data_addr = image.append(&value.to_le_bytes()) as u64;
    let ds_header = v2::Header::new()
        .message(Message::new(MessageType::DATATYPE, i32_dt))
        .message(Message::new(
            MessageType::DATASPACE,
            &dataspace::v2(1, Flags::NONE, Kind::SIMPLE, &[1], None),
        ))
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::contiguous(data_addr, 4),
        ))
        .build();
    image.append(&ds_header) as u64
}

fn finish_image(mut image: Image, root_addr: u64) -> Vec<u8> {
    let eof = image.as_bytes().len() as u64;
    let superblock = Superblock::new(Widths::EIGHT)
        .version(SUPERBLOCK_VERSION)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    assert_eq!(superblock.len(), SUPERBLOCK_SIZE);
    image.place(0, &superblock);
    image.build()
}

fn i32_datatype_message() -> Vec<u8> {
    let mut body = datatype::header(Class::FIXED_POINT, DATATYPE_VERSION, SIGNED_I32, 4);
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&32u16.to_le_bytes());
    body
}

fn append_dense_group(image: &mut Image, links: &[(&str, Vec<u8>)]) -> u64 {
    let heap_addr = image.as_bytes().len() as u64;
    let placeholder_heap = fractal_heap::Header::new(0).managed_object_count(links.len() as u64);
    let prefix_len = placeholder_heap.direct_block_prefix_len(Widths::EIGHT);
    image.append(&placeholder_heap.build(Widths::EIGHT));

    let mut objects = Vec::new();
    let mut records = Vec::with_capacity(links.len());
    for (name, body) in links {
        let offset = u16::try_from(prefix_len + objects.len()).unwrap();
        let mut record = checksum::lookup3(name.as_bytes()).to_le_bytes().to_vec();
        record.extend_from_slice(
            &placeholder_heap.managed_id(offset, u8::try_from(body.len()).unwrap()),
        );
        objects.extend_from_slice(body);
        records.push(record);
    }
    records.sort_by_key(|record| bytes::u32_at(record, 0));

    let mut block = placeholder_heap.direct_block(heap_addr, &objects, Widths::EIGHT);
    block.resize(
        usize::try_from(placeholder_heap.direct_block_size()).unwrap(),
        0,
    );
    let block_addr = image.append(&block) as u64;

    let final_heap = fractal_heap::Header::new(block_addr)
        .managed_object_count(links.len() as u64)
        .build(Widths::EIGHT);
    image.place(usize::try_from(heap_addr).unwrap(), &final_heap);

    let mut leaf = btree_v2::leaf(LINK_NAME_INDEX, &records);
    leaf.resize(BTREE_NODE_SIZE, 0);
    let leaf_addr = image.append(&leaf) as u64;
    let btree_addr = image.append(
        &btree_v2::Header::new(
            LINK_NAME_INDEX,
            LINK_NAME_RECORD_SIZE,
            leaf_addr,
            u16::try_from(links.len()).unwrap(),
        )
        .build(Widths::EIGHT),
    ) as u64;

    let mut info = vec![LINK_INFO_VERSION, 0];
    bytes::push_address(&mut info, Some(heap_addr), Widths::EIGHT.offset);
    bytes::push_address(&mut info, Some(btree_addr), Widths::EIGHT.offset);
    let root_header = v2::Header::new()
        .message(Message::new(MessageType::LINK_INFO, &info))
        .build();
    image.append(&root_header) as u64
}

fn compact_link_info() -> Vec<u8> {
    let mut info = vec![LINK_INFO_VERSION, 0];
    bytes::push_address(&mut info, None, Widths::EIGHT.offset);
    bytes::push_address(&mut info, None, Widths::EIGHT.offset);
    info
}

// "Format Signature and Superblock" of the format specification, version 4.0, defines the
// version 3 superblock and its 48-byte length with eight-byte addresses and lengths.
const SUPERBLOCK_VERSION: u8 = 3;
const SUPERBLOCK_SIZE: usize = 48;
// "The Datatype Message" of the format specification, version 4.0, defines version 1 and the
// little-endian signed fixed-point class bit field.
const DATATYPE_VERSION: u8 = 1;
const SIGNED_I32: [u8; 3] = [0x08, 0, 0];
// "The Link Message" of the format specification, version 4.0, places the link type byte at
// offset 2 after the version and flags bytes when bit 3 of flags is set.
const LINK_TYPE_OFFSET: usize = 2;
// "The Link Info Message" of the format specification, version 4.0, defines version 0.
const LINK_INFO_VERSION: u8 = 0;
// "The Group Info Message" of the format specification, version 4.0, defines version 0.
const GROUP_INFO_VERSION: u8 = 0;
// "Version 2 B-trees" of the format specification, version 4.0, defines type 5 with an
// 11-byte record (4-byte hash and 7-byte heap ID) for dense link-name indexes.
const LINK_NAME_INDEX: u8 = 5;
const LINK_NAME_RECORD_SIZE: u16 = 11;
const BTREE_NODE_SIZE: usize = 512;
