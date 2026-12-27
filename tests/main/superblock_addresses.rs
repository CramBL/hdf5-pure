use std::path::Path;

use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::LibVer;
use hdf5_pure::UserblockSize;
use rstest::rstest;
use test_util::superblock;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
#[case::buffered(ReadBackend::Buffered)]
#[case::streaming(ReadBackend::Streaming)]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
fn opened_superblock_retains_encoded_addresses(
    #[case] backend: ReadBackend,
    #[values(LibVer::V18, LibVer::V110)] libver: LibVer,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stored-addresses.h5");
    write_fixture(&path, libver);
    let encoded = std::fs::read(&path).unwrap();
    let file = backend.open(&path).unwrap();
    let metadata = file.superblock();
    assert_eq!(metadata.base_address().get(), 512);
    assert_eq!(metadata.eof_address().get(), encoded.len() as u64);
    assert_eq!(
        metadata.root_group_address().get(),
        superblock::root_header_address(&encoded, 512)
    );
}

#[rstest]
#[case::buffered(ReadBackend::Buffered)]
#[case::streaming(ReadBackend::Streaming)]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
fn stored_root_and_children_resolve_in_userblock_image(
    #[case] backend: ReadBackend,
    #[values(LibVer::V18, LibVer::V110)] libver: LibVer,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("navigation.h5");
    write_fixture(&path, libver);
    let file = backend.open(&path).unwrap();
    assert_eq!(file.root().groups().unwrap(), ["outer"]);
    assert_eq!(
        file.root().dataset("child").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(file.group("outer").unwrap().groups().unwrap(), ["inner"]);
    assert_eq!(
        file.dataset("outer/inner/data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [4, 5, 6]
    );
    assert_eq!(
        file.root()
            .group("/outer/inner")
            .unwrap()
            .dataset("data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [4, 5, 6]
    );
}

#[rstest]
#[case::version_18(LibVer::V18)]
#[case::version_110(LibVer::V110)]
fn root_relocation_stores_relative_address_in_userblock_image(#[case] libver: LibVer) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("relocation.h5");
    write_fixture(&path, libver);
    let before = superblock::root_header_address(&std::fs::read(&path).unwrap(), 512);
    {
        let file = session::open_rw(&path).unwrap();
        let root = file.root();
        root.create_dataset("added", |builder| {
            builder.with_data::<i32>(&[7, 8, 9]);
        })
        .unwrap();
        file.copy("child", "child_copy").unwrap();
        file.commit().unwrap();
        assert_eq!(
            root.dataset("added").unwrap().read::<i32>().unwrap(),
            [7, 8, 9]
        );
    }
    let encoded = std::fs::read(&path).unwrap();
    assert_eq!(superblock::root_header_address(&encoded, 512), before);
    assert_eq!(&encoded[..512], vec![0; 512]);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.superblock().root_group_address().get(),
        superblock::root_header_address(&encoded, 512)
    );
    assert_eq!(
        file.dataset("outer/inner/data")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [4, 5, 6]
    );
    assert_eq!(
        file.root().dataset("added").unwrap().read::<i32>().unwrap(),
        [7, 8, 9]
    );
    file.close().unwrap();

    let undersized_path = dir.path().join("undersized-root-relocation.h5");
    let widths = test_util::widths::Widths::new(2, 8);
    let userblock_size = 512_u64;
    let sb_len = superblock::v2::Superblock::new(widths).build().len() as u64;
    let link_info = [0u8, 0, 0xFF, 0xFF, 0xFF, 0xFF];
    let root_header = test_util::object_header::v2::Header::new()
        .message(test_util::object_header::Message::new(
            test_util::object_header::MessageType::LINK_INFO,
            &link_info,
        ))
        .build();
    let eof = sb_len + root_header.len() as u64;
    let sb_bytes = superblock::v2::Superblock::new(widths)
        .version(if matches!(libver, LibVer::V18) { 2 } else { 3 })
        .base_address(userblock_size)
        .root_header_address(sb_len)
        .eof_address(eof)
        .build();
    let mut raw = vec![0u8; usize::try_from(userblock_size).unwrap()];
    raw.extend_from_slice(&sb_bytes);
    raw.extend_from_slice(&root_header);
    std::fs::write(&undersized_path, &raw).unwrap();
    let undersized_before =
        superblock::root_header_address(&raw, usize::try_from(userblock_size).unwrap());
    {
        let file = session::open_rw(&undersized_path).unwrap();
        file.root()
            .create_dataset("added", |builder| {
                builder.with_data::<i32>(&[7, 8, 9]);
            })
            .unwrap();
        file.commit().unwrap();
    }
    let relocated_bytes = std::fs::read(&undersized_path).unwrap();
    let relocated_root =
        superblock::root_header_address(&relocated_bytes, usize::try_from(userblock_size).unwrap());
    assert_ne!(relocated_root, undersized_before);
    assert_eq!(&relocated_bytes[..512], vec![0; 512]);
    let reopened = File::open(&undersized_path).unwrap();
    assert_eq!(reopened.superblock().base_address().get(), userblock_size);
    assert_eq!(
        reopened.superblock().root_group_address().get(),
        relocated_root
    );
    assert_eq!(
        reopened
            .root()
            .dataset("added")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [7, 8, 9]
    );
}

fn write_fixture(path: &Path, libver: LibVer) {
    let mut builder = FileBuilder::new();
    builder
        .with_userblock(UserblockSize::MIN)
        .with_libver_bounds(libver, libver);
    builder.create_dataset("child").with_data::<i32>(&[1, 2, 3]);
    let mut outer = builder.create_group("outer");
    let mut inner = outer.create_group("inner");
    inner.create_dataset("data").with_data::<i32>(&[4, 5, 6]);
    outer.add_group(inner.finish());
    builder.add_group(outer.finish());
    builder.write(path).unwrap();
}
