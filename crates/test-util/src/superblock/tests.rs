use rstest::rstest;

use crate::superblock;
use crate::temp::{self, TempPath};

fn write_superblock_with_userblock(userblock: usize, version: u8, flags: u8) -> TempPath {
    let mut file = vec![0xEE; userblock];
    file.extend_from_slice(superblock::SIGNATURE);
    file.extend_from_slice(&[version, 8, 8, flags]);
    write_fixture_file(&file)
}

fn write_fixture_file(file: &[u8]) -> TempPath {
    let path = temp::temp_path("superblock.h5");
    std::fs::write(&path, file).expect("write the fixture");
    path
}

#[rstest]
#[case::zero_userblock(0)]
#[case::doubled_userblock(1024)]
fn locates_the_superblock_behind_a_userblock(#[case] userblock: usize) {
    let path = write_superblock_with_userblock(userblock, 3, 0x05);
    assert_eq!(superblock::version(&path), 3);
    assert_eq!(superblock::consistency_flags(&path), 0x05);
}

#[test]
fn reads_the_four_byte_flags_of_a_version_1_superblock() {
    let mut file = superblock::SIGNATURE.to_vec();
    // version(1) + free space(1) + symbol table(1) + reserved(1) + shared
    // message(1) + offsets(1) + lengths(1) + reserved(1), then the two K
    // values, then the flags.
    file.extend_from_slice(&[1, 0, 0, 0, 0, 8, 8, 0]);
    file.extend_from_slice(&4u16.to_le_bytes());
    file.extend_from_slice(&16u16.to_le_bytes());
    file.extend_from_slice(&0x0000_0005u32.to_le_bytes());
    let path = write_fixture_file(&file);

    assert_eq!(superblock::version(&path), 1);
    assert_eq!(superblock::consistency_flags(&path), 0x05);
}
