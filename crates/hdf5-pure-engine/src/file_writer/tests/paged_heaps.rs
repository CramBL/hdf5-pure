#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;

use super::super::*;
use super::support::{self, SparseWriter};

#[test]
fn small_paged_collections_can_place_metadata_above_four_gibibytes() {
    let mut writer = FileWriter::new();
    writer.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::MAX),
    );
    for name in ["first", "second", "third"] {
        writer
            .root_mut()
            .set_attr(name, support::unshared_string(name));
    }
    let mut output = SparseWriter {
        position: 0,
        chunks: Vec::new(),
    };
    writer.finish_to_writer(&mut output).unwrap();
    let superblock = superblock::read(output.chunks[0].1.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(superblock.root_group_address().get(), 1u64 << 32);
    assert_eq!(superblock.eof_address().get(), output.position);
    let collections: Vec<u64> = output
        .chunks
        .iter()
        .filter(|(_, bytes)| {
            bytes.get(..GLOBAL_HEAP_COLLECTION_SIGNATURE.len())
                == Some(GLOBAL_HEAP_COLLECTION_SIGNATURE)
        })
        .map(|(position, _)| *position)
        .collect();
    assert_eq!(collections, [1u64 << 30, 2u64 << 30, 3u64 << 30]);
    let root = output
        .chunks
        .iter()
        .find(|(position, _)| *position == 1u64 << 32)
        .unwrap();
    assert_eq!(
        root.1.get(..OBJECT_HEADER_V2_SIGNATURE.len()),
        Some(OBJECT_HEADER_V2_SIGNATURE)
    );
    assert!(
        output
            .chunks
            .iter()
            .map(|(_, bytes)| bytes.len())
            .sum::<usize>()
            < 20_000
    );
}

#[rstest]
#[case::large(1_024, 0)]
#[case::whole(4_096, 4_096)]
#[case::small(8_192, 8_192)]
fn paged_global_heaps_use_pages_disjoint_from_object_headers(
    #[case] page_size: u64,
    #[case] userblock: u64,
) {
    let mut writer = FileWriter::new();
    writer.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
    );
    writer.with_userblock(UserblockSize::try_from(userblock).unwrap());
    writer
        .root_mut()
        .set_attr("root_label", AttrValue::VarLenString("root-value".into()));
    writer
        .root_mut()
        .create_dataset("contiguous")
        .with_vlen_strings(&["first", "second"]);
    let chunked = writer
        .root_mut()
        .create_dataset("chunked")
        .with_vlen_strings(&["third", "fourth"]);
    chunked.with_chunks(&[1]);
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    chunked.with_deflate(DeflateLevel::Six);
    let bytes = writer.finish().unwrap();
    let heap_addresses: Vec<u64> = bytes
        .windows(GLOBAL_HEAP_COLLECTION_SIGNATURE.len())
        .enumerate()
        .filter(|(_, signature)| *signature == GLOBAL_HEAP_COLLECTION_SIGNATURE)
        .map(|(offset, _)| offset as u64 - userblock)
        .collect();
    assert_eq!(heap_addresses.len(), 3);
    let metadata_addresses: Vec<u64> = bytes
        .windows(OBJECT_HEADER_V2_SIGNATURE.len())
        .enumerate()
        .filter(|(_, signature)| *signature == OBJECT_HEADER_V2_SIGNATURE)
        .map(|(offset, _)| offset as u64 - userblock)
        .collect();
    assert_eq!(metadata_addresses.len(), 4);
    for address in heap_addresses {
        assert_eq!(address % page_size, 0);
        let index = (userblock + address + 8).to_usize().unwrap();
        let size = u64::from_le_bytes(bytes[index..index + 8].try_into().unwrap());
        let end = address + size;
        for metadata in &metadata_addresses {
            assert!(
                *metadata / page_size < address / page_size
                    || *metadata / page_size > (end - 1) / page_size
            );
        }
    }
}

const GLOBAL_HEAP_COLLECTION_SIGNATURE: &[u8] = b"GCOL";
const OBJECT_HEADER_V2_SIGNATURE: &[u8] = b"OHDR";
