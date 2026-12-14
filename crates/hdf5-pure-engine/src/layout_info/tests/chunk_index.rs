use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ExtensibleArrayCreationParameters;
use rstest::rstest;

use super::super::{ChunkIndex, ChunkIndexExt};

#[rstest]
#[case::btree_v1(ChunkIndexLayout::BTreeV1 { address: None }, ChunkIndex::BTreeV1)]
#[case::single_chunk(
    ChunkIndexLayout::SingleChunk { filtered: None, address: Some(RelativeAddress::new(0x100)) },
    ChunkIndex::SingleChunk
)]
#[case::implicit(ChunkIndexLayout::Implicit { address: Some(RelativeAddress::new(0x100)) }, ChunkIndex::Implicit)]
#[case::fixed_array(ChunkIndexLayout::FixedArray { address: Some(RelativeAddress::new(0x100)) }, ChunkIndex::FixedArray)]
#[case::extensible_array(
    ChunkIndexLayout::ExtensibleArray { creation: ExtensibleArrayCreationParameters::canonical(), address: Some(RelativeAddress::new(0x100)) },
    ChunkIndex::ExtensibleArray
)]
#[case::btree_v2(ChunkIndexLayout::BTreeV2 { address: Some(RelativeAddress::new(0x100)) }, ChunkIndex::BTreeV2)]
fn every_parsed_chunk_index_maps_to_a_kind(
    #[case] parsed: ChunkIndexLayout,
    #[case] kind: ChunkIndex,
) {
    assert_eq!(ChunkIndex::from_layout(parsed), kind);
}
