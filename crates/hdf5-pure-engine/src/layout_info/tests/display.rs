use alloc::sync::Arc;

#[cfg(feature = "zfp")]
use hdf5_pure_core::FilterId;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_filter::__private::H5Z_FLAG_OPTIONAL;
use hdf5_pure_format::__private::FilterDescription;

use super::super::{
    Chunk, ChunkExt as _, ChunkIndex, ContiguousStorage, Filter, FilterDisposition, FilterExt as _,
    Layout,
};
use crate::PartialEdgeFiltering;

#[test]
fn a_layout_reads_as_one_line() {
    assert_eq!(
        Layout::Compact { size: 40 }.to_string(),
        "compact (40 bytes)"
    );
    assert_eq!(
        Layout::Contiguous {
            storage: ContiguousStorage::Allocated(PhysicalAddress::new(0x2a0)),
            size: 128,
        }
        .to_string(),
        "contiguous (128 bytes at 0x2a0)"
    );
    assert_eq!(
        Layout::Contiguous {
            storage: ContiguousStorage::External,
            size: 64,
        }
        .to_string(),
        "contiguous (64 bytes, external)"
    );
    assert_eq!(
        Layout::Chunked {
            chunk_shape: vec![4, 8],
            index: ChunkIndex::ExtensibleArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
        .to_string(),
        "chunked (4x8, extensible array index)"
    );
}

#[test]
fn an_unallocated_contiguous_dataset_says_so() {
    let layout = Layout::Contiguous {
        storage: ContiguousStorage::Unallocated,
        size: 64,
    };
    let shown = layout.to_string();
    assert_eq!(shown, "contiguous (64 bytes, unallocated)");
    assert!(!shown.contains("None"));
}

#[test]
fn a_filter_is_named_by_its_identifier_when_the_file_records_none() {
    let deflate = Filter::from_description(FilterDescription {
        filter_id: 1,
        name: None,
        flags: 0,
        client_data: vec![6],
    })
    .unwrap();
    assert_eq!(deflate.to_string(), "deflate(6)");

    let lzf = Filter::from_description(FilterDescription {
        filter_id: 32000,
        name: None,
        flags: 0,
        client_data: vec![],
    })
    .unwrap();
    assert_eq!(lzf.to_string(), "lzf");
}

#[test]
fn an_unregistered_filter_falls_back_to_its_recorded_name_then_its_id() {
    let named = Filter::from_description(FilterDescription {
        filter_id: 40000,
        name: Some("custom".into()),
        flags: H5Z_FLAG_OPTIONAL,
        client_data: vec![],
    })
    .unwrap();
    assert_eq!(named.to_string(), "custom(id=40000) [optional]");

    let anonymous = Filter::from_description(FilterDescription {
        filter_id: 40001,
        name: None,
        flags: 0,
        client_data: vec![],
    })
    .unwrap();
    assert_eq!(anonymous.to_string(), "filter(id=40001)");
}

/// The file records this name, so it cannot reach a message unescaped.
#[test]
fn a_recorded_filter_name_cannot_carry_a_control_character() {
    let hostile = Filter::from_description(FilterDescription {
        filter_id: 40000,
        name: Some("evil\u{1b}[31m\nname".into()),
        flags: 0,
        client_data: vec![],
    })
    .unwrap();
    let shown = hostile.to_string();
    assert!(!shown.chars().any(char::is_control), "{shown}");
    assert_eq!(shown, "evil\\u{1b}[31m\\nname(id=40000)");
}

#[rstest::rstest]
#[case::empty(0, 0, false, vec![], 0)]
#[case::one_skipped(1, 1, false, vec![FilterDisposition::Skipped], 0)]
#[case::second_skipped(2, 2, false, vec![FilterDisposition::Applied, FilterDisposition::Skipped], 0)]
#[case::high_bit(2, 0x8000_0002, false, vec![FilterDisposition::Applied, FilterDisposition::Skipped], 0x8000_0000)]
#[case::pipeline_bypassed(2, 0, true, vec![FilterDisposition::PipelineBypassed; 2], 0)]
#[case::pipeline_bypassed_with_mask(2, 3, true, vec![FilterDisposition::PipelineBypassed; 2], 0)]
#[case::full(32, u32::MAX, false, vec![FilterDisposition::Skipped; 32], 0)]
fn a_chunk_retains_its_pipeline_and_interprets_only_its_positions(
    #[case] count: usize,
    #[case] bits: u32,
    #[case] bypassed: bool,
    #[case] expected: Vec<FilterDisposition>,
    #[case] uninterpreted: u32,
) {
    let filters: Arc<[Filter]> = (0..count)
        .map(|index| {
            Filter::from_description(FilterDescription {
                filter_id: 40000 + u16::try_from(index).unwrap(),
                name: Some(format!("custom{index}")),
                flags: H5Z_FLAG_OPTIONAL,
                client_data: vec![index as u32, 17],
            })
            .unwrap()
        })
        .collect();
    let chunk = Chunk::new(
        Arc::clone(&filters),
        &[0],
        PhysicalAddress::new(42),
        16,
        bits,
        bypassed,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&chunk.filters, &filters));
    let view = chunk.filters();
    assert_eq!(chunk.filter_mask().raw_bits(), bits);
    assert_eq!(view.uninterpreted_bits(), uninterpreted);
    assert_eq!(view.bypasses_pipeline(), bypassed);
    assert_eq!(
        view.dispositions()
            .map(|(_, disposition)| disposition)
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(view.filter(count), None);
    assert_eq!(view.filter(32), None);
    assert_eq!(view.filter(usize::MAX), None);
    for (index, (filter, disposition)) in view.dispositions().enumerate() {
        assert_eq!(filter, &filters[index]);
        assert_eq!(view.filter(index), Some((filter, disposition)));
    }
}

#[cfg(feature = "zfp")]
#[test]
fn the_zfp_name_is_reached_through_its_own_identifier() {
    assert_eq!(FilterId::Zfp.name(), Some("zfp"));
}

/// The identifier is labeled, so it cannot read as one of the client-data
/// values it sits beside.
#[test]
fn an_unregistered_filter_keeps_its_id_apart_from_its_client_data() {
    let named = Filter::from_description(FilterDescription {
        filter_id: 40000,
        name: Some("custom".into()),
        flags: 0,
        client_data: vec![7, 8],
    })
    .unwrap();
    assert_eq!(named.to_string(), "custom(id=40000, 7, 8)");
}

#[rstest::rstest]
#[case::rank_0(&[])]
#[case::rank_1(&[8])]
#[case::rank_4(&[1, 2, 3, 4])]
#[case::rank_5(&[1, 2, 3, 4, 5])]
#[case::rank_6(&[10, 20, 30, 40, 50, 60])]
fn chunk_getters_preserve_inline_and_heap_offsets(#[case] offset: &[u64]) {
    let filters: Arc<[Filter]> = Arc::from([Filter::from_description(FilterDescription {
        filter_id: 1,
        name: None,
        flags: 0,
        client_data: vec![6],
    })
    .unwrap()]);
    let chunk = Chunk::new(
        Arc::clone(&filters),
        offset,
        PhysicalAddress::new(0x1000),
        512,
        0x8000_0001,
        false,
    )
    .unwrap();
    assert_eq!(chunk.offset(), offset);
    assert_eq!(chunk.address(), PhysicalAddress::new(0x1000));
    assert_eq!(chunk.storage_size(), 512);
    assert_eq!(chunk.filter_mask().raw_bits(), 0x8000_0001);

    let view = chunk.filters();
    assert_eq!(view, chunk.filters());
    assert_eq!(view.uninterpreted_bits(), 0x8000_0000);
    assert!(!view.bypasses_pipeline());
    assert_eq!(
        view.filter(0),
        Some((&filters[0], FilterDisposition::Skipped))
    );
    assert_eq!(view.filter(1), None);

    let same = Chunk::new(
        Arc::clone(&filters),
        offset,
        PhysicalAddress::new(0x1000),
        512,
        0x8000_0001,
        false,
    )
    .unwrap();
    let different_mask = Chunk::new(
        Arc::clone(&filters),
        offset,
        PhysicalAddress::new(0x1000),
        512,
        0,
        false,
    )
    .unwrap();
    assert_eq!(chunk, same);
    assert_ne!(chunk, different_mask);
    assert_ne!(chunk.filters(), different_mask.filters());
}

#[test]
fn chunk_and_filter_view_getters_are_callable_in_const_context() {
    const fn chunk_address(chunk: &Chunk) -> PhysicalAddress {
        chunk.address()
    }
    const fn chunk_storage_size(chunk: &Chunk) -> u64 {
        chunk.storage_size()
    }
    const fn chunk_filter_mask(chunk: &Chunk) -> hdf5_pure_core::FilterMask {
        chunk.filter_mask()
    }
    const fn view_uninterpreted_bits(view: super::super::ChunkFilterView<'_>) -> u32 {
        view.uninterpreted_bits()
    }
    const fn view_bypasses_pipeline(view: super::super::ChunkFilterView<'_>) -> bool {
        view.bypasses_pipeline()
    }

    let filters: Arc<[Filter]> = Arc::from([]);
    let chunk = Chunk::new(filters, &[0, 4], PhysicalAddress::new(96), 32, 0b100, true).unwrap();
    assert_eq!(chunk_address(&chunk), PhysicalAddress::new(96));
    assert_eq!(chunk_storage_size(&chunk), 32);
    assert_eq!(chunk_filter_mask(&chunk).raw_bits(), 0b100);
    let view = chunk.filters();
    assert_eq!(view_uninterpreted_bits(view), 0b100);
    assert!(view_bypasses_pipeline(view));
}
