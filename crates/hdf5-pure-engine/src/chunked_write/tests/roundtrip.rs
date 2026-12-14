use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::RelativeAddressExt;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::RawReadSpec;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::Dataspace;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::FilterPipeline;

use super::super::ChunkOptions;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use super::super::FilterKind;
use super::support;
use crate::chunk_cache::ChunkCache;
use crate::chunked_read;
use crate::chunked_write;
use crate::file_writer;
use crate::source;

#[test]
fn roundtrip_1d_single_chunk_no_compression() {
    let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let options = ChunkOptions {
        chunk_dims: Some(vec![10]),
        ..Default::default()
    };
    let result = roundtrip_chunked(&values, &[10], &[10], &options);
    assert_eq!(result, values);
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn roundtrip_1d_single_chunk_deflate() {
    let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let options = support::chunked(&[100], &[FilterKind::Deflate(DeflateLevel::Six)]);
    let result = roundtrip_chunked(&values, &[100], &[100], &options);
    assert_eq!(result, values);
}

#[test]
fn roundtrip_1d_multi_chunk_no_compression() {
    let values: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let options = ChunkOptions {
        chunk_dims: Some(vec![8]),
        ..Default::default()
    };
    let result = roundtrip_chunked(&values, &[20], &[8], &options);
    assert_eq!(result, values);
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn roundtrip_1d_multi_chunk_deflate() {
    let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let options = support::chunked(&[20], &[FilterKind::Deflate(DeflateLevel::Six)]);
    let result = roundtrip_chunked(&values, &[100], &[20], &options);
    assert_eq!(result, values);
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn roundtrip_1d_shuffle_deflate() {
    let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let options = support::chunked(
        &[50],
        &[FilterKind::Shuffle, FilterKind::Deflate(DeflateLevel::Six)],
    );
    let result = roundtrip_chunked(&values, &[100], &[50], &options);
    assert_eq!(result, values);
}

#[test]
fn roundtrip_2d_chunks() {
    // 6x4 dataset, 3x2 chunks
    let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let options = ChunkOptions {
        chunk_dims: Some(vec![3, 2]),
        ..Default::default()
    };
    let result = roundtrip_chunked(&values, &[6, 4], &[3, 2], &options);
    assert_eq!(result, values);
}

#[test]
fn ea_roundtrip_1d_inline_only() {
    let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let result = roundtrip_ea(&values, &[10], &[10], &[MaxExtent::Unlimited]);
    assert_eq!(result, values);
}

#[test]
fn ea_roundtrip_1d_multi_chunks() {
    let values: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let result = roundtrip_ea(&values, &[20], &[5], &[MaxExtent::Unlimited]);
    assert_eq!(result, values);
}

#[test]
fn ea_roundtrip_1d_many_chunks() {
    let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let result = roundtrip_ea(&values, &[100], &[10], &[MaxExtent::Unlimited]);
    assert_eq!(result, values);
}

// One element per chunk exercises inline, direct-block, and super-block storage.
#[test]
fn ea_roundtrip_super_block_sizes() {
    for &n in &[245u64, 300, 2000, 50000] {
        let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let result = roundtrip_ea(&values, &[n], &[1], &[MaxExtent::Unlimited]);
        assert_eq!(result.len(), n as usize, "length mismatch at n={n}");
        assert_eq!(result, values, "data mismatch at n={n}");
    }
}

// Paging starts at slot 131060: 4 inline, 240 direct, and super blocks 4 through 12.
// Super block 13 uses data blocks larger than 1024 elements.
#[test]
fn ea_roundtrip_paged_data_blocks() {
    let n: u64 = 132_000;
    let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let result = roundtrip_ea(&values, &[n], &[1], &[MaxExtent::Unlimited]);
    assert_eq!(result.len(), n as usize);
    assert_eq!(result, values);
}

/// Assembles encoded chunks and decodes them with [`chunked_read::read_chunked_data_cached`].
fn roundtrip_chunked(
    values: &[f64],
    shape: &[u64],
    chunk_dims: &[u64],
    options: &ChunkOptions,
) -> Vec<f64> {
    let raw = support::f64_to_bytes(values);
    let data_address = RelativeAddress::new(0x1000);
    let ctx = support::basic_chunk_context(chunk_dims, 8);
    let result = chunked_write::build_chunked_data_at_ext(
        &raw,
        shape,
        ctx,
        options,
        data_address,
        None,
        FillPattern::ZERO,
    )
    .unwrap();

    let file_size = data_address.get() as usize + result.data_bytes.len();
    let mut file_data = vec![0u8; file_size];
    file_data[data_address.get() as usize..].copy_from_slice(&result.data_bytes);

    let layout = DataLayout::decode_frame(&result.layout_message, file_writer::WIDTHS)
        .unwrap()
        .into_layout();
    let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
    let datatype = support::make_f64_type();

    let pipeline = result
        .pipeline_message
        .as_ref()
        .map(|pm| FilterPipeline::decode_frame(pm, ()).unwrap());

    let output = chunked_read::read_chunked_data_cached(
        source::zero_base_bytes(&file_data),
        RawReadSpec::parse(
            &layout,
            &dataspace,
            &datatype,
            pipeline.as_ref(),
            FillPattern::ZERO,
        )
        .unwrap(),
        file_writer::WIDTHS,
        &ChunkCache::new(),
    )
    .unwrap();

    support::bytes_to_f64(&output)
}

/// Assembles and decodes an extensible-array chunk index.
fn roundtrip_ea(
    values: &[f64],
    shape: &[u64],
    chunk_dims: &[u64],
    maxshape: &[MaxExtent],
) -> Vec<f64> {
    let raw = support::f64_to_bytes(values);
    let data_address = RelativeAddress::new(0x1000);
    let options = ChunkOptions {
        chunk_dims: Some(chunk_dims.to_vec()),
        ..Default::default()
    };
    let ctx = support::basic_chunk_context(chunk_dims, 8);
    let result = chunked_write::build_chunked_data_at_ext(
        &raw,
        shape,
        ctx,
        &options,
        data_address,
        Some(maxshape),
        FillPattern::ZERO,
    )
    .unwrap();

    let file_size = data_address.get() as usize + result.data_bytes.len();
    let mut file_data = vec![0u8; file_size];
    file_data[data_address.get() as usize..].copy_from_slice(&result.data_bytes);

    let layout = DataLayout::decode_frame(&result.layout_message, file_writer::WIDTHS)
        .unwrap()
        .into_layout();
    assert!(
        matches!(
            &layout,
            DataLayout::Chunked {
                index: ChunkIndexLayout::ExtensibleArray { .. },
                ..
            }
        ),
        "{layout:?}"
    );

    let dataspace = Dataspace::simple(shape.to_vec(), Some(maxshape.to_vec())).unwrap();
    let datatype = support::make_f64_type();

    let output = chunked_read::read_chunked_data_cached(
        source::zero_base_bytes(&file_data),
        RawReadSpec::plain(&layout, &dataspace, &datatype),
        file_writer::WIDTHS,
        &ChunkCache::new(),
    )
    .unwrap();

    support::bytes_to_f64(&output)
}
