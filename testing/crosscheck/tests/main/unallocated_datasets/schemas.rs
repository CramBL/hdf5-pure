use hdf5_pure::Datatype;
use hdf5_pure::{DatasetBuilder, DeflateLevel, File, MaxExtent};
use libhdf5::Extent;
use libhdf5::datatype::ByteOrder as CByteOrder;
use libhdf5::filters::Filter;
use libhdf5::plist::dataset_create::Layout;
use rstest::rstest;
use test_util_hdf5::dataset::DatasetWriter;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;

use super::support;

#[rstest]
#[case::contiguous(false, false, false, &[3, 4])]
#[case::chunked(true, false, false, &[3, 4])]
#[case::filtered(true, true, false, &[3, 4])]
#[case::extensible(true, false, true, &[3, 4])]
#[case::empty_extensible(true, false, true, &[0, 4])]
#[case::empty_filtered_extensible(true, true, true, &[0, 4])]
fn schemas_match_reference_unallocated_storage(
    #[case] chunked: bool,
    #[case] filtered: bool,
    #[case] extensible: bool,
    #[case] shape: &[usize],
    #[values(None, Some(-7_i32))] fill: Option<i32>,
    #[values(
        DatasetWriter::Buffered,
        DatasetWriter::Streaming,
        DatasetWriter::Staged
    )]
    creation: DatasetWriter,
    #[values(ByteOrder::BigEndian, ByteOrder::LittleEndian)] reference_order: ByteOrder,
) {
    let directory = tempfile::tempdir().unwrap();
    let reference_path = directory.path().join("reference.h5");
    let pure_path = directory.path().join("pure.h5");
    {
        let reference = file::libhdf5_create_v110(&reference_path);
        let datatype = reference_order.i32_datatype();
        let mut schema = reference.new_dataset_builder().empty_as(&datatype);
        if let Some(fill) = fill {
            schema = schema.fill_value(fill);
        }
        if chunked {
            schema = schema.chunk((2, 2));
        }
        if filtered {
            schema = schema.shuffle().deflate(6);
        }
        let dataset = if extensible {
            schema
                .shape((Extent::resizable(shape[0]), Extent::fixed(shape[1])))
                .create("schema")
        } else {
            schema.shape((shape[0], shape[1])).create("schema")
        }
        .unwrap();
        assert_eq!(dataset.storage_size(), 0);
        drop(dataset);
        reference.close().unwrap();
    }
    let configure = |schema: &mut DatasetBuilder| {
        schema.with_unallocated_storage(
            Datatype::i32(),
            &shape
                .iter()
                .map(|&dimension| u64::try_from(dimension).unwrap())
                .collect::<Vec<_>>(),
        );
        if let Some(fill) = fill {
            schema.with_fill_value(fill);
        }
        if chunked {
            schema.with_chunks(&[2, 2]);
        }
        if filtered {
            schema.with_shuffle().with_deflate(DeflateLevel::Six);
        }
        if extensible {
            schema.with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()]);
        }
    };
    creation.create(&pure_path, "schema", configure);
    if shape.contains(&0) {
        support::assert_deferred_layout(&reference_path, "schema");
        support::assert_deferred_layout(&pure_path, "schema");
    }
    let reference = libhdf5::File::open(&reference_path)
        .unwrap()
        .dataset("schema")
        .unwrap();
    let dataset = libhdf5::File::open(&pure_path)
        .unwrap()
        .dataset("schema")
        .unwrap();
    assert_eq!(reference.shape(), shape);
    assert_eq!(dataset.shape(), shape);
    let reference_datatype = reference.dtype().unwrap();
    let datatype = dataset.dtype().unwrap();
    assert_eq!(
        reference_datatype.byte_order(),
        match reference_order {
            ByteOrder::BigEndian => CByteOrder::BigEndian,
            ByteOrder::LittleEndian => CByteOrder::LittleEndian,
        }
    );
    assert_eq!(datatype.byte_order(), CByteOrder::LittleEndian);
    assert_eq!(reference_datatype, reference_order.i32_datatype());
    assert_eq!(datatype, ByteOrder::LittleEndian.i32_datatype());
    assert_eq!(
        reference.read_raw::<i32>().unwrap(),
        vec![fill.unwrap_or(0); shape.iter().product()]
    );
    assert_eq!(
        dataset.read_raw::<i32>().unwrap(),
        vec![fill.unwrap_or(0); shape.iter().product()]
    );
    assert_eq!(reference.storage_size(), 0);
    assert_eq!(dataset.storage_size(), 0);
    assert_eq!(dataset.offset(), None);
    assert_eq!(
        dataset.layout(),
        if chunked {
            Layout::Chunked
        } else {
            Layout::Contiguous
        }
    );
    assert_eq!(dataset.chunk(), chunked.then(|| vec![2, 2]));
    assert_eq!(
        dataset.space().unwrap().maxdims(),
        if extensible {
            vec![None, Some(4)]
        } else {
            vec![Some(3), Some(4)]
        }
    );
    assert_eq!(
        dataset.dcpl().unwrap().get_fill_value_as::<i32>().unwrap(),
        Some(fill.unwrap_or(0))
    );
    assert_eq!(
        dataset.filters(),
        if filtered {
            vec![Filter::Shuffle, Filter::Deflate(6)]
        } else {
            vec![]
        }
    );
    assert_eq!(
        File::open(&reference_path)
            .unwrap()
            .dataset("schema")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![fill.unwrap_or(0); shape.iter().product()]
    );
    assert_eq!(
        File::open(&pure_path)
            .unwrap()
            .dataset("schema")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![fill.unwrap_or(0); shape.iter().product()]
    );
}

#[rstest]
fn schemas_preserve_the_largest_version_four_chunk(
    #[values(
        DatasetWriter::Buffered,
        DatasetWriter::Streaming,
        DatasetWriter::Staged
    )]
    creation: DatasetWriter,
) {
    let directory = tempfile::tempdir().unwrap();
    let reference_path = directory.path().join("reference.h5");
    let pure_path = directory.path().join("pure.h5");
    let chunk_len = usize::try_from(u32::MAX).unwrap();
    {
        let reference = file::libhdf5_create_v110(&reference_path);
        reference
            .new_dataset::<u8>()
            .shape((Extent::resizable(1),))
            .chunk((chunk_len,))
            .fill_value(42_u8)
            .create("schema")
            .unwrap();
        reference.close().unwrap();
    }
    creation.create(&pure_path, "schema", |schema| {
        schema
            .with_unallocated_storage(Datatype::u8(), &[1])
            .with_chunks(&[u64::from(u32::MAX)])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_fill_value(42_u8);
    });
    let reference = libhdf5::File::open(&reference_path)
        .unwrap()
        .dataset("schema")
        .unwrap();
    let dataset = libhdf5::File::open(&pure_path)
        .unwrap()
        .dataset("schema")
        .unwrap();
    assert_eq!(reference.chunk(), Some(vec![chunk_len]));
    assert_eq!(dataset.chunk(), reference.chunk());
    assert_eq!(reference.storage_size(), 0);
    assert_eq!(dataset.storage_size(), 0);
    assert_eq!(dataset.shape(), reference.shape());
    assert_eq!(
        File::open(&reference_path)
            .unwrap()
            .dataset("schema")
            .unwrap()
            .chunk_shape()
            .unwrap(),
        Some(vec![u64::from(u32::MAX)])
    );
    assert_eq!(
        File::open(&pure_path)
            .unwrap()
            .dataset("schema")
            .unwrap()
            .chunk_shape()
            .unwrap(),
        Some(vec![u64::from(u32::MAX)])
    );
}
