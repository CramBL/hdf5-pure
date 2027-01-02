#![cfg(feature = "libhdf5")]
use hdf5_pure::AttrValue;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;
use test_util_hdf5::global_heap as libhdf5_heap;
use test_util_hdf5::global_heap::STRING_COUNT;
use test_util_hdf5::reader::ReadBackend;

#[rstest]
fn hdf5_pure_reads_the_strings_libhdf5_writes(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
    #[values(0, USERBLOCK)] userblock: u64,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen.h5");
    {
        let file = libhdf5_heap::create_libhdf5_file(&path, sizeof_size, userblock);
        let values: Vec<VarLenUnicode> = libhdf5_heap::strings()
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        for (name, layout) in [
            ("contiguous", CLayout::Contiguous),
            ("chunked", CLayout::Chunked),
            ("compact", CLayout::Compact),
        ] {
            let dataset = file.new_dataset::<VarLenUnicode>().shape([STRING_COUNT]);
            let dataset = if layout == CLayout::Chunked {
                dataset.chunk([STRING_COUNT / 3])
            } else {
                dataset.layout(layout)
            };
            dataset.create(name).unwrap().write(&values).unwrap();
        }
        file.new_attr::<VarLenUnicode>()
            .shape([STRING_COUNT])
            .create("labels")
            .unwrap()
            .write(&values)
            .unwrap();
        file.close().unwrap();
    }

    let file = backend.open(&path).unwrap();
    let read: Vec<(&str, Vec<String>)> = ["contiguous", "chunked", "compact"]
        .into_iter()
        .map(|name| (name, file.dataset(name).unwrap().read_string().unwrap()))
        .collect();
    assert_eq!(
        read,
        ["contiguous", "chunked", "compact"].map(|name| (name, libhdf5_heap::strings()))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["labels"],
        AttrValue::VarLenStringArray(libhdf5_heap::strings())
    );
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
fn a_repack_preserves_the_sequences_libhdf5_writes(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
    #[values(0, USERBLOCK)] userblock: u64,
) {
    use libhdf5::types::VarLenArray;

    #[derive(libhdf5::H5Type, Clone, Debug, PartialEq)]
    #[repr(C)]
    struct Labelled {
        id: i32,
        label: VarLenUnicode,
        samples: [VarLenArray<i32>; 2],
    }

    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("vlen.h5");
    let repacked = dir.path().join("repacked.h5");
    let sequences: Vec<Vec<i32>> = (0..STRING_COUNT as i32)
        .map(|i| (0..i % 5).map(|j| i * 10 + j).collect())
        .collect();
    let labelled: Vec<Labelled> = libhdf5_heap::strings()
        .iter()
        .zip(&sequences)
        .enumerate()
        .map(|(i, (label, sequence))| Labelled {
            id: i as i32,
            label: label.parse().unwrap(),
            samples: [
                VarLenArray::from_slice(sequence),
                VarLenArray::from_slice(&sequence[..sequence.len() / 2]),
            ],
        })
        .collect();
    {
        let file = libhdf5_heap::create_libhdf5_file(&source, sizeof_size, userblock);
        let values: Vec<VarLenArray<i32>> = sequences
            .iter()
            .map(|sequence| VarLenArray::from_slice(sequence))
            .collect();
        file.new_dataset::<VarLenArray<i32>>()
            .shape([STRING_COUNT])
            .create("sequences")
            .unwrap()
            .write(&values)
            .unwrap();
        file.new_dataset::<Labelled>()
            .shape([STRING_COUNT])
            .create("labelled")
            .unwrap()
            .write(&labelled)
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&source, &repacked, &hdf5_pure::RepackOptions::new()).unwrap();

    let file = libhdf5::File::open(&repacked).unwrap();
    let read: Vec<Vec<i32>> = file
        .dataset("sequences")
        .unwrap()
        .read_raw::<VarLenArray<i32>>()
        .unwrap()
        .iter()
        .map(|sequence| sequence.to_vec())
        .collect();
    assert_eq!(read, sequences);
    assert_eq!(
        file.dataset("labelled")
            .unwrap()
            .read_raw::<Labelled>()
            .unwrap(),
        labelled
    );
}

const USERBLOCK: u64 = 512;
