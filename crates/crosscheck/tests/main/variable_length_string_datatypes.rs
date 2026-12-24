#![cfg(feature = "libhdf5")]

use hdf5_pure::{CompoundTypeBuilder, Datatype, File, FileBuilder, LibVer, VariableLengthType};
use libhdf5::types::{TypeDescriptor, VarLenArray, VarLenAscii};
use test_util_hdf5::{dataset, global_heap_fixture};

#[test]
fn libhdf5_reads_variable_length_ascii_strings() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V18, LibVer::V18);
    builder
        .create_dataset("built")
        .with_vlen_strings(&["alpha", "", "gamma"])
        .with_dtype(global_heap_fixture::vlen_string());
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_dataset("edited", |dataset| {
            dataset
                .with_vlen_strings(&["delta", "epsilon"])
                .with_dtype(global_heap_fixture::vlen_string());
        })
        .unwrap();
    file.close().unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let built = file.dataset("built").unwrap();
    assert_eq!(
        built.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::VarLenAscii
    );
    assert_eq!(
        built.read_raw::<VarLenAscii>().unwrap(),
        ["alpha", "", "gamma"].map(|value| VarLenAscii::from_ascii(value).unwrap())
    );
    let edited = file.dataset("edited").unwrap();
    assert_eq!(
        edited.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::VarLenAscii
    );
    assert_eq!(
        edited.read_raw::<VarLenAscii>().unwrap(),
        ["delta", "epsilon"].map(|value| VarLenAscii::from_ascii(value).unwrap())
    );
}

#[test]
fn libhdf5_reads_variable_length_strings_stored_in_other_datatypes() {
    #[derive(libhdf5::H5Type, Clone, Debug, PartialEq)]
    #[repr(C)]
    struct Pair {
        first: VarLenAscii,
        second: VarLenAscii,
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V18, LibVer::V18);
    builder
        .create_dataset("arrays")
        .with_vlen_strings(&["alpha", "beta"])
        .with_shape(&[1])
        .with_dtype(global_heap_fixture::array_of(
            global_heap_fixture::vlen_string(),
        ));
    builder
        .create_dataset("compounds")
        .with_vlen_strings(&["gamma", "delta"])
        .with_shape(&[1])
        .with_dtype(
            CompoundTypeBuilder::new()
                .field("first", global_heap_fixture::vlen_string())
                .field("second", global_heap_fixture::vlen_string())
                .build()
                .unwrap()
                .into(),
        );
    builder
        .create_dataset("byte_sequences")
        .with_vlen_strings(&["epsilon", "zeta"])
        .with_dtype(Datatype::VariableLength(VariableLengthType::sequence(
            Datatype::u8(),
        )));
    builder.write(&path).unwrap();

    assert_eq!(
        dataset::read_libhdf5::<[VarLenAscii; 2]>(&path, "arrays"),
        [["alpha", "beta"].map(|value| VarLenAscii::from_ascii(value).unwrap())]
    );
    assert_eq!(
        dataset::read_libhdf5::<Pair>(&path, "compounds"),
        [Pair {
            first: VarLenAscii::from_ascii("gamma").unwrap(),
            second: VarLenAscii::from_ascii("delta").unwrap(),
        }]
    );
    assert_eq!(
        dataset::read_libhdf5::<VarLenArray<u8>>(&path, "byte_sequences"),
        [
            VarLenArray::from_slice(b"epsilon"),
            VarLenArray::from_slice(b"zeta"),
        ]
    );
}
