#![cfg(feature = "libhdf5")]

use hdf5_pure::{CompoundTypeBuilder, Datatype, FileBuilder, LibVer, VariableLengthType};
use libhdf5::types::{TypeDescriptor, VarLenArray, VarLenAscii};
use rstest::rstest;
use test_util_hdf5::{dataset, global_heap_fixture, session};

#[rstest]
#[case::new_file("built", &["alpha", "", "gamma"])]
#[case::created_in_place("created", &["delta", "epsilon"])]
#[case::overwritten_in_place("overwritten", &["zeta", "", "eta"])]
fn libhdf5_reads_variable_length_ascii_strings(
    #[case] dataset_path: &str,
    #[case] expected: &[&str],
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V18, LibVer::V18);
    builder
        .create_dataset("built")
        .with_vlen_ascii_strings(&["alpha", "", "gamma"]);
    builder
        .create_dataset("overwritten")
        .with_vlen_ascii_strings(&["before"; 3]);
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_dataset("created", |dataset| {
            dataset.with_vlen_ascii_strings(&["delta", "epsilon"]);
        })
        .unwrap();
    file.dataset("overwritten")
        .unwrap()
        .write_staged(|dataset| {
            dataset.with_vlen_ascii_strings(&["zeta", "", "eta"]);
        })
        .unwrap();
    file.close().unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset(dataset_path).unwrap();
    assert_eq!(
        dataset.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::VarLenAscii
    );
    assert_eq!(dataset.shape(), [expected.len()]);
    let values = dataset.read_raw::<VarLenAscii>().unwrap();
    assert_eq!(
        values.iter().map(VarLenAscii::as_str).collect::<Vec<_>>(),
        expected
    );
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
)]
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
