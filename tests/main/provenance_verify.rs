//! Public-API tests for provenance verification (`Dataset::verify_provenance`).
#![cfg(feature = "provenance")]

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::Object;
use hdf5_pure::UserblockSize;
use hdf5_pure::VlenStringReadOptions;
use hdf5_pure::{AttrValue, File, FileBuilder, VerifyResult};
use rstest::rstest;
use sha2::Digest as _;
use sha2::Sha256;
use test_util::attribute::Attribute as RawAttribute;
use test_util::data_layout;
use test_util::dataspace as raw_dataspace;
use test_util::datatype as raw_datatype;
use test_util::image::Image;
use test_util::object_header::{Message, MessageType, v2};
use test_util::variable_length_descriptor::Address as VlAddress;
use test_util_hdf5::file_builder;
use test_util_hdf5::storage;

// The attribute name is an internal constant; mirror it here so the test
// exercises the crate strictly through its public surface.
const ATTR_SHA256: &str = "_provenance_sha256";

#[rstest]
#[case::contiguous_strings(AddressData::ContiguousStrings)]
#[case::chunked_strings(AddressData::ChunkedStrings)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::deflated_strings(AddressData::DeflatedStrings)
)]
#[case::path_references(AddressData::PathReferences)]
#[case::chunked_path_references(AddressData::ChunkedPathReferences)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::shuffled_deflated_strings(AddressData::ShuffledDeflatedStrings)
)]
fn provenance_hashes_final_unfiltered_element_bytes(
    #[case] data: AddressData,
    #[values(false, true)] page: bool,
    #[values(false, true)] dense: bool,
    #[values(UserblockSize::NONE, UserblockSize::try_from(4096).unwrap())] userblock: UserblockSize,
    #[values(Output::Finish, Output::Sink, Output::Write)] output: Output,
) {
    let builder = address_data_builder(data, page, dense, userblock);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("provenance.h5");
    let bytes = match output {
        Output::Finish => builder.finish().unwrap(),
        Output::Sink => {
            let mut bytes = Vec::new();
            builder.finish_to(&mut bytes).unwrap();
            bytes
        }
        Output::Write => {
            builder.write(&path).unwrap();
            std::fs::read(&path).unwrap()
        }
    };
    if userblock != UserblockSize::NONE {
        assert_eq!(&bytes[..10], b"provenance");
    }
    assert_eq!(test_util::fractal_heap::has_fractal_heap(&bytes), dense);
    let file = match output {
        Output::Write => File::open(&path).unwrap(),
        Output::Finish | Output::Sink => File::from_bytes(bytes).unwrap(),
    };
    let dataset = file.dataset("data").unwrap();
    if matches!(
        data,
        AddressData::PathReferences | AddressData::ChunkedPathReferences
    ) {
        let values: Vec<_> = dataset
            .dereference()
            .unwrap()
            .into_iter()
            .map(|object| {
                let Object::Dataset(target) = object else {
                    panic!("expected a dataset target, got {object:?}");
                };
                target.read::<i32>().unwrap()
            })
            .collect();
        assert_eq!(values, [vec![7], vec![7]]);
    } else {
        assert_eq!(
            dataset
                .read_vlen_strings(VlenStringReadOptions::default())
                .unwrap(),
            ["alpha", "beta", "gamma"]
        );
    }
    let attrs = test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap());
    assert_eq!(attrs.len(), if dense { 13 } else { 5 });
    assert_eq!(attrs["note"], AttrValue::VarLenString("preserved".into()));
    assert_eq!(
        attrs["_provenance_creator"],
        AttrValue::String("test-suite".into())
    );
    assert_eq!(
        attrs["_provenance_timestamp"],
        AttrValue::String("2026-10-26T00:00:00Z".into())
    );
    assert_eq!(
        attrs["_provenance_source"],
        AttrValue::String("fixture".into())
    );
    assert_eq!(
        attrs[ATTR_SHA256],
        AttrValue::String(
            Sha256::digest(dataset.read_raw().unwrap())
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        )
    );
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::Ok);
}

fn address_data_builder(
    data: AddressData,
    page: bool,
    dense: bool,
    userblock: UserblockSize,
) -> FileBuilder {
    let mut builder = FileBuilder::new();
    if page {
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    }
    builder.with_userblock(userblock);
    if userblock != UserblockSize::NONE {
        builder.with_userblock_content(b"provenance");
    }
    builder.create_dataset("target").with_data::<i32>(&[7]);
    let dataset = builder.create_dataset("data");
    match data {
        AddressData::ChunkedPathReferences => dataset
            .with_path_references(&["target", "target"])
            .with_chunks(&[1]),
        AddressData::ChunkedStrings => dataset
            .with_vlen_strings(&["alpha", "beta", "gamma"])
            .with_chunks(&[2]),
        AddressData::ContiguousStrings => dataset.with_vlen_strings(&["alpha", "beta", "gamma"]),
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        AddressData::DeflatedStrings => dataset
            .with_vlen_strings(&["alpha", "beta", "gamma"])
            .with_chunks(&[2])
            .with_deflate(DeflateLevel::Six),
        AddressData::PathReferences => dataset.with_path_references(&["target", "target"]),
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        AddressData::ShuffledDeflatedStrings => dataset
            .with_vlen_strings(&["alpha", "beta", "gamma"])
            .with_chunks(&[2])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six),
    }
    .set_attr("note", AttrValue::VarLenString("preserved".into()))
    .with_provenance("test-suite", "2026-10-26T00:00:00Z", Some("fixture"));
    if dense {
        for index in 0..8 {
            dataset.set_attr(&format!("extra{index}"), AttrValue::I32(index));
        }
    }
    builder
}

#[derive(Clone, Copy, Debug)]
enum AddressData {
    ChunkedPathReferences,
    ChunkedStrings,
    ContiguousStrings,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    DeflatedStrings,
    PathReferences,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    ShuffledDeflatedStrings,
}

#[derive(Clone, Copy, Debug)]
enum Output {
    Finish,
    Sink,
    Write,
}

#[rstest]
#[case::empty_dataset(&[])]
#[case::one_empty_string(&[""])]
#[case::three_empty_strings(&["", "", ""])]
fn empty_variable_length_values_verify(
    #[case] values: &[&str],
    #[values(false, true)] page: bool,
    #[values(false, true)] chunked: bool,
) {
    let file = file_builder::build_and_open(|builder| {
        if page {
            builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
        }
        let dataset = builder.create_dataset("data").with_vlen_strings(values);
        if chunked {
            dataset.with_chunks(&[2]);
        }
        dataset.with_provenance("test-suite", "2026-10-26T00:00:00Z", None);
    });
    let dataset = file.dataset("data").unwrap();
    assert_eq!(
        dataset
            .read_vlen_strings(VlenStringReadOptions::default())
            .unwrap(),
        values
    );
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::Ok);
}

#[rstest]
fn provenance_hashes_the_undefined_address_of_a_missing_path(#[values(false, true)] page: bool) {
    let file = file_builder::build_and_open(|builder| {
        if page {
            builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
        }
        builder
            .create_dataset("data")
            .with_path_references(&["missing"])
            .with_provenance("test-suite", "2026-10-26T00:00:00Z", None);
    });
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read_raw().unwrap(), u64::MAX.to_le_bytes());
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::Ok);
    let error = dataset.dereference().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::InvalidObjectReference(u64::MAX));
}

#[test]
fn verify_ok_on_roundtrip() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("sensor")
            .with_data::<f64>(&(0..24).map(f64::from).collect::<Vec<_>>())
            .with_provenance("test-suite", "2026-02-19T12:00:00Z", None);
    });
    let ds = file.dataset("sensor").unwrap();
    assert_eq!(ds.verify_provenance().unwrap(), VerifyResult::Ok);
}

#[test]
fn verify_no_hash_without_provenance() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("plain")
            .with_data::<f64>(&[1.0, 2.0]);
    });
    let ds = file.dataset("plain").unwrap();
    assert_eq!(ds.verify_provenance().unwrap(), VerifyResult::NoHash);
}

#[test]
fn verification_without_a_hash_returns_no_hash_for_external_storage() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("data").with_data(&[1i32, 2]);
    let mut bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let address = storage::root_object_address(&file, &bytes, "data");
    v2::replace_record(
        &mut bytes,
        usize::try_from(address.get()).unwrap(),
        MessageType::FILL_VALUE,
        Message::new(MessageType::EXTERNAL_DATA_FILES, &[0; 2]),
    );
    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("data").unwrap();
    let error = dataset.read_raw().unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::UnsupportedExternalStorage)
        ),
        "{error:?}"
    );
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::NoHash);
}

#[test]
fn verify_mismatch_on_wrong_stored_hash() {
    // Store a deliberately bogus hash directly (rather than via
    // `with_provenance`, which would compute the correct one) so the recomputed
    // digest is guaranteed to differ.
    let bogus = "0".repeat(64);
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<f64>(&[1.0, 2.0, 3.0])
            .set_attr(ATTR_SHA256, AttrValue::String(bogus.clone()));
    });
    let ds = file.dataset("data").unwrap();
    let result = ds.verify_provenance().unwrap();
    let VerifyResult::Mismatch { stored, computed } = result else {
        panic!("expected Mismatch, got {result:?}");
    };
    assert_eq!(stored, bogus);
    assert_ne!(computed, bogus);
    assert_eq!(computed.len(), 64);
}

#[rstest]
#[case::undecodable_value(
    undefined_heap_vlen_string_attribute("unrelated"),
    Error::AttributeDecode {
        name: "unrelated".into(),
        source: FormatError::VlDataError(
            "non-empty VL element has an undefined heap address".into(),
        ),
    }
)]
#[case::malformed_message(
    RawAttribute::new("unrelated", &[0xff; 8], &raw_dataspace::scalar(), &[]).build(),
    Error::Format(FormatError::InvalidDatatypeMessageVersion(0x0f))
)]
fn verify_provenance_ignores_unrelated_damaged_attribute(
    #[case] unrelated_attr: Vec<u8>,
    #[case] expected_attrs_error: Error,
) {
    let data = 1_f64.to_le_bytes();
    let digest: String = Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let hash_attr = RawAttribute::new(
        ATTR_SHA256,
        &raw_datatype::fixed_string(64),
        &raw_dataspace::scalar(),
        digest.as_bytes(),
    )
    .build();
    let image = dataset_image_with_raw_attributes(&data, &[unrelated_attr, hash_attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    assert_attribute_error(
        &dataset
            .attrs()
            .and_then(test_util_hdf5::attr::collect_attrs)
            .unwrap_err(),
        &expected_attrs_error,
    );
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::Ok);
}

#[test]
fn verify_provenance_returns_no_hash_with_unrelated_undecodable_attribute() {
    let data = 1_f64.to_le_bytes();
    let unrelated_attr = undefined_heap_vlen_string_attribute("unrelated");
    let image = dataset_image_with_raw_attributes(&data, &[unrelated_attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    assert_attribute_error(
        &dataset
            .attrs()
            .and_then(test_util_hdf5::attr::collect_attrs)
            .unwrap_err(),
        &Error::AttributeDecode {
            name: "unrelated".into(),
            source: FormatError::VlDataError(
                "non-empty VL element has an undefined heap address".into(),
            ),
        },
    );
    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::NoHash);
}

#[test]
fn verify_provenance_returns_mismatch_with_unrelated_undecodable_attribute() {
    let data = 1_f64.to_le_bytes();
    let expected: String = Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let wrong_hash = "0".repeat(64);
    let unrelated_attr = undefined_heap_vlen_string_attribute("unrelated");
    let hash_attr = RawAttribute::new(
        ATTR_SHA256,
        &raw_datatype::fixed_string(64),
        &raw_dataspace::scalar(),
        wrong_hash.as_bytes(),
    )
    .build();
    let image = dataset_image_with_raw_attributes(&data, &[unrelated_attr, hash_attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    assert_attribute_error(
        &dataset
            .attrs()
            .and_then(test_util_hdf5::attr::collect_attrs)
            .unwrap_err(),
        &Error::AttributeDecode {
            name: "unrelated".into(),
            source: FormatError::VlDataError(
                "non-empty VL element has an undefined heap address".into(),
            ),
        },
    );
    assert_eq!(
        dataset.verify_provenance().unwrap(),
        VerifyResult::Mismatch {
            stored: wrong_hash,
            computed: expected,
        }
    );
}

#[rstest]
#[case::numeric(raw_datatype::f64_le(), &1_f64.to_le_bytes())]
#[case::unsupported_opaque(
    raw_datatype::header(raw_datatype::Class::OPAQUE, 1, [0, 0, 0], 4),
    &[1, 2, 3, 4]
)]
fn verify_provenance_returns_no_hash_for_non_string_provenance_attribute(
    #[case] datatype: Vec<u8>,
    #[case] raw_value: &[u8],
) {
    let data = 1_f64.to_le_bytes();
    let attr =
        RawAttribute::new(ATTR_SHA256, &datatype, &raw_dataspace::scalar(), raw_value).build();
    let image = dataset_image_with_raw_attributes(&data, &[attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    assert_eq!(dataset.verify_provenance().unwrap(), VerifyResult::NoHash);
}

#[test]
fn verify_provenance_rejects_undecodable_provenance_attribute_value() {
    let data = 1_f64.to_le_bytes();
    let attr = undefined_heap_vlen_string_attribute(ATTR_SHA256);
    let image = dataset_image_with_raw_attributes(&data, &[attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    let error = dataset.verify_provenance().unwrap_err();
    let Error::AttributeDecode { name, source } = &error else {
        panic!("expected AttributeDecode, got {error:?}");
    };
    assert_eq!(name, ATTR_SHA256);
    assert_eq!(
        source,
        &FormatError::VlDataError("non-empty VL element has an undefined heap address".into())
    );
}

#[test]
fn verify_provenance_rejects_malformed_provenance_attribute_message() {
    let data = 1_f64.to_le_bytes();
    let attr = RawAttribute::new(ATTR_SHA256, &[0xff; 8], &raw_dataspace::scalar(), &[]).build();
    let image = dataset_image_with_raw_attributes(&data, &[attr]);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("data").unwrap();

    let error = dataset.verify_provenance().unwrap_err();
    let Error::Format(source) = &error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(source, &FormatError::InvalidDatatypeMessageVersion(0x0f));
}

fn undefined_heap_vlen_string_attribute(name: &str) -> Vec<u8> {
    let vlen_string =
        raw_datatype::variable_length(1, [0x01, 0x00, 0x00], 16, &raw_datatype::fixed_string(1));
    RawAttribute::new(
        name,
        &vlen_string,
        &raw_dataspace::scalar(),
        &VlAddress::Eight(u64::MAX).descriptor(1, 1),
    )
    .build()
}

#[track_caller]
fn assert_attribute_error(actual: &Error, expected: &Error) {
    match (actual, expected) {
        (
            Error::AttributeDecode {
                name: actual_name,
                source: actual_source,
            },
            Error::AttributeDecode {
                name: expected_name,
                source: expected_source,
            },
        ) => {
            assert_eq!(actual_name, expected_name);
            assert_eq!(actual_source, expected_source);
        }
        (Error::Format(actual_source), Error::Format(expected_source)) => {
            assert_eq!(actual_source, expected_source);
        }
        _ => panic!("expected {expected:?}, got {actual:?}"),
    }
}

fn dataset_image_with_raw_attributes(data_bytes: &[u8], raw_attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut messages = vec![
        Message::new(MessageType::DATATYPE, &raw_datatype::f64_le()),
        Message::new(MessageType::DATASPACE, &raw_dataspace::scalar()),
        Message::new(MessageType::DATA_LAYOUT, &data_layout::compact(data_bytes)),
    ];
    messages.extend(
        raw_attrs
            .iter()
            .map(|body| Message::new(MessageType::ATTRIBUTE, body)),
    );
    Image::starting_with(&[0; 48]).build_with_dataset("data", messages)
}
