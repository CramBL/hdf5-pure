use core::num::NonZeroU32;

#[expect(
    deprecated,
    reason = "verifies deprecated DType::Compound preserves non-UTF-8 member names"
)]
use hdf5_pure::DType;
use hdf5_pure::DatatypeMemberName;
use hdf5_pure::DeflateLevel;
use hdf5_pure::FixedAscii;
use hdf5_pure::H5Compound;
use hdf5_pure::H5CompoundField;
use hdf5_pure::OpaqueType;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    AttrValue, CompoundType, CompoundTypeBuilder, DatasetBuilder, Datatype, Error, File,
    FileBuilder, FormatError, MaxExtent, NumericKind, ReferenceKind,
};
use test_util_hdf5::dataset::InvalidGeometryCase;
use test_util_hdf5::{dataset, file_builder, fixtures, session};

#[test]
fn roundtrip_f64_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0])
            .with_shape(&[4]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![4]);
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::F64)
    );
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn roundtrip_i32_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("values")
            .with_data::<i32>(&[10, 20, 30]);
    });
    let ds = file.dataset("values").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::I32)
    );
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30]);
}

#[test]
fn roundtrip_u8_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("bytes")
            .with_data::<u8>(&[0xFF, 0x00, 0xAB]);
    });
    let ds = file.dataset("bytes").unwrap();
    assert_eq!(ds.datatype().unwrap().numeric_kind(), Some(NumericKind::U8));
}

#[test]
fn roundtrip_with_attributes() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr("version", AttrValue::I64(2));
        builder
            .create_dataset("data")
            .with_data::<f64>(&[42.0])
            .set_attr("unit", AttrValue::String("m/s".into()));
    });

    let root_attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert_eq!(root_attrs.get("version"), Some(&AttrValue::I64(2)));

    let ds = file.dataset("data").unwrap();
    let ds_attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(ds_attrs.get("unit"), Some(&AttrValue::String("m/s".into())));
}

#[test]
fn roundtrip_group_with_dataset() {
    let file = file_builder::build_and_open(|builder| {
        let grp = builder.create_group("sensors");
        grp.create_dataset("temperature")
            .with_data::<f64>(&[20.5, 21.0, 22.3]);
        grp.set_attr("location", AttrValue::String("lab".into()));
    });
    let grp = file.group("sensors").unwrap();
    let datasets = grp.datasets().unwrap();
    assert_eq!(datasets, vec!["temperature"]);

    let ds = file.dataset("sensors/temperature").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![20.5, 21.0, 22.3]);

    let grp_attrs = test_util_hdf5::attr::attrs_map(grp.attrs().unwrap());
    assert_eq!(
        grp_attrs.get("location"),
        Some(&AttrValue::String("lab".into()))
    );
}

#[test]
fn roundtrip_multiple_datasets() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("x")
            .with_data::<f64>(&[1.0, 2.0, 3.0]);
        builder
            .create_dataset("y")
            .with_data::<f64>(&[4.0, 5.0, 6.0]);
        builder.create_dataset("z").with_data::<i32>(&[7, 8, 9]);
    });
    assert_eq!(
        file.dataset("x").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        file.dataset("y").unwrap().read::<f64>().unwrap(),
        vec![4.0, 5.0, 6.0]
    );
    assert_eq!(
        file.dataset("z").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9]
    );
}

#[test]
fn roundtrip_write_to_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.h5");

    let mut builder = FileBuilder::new();
    builder.create_dataset("data").with_data::<f64>(&[1.0, 2.0]);
    builder.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("data").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
}

#[test]
fn roundtrip_i8_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i8>(&[-128, -1, 0, 1, 127]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.datatype().unwrap().numeric_kind(), Some(NumericKind::I8));
    assert_eq!(ds.read::<i8>().unwrap(), vec![-128, -1, 0, 1, 127]);
}

#[test]
fn roundtrip_i16_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i16>(&[-32768, -1, 0, 1, 32767]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::I16)
    );
    assert_eq!(ds.read::<i16>().unwrap(), vec![-32768, -1, 0, 1, 32767]);
}

#[test]
fn roundtrip_u16_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<u16>(&[0, 1, 1000, 65535]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::U16)
    );
    assert_eq!(ds.read::<u16>().unwrap(), vec![0, 1, 1000, 65535]);
}

#[test]
fn roundtrip_u32_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<u32>(&[0, 1, 1_000_000, u32::MAX]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::U32)
    );
    assert_eq!(ds.read::<u32>().unwrap(), vec![0, 1, 1_000_000, u32::MAX]);
}

#[test]
fn roundtrip_u64_dataset() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<u64>(&[0, 1, u64::MAX]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::U64)
    );
    assert_eq!(ds.read::<u64>().unwrap(), vec![0, 1, u64::MAX]);
}

#[test]
fn compound_dataset_preserves_byte_names_in_dtype() {
    let datatype: Datatype = CompoundTypeBuilder::new()
        .u8_field(b"\xff")
        .u8_field(b"\xfe")
        .u16_field("\u{fffd}")
        .build()
        .unwrap()
        .into();
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("values")
            .with_compound_data(datatype.clone(), vec![1, 2, 3, 4], 1);
    });
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    #[expect(
        deprecated,
        reason = "verifies deprecated Dataset::dtype preserves non-UTF-8 compound member names"
    )]
    {
        let dtype = dataset.dtype().unwrap();
        assert_eq!(
            dtype,
            DType::Compound(vec![
                (DatatypeMemberName::from(c"\xff"), DType::U8),
                (DatatypeMemberName::from(c"\xfe"), DType::U8),
                (DatatypeMemberName::from(c"\u{fffd}"), DType::U16),
            ])
        );
        assert_eq!(
            dtype.to_string(),
            "compound{\\xff: u8, \\xfe: u8, \u{fffd}: u16}"
        );
    }
}

#[test]
fn packed_compound_builder_rejects_nul_in_a_field_name() {
    assert_eq!(
        CompoundTypeBuilder::new()
            .u8_field(b"\xff\0")
            .build()
            .unwrap_err(),
        FormatError::DatatypeMemberNameContainsNul { index: 1 }
    );
}

#[test]
fn explicit_compound_builder_rejects_nul_in_a_field_name() {
    assert_eq!(
        CompoundTypeBuilder::with_size(const { NonZeroU32::new(1).unwrap() })
            .u8_field(b"\xff\0", 0)
            .build()
            .unwrap_err(),
        FormatError::DatatypeMemberNameContainsNul { index: 1 }
    );
}

#[test]
fn roundtrip_compound_complex64() {
    let complex_type = CompoundTypeBuilder::new()
        .f64_field("real")
        .f64_field("imag")
        .build()
        .unwrap()
        .into();

    let values: Vec<(f64, f64)> = vec![(1.0, 2.0), (3.0, 4.0)];
    let mut raw = Vec::new();
    for (r, i) in &values {
        raw.extend_from_slice(&r.to_le_bytes());
        raw.extend_from_slice(&i.to_le_bytes());
    }

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("complex")
            .with_compound_data(complex_type, raw, 2);
    });
    let ds = file.dataset("complex").unwrap();
    let datatype = ds.datatype().unwrap();
    let Datatype::Compound(compound) = datatype else {
        panic!("expected compound, got {datatype}");
    };
    let members = compound.members();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].name().as_bytes(), b"real");
    assert_eq!(members[1].name().as_bytes(), b"imag");
}

#[test]
fn roundtrip_compound_tuple_field_wise() {
    let values = [(-5i8, 10u64, 1.25f32), (7i8, u64::MAX, -3.5f32)];

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("tuples")
            .with_compound_values(&values);
    });
    let ds = file.dataset("tuples").unwrap();
    assert_eq!(ds.read_compound::<(i8, u64, f32)>().unwrap(), values);
    assert_eq!(ds.read_raw().unwrap().len(), values.len() * 13);

    let datatype = ds.datatype().unwrap();
    let Datatype::Compound(compound) = datatype else {
        panic!("expected compound, got {datatype:?}");
    };
    assert_eq!(compound.size().get(), 13);
    assert_eq!(
        compound
            .members()
            .iter()
            .map(|member| (member.name().as_str().unwrap(), member.byte_offset()))
            .collect::<Vec<_>>(),
        vec![("0", 0), ("1", 1), ("2", 9)]
    );
}

#[test]
fn padded_compound_decodes_without_using_tuple_layout() {
    let datatype = CompoundTypeBuilder::with_size(const { NonZeroU32::new(24).unwrap() })
        .i8_field("0", 0)
        .u64_field("1", 8)
        .f32_field("2", 16)
        .build()
        .unwrap()
        .into();

    let values = [(-3i8, 42u64, 1.5f32), (9, u64::MAX, -2.25)];
    let mut raw = vec![0u8; values.len() * 24];
    for (index, (a, b, c)) in values.iter().copied().enumerate() {
        let record = &mut raw[index * 24..(index + 1) * 24];
        record[0] = a as u8;
        record[8..16].copy_from_slice(&b.to_le_bytes());
        record[16..20].copy_from_slice(&c.to_le_bytes());
    }

    let file = file_builder::build_and_open(|builder| {
        builder.create_dataset("padded").with_compound_data(
            datatype,
            raw.clone(),
            values.len() as u64,
        );
    });
    let ds = file.dataset("padded").unwrap();
    assert_eq!(ds.read_raw().unwrap(), raw);
    assert_eq!(ds.read_compound::<(i8, u64, f32)>().unwrap(), values);
}

#[test]
fn nested_compound_tuple_roundtrip() {
    let values = [((-2i8, 99u64), 3.25f32), ((7, 11), -0.5)];

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("nested")
            .with_compound_values(&values);
    });
    let ds = file.dataset("nested").unwrap();
    assert_eq!(ds.read_compound::<((i8, u64), f32)>().unwrap(), values);
}

#[test]
fn compound_dataset_with_fixed_ascii_field_roundtrips() {
    let values = [
        (FixedAscii::<8>::new("alpha").unwrap(), 1.5f64),
        (FixedAscii::<8>::new("").unwrap(), -2.25f64),
        (FixedAscii::<8>::new("12345678").unwrap(), 0.0f64),
    ];

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("labels")
            .with_compound_values(&values);
    });
    let ds = file.dataset("labels").unwrap();
    assert_eq!(ds.read_compound::<(FixedAscii<8>, f64)>().unwrap(), values);
}

#[test]
fn compound_dataset_with_array_and_fixed_ascii_array_fields_roundtrips() {
    type Record = ([i32; 3], [[f32; 2]; 3], [FixedAscii<4>; 2]);
    let values: [Record; 2] = [
        (
            [1, -2, 3],
            [[1.0, 2.0], [-3.5, 4.25], [0.0, 5.5]],
            [
                FixedAscii::<4>::new("ab").unwrap(),
                FixedAscii::<4>::new("cdef").unwrap(),
            ],
        ),
        (
            [i32::MIN, 0, i32::MAX],
            [[-1.0, -2.0], [3.0, 4.0], [5.0, 6.0]],
            [
                FixedAscii::<4>::new("").unwrap(),
                FixedAscii::<4>::new("z").unwrap(),
            ],
        ),
    ];

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("arrays")
            .with_compound_values(&values);
    });
    let ds = file.dataset("arrays").unwrap();
    assert_eq!(ds.read_compound::<Record>().unwrap(), values);
}

#[rstest::rstest]
#[case::empty_shape(&dataset::INVALID_GEOMETRY_CASES[0], "a zero-element dataset must be given explicit chunk dimensions (its shape has none to derive)")]
#[case::chunk_rank(&dataset::INVALID_GEOMETRY_CASES[1], "chunk dimensions must have the same rank as the dataset shape")]
#[case::zero_chunk(&dataset::INVALID_GEOMETRY_CASES[2], "chunk dimensions must all be non-zero")]
#[case::maximum_rank(&dataset::INVALID_GEOMETRY_CASES[3], "maxshape must have the same rank as the dataset shape")]
#[case::scalar(&dataset::INVALID_GEOMETRY_CASES[4], "a scalar dataset cannot be chunked, filtered, or extensible")]
#[case::maximum_below_shape(&dataset::INVALID_GEOMETRY_CASES[5], "maxshape must be at least the current shape in every dimension")]
#[case::empty_inner_dimension(&dataset::WRITER_ONLY_INVALID_GEOMETRY_CASES[0], "a zero-element dataset must be given explicit chunk dimensions (its shape has none to derive)")]
fn chunked_builder_rejects_invalid_geometry(
    #[case] case: &InvalidGeometryCase,
    #[case] expected: &str,
) {
    let mut builder = FileBuilder::new();
    (case.configure)(builder.create_dataset("bad"));
    let error = builder.finish().unwrap_err();
    let Error::Format(FormatError::InvalidChunkGeometry(actual)) = error else {
        panic!("{error:?}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn chunked_builder_accepts_empty_extensible_dataset() {
    // A zero-element extensible dataset (shape `[0]`, unlimited max) is a valid,
    // common pattern (create empty, append later); the geometry guard must not
    // reject it.
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("stream")
        .with_data::<i32>(&[])
        .with_shape(&[0])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[16]);
    let bytes = builder
        .finish()
        .expect("empty extensible dataset should build");

    let file = File::from_bytes(bytes).unwrap();
    let ds = file.dataset("stream").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![0]);
    assert_eq!(ds.read::<i32>().unwrap(), Vec::<i32>::new());
}

#[test]
fn packed_compound_builder_rejects_empty_compound() {
    assert!(matches!(
        CompoundTypeBuilder::new().build().unwrap_err(),
        FormatError::EmptyCompoundType
    ));
}

#[test]
fn tuple_compound_size_overflow_reports_the_fixed_representation() {
    struct MaxWidthField;

    impl H5CompoundField for MaxWidthField {
        type Decoder = ();

        fn datatype() -> Result<Datatype, FormatError> {
            Ok(Datatype::Opaque(OpaqueType::untagged(
                const { NonZeroU32::new(u32::MAX).unwrap() },
            )))
        }

        fn field_decoder(_datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
            Err(FormatError::Internal(
                "only datatype construction is used".to_owned(),
            ))
        }

        fn encode_field(&self, _output: &mut [u8]) -> Result<(), FormatError> {
            Err(FormatError::Internal(
                "only datatype construction is used".to_owned(),
            ))
        }

        fn decode_field(_decoder: &Self::Decoder, _bytes: &[u8]) -> Result<Self, FormatError> {
            Err(FormatError::Internal(
                "only datatype construction is used".to_owned(),
            ))
        }
    }

    assert_eq!(
        <(MaxWidthField,) as H5Compound>::datatype()
            .unwrap()
            .size()
            .get(),
        u32::MAX
    );
    let err = <(MaxWidthField, u8) as H5Compound>::datatype().unwrap_err();
    assert_eq!(
        err,
        FormatError::ValueTooLargeForRepresentation {
            value: 4_294_967_296,
            target: "u32",
        }
    );
    assert_eq!(err.to_string(), "value 4294967296 does not fit in u32");
}

#[rstest::rstest]
#[case::datatype_error(
    |ds: &mut DatasetBuilder| {
        struct FailingDatatypeCompound;

        impl H5Compound for FailingDatatypeCompound {
            type Decoder = ();

            fn datatype() -> Result<CompoundType, FormatError> {
                Err(FormatError::EmptyCompoundType)
            }

            fn decoder(_datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
                Ok(())
            }

            fn encode(&self, _output: &mut [u8]) -> Result<(), FormatError> {
                Ok(())
            }

            fn decode(_decoder: &Self::Decoder, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        ds.with_compound_values(&[FailingDatatypeCompound]);
    },
    FormatError::EmptyCompoundType,
)]
#[case::encode_error(
    |ds: &mut DatasetBuilder| {
        struct FailingEncodeCompound;

        impl H5Compound for FailingEncodeCompound {
            type Decoder = ();

            fn datatype() -> Result<CompoundType, FormatError> {
                <(i32, i32) as H5Compound>::datatype()
            }

            fn decoder(_datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
                Ok(())
            }

            fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
                Err(FormatError::DataSizeMismatch {
                    expected: output.len() + 1,
                    actual: output.len(),
                })
            }

            fn decode(_decoder: &Self::Decoder, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        ds.with_compound_values(&[FailingEncodeCompound]);
    },
    FormatError::DataSizeMismatch {
        expected: 9,
        actual: 8,
    },
)]
fn deferred_compound_value_errors_surface_across_write_and_edit_paths(
    #[case] stage: fn(&mut DatasetBuilder),
    #[case] expected: FormatError,
) {
    let dir = tempfile::tempdir().unwrap();
    let write_path = dir.path().join("compound_write.h5");
    let edit_path = dir.path().join("compound_edit.h5");

    let mut fb = FileBuilder::new();
    stage(fb.create_dataset("records"));
    let Error::Format(actual) = fb.finish().unwrap_err() else {
        panic!("expected a format error from finish");
    };
    assert_eq!(actual, expected);

    let mut fb = FileBuilder::new();
    stage(fb.create_dataset("records"));
    let Error::Format(actual) = fb.write(&write_path).unwrap_err() else {
        panic!("expected a format error from write");
    };
    assert_eq!(actual, expected);
    assert!(!write_path.exists());

    let mut seed = FileBuilder::new();
    seed.create_dataset("existing")
        .with_compound_values(&[(1_i32, 2_i32)]);
    seed.write(&edit_path).unwrap();

    let file = session::open_rw(&edit_path).unwrap();
    let root = file.root();
    let Error::Format(actual) = root.create_dataset("created", stage).unwrap_err() else {
        panic!("expected a format error from Group::create_dataset");
    };
    assert_eq!(actual, expected);
    drop(root);

    let mut existing = file.dataset("existing").unwrap();
    let Error::Format(actual) = existing.write_staged(stage).unwrap_err() else {
        panic!("expected a format error from Dataset::write_staged");
    };
    assert_eq!(actual, expected);
    drop(existing);
    file.close().unwrap();
}

#[test]
fn compound_deferred_error_is_replaced_by_element_data_and_preserved_across_declaration_conflict() {
    struct FailingEncodeCompound;

    impl H5Compound for FailingEncodeCompound {
        type Decoder = ();

        fn datatype() -> Result<CompoundType, FormatError> {
            <(i32, i32) as H5Compound>::datatype()
        }

        fn decoder(_datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
            Ok(())
        }

        fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
            Err(FormatError::DataSizeMismatch {
                expected: output.len() + 1,
                actual: output.len(),
            })
        }

        fn decode(_decoder: &Self::Decoder, _bytes: &[u8]) -> Result<Self, FormatError> {
            Ok(Self)
        }
    }

    let mut fb = FileBuilder::new();
    fb.create_dataset("recovered")
        .with_compound_values(&[FailingEncodeCompound])
        .with_compound_values(&[(7_i32, 9_i32)]);
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("recovered")
            .unwrap()
            .read_compound::<(i32, i32)>()
            .unwrap(),
        [(7, 9)]
    );

    let mut fb = FileBuilder::new();
    fb.create_dataset("conflict")
        .with_compound_values(&[FailingEncodeCompound])
        .with_unallocated_storage(Datatype::u8(), &[1])
        .with_compound_values(&[(7_i32, 9_i32)]);
    let Error::Format(actual) = fb.finish().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        actual,
        FormatError::DataSizeMismatch {
            expected: 9,
            actual: 8,
        }
    );
}

#[test]
fn explicit_compound_builder_rejects_invalid_layouts() {
    let err = CompoundTypeBuilder::with_size(const { NonZeroU32::new(8).unwrap() })
        .u64_field("a", 0)
        .u32_field("b", 6)
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::CompoundFieldOutOfBounds {
            name: DatatypeMemberName::from(c"b"),
            offset: 6,
            field_size: 4,
            compound_size: 8,
        }
    );

    let err = CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() })
        .u64_field("a", 0)
        .u64_field("b", 4)
        .build()
        .unwrap_err();
    assert!(matches!(
        err,
        FormatError::CompoundFieldOverlap {
            ref first,
            ref second
        } if first.as_bytes() == b"a" && second.as_bytes() == b"b"
    ));

    let err = CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() })
        .u64_field("a", 0)
        .u64_field("a", 8)
        .build()
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::DuplicateCompoundField(DatatypeMemberName::from(c"a"))
    );
}

#[test]
fn nested_compound_type_mismatch_shows_hierarchical_path() {
    let inner_mismatched = CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() })
        .i8_field("0", 0)
        .f64_field("1", 8) // mismatch: expected u64, got f64
        .build()
        .unwrap();

    let outer = CompoundTypeBuilder::with_size(const { NonZeroU32::new(24).unwrap() })
        .field("0", 0, inner_mismatched)
        .f32_field("1", 16)
        .build()
        .unwrap()
        .into();

    let raw = vec![0u8; 24];
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("nested_mismatched")
            .with_compound_data(outer, raw, 1);
    });
    let ds = file.dataset("nested_mismatched").unwrap();

    let err = ds.read_compound::<((i8, u64), f32)>().unwrap_err();
    let Error::Format(FormatError::CompoundFieldTypeMismatch(path)) = err else {
        panic!("expected CompoundFieldTypeMismatch(\"0.1\"), got {err:?}");
    };
    assert_eq!(path, "0.1");
}

#[test]
fn roundtrip_userblock_512() {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder
        .create_dataset("data")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    let mut bytes = builder.finish().unwrap();

    // Verify userblock is at the start (512 zero bytes)
    assert!(bytes.len() > 512);
    assert!(bytes[..512].iter().all(|&b| b == 0));

    // HDF5 signature should start at offset 512
    assert_eq!(&bytes[512..520], b"\x89HDF\r\n\x1a\n");

    // Write some userblock data (e.g., MATLAB header)
    bytes[0..6].copy_from_slice(b"MATLAB");

    // File should still be readable
    let file = File::from_bytes(bytes).unwrap();
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn roundtrip_nested_groups() {
    let file = file_builder::build_and_open(|builder| {
        let outer = builder.create_group("outer");
        outer.create_dataset("outer_data").with_data::<f64>(&[1.0]);

        let inner = outer.create_group("inner");
        inner
            .create_dataset("inner_data")
            .with_data::<f64>(&[2.0, 3.0]);
        inner.set_attr("depth", AttrValue::I64(2));
    });

    // Read outer dataset
    let ds = file.dataset("outer/outer_data").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0]);

    // Read inner dataset
    let ds = file.dataset("outer/inner/inner_data").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![2.0, 3.0]);

    // Read inner group attrs
    let inner_grp = file.group("outer/inner").unwrap();
    let attrs = test_util_hdf5::attr::attrs_map(inner_grp.attrs().unwrap());
    assert_eq!(attrs.get("depth"), Some(&AttrValue::I64(2)));

    // Verify group hierarchy
    let outer_grp = file.group("outer").unwrap();
    let sub_groups = outer_grp.groups().unwrap();
    assert_eq!(sub_groups, vec!["inner"]);
    let datasets = outer_grp.datasets().unwrap();
    assert_eq!(datasets, vec!["outer_data"]);
}

#[test]
fn roundtrip_i32_u32_attributes() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr("MATLAB_int_decode", AttrValue::I32(1));
        builder.set_attr("MATLAB_empty", AttrValue::U32(1));
        builder.create_dataset("x").with_data::<f64>(&[0.0]);
    });
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());

    // Each reads back at the width it was written at (#350), which is what
    // MATLAB sees: `MATLAB_int_decode` is a 4-byte signed attribute in the file.
    assert_eq!(attrs.get("MATLAB_int_decode"), Some(&AttrValue::I32(1)));
    assert_eq!(attrs.get("MATLAB_empty"), Some(&AttrValue::U32(1)));
}

#[test]
fn roundtrip_ascii_string_attribute() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr("MATLAB_class", AttrValue::AsciiString("double".into()));
        builder.create_dataset("x").with_data::<f64>(&[0.0]);
    });
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    // The charset is what this test is about, so it asserts the variant: an
    // ASCII string reads back ASCII rather than as a UTF-8 `String`.
    assert_eq!(
        attrs.get("MATLAB_class"),
        Some(&AttrValue::AsciiString("double".into()))
    );
}

#[test]
fn roundtrip_complex32_convenience() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("z")
            .with_complex32_data(&[(1.0f32, 2.0f32), (3.0, 4.0)]);
    });
    let ds = file.dataset("z").unwrap();
    let datatype = ds.datatype().unwrap();
    let Datatype::Compound(compound) = datatype else {
        panic!("expected compound, got {datatype}");
    };
    let members = compound.members();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].name(), &DatatypeMemberName::from(c"real"));
    assert_eq!(members[0].datatype(), &Datatype::f32());
    assert_eq!(members[1].name(), &DatatypeMemberName::from(c"imag"));
    assert_eq!(members[1].datatype(), &Datatype::f32());
    assert_eq!(ds.shape().unwrap(), vec![2]);
}

#[test]
fn roundtrip_complex64_convenience() {
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("z")
            .with_complex64_data(&[(1.0, -1.0), (0.0, 3.14)]);
    });
    let ds = file.dataset("z").unwrap();
    let datatype = ds.datatype().unwrap();
    let Datatype::Compound(compound) = datatype else {
        panic!("expected compound, got {datatype}");
    };
    let members = compound.members();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].name(), &DatatypeMemberName::from(c"real"));
    assert_eq!(members[0].datatype(), &Datatype::f64());
    assert_eq!(members[1].name(), &DatatypeMemberName::from(c"imag"));
    assert_eq!(members[1].datatype(), &Datatype::f64());
}

#[test]
fn roundtrip_path_references() {
    // Simulate the MATLAB #refs# pattern:
    // Create a #refs# group with child datasets,
    // then create a reference dataset pointing to those children.
    let file = file_builder::build_and_open(|builder| {
        // Create #refs# group with two child datasets
        let refs_grp = builder.create_group("#refs#");
        refs_grp
            .create_dataset("child_a")
            .with_data::<f64>(&[1.0, 2.0]);
        refs_grp
            .create_dataset("child_b")
            .with_data::<i32>(&[10, 20, 30]);

        // Create a reference dataset pointing to those children by path
        builder
            .create_dataset("cell_refs")
            .with_path_references(&["#refs#/child_a", "#refs#/child_b"]);
    });

    // Verify the file is valid

    // The referenced datasets should be readable
    let a = file.dataset("#refs#/child_a").unwrap();
    assert_eq!(a.read::<f64>().unwrap(), vec![1.0, 2.0]);

    let b = file.dataset("#refs#/child_b").unwrap();
    assert_eq!(b.read::<i32>().unwrap(), vec![10, 20, 30]);

    // The reference dataset should exist and have the right shape
    let refs = file.dataset("cell_refs").unwrap();
    assert_eq!(refs.shape().unwrap(), vec![2]);

    // Verify the reference dataset has the correct type
    assert!(matches!(
        refs.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));
}

#[test]
fn roundtrip_path_references_2d_shape() {
    let file = file_builder::build_and_open(|builder| {
        fixtures::path_references_2d(builder);
    });

    let row = file.dataset("row_refs").unwrap();
    assert_eq!(row.shape().unwrap(), vec![1, 4]);
    assert!(matches!(
        row.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));

    let col = file.dataset("col_refs").unwrap();
    assert_eq!(col.shape().unwrap(), vec![2, 1]);
    assert!(matches!(
        col.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));
}

#[test]
fn roundtrip_varlen_ascii_array_attr() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr(
            "MATLAB_fields",
            AttrValue::VarLenAsciiCharArray(vec!["x".into(), "y".into(), "z".into()]),
        );
        builder.create_dataset("x").with_data::<f64>(&[1.0]);
    });

    // Verify we can read the file back
    let ds = file.dataset("x").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0]);

    // Check that the MATLAB_fields attribute exists
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert!(attrs.contains_key("MATLAB_fields"));
}

#[test]
fn valid_hdf5_signature() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("x").with_data::<f64>(&[1.0]);
    let bytes = builder.finish().unwrap();

    assert!(bytes.len() > 8);
    assert_eq!(&bytes[..8], b"\x89HDF\r\n\x1a\n");
}

#[test]
fn roundtrip_empty_dataset_zero_dims() {
    let file = file_builder::build_and_open(|builder| {
        builder.set_attr("MATLAB_empty", AttrValue::U32(1));
        builder
            .create_dataset("empty")
            .with_data::<f64>(&[])
            .with_shape(&[0, 0]);
    });
    let ds = file.dataset("empty").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![0, 0]);
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::F64)
    );
    // Empty dataset should return empty data
    assert_eq!(ds.read::<f64>().unwrap(), Vec::<f64>::new());
}

#[test]
fn roundtrip_matlab_empty_shape_marker() {
    // MATLAB pattern: store original shape as u64 data with MATLAB_empty=1
    let matlab_dims: &[usize] = &[3, 4];
    let shape_data: Vec<u64> = matlab_dims.iter().map(|&d| d as u64).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<u64>(&shape_data)
            .set_attr("MATLAB_class", AttrValue::AsciiString("double".into()))
            .set_attr("MATLAB_empty", AttrValue::U32(1));
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2]); // 2-element 1D array
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::U64)
    );
    assert_eq!(ds.read::<u64>().unwrap(), vec![3, 4]);
}

#[test]
fn roundtrip_matlab_refs_subsystem_pattern() {
    let file = file_builder::build_and_open(|builder| {
        fixtures::matlab_refs_subsystem(builder);
    });

    // --- Verify the file structure ---

    // Root children
    let root = file.root();
    let groups = root.groups().unwrap();
    assert_eq!(groups, ["#refs#", "#subsystem#"]);

    // #refs# children are readable
    let a = file.dataset("#refs#/a").unwrap();
    assert_eq!(a.read::<u16>().unwrap(), vec![72, 101, 108, 108, 111]);
    let b = file.dataset("#refs#/b").unwrap();
    assert_eq!(b.read::<u16>().unwrap(), vec![87, 111, 114, 108, 100]);
    let c = file.dataset("#refs#/c").unwrap();
    assert_eq!(c.read::<u16>().unwrap(), vec![70, 111, 111]);

    // Cross-reference dataset in #refs# has correct 2D shape
    let cell = file.dataset("#refs#/cell_data").unwrap();
    assert_eq!(cell.shape().unwrap(), vec![1, 3]);
    assert!(matches!(
        cell.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));

    // #subsystem#/MCOS has correct 2D shape
    let mcos = file.dataset("#subsystem#/MCOS").unwrap();
    assert_eq!(mcos.shape().unwrap(), vec![2, 1]);
    assert!(matches!(
        mcos.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));

    // Root data dataset
    let data = file.dataset("data").unwrap();
    assert_eq!(data.shape().unwrap(), vec![1, 1]);
    assert!(matches!(
        data.datatype().unwrap(),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
    ));
}

#[test]
fn roundtrip_varlen_ascii_on_nested_group() {
    let file = file_builder::build_and_open(|builder| {
        fixtures::nested_matlab_struct(builder);
    });

    // Verify group children
    let g = file.group("my_struct").unwrap();
    let datasets = g.datasets().unwrap();
    assert_eq!(datasets, ["x", "y"]);

    // Verify data
    assert_eq!(
        file.dataset("my_struct/x").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        file.dataset("my_struct/y").unwrap().read::<f64>().unwrap(),
        vec![3.0, 4.0]
    );
}

#[test]
fn roundtrip_group_only_no_datasets() {
    let file = file_builder::build_and_open(|builder| {
        fixtures::group_only_matlab_struct(builder);
    });

    let outer_grp = file.group("outer").unwrap();
    let groups = outer_grp.groups().unwrap();
    assert_eq!(groups, ["a", "b"]);
    assert_eq!(outer_grp.datasets().unwrap().len(), 0);

    assert_eq!(
        file.dataset("outer/a/val").unwrap().read::<f64>().unwrap(),
        vec![1.0]
    );
    assert_eq!(
        file.dataset("outer/b/val").unwrap().read::<i32>().unwrap(),
        vec![42]
    );
}

#[test]
fn roundtrip_paged_fixed_array_many_chunks() {
    // More than 1024 chunks forces the Fixed Array index into its paged data
    // block layout (page size = 2^10 = 1024). 2500 chunks of size 1 spans three
    // pages, with a partial final page.
    let n = 2500usize;
    let data: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<f64>(&data)
            .with_shape(&[n as u64])
            .with_chunks(&[1]);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![n as u64]);
    assert_eq!(ds.read::<f64>().unwrap(), data);
}

#[test]
fn roundtrip_paged_fixed_array_deflate() {
    // Paged data block on the filtered (client_id = 1) path: each element record
    // carries an address plus a variable-width compressed size and filter mask.
    let n = 1500usize;
    let data: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<f64>(&data)
            .with_shape(&[n as u64])
            .with_chunks(&[1])
            .with_deflate(DeflateLevel::Four);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), data);
}

// ---------------------------------------------------------------------------
// Scale-offset filter (id 6) round-trips: write with hdf5-pure, read back.
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_scale_offset_integer_lossless() {
    // Multi-chunk i32 dataset, including a partial last chunk, lossless.
    let n = 250usize;
    let data: Vec<i32> = (0..n).map(|i| 1000 + (i as i32 % 37)).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i32>(&data)
            .with_shape(&[n as u64])
            .with_chunks(&[40]) // 250 / 40 -> 7 chunks, last partial
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0));
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), data);
}

#[test]
fn roundtrip_scale_offset_integer_negative_and_constant() {
    // Negative values plus an all-equal chunk (exercises minbits == 0).
    let mut data: Vec<i32> = (0..50).map(|i| -100 + i).collect();
    data.extend(core::iter::repeat_n(7, 50)); // constant chunk

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i32>(&data)
            .with_shape(&[data.len() as u64])
            .with_chunks(&[50])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0));
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), data);
}

#[test]
fn roundtrip_scale_offset_u16_lossless() {
    let data: Vec<u16> = (0..100).map(|i| 40000 + (i as u16 % 13)).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<u16>(&data)
            .with_shape(&[data.len() as u64])
            .with_chunks(&[25])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0));
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<u16>().unwrap(), data);
}

#[test]
fn roundtrip_scale_offset_float_dscale_lossy() {
    let decimals = 3i32;
    let data: Vec<f64> = (0..200).map(|i| 1.0 + f64::from(i) * 0.001).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<f64>(&data)
            .with_shape(&[data.len() as u64])
            .with_chunks(&[64])
            .with_scale_offset(hdf5_pure::ScaleOffset::FloatDScale(decimals));
    });
    let ds = file.dataset("data").unwrap();
    let got = ds.read::<f64>().unwrap();
    let tol = 0.5 * 10f64.powi(-decimals);
    assert_eq!(got.len(), data.len());
    for (g, w) in got.iter().zip(data.iter()) {
        assert!((g - w).abs() <= tol, "got {g}, want {w}");
    }
}

#[test]
fn roundtrip_scale_offset_integer_then_deflate() {
    // Scale-offset followed by deflate: the pipeline applies [scaleoffset, deflate]
    // on write and reverses on read.
    let data: Vec<i32> = (0..300).map(|i| 5000 + (i % 19)).collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i32>(&data)
            .with_shape(&[data.len() as u64])
            .with_chunks(&[64])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0))
            .with_deflate(DeflateLevel::Five);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), data);
}

#[test]
fn roundtrip_scale_offset_incompressible_then_deflate() {
    // Regression for #97 (PR review): a full i32 dynamic range forces
    // scale-offset's raw fallback, whose output is HEADER_LEN bytes LARGER than
    // the chunk. On read deflate is reversed first and must legitimately produce
    // that larger buffer, so the deflate output cap must account for the inner
    // scale-offset expansion instead of rejecting it as a decompression bomb.
    let n = 256usize;
    let data: Vec<i32> = (0..n)
        .map(|i| match i % 4 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => -(i as i32).wrapping_mul(7919),
            _ => (i as i32).wrapping_mul(104_729),
        })
        .collect();

    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("data")
            .with_data::<i32>(&data)
            .with_shape(&[n as u64])
            .with_chunks(&[64])
            .with_scale_offset(hdf5_pure::ScaleOffset::Integer(0))
            .with_deflate(DeflateLevel::Five);
    });
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), data);
}

#[rstest::rstest]
#[case::f64(
    |builder: &mut FileBuilder| {
        builder
            .create_dataset("bad")
            .with_data::<f64>(&[1.0, 2.0, 3.0])
            .with_shape(&[2, 2]);
    },
    32,
    24,
    8,
    "HDF5 format error: shape/data mismatch: shape requires 4 elements (32 bytes), \
     but 3 elements (24 bytes) were supplied"
)]
#[case::large_u8(
    |builder: &mut FileBuilder| {
        builder
            .create_dataset("bad")
            .with_data::<u8>(&[1])
            .with_shape(&[4_294_967_297]);
    },
    4_294_967_297,
    1,
    1,
    "HDF5 format error: shape/data mismatch: shape requires 4294967297 elements \
     (4294967297 bytes), but 1 elements (1 bytes) were supplied"
)]
fn shape_data_mismatch_is_rejected(
    #[case] configure: fn(&mut FileBuilder),
    #[case] expected_bytes: u64,
    #[case] actual_bytes: u64,
    #[case] element_bytes: u64,
    #[case] display: &str,
) {
    let mut builder = FileBuilder::new();
    configure(&mut builder);
    let err = builder.finish().unwrap_err();
    assert_eq!(err.to_string(), display);
    let Error::Format(FormatError::LogicalShapeDataMismatch {
        expected,
        actual,
        element_size,
    }) = err
    else {
        panic!("expected LogicalShapeDataMismatch, got {err:?}");
    };
    assert_eq!(expected, expected_bytes);
    assert_eq!(actual, actual_bytes);
    assert_eq!(element_size.get(), element_bytes);
}

/// A zero-element shape is held to the same shape/data agreement every other
/// shape is (issue #332), rather than exempted from it.
///
/// The exemption wrote the one combination that cannot be written correctly.
/// Contiguously it put the staged bytes at a defined address under a dataspace
/// declaring no elements, which the reference library calls corruption and
/// refuses to open, and which this crate's own reader answers `Ok([])` for
/// without ever looking at the region. Chunked it produced a grid of no chunks,
/// so the bytes went nowhere and the caller was told `Ok`.
///
/// Swept over every way to reach the shape rather than over one picked case:
/// the guard is a single condition, and each arm has to land on the same side
/// of it. The reference library's verdict on the file the exemption wrote is
/// recorded in the issue rather than kept as a fixture here — the writer can no
/// longer produce it, which is the point.
#[test]
fn zero_element_shape_with_data_is_rejected() {
    for shape in [&[0u64][..], &[0, 3][..], &[3, 0][..]] {
        for chunked in [false, true] {
            let mut builder = FileBuilder::new();
            {
                let db = builder
                    .create_dataset("bad")
                    .with_data::<i32>(&[1, 2, 3])
                    .with_shape(shape);
                if chunked {
                    db.with_chunks(&[2, 2][..shape.len()]);
                }
            }
            let case = format!("shape {shape:?}, chunked {chunked}");
            match builder.finish() {
                Err(Error::Format(FormatError::LogicalShapeDataMismatch {
                    expected,
                    actual,
                    element_size,
                })) => {
                    assert_eq!(expected, 0, "{case}: the shape holds no elements");
                    assert_eq!(actual, 3 * 4, "{case}: three i32 were supplied");
                    assert_eq!(element_size.get(), 4, "{case}");
                }
                other => panic!("{case}: expected LogicalShapeDataMismatch, got {other:?}"),
            }
        }
    }
}

/// Staging no data for a zero-element shape stays legal, which is the half of
/// the guard the refusal above must not take with it: both the extent and the
/// staged region are zero bytes there, so they agree.
///
/// Swept over how the emptiness is declared as well as over the shape. The two
/// are not the same case: staging an empty slice satisfies the writer's
/// "a dataset has data" requirement outright, while omitting the data reaches it
/// through the zero-element exemption, and only the second reads the shape to
/// decide. A sweep that fixed this axis at the empty slice passed unchanged
/// with the exemption narrowed to the *first* dimension, which would have made
/// a `[3, 0]` dataset with no data fail as one missing its data.
#[test]
fn zero_element_shape_without_data_is_accepted() {
    for shape in [&[0u64][..], &[0, 3][..], &[3, 0][..]] {
        for chunked in [false, true] {
            for staged_empty_slice in [false, true] {
                let mut builder = FileBuilder::new();
                {
                    let db = builder.create_dataset("empty");
                    if staged_empty_slice {
                        db.with_data::<i32>(&[]);
                    } else {
                        #[expect(
                            deprecated,
                            reason = "verifies deprecated DatasetBuilder::with_dtype without data"
                        )]
                        db.with_dtype(Datatype::i32());
                    }
                    db.with_shape(shape);
                    if chunked {
                        db.with_chunks(&[2, 2][..shape.len()]);
                    }
                }
                let case =
                    format!("shape {shape:?}, chunked {chunked}, slice {staged_empty_slice}");
                let bytes = builder.finish().unwrap_or_else(|e| panic!("{case}: {e}"));
                let file = File::from_bytes(bytes).unwrap();
                let ds = file.dataset("empty").unwrap();
                assert_eq!(ds.shape().unwrap(), shape.to_vec(), "{case}");
                assert_eq!(ds.read::<i32>().unwrap(), Vec::<i32>::new(), "{case}");
                if !chunked {
                    // The contrast with the refused case, stated as a layout: an
                    // empty dataset names no data region at all. The exempted write
                    // named one of twelve bytes at a defined address, which is the
                    // thing the reference library refuses to open.
                    assert_eq!(
                        ds.layout().unwrap(),
                        hdf5_pure::Layout::Contiguous {
                            storage: hdf5_pure::ContiguousStorage::Unallocated,
                            size: 0,
                        },
                        "{case}"
                    );
                }
            }
        }
    }
}

/// The refusal lands before any byte reaches the filesystem, which is what
/// decides whether it destroys the file it was overwriting.
///
/// `FileBuilder::write` creates its path on the first byte emitted rather than
/// up front, so a build refused before that point leaves the destination alone
/// while one refused during layout still leaves a partial file. That mechanism
/// is pinned elsewhere (`file_properties`, `attr_message_size_limit`); what this
/// adds is that *this* guard is among the refusals that reach it, which nothing
/// about where it sits in `flatten_dataset` says on its own.
#[test]
fn a_rejected_zero_element_write_leaves_the_destination_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("target.h5");

    let mut good = FileBuilder::new();
    good.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    good.write(&path).unwrap();
    let before = std::fs::read(&path).unwrap();

    let mut bad = FileBuilder::new();
    bad.create_dataset("bad")
        .with_data::<i32>(&[1, 2, 3])
        .with_shape(&[0]);
    bad.write(&path).unwrap_err();

    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "a refused write must not disturb the file it was overwriting"
    );

    let fresh = dir.path().join("never.h5");
    let mut bad = FileBuilder::new();
    bad.create_dataset("bad")
        .with_data::<i32>(&[1, 2, 3])
        .with_shape(&[0]);
    bad.write(&fresh).unwrap_err();
    assert!(
        !fresh.exists(),
        "a refused write must not leave a stub behind"
    );
}

#[test]
fn matching_shape_and_data_is_accepted() {
    // Regression guard: a correct 2x3 shape must still write/read cleanly.
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("ok")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .with_shape(&[2, 3]);
    });
    let ds = file.dataset("ok").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2, 3]);
    assert_eq!(
        ds.read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

// ---------------------------------------------------------------------------
// Userblock (non-zero base address) reads. A userblock shifts the HDF5 image
// forward, so every stored address is relative to the base; the reader must
// apply the base to contiguous data, the chunk index, and each chunk's data.
// (These exercise the in-memory read path; the C-library cross-checks live in
// `testing/crosscheck/tests/main/edit_userblock.rs`.)
// ---------------------------------------------------------------------------

/// Build a file with a 512-byte userblock and read a dataset back.
fn userblock_roundtrip_f64(build: impl FnOnce(&mut FileBuilder)) -> File {
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    build(&mut b);
    let mut bytes = b.finish().unwrap();
    // Stamp the userblock so a stray read into it would corrupt the marker.
    bytes[..6].copy_from_slice(b"UBMARK");
    File::from_bytes(bytes).unwrap()
}

#[test]
fn userblock_contiguous_read() {
    let file = userblock_roundtrip_f64(|b| {
        b.create_dataset("d")
            .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    });
    assert_eq!(
        file.dataset("d").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn userblock_chunked_deflate_read() {
    // A multi-chunk deflate dataset: exercises the chunk-index walk plus per-chunk
    // data reads, all base-relative.
    let data: Vec<f64> = (0..1000).map(|i| f64::from(i) * 0.5).collect();
    let expect = data.clone();
    let file = userblock_roundtrip_f64(|b| {
        b.create_dataset("d")
            .with_data::<f64>(&data)
            .with_shape(&[1000])
            .with_deflate(DeflateLevel::Six);
    });
    assert_eq!(file.dataset("d").unwrap().read::<f64>().unwrap(), expect);
}

#[test]
fn userblock_chunked_unfiltered_2d_read() {
    let data: Vec<f64> = (0..64).map(f64::from).collect();
    let expect = data.clone();
    let file = userblock_roundtrip_f64(|b| {
        b.create_dataset("d")
            .with_data::<f64>(&data)
            .with_shape(&[8, 8])
            .with_chunks(&[4, 4]);
    });
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![8, 8]);
    assert_eq!(ds.read::<f64>().unwrap(), expect);
}

#[test]
fn userblock_chunked_deflate_streaming_read() {
    // The streaming reader walks the chunk index through `BaseOffsetSource`. This
    // covers that path (and its metadata-cache forwarding) on a userblock file and
    // checks it matches a buffered read byte-for-byte.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub_chunk_stream.h5");
    let data: Vec<f64> = (0..1000).map(|i| f64::from(i % 19) * 0.25).collect();

    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    b.create_dataset("d")
        .with_data::<f64>(&data)
        .with_shape(&[1000])
        .with_chunks(&[64])
        .with_deflate(DeflateLevel::Six);
    std::fs::write(&path, b.finish().unwrap()).unwrap();

    let buffered = File::from_bytes(std::fs::read(&path).unwrap())
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<f64>()
        .unwrap();
    let streamed = File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<f64>()
        .unwrap();
    assert_eq!(buffered, data);
    assert_eq!(streamed, data);
}

#[test]
fn a_float_dataset_read_as_an_integer_converts_its_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("float_as_int.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<f64>(&[2.5, -3.75, 100.0]);
    b.write(&path).unwrap();

    let got = File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<i32>()
        .unwrap();

    assert_eq!(got, [2, -3, 100]);
}
