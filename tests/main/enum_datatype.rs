//! Round-trip coverage for HDF5 enumeration (H5T class 8) datasets through the
//! public write/read API.
//!
//! This is the hdf5-pure analog of the `hdf5-rs` enum tests: an enum is stored
//! as values of its integer base type, so a written enum dataset must read back
//! through the typed integer readers (via the base type) while the datatype
//! itself preserves the member name/value pairs. See issue #129.

#[expect(
    deprecated,
    reason = "verifies deprecated DType::Enum classification and Display compatibility"
)]
use hdf5_pure::DType;
use hdf5_pure::{
    Datatype, DatatypeByteOrder, DatatypeMemberName, EnumMember, EnumTypeBuilder, EnumerationType,
    Error, File, FileBuilder, FixedPointType, FloatingPointType, FormatError, MessageType,
    RepackOptions,
};
use hdf5_pure_format::__private::{AccessMode, FormatWidths};
use rstest::rstest;
use test_util::datatype;
use test_util::datatype::containers::{self, EnumValue};
use test_util::datatype::leaf::{self, Version};
use test_util_hdf5::file_builder;
use test_util_hdf5::storage;

#[test]
fn i32_enum_dataset_preserves_members_and_values() {
    let dt = EnumTypeBuilder::i32_based()
        .value("RED", 0)
        .value("GREEN", 1)
        .value("BLUE", 2)
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("color")
            .with_enum_i32_data(dt, &[0, 1, 2, 1]);
    });
    let ds = file.dataset("color").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![4]);

    // The datatype round-trips as an Enumeration carrying its i32 base and the
    // full (name, value) member list.
    match ds.datatype().unwrap() {
        Datatype::Enumeration(datatype) => {
            assert_eq!(
                datatype.base_type(),
                &Datatype::FixedPoint(FixedPointType::i32())
            );
            let pairs: Vec<(&str, &[u8])> = datatype
                .members()
                .iter()
                .map(|m| (m.name().as_str().unwrap(), m.value()))
                .collect();
            assert_eq!(
                pairs,
                vec![
                    ("RED", &0i32.to_le_bytes()[..]),
                    ("GREEN", &1i32.to_le_bytes()[..]),
                    ("BLUE", &2i32.to_le_bytes()[..]),
                ]
            );
        }
        other => panic!("expected Enumeration, got {other:?}"),
    }
}

#[test]
fn i32_enum_dataset_reads_back_through_base_type() {
    // Regression for the read asymmetry (issue #129): before the fix, read_i32
    // on an enum dataset failed `ensure_numeric` with TypeMismatch. An enum is
    // now decoded through its integer base, so signed, wider, and float reads
    // all resolve to the stored codes.
    let dt = EnumTypeBuilder::i32_based()
        .value("RED", 0)
        .value("GREEN", 1)
        .value("BLUE", 2)
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("color")
            .with_enum_i32_data(dt, &[0, 1, 2, 1]);
    });
    let ds = file.dataset("color").unwrap();

    assert_eq!(ds.read_i32().unwrap(), vec![0, 1, 2, 1]);
    assert_eq!(ds.read_i64().unwrap(), vec![0, 1, 2, 1]);
    assert_eq!(ds.read_u32().unwrap(), vec![0, 1, 2, 1]);
    assert_eq!(ds.read_f64().unwrap(), vec![0.0, 1.0, 2.0, 1.0]);
}

#[test]
fn enum_dataset_classifies_as_dtype_enum_of_member_names() {
    let dt = EnumTypeBuilder::i32_based()
        .value("RED", 0)
        .value("GREEN", 1)
        .value("BLUE", 2)
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("color").with_enum_i32_data(dt, &[0, 1, 2]);
    });
    let ds = file.dataset("color").unwrap();

    // The simplified DType surfaces the member names (values are dropped here;
    // recover them via `datatype()` when needed).
    #[expect(
        deprecated,
        reason = "verifies deprecated Dataset::dtype and DType::Enum compatibility"
    )]
    {
        assert_eq!(
            ds.dtype().unwrap(),
            DType::Enum(
                ["RED", "GREEN", "BLUE"]
                    .map(|name| DatatypeMemberName::new(name).unwrap())
                    .to_vec()
            )
        );
        assert_eq!(format!("{}", ds.dtype().unwrap()), "enum[RED, GREEN, BLUE]");
    }
}

#[expect(
    deprecated,
    reason = "verifies deprecated Dataset::dtype preserves non-UTF-8 enum member names"
)]
#[test]
fn enum_dataset_preserves_byte_names_in_dtype() {
    let datatype = EnumTypeBuilder::u8_based()
        .u8_value(b"\xff", 1)
        .raw_value(b"\xfe", &[2])
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|builder| {
        builder
            .create_dataset("values")
            .with_enum_u8_data(datatype, &[1, 2]);
    });
    let dataset = file.dataset("values").unwrap();
    let dtype = dataset.dtype().unwrap();
    assert_eq!(
        dtype,
        DType::Enum(vec![
            DatatypeMemberName::new(b"\xff").unwrap(),
            DatatypeMemberName::new(b"\xfe").unwrap(),
        ])
    );
    assert_eq!(dtype.to_string(), "enum[\\xff, \\xfe]");
    assert_eq!(dataset.read_u8().unwrap(), [1, 2]);
}

#[test]
fn enum_builder_rejects_nul_in_a_member_name() {
    assert_eq!(
        EnumTypeBuilder::u8_based()
            .u8_value(b"\xff\0", 1)
            .build()
            .unwrap_err(),
        FormatError::DatatypeMemberNameContainsNul { index: 1 }
    );
}

#[test]
fn u8_enum_dataset_roundtrips() {
    let dt = EnumTypeBuilder::u8_based()
        .u8_value("OFF", 0)
        .u8_value("ON", 1)
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("switch")
            .with_enum_u8_data(dt, &[0, 1, 1, 0]);
    });
    let ds = file.dataset("switch").unwrap();

    #[expect(
        deprecated,
        reason = "verifies deprecated Dataset::dtype and DType::Enum compatibility"
    )]
    {
        assert_eq!(
            ds.dtype().unwrap(),
            DType::Enum(
                ["OFF", "ON"]
                    .map(|name| DatatypeMemberName::new(name).unwrap())
                    .to_vec()
            )
        );
    }
    // One byte per element on disk.
    assert_eq!(ds.read_raw().unwrap().len(), 4);
    // read_u8 already worked (it returns raw bytes); read_i32 works via the base.
    assert_eq!(ds.read_u8().unwrap(), vec![0, 1, 1, 0]);
    assert_eq!(ds.read_i32().unwrap(), vec![0, 1, 1, 0]);
}

#[test]
fn u8_enum_reads_identically_to_a_plain_u8_dataset() {
    // "An enum is its base type for value reads": a u8-based enum must decode
    // exactly as a plain u8 dataset. The unsigned readers recover 255; read_i32
    // reinterprets the 0xFF byte as signed (-1), identically in both cases — the
    // enum unwrap changes nothing about the per-reader integer semantics.
    let dt = EnumTypeBuilder::u8_based()
        .u8_value("LO", 0)
        .u8_value("HI", 255)
        .build()
        .unwrap();
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("level").with_enum_u8_data(dt, &[0, 255]);
        b.create_dataset("plain").with_u8_data(&[0, 255]);
    });
    let level = file.dataset("level").unwrap();
    let plain = file.dataset("plain").unwrap();

    assert_eq!(level.read_u8().unwrap(), vec![0, 255]);
    assert_eq!(level.read_u32().unwrap(), vec![0, 255]);
    assert_eq!(level.read_i32().unwrap(), plain.read_i32().unwrap());
    assert_eq!(level.read_u32().unwrap(), plain.read_u32().unwrap());
}

#[test]
fn enum_i32_data_into_u8_enum_type_is_rejected() {
    // `with_enum_i32_data` writes 4 bytes per value, but a u8-based enum declares
    // 1 byte per element. The writer's shape/data-length invariant catches the
    // mismatch rather than producing an unreadable file.
    let u8_enum = EnumTypeBuilder::u8_based()
        .u8_value("OFF", 0)
        .u8_value("ON", 1)
        .build()
        .unwrap();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("bad")
        .with_enum_i32_data(u8_enum, &[0, 1]);
    match builder.finish() {
        Err(hdf5_pure::Error::Format(FormatError::LogicalShapeDataMismatch {
            expected,
            actual,
            element_size,
        })) => {
            assert_eq!(element_size.get(), 1);
            assert_eq!(expected, 2); // 2 elements * 1 byte
            assert_eq!(actual, 8); // 2 values * 4 bytes each
        }
        other => panic!("expected LogicalShapeDataMismatch, got {other:?}"),
    }
}

#[test]
fn non_enum_reads_are_unaffected_by_the_enum_unwrap() {
    // The enum-unwrap on the read path must be a no-op for ordinary datatypes,
    // and a genuinely non-numeric datatype must still be rejected.
    let file = file_builder::build_and_open(|b| {
        b.create_dataset("ints").with_i32_data(&[10, 20, 30]);
        b.create_dataset("text").with_vlen_strings(&["a", "bc"]);
    });
    assert_eq!(
        file.dataset("ints").unwrap().read_i32().unwrap(),
        vec![10, 20, 30]
    );
    let err = file.dataset("text").unwrap().read_i32().unwrap_err();
    let Error::Format(actual) = err else {
        panic!("{err:?}");
    };
    assert_eq!(
        actual,
        FormatError::TypeMismatch {
            expected: "numeric",
            actual: "VariableLength"
        }
    );
}

// ---------------------------------------------------------------------------
// Enumerations over an arbitrary integer base type (issue #208)
// ---------------------------------------------------------------------------

/// `with_base` reaches base types the `i32`/`u8` constructors cannot, and
/// `value` encodes into the base type's width.
#[test]
fn enum_over_u16_base_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u16_enum.h5");

    let dt = EnumTypeBuilder::with_base(Datatype::u16())
        .value("low", 1)
        .value("high", 40_000)
        .build()
        .unwrap();

    match &dt {
        Datatype::Enumeration(datatype) => {
            assert_eq!(datatype.size().get(), 2);
            assert_eq!(
                datatype.base_type(),
                &Datatype::FixedPoint(FixedPointType::u16())
            );
            let members = datatype.members();
            assert_eq!(members[0].value(), 1u16.to_le_bytes());
            assert_eq!(members[1].value(), 40_000u16.to_le_bytes());
        }
        other => panic!("expected an Enumeration, got {other:?}"),
    }

    let mut b = FileBuilder::new();
    b.create_dataset("e")
        .with_raw_data(dt, vec![1u8, 0, 0x40, 0x9C], 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    match file.dataset("e").unwrap().datatype().unwrap() {
        Datatype::Enumeration(datatype) => {
            assert_eq!(datatype.size().get(), 2);
            let members = datatype.members();
            assert_eq!(members.len(), 2);
            assert_eq!(members[1].name().as_bytes(), b"high");
            assert_eq!(members[1].value(), 40_000u16.to_le_bytes());
        }
        other => panic!("expected an Enumeration, got {other:?}"),
    }
}

/// `raw_value` carries stored bytes verbatim, for values an `i64` cannot express.
#[test]
fn raw_value_carries_bytes_verbatim() {
    let dt = EnumTypeBuilder::with_base(Datatype::u64())
        .raw_value("max", &u64::MAX.to_le_bytes())
        .build()
        .unwrap();
    match &dt {
        Datatype::Enumeration(datatype) => {
            assert_eq!(datatype.members()[0].value(), u64::MAX.to_le_bytes());
        }
        other => panic!("expected an Enumeration, got {other:?}"),
    }
}

#[test]
fn integer_convenience_value_requires_a_base_at_most_eight_bytes_wide() {
    let base = FixedPointType::new(16, DatatypeByteOrder::LittleEndian, true, 0, 128).unwrap();
    let error = EnumTypeBuilder::with_base(Datatype::FixedPoint(base))
        .i64_value("one", 1)
        .build()
        .unwrap_err();
    assert_eq!(
        error,
        FormatError::EnumMemberValueRange(DatatypeMemberName::new("one").unwrap(), 1, 16)
    );
}

#[test]
fn raw_value_preserves_the_full_width_of_a_wide_base() {
    let base = FixedPointType::new(16, DatatypeByteOrder::LittleEndian, true, 0, 128).unwrap();
    let value = (-1i128).to_le_bytes();
    let datatype = EnumTypeBuilder::with_base(Datatype::FixedPoint(base))
        .raw_value("negative", &value)
        .build()
        .unwrap();
    assert_eq!(
        datatype,
        Datatype::Enumeration(
            EnumerationType::new(
                base,
                vec![EnumMember::new(
                    DatatypeMemberName::new("negative").unwrap(),
                    value.to_vec()
                )]
            )
            .unwrap()
        )
    );
}

#[test]
fn build_refuses_a_value_too_wide_for_the_base() {
    let err = EnumTypeBuilder::with_base(Datatype::u8())
        .value("too_big", 300)
        .build()
        .expect_err("300 does not fit one unsigned byte");
    assert!(
        matches!(err, FormatError::EnumMemberValueRange(ref n, 300, 1) if n.as_bytes() == b"too_big"),
        "got {err:?}"
    );
}

#[test]
fn build_refuses_a_negative_value_for_an_unsigned_base() {
    let err = EnumTypeBuilder::with_base(Datatype::u16())
        .value("negative", -1)
        .build()
        .expect_err("an unsigned base cannot hold -1");
    assert!(
        matches!(err, FormatError::EnumMemberValueRange(ref name, -1, 2) if name.as_bytes() == b"negative"),
        "got {err:?}"
    );
}

#[test]
fn build_refuses_raw_bytes_of_the_wrong_width() {
    let err = EnumTypeBuilder::with_base(Datatype::u16())
        .raw_value("three_bytes", &[1, 2, 3])
        .build()
        .expect_err("three bytes cannot back a two-byte base");
    assert!(
        matches!(err, FormatError::EnumMemberValueSize(ref n, 2, 3) if n.as_bytes() == b"three_bytes"),
        "got {err:?}"
    );
}

#[test]
fn build_refuses_a_non_integer_base() {
    let err = EnumTypeBuilder::with_base(Datatype::f64())
        .value("x", 1)
        .build()
        .expect_err("an enumeration base must be an integer");
    assert!(
        matches!(err, FormatError::EnumBaseNotInteger),
        "got {err:?}"
    );
}

/// A signed base keeps negative values, and the i32 path is unchanged.
#[test]
fn signed_bases_keep_negative_values() {
    let dt = EnumTypeBuilder::with_base(Datatype::i16())
        .value("neg", -2)
        .build()
        .unwrap();
    match &dt {
        Datatype::Enumeration(datatype) => {
            assert_eq!(datatype.members()[0].value(), (-2i16).to_le_bytes());
        }
        other => panic!("expected an Enumeration, got {other:?}"),
    }
}

#[rstest]
#[case::inline(false)]
#[case::committed(true)]
fn file_builder_writes_checked_enumeration_bytes(#[case] committed: bool) {
    let datatype = Datatype::Enumeration(
        EnumerationType::new(
            FixedPointType::u8(),
            vec![
                EnumMember::new(DatatypeMemberName::new("first").unwrap(), vec![1]),
                EnumMember::new(DatatypeMemberName::new("last").unwrap(), vec![2]),
            ],
        )
        .unwrap(),
    );
    let expected = containers::enumeration(
        Version::Three.get(),
        [2, 0, 0],
        1,
        &leaf::unsigned_byte(Version::One),
        &[
            EnumValue {
                name: b"first",
                value: &[1],
            },
            EnumValue {
                name: b"last",
                value: &[2],
            },
        ],
    );
    let mut builder = FileBuilder::new();
    let description_owner = if committed {
        builder.commit_datatype("description", datatype.clone());
        "description"
    } else {
        "data"
    };
    let dataset = builder.create_dataset("data");
    dataset.with_enum_u8_data(datatype.clone(), &[1, 2]);
    if committed {
        dataset.with_committed_datatype(description_owner);
    }
    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.read_raw().unwrap(), [1, 2]);

    let superblock = file.superblock();
    let address = storage::root_object_address(&file, &bytes, description_owner);
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(address.get()).unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
    )
    .unwrap();
    let datatype_bodies = header
        .messages
        .iter()
        .filter(|message| message.msg_type == MessageType::DATATYPE)
        .map(|message| message.data.as_slice())
        .collect::<Vec<_>>();
    assert_eq!(datatype_bodies, [expected.as_slice()]);
}

#[test]
fn repack_preserves_a_decoded_enumeration_with_a_floating_point_base() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("float_enum.h5");
    let output = directory.path().join("repacked.h5");
    std::fs::write(&source, datatype::float_enum_dataset(4)).unwrap();
    hdf5_pure::repack(&source, &output, &RepackOptions::default()).unwrap();

    for path in [&source, &output] {
        let file = File::open(path).unwrap();
        let dataset = file.dataset("values").unwrap();
        let Datatype::Enumeration(enumeration) = dataset.datatype().unwrap() else {
            panic!("expected an enumeration datatype");
        };
        assert_eq!(
            enumeration.base_type(),
            &Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
                DatatypeByteOrder::LittleEndian
            ))
        );
        assert_eq!(enumeration.size().get(), 4);
        assert_eq!(
            enumeration.members(),
            [EnumMember::new(
                DatatypeMemberName::new("one").unwrap(),
                1.0f32.to_le_bytes().to_vec()
            )]
        );
        assert_eq!(dataset.read_f32().unwrap(), [1.0]);
    }
}

#[test]
fn dataset_datatype_reports_a_floating_point_enumeration_size_mismatch() {
    let file = File::from_bytes(datatype::float_enum_dataset(8)).unwrap();
    let dataset = file.dataset("values").unwrap();
    let Error::Format(error) = dataset.datatype().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        error,
        FormatError::EnumBaseSizeMismatch {
            size: 8,
            base_size: 4
        }
    );
}
