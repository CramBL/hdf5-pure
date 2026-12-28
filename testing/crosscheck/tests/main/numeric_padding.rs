#![cfg(feature = "libhdf5")]

use hdf5_pure::BitFieldType;
use hdf5_pure::Datatype;
use hdf5_pure::DatatypeByteOrder;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FixedPointType;
use hdf5_pure::FloatingPointType;
use hdf5_pure::LibVer;
use hdf5_pure::VariableLengthType;
use libhdf5::Datatype as CDatatype;
use libhdf5::datatype::{ByteOrder, Padding};
use rstest::rstest;
use test_util_hdf5::native::numeric::NumericClass;

#[rstest]
#[case::fixed_point(NumericClass::FixedPoint, false)]
#[case::floating_point(NumericClass::FloatingPoint, false)]
#[case::floating_point_internal(NumericClass::FloatingPoint, true)]
#[case::bit_field(NumericClass::BitField, false)]
fn preserves_c_padding_through_nested_types(
    #[case] class: NumericClass,
    #[case] internal: bool,
    #[values(false, true)] low: bool,
    #[values(false, true)] high: bool,
    #[values(false, true)] big_endian: bool,
    #[values(0, 1, 2)] depth: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.h5");
    let destination = dir.path().join("destination.h5");
    let order = if big_endian {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };
    let low_padding = if low { Padding::One } else { Padding::Zero };
    let high_padding = if high { Padding::One } else { Padding::Zero };
    let internal_padding = if internal {
        Padding::One
    } else {
        Padding::Zero
    };
    let base = class.datatype();
    let base = match class {
        NumericClass::FixedPoint => {
            let layout = base
                .integer_layout()
                .unwrap()
                .to_builder()
                .byte_order(order)
                .low_padding(low_padding)
                .high_padding(high_padding)
                .build()
                .unwrap();
            base.with_integer_layout(&layout).unwrap()
        }
        NumericClass::FloatingPoint => {
            let layout = base
                .float_layout()
                .unwrap()
                .to_builder()
                .byte_order(order)
                .low_padding(low_padding)
                .high_padding(high_padding)
                .internal_padding(internal_padding)
                .build()
                .unwrap();
            base.with_float_layout(&layout).unwrap()
        }
        NumericClass::BitField => {
            let layout = base
                .bitfield_layout()
                .unwrap()
                .to_builder()
                .byte_order(order)
                .low_padding(low_padding)
                .high_padding(high_padding)
                .build()
                .unwrap();
            base.with_bitfield_layout(&layout).unwrap()
        }
    };
    let datatype = (0..depth).fold(base, |element_type, _| {
        CDatatype::vlen(&element_type).unwrap()
    });
    {
        let file = libhdf5::File::create(&source).unwrap();
        file.new_dataset_builder()
            .empty_as(&datatype)
            .shape(0)
            .create("values")
            .unwrap();
    }
    let actual = File::open(&source)
        .unwrap()
        .dataset("values")
        .unwrap()
        .datatype()
        .unwrap();
    let expected = (0..depth).fold(
        padded_datatype(
            class,
            if big_endian {
                DatatypeByteOrder::BigEndian
            } else {
                DatatypeByteOrder::LittleEndian
            },
            low,
            high,
            internal,
        ),
        |base, _| Datatype::VariableLength(VariableLengthType::sequence(base)),
    );
    assert_eq!(actual, expected);
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    builder.commit_datatype("padded", actual);
    builder.write(&destination).unwrap();
    let file = libhdf5::File::open(&destination).unwrap();
    let written = file.committed_datatype("padded").unwrap();
    assert_eq!(datatype, *written.as_datatype());
}

fn padded_datatype(
    class: NumericClass,
    byte_order: DatatypeByteOrder,
    low: bool,
    high: bool,
    internal: bool,
) -> Datatype {
    match class {
        NumericClass::FixedPoint => Datatype::FixedPoint(
            FixedPointType::new(2, byte_order, false, 0, 16)
                .unwrap()
                .with_padding(low, high),
        ),
        NumericClass::FloatingPoint => Datatype::FloatingPoint(
            FloatingPointType::ieee754_binary32(byte_order).with_padding(low, high, internal),
        ),
        NumericClass::BitField => Datatype::BitField(
            BitFieldType::new(2, byte_order, 0, 16)
                .unwrap()
                .with_padding(low, high),
        ),
    }
}
