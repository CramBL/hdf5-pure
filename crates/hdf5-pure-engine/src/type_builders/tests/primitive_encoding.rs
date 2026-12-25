use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::{Datatype, EnumTypeBuilder};
use rstest::rstest;

use crate::type_builders::tests::contents;
use crate::type_builders::{self, DatasetBuilder, DatasetBuilderExt as _};

macro_rules! encode_test {
    ($name:ident, $ty:ty, $attr:ident, $samples:expr) => {
        #[rstest]
        #[case::empty(0)]
        #[case::single(1)]
        #[case::multiple(17)]
        #[cfg_attr(not(miri), case::large(65_536))]
        fn $name(#[case] count: usize) {
            let samples: &[$ty] = &$samples;
            let values: Vec<_> = samples.iter().copied().cycle().take(count).collect();
            let expected: Vec<_> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();

            let mut dataset = DatasetBuilder::new("values");
            dataset.with_data(&values);
            let datatype = dataset.staged_datatype().unwrap().clone();
            assert_eq!(dataset.staged_data().unwrap().unwrap(), &expected);
            assert_eq!(dataset.shape, Some(vec![count as u64]));
            dataset.with_vlen_strings(&["previous"]);
            dataset.with_data(&values);
            assert!(dataset.staged_vl_collections().is_none());
            assert_eq!(dataset.staged_data().unwrap().unwrap(), &expected);
            dataset.with_path_references(&["target"]);
            dataset.with_data(&values);
            assert!(
                contents::staged_elements(&dataset)
                    .reference_targets()
                    .is_none()
            );
            assert_eq!(dataset.staged_data().unwrap().unwrap(), &expected);
            assert_eq!(dataset.staged_datatype(), Some(&datatype));
            assert_eq!(dataset.shape, Some(vec![count as u64]));

            let attr =
                type_builders::build_attr_message("values", &AttrValue::$attr(values)).unwrap();
            assert_eq!(attr.raw_data, expected);
            assert_eq!(attr.datatype, datatype);
            assert_eq!(
                attr.dataspace,
                Dataspace::simple(vec![count as u64], None).unwrap()
            );
        }
    };
}

encode_test!(encode_i8, i8, I8Array, [i8::MIN, 0, i8::MAX]);
encode_test!(encode_i16, i16, I16Array, [i16::MIN, 0, i16::MAX]);
encode_test!(encode_i32, i32, I32Array, [i32::MIN, 0, i32::MAX]);
encode_test!(encode_i64, i64, I64Array, [i64::MIN, 0, i64::MAX]);
encode_test!(encode_u8, u8, U8Array, [0, 1, u8::MAX]);
encode_test!(encode_u16, u16, U16Array, [0, 1, u16::MAX]);
encode_test!(encode_u32, u32, U32Array, [0, 1, u32::MAX]);
encode_test!(encode_u64, u64, U64Array, [0, 1, u64::MAX]);
encode_test!(
    encode_f32,
    f32,
    F32Array,
    [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(0x7F80_1234),
        f32::from_bits(0xFFC0_5678),
    ]
);
encode_test!(
    encode_f64,
    f64,
    F64Array,
    [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        f64::from_bits(0x7FF8_0000_0000_1234),
        f64::from_bits(0x7FF0_0000_0000_1234),
        f64::from_bits(0xFFF8_0000_0000_5678),
    ]
);

#[rstest]
#[case::empty(vec![])]
#[case::single(vec![i32::MIN])]
#[case::extrema(vec![i32::MIN, 0, i32::MAX])]
fn encode_i32_enum(#[case] values: Vec<i32>) {
    let datatype: Datatype = EnumTypeBuilder::i32_based()
        .i32_value("min", i32::MIN)
        .i32_value("zero", 0)
        .i32_value("max", i32::MAX)
        .build()
        .unwrap()
        .into();
    let mut dataset = DatasetBuilder::new("enum");
    dataset.with_shape(&[values.len() as u64, 1]);
    dataset.with_vlen_strings(&["previous"]);
    dataset.with_enum_i32_data(datatype.clone(), &values);
    assert!(dataset.staged_vl_collections().is_none());
    assert_eq!(dataset.staged_datatype(), Some(&datatype));
    assert_eq!(dataset.shape, Some(vec![values.len() as u64, 1]));
    assert_eq!(
        dataset.staged_data().unwrap().unwrap(),
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
}
