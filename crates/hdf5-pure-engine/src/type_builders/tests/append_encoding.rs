use alloc::vec::Vec;

use rstest::rstest;

use crate::AppendBuilder;
use crate::type_builders;

macro_rules! encode_append_test {
    ($name:ident, $ty:ty, $append:ident, $make_type:ident, $samples:expr) => {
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
            let datatype = type_builders::$make_type();

            let mut append = AppendBuilder::new();
            append.$append(&[]);
            values.chunks(7).for_each(|chunk| {
                append.$append(chunk);
            });
            assert_eq!(append.raw(), expected);
            assert_eq!(append.elem_dt(), Some(&datatype));
            assert!(!append.dt_conflict());
        }
    };
}

encode_append_test!(
    encode_append_i8,
    i8,
    append_i8,
    make_i8_type,
    [i8::MIN, 0, i8::MAX]
);
encode_append_test!(
    encode_append_i16,
    i16,
    append_i16,
    make_i16_type,
    [i16::MIN, 0, i16::MAX]
);
encode_append_test!(
    encode_append_i32,
    i32,
    append_i32,
    make_i32_type,
    [i32::MIN, 0, i32::MAX]
);
encode_append_test!(
    encode_append_i64,
    i64,
    append_i64,
    make_i64_type,
    [i64::MIN, 0, i64::MAX]
);
encode_append_test!(
    encode_append_u8,
    u8,
    append_u8,
    make_u8_type,
    [0, 1, u8::MAX]
);
encode_append_test!(
    encode_append_u16,
    u16,
    append_u16,
    make_u16_type,
    [0, 1, u16::MAX]
);
encode_append_test!(
    encode_append_u32,
    u32,
    append_u32,
    make_u32_type,
    [0, 1, u32::MAX]
);
encode_append_test!(
    encode_append_u64,
    u64,
    append_u64,
    make_u64_type,
    [0, 1, u64::MAX]
);
encode_append_test!(
    encode_append_f32,
    f32,
    append_f32,
    make_f32_type,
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
encode_append_test!(
    encode_append_f64,
    f64,
    append_f64,
    make_f64_type,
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

#[test]
fn typed_appends_preserve_datatype_conflicts() {
    let mut append = AppendBuilder::new();
    append.append_i32(&[i32::MIN]).append_u32(&[u32::MAX]);
    assert_eq!(append.elem_dt(), Some(&type_builders::make_i32_type()));
    assert!(append.dt_conflict());
    assert_eq!(
        append.raw(),
        [i32::MIN.to_le_bytes(), u32::MAX.to_le_bytes()].concat()
    );
}
