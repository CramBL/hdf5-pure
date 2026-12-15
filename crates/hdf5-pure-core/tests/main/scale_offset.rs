use hdf5_pure_core::ScaleOffset;
use rstest::rstest;

#[rstest]
#[case::integer_auto(ScaleOffset::Integer(0), "integer(0)")]
#[case::integer_explicit(ScaleOffset::Integer(12), "integer(12)")]
#[case::float_dscale_positive(ScaleOffset::FloatDScale(3), "float-dscale(3)")]
#[case::float_dscale_zero(ScaleOffset::FloatDScale(0), "float-dscale(0)")]
#[case::float_dscale_negative(ScaleOffset::FloatDScale(-2), "float-dscale(-2)")]
fn scale_offset_display_formats_mode_and_parameter(
    #[case] mode: ScaleOffset,
    #[case] expected: &str,
) {
    assert_eq!(mode.to_string(), expected);
}
