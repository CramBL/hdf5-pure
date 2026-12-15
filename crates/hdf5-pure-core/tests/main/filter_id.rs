use hdf5_pure_core::{CustomFilterId, FilterId};
use rstest::rstest;

#[rstest]
#[case::deflate(FilterId::Deflate, 1, Some("deflate"), "deflate")]
#[case::shuffle(FilterId::Shuffle, 2, Some("shuffle"), "shuffle")]
#[case::fletcher32(FilterId::Fletcher32, 3, Some("fletcher32"), "fletcher32")]
#[case::szip(FilterId::Szip, 4, Some("szip"), "szip")]
#[case::nbit(FilterId::Nbit, 5, Some("nbit"), "nbit")]
#[case::scale_offset(FilterId::ScaleOffset, 6, Some("scaleoffset"), "scaleoffset")]
#[case::lzf(FilterId::Lzf, 32000, Some("lzf"), "lzf")]
#[case::zfp(FilterId::Zfp, 32013, Some("zfp"), "zfp")]
fn named_filter_id_exposes_name_display_and_u16_conversion(
    #[case] id: FilterId,
    #[case] raw: u16,
    #[case] expected_name: Option<&str>,
    #[case] expected_display: &str,
) {
    assert_eq!(id.name(), expected_name);
    assert_eq!(id.to_string(), expected_display);
    assert_eq!(u16::from(id), raw);
}

#[rstest]
#[case::unassigned_low(7)]
#[case::blosc(32001)]
#[case::custom_high(40000)]
#[case::max_u16(u16::MAX)]
fn custom_filter_id_exposes_none_name_display_and_from_conversions(#[case] raw: u16) {
    let custom = CustomFilterId::try_from(raw).unwrap();
    let id = FilterId::from(custom);

    assert_eq!(id, FilterId::Custom(custom));
    assert_eq!(id.name(), None);
    assert_eq!(id.to_string(), format!("custom({raw})"));
    assert_eq!(u16::from(custom), raw);
    assert_eq!(u16::from(id), raw);
}
