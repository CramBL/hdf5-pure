use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::CustomFilterId;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_core::ZfpRate;
use hdf5_pure_filter::__private::{
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SCALEOFFSET, FILTER_SHUFFLE, H5Z_FLAG_OPTIONAL,
};
use hdf5_pure_format::__private::FilterDescription;
use rstest::rstest;

use super::super::{Filter, FilterExt as _, FilterParameters};
use crate::chunked_write::{FilterKind, FilterSpec};

#[rstest]
#[case::deflate(1, FilterId::Deflate)]
#[case::shuffle(2, FilterId::Shuffle)]
#[case::fletcher32(3, FilterId::Fletcher32)]
#[case::szip(4, FilterId::Szip)]
#[case::nbit(5, FilterId::Nbit)]
#[case::scale_offset(6, FilterId::ScaleOffset)]
#[case::lzf(32000, FilterId::Lzf)]
#[case::zfp(32013, FilterId::Zfp)]
fn parses_named_ids(#[case] raw: u16, #[case] id: FilterId) {
    assert_eq!(FilterId::try_from(raw).unwrap(), id);
    assert_eq!(id.get(), raw);
    assert_eq!(
        CustomFilterId::try_from(raw).unwrap_err(),
        FormatError::InvalidCustomFilterId { id: raw }
    );
}

#[rstest]
#[case::id_seven(7)]
#[case::byte_limit(255)]
#[case::above_byte(256)]
#[case::high_bit(32768)]
#[case::field_limit(u16::MAX)]
fn preserves_custom_ids(#[case] raw: u16) {
    let custom = CustomFilterId::try_from(raw).unwrap();
    assert_eq!(custom.get(), raw);
    let id = FilterId::try_from(raw).unwrap();
    assert_eq!(id, FilterId::Custom(custom));
    assert_eq!(id.get(), raw);
}

#[test]
fn rejects_reserved_id() {
    assert_eq!(
        FilterId::try_from(0).unwrap_err(),
        FormatError::InvalidFilterId { id: 0 }
    );
    assert_eq!(
        CustomFilterId::try_from(0).unwrap_err(),
        FormatError::InvalidFilterId { id: 0 }
    );
}

#[rstest]
#[case::deflate_default(FilterId::Deflate, vec![], FilterParameters::Deflate(DeflateLevel::Six))]
#[case::deflate_zero(FilterId::Deflate, vec![0], FilterParameters::Deflate(DeflateLevel::Zero))]
#[case::deflate_six(FilterId::Deflate, vec![6], FilterParameters::Deflate(DeflateLevel::Six))]
#[case::deflate_nine(FilterId::Deflate, vec![9], FilterParameters::Deflate(DeflateLevel::Nine))]
#[case::shuffle_width(FilterId::Shuffle, vec![4], FilterParameters::Shuffle(NonZeroU32::new(4).unwrap()))]
#[case::fletcher32(FilterId::Fletcher32, vec![], FilterParameters::Fletcher32)]
#[case::scale_offset(
    FilterId::ScaleOffset,
    scale_offset_values(),
    FilterParameters::ScaleOffset(ScaleOffset::Integer(0))
)]
#[case::lzf_with_h5py_values(FilterId::Lzf, vec![4, 0x0105, 256], FilterParameters::Lzf)]
#[case::lzf_empty(FilterId::Lzf, vec![], FilterParameters::Lzf)]
#[case::zfp_rate(FilterId::Zfp, vec![0x1010_5111, 0x0570_667a, 0x0000_00f2, 0x03f0_0000], FilterParameters::Zfp(ZfpRate::try_from(16.0).unwrap()))]
#[case::zfp_non_rate_opaque(FilterId::Zfp, vec![1, 2, 3, 4, 5, 6], FilterParameters::Opaque)]
#[case::szip_opaque(FilterId::Szip, vec![1, 2, 3, 4], FilterParameters::Opaque)]
#[case::nbit_opaque(FilterId::Nbit, vec![1, 2], FilterParameters::Opaque)]
#[case::custom_opaque(FilterId::try_from(40000).unwrap(), vec![u32::MAX, 0, 7], FilterParameters::Opaque)]
fn interprets_parameters_without_losing_wire_metadata(
    #[case] id: FilterId,
    #[case] values: Vec<u32>,
    #[case] parameters: FilterParameters,
    #[values(0x8000, 0x8001)] flags: u16,
    #[values(None, Some("recorded filter name"))] name: Option<&str>,
) {
    let filter = Filter::from_description(FilterDescription {
        filter_id: id.get(),
        name: name.map(String::from),
        flags,
        client_data: values.clone(),
    })
    .unwrap();
    let parsed: FilterParameters = filter.parameters();
    let copied = parsed;
    assert_eq!(filter.id(), id);
    assert_eq!(parsed, parameters);
    assert_eq!(copied, parameters);
    assert_eq!(filter.flags(), flags);
    assert_eq!(filter.is_optional(), flags & H5Z_FLAG_OPTIONAL != 0);
    assert_eq!(filter.recorded_name(), name);
    assert_eq!(filter.client_data(), values);
}

#[rstest]
#[case::deflate(
    FilterKind::Deflate(DeflateLevel::Nine),
    FilterId::Deflate,
    FilterParameters::Deflate(DeflateLevel::Nine)
)]
#[case::shuffle(FilterKind::Shuffle, FilterId::Shuffle, FilterParameters::Shuffle(NonZeroU32::new(4).unwrap()))]
#[case::fletcher32(
    FilterKind::Fletcher32,
    FilterId::Fletcher32,
    FilterParameters::Fletcher32
)]
#[case::scale_offset(
    FilterKind::scale_offset(ScaleOffset::Integer(0)),
    FilterId::ScaleOffset,
    FilterParameters::ScaleOffset(ScaleOffset::Integer(0))
)]
#[case::lzf(FilterKind::Lzf, FilterId::Lzf, FilterParameters::Lzf)]
#[cfg_attr(
    feature = "zfp",
    case::zfp(
        FilterKind::Zfp(ZfpRate::try_from(16.0).unwrap()),
        FilterId::Zfp,
        FilterParameters::Zfp(ZfpRate::try_from(16.0).unwrap())
    )
)]
fn staged_filters_preserve_configured_parameters(
    #[case] kind: FilterKind,
    #[case] expected_id: FilterId,
    #[case] expected_parameters: FilterParameters,
    #[values(false, true)] optional: bool,
) {
    let filter = Filter::from_staged(FilterSpec { kind, optional }, || {
        Ok(NonZeroU32::new(4).unwrap())
    })
    .unwrap();
    assert_eq!(filter.id(), expected_id);
    assert_eq!(filter.recorded_name(), None);
    assert_eq!(filter.parameters(), expected_parameters);
    assert!(filter.client_data().is_empty());
    assert_eq!(filter.is_optional(), optional);
    assert_eq!(filter.flags(), if optional { H5Z_FLAG_OPTIONAL } else { 0 });
}

#[rstest]
#[case::excess_deflate(FilterId::Deflate, vec![6, 7], FormatError::InvalidFilterParameterCount { filter_id: FILTER_DEFLATE, expected: 1, actual: 2 })]
#[case::missing_shuffle(FilterId::Shuffle, vec![], FormatError::InvalidFilterParameterCount { filter_id: FILTER_SHUFFLE, expected: 1, actual: 0 })]
#[case::excess_shuffle(FilterId::Shuffle, vec![4, 8], FormatError::InvalidFilterParameterCount { filter_id: FILTER_SHUFFLE, expected: 1, actual: 2 })]
#[case::zero_shuffle_width(FilterId::Shuffle, vec![0], FormatError::InvalidShuffleElementSize { size: 0 })]
#[case::excess_fletcher32(FilterId::Fletcher32, vec![1], FormatError::InvalidFilterParameterCount { filter_id: FILTER_FLETCHER32, expected: 0, actual: 1 })]
#[case::short_scale_offset(FilterId::ScaleOffset, vec![2, 0], FormatError::InvalidFilterParameterCount { filter_id: FILTER_SCALEOFFSET, expected: 20, actual: 2 })]
fn rejects_malformed_known_parameters(
    #[case] id: FilterId,
    #[case] values: Vec<u32>,
    #[case] expected: FormatError,
) {
    assert_eq!(
        Filter::from_description(FilterDescription {
            filter_id: id.get(),
            name: None,
            flags: 0,
            client_data: values,
        })
        .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::above_level_limit(10)]
#[case::above_byte_limit(256)]
#[case::field_limit(u32::MAX)]
fn rejects_invalid_deflate_metadata(#[case] level: u32) {
    assert_eq!(
        Filter::from_description(FilterDescription {
            filter_id: FILTER_DEFLATE,
            name: None,
            flags: 0,
            client_data: vec![level],
        })
        .unwrap_err(),
        FormatError::InvalidDeflateLevel { level }
    );
}

#[rstest]
#[case::excess_integer_precision(1, 33, FormatError::InvalidScaleOffsetIntegerPrecision { bits: 33, element_size: 4 })]
#[case::zero_element_count(2, 0, FormatError::InvalidScaleOffsetElementCount { count: 0 })]
#[case::invalid_mode(3, 2, FormatError::InvalidScaleOffsetMode { mode: 2, class: 2 })]
#[case::zero_element_size(4, 0, FormatError::InvalidScaleOffsetElementSize { size: 0 })]
#[case::oversized_element(4, 9, FormatError::InvalidScaleOffsetElementSize { size: 9 })]
#[case::invalid_sign(5, 2, FormatError::InvalidScaleOffsetIntegerSign { sign: 2 })]
#[case::invalid_byte_order(6, 2, FormatError::InvalidScaleOffsetByteOrder { order: 2 })]
#[case::invalid_fill_availability(7, 2, FormatError::InvalidScaleOffsetFillAvailability { value: 2 })]
fn rejects_invalid_scale_offset_fields(
    #[case] index: usize,
    #[case] value: u32,
    #[case] expected: FormatError,
) {
    let mut values = scale_offset_values();
    values[index] = value;
    assert_eq!(
        FilterParameters::parse(FilterId::ScaleOffset, &values).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::one_byte(1)]
#[case::three_bytes(3)]
#[case::five_bytes(5)]
fn rejects_invalid_scale_offset_float_size(#[case] size: u32) {
    let mut values = scale_offset_values();
    values[0] = 0;
    values[3] = 1;
    values[4] = size;
    assert_eq!(
        FilterParameters::parse(FilterId::ScaleOffset, &values).unwrap_err(),
        FormatError::InvalidScaleOffsetFloatSize { size }
    );
}

#[rstest]
#[case::decimal_scale(0, Some(ScaleOffset::FloatDScale(-2)))]
#[case::opaque_mode_one(1, None)]
fn distinguishes_supported_scale_offset_modes(
    #[case] mode: u32,
    #[case] expected: Option<ScaleOffset>,
    #[values(0, u32::MAX)] sign: u32,
) {
    let mut values = scale_offset_values();
    values[0] = mode;
    values[1] = u32::from_ne_bytes((-2_i32).to_ne_bytes());
    values[3] = 1;
    values[5] = sign;
    let filter = Filter::from_description(FilterDescription {
        filter_id: FILTER_SCALEOFFSET,
        name: None,
        flags: 0,
        client_data: values.clone(),
    })
    .unwrap();
    assert_eq!(filter.id(), FilterId::ScaleOffset);
    assert_eq!(filter.client_data(), values);
    match (filter.parameters(), expected) {
        (FilterParameters::ScaleOffset(parsed_mode), Some(mode)) => {
            assert_eq!(parsed_mode, mode)
        }
        (FilterParameters::Opaque, None) => {}
        (parsed, expected) => panic!("expected {expected:?}, got {parsed:?}"),
    }
}

fn scale_offset_values() -> Vec<u32> {
    let mut values = vec![0; 20];
    values[..8].copy_from_slice(&[2, 0, 4, 0, 4, 1, 0, 1]);
    values
}
