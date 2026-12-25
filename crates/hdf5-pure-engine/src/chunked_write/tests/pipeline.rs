use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_filter::__private::{
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_LZF, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
};
use hdf5_pure_format::__private::{ChunkedLayoutFlags, DONT_FILTER_PARTIAL_BOUND_CHUNKS};
use rstest::rstest;

use super::super::ChunkOptions;
use super::super::FilterKind;
use super::super::FilterSpec;
use super::super::PartialEdgeFiltering;
use super::super::PartialEdgeFilteringExt as _;
use super::support;
use crate::error::FormatError;
use crate::scaleoffset::FillAvailability;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};

#[test]
fn chunk_writer_reports_the_filter_count_and_limit() {
    // "The Data Storage - Filter Pipeline Message" in the format specification, version 4.0,
    // limits the version 2 filter count to 32.
    const MAX_FILTERS: usize = 32;
    let options = ChunkOptions {
        filters: vec![
            FilterSpec {
                kind: FilterKind::Fletcher32,
                optional: false,
            };
            MAX_FILTERS + 1
        ],
        ..ChunkOptions::default()
    };

    assert_eq!(
        options
            .build_pipeline(&support::basic_chunk_context(&[4], 4), FillPattern::ZERO)
            .unwrap_err(),
        FormatError::InvalidFilterPipelineField {
            field: "filter count",
            value: MAX_FILTERS + 1,
            maximum: MAX_FILTERS,
        }
    );
}

#[rstest]
#[case::one_dimensional(&[0])]
#[case::zero_last(&[4, 0])]
#[case::zero_first(&[0, 4])]
fn auto_chunking_a_zero_element_shape_is_rejected(#[case] shape: &[u64]) {
    let auto = ChunkOptions {
        chunk_dims: None,
        ..Default::default()
    };
    let unlimited = vec![MaxExtent::unlimited(); shape.len()];
    let extent = Dataspace::simple(shape.to_vec(), Some(unlimited)).unwrap();
    assert_eq!(
        auto.validate_geometry(&extent).unwrap_err(),
        "a zero-element dataset must be given explicit chunk dimensions (its shape has none to derive)"
    );
    assert_eq!(auto.resolve_chunk_dims(shape), shape);

    // The explicit control uses shape [0] with chunks of 512 elements.
    let explicit = ChunkOptions {
        chunk_dims: Some(vec![512]),
        ..Default::default()
    };
    let unlimited = Dataspace::simple(vec![0], Some(vec![MaxExtent::unlimited()])).unwrap();
    explicit.validate_geometry(&unlimited).unwrap();
    let bounded = Dataspace::simple(vec![0], None).unwrap();
    explicit.validate_geometry(&bounded).unwrap();
}

#[test]
fn chunk_options_auto_dims() {
    let options = support::filtered(&[FilterKind::Deflate(DeflateLevel::Six)]);
    let dims = options.resolve_chunk_dims(&[100, 50]);
    assert_eq!(dims, vec![100, 50]);
}

// Undefined fill availability requires omitting the fill value from the filter parameters.
#[test]
fn the_scale_offset_fill_availability_reaches_the_filter_parameters() {
    let ctx = support::f64_chunk_context(&[8]);
    let elem = NonZeroUsize::new(8).expect("8 is non-zero");
    let fill = 2.5f64.to_le_bytes();
    let parms = |fill_availability, fill: FillPattern<'_>| {
        let options = support::filtered(&[FilterKind::ScaleOffset(
            ScaleOffset::FloatDScale(2),
            fill_availability,
        )]);
        let pl = options.build_pipeline(&ctx, fill).unwrap().unwrap();
        let f = pl
            .filters()
            .iter()
            .find(|f| f.filter_id == FILTER_SCALEOFFSET)
            .expect("the scale-offset filter");
        // FILAVAIL, then the two entries the value can occupy.
        (f.client_data[7], f.client_data[8], f.client_data[9])
    };

    // 2.5 as an `f64` bit pattern, split across the two entries.
    let bits = 2.5f64.to_bits();
    assert_eq!(
        parms(
            FillAvailability::Defined,
            FillPattern::new(FillTime::IfSet, Some(&fill), elem)
        ),
        (1, bits as u32, (bits >> 32) as u32)
    );
    // The library default is a defined fill value of zero.
    assert_eq!(
        parms(FillAvailability::Defined, FillPattern::ZERO),
        (1, 0, 0)
    );
    // Undefined records neither, even when a fill value is available.
    assert_eq!(
        parms(
            FillAvailability::Undefined,
            FillPattern::new(FillTime::IfSet, Some(&fill), elem)
        ),
        (0, 0, 0)
    );
    // Defined availability requires a readable fill value.
    let options = support::filtered(&[FilterKind::ScaleOffset(
        ScaleOffset::FloatDScale(2),
        FillAvailability::Defined,
    )]);
    assert!(matches!(
        options.build_pipeline(&ctx, FillPattern::UNKNOWN),
        Err(FormatError::UnreadableFillValue)
    ));
    // Undefined availability permits an unreadable fill value.
    let undefined = support::filtered(&[FilterKind::ScaleOffset(
        ScaleOffset::FloatDScale(2),
        FillAvailability::Undefined,
    )]);
    let pipeline = undefined
        .build_pipeline(&ctx, FillPattern::UNKNOWN)
        .unwrap()
        .unwrap();
    assert_eq!(pipeline.filters().len(), 1);
    assert_eq!(pipeline.filters()[0].filter_id, FILTER_SCALEOFFSET);
    assert_eq!(&pipeline.filters()[0].client_data[7..10], &[0, 0, 0]);

    // Check the builder default independently of native feature and target availability.
    let mut db = DatasetBuilder::new("d");
    db.with_scale_offset(ScaleOffset::FloatDScale(2));
    assert_eq!(
        db.chunk_options.filters,
        vec![FilterSpec {
            kind: FilterKind::ScaleOffset(ScaleOffset::FloatDScale(2), FillAvailability::Defined),
            optional: false,
        }]
    );
    // Deflate permits an unreadable fill value.
    let plain = support::filtered(&[FilterKind::Deflate(DeflateLevel::Six)]);
    let pipeline = plain
        .build_pipeline(&ctx, FillPattern::UNKNOWN)
        .unwrap()
        .unwrap();
    assert_eq!(pipeline.filters().len(), 1);
    assert_eq!(pipeline.filters()[0].filter_id, FILTER_DEFLATE);
    assert_eq!(pipeline.filters()[0].client_data, [6]);
}

#[rstest]
#[case::u64_overflow(&[u64::MAX, 2])]
#[case::exceeds_u32_max(&[u64::from(u32::MAX) + 1])]
fn scale_offset_pipeline_rejects_overflowing_or_too_many_chunk_elements(
    #[case] chunk_dims: &[u64],
) {
    let options = support::filtered(&[FilterKind::ScaleOffset(
        ScaleOffset::FloatDScale(2),
        FillAvailability::Defined,
    )]);
    let error = options
        .build_pipeline(&support::f64_chunk_context(chunk_dims), FillPattern::ZERO)
        .unwrap_err();
    assert_eq!(
        error,
        FormatError::FilterError("scale-offset: chunk has too many elements".into())
    );
}

#[rstest]
#[case::level_zero(DeflateLevel::Zero)]
#[case::level_six(DeflateLevel::Six)]
#[case::level_nine(DeflateLevel::Nine)]
fn pipeline_preserves_deflate_level_parameters(#[case] level: DeflateLevel) {
    let options = support::filtered(&[FilterKind::Deflate(level)]);
    assert_eq!(options.filters[0].kind, FilterKind::Deflate(level));
    let pl = options
        .build_pipeline(&support::basic_chunk_context(&[], 8), FillPattern::ZERO)
        .unwrap()
        .unwrap();
    assert_eq!(pl.filters().len(), 1);
    assert_eq!(pl.filters()[0].filter_id, FILTER_DEFLATE);
    assert_eq!(pl.filters()[0].client_data, [u32::from(level.get())]);
}

#[test]
fn chunk_options_pipeline_shuffle_deflate_fletcher32() {
    let options = support::filtered(&[
        FilterKind::Shuffle,
        FilterKind::Deflate(DeflateLevel::Six),
        FilterKind::Fletcher32,
    ]);
    let pl = options
        .build_pipeline(&support::basic_chunk_context(&[], 8), FillPattern::ZERO)
        .unwrap()
        .unwrap();
    assert_eq!(pl.filters().len(), 3);
    assert_eq!(pl.filters()[0].filter_id, FILTER_SHUFFLE);
    assert_eq!(pl.filters()[1].filter_id, FILTER_DEFLATE);
    assert_eq!(pl.filters()[2].filter_id, FILTER_FLETCHER32);
}

// Repeated setters replace the earlier level at its original position.
#[test]
fn setting_filters_places_them_in_canonical_order_whatever_order_they_arrive_in() {
    let ids = |o: &ChunkOptions| -> Vec<FilterId> {
        o.filters.iter().map(|f| f.kind.filter_id()).collect()
    };
    let canonical = [FilterId::Shuffle, FilterId::Deflate, FilterId::Fletcher32];

    assert_eq!(
        ids(&support::filtered(&[
            FilterKind::Shuffle,
            FilterKind::Deflate(DeflateLevel::Six),
            FilterKind::Fletcher32,
        ])),
        canonical
    );
    assert_eq!(
        ids(&support::filtered(&[
            FilterKind::Fletcher32,
            FilterKind::Deflate(DeflateLevel::Six),
            FilterKind::Shuffle,
        ])),
        canonical
    );

    // Repeating a filter updates its parameters and preserves a single pipeline entry.
    let twice = support::filtered(&[
        FilterKind::Deflate(DeflateLevel::One),
        FilterKind::Shuffle,
        FilterKind::Deflate(DeflateLevel::Nine),
    ]);
    assert_eq!(ids(&twice), [FilterId::Shuffle, FilterId::Deflate]);
    assert_eq!(
        twice.filters[1].kind,
        FilterKind::Deflate(DeflateLevel::Nine)
    );
}

// Place Fletcher32 between shuffle and deflate to make pipeline ordering observable.
#[test]
fn a_pushed_pipeline_keeps_its_order_and_its_optional_flags() {
    let mut options = ChunkOptions::default();
    for (kind, optional) in [
        (FilterKind::Shuffle, true),
        (FilterKind::Fletcher32, false),
        (FilterKind::Deflate(DeflateLevel::Four), true),
    ] {
        options.push_filter(FilterSpec { kind, optional });
    }

    let pl = options
        .build_pipeline(&support::basic_chunk_context(&[], 8), FillPattern::ZERO)
        .unwrap()
        .unwrap();
    let stored: Vec<(u16, u16)> = pl
        .filters()
        .iter()
        .map(|f| (f.filter_id, f.flags))
        .collect();
    assert_eq!(
        stored,
        [
            (FILTER_SHUFFLE, 1),
            (FILTER_FLETCHER32, 0),
            (FILTER_DEFLATE, 1),
        ]
    );
}

#[rstest]
#[case::lzf_deflate(&[FilterKind::Lzf, FilterKind::Deflate(DeflateLevel::Six)], "lzf and deflate cannot be combined on one dataset")]
#[case::shuffle_scale_offset(&[FilterKind::Shuffle, FilterKind::ScaleOffset(ScaleOffset::FloatDScale(2), FillAvailability::Defined)], "shuffle and scale-offset cannot be combined on one dataset")]
fn conflicting_filter_requests_report_both_filter_names(
    #[case] filters: &[FilterKind],
    #[case] expected: &str,
) {
    let error = support::filtered(filters)
        .build_pipeline(&support::f64_chunk_context(&[64]), FillPattern::ZERO)
        .unwrap_err();
    assert_eq!(error, FormatError::FilterError(expected.into()));
}

#[test]
fn compatible_filter_requests_build_pipelines() {
    let so = FilterKind::ScaleOffset(ScaleOffset::FloatDScale(2), FillAvailability::Defined);
    let cases: &[(ChunkOptions, &[u16])] = &[
        (
            support::filtered(&[FilterKind::Shuffle, FilterKind::Deflate(DeflateLevel::Six)]),
            &[FILTER_SHUFFLE, FILTER_DEFLATE],
        ),
        (
            support::filtered(&[FilterKind::Shuffle, FilterKind::Lzf]),
            &[FILTER_SHUFFLE, FILTER_LZF],
        ),
        (
            support::filtered(&[so, FilterKind::Deflate(DeflateLevel::Six)]),
            &[FILTER_SCALEOFFSET, FILTER_DEFLATE],
        ),
        (
            support::filtered(&[so, FilterKind::Lzf, FilterKind::Fletcher32]),
            &[FILTER_SCALEOFFSET, FILTER_LZF, FILTER_FLETCHER32],
        ),
    ];

    for (options, expected) in cases {
        let pl = options
            .build_pipeline(&support::f64_chunk_context(&[64]), FillPattern::ZERO)
            .unwrap()
            .unwrap();
        let ids: Vec<u16> = pl.filters().iter().map(|f| f.filter_id).collect();
        assert_eq!(&ids, expected);
    }
}

#[rstest]
#[case::apply(PartialEdgeFiltering::Apply, ChunkedLayoutFlags::NONE)]
#[case::skip(
    PartialEdgeFiltering::Skip,
    ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS)
)]
fn partial_edge_filtering_round_trips_layout_flags(
    #[case] policy: PartialEdgeFiltering,
    #[case] flags: ChunkedLayoutFlags,
) {
    assert_eq!(policy.layout_flags(), flags);
    assert_eq!(PartialEdgeFiltering::from_layout_flags(flags), policy);
}
