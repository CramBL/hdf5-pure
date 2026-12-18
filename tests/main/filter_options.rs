use core::num::NonZeroU32;

use hdf5_pure::DatasetBuilder;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FilterDisposition;
use hdf5_pure::FormatError;
use hdf5_pure::ScaleOffset;
#[cfg(feature = "zfp")]
use hdf5_pure::ZfpRate;
use hdf5_pure::{CustomFilterId, Dataset, Error, FilterId, FilterParameters};
use rstest::rstest;
use test_util::filter_pipeline::{Pipeline, Version};
use test_util::object_header::v2;

#[rstest]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[case::level_zero(DeflateLevel::Zero)]
#[case::level_six(DeflateLevel::Six)]
#[case::level_nine(DeflateLevel::Nine)]
fn deflate_preserves_typed_level(
    #[case] level: DeflateLevel,
    #[values(false, true)] shuffle: bool,
    #[values(false, true)] staged: bool,
) {
    let configure = |builder: &mut DatasetBuilder| {
        builder.with_data::<i32>(&[1, 2, 3, 4]).with_deflate(level);
        if shuffle {
            builder.with_shuffle();
        }
    };
    let file = if staged {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("staged.h5");
        FileBuilder::new().write(&path).unwrap();
        {
            let file = File::open_rw(&path).unwrap();
            file.root().create_dataset("data", configure).unwrap();
            file.commit().unwrap();
        }
        File::from_bytes(std::fs::read(path).unwrap()).unwrap()
    } else {
        let mut builder = FileBuilder::new();
        configure(builder.create_dataset("data"));
        File::from_bytes(builder.finish().unwrap()).unwrap()
    };
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert_eq!(
        dataset
            .filter_pipeline()
            .unwrap()
            .last()
            .unwrap()
            .parameters(),
        FilterParameters::Deflate(level)
    );
    assert_eq!(
        dataset
            .filter_pipeline()
            .unwrap()
            .last()
            .unwrap()
            .client_data(),
        [u32::from(level.get())]
    );
}

#[rstest]
#[case::chunks(FilterAccessor::Chunks)]
#[case::filters(FilterAccessor::Filters)]
#[case::pipeline(FilterAccessor::Pipeline)]
fn filter_accessors_report_malformed_pipeline_headers(
    #[case] accessor: FilterAccessor,
    #[values(
        MalformedFilter::ReservedFlags,
        MalformedFilter::ReservedId,
        MalformedFilter::UnknownVersion
    )]
    malformed: MalformedFilter,
) {
    let (dataset, expected) = dataset_with_malformed_filter(malformed);
    assert_eq!(accessor.format_error(&dataset), expected);
}

#[rstest]
#[case::chunks(FilterAccessor::Chunks)]
#[case::pipeline(FilterAccessor::Pipeline)]
fn filter_pipeline_and_chunks_report_malformed_client_data(
    #[case] accessor: FilterAccessor,
    #[values(
        MalformedFilter::ExcessDeflateParameters,
        MalformedFilter::InvalidDeflateLevel,
        MalformedFilter::ZeroShuffleSize
    )]
    malformed: MalformedFilter,
) {
    let (dataset, expected) = dataset_with_malformed_filter(malformed);
    assert_eq!(accessor.format_error(&dataset), expected);
}

#[rstest]
#[case::excess_deflate_parameters(MalformedFilter::ExcessDeflateParameters, FilterId::Deflate)]
#[case::invalid_deflate_level(MalformedFilter::InvalidDeflateLevel, FilterId::Deflate)]
#[case::zero_shuffle_size(MalformedFilter::ZeroShuffleSize, FilterId::Shuffle)]
fn dataset_filters_returns_ids_despite_malformed_client_data(
    #[case] malformed: MalformedFilter,
    #[case] expected_id: FilterId,
) {
    let (dataset, expected_err) = dataset_with_malformed_filter(malformed);
    assert_eq!(dataset.filters().unwrap(), [expected_id]);
    assert_eq!(
        FilterAccessor::Pipeline.format_error(&dataset),
        expected_err
    );
}

#[test]
fn deflate_without_client_data_defaults_to_level_six() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shuffle();
    let mut bytes = builder.finish().unwrap();
    let mut fixture = Pipeline::new(Version::Two);
    fixture.push(1, None, 0, &[]).unwrap();
    replace_pipeline(&mut bytes, &fixture.build());
    let dataset = File::from_bytes(bytes).unwrap().dataset("data").unwrap();
    let pipeline = dataset.filter_pipeline().unwrap();
    assert_eq!(pipeline.len(), 1);
    assert_eq!(pipeline[0].id(), FilterId::Deflate);
    assert_eq!(
        pipeline[0].parameters(),
        FilterParameters::Deflate(DeflateLevel::Six)
    );
    assert!(pipeline[0].client_data().is_empty());
}

fn dataset_with_malformed_filter(malformed: MalformedFilter) -> (Dataset, FormatError) {
    let (id, values, expected) = match malformed {
        MalformedFilter::InvalidDeflateLevel => {
            (1, vec![10], FormatError::InvalidDeflateLevel { level: 10 })
        }
        MalformedFilter::ExcessDeflateParameters => (
            1,
            vec![1, 2],
            FormatError::InvalidFilterParameterCount {
                filter_id: 1,
                expected: 1,
                actual: 2,
            },
        ),
        MalformedFilter::ReservedFlags => (
            2,
            vec![4],
            FormatError::InvalidFilterFlags {
                filter_id: 2,
                flags: 0x0100,
            },
        ),
        MalformedFilter::ReservedId => (2, vec![4], FormatError::InvalidFilterId { id: 0 }),
        MalformedFilter::UnknownVersion => {
            (2, vec![4], FormatError::InvalidFilterPipelineVersion(99))
        }
        MalformedFilter::ZeroShuffleSize => (
            2,
            vec![0],
            FormatError::InvalidShuffleElementSize { size: 0 },
        ),
    };
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_lzf();
    let mut bytes = builder.finish().unwrap();
    let mut fixture = Pipeline::new(Version::Two);
    fixture.push(id, None, 0, &values).unwrap();
    let mut body = fixture.build();
    match malformed {
        MalformedFilter::ReservedFlags => body[5] = 1,
        MalformedFilter::ReservedId => body[2] = 0,
        MalformedFilter::UnknownVersion => body[0] = 99,
        _ => {}
    }
    replace_pipeline(&mut bytes, &body);
    let dataset = File::from_bytes(bytes).unwrap().dataset("data").unwrap();
    (dataset, expected)
}

#[rstest]
#[case::version_one_count(
    pipeline_with_excessive_count(Version::One),
    excessive_filter_count_error()
)]
#[case::version_two_count(
    pipeline_with_excessive_count(Version::Two),
    excessive_filter_count_error()
)]
#[case::version_one_name(pipeline_with_invalid_name(Version::One), invalid_filter_name_error())]
#[case::version_two_name(pipeline_with_invalid_name(Version::Two), invalid_filter_name_error())]
#[case::version_one_incomplete_reserved_bytes(
    pipeline_with_excessive_count(Version::One)[..V1_PIPELINE_PREFIX - 1].to_vec(),
    FormatError::UnexpectedEof { expected: V1_PIPELINE_PREFIX, available: V1_PIPELINE_PREFIX - 1 }
)]
#[case::missing_count(
    vec![UNSUPPORTED_VERSION],
    FormatError::UnexpectedEof { expected: V2_PIPELINE_PREFIX, available: FILTER_COUNT_AT }
)]
#[case::unknown_version(
    vec![UNSUPPORTED_VERSION, MAX_FILTER_COUNT + 1],
    FormatError::InvalidFilterPipelineVersion(UNSUPPORTED_VERSION)
)]
fn filter_accessors_preserve_pipeline_parse_errors(
    #[case] body: Vec<u8>,
    #[case] expected: FormatError,
    #[values(
        FilterAccessor::Chunks,
        FilterAccessor::Filters,
        FilterAccessor::Pipeline
    )]
    accessor: FilterAccessor,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_lzf()
        .with_shuffle()
        .with_fletcher32();
    let mut bytes = builder.finish().unwrap();
    replace_pipeline(&mut bytes, &body);
    let dataset = File::from_bytes(bytes).unwrap().dataset("data").unwrap();

    assert_eq!(accessor.format_error(&dataset), expected);
}

#[rstest]
#[case::zfp_non_rate(32013, FilterId::Zfp)]
#[case::custom(40000, FilterId::Custom(CustomFilterId::try_from(40000).unwrap()))]
fn opaque_filter_metadata_is_lossless(
    #[case] raw: u16,
    #[case] id: FilterId,
    #[values(0x80, 0x81)] flags: u8,
) {
    let values = vec![u32::MAX, 0, 7];
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_lzf();
    let mut bytes = builder.finish().unwrap();
    let mut fixture = Pipeline::new(Version::Two);
    fixture.push(raw, Some("xyz"), flags, &values).unwrap();
    replace_pipeline(&mut bytes, &fixture.build());
    let dataset = File::from_bytes(bytes).unwrap().dataset("data").unwrap();
    assert_eq!(dataset.filters().unwrap(), [id]);
    let pipeline = dataset.filter_pipeline().unwrap();
    assert_eq!(pipeline.len(), 1);
    assert_eq!(pipeline[0].id(), id);
    assert_eq!(pipeline[0].parameters(), FilterParameters::Opaque);
    assert_eq!(pipeline[0].recorded_name(), Some("xyz"));
    assert_eq!(pipeline[0].flags(), u16::from(flags));
    assert_eq!(
        pipeline[0].is_optional(),
        u16::from(flags) & hdf5_pure_filter::__private::H5Z_FLAG_OPTIONAL != 0
    );
    assert_eq!(pipeline[0].client_data(), values);
    let chunks = dataset.chunks().unwrap();
    assert_eq!(chunks.len(), 1);
    let (filter, disposition) = chunks[0].filters().filter(0).unwrap();
    assert_eq!(filter, &pipeline[0]);
    assert_eq!(disposition, FilterDisposition::Applied);
}

#[test]
fn lzf_pipeline_roundtrips_lzf_parameters() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_lzf();
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("data").unwrap();
    let pipeline = dataset.filter_pipeline().unwrap();
    assert_eq!(pipeline.len(), 1);
    assert_eq!(pipeline[0].id(), FilterId::Lzf);
    assert_eq!(pipeline[0].parameters(), FilterParameters::Lzf);
    assert_eq!(pipeline[0].recorded_name(), Some("lzf"));
    assert_eq!(pipeline[0].client_data(), [4, 0x0105, 16]);
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_pipeline_roundtrips_rate_parameters() {
    let rate = ZfpRate::try_from(16.0).unwrap();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<f32>(&[1.0, 2.0, 3.0, 4.0])
        .with_chunks(&[4])
        .with_zfp(rate);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("data").unwrap();
    let pipeline = dataset.filter_pipeline().unwrap();
    assert_eq!(pipeline.len(), 1);
    assert_eq!(pipeline[0].id(), FilterId::Zfp);
    assert_eq!(pipeline[0].parameters(), FilterParameters::Zfp(rate));
    assert_eq!(pipeline[0].recorded_name(), Some("zfp"));
}

#[rstest]
#[case::known_szip(4, None, FilterId::Szip, None, "unsupported filter: szip (id 4)")]
#[case::custom_with_recorded_name(
    32001,
    Some("blosc"),
    FilterId::Custom(CustomFilterId::try_from(32001).unwrap()),
    Some("blosc"),
    "unsupported filter: \"blosc\" (id 32001)"
)]
#[case::custom_without_recorded_name(
    40000,
    None,
    FilterId::Custom(CustomFilterId::try_from(40000).unwrap()),
    None,
    "unsupported filter: 40000"
)]
fn reading_unsupported_filter_reports_id_recorded_name_and_display(
    #[case] raw_id: u16,
    #[case] recorded_name: Option<&str>,
    #[case] expected_id: FilterId,
    #[case] expected_name: Option<&str>,
    #[case] expected_display: &str,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_lzf();
    let mut bytes = builder.finish().unwrap();
    let mut fixture = Pipeline::new(Version::Two);
    fixture.push(raw_id, recorded_name, 0, &[]).unwrap();
    replace_pipeline(&mut bytes, &fixture.build());
    let dataset = File::from_bytes(bytes).unwrap().dataset("data").unwrap();

    let err = dataset.read::<i32>().unwrap_err();
    let Error::Format(format_err) = &err else {
        panic!("expected Format error, got {err:?}");
    };
    assert_eq!(
        format_err,
        &FormatError::UnsupportedFilter {
            id: expected_id,
            name: expected_name.map(str::to_owned),
        }
    );
    assert_eq!(format_err.to_string(), expected_display);
}

#[rstest]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::shuffle_deflate(
        StagedPipelineCase::ShuffleDeflate,
        vec![FilterId::Shuffle, FilterId::Deflate],
        vec![
            FilterParameters::Shuffle(NonZeroU32::new(4).unwrap()),
            FilterParameters::Deflate(DeflateLevel::Nine),
        ],
        vec![false, false],
    )
)]
#[case::shuffle_lzf_fletcher32(
    StagedPipelineCase::ShuffleLzfFletcher32,
    vec![FilterId::Shuffle, FilterId::Lzf, FilterId::Fletcher32],
    vec![
        FilterParameters::Shuffle(NonZeroU32::new(4).unwrap()),
        FilterParameters::Lzf,
        FilterParameters::Fletcher32,
    ],
    vec![false, true, false],
)]
#[case::scale_offset_fletcher32(
    StagedPipelineCase::ScaleOffsetFletcher32,
    vec![FilterId::ScaleOffset, FilterId::Fletcher32],
    vec![
        FilterParameters::ScaleOffset(ScaleOffset::Integer(0)),
        FilterParameters::Fletcher32,
    ],
    vec![false, false],
)]
#[cfg_attr(
    feature = "zfp",
    case::zfp(
        StagedPipelineCase::Zfp,
        vec![FilterId::Zfp],
        vec![FilterParameters::Zfp(ZfpRate::try_from(16.0).unwrap())],
        vec![false],
    )
)]
fn staged_filter_pipeline_reports_configured_parameters_before_commit(
    #[case] case: StagedPipelineCase,
    #[case] expected_ids: Vec<FilterId>,
    #[case] expected_parameters: Vec<FilterParameters>,
    #[case] expected_optional: Vec<bool>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged.h5");
    FileBuilder::new().write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let dataset = file
        .root()
        .create_dataset("data", |builder| case.configure(builder))
        .unwrap();
    assert_eq!(dataset.filters().unwrap(), expected_ids);
    let staged = dataset.filter_pipeline().unwrap();
    assert_eq!(
        staged.iter().map(|filter| filter.id()).collect::<Vec<_>>(),
        expected_ids
    );
    assert_eq!(
        staged
            .iter()
            .map(|filter| filter.parameters())
            .collect::<Vec<_>>(),
        expected_parameters
    );
    assert_eq!(
        staged
            .iter()
            .map(|filter| filter.is_optional())
            .collect::<Vec<_>>(),
        expected_optional
    );
    for filter in &staged {
        assert_eq!(filter.recorded_name(), None);
        assert!(filter.client_data().is_empty());
        assert!(!filter.to_string().contains("[pending]"));
    }

    file.commit().unwrap();
    let committed = dataset.filter_pipeline().unwrap();
    assert_eq!(
        committed
            .iter()
            .map(|filter| filter.id())
            .collect::<Vec<_>>(),
        expected_ids
    );
    assert_eq!(
        committed
            .iter()
            .map(|filter| filter.parameters())
            .collect::<Vec<_>>(),
        expected_parameters
    );
    assert_eq!(
        committed
            .iter()
            .map(|filter| filter.flags())
            .collect::<Vec<_>>(),
        staged
            .iter()
            .map(|filter| filter.flags())
            .collect::<Vec<_>>()
    );
}

#[derive(Clone, Copy)]
enum StagedPipelineCase {
    ScaleOffsetFletcher32,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    ShuffleDeflate,
    ShuffleLzfFletcher32,
    #[cfg(feature = "zfp")]
    Zfp,
}

impl StagedPipelineCase {
    fn configure(self, builder: &mut DatasetBuilder) {
        match self {
            Self::ScaleOffsetFletcher32 => {
                builder
                    .with_data::<i32>(&[1, 2, 3, 4])
                    .with_scale_offset(ScaleOffset::Integer(0))
                    .with_fletcher32();
            }
            #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
            Self::ShuffleDeflate => {
                builder
                    .with_data::<i32>(&[1, 2, 3, 4])
                    .with_shuffle()
                    .with_deflate(DeflateLevel::Nine);
            }
            Self::ShuffleLzfFletcher32 => {
                builder
                    .with_data::<i32>(&[1, 2, 3, 4])
                    .with_shuffle()
                    .with_lzf()
                    .with_fletcher32();
            }
            #[cfg(feature = "zfp")]
            Self::Zfp => {
                builder
                    .with_data::<f32>(&[1.0, 2.0, 3.0, 4.0])
                    .with_chunks(&[4])
                    .with_zfp(ZfpRate::try_from(16.0).unwrap());
            }
        }
    }
}

#[derive(Clone, Copy)]
enum FilterAccessor {
    Chunks,
    Filters,
    Pipeline,
}

impl FilterAccessor {
    fn format_error(self, dataset: &Dataset) -> FormatError {
        let error = match self {
            Self::Chunks => dataset.chunks().unwrap_err(),
            Self::Filters => dataset.filters().unwrap_err(),
            Self::Pipeline => dataset.filter_pipeline().unwrap_err(),
        };
        let Error::Format(error) = error else {
            panic!("expected format error, got {error:?}")
        };
        error
    }
}

#[derive(Clone, Copy)]
enum MalformedFilter {
    ExcessDeflateParameters,
    InvalidDeflateLevel,
    ReservedFlags,
    ReservedId,
    UnknownVersion,
    ZeroShuffleSize,
}

fn pipeline_with_excessive_count(version: Version) -> Vec<u8> {
    let mut bytes = Pipeline::new(version).build();
    bytes[FILTER_COUNT_AT] = MAX_FILTER_COUNT + 1;
    bytes
}

fn excessive_filter_count_error() -> FormatError {
    FormatError::InvalidFilterPipelineField {
        field: "filter count",
        value: usize::from(MAX_FILTER_COUNT) + 1,
        maximum: usize::from(MAX_FILTER_COUNT),
    }
}

fn pipeline_with_invalid_name(version: Version) -> Vec<u8> {
    let mut fixture = Pipeline::new(version);
    fixture.push(NAMED_FILTER_ID, Some("odd"), 0, &[]).unwrap();
    let mut bytes = fixture.build();
    let name_at = bytes.windows(3).position(|bytes| bytes == b"odd").unwrap();
    bytes[name_at] = 0xff;
    bytes
}

fn invalid_filter_name_error() -> FormatError {
    FormatError::InvalidFilterName {
        filter_id: NAMED_FILTER_ID,
        reason: "invalid UTF-8",
    }
}

// "The Data Storage - Filter Pipeline Message" in the format specification, version 4.0,
// defines the version 1 and 2 prefix fields and limits the filter count to 32.
const FILTER_COUNT_AT: usize = 1;
const MAX_FILTER_COUNT: u8 = 32;
const V1_PIPELINE_PREFIX: usize = 8;
const V2_PIPELINE_PREFIX: usize = 2;
const NAMED_FILTER_ID: u16 = 300;
const UNSUPPORTED_VERSION: u8 = 99;

fn replace_pipeline(bytes: &mut [u8], body: &[u8]) {
    let header = bytes
        .windows(v2::SIGNATURE.len())
        .rposition(|window| window == v2::SIGNATURE)
        .unwrap();
    test_util::object_header::v2::replace_message(
        bytes,
        header,
        test_util::object_header::MessageType::FILTER_PIPELINE,
        body,
    );
}
