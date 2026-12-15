use rstest::rstest;

use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::FileSpaceInfoVersion1Fields;
use hdf5_pure_core::{
    DecodedRelativeAddress, FileSpaceInfo, FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy,
    FormatError, RelativeAddress,
};

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr)]
#[case::page(FileSpaceStrategy::Page)]
#[case::aggr(FileSpaceStrategy::Aggr)]
#[case::none(FileSpaceStrategy::None)]
fn constructors_use_default_manager_settings_and_page_size(#[case] strategy: FileSpaceStrategy) {
    let settings = FileSpaceSettings::new(strategy);
    assert_eq!(settings.strategy(), strategy);
    assert!(!settings.persist());
    assert_eq!(settings.threshold(), 1);
    assert_eq!(settings.page_size(), FileSpacePageSize::DEFAULT);
}

#[test]
fn default_uses_fsm_aggr() {
    assert_eq!(
        FileSpaceSettings::default(),
        FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
    );
}

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr, true)]
#[case::page(FileSpaceStrategy::Page, true)]
#[case::aggr(FileSpaceStrategy::Aggr, false)]
#[case::none(FileSpaceStrategy::None, false)]
fn setters_normalize_manager_settings_and_retain_page_size(
    #[case] strategy: FileSpaceStrategy,
    #[case] has_managers: bool,
    #[values(false, true)] persist: bool,
    #[values(0, 1, 128, u64::MAX)] threshold: u64,
) {
    let page_size = FileSpacePageSize::try_from(8192).unwrap();
    let settings = FileSpaceSettings::new(strategy)
        .with_persistence(persist)
        .with_threshold(threshold)
        .with_page_size(page_size);
    assert_eq!(settings.strategy(), strategy);
    assert_eq!(settings.persist(), has_managers && persist);
    assert_eq!(
        settings.threshold(),
        if has_managers { threshold } else { 1 }
    );
    assert_eq!(settings.page_size(), page_size);
    assert_eq!(
        settings,
        FileSpaceSettings::new(strategy)
            .with_page_size(page_size)
            .with_threshold(threshold)
            .with_persistence(persist)
    );
    assert_eq!(
        settings.with_persistence(false).with_threshold(1),
        FileSpaceSettings::new(strategy).with_page_size(page_size)
    );
}

#[rstest]
#[case::minimum(FileSpacePageSize::MIN.get())]
#[case::irregular(3000)]
#[case::default(FileSpacePageSize::DEFAULT.get())]
#[case::maximum(FileSpacePageSize::MAX.get())]
fn settings_accept_checked_page_sizes(#[case] size: u64) {
    let settings =
        FileSpaceSettings::default().with_page_size(FileSpacePageSize::try_from(size).unwrap());
    assert_eq!(settings.page_size().get(), size);
}

#[rstest]
#[case::zero(0)]
#[case::below_minimum(FileSpacePageSize::MIN.get() - 1)]
#[case::above_maximum(FileSpacePageSize::MAX.get() + 1)]
fn page_size_construction_rejects_values_outside_supported_range(#[case] size: u64) {
    assert_eq!(
        FileSpacePageSize::try_from(size).unwrap_err(),
        FormatError::InvalidFileSpacePageSize(size)
    );
}

#[test]
fn settings_support_const_construction_and_accessors() {
    const SETTINGS: FileSpaceSettings = FileSpaceSettings::new(FileSpaceStrategy::Page)
        .with_persistence(true)
        .with_threshold(0)
        .with_page_size(FileSpacePageSize::MAX);
    const VALUES: (FileSpaceStrategy, bool, u64, FileSpacePageSize) = (
        SETTINGS.strategy(),
        SETTINGS.persist(),
        SETTINGS.threshold(),
        SETTINGS.page_size(),
    );
    assert_eq!(
        VALUES,
        (FileSpaceStrategy::Page, true, 0, FileSpacePageSize::MAX)
    );
}

#[rstest]
#[case::zero(
    0,
    "FileSpaceSettings { strategy: Page, persist: true, threshold: 0, page_size: FileSpacePageSize(4096) }"
)]
#[case::maximum(
    u64::MAX,
    "FileSpaceSettings { strategy: Page, persist: true, threshold: 18446744073709551615, page_size: FileSpacePageSize(4096) }"
)]
fn settings_debug_retains_scalar_thresholds(#[case] threshold: u64, #[case] expected: &str) {
    let settings = FileSpaceSettings::new(FileSpaceStrategy::Page)
        .with_persistence(true)
        .with_threshold(threshold);
    assert_eq!(format!("{settings:?}"), expected);
}

#[rstest]
#[case::minimum(FileSpacePageSize::MIN, 512, "512")]
#[case::default(FileSpacePageSize::DEFAULT, 4096, "4096")]
#[case::maximum(FileSpacePageSize::MAX, 1 << 30, "1073741824")]
fn page_size_converts_to_u64_and_displays_bytes(
    #[case] size: FileSpacePageSize,
    #[case] expected_u64: u64,
    #[case] expected_display: &str,
) {
    assert_eq!(u64::from(size), expected_u64);
    assert_eq!(size.to_string(), expected_display);
    assert_eq!(format!("{size:>12}"), format!("{expected_display:>12}"));
}

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr, "fsm-aggr")]
#[case::page(FileSpaceStrategy::Page, "page")]
#[case::aggr(FileSpaceStrategy::Aggr, "aggr")]
#[case::none(FileSpaceStrategy::None, "none")]
fn strategy_displays_kebab_case_name(#[case] strategy: FileSpaceStrategy, #[case] expected: &str) {
    assert_eq!(strategy.to_string(), expected);
    assert_eq!(format!("{strategy:>10}"), format!("{expected:>10}"));
}

#[test]
fn version_0_file_space_info_accessors_return_none_for_v1_fields_and_default_page_size_in_settings()
{
    let manager = DecodedRelativeAddress::Defined(RelativeAddress::new(0x400));
    let info = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 64,
        version_1: None,
        manager_addrs: vec![manager],
    }
    .build();

    assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
    assert!(info.persist());
    assert_eq!(info.threshold(), 64);
    assert_eq!(info.page_size(), None);
    assert_eq!(info.page_end_meta_threshold(), None);
    assert_eq!(info.eoa_pre_fsm(), None);
    assert_eq!(info.manager_addrs(), &[manager]);

    let expected = FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
        .with_persistence(true)
        .with_threshold(64)
        .with_page_size(FileSpacePageSize::DEFAULT);
    assert_eq!(info.settings(), expected);
    assert_eq!(FileSpaceSettings::from(&info), expected);
}

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr, true, 128, true, 128)]
#[case::page(FileSpaceStrategy::Page, true, 0, true, 0)]
#[case::aggr(FileSpaceStrategy::Aggr, true, 128, false, 1)]
#[case::none(FileSpaceStrategy::None, true, 0, false, 1)]
fn version_1_accessors_return_message_values_and_settings_normalize_persistence_and_threshold(
    #[case] strategy: FileSpaceStrategy,
    #[case] persist: bool,
    #[case] threshold: u64,
    #[case] expected_persist: bool,
    #[case] expected_threshold: u64,
) {
    let page_size = FileSpacePageSize::try_from(8192).unwrap();
    let eoa = DecodedRelativeAddress::Defined(RelativeAddress::new(0x2000));
    let info: FileSpaceInfo = FileSpaceInfoFields {
        strategy,
        persist,
        threshold,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 12,
            eoa_pre_fsm: eoa,
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined],
    }
    .build();

    assert_eq!(info.strategy(), strategy);
    assert_eq!(info.persist(), persist);
    assert_eq!(info.threshold(), threshold);
    assert_eq!(info.page_size(), Some(page_size));
    assert_eq!(info.page_end_meta_threshold(), Some(12));
    assert_eq!(info.eoa_pre_fsm(), Some(eoa));
    assert_eq!(info.manager_addrs(), &[DecodedRelativeAddress::Undefined]);

    let settings = info.settings();
    assert_eq!(settings.strategy(), strategy);
    assert_eq!(settings.persist(), expected_persist);
    assert_eq!(settings.threshold(), expected_threshold);
    assert_eq!(settings.page_size(), page_size);
    assert_eq!(FileSpaceSettings::from(&info), settings);
}
