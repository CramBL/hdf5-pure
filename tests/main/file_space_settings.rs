use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::LibVer;
use hdf5_pure::ManagedFileSpaceSettings;
use hdf5_pure::RepackOptions;
use hdf5_pure::UserblockSize;
use rstest::rstest;

#[test]
fn creation_properties_distinguish_absent_and_explicit_default_settings() {
    const ABSENT: FileCreateProperties = FileCreateProperties::new();
    const EXPLICIT: FileCreateProperties =
        ABSENT.with_file_space_settings(FileSpaceSettings::fsm_aggr().build());
    assert_eq!(ABSENT.file_space_settings(), None);
    assert_eq!(
        EXPLICIT.file_space_settings(),
        Some(FileSpaceSettings::default())
    );
    let build = |properties| {
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        File::from_bytes(builder.finish().unwrap()).unwrap()
    };
    assert_eq!(build(ABSENT).file_space_info().unwrap(), None);
    assert_eq!(build(ABSENT).file_space_settings().unwrap(), None);
    assert_eq!(
        build(EXPLICIT).file_space_settings().unwrap(),
        EXPLICIT.file_space_settings()
    );
    assert!(build(EXPLICIT).file_space_info().unwrap().is_some());
}

#[rstest]
#[case::fsm_zero(FileSpaceSettings::fsm_aggr().with_persistence(false).with_threshold(0).with_page_size(FileSpacePageSize::try_from(512).unwrap()).build(), 0)]
#[case::fsm_default(FileSpaceSettings::fsm_aggr().with_persistence(false).with_threshold(1).with_page_size(FileSpacePageSize::try_from(4096).unwrap()).build(), 0)]
#[case::fsm_persistent(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(128).with_page_size(FileSpacePageSize::try_from(8192).unwrap()).build(), 8192)]
#[case::fsm_irregular(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(0).with_page_size(FileSpacePageSize::try_from(3000).unwrap()).build(), 512)]
#[case::page_zero(FileSpaceSettings::page().with_persistence(false).with_threshold(0).with_page_size(FileSpacePageSize::try_from(4096).unwrap()).build(), 0)]
#[case::page_small(FileSpaceSettings::page().with_persistence(true).with_threshold(1).with_page_size(FileSpacePageSize::try_from(512).unwrap()).build(), 512)]
#[case::page_persistent(FileSpaceSettings::page().with_persistence(true).with_threshold(128).with_page_size(FileSpacePageSize::try_from(8192).unwrap()).build(), 8192)]
#[case::aggr(FileSpaceSettings::aggr().with_page_size(FileSpacePageSize::try_from(8192).unwrap()), 512)]
#[case::none(FileSpaceSettings::none().with_page_size(FileSpacePageSize::try_from(8192).unwrap()), 512)]
fn settings_have_identical_creation_paths(
    #[case] settings: FileSpaceSettings,
    #[case] userblock: u64,
) {
    let properties = FileCreateProperties::new()
        .with_file_space_settings(settings)
        .with_userblock(UserblockSize::try_from(userblock).unwrap());
    assert_eq!(properties.file_space_settings(), Some(settings));
    let build = |from_properties: bool| {
        let mut builder = FileBuilder::new();
        if from_properties {
            builder.with_create_properties(properties);
        } else {
            builder.with_file_space_settings(settings);
            builder.with_userblock(properties.userblock());
        }
        builder.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
        builder
    };
    let bytes = build(false).finish().unwrap();
    assert_eq!(build(true).finish().unwrap(), bytes);
    let mut streamed = Vec::new();
    build(true).finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, bytes);
    let file = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(settings));
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.h5");
    build(false).write(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let file = File::open(&path).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(settings));
    drop(file);
    let path = directory.path().join("owned.h5");
    let file = File::create_with_options(&path, properties, FileAccessProperties::new()).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(settings));
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(settings));
}

#[rstest]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr())]
#[case::page(FileSpaceSettings::page())]
fn builder_and_repack_setters_accept_managed_settings_without_an_explicit_build(
    #[case] managed: ManagedFileSpaceSettings,
) {
    let managed = managed
        .with_persistence(true)
        .with_threshold(16)
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap());
    let expected = Some(managed.build());
    assert_eq!(
        RepackOptions::new()
            .with_file_space_settings(managed)
            .file_space_settings(),
        expected
    );
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(managed);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), expected);
}

#[test]
fn default_settings_roundtrip_with_a_custom_page_size() {
    let size = FileSpacePageSize::try_from(8192).unwrap();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::default().with_page_size(size));
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.file_space_settings().unwrap(),
        Some(FileSpaceSettings::fsm_aggr().with_page_size(size).build())
    );
}

#[test]
fn creation_properties_replace_and_clear_settings() {
    let original = FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap());
    let replacement = FileSpaceSettings::none().with_page_size(FileSpacePageSize::MIN);
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(original);
    builder
        .with_create_properties(FileCreateProperties::new().with_file_space_settings(replacement));
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(replacement));
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(original);
    builder.with_create_properties(FileCreateProperties::new());
    assert_eq!(
        builder.finish().unwrap(),
        FileBuilder::new().finish().unwrap()
    );
}

#[rstest]
#[case::fsm(FileSpaceSettings::fsm_aggr().build())]
#[case::page(FileSpaceSettings::page().build())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::none(FileSpaceSettings::none())]
fn settings_require_the_1_10_format(#[case] settings: FileSpaceSettings) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    let error = builder.finish().unwrap_err();
    let Error::Format(FormatError::LibverTooOldForContent {
        content,
        needs,
        writing,
    }) = error
    else {
        panic!("expected LibverTooOldForContent, got {error:?}");
    };
    assert_eq!(
        (content, needs, writing),
        ("a file-space setting", "v1.10", "v1.8")
    );
}

#[test]
fn create_with_options_opens_nonpersistent_page_and_commits_staged_edits() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bounded.h5");
    let file = File::create_with_options(
        &path,
        FileCreateProperties::new().with_file_space_settings(FileSpaceSettings::page().build()),
        FileAccessProperties::new(),
    )
    .unwrap();
    file.root()
        .create_dataset("added", |builder| {
            builder.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("added").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
}
