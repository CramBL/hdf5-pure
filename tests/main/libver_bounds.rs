use std::path::Path;

use hdf5_pure::{
    ComplexType, DatasetBuilder, Datatype, DatatypeByteOrder, Error, File, FileAccessProperties,
    FileBuilder, FileCreateProperties, FileSpaceSettings, FloatingPointType, FormatError, Layout,
    LibVer, MaxExtent, MessageType, RepackOptions, SyncPolicy,
};
use hdf5_pure_format::__private::{AccessMode, FormatWidths};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::{AddressMap, ObjectPath, PhysicalBytes, object_header};
use rstest::rstest;
use test_util::bytes;
use test_util::data_layout;
use test_util::object_header::MessageType as FixtureMessageType;
use test_util::object_header::v2;
use test_util::superblock;
use test_util_hdf5::assertion;

#[rstest]
#[case::earliest_to_v18(LibVer::Earliest, LibVer::V18, 2, 3)]
#[case::earliest_to_latest(LibVer::Earliest, LibVer::LATEST, 2, 3)]
#[case::v18_only(LibVer::V18, LibVer::V18, 2, 3)]
#[case::v18_to_latest(LibVer::V18, LibVer::LATEST, 2, 3)]
#[case::v110_only(LibVer::V110, LibVer::V110, 3, 4)]
#[case::v110_to_latest(LibVer::V110, LibVer::LATEST, 3, 4)]
#[case::v112_to_v114(LibVer::V112, LibVer::V114, 3, 4)]
#[case::latest_only(LibVer::LATEST, LibVer::LATEST, 3, 4)]
fn the_lower_bound_selects_the_format(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] superblock_version: u8,
    #[case] layout_version: u8,
    #[values(Writer::CreateWithOptions, Writer::FileBuilder, Writer::Repack)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bounds.h5");
    writer.write(&path, low, high).unwrap();
    assert_eq!(superblock::version(&path), superblock_version);
    assert_eq!(dataset_layout_version(&path, "plain"), layout_version);
    assert_plain(&path);
}

#[rstest]
#[case::inverted(LibVer::V110, LibVer::V18, "v1.10", "v1.8")]
#[case::inverted_latest(LibVer::LATEST, LibVer::V114, "v2.0", "v1.14")]
#[case::earliest_only(LibVer::Earliest, LibVer::Earliest, "earliest", "earliest")]
fn unsatisfiable_bounds_are_rejected_before_output(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] requested_low: &'static str,
    #[case] requested_high: &'static str,
    #[values(Writer::CreateWithOptions, Writer::FileBuilder, Writer::Repack)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bounds.h5");
    let error = writer.write(&path, low, high).unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::LibverBoundsUnsatisfiable {
            writes: "v1.10",
            requested_low,
            requested_high,
        }
    );
    assert!(!path.exists());
}

#[derive(Clone, Copy, Debug)]
enum Writer {
    CreateWithOptions,
    FileBuilder,
    Repack,
}

impl Writer {
    fn write(self, path: &Path, low: LibVer, high: LibVer) -> Result<(), Error> {
        match self {
            Self::CreateWithOptions => {
                let file = File::create_with_options(
                    path,
                    FileCreateProperties::new().with_libver_bounds(low, high),
                    FileAccessProperties::new(),
                )?;
                file.root().create_dataset("plain", |dataset| {
                    dataset.with_data::<i32>(&PLAIN);
                })?;
                file.commit()?;
                file.close()
            }
            Self::FileBuilder => {
                let mut builder = plain_builder();
                builder.with_libver_bounds(low, high);
                builder.write(path)
            }
            Self::Repack => hdf5_pure::repack_to_path(
                &File::from_bytes(plain_builder().finish().unwrap()).unwrap(),
                path,
                &RepackOptions::new().with_libver_bounds(low, high),
            ),
        }
    }
}

#[rstest]
#[case::chunked(Content::Chunked)]
#[case::complex(Content::Complex)]
#[case::filtered(Content::Filtered)]
#[case::resizable(Content::Resizable)]
fn created_newer_content_keeps_the_older_format_for_other_objects(#[case] content: Content) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("created.h5");
    let mut builder = plain_builder();
    builder.with_libver_bounds(LibVer::V18, LibVer::LATEST);
    content.stage(builder.create_dataset("newer"));
    builder.write(&path).unwrap();
    assert_newer_content(&path, content);
}

#[rstest]
#[case::chunked(Content::Chunked)]
#[case::complex(Content::Complex)]
#[case::filtered(Content::Filtered)]
#[case::resizable(Content::Resizable)]
fn repacked_newer_content_keeps_the_older_format_for_other_objects(#[case] content: Content) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("repacked.h5");
    let mut builder = plain_builder();
    content.stage(builder.create_dataset("newer"));
    hdf5_pure::repack_to_path(
        &File::from_bytes(builder.finish().unwrap()).unwrap(),
        &path,
        &RepackOptions::new().with_libver_bounds(LibVer::V18, LibVer::LATEST),
    )
    .unwrap();
    assert_newer_content(&path, content);
}

#[rstest]
#[case::chunked(Content::Chunked)]
#[case::complex(Content::Complex)]
#[case::filtered(Content::Filtered)]
#[case::resizable(Content::Resizable)]
fn edited_newer_content_keeps_the_older_format_for_other_objects(#[case] content: Content) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("edited.h5");
    write_empty(&path, LibVer::V18);
    let file = File::open_rw_with_options(&path, access(LibVer::V18, LibVer::LATEST)).unwrap();
    file.root()
        .create_dataset("plain", |dataset| {
            dataset.with_data::<i32>(&PLAIN);
        })
        .unwrap();
    file.root()
        .create_dataset("newer", |dataset| content.stage(dataset))
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_newer_content(&path, content);
}

#[derive(Clone, Copy, Debug)]
enum Content {
    Chunked,
    Complex,
    Filtered,
    Resizable,
}

impl Content {
    fn stage(self, dataset: &mut DatasetBuilder) {
        match self {
            Self::Chunked => dataset.with_data::<i32>(&VALUES).with_chunks(&[2]),
            Self::Complex => dataset.with_unallocated_storage(complex(), &[1]),
            Self::Filtered => dataset
                .with_data::<i32>(&VALUES)
                .with_chunks(&[2])
                .with_fletcher32(),
            Self::Resizable => dataset
                .with_data::<i32>(&VALUES)
                .with_chunks(&[2])
                .with_maxshape(&[MaxExtent::unlimited()]),
        };
    }

    fn layout_version(self) -> u8 {
        match self {
            Self::Chunked | Self::Filtered | Self::Resizable => 4,
            Self::Complex => 3,
        }
    }

    fn assert_stored(self, path: &Path) {
        let file = File::open(path).unwrap();
        let dataset = file.dataset("newer").unwrap();
        match self {
            Self::Complex => assert_eq!(dataset.datatype().unwrap(), complex()),
            Self::Chunked | Self::Filtered | Self::Resizable => {
                assert_eq!(dataset.read::<i32>().unwrap(), VALUES);
            }
        }
    }
}

#[rstest]
#[case::aggregated(FileSpaceSettings::aggr())]
#[case::fsm_persistent(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::paged(FileSpaceSettings::page().build())]
#[case::paged_persistent(FileSpaceSettings::page().with_persistence(true).build())]
fn file_space_settings_keep_the_older_superblock_across_edits(#[case] settings: FileSpaceSettings) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("file_space.h5");
    let file = File::create_with_options(
        &path,
        FileCreateProperties::new()
            .with_libver_bounds(LibVer::V18, LibVer::LATEST)
            .with_file_space_settings(settings),
        access(LibVer::V18, LibVer::LATEST),
    )
    .unwrap();
    file.root()
        .create_dataset("plain", |dataset| {
            dataset.with_data::<i32>(&PLAIN);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_eq!(superblock::version(&path), 2);
    assert_eq!(dataset_layout_version(&path, "plain"), 3);
    assert_plain(&path);
    assert_eq!(
        File::open(&path).unwrap().file_space_settings().unwrap(),
        Some(settings)
    );
}

#[rstest]
#[case::lower_bound_above_the_file(LibVer::V18, (LibVer::V110, LibVer::LATEST), 2, 4)]
#[case::lower_bound_below_the_file(LibVer::V110, (LibVer::V18, LibVer::LATEST), 3, 3)]
#[case::upper_bound_below_the_file(LibVer::V110, (LibVer::V18, LibVer::V18), 3, 3)]
fn an_editing_session_adds_objects_in_the_format_of_its_lower_bound(
    #[case] created: LibVer,
    #[case] (low, high): (LibVer, LibVer),
    #[case] superblock_version: u8,
    #[case] layout_version: u8,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("session.h5");
    write_empty(&path, created);
    let file = File::open_rw_with_options(&path, access(low, high)).unwrap();
    file.root()
        .create_dataset("plain", |dataset| {
            dataset.with_data::<i32>(&PLAIN);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_eq!(superblock::version(&path), superblock_version);
    assert_eq!(dataset_layout_version(&path, "plain"), layout_version);
    assert_plain(&path);
}

#[rstest]
#[case::unbounded(FileAccessProperties::new())]
#[case::v18_only(access(LibVer::V18, LibVer::V18))]
#[case::v18_to_latest(access(LibVer::V18, LibVer::LATEST))]
#[case::latest_only(access(LibVer::LATEST, LibVer::LATEST))]
fn appends_extend_a_chunked_dataset_under_an_older_superblock(
    #[case] properties: FileAccessProperties,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append.h5");
    write_resizable(&path, LibVer::V18);
    let file = File::open_rw_with_options(&path, properties).unwrap();
    let mut dataset = file.dataset("newer").unwrap();
    dataset.append(&[5_i32, 6, 7]).unwrap();
    dataset
        .append_staged(|append| {
            append.append::<i32>(&[8, 9]);
        })
        .unwrap();
    file.commit().unwrap();
    dataset.append(&[10_i32]).unwrap();
    drop(dataset);
    file.close().unwrap();
    assert_eq!(superblock::version(&path), 2);
    assert_eq!(dataset_layout_version(&path, "newer"), 4);
    assert_plain(&path);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("newer")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
}

#[rstest]
fn a_copy_rejects_a_version_4_layout_above_the_upper_bound(
    #[values(CopiedLayout::Compact, CopiedLayout::Contiguous)] layout: CopiedLayout,
    #[values(CopySource::OtherFile, CopySource::SameFile)] source: CopySource,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("copy.h5");
    let original = layout.image();
    std::fs::write(&path, &original).unwrap();
    assert_content_rejected(
        source.copy(&path, layout, LibVer::V18).unwrap_err(),
        "a version 4 data layout message",
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[rstest]
fn a_copy_keeps_a_version_4_layout_within_the_bounds(
    #[values(CopiedLayout::Compact, CopiedLayout::Contiguous)] layout: CopiedLayout,
    #[values(CopySource::OtherFile, CopySource::SameFile)] source: CopySource,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("copy.h5");
    std::fs::write(&path, layout.image()).unwrap();
    source.copy(&path, layout, LibVer::V110).unwrap();
    assert_eq!(dataset_layout_version(&path, "copied"), 4);
    let file = File::open(&path).unwrap();
    let copied = file.dataset("copied").unwrap();
    assert_eq!(copied.read::<u8>().unwrap(), BYTES);
    assert_eq!(
        matches!(copied.layout().unwrap(), Layout::Compact { .. }),
        matches!(layout, CopiedLayout::Compact)
    );
}

#[derive(Clone, Copy, Debug)]
enum CopiedLayout {
    Compact,
    Contiguous,
}

impl CopiedLayout {
    fn image(self) -> Vec<u8> {
        let mut builder = FileBuilder::new();
        builder.create_dataset("values").with_data::<u8>(&BYTES);
        let mut image = builder.finish().unwrap();
        if matches!(self, Self::Compact) {
            let header_at = *bytes::signature_offsets(&image, v2::SIGNATURE)
                .last()
                .unwrap();
            let mut body = data_layout::compact(&BYTES);
            body[0] = data_layout::VERSION_FOUR;
            v2::replace_message(
                &mut image,
                header_at,
                FixtureMessageType::DATA_LAYOUT,
                &body,
            );
        }
        image
    }
}

#[derive(Clone, Copy, Debug)]
enum CopySource {
    OtherFile,
    SameFile,
}

impl CopySource {
    fn copy(self, path: &Path, layout: CopiedLayout, high: LibVer) -> Result<(), Error> {
        let file = File::open_rw_with_options(path, access(LibVer::V18, high)).unwrap();
        match self {
            Self::OtherFile => {
                let source = File::from_bytes(layout.image()).unwrap();
                file.copy_from(&source, "values", "copied").unwrap();
            }
            Self::SameFile => file.copy("values", "copied").unwrap(),
        }
        file.commit()
    }
}

#[rstest]
#[case::earliest(LibVer::Earliest)]
#[case::v18(LibVer::V18)]
fn swmr_writing_rejects_a_file_written_under_a_lower_bound_below_v110(#[case] low: LibVer) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("swmr.h5");
    write_resizable(&path, low);
    let original = std::fs::read(&path).unwrap();
    assertion::swmr_append_unsupported(
        File::open_swmr_writer(&path).unwrap_err(),
        "SWMR writing requires a version 3 superblock, and this file's is older; write or repack \
         it with a lower library-version bound of LibVer::V110",
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[test]
fn swmr_writing_accepts_bounds_from_earliest_to_latest_on_a_version_3_superblock() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("swmr.h5");
    write_resizable(&path, LibVer::V110);
    let file = File::open_swmr_writer_with_options(&path, access(LibVer::Earliest, LibVer::LATEST))
        .unwrap();
    file.dataset("newer").unwrap().append(&[5_i32, 6]).unwrap();
    file.close().unwrap();
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("newer")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn swmr_writing_rejects_an_upper_bound_below_v110() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("swmr.h5");
    write_resizable(&path, LibVer::V110);
    let original = std::fs::read(&path).unwrap();
    assertion::edit_unsupported(
        File::open_swmr_writer_with_options(&path, access(LibVer::Earliest, LibVer::V18))
            .unwrap_err(),
        "the SWMR writer requires a version 3 superblock, which is the v1.10 format; raise the \
         upper FileAccessProperties library-version bound to open it",
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[test]
fn a_page_buffer_is_rejected_on_a_file_written_under_a_lower_bound_below_v110() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("page_buffer.h5");
    write_resizable(&path, LibVer::V18);
    let original = std::fs::read(&path).unwrap();
    let error = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_sync_policy(SyncPolicy::OnClose)
            .with_page_buffer_size(1 << 20),
    )
    .unwrap_err();
    assertion::edit_unsupported(
        error,
        "a page buffer marks the file for the life of the session, so that a session that crashes \
         leaves one every reader refuses rather than one that reads clean; only a version-3 \
         superblock carries a status-flags byte any library reads back, and this file's is older. \
         Write or repack it with a lower library-version bound of LibVer::V110, or drop the page \
         buffer",
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

fn plain_builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.create_dataset("plain").with_data::<i32>(&PLAIN);
    builder
}

fn write_resizable(path: &Path, low: LibVer) {
    let mut builder = plain_builder();
    builder.with_libver_bounds(low, LibVer::LATEST);
    Content::Resizable.stage(builder.create_dataset("newer"));
    builder.write(path).unwrap();
}

fn write_empty(path: &Path, libver: LibVer) {
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(libver, libver);
    builder.write(path).unwrap();
}

fn access(low: LibVer, high: LibVer) -> FileAccessProperties {
    FileAccessProperties::new().with_libver_bounds(low, high)
}

fn complex() -> Datatype {
    Datatype::Complex(
        ComplexType::new(FloatingPointType::ieee754_binary32(
            DatatypeByteOrder::LittleEndian,
        ))
        .unwrap(),
    )
}

#[track_caller]
fn assert_content_rejected(error: Error, content: &'static str) {
    let Error::Format(actual) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content,
            needs: "v1.10",
            writing: "v1.8",
        }
    );
}

fn assert_newer_content(path: &Path, content: Content) {
    assert_eq!(superblock::version(path), 2);
    assert_eq!(dataset_layout_version(path, "plain"), 3);
    assert_eq!(
        dataset_layout_version(path, "newer"),
        content.layout_version()
    );
    assert_plain(path);
    content.assert_stored(path);
}

fn assert_plain(path: &Path) {
    assert_eq!(
        File::open(path)
            .unwrap()
            .dataset("plain")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        PLAIN
    );
}

fn dataset_layout_version(path: &Path, dataset: &str) -> u8 {
    let bytes = std::fs::read(path).unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let superblock = file.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let address = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(
            &bytes,
            AddressMap::from_effective_base(superblock.base_address()),
        ),
        AccessMode::ReadOnly,
        superblock,
        widths,
        &ObjectPath::parse(dataset),
    )
    .unwrap();
    object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
    )
    .unwrap()
    .messages
    .iter()
    .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
    .unwrap()
    .data[0]
}

const BYTES: [u8; 3] = [21, 22, 23];
const PLAIN: [i32; 3] = [11, 12, 13];
const VALUES: [i32; 4] = [1, 2, 3, 4];
