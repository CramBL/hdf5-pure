use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;

use super::super::*;
use crate::object_path::ObjectPath;

#[rstest]
#[case::unbounded(None, 3, 4)]
#[case::earliest_to_v18(Some((LibVer::Earliest, LibVer::V18)), 2, 3)]
#[case::earliest_to_v110(Some((LibVer::Earliest, LibVer::V110)), 2, 3)]
#[case::earliest_to_latest(Some((LibVer::Earliest, LibVer::LATEST)), 2, 3)]
#[case::v18_only(Some((LibVer::V18, LibVer::V18)), 2, 3)]
#[case::v18_to_latest(Some((LibVer::V18, LibVer::LATEST)), 2, 3)]
#[case::v110_only(Some((LibVer::V110, LibVer::V110)), 3, 4)]
#[case::v110_to_latest(Some((LibVer::V110, LibVer::LATEST)), 3, 4)]
#[case::v112_only(Some((LibVer::V112, LibVer::V112)), 3, 4)]
#[case::latest_only(Some((LibVer::LATEST, LibVer::LATEST)), 3, 4)]
fn the_lower_bound_selects_the_superblock_and_layout_versions(
    #[case] bounds: Option<(LibVer, LibVer)>,
    #[case] superblock_version: u8,
    #[case] layout_version: u8,
) {
    let bytes = write_bounded(bounds).unwrap();
    assert_eq!(bytes[8], superblock_version);
    assert_eq!(layout_message_version(&bytes, "values"), layout_version);
}

// Compare complete output, accounting for version bytes and their checksums.
#[test]
fn v18_and_v110_outputs_differ_only_in_versions_and_checksums() {
    let newer = write_bounded(Some((LibVer::V110, LibVer::V110))).unwrap();
    let older = write_bounded(Some((LibVer::V18, LibVer::V18))).unwrap();
    assert_eq!(newer.len(), older.len(), "the two formats differ in size");

    let differing: Vec<usize> = (0..newer.len()).filter(|&i| newer[i] != older[i]).collect();
    let sig = usize::try_from(superblock::read(newer.as_slice()).unwrap().address.get()).unwrap();

    // Ten bytes, and every one of them accounted for: the superblock's
    // version byte and the four-byte checksum covering it, the layout
    // message's version byte, and the four-byte checksum of the object header
    // holding it. Any eleventh byte means a body diverged.
    assert_eq!(
        differing.len(),
        10,
        "expected two version bytes and the two checksums over them, got {differing:?}"
    );
    assert_eq!(
        &differing[..5],
        &[sig + 8, sig + 44, sig + 45, sig + 46, sig + 47],
        "the superblock version byte and its checksum must be the first to differ"
    );
    assert_eq!(
        newer[differing[5]], 4,
        "the sixth differing byte is the data-layout message version"
    );
    assert_eq!(older[differing[5]], 3);
    let trailing = &differing[6..];
    assert!(
        trailing[0] > differing[5] && trailing.windows(2).all(|w| w[1] == w[0] + 1),
        "the last four differing bytes must be the contiguous checksum trailing \
         the object header that holds the layout message, got {differing:?}"
    );
}

// Include inverted ranges with otherwise supported upper bounds.
#[rstest]
#[case::earliest_only(LibVer::Earliest, LibVer::Earliest, "earliest", "earliest")]
#[case::latest_below_v18(LibVer::LATEST, LibVer::V18, "v2.0", "v1.8")]
#[case::v114_below_v110(LibVer::V114, LibVer::V110, "v1.14", "v1.10")]
#[case::latest_below_v112(LibVer::LATEST, LibVer::V112, "v2.0", "v1.12")]
#[case::v112_below_v110(LibVer::V112, LibVer::V110, "v1.12", "v1.10")]
fn bounds_admitting_no_format_this_crate_writes_are_rejected(
    #[case] low: LibVer,
    #[case] high: LibVer,
    #[case] requested_low: &'static str,
    #[case] requested_high: &'static str,
) {
    assert_eq!(
        write_bounded(Some((low, high))).unwrap_err(),
        FormatError::LibverBoundsUnsatisfiable {
            writes: "v1.10",
            requested_low,
            requested_high,
        }
    );
}

#[rstest]
#[case::chunked(
    OlderFormatContent::Chunked,
    "a chunked, filtered, or resizable dataset"
)]
#[case::paged(OlderFormatContent::Paged, "a file-space setting")]
#[case::fsm(OlderFormatContent::Fsm, "a file-space setting")]
#[case::resizable(
    OlderFormatContent::Resizable,
    "a chunked, filtered, or resizable dataset"
)]
fn content_the_older_format_cannot_carry_is_rejected(
    #[case] fixture: OlderFormatContent,
    #[case] content: &'static str,
) {
    let mut fw = FileWriter::new();
    fw.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    match fixture {
        OlderFormatContent::Chunked => {
            fw.root_mut()
                .create_dataset("d")
                .with_data::<i32>(&(0..100).collect::<Vec<_>>())
                .with_chunks(&[10]);
        }
        OlderFormatContent::Paged => {
            fw.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
            fw.root_mut().create_dataset("d").with_data::<i32>(&[1]);
        }
        OlderFormatContent::Fsm => {
            fw.with_file_space_settings(
                FileSpaceSettings::fsm_aggr().with_page_size(FileSpacePageSize::DEFAULT),
            );
            fw.root_mut().create_dataset("d").with_data::<i32>(&[1]);
        }
        OlderFormatContent::Resizable => {
            // An unlimited dimension requires chunked storage under the same format bound.
            fw.root_mut()
                .create_dataset("d")
                .with_data::<i32>(&[1, 2, 3])
                .with_shape(&[3])
                .with_maxshape(&[MaxExtent::unlimited()]);
        }
    }
    assert_eq!(
        fw.finish().unwrap_err(),
        FormatError::LibverTooOldForContent {
            content,
            needs: "v1.10",
            writing: "v1.8"
        }
    );
}

/// Writes one dataset under `bounds` for format-version comparisons.
///
/// # Errors
///
/// Returns any [`FormatError`] from [`FileWriter::finish`].
fn write_bounded(bounds: Option<(LibVer, LibVer)>) -> Result<Vec<u8>, FormatError> {
    let mut fw = FileWriter::new();
    if let Some((low, high)) = bounds {
        fw.with_libver_bounds(low, high);
    }
    fw.root_mut()
        .create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    fw.finish()
}

/// Reads a dataset's layout-version byte directly from its object header.
fn layout_message_version(bytes: &[u8], path: &str) -> u8 {
    let sb = superblock::read(bytes).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let oh = object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    oh.messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATA_LAYOUT)
        .expect("a dataset carries a data-layout message")
        .data[0]
}

enum OlderFormatContent {
    Chunked,
    Fsm,
    Paged,
    Resizable,
}
