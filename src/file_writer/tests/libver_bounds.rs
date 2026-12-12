use rstest::rstest;

use super::super::*;
use crate::access_mode::AccessMode;
use crate::group::v2 as group_v2;
use crate::object_path::ObjectPath;
use crate::source::PhysicalBytes;

// The writer selects both the superblock and data-layout message versions from the upper bound.
#[test]
fn libver_bounds_select_the_superblock_and_layout_versions() {
    for (bounds, superblock, layout) in [
        (None, 3, 4),
        (Some((LibVer::Earliest, LibVer::LATEST)), 3, 4),
        (Some((LibVer::Earliest, LibVer::V110)), 3, 4),
        (Some((LibVer::V110, LibVer::LATEST)), 3, 4),
        // Under a lower bound above v1.10, the writer does not require newer
        // encodings and writes the v1.10 format.
        (Some((LibVer::LATEST, LibVer::LATEST)), 3, 4),
        (Some((LibVer::V112, LibVer::V112)), 3, 4),
        (Some((LibVer::Earliest, LibVer::V18)), 2, 3),
        (Some((LibVer::V18, LibVer::V18)), 2, 3),
    ] {
        let bytes = write_bounded(bounds).expect("these bounds are satisfiable");
        let sig = usize::try_from(
            crate::superblock::read(bytes.as_slice())
                .unwrap()
                .address
                .get(),
        )
        .unwrap();
        assert_eq!(
            bytes[sig + 8],
            superblock,
            "superblock version under bounds {bounds:?}"
        );
        assert_eq!(
            layout_message_version(&bytes, "values"),
            layout,
            "data-layout message version under bounds {bounds:?}"
        );
    }
}

// Compare complete output, accounting for version bytes and their checksums.
#[test]
fn v18_and_v110_outputs_differ_only_in_versions_and_checksums() {
    let newer = write_bounded(Some((LibVer::Earliest, LibVer::V110))).unwrap();
    let older = write_bounded(Some((LibVer::Earliest, LibVer::V18))).unwrap();
    assert_eq!(newer.len(), older.len(), "the two formats differ in size");

    let differing: Vec<usize> = (0..newer.len()).filter(|&i| newer[i] != older[i]).collect();
    let sig = usize::try_from(
        crate::superblock::read(newer.as_slice())
            .unwrap()
            .address
            .get(),
    )
    .unwrap();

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
#[case::latest_below_v18(LibVer::LATEST, LibVer::V18, "v1.14", "v1.8")]
#[case::v114_below_v110(LibVer::V114, LibVer::V110, "v1.14", "v1.10")]
#[case::latest_below_v112(LibVer::LATEST, LibVer::V112, "v1.14", "v1.12")]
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
            fw.create_dataset("d")
                .with_i32_data(&(0..100).collect::<Vec<_>>())
                .with_chunks(&[10]);
        }
        OlderFormatContent::Paged => {
            fw.with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true),
            );
            fw.create_dataset("d").with_i32_data(&[1]);
        }
        OlderFormatContent::Fsm => {
            fw.with_file_space_settings(
                FileSpaceSettings::new(FileSpaceStrategy::FsmAggr)
                    .with_page_size(FileSpacePageSize::DEFAULT),
            );
            fw.create_dataset("d").with_i32_data(&[1]);
        }
        OlderFormatContent::Resizable => {
            // An unlimited dimension requires chunked storage under the same format bound.
            fw.create_dataset("d")
                .with_i32_data(&[1, 2, 3])
                .with_shape(&[3])
                .with_maxshape(&[MaxExtent::Unlimited]);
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
    fw.create_dataset("values").with_f64_data(&[1.0, 2.0, 3.0]);
    fw.finish()
}

/// Reads a dataset's layout-version byte directly from its object header.
fn layout_message_version(bytes: &[u8], path: &str) -> u8 {
    let sb = crate::superblock::read(bytes).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(bytes, AddressMap::from_effective_base(sb.base_address)),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path),
    )
    .unwrap();
    let oh = crate::object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size,
            lengths: sb.length_size,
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
