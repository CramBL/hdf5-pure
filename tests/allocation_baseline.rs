//! Exact allocation figures for contiguous and chunked datasets and large link groups.
//!
//! This executable measures exact allocation figures under a process-wide allocator.
//! Allocation scaling rules run separately in `tests/allocation_bounds.rs`.
//!
//! Exact figures depend on the target, toolchain, and feature set. CI runs this test on Ubuntu
//! `x86_64` with the repository's pinned Rust toolchain. The test requires the exact default
//! feature set. The feature list in its `cfg` attribute is maintained by hand and must include each
//! added feature.
//!
//! Run `just soundness::heap-baseline` to compare the recorded figures of this and the other
//! allocation test binaries. Record new figures with:
//!
//! ```sh
//! just soundness::heap-baseline-record
//! ```
//!
//! Record new figures after allocation reductions too, so later increases are compared with the
//! reduced counts.
#![cfg(test)]
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    // Require the feature set used to record the allocation baseline.
    feature = "std",
    feature = "deflate",
    not(any(
        feature = "fast-deflate",
        feature = "mat",
        feature = "provenance",
        feature = "zfp",
        feature = "ndarray",
        feature = "serde",
        feature = "num-complex",
    ))
))]

use std::fs;
use std::path::Path;

use hdf5_pure::{ChunkIndex, File, FileBuilder, MaxExtent, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    Encode as _, GroupLinkStorage, LinkInfoMessage, OwnedLink, OwnedLinkTarget,
};
use test_util::allocation;
use test_util::link_message::HardLink;
use test_util::temp;
use test_util::values;
use test_util::widths::Widths;
use test_util_hdf5::session;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn contiguous_dataset_creation_matches_its_snapshot() {
    let data = values::noisy_sine_f64(ELEMENTS);
    let (image, measured) = allocation::measure("contiguous_creation", || {
        let mut builder = FileBuilder::new();
        builder.create_dataset("samples").with_data::<f64>(&data);
        builder.finish().unwrap()
    });
    let path = temp::temp_path("contiguous-creation.h5");
    fs::write(&path, image).unwrap();
    assert_eq!(read_samples(&path), data);

    let report = measured.snapshot_report(
        "Create a contiguous f64 dataset in memory",
        &[("elements", &[(ELEMENTS as u64, "total")])],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("contiguous_dataset_creation", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn contiguous_dataset_cold_read_matches_its_snapshot() {
    let data = values::noisy_sine_f64(ELEMENTS);
    let path = temp::temp_path("contiguous-read.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("samples").with_data::<f64>(&data);
    builder.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("samples").unwrap();
    assert_eq!(dataset.chunk_shape().unwrap(), None);
    let (values, measured) =
        allocation::measure("contiguous_cold_read", || dataset.read::<f64>().unwrap());
    assert_eq!(values, data);

    let report = measured.snapshot_report(
        "Read a cold contiguous f64 dataset through a streaming file",
        &[("elements", &[(ELEMENTS as u64, "total")])],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("contiguous_dataset_cold_read", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn chunked_dataset_creation_matches_its_snapshot() {
    let data = values::noisy_sine_f64(ELEMENTS);
    let (image, measured) = allocation::measure("chunked_creation", || {
        build_extensible_dataset(&data).finish().unwrap()
    });
    assert_eq!(measured.live_bytes, image.capacity() as u64);
    let path = temp::temp_path("chunked-creation.h5");
    fs::write(&path, image).unwrap();
    assert_eq!(read_samples(&path), data);

    let report = measured.snapshot_report(
        "Create an unlimited f64 dataset in memory",
        &[(
            "elements",
            &[
                (ELEMENTS as u64, "total"),
                (CHUNK_ELEMENTS as u64, "per chunk"),
            ],
        )],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("chunked_dataset_creation", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn chunked_dataset_cold_read_matches_its_snapshot() {
    let data = values::noisy_sine_f64(ELEMENTS);
    let path = temp::temp_path("chunked-read.h5");
    build_extensible_dataset(&data).write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("samples").unwrap();
    assert_eq!(dataset.shape().unwrap(), [ELEMENTS as u64]);
    assert_eq!(
        dataset.chunk_index().unwrap(),
        Some(ChunkIndex::ExtensibleArray)
    );
    assert!(!dataset.chunk_cache_stats().index_loaded());
    let (values, measured) =
        allocation::measure("chunked_cold_read", || dataset.read::<f64>().unwrap());
    assert_eq!(values, data);
    assert!(dataset.chunk_cache_stats().index_loaded());

    let report = measured.snapshot_report(
        "Read a cold chunked f64 dataset through a streaming file",
        &[(
            "elements",
            &[
                (ELEMENTS as u64, "total"),
                (CHUNK_ELEMENTS as u64, "per chunk"),
            ],
        )],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("chunked_dataset_cold_read", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn chunked_dataset_window_read_matches_its_snapshot() {
    let data = values::noisy_sine_f64(ELEMENTS);
    let path = temp::temp_path("chunked-window-read.h5");
    build_extensible_dataset(&data).write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("samples").unwrap();
    assert_eq!(dataset.shape().unwrap(), [ELEMENTS as u64]);
    assert!(!dataset.chunk_cache_stats().index_loaded());
    let (window, measured) = allocation::measure("chunked_window_read", || {
        dataset.read_rows::<f64>(768..1_792).unwrap()
    });
    assert_eq!(window, data[768..1_792]);

    let report = measured.snapshot_report(
        "Read a window of a cold chunked f64 dataset through a streaming file",
        &[(
            "elements",
            &[
                (ELEMENTS as u64, "total"),
                (CHUNK_ELEMENTS as u64, "per chunk"),
                (window.len() as u64, "in the window"),
            ],
        )],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("chunked_dataset_window_read", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn chunked_dataset_append_matches_its_snapshot() {
    let mut data = values::noisy_sine_f64(ELEMENTS + CHUNK_ELEMENTS);
    let batch = data.split_off(ELEMENTS);
    let path = temp::temp_path("chunked-append.h5");
    build_extensible_dataset(&data).write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("samples").unwrap();
    let ((), measured) = allocation::measure("chunked_one_chunk_append", || {
        dataset.append(&batch).unwrap();
    });
    drop(dataset);
    file.close().unwrap();
    assert_eq!(read_samples(&path), [data, batch].concat());

    let report = measured.snapshot_report(
        "Append one f64 chunk through an open session",
        &[(
            "elements",
            &[
                (ELEMENTS as u64, "existing"),
                (CHUNK_ELEMENTS as u64, "appended"),
            ],
        )],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("chunked_dataset_append", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn session_with_sixteen_appends_matches_its_snapshot() {
    const APPENDS: usize = 16;

    let batch = values::noisy_sine_f64(CHUNK_ELEMENTS);
    let path = temp::temp_path("sixteen-appends.h5");
    build_extensible_dataset(&batch).write(&path).unwrap();
    let ((), measured) = allocation::measure("sixteen_appends", || {
        let file = session::open_rw(&path).unwrap();
        let mut dataset = file.dataset("samples").unwrap();
        for _ in 0..APPENDS {
            dataset.append(&batch).unwrap();
        }
        drop(dataset);
        file.close().unwrap();
    });
    assert_eq!(read_samples(&path), batch.repeat(APPENDS + 1));

    let report = measured.snapshot_report(
        "Open a session, append f64 chunks one at a time and close it",
        &[
            (
                "elements",
                &[
                    (CHUNK_ELEMENTS as u64, "existing"),
                    (CHUNK_ELEMENTS as u64, "per chunk"),
                ],
            ),
            ("chunks", &[(APPENDS as u64, "appended")]),
        ],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("session_with_sixteen_appends", report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn fixed_array_dataset_write_and_read_match_their_snapshots() {
    const CHUNKS: usize = 2_048;

    let data = values::noisy_sine_f64(CHUNKS * CHUNK_ELEMENTS);
    let bytes: Vec<u8> = data.iter().flat_map(|value| value.to_le_bytes()).collect();
    let path = temp::temp_path("fixed-array.h5");
    let ((), write) = allocation::measure("fixed_array_write", || {
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("samples")
            .with_data::<f64>(&data)
            .with_chunks(&[CHUNK_ELEMENTS as u64]);
        builder.write(&path).unwrap();
    });
    let (values, read) = allocation::measure("fixed_array_read", || {
        let file = File::open(&path).unwrap();
        file.dataset("samples").unwrap().read_raw().unwrap()
    });
    assert!(values == bytes, "the bytes differ");
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("samples").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );

    let write_report = write.snapshot_report(
        "Write a file with a Fixed Array f64 dataset",
        &[(
            "elements",
            &[
                (data.len() as u64, "total"),
                (CHUNK_ELEMENTS as u64, "per chunk"),
            ],
        )],
    );
    let read_report = read.snapshot_report(
        "Open a file and read its Fixed Array f64 dataset as bytes",
        &[(
            "elements",
            &[
                (data.len() as u64, "total"),
                (CHUNK_ELEMENTS as u64, "per chunk"),
            ],
        )],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("fixed_array_dataset_write", write_report);
        insta::assert_snapshot!("fixed_array_dataset_read", read_report);
    });
}

#[test]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn ten_thousand_hard_link_messages_match_their_snapshot() {
    const LINK_COUNT: usize = 10_000;

    let expected: Vec<_> = (0..LINK_COUNT)
        .map(|index| {
            (
                format!("link_{index:05}"),
                (u64::try_from(index).unwrap() + 1) * 64,
            )
        })
        .collect();
    let encoded_links: Vec<_> = expected
        .iter()
        .map(|(link_name, address)| HardLink::new(link_name, *address).build(Widths::EIGHT))
        .collect();
    let info_bytes = LinkInfoMessage::compact(OffsetWidth::Eight, None, false)
        .to_bytes()
        .unwrap();

    let (storage, measured) = allocation::measure("hard_link_messages", || {
        let mut links = Vec::with_capacity(LINK_COUNT);
        for data in &encoded_links {
            links.push(OwnedLink::parse(data, OffsetWidth::Eight).unwrap());
        }
        GroupLinkStorage::parse(&info_bytes, links, OffsetWidth::Eight).unwrap()
    });
    assert_eq!(storage.links().len(), LINK_COUNT);
    for (link, (link_name, address)) in storage.links().iter().zip(&expected) {
        assert_eq!(link.name(), link_name.as_bytes());
        assert_eq!(
            link.target(),
            &OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(*address)
            }
        );
    }

    let report = measured.snapshot_report(
        "Parse and assemble hard links",
        &[("links", &[(LINK_COUNT as u64, "total")])],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!("ten_thousand_hard_link_messages", report);
    });
}

fn build_extensible_dataset(data: &[f64]) -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("samples")
        .with_data::<f64>(data)
        .with_shape(&[data.len() as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMENTS as u64]);
    builder
}

fn read_samples(path: &Path) -> Vec<f64> {
    let file = File::open(path).unwrap();
    file.dataset("samples").unwrap().read::<f64>().unwrap()
}

const ELEMENTS: usize = 16_384;
const CHUNK_ELEMENTS: usize = 512;
