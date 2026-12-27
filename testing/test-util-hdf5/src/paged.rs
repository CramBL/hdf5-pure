//! Page-homogeneity checking for genuine paged files (`FileSpaceStrategy::Page`).

use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::FreeSection;
use test_util::btree::v2 as btree_v2;
use test_util::{
    bytes, fractal_heap, free_space, global_heap, local_heap, object_header, symbol_table,
};

use crate::{dataset::Unlimited, file_space};

/// Signatures that must never appear in a page holding raw dataset bytes: object
/// headers and their continuations, the global heap, the free-space managers, the
/// fractal heap that backs dense attributes, and the v2 B-tree and v1
/// symbol-table/local-heap structures. Each is something this crate's editor
/// places through a *metadata* allocation, so finding one in a raw page means a
/// metadata allocation landed there.
///
/// Chunk-index signatures (`FAHD`/`FADB`, `EAHD`/`EAIB`/`EASB`/`EADB`) are excluded from this
/// scan, as is `TREE`, which version 1 chunk indexes share. Whole-file creation, repacking, and
/// supported edits reserve complete array index blocks as metadata.
pub const METADATA_SIGNATURES: &[&[u8; 4]] = &[
    object_header::v2::SIGNATURE,
    object_header::v2::CONTINUATION_SIGNATURE,
    global_heap::SIGNATURE,
    free_space::SIGNATURE,
    free_space::SECTIONS_SIGNATURE,
    fractal_heap::SIGNATURE,
    fractal_heap::DIRECT_BLOCK_SIGNATURE,
    fractal_heap::INDIRECT_BLOCK_SIGNATURE,
    btree_v2::SIGNATURE,
    btree_v2::INTERNAL_SIGNATURE,
    btree_v2::LEAF_SIGNATURE,
    symbol_table::SIGNATURE,
    local_heap::SIGNATURE,
];

/// Writes a persisting paged fixture with small and large contiguous `i32` datasets.
///
/// The file contains `a = 0..100`, `b = 0..400`, and `big = 0..5000`. The `big` dataset
/// is large enough to exercise a dedicated raw run for the page sizes used by the tests.
///
/// # Panics
///
/// Panics if `page_size` is not a valid page size or the file cannot be written.
pub fn write_small_large_i32(path: &Path, page_size: u64) {
    let small_a: Vec<i32> = (0..100).collect();
    let small_b: Vec<i32> = (0..400).collect();
    let big: Vec<i32> = (0..5000).collect();

    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data::<i32>(&small_a);
    builder.create_dataset("b").with_data::<i32>(&small_b);
    builder.create_dataset("big").with_data::<i32>(&big);
    configure(&mut builder, page_size, true);
    builder.write(path).unwrap();
}

/// Writes a persistent PAGE fixture with adjustable metadata and raw-data lengths.
///
/// The root attribute `fill` contains `attribute_len` zero bytes, and dataset `d` contains
/// `raw_len` bytes of value 7. Uses `page`, `userblock`, and `threshold` as file-creation settings.
/// Writes the fixture marker at the start of a nonzero userblock.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_core::RelativeAddress;
/// use test_util_hdf5::paged;
///
/// # let dir = tempfile::tempdir()?;
/// # let path = dir.path().join("metadata_tail.h5");
/// paged::write_metadata_tail(&path, 512, 0, 1, 18, 512);
/// let file = File::open(&path)?;
/// assert_eq!(file.dataset("d")?.read::<u8>()?, vec![7; 512]);
/// let report = file.persisted_free_sections()?.expect("persistence is configured");
/// assert_eq!(report.section_count(), 2);
/// assert_eq!(report.free_bytes(), 494);
/// let mut sections: Vec<(u64, u64)> = report
///     .sections()
///     .map(|section| {
///         let start: RelativeAddress = section.address();
///         (start.get(), section.length().get())
///     })
///     .collect();
/// sections.sort_unstable();
/// assert_eq!(sections, vec![(477, 35), (565, 459)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Panics
///
/// Panics if creating the fixture fails.
pub fn write_metadata_tail(
    path: &Path,
    page: u64,
    userblock: u64,
    threshold: u64,
    attribute_len: usize,
    raw_len: usize,
) {
    let mut builder = FileBuilder::new();
    builder
        .with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(threshold)
                .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
        )
        .with_userblock(UserblockSize::try_from(userblock).unwrap());
    if userblock != 0 {
        builder.with_userblock_content(b"PAGE metadata tail");
    }
    builder.set_attr("fill", AttrValue::U8Array(vec![0; attribute_len]));
    builder
        .create_dataset("d")
        .with_data::<u8>(&vec![7; raw_len]);
    builder.write(path).unwrap();
}

/// Writes a persisting paged fixture with small and large chunked `f64` datasets.
///
/// `s` uses 16-element chunks. `big` uses 1000-element chunks with shuffle and deflate,
/// so the fixture exercises compressed raw pages and their chunk index together.
///
/// # Panics
///
/// Panics if `page_size` is not a valid page size or the file cannot be written.
pub fn write_chunked_f64(path: &Path, page_size: u64) {
    let small: Vec<f64> = (0..64).map(f64::from).collect();
    let big: Vec<f64> = (0..8000).map(|i| f64::from(i) * 0.5).collect();

    let mut builder = FileBuilder::new();
    builder
        .create_dataset("s")
        .with_data::<f64>(&small)
        .with_shape(&[64])
        .with_chunks(&[16]);
    builder
        .create_dataset("big")
        .with_data::<f64>(&big)
        .with_shape(&[8000])
        .with_chunks(&[1000])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    configure(&mut builder, page_size, true);
    builder.write(path).unwrap();
}

/// Writes a paged unlimited rank-1 `i32` dataset `d` seeded with `0..len`.
///
/// # Panics
///
/// Panics if `page_size` is not a valid page size or the file cannot be written.
pub fn write_unlimited_i32(path: &Path, page_size: u64, persist: bool, len: i32, chunk: u64) {
    let data: Vec<i32> = (0..len).collect();
    let mut builder = FileBuilder::new();
    Unlimited::new("d", &data, chunk).add_to(&mut builder);
    configure(&mut builder, page_size, persist);
    builder.write(path).unwrap();
}

/// Writes a paged contiguous rank-1 `i32` dataset `d` seeded with `0..len`.
///
/// # Panics
///
/// Panics if `page_size` is not a valid page size or the file cannot be written.
pub fn write_contiguous_i32(path: &Path, page_size: u64, persist: bool, len: i32) {
    let data: Vec<i32> = (0..len).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&data)
        .with_shape(&[len as u64]);
    configure(&mut builder, page_size, persist);
    builder.write(path).unwrap();
}

/// Asserts the on-disk invariants of a paged file with persisted free-space managers.
///
/// The file length less the userblock is a whole number of pages and equals the end-of-allocation,
/// the recorded page size matches `page_size`, and persisted free sections do not overlap and end
/// at or before the end-of-allocation.
///
/// # Panics
///
/// Panics if the file cannot be read or an invariant does not hold.
pub fn assert_consistent(path: &Path, page_size: u64) {
    let file = File::open(path).unwrap();
    let eoa = std::fs::metadata(path).unwrap().len() - file.superblock().base_address().get();
    assert_eq!(eoa % page_size, 0, "file is a whole number of pages");

    assert_eq!(
        file.file_space_settings()
            .unwrap()
            .map(|settings| settings.strategy()),
        Some(FileSpaceStrategy::Page)
    );
    let info = file.file_space_info().unwrap().expect("records a strategy");
    assert!(info.persist(), "still persisting");
    assert_eq!(info.page_size().unwrap().get(), page_size);
    assert_eq!(
        info.eoa_pre_fsm(),
        Some(hdf5_pure_core::DecodedRelativeAddress::Defined(
            RelativeAddress::new(eoa)
        )),
        "EOA == file size less the userblock"
    );

    let free = file.persisted_free_sections().unwrap().unwrap();
    let mut sections: Vec<_> = free.sections().copied().collect();
    sections.sort_by_key(FreeSection::address);
    let mut previous_end = 0u64;
    for section in sections {
        let address: RelativeAddress = section.address();
        assert!(address.get() >= previous_end, "sections do not overlap");
        assert!(
            section.end_address().get() <= eoa,
            "section within the file"
        );
        previous_end = section.end_address().get();
    }
}

/// Every page of `path` holding raw bytes of any of `datasets` must hold *only*
/// raw bytes.
///
/// A paged file never mixes metadata and raw data within one page — that is the
/// invariant page-typed allocation exists to maintain, and the one thing the C
/// library cannot report on, since it reads such a file happily either way. Raw
/// extents come from the public layout introspection; a page that overlaps one
/// must contain none of [`METADATA_SIGNATURES`].
///
/// # Panics
///
/// Panics if the file cannot be read, no dataset has a raw extent, or a page holds both kinds.
pub fn assert_pages_homogeneous(path: &Path, page: u64, datasets: &[&str]) {
    let bytes = std::fs::read(path).unwrap();
    let f = File::open(path).unwrap();
    let base = f.superblock().base_address().get();
    let mut raw = Vec::new();
    for name in datasets {
        raw.extend(file_space::raw_extents(&f, name));
    }
    assert!(!raw.is_empty(), "expected at least one raw extent to check");
    drop(f);

    let mut raw_pages: Vec<u64> = Vec::new();
    for extent in raw {
        if extent.is_empty() {
            continue;
        }
        let first = (extent.start - base) / page;
        let last = (extent.end - 1 - base) / page;
        for p in first..=last {
            raw_pages.push(p);
        }
    }
    raw_pages.sort_unstable();
    raw_pages.dedup();

    for p in raw_pages {
        let start = (base + p * page) as usize;
        let end = (base + (p + 1) * page).min(bytes.len() as u64) as usize;
        let window = &bytes[start..end];
        for sig in METADATA_SIGNATURES {
            assert!(
                bytes::find_signature(window, sig).is_none(),
                "page {p} holds raw data and the {} signature: a metadata \
                 allocation landed in a raw page",
                String::from_utf8_lossy(*sig)
            );
        }
    }
}

fn configure(builder: &mut FileBuilder, page_size: u64, persist: bool) {
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(persist)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
    );
}
