//! LZF decoder vectors and pipeline metadata produced by h5py.
//!
//! The codec in `crates/hdf5-pure-filter/src/lzf.rs` decodes extracted single-filter streams
//! to the expected raw bytes. Masked chunks are compared directly with those bytes. Tests
//! compare writer pipeline parameters with the manifest and check encoded streams by round trips.
//!
//! Native tests in `testing/crosscheck/tests/main/lzf.rs` check fresh writer output through
//! liblzf. Tests in `tests/main/lzf_roundtrip.rs` read chained pipelines and files with multiple
//! chunks. LZF permits different compressed representations of the same
//! values, so native write conformance checks decoded values and pipeline metadata.
//!
//! Regenerate on a little-endian host with the producer dependencies pinned in
//! `tests/data/h5py/lzf/regen.py`:
//!
//! ```console
//! just test-data::lzf
//! ```

use std::fs;

use hdf5_pure_engine::__private::chunked_write::{ChunkOptions, FilterKind};
use serde::Deserialize;

use crate::filter_pipeline::{FILTER_LZF, FILTER_SHUFFLE};

#[derive(Debug, Deserialize)]
struct Manifest {
    fixtures: Vec<Fixture>,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    name: String,
    /// Element type, as one of `regen.py`'s `NP_DTYPE` keys.
    dtype: String,
    chunk_shape: Vec<u64>,
    filters: Vec<u16>,
    /// h5py's flags word on the LZF filter: 1 (`H5Z_FLAG_OPTIONAL`).
    lzf_flags: u16,
    cd_values_u32: Vec<u32>,
    /// Measured per-chunk mask; absent for multi-chunk fixtures, whose
    /// manifest records only whole-dataset facts.
    filter_mask: Option<u32>,
    raw_bytes_len: usize,
    compressed_bytes_len: Option<usize>,
}

impl Fixture {
    fn element_size(&self) -> u32 {
        match self.dtype.as_str() {
            "u8" | "i8" => 1,
            "i16" | "u16" => 2,
            "i32" | "u32" | "f32" => 4,
            "i64" | "u64" | "f64" => 8,
            other => panic!("{}: unhandled manifest dtype {other}", self.name),
        }
    }
}

fn load_manifest() -> Manifest {
    let path = test_util::data("h5py/lzf/manifest.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "read {}: {e}\n(run regen.py to produce fixtures)",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("parse manifest.json")
}

fn read_bin(name: &str) -> Vec<u8> {
    let path = test_util::data("h5py/lzf").join(name);
    fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn writer_pipeline_matches_h5py() {
    let manifest = load_manifest();
    assert!(
        !manifest.fixtures.is_empty(),
        "manifest.json lists no fixtures; run regen.py"
    );

    for fix in &manifest.fixtures {
        assert!(
            fix.filters.contains(&FILTER_LZF),
            "{}: fixture is not an LZF fixture",
            fix.name
        );

        let mut options = ChunkOptions {
            chunk_dims: Some(fix.chunk_shape.clone()),
            ..ChunkOptions::default()
        };
        if fix.filters.contains(&FILTER_SHUFFLE) {
            options.set_filter(FilterKind::Shuffle);
        }
        options.set_filter(FilterKind::Lzf);
        let pipeline = options
            .build_pipeline(
                &crate::filters::basic_chunk_context(&fix.chunk_shape, fix.element_size()),
                crate::fill_value::FillPattern::ZERO,
            )
            .unwrap_or_else(|e| panic!("{}: build_pipeline: {e:?}", fix.name))
            .unwrap_or_else(|| panic!("{}: writer produced no pipeline", fix.name));

        let ids: Vec<u16> = pipeline.filters().iter().map(|f| f.filter_id).collect();
        assert_eq!(ids, fix.filters, "{}: filter ids or order", fix.name);

        let ours = pipeline
            .filters()
            .iter()
            .find(|f| f.filter_id == FILTER_LZF)
            .expect("lzf requested");
        assert_eq!(ours.name.as_deref(), Some("lzf"), "{}: name", fix.name);
        assert_eq!(ours.flags, fix.lzf_flags, "{}: flags", fix.name);
        assert_eq!(
            ours.client_data, fix.cd_values_u32,
            "{}: cd_values",
            fix.name
        );
    }
}

#[test]
fn lzf_crosscheck() {
    let manifest = load_manifest();
    let mut verified = 0usize;

    for fix in &manifest.fixtures {
        // Only single-filter LZF fixtures with an extracted single-chunk
        // stream are codec-comparable here; the rest are exercised through
        // the full reader in tests/main/lzf_roundtrip.rs.
        if fix.filters != [FILTER_LZF] || fix.compressed_bytes_len.is_none() {
            continue;
        }
        let raw = read_bin(&format!("{}.raw.bin", fix.name));
        let stored = read_bin(&format!("{}.compressed.bin", fix.name));
        assert_eq!(raw.len(), fix.raw_bytes_len, "{}: manifest drift", fix.name);

        if fix.filter_mask.unwrap_or(0) & 1 == 1 {
            // h5py skipped its optional LZF: the chunk is stored raw.
            assert_eq!(stored, raw, "{}: masked chunk must be raw", fix.name);
        } else {
            let decoded = hdf5_pure_filter::__private::decompress_lzf(&stored, Some(raw.len()))
                .unwrap_or_else(|e| panic!("{}: reference stream decode: {e:?}", fix.name));
            assert_eq!(decoded, raw, "{}: decode mismatch", fix.name);
        }

        // Our stream need not equal liblzf's, but it must round-trip.
        let ours = hdf5_pure_filter::__private::compress_lzf(&raw);
        assert_eq!(
            hdf5_pure_filter::__private::decompress_lzf(&ours, Some(raw.len())).unwrap(),
            raw,
            "{}: our stream fails to round-trip",
            fix.name
        );
        verified += 1;
    }

    // A green result with zero positively-verified fixtures is not a pass at
    // all: every assertion above sits behind the `continue`, so a manifest
    // that stopped recording extracted streams would leave this test green
    // while checking nothing.
    assert!(
        verified > 0,
        "LZF crosscheck verified 0 of {} manifest fixtures against h5py; \
         no codec-comparable stream was found. Run regen.py.",
        manifest.fixtures.len()
    );
}
