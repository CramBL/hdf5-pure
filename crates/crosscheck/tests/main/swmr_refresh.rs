#![cfg(feature = "__libhdf5-1.10")]
//! SWMR-reader (refresh) tests: hdf5-pure follows an Extensible-Array dataset
//! that an external HDF5 writer appends to.
//!
//! libhdf5 creates the file, reopens it, and extends the dataset.
//! hdf5-pure opens the file with `open_swmr` and `refresh`es to observe
//! the appended rows. The append crosses the direct-data-block -> super-block
//! boundary, so the chunk index grows structurally between refreshes.

use hdf5_pure::{Error, File, FileAccessProperties, MetadataCacheConfig};

use test_util_hdf5::dataset::Unlimited;

/// Reopen `path` read-write and grow the dataset to `new_total` rows valued
/// 0..new_total.
fn c_extend(path: &std::path::Path, new_total: usize) {
    let file = libhdf5::File::open_rw(path).unwrap();
    let ds = file.dataset("d").unwrap();
    ds.resize((new_total,)).unwrap();
    let full: Vec<i32> = (0..new_total as i32).collect();
    ds.write(&full).unwrap();
    file.close().unwrap();
}

#[test]
fn refresh_follows_external_appends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr.h5");

    // Writer creates 100 rows (within the direct data blocks).
    Unlimited::new("d", &(0..100).collect::<Vec<i32>>(), 1).libhdf5_create(&path);

    let mut file = File::open_swmr(&path).unwrap();
    assert!(file.as_bytes().is_empty());
    assert_eq!(file.metadata_cache_stats(), None);
    let initial_size = file.file_size();
    let initial_eof = file.superblock().eof_address;
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![100]);
    assert_eq!(ds.read_i32().unwrap(), (0..100).collect::<Vec<_>>());

    c_extend(&path, 300);

    assert_eq!(file.file_size(), initial_size);
    assert_eq!(file.superblock().eof_address, initial_eof);
    assert_eq!(
        ds.shape().unwrap(),
        vec![100],
        "held handle changed before refresh"
    );
    drop(ds);

    file.refresh().unwrap();
    assert!(file.file_size() > initial_size);
    assert!(file.superblock().eof_address > initial_eof);
    {
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![300]);
        assert_eq!(ds.read_i32().unwrap(), (0..300).collect::<Vec<_>>());
    }

    // A second extension across a larger boundary (super-block nesting).
    c_extend(&path, 5000);
    file.refresh().unwrap();
    {
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![5000]);
        assert_eq!(ds.read_i32().unwrap(), (0..5000).collect::<Vec<_>>());
    }
    file.close().unwrap();
}

#[test]
fn refresh_invalidates_cached_metadata_after_external_appends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr-cached.h5");
    Unlimited::new("d", &(0..100).collect::<Vec<i32>>(), 1).libhdf5_create(&path);

    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File::open_swmr_with_options(&path, properties).unwrap();
    assert!(file.as_bytes().is_empty());
    assert!(file.metadata_cache_stats().is_some());
    let initial_size = file.file_size();
    let initial_eof = file.superblock().eof_address;
    {
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![100]);
        assert_eq!(ds.read_i32().unwrap(), (0..100).collect::<Vec<_>>());
    }
    let warmed = file.metadata_cache_stats().unwrap();
    assert!(warmed.entries() > 0);

    c_extend(&path, 300);

    assert_eq!(file.file_size(), initial_size);
    assert_eq!(file.superblock().eof_address, initial_eof);
    assert_eq!(
        file.dataset("d").unwrap().shape().unwrap(),
        vec![100],
        "cached view changed before refresh"
    );
    let pre_refresh = file.metadata_cache_stats().unwrap();

    file.refresh().unwrap();
    assert!(file.file_size() > initial_size);
    assert!(file.superblock().eof_address > initial_eof);
    let post_refresh = file.metadata_cache_stats().unwrap();
    assert_eq!(post_refresh.entries(), 0);
    assert_eq!(post_refresh.invalidations(), pre_refresh.entries() as u64);
    {
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![300]);
        assert_eq!(ds.read_i32().unwrap(), (0..300).collect::<Vec<_>>());
    }

    c_extend(&path, 5000);
    file.refresh().unwrap();
    {
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![5000]);
        assert_eq!(ds.read_i32().unwrap(), (0..5000).collect::<Vec<_>>());
    }
    file.close().unwrap();
}

#[test]
fn refresh_requires_open_swmr() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.h5");
    Unlimited::new("d", &(0..50).collect::<Vec<i32>>(), 1).libhdf5_create(&path);
    let bytes = std::fs::read(&path).unwrap();
    let mut from_bytes = File::from_bytes(bytes).unwrap();
    let err = from_bytes.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    from_bytes.close().unwrap();

    let mut opened = File::open(&path).unwrap();
    let err = opened.refresh().unwrap_err();
    assert!(matches!(err, Error::SwmrUnsupported), "{err:?}");
    opened.close().unwrap();
}
