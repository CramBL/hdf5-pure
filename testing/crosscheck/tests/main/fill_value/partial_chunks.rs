//! Padding in the unwritten slots of partial edge chunks.
//!
//! Partial edge chunks include slots outside the dataset extent. Under `H5D_FILL_TIME_IFSET`,
//! both libraries write the fill value into those slots, which become visible after extending the
//! dataset with `resize`.

use std::path::Path;

use hdf5_pure::{DeflateLevel, File, FileBuilder, FillTime, MaxExtent, ScaleOffset};
use test_util_hdf5::dataset::{self, Filter, Unlimited};
use test_util_hdf5::native::file;
use test_util_hdf5::session;

use crate::test_util::dataset as native_dataset;

#[test]
fn extending_into_a_partial_chunk_reads_the_fill_value() {
    let dir = tempfile::tempdir().unwrap();
    let data = [1u32, 2, 3, 4, 5];
    let fill = 77u32;

    let c_path = dir.path().join("c.h5");
    Unlimited::new("col", &data, 4)
        .fill_value(fill)
        .libhdf5_create(&c_path);
    let want = c_extend_and_read(&c_path, 8);
    assert_eq!(
        want,
        vec![1, 2, 3, 4, 5, fill, fill, fill],
        "premise: the reference fills the unwritten slots of an allocated chunk",
    );

    let p_path = dir.path().join("pure.h5");
    Unlimited::new("col", &data, 4)
        .fill_value(fill)
        .pure_create(&p_path);
    assert_eq!(c_extend_and_read(&p_path, 8), want);
}

// Staged append rewrites the trailing chunk.
#[test]
fn appending_leaves_the_fill_value_in_the_rest_of_the_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;

    let p_path = dir.path().join("appended.h5");
    Unlimited::new("col", &[1u32, 2], 4)
        .fill_value(fill)
        .pure_create(&p_path);
    {
        let f = session::open_rw(&p_path).unwrap();
        f.dataset("col")
            .unwrap()
            .append_staged(|b| {
                b.append::<u32>(&[3]);
            })
            .unwrap();
        f.commit().unwrap();
    }
    // Three live elements in a chunk of four. The fourth slot is the one at
    // issue.
    assert_eq!(c_extend_and_read(&p_path, 4), vec![1, 2, 3, fill]);
}

#[test]
fn no_fill_value_still_pads_with_zeros() {
    let dir = tempfile::tempdir().unwrap();
    let data = [1u32, 2, 3, 4, 5];

    let c_path = dir.path().join("c.h5");
    Unlimited::new("col", &data, 4).libhdf5_create(&c_path);
    let p_path = dir.path().join("pure.h5");
    Unlimited::new("col", &data, 4).pure_create(&p_path);

    let want = vec![1, 2, 3, 4, 5, 0, 0, 0];
    assert_eq!(c_extend_and_read(&c_path, 8), want);
    assert_eq!(c_extend_and_read(&p_path, 8), want);
}

#[test]
fn a_zero_fill_value_pads_with_zeros() {
    let dir = tempfile::tempdir().unwrap();
    let data = [1u32, 2, 3, 4, 5];
    let p_path = dir.path().join("pure.h5");
    Unlimited::new("col", &data, 4)
        .fill_value(0)
        .pure_create(&p_path);
    assert_eq!(c_extend_and_read(&p_path, 8), vec![1, 2, 3, 4, 5, 0, 0, 0]);
}

#[test]
fn a_filtered_partial_chunk_is_padded_before_compression() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;
    let data: Vec<u32> = (0..5).collect();
    let p_path = dir.path().join("deflate.h5");
    Unlimited::new("col", &data, 4)
        .fill_value(fill)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&p_path);

    assert_eq!(
        c_extend_and_read(&p_path, 8),
        vec![0, 1, 2, 3, 4, fill, fill, fill]
    );
}

#[test]
fn a_scale_offset_partial_chunk_is_padded_before_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;
    let data: Vec<u32> = (0..5).collect();
    let p_path = dir.path().join("so.h5");
    Unlimited::new("col", &data, 4)
        .fill_value(fill)
        .filters(&[Filter::ScaleOffset(ScaleOffset::Integer(0))])
        .pure_create(&p_path);

    assert_eq!(
        c_extend_and_read(&p_path, 8),
        vec![0, 1, 2, 3, 4, fill, fill, fill]
    );
}

// Immediate append through `Dataset::append` rewrites the trailing chunk.
#[test]
fn an_immediate_append_leaves_the_fill_value_in_the_rest_of_the_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;
    let path = dir.path().join("immediate.h5");
    Unlimited::new("col", &[1u32, 2], 4)
        .fill_value(fill)
        .pure_create(&path);
    {
        let f = session::open_rw(&path).unwrap();
        let mut ds = f.dataset("col").unwrap();
        ds.append(&[3u32]).unwrap();
    }
    assert_eq!(c_extend_and_read(&path, 4), vec![1, 2, 3, fill]);
}

// Under `H5D_FILL_TIME_NEVER`, unwritten slots in an allocated chunk remain zero even when a
// fill value is set.
#[test]
#[cfg(target_endian = "little")]
fn a_fill_time_of_never_still_pads_with_zeros() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("never.h5");
    {
        let file = file::libhdf5_create_v110(&path);
        let ds = native_dataset::create_empty::<u32>(
            &file,
            "col",
            (libhdf5::Extent::resizable(2),),
            |properties| {
                properties
                    .chunk((4,))
                    .fill_value(77u32)
                    .fill_time(libhdf5::dataset::FillTime::Never);
            },
        );
        ds.write_raw(&[1u32, 2]).unwrap();
        file.close().unwrap();
    }
    // Premise: the fixture really does declare Never with a fill value set.
    {
        let f = libhdf5::File::open(&path).unwrap();
        let dcpl = f.dataset("col").unwrap().dcpl().unwrap();
        assert_eq!(dcpl.fill_time(), libhdf5::dataset::FillTime::Never);
        assert_eq!(dcpl.get_fill_value_as::<u32>().unwrap(), Some(77));
        f.close().unwrap();
    }
    {
        let f = session::open_rw(&path).unwrap();
        let mut ds = f.dataset("col").unwrap();
        ds.append(&[3u32]).unwrap();
    }
    assert_eq!(
        c_extend_and_read(&path, 4),
        vec![1, 2, 3, 0],
        "a fill value the file says is never written must not be written",
    );
}

// `Dataset::write_staged` rebuilds every chunk using the dataset's existing fill value.
#[test]
#[cfg(target_endian = "little")]
fn overwriting_values_keeps_the_fill_value_in_the_rest_of_the_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;
    let path = dir.path().join("overwrite.h5");
    Unlimited::new("col", &[1u32, 2, 3, 4, 5], 4)
        .fill_value(fill)
        .libhdf5_create(&path);

    {
        let session = session::open_rw(&path).unwrap();
        session
            .dataset("col")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<u32>(&[9u32, 8, 7, 6, 5]);
            })
            .unwrap();
        session.commit().unwrap();
    }

    assert_eq!(
        c_extend_and_read(&path, 8),
        vec![9, 8, 7, 6, 5, fill, fill, fill]
    );
}

#[test]
fn a_dataset_created_in_a_session_pads_with_its_fill_value() {
    let dir = tempfile::tempdir().unwrap();
    let fill = 77u32;
    let path = dir.path().join("session.h5");
    // Any file to open. The dataset under test is added to it.
    FileBuilder::new().write(&path).unwrap();

    {
        let session = session::open_rw(&path).unwrap();
        session
            .root()
            .create_dataset("col", |b| {
                b.with_data::<u32>(&[1u32, 2, 3, 4, 5])
                    .with_shape(&[5])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[4])
                    .with_fill_value(fill);
            })
            .unwrap();
        session.commit().unwrap();
    }

    assert_eq!(
        c_extend_and_read(&path, 8),
        vec![1, 2, 3, 4, 5, fill, fill, fill]
    );
}

#[test]
#[cfg(target_endian = "little")]
fn a_partial_chunk_is_filled_in_every_dimension() {
    // Overhang in the inner dimension only, the outer only, and both.
    assert_chunks_match_the_c_library(&[3, 3], &[2, 2], 77);
    assert_chunks_match_the_c_library(&[4, 3], &[2, 2], 77);
    assert_chunks_match_the_c_library(&[3, 4], &[2, 2], 77);
    // Rank 3, overhang in all three.
    assert_chunks_match_the_c_library(&[3, 3, 3], &[2, 2, 2], 77);
}

#[test]
fn a_partial_chunk_of_single_byte_elements_is_filled() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u8.h5");
    Unlimited::new("col", &[1u8, 2, 3, 4, 5], 4)
        .fill_value(9u8)
        .pure_create(&path);

    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.dataset("col").unwrap().resize((8,)).unwrap();
        f.close().unwrap();
    }
    let got = libhdf5::File::open(&path)
        .unwrap()
        .dataset("col")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    assert_eq!(got, vec![1, 2, 3, 4, 5, 9, 9, 9]);
}

#[test]
#[cfg(target_endian = "little")]
fn c_reads_pure_written_chunk_padding_under_fill_time_never() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pure_never_pad.h5");
    let fill = 77u32;
    let data = [1u32, 2, 3, 4, 5];

    let mut b = FileBuilder::new();
    b.create_dataset("col")
        .with_data::<u32>(&data)
        .with_shape(&[5])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4])
        .with_fill_value(fill)
        .with_fill_time(FillTime::Never);
    b.write(&path).unwrap();

    assert_eq!(c_extend_and_read(&path, 8), vec![1, 2, 3, 4, 5, 0, 0, 0]);
}

/// Resizes dataset `col` to `to` elements with libhdf5 without writing new data, then reads
/// the dataset back through libhdf5.
fn c_extend_and_read(path: &Path, to: usize) -> Vec<u32> {
    {
        let f = libhdf5::File::open_rw(path).unwrap();
        f.dataset("col").unwrap().resize((to,)).unwrap();
        f.close().unwrap();
    }
    dataset::read_libhdf5(path, "col")
}

/// Compares the stored chunk bytes of a multi-dimensional partial-edge dataset against
/// libhdf5 directly, without resizing.
fn assert_chunks_match_the_c_library(shape: &[usize], chunks: &[usize], fill: u32) {
    let dir = tempfile::tempdir().unwrap();
    let n: usize = shape.iter().product();
    let data: Vec<u32> = (1..=n as u32).collect();

    let c_path = dir.path().join("c.h5");
    {
        let file = file::libhdf5_create_v110(&c_path);
        let ds = file
            .new_dataset::<u32>()
            .chunk(chunks)
            .shape(shape)
            .fill_value(fill)
            .create("col")
            .unwrap();
        ds.write_raw(&data).unwrap();
        file.close().unwrap();
    }

    let p_path = dir.path().join("pure.h5");
    let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    let chunks_u64: Vec<u64> = chunks.iter().map(|&d| d as u64).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("col")
        .with_data::<u32>(&data)
        .with_shape(&shape_u64)
        .with_chunks(&chunks_u64)
        .with_fill_value(fill);
    b.write(&p_path).unwrap();

    assert_eq!(
        stored_chunks(&p_path),
        stored_chunks(&c_path),
        "shape {shape:?} chunks {chunks:?}: stored chunk bytes differ from the reference",
    );
}

/// Returns each chunk's offset and raw stored bytes, sorted by offset.
fn stored_chunks(path: &Path) -> Vec<(Vec<u64>, Vec<u8>)> {
    let bytes = std::fs::read(path).unwrap();
    let f = File::open(path).unwrap();
    let ds = f.dataset("col").unwrap();
    let mut out: Vec<(Vec<u64>, Vec<u8>)> = ds
        .chunks()
        .unwrap()
        .into_iter()
        .map(|c| {
            let s = usize::try_from(c.address().get()).unwrap();
            let n = usize::try_from(c.storage_size()).unwrap();
            (c.offset().to_vec(), bytes[s..s + n].to_vec())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
