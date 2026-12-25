//! SWMR (single writer, multiple readers): append to an unlimited dataset in
//! place while a reader follows the growing file.
//!
//! The writer appends chunks and flushes durably so readers only ever observe a
//! consistent prefix; a reader calls `refresh()` to pick up new data. This
//! interoperates with the reference HDF5 C library and h5py in both directions.
//! This single-process example writes and then reads to show the mechanics; in
//! practice the writer and reader are separate processes.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example swmr
//! ```

use hdf5_pure::{Error, File, FileBuilder, MaxExtent};

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("stream.h5");

    // The dataset must have one unlimited dimension and be chunked. The latest
    // format indexes it with an Extensible Array automatically.
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("log")
        .with_data(&[0, 1, 2]) // initial rows
        .with_shape(&[3])
        .with_maxshape(&[MaxExtent::unlimited()]) // one unlimited dimension
        .with_chunks(&[1]);
    builder.write(&path)?;

    // A reader opens the file before the appends happen.
    let mut reader = File::open_swmr(&path)?;
    let rows_before = reader.dataset("log")?.shape()?[0];
    println!("reader sees {rows_before} rows initially");

    // The writer appends in place. Each call flushes durably, leaving the file
    // valid for the concurrent reader throughout.
    let writer = File::open_swmr_writer(&path)?;
    writer.dataset("log")?.append(&[3, 4, 5])?;
    writer.dataset("log")?.append(&[6, 7])?;
    writer.close()?; // Clears the SWMR flag, as dropping the writer does.

    // The reader refreshes to observe the appended data.
    reader.refresh()?;
    let ds = reader.dataset("log")?;
    let rows_after = ds.shape()?[0];
    let values = ds.read::<i32>()?;
    println!("after refresh: {rows_after} rows = {values:?}");

    assert_eq!(rows_before, 3);
    assert_eq!(rows_after, 8);
    assert_eq!(values, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    println!("\nSWMR append + refresh verified");
    Ok(())
}
