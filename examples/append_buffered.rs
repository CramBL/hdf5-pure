//! Buffering appends into whole chunks with `Dataset::buffered_appender`.
//!
//! `Dataset::append` writes on every call, which is the wrong trade for a
//! logger appending a handful of samples at a time into a chunk that holds many:
//! it pays a whole crash-atomic write sequence to add ten elements, and on a
//! filtered dataset it re-encodes the trailing chunk each time.
//!
//! A `BufferedAppender` holds appended elements in memory and writes them only
//! when they complete a chunk, so the file sees one append per chunk rather
//! than one per call, and any append length works. Buffered elements are not in
//! the file until `flush` or `finish` puts them there.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example append_buffered
//! ```

use hdf5_pure::DeflateLevel;
use hdf5_pure::{Error, File, FileBuilder, MaxExtent};

const CHUNK: u64 = 64;
const BATCH: i32 = 10;
const BATCHES: i32 = 25;

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("telemetry.h5");

    // ---- A filtered, unlimited, chunked dataset, initially empty ----------
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("samples")
        .with_data::<i32>(&[])
        .with_shape(&[0])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    builder.write(&path)?;

    // ---- Append ten at a time into a chunk of sixty-four -------------------
    let mut published_appends = 0usize;
    {
        let session = File::open_rw(&path)?;
        let mut samples = session.dataset("samples")?;
        let mut appender = samples.buffered_appender()?;

        let mut published_elements = 0;
        for b in 0..BATCHES {
            let lo = b * BATCH;
            appender.append(&(lo..lo + BATCH).collect::<Vec<i32>>())?;
            // Count completed appends from the published length. The editor can reuse
            // reserved space without changing the file size.
            let now = session.dataset("samples")?.shape()?[0];
            if now != published_elements {
                published_appends += 1;
                published_elements = now;
            }
        }
        println!(
            "{BATCHES} calls of {BATCH} elements into a chunk of {CHUNK}: \
             {published_appends} published appends, {} elements still buffered",
            appender.buffered_elements()
        );
        // The buffered tail reaches the file here. `Drop` would flush too, but
        // could not report a failure.
        appender.finish()?;
    }

    // Twenty-five calls of ten elements fill three chunks of sixty-four and
    // leave 250 - 192 = 58 buffered, with three appends completed during the loop.
    assert_eq!(
        published_appends, 3,
        "expected one published append per completed chunk"
    );

    // ---- Verify -----------------------------------------------------------
    let file = File::open(&path)?;
    let all = file.dataset("samples")?.read::<i32>()?;
    let expected: Vec<i32> = (0..BATCH * BATCHES).collect();
    assert_eq!(all, expected);
    println!("dataset holds {} samples, all accounted for", all.len());
    drop(file);

    // ---- Resuming the log -------------------------------------------------
    // The dataset now ends mid-chunk (250 of 64). A new appender lands it back
    // on a chunk boundary with its first write, which re-encodes that trailing
    // chunk, and every write after it starts on a boundary.
    {
        let session = File::open_rw(&path)?;
        let mut samples = session.dataset("samples")?;
        let mut appender = samples.buffered_appender()?;
        for b in 0..10i32 {
            let lo = BATCH * BATCHES + b * BATCH;
            appender.append(&(lo..lo + BATCH).collect::<Vec<i32>>())?;
        }
        appender.finish()?;
    }

    let file = File::open(&path)?;
    let all = file.dataset("samples")?.read::<i32>()?;
    assert_eq!(all, (0..BATCH * BATCHES + 100).collect::<Vec<i32>>());
    println!("resumed log holds {} samples", all.len());
    println!("buffered append verified");
    Ok(())
}
