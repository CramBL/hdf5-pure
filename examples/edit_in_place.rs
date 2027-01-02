//! Editing an existing file in place with `File::open_rw`: add, overwrite, copy
//! (within the file and across two open files), and delete objects, and edit
//! group attributes, without rewriting the file from scratch.
//!
//! New data and rebuilt object headers are appended at end-of-file and the
//! superblock is repointed last, so a failed commit leaves the original file
//! valid and the cost is proportional to what changes.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example edit_in_place
//! ```

use hdf5_pure::DeflateLevel;
use hdf5_pure::{AttrValue, Error, File, FileBuilder, FormatError};

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("data.h5");

    // ---- Start from an existing file ------------------------------------
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("temperature")
        .with_data(&[22.5, 23.1, 21.8]);
    let sensors = builder.create_group("sensors");
    sensors.create_dataset("pressure").with_data(&[101.3_f32]);
    builder.write(&path)?;
    let original_len = std::fs::metadata(&path)?.len();

    // ---- A second, separate file to copy an object out of ---------------
    let lib_path = dir.path().join("library.h5");
    let mut lib_builder = FileBuilder::new();
    lib_builder
        .create_dataset("calibration")
        .with_data(&[0.99, 1.00, 1.01]);
    lib_builder.write(&lib_path)?;
    let library = File::open(&lib_path)?;

    // ---- Edit it in place -----------------------------------------------
    let session = File::open_rw(&path)?;
    session.root().create_group_with("run2", |g| {
        g.set_attr("kind", AttrValue::AsciiString("trial".into()));
    })?;
    session.root().create_dataset("run2/signal", |b| {
        b.with_data(&[1.0, 2.0, 3.0]);
    })?;
    // A chunked, shuffled, deflate-compressed dataset can be added in place too;
    // its chunk data and index are appended just like a contiguous blob.
    let waveform: Vec<f64> = (0..4096).map(|i| (f64::from(i) * 0.01).sin()).collect();
    session.root().create_dataset("run2/waveform", |b| {
        b.with_data(&waveform)
            .with_chunks(&[512])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
    })?;
    // Overwrite an existing dataset's values in place (H5Dwrite). Same datatype
    // and shape (3 f64), so the new bytes go straight into the existing block.
    session.dataset("temperature")?.write_staged(|b| {
        b.with_data(&[24.0, 24.4, 23.9]);
    })?;
    session.copy("temperature", "temperature_backup")?; // H5Ocopy (same file)
    // Cross-file H5Ocopy: pull an object out of another open file.
    session.copy_from(&library, "calibration", "run2/calibration")?;
    session.root().delete("sensors/pressure")?; // H5Ldelete
    session.commit()?;
    drop(session); // release the editor's exclusive lock before reopening to read

    // ---- Verify ---------------------------------------------------------
    let file = File::open(&path)?;
    let signal = file.dataset("run2/signal")?.read::<f64>()?;
    let waveform_read = file.dataset("run2/waveform")?.read::<f64>()?;
    let backup = file.dataset("temperature_backup")?.read::<f64>()?;
    let run2_kind = file
        .group("run2")?
        .attr("kind")?
        .map(|attr| attr.value())
        .transpose()?;
    let calibration = file.dataset("run2/calibration")?.read::<f64>()?;

    let temperature = file.dataset("temperature")?.read::<f64>()?;

    println!("added   run2/signal        = {signal:?}");
    println!("overwr. temperature        = {temperature:?}");
    println!(
        "added   run2/waveform      = {} compressed samples",
        waveform_read.len()
    );
    println!("copied  temperature_backup = {backup:?}");
    println!("copied  run2/calibration   = {calibration:?} (from library.h5)");
    println!("group   run2.kind          = {run2_kind:?}");
    println!(
        "deleted sensors/pressure   -> {:?}",
        file.dataset("sensors/pressure").is_err()
    );
    println!(
        "\nfile grew from {original_len} to {} bytes",
        std::fs::metadata(&path)?.len()
    );

    assert_eq!(signal, vec![1.0, 2.0, 3.0]);
    assert_eq!(waveform_read, waveform);
    assert_eq!(temperature, vec![24.0, 24.4, 23.9]); // overwritten value
    // The backup is a copy of the pre-commit on-disk dataset, captured before the
    // overwrite was applied, so it keeps the original values.
    assert_eq!(backup, vec![22.5, 23.1, 21.8]);
    assert_eq!(calibration, vec![0.99, 1.00, 1.01]);
    let deleted = file.dataset("sensors/pressure");
    assert!(
        matches!(&deleted, Err(Error::Format(FormatError::PathNotFound(path))) if path == "sensors/pressure"),
        "{deleted:?}"
    );
    println!("in-place edits verified");
    Ok(())
}
