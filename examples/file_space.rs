//! Demonstrates free-space reuse across editing sessions.
//!
//! Deletes a dataset and writes its replacement after reopening the file.
//! Compares persistent [`FsmAggr`](FileSpaceStrategy::FsmAggr) and [`Page`](FileSpaceStrategy::Page)
//! with nonpersistent [`FsmAggr`](FileSpaceStrategy::FsmAggr).
//!
//! Run with:
//!
//! ```bash
//! cargo run --example file_space
//! ```

#![expect(
    clippy::std_instead_of_core,
    reason = "users copy the examples into programs that use `std`"
)]

use std::error::Error as StdError;
use std::path::Path;

use hdf5_pure::{File, FileBuilder, FileSpaceSettings};

fn main() -> Result<(), Box<dyn StdError>> {
    let dir = tempfile::tempdir()?;
    for (filename, settings) in [
        (
            "managed.h5",
            FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
        ),
        (
            "paged.h5",
            FileSpaceSettings::page().with_persistence(true).build(),
        ),
        (
            "control.h5",
            FileSpaceSettings::fsm_aggr()
                .with_persistence(false)
                .build(),
        ),
    ] {
        println!(
            "\n{}, persistence = {}",
            settings.strategy(),
            settings.persist()
        );
        replace_dataset_across_sessions(&dir.path().join(filename), settings)?;
    }
    Ok(())
}

fn replace_dataset_across_sessions(
    path: &Path,
    settings: FileSpaceSettings,
) -> Result<(), Box<dyn StdError>> {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder
        .create_dataset("scratch")
        .with_data(&vec![0.0; 4096]);
    builder.write(path)?;

    let session = File::open_rw(path)?;
    session.root().create_dataset("keep", |dataset| {
        dataset.with_data(&vec![1; 4096]);
    })?;
    session.commit()?;
    drop(session);
    println!(
        "  before deletion: {} bytes",
        std::fs::metadata(path)?.len()
    );

    let session = File::open_rw(path)?;
    session.root().delete("scratch")?;
    session.commit()?;
    drop(session);

    let file = File::open(path)?;
    match file.persisted_free_sections()? {
        Some(report) => println!(
            "  after reopening: {} bytes of persisted free space",
            report.free_bytes()
        ),
        None => println!("  after reopening: free space is not persisted"),
    }
    drop(file);

    let session = File::open_rw(path)?;
    session.root().create_dataset("replacement", |dataset| {
        dataset.with_data(&vec![7.0; 4096]);
    })?;
    session.commit()?;
    drop(session);
    println!(
        "  after replacement: {} bytes",
        std::fs::metadata(path)?.len()
    );

    let file = File::open(path)?;
    if file.dataset("keep")?.read::<i32>()? != vec![1; 4096] {
        return Err("surviving dataset differs from the original data".into());
    }
    if file.dataset("replacement")?.read::<f64>()? != vec![7.0; 4096] {
        return Err("replacement dataset differs from the new data".into());
    }
    Ok(())
}
