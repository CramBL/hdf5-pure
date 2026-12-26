//! Opens or creates an HDF5 file in a child process for file-locking tests.

use core::error::Error as StdError;
use std::env;

use hdf5_pure_engine::{
    Error, File, FileAccessProperties, FileBuilder, FileCreateProperties, FileLocking,
    WriteMarkPolicy,
};

fn main() -> Result<(), Box<dyn StdError>> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or("missing destination path")?;
    let operation = args.next().ok_or("missing operation")?;
    let create = |locking| {
        File::create_with_options(
            &path,
            FileCreateProperties::new(),
            FileAccessProperties::new().with_locking(locking),
        )
        .and_then(File::close)
    };
    let result = match operation.to_str() {
        Some("file-builder") => FileBuilder::new().write(&path),
        Some("create-enabled") => create(FileLocking::Enabled),
        Some("create-disabled") => create(FileLocking::Disabled),
        Some("edit-disabled") => File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .and_then(File::close),
        Some("edit") => File::open_rw(&path).and_then(File::close),
        Some("read") => File::open(&path).map(drop),
        Some("read-disabled") => File::open_with_options(
            &path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .map(drop),
        Some("read-snapshot") => File::open_with_options(
            &path,
            FileAccessProperties::new().with_write_mark_policy(WriteMarkPolicy::AllowSnapshot),
        )
        .map(drop),
        _ => return Err("unknown operation".into()),
    };
    match result {
        Ok(()) => print!("opened"),
        Err(Error::FileLocked(_)) => print!("locked"),
        Err(error) => return Err(error.into()),
    }
    Ok(())
}
