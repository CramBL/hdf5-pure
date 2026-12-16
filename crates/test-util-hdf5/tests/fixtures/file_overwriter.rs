use std::env;
use std::error::Error as StdError;

use hdf5_pure_engine::{
    Error, File, FileAccessProperties, FileBuilder, FileCreateProperties, FileLocking,
};

fn main() -> Result<(), Box<dyn StdError>> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or("missing destination path")?;
    let writer = args.next().ok_or("missing writer")?;
    let create = |locking| {
        File::create_with_options(
            &path,
            FileCreateProperties::new(),
            FileAccessProperties::new().with_locking(locking),
        )
        .and_then(File::close)
    };
    let result = match writer.to_str() {
        Some("file-builder") => FileBuilder::new().write(&path),
        Some("create-enabled") => create(FileLocking::Enabled),
        Some("create-disabled") => create(FileLocking::Disabled),
        Some("edit-disabled") => File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .and_then(File::close),
        _ => return Err("unknown writer".into()),
    };
    match result {
        Ok(()) => print!("overwritten"),
        Err(Error::FileLocked(_)) => print!("locked"),
        Err(error) => return Err(error.into()),
    }
    Ok(())
}
