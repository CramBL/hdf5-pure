use std::path::Path;

use hdf5_pure::FileBuilder;

/// Write a starter file with one dataset, returning its path.
pub(super) fn write_starter(path: &Path) {
    let mut b = FileBuilder::new();
    b.create_dataset("original")
        .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    b.write(path).unwrap();
}
