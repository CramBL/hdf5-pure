use hdf5_pure::DatasetBuilder;
use hdf5_pure::Error;
use hdf5_pure::FileBuilder;
use test_util_hdf5::session;

#[expect(
    clippy::panic_in_result_fn,
    reason = "rejected schemas must leave pending edits and committed bytes unchanged"
)]
pub(super) fn edit_schema(configure: impl FnOnce(&mut DatasetBuilder)) -> Result<Vec<u8>, Error> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("schema.h5");
    FileBuilder::new().write(&path).unwrap();
    let before = std::fs::read(&path).unwrap();
    {
        let file = session::open_rw(&path).unwrap();
        let result = file.root().create_dataset("schema", configure);
        if let Err(error) = result {
            assert!(!file.has_staged_edits());
            file.commit().unwrap();
            drop(file);
            assert_eq!(std::fs::read(&path).unwrap(), before);
            return Err(error);
        }
        file.commit()?;
    }
    Ok(std::fs::read(path).unwrap())
}
