use std::path::Path;

use hdf5_pure::DatasetBuilder;
use hdf5_pure::Error;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use test_util_hdf5::session;

#[derive(Clone, Copy)]
pub(super) enum SchemaCreation {
    Buffered,
    Edit,
    Streaming,
}

impl SchemaCreation {
    pub(super) fn write(
        self,
        path: &Path,
        settings: FileSpaceSettings,
        configure: impl FnOnce(&mut DatasetBuilder),
    ) {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(settings);
        match self {
            Self::Buffered => {
                configure(builder.create_dataset("schema"));
                std::fs::write(path, builder.finish().unwrap()).unwrap();
            }
            Self::Streaming => {
                configure(builder.create_dataset("schema"));
                builder.write(path).unwrap();
            }
            Self::Edit => {
                builder.write(path).unwrap();
                let file = session::open_rw(path).unwrap();
                file.root().create_dataset("schema", configure).unwrap();
                file.commit().unwrap();
                file.close().unwrap();
            }
        }
    }
}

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
