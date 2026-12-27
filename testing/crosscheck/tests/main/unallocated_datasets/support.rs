use std::path::Path;

use hdf5_pure::{DatasetBuilder, FileBuilder, MessageType};
use hdf5_pure_format::__private::{AccessMode, ChunkIndexLayout, DataLayout, FormatWidths};
use test_util::extensible_array;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::session;

/// Dataset creation paths exercised by the unallocated-storage crosschecks.
#[derive(Clone, Copy, Debug)]
pub(super) enum Creation {
    Buffered,
    Edit,
    Streaming,
}

impl Creation {
    pub(super) fn write(self, path: &Path, configure: impl FnOnce(&mut DatasetBuilder)) {
        match self {
            Self::Buffered | Self::Streaming => {
                let mut builder = FileBuilder::new();
                configure(builder.create_dataset("schema"));
                if matches!(self, Self::Streaming) {
                    builder.write(path).unwrap();
                } else {
                    std::fs::write(path, builder.finish().unwrap()).unwrap();
                }
            }
            Self::Edit => {
                FileBuilder::new().write(path).unwrap();
                let file = session::open_rw(path).unwrap();
                file.root().create_dataset("schema", configure).unwrap();
                file.commit().unwrap();
                file.close().unwrap();
            }
        }
    }
}

/// Asserts that dataset `name` in `path` has a chunked Extensible Array layout with an
/// undefined index address and without an Extensible Array header or index block on disk.
pub(crate) fn assert_deferred_layout(path: &Path, name: &str) {
    let native = libhdf5::File::open(path).unwrap();
    let address = usize::try_from(c_object::header_address(&native, name)).unwrap();
    native.close().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        address,
        FormatWidths::EIGHT,
    )
    .unwrap();
    let layout = header
        .messages
        .into_iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap()
        .data;
    assert_eq!(&layout[layout.len() - 8..], &[u8::MAX; 8]);
    assert!(matches!(
        DataLayout::decode_prefix(&layout, FormatWidths::from_sizes(8, 8).unwrap())
            .unwrap()
            .into_value()
            .into_layout(),
        DataLayout::Chunked {
            index: ChunkIndexLayout::ExtensibleArray { address: None, .. },
            ..
        }
    ));
    assert!(test_util::bytes::signature_offsets(&bytes, extensible_array::SIGNATURE).is_empty());
    assert!(
        test_util::bytes::signature_offsets(&bytes, extensible_array::INDEX_SIGNATURE).is_empty()
    );
}
