//! Reads of dense links and attributes reject a heap block whose checksum does not match.

use hdf5_pure::{AttrValue, Error, File, FileBuilder, FormatError};
use rstest::rstest;
use test_util::temp;

const COUNT: usize = 20;
const DAMAGED: &str = "damage_this_name";

#[derive(Clone, Copy, Debug)]
enum Source {
    Bytes,
    Path,
}

impl Source {
    /// Opens `image` for reading after changing the only copy of [`DAMAGED`] in it.
    fn open_damaged(self, mut image: Vec<u8>) -> File {
        let positions: Vec<usize> = image
            .windows(DAMAGED.len())
            .enumerate()
            .filter(|(_, window)| *window == DAMAGED.as_bytes())
            .map(|(at, _)| at)
            .collect();
        assert_eq!(positions.len(), 1, "the name is stored once");
        image[positions[0]] = b'D';
        match self {
            Self::Bytes => File::from_bytes(image).unwrap(),
            Self::Path => {
                let path = temp::temp_path("damaged_dense_block.h5");
                std::fs::write(&path, image).unwrap();
                File::open(&path).unwrap()
            }
        }
    }
}

#[rstest]
fn dense_links_in_a_damaged_block_are_rejected(
    #[values(Source::Bytes, Source::Path)] source: Source,
) {
    let mut builder = FileBuilder::new();
    for index in 0..COUNT {
        builder
            .create_dataset(&format!("d{index}"))
            .with_data(&[1_i32]);
    }
    builder.create_dataset(DAMAGED).with_data(&[1_i32]);
    let file = source.open_damaged(builder.finish().unwrap());

    assert_checksum_mismatch(&file.root().datasets().unwrap_err());
    // The damage lies in another link of the same block.
    assert_checksum_mismatch(&file.dataset("d3").unwrap_err());
}

#[rstest]
fn dense_attributes_in_a_damaged_block_are_rejected(
    #[values(Source::Bytes, Source::Path)] source: Source,
) {
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d").with_data(&[1_i32]);
    for index in 0..COUNT {
        dataset.set_attr(&format!("a{index}"), AttrValue::F64(1.0));
    }
    dataset.set_attr(DAMAGED, AttrValue::F64(1.0));
    let file = source.open_damaged(builder.finish().unwrap());

    let dataset = file.dataset("d").unwrap();
    assert_checksum_mismatch(&dataset.attrs().unwrap_err());
    // The damage lies in another attribute of the same block.
    assert_checksum_mismatch(&dataset.attr("a3").unwrap_err());
}

fn assert_checksum_mismatch(error: &Error) {
    assert!(
        matches!(error, Error::Format(FormatError::ChecksumMismatch { .. })),
        "{error:?}"
    );
}
