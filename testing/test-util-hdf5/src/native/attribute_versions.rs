//! Attributes that libhdf5 writes under three storage settings, and their values as libhdf5
//! reads them.

use std::path::Path;

use libhdf5::Location;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::attribute_create::CharEncoding;
use libhdf5::plist::file_create::{SharedMessageIndex, SharedMessageType};

/// The library version bounds and the shared-message settings of the file [`write()`] creates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Storage {
    /// The earliest library version as the low bound.
    Earliest,
    /// The earliest low bound, with a shared-message index for every datatype and simple
    /// dataspace message.
    SharedMessages,
    /// Version 1.8 as the low bound.
    V18,
}

/// An attribute as libhdf5 reads it.
#[derive(Debug)]
pub struct NativeAttribute {
    /// The attribute name.
    pub name: &'static str,
    /// The `i32` values in native byte order.
    pub values: Vec<u8>,
    /// The size of the stored values in bytes, from `H5Aget_storage_size`.
    pub storage_size: u64,
}

/// Creates the file at `path` under `storage` and writes four one-dimensional `i32` attributes on
/// its root group.
///
/// Commits the `i32` datatype as `integer` first. `inline` holds three values, `empty` none,
/// `committed` two values of the committed datatype, and `é` one value under a UTF-8 name.
/// Returns each attribute as libhdf5 reads it before it closes the file.
///
/// # Panics
///
/// Panics if libhdf5 fails to create, write, read, or close the file.
pub fn write(path: &Path, storage: Storage) -> Vec<NativeAttribute> {
    let low = match storage {
        Storage::Earliest | Storage::SharedMessages => LibraryVersion::Earliest,
        Storage::V18 => LibraryVersion::V18,
    };
    let mut options = libhdf5::File::with_options();
    options.with_fapl(|properties| properties.libver_bounds(low, LibraryVersion::latest()));
    if storage == Storage::SharedMessages {
        options.with_fcpl(|properties| {
            properties.shared_mesg_indexes(&[SharedMessageIndex {
                message_types: SharedMessageType::DATATYPE | SharedMessageType::SIMPLE_DATASPACE,
                min_message_size: 1,
            }])
        });
    }
    let file = options.create(path).unwrap();
    let committed = libhdf5::Datatype::from_type::<i32>().unwrap();
    file.commit_datatype("integer", &committed).unwrap();
    for (name, values) in ATTRIBUTES {
        let builder = match name {
            COMMITTED => file.new_attr_builder().empty_as(&committed),
            _ => file.new_attr::<i32>(),
        };
        let encoding = if name.is_ascii() {
            CharEncoding::Ascii
        } else {
            CharEncoding::Utf8
        };
        let attribute = builder
            .char_encoding(encoding)
            .shape([values.len()])
            .create(name)
            .unwrap();
        if !values.is_empty() {
            attribute.write_raw(values).unwrap();
        }
    }
    drop(committed);
    let observed = ATTRIBUTES
        .iter()
        .map(|&(name, _)| observe(&file, name))
        .collect();
    file.close().unwrap();
    observed
}

fn observe(location: &Location, name: &'static str) -> NativeAttribute {
    let attribute = location.attr(name).unwrap();
    NativeAttribute {
        name,
        values: attribute
            .read_raw::<i32>()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect(),
        storage_size: attribute.storage_size(),
    }
}

const COMMITTED: &str = "committed";

const ATTRIBUTES: [(&str, &[i32]); 4] = [
    ("inline", &[11, 13, 17]),
    ("empty", &[]),
    (COMMITTED, &[19, 23]),
    ("é", &[29]),
];
