//! Builds HDF5 images with global heap references and version 2 object headers.

use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure_core::ArrayType;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::CompoundTypeBuilder;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::ReferenceType;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_format::__private::{self as format, Encode as _};
use test_util::attribute::Attribute;
use test_util::data_layout;
use test_util::dataspace;
use test_util::global_heap;
use test_util::global_heap::Object;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2::Header;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

/// Selects where an object stores elements that refer to global heap objects.
#[derive(Clone, Copy, Debug)]
pub enum Form {
    /// Stores global heap references in a compact attribute.
    CompactAttribute,
    /// Stores global heap references in a compact dataset.
    CompactDataset,
    /// Stores global heap references in a contiguous dataset.
    ContiguousDataset,
    /// Stores the first element in the fill value of a dataset without data.
    FillValue,
}

impl Form {
    /// Returns the header messages of an object that stores `elements` of `datatype` in this
    /// form, and appends the data of a contiguous dataset to the image of `fixture`.
    ///
    /// # Panics
    ///
    /// Panics if the datatype has a zero size, the first element is incomplete, or the fill
    /// value cannot be serialized.
    pub fn messages(
        self,
        fixture: &mut Fixture,
        datatype: &Datatype,
        elements: &[u8],
    ) -> Vec<Message> {
        let element_size = datatype.stored_size(OffsetWidth::Eight).unwrap().get() as usize;
        let count = (elements.len() / element_size) as u64;
        let space = dataspace::v2(
            1,
            dataspace::Flags::NONE,
            dataspace::Kind::SIMPLE,
            &[count],
            None,
        );
        let mut messages = dataset_messages(datatype, &space);
        let layout = match self {
            Self::CompactAttribute => {
                return vec![Message::new(
                    MessageType::ATTRIBUTE,
                    &Attribute::new(
                        "a",
                        &format::serialize_datatype(datatype).unwrap(),
                        &space,
                        elements,
                    )
                    .build(),
                )];
            }
            Self::CompactDataset => data_layout::compact(elements),
            Self::ContiguousDataset => {
                let address = fixture.image.append(elements) as u64;
                data_layout::contiguous(address, elements.len() as u64)
            }
            Self::FillValue => {
                messages.push(Message::new(
                    MessageType::FILL_VALUE,
                    &format::write::FillValue::new(
                        FillTime::IfSet,
                        Some(&elements[..element_size]),
                    )
                    .unwrap()
                    .to_bytes()
                    .unwrap(),
                ));
                data_layout::contiguous(UNDEFINED_ADDRESS, elements.len() as u64)
            }
        };
        messages.push(Message::new(MessageType::DATA_LAYOUT, &layout));
        messages
    }
}

/// Builds a file with version 2 object headers under a version 3 superblock.
///
/// The root group refers to each linked object through a hard link.
#[derive(Debug)]
pub struct Fixture {
    /// The bytes of the file, including unlinked global heap collections and object headers.
    pub image: Image,
    links: Vec<Message>,
    root_count: Option<NonZeroU32>,
}

impl Fixture {
    /// Starts a file image with a reserved root object header and a version 3 superblock.
    pub fn new() -> Self {
        let mut image = Image::new();
        image.place(0, &superblock().build());
        image.place(Self::ROOT as usize, &[0; ROOT_HEADER_SPACE]);
        Self {
            image,
            links: Vec::new(),
            root_count: None,
        }
    }

    /// Sets the explicit root reference count for [`Self::write`].
    #[must_use]
    pub fn with_root_reference_count(mut self, count: NonZeroU32) -> Self {
        self.root_count = Some(count);
        self
    }

    /// Appends a global heap collection and returns its address in the image.
    pub fn collection(&mut self, objects: &[Object<'_>]) -> u64 {
        self.image
            .append(&global_heap::collection(objects, Widths::EIGHT)) as u64
    }

    /// Appends an object header and adds a hard link to it from the root group.
    pub fn object(&mut self, link_name: &str, messages: Vec<Message>) {
        let address = self.append_header(messages);
        self.link(link_name, address);
    }

    /// Appends an object header without linking it and returns its address.
    pub fn append_header(&mut self, messages: Vec<Message>) -> u64 {
        self.image.append(&Header::new().messages(messages).build()) as u64
    }

    /// Adds a hard link from the root group to the object header at `address`.
    pub fn link(&mut self, link_name: &str, address: u64) {
        self.links.push(hard_link(link_name, address));
    }

    /// Writes the complete image to `path`, with the root header and superblock finalized.
    ///
    /// # Panics
    ///
    /// Panics if the root header exceeds the reserved space or the file cannot be written.
    pub fn write(self, path: &Path) {
        let Self {
            mut image,
            links,
            root_count,
        } = self;
        let link_info = format::LinkInfoMessage::compact(OffsetWidth::Eight, None, false);
        let root = Header::new()
            .message(Message::new(
                MessageType::LINK_INFO,
                &link_info.to_bytes().unwrap(),
            ))
            .messages(root_count.map(|count| Message::reference_count(count.get())))
            .messages(links)
            .build();
        assert!(
            root.len() <= ROOT_HEADER_SPACE,
            "the root header outgrows its space"
        );
        image.place(Self::ROOT as usize, &root);
        let eof = image.as_bytes().len() as u64;
        image.place(0, &superblock().eof_address(eof).build());
        std::fs::write(path, image.build()).unwrap();
    }

    /// The address of the root group's object header, directly after the superblock.
    pub const ROOT: u64 = 48;
}

impl Default for Fixture {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns a version 3 superblock whose root group uses [`Fixture::ROOT`].
fn superblock() -> Superblock {
    Superblock::new(Widths::EIGHT)
        .version(SUPERBLOCK_VERSION)
        .root_header_address(Fixture::ROOT)
}

/// Returns the datatype and dataspace messages of a dataset object header.
///
/// # Panics
///
/// Panics if `datatype` cannot be serialized.
pub fn dataset_messages(datatype: &Datatype, space: &[u8]) -> Vec<Message> {
    vec![
        Message::new(
            MessageType::DATATYPE,
            &format::serialize_datatype(datatype).unwrap(),
        ),
        Message::new(MessageType::DATASPACE, space),
    ]
}

/// Returns a hard-link message that points to the object header at `address`.
pub fn hard_link(link_name: &str, address: u64) -> Message {
    Message::new(
        MessageType::LINK,
        &HardLink::new(link_name, address).build(Widths::EIGHT),
    )
}

/// Encodes a global heap reference using eight-byte file addresses.
pub fn reference(len: u32, collection: u64, index: u32) -> Vec<u8> {
    global_heap::reference(len, collection, index, Widths::EIGHT)
}

/// Returns a null-terminated ASCII variable-length string datatype.
pub fn vlen_string() -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ))
}

/// Returns a compound datatype with an `i32` member and a `member` field.
///
/// # Panics
///
/// Panics if the compound datatype cannot be built.
pub fn with_integer(member: Datatype) -> Datatype {
    CompoundTypeBuilder::new()
        .field("n", Datatype::i32())
        .field("v", member)
        .build()
        .unwrap()
        .into()
}

/// Returns an array datatype with two elements of `base_type`.
///
/// # Panics
///
/// Panics if the array datatype is rejected.
pub fn array_of(base_type: Datatype) -> Datatype {
    Datatype::Array(ArrayType::new(base_type, vec![2]).unwrap())
}

/// Returns an eight-byte object reference datatype.
pub fn object_reference() -> Datatype {
    Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    ))
}

/// Returns a variable-length sequence of 32-bit integers.
pub fn vlen_sequence() -> Datatype {
    Datatype::VariableLength(VariableLengthType::sequence(Datatype::i32()))
}

/// The size in bytes of a global heap reference with eight-byte addresses.
pub const REFERENCE_SIZE: usize = 16;
/// The on-disk value for an undefined eight-byte address.
pub const UNDEFINED_ADDRESS: u64 = u64::MAX;
/// The bytes reserved for the root group's object header, which the fixture writes once every
/// link is known.
const ROOT_HEADER_SPACE: usize = 512;
/// The superblock version written by this fixture.
const SUPERBLOCK_VERSION: u8 = 3;
