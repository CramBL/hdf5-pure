#![cfg(feature = "libhdf5")]

use alloc::ffi::CString;
use core::num::NonZeroU32;

use hdf5_pure::File;
use hdf5_pure_core::ArrayType;
use hdf5_pure_core::CompoundMember;
use hdf5_pure_core::CompoundType as CoreCompoundType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::{
    BitFieldType, CharacterSet, DatatypeByteOrder, FixedPointType, FloatingPointType,
    MantissaNormalization, StringPadding, TimeType,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::{DatatypeMessage, DatatypeProperties, OffsetWidth};
use libhdf5::Datatype as NativeDatatype;
use libhdf5::file::LibraryVersion;
use libhdf5::globals;
use libhdf5::types::CompoundField;
use libhdf5::types::CompoundType;
use libhdf5::types::FloatSize;
use libhdf5::types::TypeDescriptor;
use libhdf5_sys::h5i::hid_t;
use libhdf5_sys::h5t;
use libhdf5_sys::h5t::{H5T_class_t, H5T_cset_t, H5T_str_t};
use rstest::rstest;
use test_util::datatype::leaf::Version;
use test_util::datatype::{self, Class};
use test_util_hdf5::lock;

#[rstest]
#[case::integer(Leaf::Integer)]
#[case::float(Leaf::Float)]
#[case::vax(Leaf::Vax)]
#[case::time(Leaf::Time)]
#[case::string(Leaf::String)]
#[case::bitfield(Leaf::Bitfield)]
#[case::opaque(Leaf::Opaque(OpaqueTag::Short))]
#[case::opaque_aligned(Leaf::Opaque(OpaqueTag::Aligned))]
#[case::opaque_maximum(Leaf::Opaque(OpaqueTag::Maximum))]
fn datatype_leaf_codecs_preserve_native_file_versions_and_properties(
    #[case] leaf: Leaf,
    #[values(false, true)] latest: bool,
) {
    let _guard = lock::libhdf5_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("datatype.h5");
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            let version = if latest {
                LibraryVersion::latest()
            } else {
                LibraryVersion::V18
            };
            properties.libver_bounds(version, version)
        })
        .create(&path)
        .unwrap();
    let datatype = leaf.native();
    let dataset = file
        .new_dataset_builder()
        .empty_as(&datatype)
        .shape(0)
        .create("values")
        .unwrap();
    drop(dataset);
    drop(datatype);
    file.close().unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let datatype = dataset.dtype().unwrap();
    let encoded = encode(&datatype);
    drop(datatype);
    drop(dataset);
    file.close().unwrap();
    let body = &encoded[NATIVE_PREFIX_LEN..];
    assert_eq!(body[0] & 0x0f, leaf.class());
    let version = body[0] >> 4;
    if !latest {
        assert_eq!(version, if matches!(leaf, Leaf::Vax) { 3 } else { 1 });
    }
    let (message, consumed) = DatatypeMessage::parse_prefix(body).unwrap();
    assert_eq!(message.version().get(), version);
    assert_eq!(message.properties(), &leaf.properties());
    let canonical = message.serialize(OffsetWidth::Eight).unwrap();
    let semantic = message.to_datatype().unwrap();
    let (decoded, bytes_read) = read::Datatype::parse_prefix(body).unwrap();
    assert_eq!(
        (decoded.into_datatype(), bytes_read),
        (semantic.clone(), consumed)
    );
    let semantic_encoded = format::serialize_datatype(&semantic).unwrap();
    let mut expected = canonical.clone();
    let canonical_version = if matches!(leaf, Leaf::Vax) {
        Version::Three
    } else {
        Version::One
    };
    expected[0] = datatype::header(Class(leaf.class()), canonical_version.get(), [0; 3], 0)[0];
    assert_eq!(semantic_encoded, expected);
    if let Leaf::Opaque(tag) = leaf {
        let mut expected = body[..8].to_vec();
        expected[1] = tag.encoded_len();
        expected.extend(tag.bytes());
        expected.resize(8 + usize::from(tag.encoded_len()), 0);
        assert_eq!(canonical, expected);
        let mut wrapped = encoded[..NATIVE_PREFIX_LEN].to_vec();
        wrapped.extend(canonical);
        let reference = libhdf5::sync::sync(|| {
            // SAFETY: The asserted opaque frame has a complete header and terminated property.
            let id = unsafe { h5t::H5Tdecode1(wrapped.as_ptr().cast()) };
            owned(id)
        });
        assert_eq!(encode(&reference), encoded);
    } else {
        assert_eq!(canonical, &body[..consumed]);
    }
    assert_eq!(&body[consumed..], vec![0; body.len() - consumed]);
    let mut wrapped = encoded[..NATIVE_PREFIX_LEN].to_vec();
    wrapped.extend(semantic_encoded);
    let reference = libhdf5::sync::sync(|| {
        // SAFETY: The frame matches the complete native description at its canonical version,
        // with a terminated property for opaque tags.
        owned(unsafe { h5t::H5Tdecode1(wrapped.as_ptr().cast()) })
    });
    let decoded = encode(&reference);
    assert_eq!(
        DatatypeMessage::parse_prefix(&decoded[NATIVE_PREFIX_LEN..])
            .unwrap()
            .0
            .to_datatype()
            .unwrap(),
        semantic,
    );
    drop(reference);
    let image = std::fs::read(&path).unwrap();
    assert!(
        image
            .windows(consumed)
            .any(|window| window == &body[..consumed])
    );
}

#[rstest]
#[case::compound(false, Version::One)]
#[case::array(true, Version::Two)]
fn ordinary_float_parser_reads_native_legacy_containers(
    #[case] array: bool,
    #[case] version: Version,
) {
    let _guard = lock::libhdf5_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.h5");
    let parent = TypeDescriptor::Float(FloatSize::U8);
    let descriptor = if array {
        TypeDescriptor::FixedArray(Box::new(parent), 1)
    } else {
        TypeDescriptor::Compound(CompoundType {
            fields: vec![CompoundField::new("x", parent, 0, 0)],
            size: 8,
        })
    };
    let datatype = NativeDatatype::from_descriptor(&descriptor).unwrap();
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::Earliest, LibraryVersion::V18)
        })
        .create(&path)
        .unwrap();
    let dataset = file
        .new_dataset_builder()
        .empty_as(&datatype)
        .shape(0)
        .create("values")
        .unwrap();
    drop(dataset);
    drop(datatype);
    file.close().unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let datatype = dataset.dtype().unwrap();
    let encoded = encode(&datatype);
    drop(datatype);
    drop(dataset);
    file.close().unwrap();
    let body = &encoded[NATIVE_PREFIX_LEN..];
    assert_eq!(
        body[0],
        datatype::header(
            if array { Class::ARRAY } else { Class::COMPOUND },
            version.get(),
            [0; 3],
            0,
        )[0]
    );
    let parent = Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        if cfg!(target_endian = "big") {
            DatatypeByteOrder::BigEndian
        } else {
            DatatypeByteOrder::LittleEndian
        },
    ));
    let expected = if array {
        Datatype::Array(ArrayType::new(parent, vec![1]).unwrap())
    } else {
        Datatype::Compound(
            CoreCompoundType::new(
                const { NonZeroU32::new(8).unwrap() },
                vec![CompoundMember::new(
                    DatatypeMemberName::from(c"x"),
                    0,
                    parent,
                )],
            )
            .unwrap(),
        )
    };
    let (decoded, consumed) = read::Datatype::parse_prefix(body).unwrap();
    let actual = decoded.into_datatype();
    assert_eq!(actual, expected);
    let image = std::fs::read(&path).unwrap();
    assert!(
        image
            .windows(consumed)
            .any(|window| window == &body[..consumed])
    );
    let pure = File::from_bytes(image).unwrap();
    let dataset = pure.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), expected);
}

#[derive(Clone, Copy, Debug)]
enum Leaf {
    Integer,
    Float,
    Vax,
    Time,
    String,
    Bitfield,
    Opaque(OpaqueTag),
}

impl Leaf {
    fn native(self) -> NativeDatatype {
        libhdf5::sync::sync(|| {
            let id = match self {
                // SAFETY: Each predefined datatype ID is live, and copying transfers a new ID.
                Self::Integer => unsafe { h5t::H5Tcopy(*globals::H5T_STD_I16BE) },
                // SAFETY: The predefined datatype is live and H5Tcopy returns a new owned ID.
                Self::Float => unsafe { h5t::H5Tcopy(*globals::H5T_IEEE_F64BE) },
                // SAFETY: The predefined VAX datatype is live and H5Tcopy returns a new owned ID.
                Self::Vax => unsafe { h5t::H5Tcopy(*globals::H5T_VAX_F64) },
                // SAFETY: The predefined datatype is live and H5Tcopy returns a new owned ID.
                Self::Time => unsafe { h5t::H5Tcopy(*globals::H5T_UNIX_D32BE) },
                // SAFETY: The predefined datatype is live and H5Tcopy returns a new owned ID.
                Self::String => unsafe { h5t::H5Tcopy(*globals::H5T_C_S1) },
                // SAFETY: The predefined datatype is live and H5Tcopy returns a new owned ID.
                Self::Bitfield => unsafe { h5t::H5Tcopy(*globals::H5T_STD_B32BE) },
                // SAFETY: Opaque is a defined pointer-free class and three is a positive size.
                Self::Opaque(_) => unsafe { h5t::H5Tcreate(H5T_class_t::H5T_OPAQUE, 3) },
            };
            let datatype = owned(id);
            match self {
                Self::String => {
                    assert_eq!(
                        // SAFETY: The lock is held, and `datatype` is a live handle.
                        unsafe { h5t::H5Tset_size(datatype.id(), 7) },
                        0
                    );
                    assert_eq!(
                        // SAFETY: The lock is held, and `datatype` is a live handle.
                        unsafe { h5t::H5Tset_cset(datatype.id(), H5T_cset_t::H5T_CSET_UTF8) },
                        0
                    );
                    assert_eq!(
                        // SAFETY: The lock is held, and `datatype` is a live handle.
                        unsafe { h5t::H5Tset_strpad(datatype.id(), H5T_str_t::H5T_STR_SPACEPAD) },
                        0
                    );
                }
                Self::Opaque(tag) => {
                    let tag = CString::new(tag.bytes()).unwrap();
                    assert_eq!(
                        // SAFETY: The opaque type is live. The tag owns terminated bytes
                        // for this synchronous call.
                        unsafe { h5t::H5Tset_tag(datatype.id(), tag.as_ptr()) },
                        0
                    );
                }
                Self::Integer | Self::Float | Self::Vax | Self::Time | Self::Bitfield => {}
            }
            datatype
        })
    }

    fn class(self) -> u8 {
        match self {
            Self::Integer => 0,
            Self::Float | Self::Vax => 1,
            Self::Time => 2,
            Self::String => 3,
            Self::Bitfield => 4,
            Self::Opaque(_) => 5,
        }
    }

    fn properties(self) -> DatatypeProperties {
        match self {
            Self::Integer => DatatypeProperties::FixedPoint(
                FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 0, 16).unwrap(),
            ),
            Self::Float => DatatypeProperties::FloatingPoint(FloatingPointType::ieee754_binary64(
                DatatypeByteOrder::BigEndian,
            )),
            Self::Vax => DatatypeProperties::FloatingPoint(
                FloatingPointType::builder()
                    .size(8)
                    .byte_order(DatatypeByteOrder::Vax)
                    .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
                    .sign_location(63)
                    .bit_offset(0)
                    .bit_precision(64)
                    .exponent_location(52)
                    .exponent_size(11)
                    .mantissa_location(0)
                    .mantissa_size(52)
                    .exponent_bias(VAX_BIAS)
                    .build()
                    .unwrap(),
            ),
            Self::Time => DatatypeProperties::Time(
                TimeType::new(4, DatatypeByteOrder::BigEndian, 32).unwrap(),
            ),
            Self::String => DatatypeProperties::String {
                size: 7,
                padding: StringPadding::SpacePad,
                charset: CharacterSet::Utf8,
            },
            Self::Bitfield => DatatypeProperties::BitField(
                BitFieldType::new(4, DatatypeByteOrder::BigEndian, 0, 32).unwrap(),
            ),
            Self::Opaque(tag) => DatatypeProperties::Opaque {
                size: 3,
                tag: tag.bytes(),
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum OpaqueTag {
    Aligned,
    Maximum,
    Short,
}

impl OpaqueTag {
    fn bytes(self) -> Vec<u8> {
        match self {
            Self::Short => b"tag".to_vec(),
            Self::Aligned => vec![b't'; 8],
            Self::Maximum => vec![b't'; 247],
        }
    }

    fn encoded_len(self) -> u8 {
        match self {
            Self::Short => 8,
            Self::Aligned => 16,
            Self::Maximum => 248,
        }
    }
}

fn owned(id: hid_t) -> NativeDatatype {
    assert!(id >= 0);
    // SAFETY: Every caller transfers a newly created datatype ID exactly once.
    unsafe { libhdf5::from_id::<NativeDatatype>(id) }.unwrap()
}

fn encode(datatype: &NativeDatatype) -> Vec<u8> {
    libhdf5::sync::sync(|| {
        let mut length = 0;
        assert_eq!(
            // SAFETY: The datatype is live. A null output requests the required byte count.
            unsafe { h5t::H5Tencode(datatype.id(), core::ptr::null_mut(), &mut length) },
            0
        );
        let mut bytes = vec![0; length];
        assert_eq!(
            // SAFETY: The initialized buffer covers the length reported by the preceding call.
            unsafe { h5t::H5Tencode(datatype.id(), bytes.as_mut_ptr().cast(), &mut length) },
            0
        );
        assert_eq!(length, bytes.len());
        bytes
    })
}

/// The two-byte message kind and encoding version written by `H5T_encode` (`H5T.c`, HDF5 2.2.0).
const NATIVE_PREFIX_LEN: usize = 2;

/// The VAX exponent bias assigned by `H5T_INIT_TYPE_DOUBLEVAX_CORE` (`H5T.c`, HDF5 2.2.0).
const VAX_BIAS: u32 = 0x0401;
