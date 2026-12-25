//! Numeric dataset fixtures written through the reference library.

use alloc::ffi::CString;
use core::ffi::CStr;
use std::path::Path;

#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_core::DatatypeByteOrder;
use libhdf5::Datatype;
use libhdf5::H5Type;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::datatype::ByteOrder as NativeByteOrder;
use libhdf5::globals;
use libhdf5::types::TypeDescriptor;
use libhdf5_sys::h5d;
use libhdf5_sys::h5p::H5P_DEFAULT;
use libhdf5_sys::h5s;
use libhdf5_sys::h5s::H5S_ALL;
use libhdf5_sys::h5t;
use libhdf5_sys::h5t::H5T_class_t;
use libhdf5_sys::h5t::H5T_order_t;
use libhdf5_sys::h5t::H5T_pad_t;

/// Writes a filtered dataset named `values` and returns the reference library's decoded values.
///
/// Creates a `[rows, 3]` dataset with `[128, 2]` chunks, shuffle, deflate, and Fletcher32.
/// Writes consecutive integers from zero, leaving the final 128 rows unwritten if `sparse` is
/// `true`. Closes the file before returning.
///
/// # Panics
///
/// Panics if `rows` is less than 128, the element count overflows, an element index exceeds
/// [`i32::MAX`], or creating, writing, reading, checking, or closing the fixture fails.
///
/// # Examples
///
/// ```
/// use test_util::temp;
/// use test_util_hdf5::numeric;
///
/// let path = temp::temp_path("chunks.h5");
/// let values = numeric::write_chunked_sweep(&path, 261, true);
/// assert_eq!(&values[..6], &[0, 1, 2, 3, 4, 5]);
/// assert_eq!(&values[133 * 3..], vec![0; 128 * 3]);
/// ```
pub fn write_chunked_sweep(path: &Path, rows: usize, sparse: bool) -> Vec<i32> {
    let values: Vec<i32> = (0..rows * 3)
        .map(|value| i32::try_from(value).unwrap())
        .collect();
    let file = crate::file::libhdf5_create_v18(path);
    let dataset = file
        .new_dataset::<i32>()
        .shape((rows, 3))
        .chunk((128, 2))
        .shuffle()
        .deflate(4)
        .fletcher32()
        .create("values")
        .unwrap();
    if sparse {
        let written = rows - 128;
        let view = ndarray::ArrayView2::from_shape((written, 3), &values[..written * 3]).unwrap();
        dataset.write_slice(view, (0..written, ..)).unwrap();
    } else {
        dataset.write_raw(&values).unwrap();
    }
    assert_eq!(dataset.shape(), [rows, 3]);
    assert_eq!(dataset.chunk(), Some(vec![128, 2]));
    let expected = dataset.read_raw::<i32>().unwrap();
    assert_eq!(&expected[..(rows - 128) * 3], &values[..(rows - 128) * 3]);
    if sparse {
        assert_eq!(&expected[(rows - 128) * 3..], vec![0; 128 * 3]);
    } else {
        assert_eq!(expected, values);
    }
    drop(dataset);
    file.close().unwrap();
    expected
}

/// Writes `count` elements to a dataset named `values`, using the stored datatype in memory.
///
/// # Panics
///
/// Panics if the byte count differs from the datatype size times `count`, the datatype is not
/// numeric, or the library cannot create the file or write the dataset.
pub fn write_stored(path: &Path, datatype: &Datatype, bytes: &[u8], count: usize) {
    assert_eq!(bytes.len(), datatype.size() * count);
    let file = libhdf5::File::create(path).unwrap();
    let dataset = file
        .new_dataset_builder()
        .empty_as(datatype)
        .shape(count)
        .create("values")
        .unwrap();
    let status = libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, and `datatype` owns a live datatype.
        let class = unsafe { h5t::H5Tget_class(datatype.id()) };
        assert!(
            matches!(
                class,
                H5T_class_t::H5T_INTEGER | H5T_class_t::H5T_FLOAT | H5T_class_t::H5T_ENUM
            ),
            "fixture datatype must be fixed-point, floating-point, or enumeration"
        );
        // SAFETY: `bytes` holds the `count` elements of the extent, whose type has no pointers.
        unsafe {
            h5d::H5Dwrite(
                dataset.id(),
                datatype.id(),
                H5S_ALL,
                H5S_ALL,
                H5P_DEFAULT,
                bytes.as_ptr().cast(),
            )
        }
    });
    assert_eq!(status, 0);
}

/// The byte order of a numeric fixture's stored datatype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteOrder {
    /// The most significant byte is stored first.
    BigEndian,
    /// The least significant byte is stored first.
    LittleEndian,
}

impl ByteOrder {
    /// Returns a signed 32-bit integer datatype with this byte order.
    ///
    /// # Panics
    ///
    /// Panics if the reference library cannot create the datatype or set its byte order.
    pub fn i32_datatype(self) -> Datatype {
        self.datatype::<i32>()
    }

    /// Returns an unsigned 32-bit integer datatype with this byte order.
    ///
    /// # Panics
    ///
    /// Panics if the reference library cannot create the datatype or set its byte order.
    pub fn u32_datatype(self) -> Datatype {
        self.datatype::<u32>()
    }

    /// Returns an unsigned 8-bit integer datatype with this byte order.
    ///
    /// # Panics
    ///
    /// Panics if the reference library cannot create the datatype or set its byte order.
    pub fn u8_datatype(self) -> Datatype {
        self.datatype::<u8>()
    }

    pub fn f64_datatype(self) -> Datatype {
        self.datatype::<f64>()
    }

    fn datatype<T: H5Type>(self) -> Datatype {
        let datatype = Datatype::from_type::<T>().unwrap();
        let order = match self {
            Self::BigEndian => H5T_order_t::H5T_ORDER_BE,
            Self::LittleEndian => H5T_order_t::H5T_ORDER_LE,
        };
        let status = libhdf5::sync::sync(|| {
            // SAFETY: The library lock serializes access, and `datatype` owns a live
            // transient datatype throughout the call.
            unsafe { h5t::H5Tset_order(datatype.id(), order) }
        });
        assert_eq!(status, 0);
        datatype
    }

    #[cfg(feature = "__libhdf5-1.10")]
    pub(crate) fn native_order(self) -> NativeByteOrder {
        match self {
            Self::BigEndian => NativeByteOrder::BigEndian,
            Self::LittleEndian => NativeByteOrder::LittleEndian,
        }
    }

    #[cfg(feature = "__libhdf5-1.10")]
    pub(crate) fn pure_order(self) -> DatatypeByteOrder {
        match self {
            Self::BigEndian => DatatypeByteOrder::BigEndian,
            Self::LittleEndian => DatatypeByteOrder::LittleEndian,
        }
    }
}

/// Returns big-endian byte order if `big_endian` is set, and little-endian byte order otherwise.
pub fn byte_order(big_endian: bool) -> H5T_order_t {
    if big_endian {
        H5T_order_t::H5T_ORDER_BE
    } else {
        H5T_order_t::H5T_ORDER_LE
    }
}

/// The numeric datatype classes used for padding fixtures.
#[derive(Clone, Copy, Debug)]
pub enum NumericClass {
    /// A 16-bit bitfield.
    BitField,
    /// An unsigned 16-bit integer.
    FixedPoint,
    /// An IEEE 754 binary32 value.
    FloatingPoint,
}

impl NumericClass {
    /// Creates a transient datatype for this fixture class through the reference library.
    ///
    /// # Panics
    ///
    /// Panics if the reference library cannot create the datatype.
    pub fn datatype(self) -> Datatype {
        match self {
            Self::FixedPoint => Datatype::from_type::<u16>().unwrap(),
            Self::FloatingPoint => Datatype::from_type::<f32>().unwrap(),
            Self::BitField => libhdf5::sync::sync(|| {
                // SAFETY: The lock serializes access to the predefined bit-field datatype.
                let id = unsafe { h5t::H5Tcopy(*globals::H5T_STD_B16LE) };
                assert!(id >= 0);
                // SAFETY: The returned handle owns the copied datatype ID.
                unsafe { libhdf5::from_id::<Datatype>(id) }.unwrap()
            }),
        }
    }
}

/// Returns the reference library's padding code for the selected bit value.
pub fn bit_padding(one: bool) -> H5T_pad_t {
    if one {
        H5T_pad_t::H5T_PAD_ONE
    } else {
        H5T_pad_t::H5T_PAD_ZERO
    }
}

/// Creates a compound datatype with the supplied padding on each numeric member.
///
/// The entries of `padding` select low, high, and internal padding, in that order, with `true`
/// representing one. Internal padding applies to floating-point members.
///
/// # Examples
///
/// ```
/// use libhdf5::Datatype;
/// use libhdf5::types::CompoundField;
/// use libhdf5::types::CompoundType;
/// use libhdf5::types::TypeDescriptor;
/// use test_util_hdf5::numeric;
///
/// let datatype = Datatype::from_descriptor(&TypeDescriptor::Compound(CompoundType {
///     fields: vec![
///         CompoundField::typed::<u16>("count", 0, 0),
///         CompoundField::typed::<f32>("value", 4, 1),
///     ],
///     size: 8,
/// }))?;
/// let padded = numeric::padded_compound(&datatype, [true, false, true]);
/// assert_eq!(padded.size(), 8);
/// # Ok::<(), libhdf5::Error>(())
/// ```
///
/// # Panics
///
/// Panics if `datatype` is not a compound with numeric members, a member name contains a null
/// byte, or the reference library cannot describe or create a datatype or set its padding.
pub fn padded_compound(datatype: &Datatype, padding: [bool; 3]) -> Datatype {
    let TypeDescriptor::Compound(compound) = datatype.to_descriptor().unwrap() else {
        panic!("expected compound datatype");
    };
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access and the descriptor supplies the compound size.
        let id = unsafe { h5t::H5Tcreate(H5T_class_t::H5T_COMPOUND, compound.size) };
        assert!(id >= 0);
        // SAFETY: The returned handle owns the newly created datatype ID.
        let datatype = unsafe { libhdf5::from_id::<Datatype>(id) }.unwrap();
        for field in compound.fields {
            let member = Datatype::from_descriptor(&field.ty).unwrap();
            let name = CString::new(field.name).unwrap();
            assert_eq!(
                // SAFETY: The lock serializes access, and `member` owns a live datatype.
                unsafe {
                    h5t::H5Tset_pad(
                        member.id(),
                        bit_padding(padding[0]),
                        bit_padding(padding[1]),
                    )
                },
                0
            );
            // SAFETY: The lock serializes access, and `member` owns a live datatype.
            if unsafe { h5t::H5Tget_class(member.id()) } == H5T_class_t::H5T_FLOAT {
                assert_eq!(
                    // SAFETY: The lock serializes access, and `member` owns a live datatype.
                    unsafe { h5t::H5Tset_inpad(member.id(), bit_padding(padding[2])) },
                    0
                );
            }
            assert_eq!(
                // SAFETY: Both datatypes are live, and the name is null-terminated.
                unsafe { h5t::H5Tinsert(datatype.id(), name.as_ptr(), field.offset, member.id()) },
                0
            );
        }
        datatype
    })
}

/// Creates a variable-length string datatype with `base` as its parent.
///
/// # Panics
///
/// Panics if the reference library cannot create, encode, or decode the datatype.
///
/// # Examples
///
/// ```
/// use libhdf5::Datatype;
/// use test_util_hdf5::numeric;
///
/// let base = Datatype::from_type::<f32>()?;
/// let string = numeric::variable_length_string(&base);
/// assert_eq!(string.size(), core::mem::size_of::<usize>());
/// # Ok::<(), libhdf5::Error>(())
/// ```
pub fn variable_length_string(base: &Datatype) -> Datatype {
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access and `base` owns a live datatype.
        let id = unsafe { h5t::H5Tvlen_create(base.id()) };
        assert!(id >= 0);
        // SAFETY: The returned handle owns the newly created datatype ID.
        let sequence = unsafe { libhdf5::from_id::<Datatype>(id) }.unwrap();
        let mut size = 0;
        assert_eq!(
            // SAFETY: The lock and live handle cover the call. A null buffer requests its encoded size.
            unsafe { h5t::H5Tencode(sequence.id(), core::ptr::null_mut(), &mut size) },
            0
        );
        let mut encoded = vec![0; size];
        assert_eq!(
            // SAFETY: `encoded` has `size` writable bytes. The datatype remains live.
            unsafe { h5t::H5Tencode(sequence.id(), encoded.as_mut_ptr().cast(), &mut size) },
            0
        );
        encoded[ENCODED_DATATYPE_FLAGS_OFFSET] |= VARIABLE_LENGTH_STRING_BIT;
        // SAFETY: The buffer is a complete C-encoded VL datatype. Only its defined subtype bit differs.
        let id = unsafe { h5t::H5Tdecode1(encoded.as_ptr().cast()) };
        assert!(id >= 0);
        // SAFETY: The returned handle owns the newly decoded datatype ID.
        unsafe { libhdf5::from_id::<Datatype>(id) }.unwrap()
    })
}

/// Writes null-terminated strings using the dataset's variable-length datatype.
///
/// # Panics
///
/// Panics if the dataset is not a variable-length string dataset, its element count differs
/// from `values.len()`, or the reference library cannot inspect or write it.
///
/// # Examples
///
/// ```
/// # use std::error::Error;
/// use libhdf5::Datatype;
/// use libhdf5::types::TypeDescriptor;
/// use test_util_hdf5::numeric;
/// # let dir = tempfile::tempdir()?;
/// # let file = libhdf5::File::create(dir.path().join("strings.h5"))?;
///
/// let datatype = Datatype::from_descriptor(&TypeDescriptor::VarLenAscii)?;
/// let dataset = file.new_dataset_builder().empty_as(&datatype).shape(1).create("strings")?;
/// numeric::write_variable_length_strings(&dataset, &[c"alpha"]);
/// # Ok::<(), Box<dyn Error>>(())
/// ```
pub fn write_variable_length_strings(dataset: &libhdf5::Dataset, values: &[&CStr]) {
    let datatype = dataset.dtype().unwrap();
    let space = dataset.space().unwrap();
    let pointers: Vec<_> = values.iter().map(|value| value.as_ptr()).collect();
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, and `datatype` owns a live datatype.
        assert_eq!(unsafe { h5t::H5Tis_variable_str(datatype.id()) }, 1);
        assert_eq!(
            // SAFETY: The lock serializes access, and `datatype` owns a live datatype.
            unsafe { h5t::H5Tget_size(datatype.id()) },
            size_of::<*const core::ffi::c_char>()
        );
        // SAFETY: The lock serializes access, and `space` owns a live dataspace.
        let count = unsafe { h5s::H5Sget_simple_extent_npoints(space.id()) };
        assert_eq!(usize::try_from(count).unwrap(), values.len());
        assert_eq!(
            // SAFETY: The checked VL-string datatype has a pointer-sized memory representation.
            // `pointers` contains one live NUL-terminated string per selected dataset element.
            unsafe {
                h5d::H5Dwrite(
                    dataset.id(),
                    datatype.id(),
                    H5S_ALL,
                    H5S_ALL,
                    H5P_DEFAULT,
                    pointers.as_ptr().cast(),
                )
            },
            0
        );
    });
}

// H5T_encode in H5T.c, libhdf5 1.14.6, prefixes a datatype message with two bytes.
// The first class-specific byte follows the class/version byte in section
// `subsubsec_fmt4_dataobject_hdr_msg_dtmessage`, version 4.0.
const ENCODED_DATATYPE_FLAGS_OFFSET: usize = 3;

// Section `subsubsec_fmt4_dataobject_hdr_msg_dtmessage`, version 4.0, assigns VL subtype 1 to
// strings in datatype messages 1 through 5.
const VARIABLE_LENGTH_STRING_BIT: u8 = 0x01;
