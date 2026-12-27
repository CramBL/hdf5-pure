//! Object-header addresses and header information read through libhdf5.

use alloc::ffi::CString;
use std::os::raw::c_uint;

use libhdf5_sys::h5o::H5O_INFO_BASIC;
use libhdf5_sys::h5o::H5O_hdr_info_t;
use libhdf5_sys::h5o::H5O_info1_t;
use libhdf5_sys::h5p::H5P_DEFAULT;

/// Returns the address of the object header of the object at `name`.
///
/// # Panics
///
/// Panics if `name` contains a NUL byte or `H5Oget_info_by_name2` fails.
pub fn header_address(file: &libhdf5::File, name: &str) -> u64 {
    info(file, name, H5O_INFO_BASIC).addr
}

/// Returns the header information libhdf5 reports for the object header of the object at
/// `name`, such as the number of chunks, the space they occupy, and the message types present.
///
/// # Panics
///
/// Panics if `name` contains a NUL byte or `H5Oget_info_by_name2` fails.
pub fn header_info(file: &libhdf5::File, name: &str) -> H5O_hdr_info_t {
    info(file, name, H5O_INFO_HDR).hdr
}

fn info(file: &libhdf5::File, name: &str, fields: c_uint) -> H5O_info1_t {
    let name = CString::new(name).unwrap();
    let mut info = H5O_info1_t::default();
    let status = libhdf5::sync::sync(|| {
        // SAFETY: The library lock serializes access, `file` keeps the file open, `name` is a
        // NUL-terminated string that outlives the call, and `info` is a writable `H5O_info1_t`.
        unsafe {
            libhdf5_sys::h5o::H5Oget_info_by_name2(
                file.id(),
                name.as_ptr(),
                &raw mut info,
                fields,
                H5P_DEFAULT,
            )
        }
    });
    assert!(status >= 0, "H5Oget_info_by_name2 failed for {name:?}");
    info
}

// `H5O_INFO_HDR` in `H5Opublic.h` of HDF5 1.10.11, and in the deprecated section of `H5Opublic.h`
// of HDF5 1.12.3 and later, where `H5O__get_info_old` still fills the header fields
// (`H5Odeprec.c`, HDF5 2.2.0). The bindings define it for 1.10 alone.
const H5O_INFO_HDR: c_uint = 0x0008;
