//! Shared message references, the bodies a message record with the shared flag holds, for
//! independent byte fixtures.
//!
//! The reference is defined in "Data Object Header Shared Message Encoding" of the [format
//! specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg

use crate::bytes;
use crate::sohm::HEAP_ID_LEN;
use crate::widths::Widths;

/// A shared message reference whose fields the test selects.
#[derive(Clone, Copy, Debug)]
pub enum Reference {
    /// A version 1 reference, whose object header address follows six reserved bytes and a local
    /// heap address.
    SymbolTableEntry {
        type_byte: u8,
        local_heap_address: u64,
        address: u64,
    },
    /// A reference that holds an object header address after its version and type bytes.
    ObjectHeader {
        version: u8,
        ref_type: u8,
        address: u64,
    },
    /// A reference that holds an ID in the shared-message heap after its version and type bytes.
    Heap {
        version: u8,
        ref_type: u8,
        heap_id: [u8; HEAP_ID_LEN],
    },
}

impl Reference {
    /// Encodes the reference, with an object header address at the offset width of `widths` and a
    /// local heap address at the length width.
    ///
    /// # Panics
    ///
    /// Panics if a width the reference is encoded at is outside 1 through 8, or an address does
    /// not fit its width.
    pub fn build(self, widths: Widths) -> Vec<u8> {
        match self {
            Self::SymbolTableEntry {
                type_byte,
                local_heap_address,
                address,
            } => {
                let mut reference = vec![SYMBOL_TABLE_ENTRY_VERSION, type_byte];
                reference.extend_from_slice(&[0; VERSION_1_RESERVED_LEN]);
                bytes::push_uint(&mut reference, local_heap_address, widths.length);
                bytes::push_uint(&mut reference, address, widths.offset);
                reference
            }
            Self::ObjectHeader {
                version,
                ref_type,
                address,
            } => {
                let mut reference = vec![version, ref_type];
                bytes::push_uint(&mut reference, address, widths.offset);
                reference
            }
            Self::Heap {
                version,
                ref_type,
                heap_id,
            } => [[version, ref_type].as_slice(), &heap_id].concat(),
        }
    }
}

/// The type byte of a reference to the shared-message heap. libhdf5 calls it
/// `H5O_SHARE_TYPE_SOHM`.
pub const HEAP: u8 = 1;
/// The type byte of a reference to another object header. libhdf5 calls it
/// `H5O_SHARE_TYPE_COMMITTED`.
pub const COMMITTED: u8 = 2;

const SYMBOL_TABLE_ENTRY_VERSION: u8 = 1;
// libhdf5 skips six reserved bytes and a local heap address of the file's length width before the
// address of a version 1 reference (`H5O__shared_decode` in `H5Oshared.c`, HDF5 2.2.0).
const VERSION_1_RESERVED_LEN: usize = 6;
