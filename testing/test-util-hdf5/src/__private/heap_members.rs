//! Native fixtures with variable-length values and caller-held region tokens.

use std::path::Path;

use libhdf5::Dataspace;
use libhdf5::types::VarLenArray;
use libhdf5_sys::h5r;

use crate::global_heap::attributes;
use crate::native::file;
use crate::native::numeric::ByteOrder;

/// The opaque dataset-region token returned by the fixture's native reference creation.
#[derive(Clone, Copy, Debug)]
pub struct RegionToken(h5r::hdset_reg_ref_t);

impl RegionToken {
    /// Creates a token for `selection` in the fixture's `data` dataset.
    ///
    /// # Panics
    ///
    /// Panics if `H5Rcreate` fails.
    fn create(native: &libhdf5::File, selection: &Dataspace) -> Self {
        let mut token = h5r::hdset_reg_ref_t::default();
        let result = libhdf5::sync::sync(|| {
            // SAFETY: The lock serializes native access. The file and selection remain open,
            // the path is terminated, and token is a writable complete legacy reference buffer.
            unsafe {
                h5r::H5Rcreate(
                    token.as_mut_ptr().cast(),
                    native.id(),
                    c"data".as_ptr(),
                    REGION_REFERENCE_TYPE,
                    selection.id(),
                )
            }
        });
        assert!(result >= 0, "H5Rcreate failed");
        Self(token)
    }

    /// Checks that the token resolves to shape `[4]` and a two-element selection.
    ///
    /// # Panics
    ///
    /// Panics if the native call fails, the dataspace cannot be opened, or its shape or selection
    /// size differs.
    pub fn assert_region(&self, native: &libhdf5::File) {
        let region = libhdf5::sync::sync(|| {
            // SAFETY: The lock serializes native access, the file is open, and the token has
            // the complete legacy dataset-region reference representation returned by H5Rcreate.
            let id = unsafe {
                h5r::H5Rget_region(native.id(), REGION_REFERENCE_TYPE, self.0.as_ptr().cast())
            };
            assert!(id >= 0, "H5Rget_region failed");
            // SAFETY: H5Rget_region returns a newly owned dataspace identifier on success.
            unsafe { libhdf5::from_id::<Dataspace>(id) }.unwrap()
        });
        assert_eq!(region.shape(), [4]);
        assert_eq!(region.selection_size(), 2);
    }
}

/// Native region tokens for a lifetime control.
#[derive(Clone, Copy, Debug)]
pub struct MemberLifetime {
    original: RegionToken,
    retained: RegionToken,
}

impl MemberLifetime {
    /// Creates a native file and two region tokens for its numeric dataset.
    ///
    /// Writes `data` with values `[7, 11, 13, 17]`, `guard` with value `"retained"`, and
    /// `sequence` with one empty byte-sequence element. Both tokens select elements `1..3` of
    /// `data`. Closes all native handles before returning.
    ///
    /// # Panics
    ///
    /// Panics if a native operation fails.
    pub fn write(path: &Path) -> Self {
        let native = file::libhdf5_create_v110(path);
        let data = native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([4])
            .create("data")
            .unwrap();
        data.write(&[7_i32, 11, 13, 17]).unwrap();
        let selection = data.space().unwrap().select(1..3).unwrap();
        let original = RegionToken::create(&native, &selection);
        let retained = RegionToken::create(&native, &selection);
        drop(selection);
        drop(data);
        attributes::write_ascii(&native, "guard", "retained");
        let sequence = native
            .new_dataset::<VarLenArray<u8>>()
            .shape([1])
            .create("sequence")
            .unwrap();
        sequence
            .write(&[VarLenArray::<u8>::from_slice(&[])])
            .unwrap();
        drop(sequence);
        native.flush().unwrap();
        native.close().unwrap();
        Self { original, retained }
    }

    /// Borrows the token for the first region reference.
    pub fn original(&self) -> &RegionToken {
        &self.original
    }

    /// Borrows the token for the second region reference.
    pub fn retained(&self) -> &RegionToken {
        &self.retained
    }
}

#[cfg(not(feature = "__libhdf5-1.12"))]
const REGION_REFERENCE_TYPE: h5r::H5R_type_t = h5r::H5R_DATASET_REGION;
#[cfg(feature = "__libhdf5-1.12")]
const REGION_REFERENCE_TYPE: h5r::H5R_type_t = h5r::H5R_DATASET_REGION1;
