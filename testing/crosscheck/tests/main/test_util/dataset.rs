#![cfg(feature = "__libhdf5-1.10")]

use alloc::ffi::CString;

use libhdf5::plist::DatasetCreate;
use libhdf5::plist::dataset_create::DatasetCreateBuilder;
use libhdf5::{Dataset, Dataspace, Datatype, Extents, Group, H5Type};
use libhdf5_sys::h5d;
use libhdf5_sys::h5p::H5P_DEFAULT;

/// Creates a dataset through `H5Dcreate2` without writing initial data.
pub(crate) fn create_empty<T: H5Type>(
    parent: &Group,
    dataset_name: &str,
    extents: impl Into<Extents>,
    configure: impl FnOnce(&mut DatasetCreateBuilder),
) -> Dataset {
    let c_name = CString::new(dataset_name).unwrap();
    let datatype = Datatype::from_descriptor(&T::type_descriptor().to_c_repr()).unwrap();
    let dataspace = Dataspace::try_new(extents).unwrap();
    let mut properties = DatasetCreate::build();
    configure(&mut properties);
    let dcpl = properties.finish().unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The library lock serializes access, and the parent, datatype, dataspace, and
        // property list remain live.
        let id = unsafe {
            h5d::H5Dcreate2(
                parent.id(),
                c_name.as_ptr(),
                datatype.id(),
                dataspace.id(),
                H5P_DEFAULT,
                dcpl.id(),
                H5P_DEFAULT,
            )
        };
        // SAFETY: `id` came from `H5Dcreate2`, and `from_id` rejects negative IDs and takes
        // ownership of a valid dataset handle.
        unsafe { libhdf5::from_id::<Dataset>(id) }.unwrap()
    })
}
