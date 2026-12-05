use hdf5_pure_core::BaseAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;

/// The access mode, field widths, and base address shared by all chunks in a parse.
#[derive(Clone, Copy)]
pub(in crate::object_header) struct ParseContext {
    pub(in crate::object_header) access_mode: AccessMode,
    pub(in crate::object_header) widths: FormatWidths,
    pub(in crate::object_header) base_address: BaseAddress,
}
