use crate::access_mode::AccessMode;
use crate::address::BaseAddress;
use crate::width::FormatWidths;

/// The access mode, field widths, and base address shared by all chunks in a parse.
#[derive(Clone, Copy)]
pub(in crate::object_header_inspection) struct ParseContext {
    pub(in crate::object_header_inspection) access_mode: AccessMode,
    pub(in crate::object_header_inspection) widths: FormatWidths,
    pub(in crate::object_header_inspection) base_address: BaseAddress,
}
