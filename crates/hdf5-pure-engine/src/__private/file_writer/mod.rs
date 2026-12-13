//! Whole-file writing and object-header assembly interfaces shared with the workspace.

pub mod source;

pub use crate::file_writer::DenseAttrCreationOrder;
pub use crate::file_writer::FileWriter;
pub use crate::file_writer::HeaderOptions;
pub use crate::file_writer::LENGTH_SIZE;
pub use crate::file_writer::OFFSET_SIZE;
pub use crate::file_writer::OFFSET_WIDTH;
pub use crate::file_writer::WIDTHS;
pub use crate::file_writer::build_chunked_dataset_oh;
pub use crate::file_writer::build_committed_datatype_oh;
pub use crate::file_writer::build_dataset_oh;
pub use crate::file_writer::build_group_oh;
pub use crate::file_writer::compact_link_info;
pub use crate::file_writer::finalize_dense_attrs;
pub use crate::file_writer::make_link;
pub use crate::file_writer::needs_dense_attrs;
pub use crate::file_writer::needs_dense_attrs_with_widths;
