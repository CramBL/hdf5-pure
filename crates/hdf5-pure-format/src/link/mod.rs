//! Version 1 Link messages, group link storage, and dense link indexes.

pub(crate) mod creation_order;
pub(crate) mod dense;
mod error;
pub(crate) mod info;
mod name;
mod projection;
mod source;
pub(crate) mod storage;
mod view;
mod wire;
pub(crate) mod write;

pub use error::LinkWireError;
pub use hdf5_pure_core::UserLinkKind;
pub use name::{LinkName, LinkTargetV1, UserLinkValue};
pub use projection::{
    LinkMessage, LinkProjectionError, LinkTarget, SymbolicLinkTarget, link_is_named,
};
pub(crate) use source::StoredLink;
pub use view::{LinkMessageView, LinkTargetView};
pub use wire::LinkMessageV1;
pub use write::LinkOutputTooSmall;
