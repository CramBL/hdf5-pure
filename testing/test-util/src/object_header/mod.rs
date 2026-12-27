//! Object-header bytes, in both the versions the format defines.

mod message;
pub mod v1;
pub mod v2;

pub use self::message::{Message, MessageFlags, MessageType};
