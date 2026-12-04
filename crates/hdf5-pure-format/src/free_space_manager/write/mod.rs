mod encode;
mod manager;
mod placement;
mod serialize;

pub use encode::{
    FreeSpaceManagerEncoding, FreeSpaceManagerHeaderEncoding, FreeSpaceManagerSectionListEncoding,
};
pub use manager::FreeSpaceManager;
pub use serialize::{serialize_free_space_manager, serialize_free_space_manager_with_allocation};
