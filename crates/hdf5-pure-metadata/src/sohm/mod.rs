//! Reads shared-message tables, index records, and heap message bodies.

mod read;

pub(crate) use self::read::read_heap_message;
pub(crate) use self::read::read_heap_message_from_source;
pub use self::read::read_index_records_from_source;
pub use self::read::read_table_from_source;

#[cfg(test)]
mod tests;
