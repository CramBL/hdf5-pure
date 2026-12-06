mod read;
#[cfg(test)]
mod tests;

pub use self::read::index_spans;
pub use self::read::read_chunks;
pub use self::read::read_header;
