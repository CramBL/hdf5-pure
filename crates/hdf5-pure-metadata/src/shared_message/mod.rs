//! Resolves shared object header message references against object headers and shared-message heaps.

mod resolve;

pub use self::resolve::ResolvedBody;
pub use self::resolve::SourceResolver;
pub(crate) use self::resolve::StoredResolver;

#[cfg(test)]
mod tests;
