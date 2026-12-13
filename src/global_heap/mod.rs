//! Global heap collection walking and object payload resolution.

pub(crate) use hdf5_pure_metadata::__private::global_heap::visit_descriptor_payloads;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
