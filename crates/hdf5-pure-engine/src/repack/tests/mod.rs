#[cfg(feature = "std")]
mod array_descriptors;
// Private attribute messages expose encoding details omitted by decoded values.
#[cfg(feature = "std")]
mod attribute_fidelity;
#[cfg(feature = "std")]
mod content_ceiling;
#[cfg(feature = "std")]
mod filter_pipelines;
mod portable;
#[cfg(feature = "fs")]
mod source_edits;
#[cfg(feature = "std")]
mod time_datatype;
#[cfg(feature = "std")]
mod traversal;
