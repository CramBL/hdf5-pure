#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod allocation;
mod attributes;
mod committed_datatypes;
mod dense_attributes;
mod libver_bounds;
mod links;
mod object_headers;
#[cfg(feature = "std")]
mod paged_arrays;
mod paged_heaps;
#[cfg(feature = "std")]
mod source;
mod support;
mod variable_length;
