#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod allocation;
#[cfg(feature = "fs")]
mod attributes;
mod committed_datatypes;
mod dense_attributes;
mod libver_bounds;
mod links;
mod object_headers;
#[cfg(feature = "fs")]
mod paged_arrays;
mod paged_heaps;
#[cfg(feature = "fs")]
mod sector_placement;
mod source;
mod support;
#[cfg(feature = "fs")]
mod variable_length;
