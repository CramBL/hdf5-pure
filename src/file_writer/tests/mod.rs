#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod allocation;
#[cfg(feature = "std")]
mod attributes;
#[cfg(feature = "std")]
mod links;
#[cfg(feature = "std")]
mod paged_arrays;
#[cfg(feature = "std")]
mod source;
#[cfg(feature = "std")]
mod support;
#[cfg(feature = "std")]
mod variable_length;
