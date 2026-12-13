#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod allocation;
mod partial_edge;
mod pipeline;
mod roundtrip;
mod splitting;
mod support;
