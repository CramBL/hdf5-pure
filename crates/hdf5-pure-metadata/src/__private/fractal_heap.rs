//! Fractal-heap object resolution and filtered metadata decoding.

pub use crate::fractal_heap::{
    HeapObjectReader, HeapSource, HugeObjectReadLimits, decode_direct_block,
    read_header_and_range_from_source,
};
