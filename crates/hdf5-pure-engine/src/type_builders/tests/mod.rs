mod append_encoding;
mod contents;
mod fixed_strings;
mod link_order;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
mod object_references;
mod primitive_encoding;
mod variable_length;
