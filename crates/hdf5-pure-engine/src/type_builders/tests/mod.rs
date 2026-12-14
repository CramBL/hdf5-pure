mod append_encoding;
mod fixed_strings;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
mod object_references;
mod primitive_encoding;
mod variable_length;
