//! Free-space reuse and truncation during in-place editing (issue #21).
//!
//! `File::open_rw` records the regions a commit vacates (deleted objects' blocks
//! and superseded group headers) and, within the same session, reuses them for
//! later writes without growing the file, truncating the file when a freed
//! run reaches end-of-file. These tests pin down both the size behavior and that
//! survivors stay byte-exact and the file stays valid.

mod append;
mod chunked;
mod group_churn;
mod overlap_rejection;
mod paged;
mod persisted;
mod release;
mod session;
mod support;
