//! Tests for in-place editing sessions: creating, overwriting, deleting, replacing, and copying
//! datasets, groups, and attributes.
//!
//! Tests of file contents and editing behavior open sessions with
//! `test_util_hdf5::session::open_rw` (`SyncPolicy::OnClose`). Tests that depend on immediate
//! in-session space reclamation or reuse open sessions with `File::open_rw` (`SyncPolicy::Always`).

mod attributes;
mod copy;
mod create;
mod delete;
mod overwrite;
mod references;
mod replacement;
mod staged_objects;
mod support;
mod vlen;
