//! Requests and observations shared by the `dense-attributes` fixture and its parent.
//!
//! The fixture accepts a file path and a JSON-encoded [`Operation`] as arguments. It writes and
//! flushes [`START`] before native operations, then writes one JSON-encoded [`Response`] on
//! completion. When libhdf5 returns an error, the fixture writes [`Response::Rejected`] with the
//! failed [`Stage`] and expanded error stack in [`Rejection`]. On an infrastructure failure, the
//! fixture exits with a nonzero status.

mod protocol;

pub use self::protocol::{
    AbortPolicy, Attribute, Failure, FailureKind, Frame, Lookup, Operation, Outcome, Rejection,
    Response, START, Stage, observe,
};

#[cfg(test)]
#[cfg(any(unix, windows))]
mod tests;
