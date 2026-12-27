//! Wire types and response parser for the `dense-attributes` fixture.

use serde::{Deserialize, Serialize};

/// The stdout prefix written before any native operation.
pub const START: &[u8] = b"HDF5_DENSE_NATIVE\n";

/// An attribute operation on the file's root group.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub enum Operation {
    Count,
    Details,
    InsertHuge,
    InsertManaged,
    Lookup(Vec<String>),
}

/// A completed observation or a native library rejection.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub enum Response {
    Count(usize),
    Details(Vec<Attribute>),
    Lookup(Vec<Lookup>),
    Rejected(Rejection),
}

/// An attribute's name and total data size in bytes, with a wrapping sum for `i64` values.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub enum Attribute {
    Integer { name: String, size: usize, sum: i64 },
    Other { name: String, size: usize },
}

impl Attribute {
    fn name(&self) -> &str {
        match self {
            Self::Integer { name, .. } | Self::Other { name, .. } => name,
        }
    }
}

/// The result of a named lookup, with a wrapping sum of the found attribute's `i64` values.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub enum Lookup {
    Found { name: String, sum: i64 },
    Missing(String),
}

/// The failed native operation and its expanded error stack.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rejection {
    pub stage: Stage,
    pub frames: Vec<Frame>,
}

/// A native error-stack frame, with the major and minor error codes formatted as text.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub function: String,
    pub major: String,
    pub minor: String,
    pub description: String,
}

/// The native operation that reported an error.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Stage {
    AttributeOpen,
    AttributeRead,
    AttributeType,
    Close,
    Create,
    Flush,
    Names,
    Open,
    Write,
}

/// The native assertion abort permitted for an observation.
#[derive(Clone, Copy, Debug)]
pub enum AbortPolicy {
    /// Permits an abort with `H5A__attr_release_table` in standard error and no response body.
    AttributeRelease,
    Forbid,
}

/// A parsed native observation or a permitted native assertion abort.
#[derive(Debug)]
pub enum Outcome {
    Aborted,
    Completed(Response),
}

/// A protocol failure with the child's exit status and captured diagnostics.
#[derive(Debug)]
pub struct Failure {
    pub kind: FailureKind,
    output: std::process::Output,
}

/// The reason a child's output cannot be used as a native observation.
#[derive(Debug)]
pub enum FailureKind {
    Exit,
    Handshake,
    Json(serde_json::Error),
    Shape,
}

impl core::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match &self.kind {
            FailureKind::Json(error) => write!(formatter, "invalid fixture JSON: {error}")?,
            kind @ (FailureKind::Exit | FailureKind::Handshake | FailureKind::Shape) => {
                write!(formatter, "{kind:?}")?
            }
        }
        write!(
            formatter,
            "; status: {status}; stdout: {stdout:?}; stderr: {stderr:?}",
            status = self.output.status,
            stdout = String::from_utf8_lossy(&self.output.stdout),
            stderr = String::from_utf8_lossy(&self.output.stderr),
        )
    }
}

/// Parses a completed child process according to its requested operation and abort policy.
///
/// Successful responses must match `operation`. Attribute details have unique names,
/// and lookup results preserve the names and order in [`Operation::Lookup`]. A native
/// rejection has at least one frame, with nonempty major and minor error codes.
/// The caller asserts the expected values or rejection after parsing.
///
/// # Errors
///
/// Returns [`Failure`] for a missing handshake, an unexpected exit, malformed JSON,
/// or an incomplete or mismatched response. An allowed assertion abort requires the
/// handshake, an empty response body, the platform's abort status, and
/// `H5A__attr_release_table` in standard error.
pub fn observe(
    operation: &Operation,
    abort: AbortPolicy,
    output: std::process::Output,
) -> Result<Outcome, Failure> {
    let Some(body) = output.stdout.strip_prefix(START) else {
        return Err(Failure {
            kind: FailureKind::Handshake,
            output,
        });
    };
    if !output.status.success() {
        if matches!(abort, AbortPolicy::AttributeRelease)
            && body.is_empty()
            && is_abort(output.status)
            && output
                .stderr
                .windows(b"H5A__attr_release_table".len())
                .any(|bytes| bytes == b"H5A__attr_release_table")
        {
            return Ok(Outcome::Aborted);
        }
        return Err(Failure {
            kind: FailureKind::Exit,
            output,
        });
    }
    let response = match serde_json::from_slice(body) {
        Ok(response) => response,
        Err(error) => {
            return Err(Failure {
                kind: FailureKind::Json(error),
                output,
            });
        }
    };
    let matches = match (operation, &response) {
        (_, Response::Rejected(rejection)) => {
            !rejection.frames.is_empty()
                && rejection
                    .frames
                    .iter()
                    .all(|frame| !frame.major.is_empty() && !frame.minor.is_empty())
        }
        (Operation::Count, Response::Count(_)) => true,
        (
            Operation::Details | Operation::InsertHuge | Operation::InsertManaged,
            Response::Details(attributes),
        ) => {
            let names: alloc::collections::BTreeSet<_> =
                attributes.iter().map(Attribute::name).collect();
            names.len() == attributes.len()
        }
        (Operation::Lookup(names), Response::Lookup(attributes)) => {
            names.len() == attributes.len()
                && names.iter().zip(attributes).all(|(expected, attribute)| {
                    expected
                        == match attribute {
                            Lookup::Found { name, .. } | Lookup::Missing(name) => name,
                        }
                })
        }
        _ => false,
    };
    if !matches {
        return Err(Failure {
            kind: FailureKind::Shape,
            output,
        });
    }
    Ok(Outcome::Completed(response))
}

fn is_abort(status: std::process::ExitStatus) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        status.signal() == Some(ABORT_SIGNAL)
    }
    #[cfg(windows)]
    {
        status.code() == Some(ABORT_EXIT)
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

#[cfg(unix)]
const ABORT_SIGNAL: i32 = 6;
#[cfg(windows)]
const ABORT_EXIT: i32 = 3;
