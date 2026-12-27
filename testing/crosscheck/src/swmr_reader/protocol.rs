//! Wire types and output parser for the `swmr-reader` fixture.

use serde::{Deserialize, Serialize};

/// The stdout prefix written before opening the native file.
pub const START: &[u8] = b"HDF5_SWMR_READER\n";

/// The native file-open mode requested by the parent.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Mode {
    /// A normal read-only open.
    Normal,
    /// A SWMR read with a dataset refresh before observation.
    Swmr,
}

/// The open mode, shape, and complete [`i32`] values from one native reader process.
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub mode: Mode,
    pub shape: [usize; 1],
    pub values: Vec<i32>,
}

/// An invalid reader outcome with the child's exit status and captured diagnostics.
#[derive(Debug)]
pub struct Failure {
    pub kind: FailureKind,
    pub(super) output: std::process::Output,
}

/// The reason a child's output cannot be used as a native observation.
#[derive(Debug)]
pub enum FailureKind {
    Exit,
    Handshake,
    Json(serde_json::Error),
    Mode,
    Shape,
}

impl core::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match &self.kind {
            FailureKind::Json(error) => write!(formatter, "invalid reader JSON: {error}")?,
            kind @ (FailureKind::Exit
            | FailureKind::Handshake
            | FailureKind::Mode
            | FailureKind::Shape) => write!(formatter, "{kind:?}")?,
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

/// Parses a native reader's completed output for `mode`.
///
/// The shape must match the value count. The caller checks the expected shape and
/// values after parsing.
///
/// # Errors
///
/// Returns [`Failure`] for an unsuccessful exit, a missing handshake, malformed
/// JSON, a different open mode, or a shape that differs from the value count.
pub fn observe(mode: Mode, output: std::process::Output) -> Result<Observation, Failure> {
    if !output.status.success() {
        return Err(Failure {
            kind: FailureKind::Exit,
            output,
        });
    }
    let Some(body) = output.stdout.strip_prefix(START) else {
        return Err(Failure {
            kind: FailureKind::Handshake,
            output,
        });
    };
    let observation: Observation = match serde_json::from_slice(body) {
        Ok(observation) => observation,
        Err(error) => {
            return Err(Failure {
                kind: FailureKind::Json(error),
                output,
            });
        }
    };
    if observation.mode != mode {
        return Err(Failure {
            kind: FailureKind::Mode,
            output,
        });
    }
    if observation.shape != [observation.values.len()] {
        return Err(Failure {
            kind: FailureKind::Shape,
            output,
        });
    }
    Ok(observation)
}
