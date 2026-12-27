//! Exercises small-file reuse across commits and reopen checkpoints, with untracked growth as a
//! control.

mod report;
mod workload;

pub use self::workload::{run_endurance, run_endurance_observed};
