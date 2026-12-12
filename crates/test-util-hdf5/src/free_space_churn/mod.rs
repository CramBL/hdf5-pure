//! Exercises free-space reuse with mixed raw data and metadata across editor lifecycles.
//!
//! The workload deletes the oldest groups under allocation pressure and verifies surviving data,
//! deleted paths, bounded growth, and reusable space.

mod epoch;
mod options;
mod report;
mod workload;

pub use self::options::{Base, Lifecycle, Strategy};
pub use self::workload::{ChurnReport, run_churn, run_churn_observed};
