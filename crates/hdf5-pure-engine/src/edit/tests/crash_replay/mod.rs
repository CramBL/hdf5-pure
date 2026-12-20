//! Replays file-write prefixes, checks allocation ordering, and simulates power loss.
//!
//! Prefix sweeps reconstruct each file from its starting bytes and recorded writes and resizes.
//! Each prefix must remain readable with an allowed data prefix, and replaying the complete log
//! must reproduce the completed workload. The sweeps cover EA appends, deferred initialization,
//! filtered tail replacement, and staged commits.
//!
//! The ordering tests also inspect synchronization outcomes at the storage boundary. For completed
//! full-chunk workloads, the tests locate content, ownership publication, and reference writes by
//! parsing chunk and index ranges, layout pointers, managers, and EOF generations. The tests use
//! the same discovery for altered traces whose files remain readable. Those ordering tests check
//! requested barriers and reported completion without modeling physical power loss, torn metadata
//! writes, or SWMR visibility.
//!
//! The power-loss tests replay [`test_util::power_loss::PowerLossTrace`] states with write
//! reordering within synchronization epochs and 512-byte torn writes, without modeling SWMR
//! visibility.

mod append;
mod commit;
mod deferred_initialization;
mod inplace_append;
mod ordering;
mod ordering_facts;
mod power_loss;
mod publication;
mod publication_cost;
mod support;
