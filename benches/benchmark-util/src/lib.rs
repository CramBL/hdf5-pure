//! Support for the benchmark targets.
//!
//! A benchmark target declares its entry point with [`benchmark_entry_point!`], which installs
//! `mimalloc` as the global allocator and checks its configuration before Criterion runs. Each
//! workload axis is an enum implementing [`WorkloadAxis`], and [`benchmark_case_name!`] builds a
//! case's identifier from its operation and its choice on every axis.

#[doc(hidden)]
pub use criterion;
#[doc(hidden)]
pub use mimalloc;
use test_util_hdf5::dataset::Pipeline;
use test_util_hdf5::file_builder::MultiObjectTree;
use test_util_hdf5::file_space::FileSpaceConfiguration;

/// One dimension along which a benchmark's cases vary, such as the filter pipeline.
pub trait WorkloadAxis: Copy + 'static {
    /// Every choice on this axis, in the order the cases run.
    const VARIANTS: &'static [Self];

    /// Returns the label this choice contributes to a case name.
    fn case_label(self) -> &'static str;
}

impl WorkloadAxis for Pipeline {
    const VARIANTS: &'static [Self] = &Self::ALL;

    fn case_label(self) -> &'static str {
        match self {
            Self::Unfiltered => "unfiltered",
            Self::ShuffleDeflate => "shuffle_deflate",
        }
    }
}

impl WorkloadAxis for FileSpaceConfiguration {
    const VARIANTS: &'static [Self] = &Self::ALL;

    fn case_label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FsmAggrPersistent => "fsm_aggr_persistent",
            Self::PagePersistent => "page_persistent",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectScale {
    Objects512,
    Objects64,
}

impl ObjectScale {
    pub const fn group_count(self) -> usize {
        match self {
            Self::Objects64 => Self::OBJECTS_64_GROUP_COUNT,
            Self::Objects512 => Self::OBJECTS_512_GROUP_COUNT,
        }
    }

    pub const fn datasets_per_group(self) -> usize {
        Self::DATASETS_PER_GROUP
    }

    pub const fn dataset_count(self) -> usize {
        self.group_count() * self.datasets_per_group()
    }

    pub const fn object_count(self) -> usize {
        self.group_count() + self.dataset_count()
    }

    pub const fn multi_object_tree(self, dataset_values: &[f64]) -> MultiObjectTree<'_> {
        MultiObjectTree::new(
            self.group_count(),
            self.datasets_per_group(),
            dataset_values,
        )
    }

    const OBJECTS_64_GROUP_COUNT: usize = 8;
    const OBJECTS_512_GROUP_COUNT: usize = 64;
    const DATASETS_PER_GROUP: usize = 7;
}

impl WorkloadAxis for ObjectScale {
    const VARIANTS: &'static [Self] = &[Self::Objects64, Self::Objects512];

    fn case_label(self) -> &'static str {
        match self {
            Self::Objects64 => "64_objects",
            Self::Objects512 => "512_objects",
        }
    }
}

/// Asserts that cargo set the allocator options from `.cargo/config.toml`.
///
/// Benchmarks run on `mimalloc` with purging disabled, so that a measured iteration reuses the
/// memory of the ones before it. A binary started outside cargo would silently measure otherwise.
///
/// # Panics
///
/// Panics if `MIMALLOC_PURGE_DELAY` is not `-1`.
pub fn assert_mimalloc_purging_disabled() {
    assert_eq!(
        std::env::var("MIMALLOC_PURGE_DELAY").as_deref(),
        Ok("-1"),
        "run through cargo so that .cargo/config.toml sets the allocator options",
    );
}

/// Declares a benchmark target's `main` and global allocator.
///
/// Installs `mimalloc`, checks that its purging is disabled, then runs each listed function with
/// a Criterion instance configured from the command line.
#[macro_export]
macro_rules! benchmark_entry_point {
    ($($benchmark_function:path),+ $(,)?) => {
        #[global_allocator]
        static BENCHMARK_ALLOCATOR: $crate::mimalloc::MiMalloc = $crate::mimalloc::MiMalloc;

        fn main() {
            $crate::assert_mimalloc_purging_disabled();
            let mut criterion = $crate::criterion::Criterion::default().configure_from_args();
            $($benchmark_function(&mut criterion);)+
            criterion.final_summary();
        }
    };
}

/// Returns a case name from its operation and the case label of each workload axis, joined
/// with `/`.
///
/// `benchmark_case_name!("write", Pipeline::Unfiltered, values)` yields `write/unfiltered/…`. The name
/// serves both as the Criterion identifier and in assertion messages.
#[macro_export]
macro_rules! benchmark_case_name {
    ($operation:expr, $($axis:expr),+ $(,)?) => {
        [$operation, $($crate::WorkloadAxis::case_label($axis)),+].join("/")
    };
}
