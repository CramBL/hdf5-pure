//! Allocation measurement for a region on the calling thread.
//!
//! The including binary installs the allocator:
//!
//! ```
//! #[global_allocator]
//! static ALLOC: heapscope::Alloc = heapscope::Alloc::system();
//! ```
//!
//! Give each measurement a unique region name within its binary, including parameter cases.
//! Allocations on other threads or outside the measured call are excluded. Keep fixture paths,
//! inputs, and assertions outside the call unless they are part of the measured operation.
//! Return owned results from the call to include their retained allocations in
//! [`Measured::live_bytes`], and check their complete values and state after measurement.
//!
//! Pair an upper bound with a known allocation floor or a separate allocating control. Check
//! the control before asserting zero allocations. [`measure`] panics if the profiler has no
//! exact figures, if it dropped an allocation, or if the region is absent.
//!
//! Scaling bounds run separately from pinned exact baselines. Diagnostic heap profiles support
//! manual inspection, and Criterion benchmarks measure throughput.

use std::sync::OnceLock;

use crate::snapshot::number;

/// Allocation counts and byte totals for one measured region.
#[derive(Clone, Copy, Debug)]
pub struct Measured {
    /// Allocations made, counting a reallocation as one.
    pub blocks: u64,
    /// Bytes ever allocated, freed or not.
    pub bytes: u64,
    /// The most this work held at once, in bytes.
    pub peak_bytes: u64,
    /// Bytes it allocated that were still live when it returned.
    pub live_bytes: u64,
}

impl Measured {
    /// Formats a snapshot of `operation`, its sizes as `(heading, [(value, label)])`, and figures.
    ///
    /// # Panics
    ///
    /// Panics if `operation` allocated nothing.
    #[track_caller]
    pub fn snapshot_report(
        &self,
        operation: &str,
        size_sections: &[(&str, &[(u64, &str)])],
    ) -> String {
        assert!(
            self.blocks > 0 && self.bytes > 0 && self.peak_bytes > 0,
            "{operation:?} allocated nothing: {self}"
        );
        let figure_sections: [(&str, &[(u64, &str)]); 2] = [
            ("allocations", &[(self.blocks, "total")]),
            (
                "bytes",
                &[
                    (self.bytes, "total"),
                    (self.peak_bytes, "peak"),
                    (self.live_bytes, "retained"),
                ],
            ),
        ];
        let mut report = operation.to_owned();
        for (heading, rows) in size_sections.iter().chain(&figure_sections) {
            report.push_str(&format!("\n\n{heading}"));
            for &(value, label) in *rows {
                let value = number::grouped_decimal(value);
                report.push_str(&format!("\n{value:>12}  {label}"));
            }
        }
        report
    }
}

impl core::fmt::Display for Measured {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} allocations, {} bytes allocated, {} bytes at peak, {} still live",
            self.blocks, self.bytes, self.peak_bytes, self.live_bytes
        )
    }
}

/// The process's one profiler, started on first use and kept for the run.
static PROFILER: OnceLock<()> = OnceLock::new();

fn start_profiling() {
    PROFILER.get_or_init(|| {
        let profiler = heapscope::Profiler::builder()
            .no_output()
            .build()
            .unwrap_or_else(|e| {
                panic!(
                    "heapscope could not start: {e}\n\
                     On x86_64 this is usually the missing frame pointers that \
                     `.cargo/config.toml` sets for that target; a build that \
                     overrides RUSTFLAGS drops them."
                )
            });
        // The profiler must outlive every test in this binary, and there is
        // nowhere to put it: dropping it ends the run, and a `static` would need
        // it to be `Sync`. Nothing is lost by forgetting it — the builder above
        // asks for no output, so its drop had nothing left to do.
        #[expect(clippy::mem_forget, reason = "the profiler outlives the test binary")]
        core::mem::forget(profiler);
    });
}

/// Runs `work` inside a named region and returns what that region alone recorded.
///
/// `name` must be unique within the binary: heapscope interns region names, so
/// two measurements sharing one would be added together.
///
/// # Panics
///
/// Panics if the profiler has no exact figures for `name`.
#[track_caller]
pub fn measure<R>(name: &str, work: impl FnOnce() -> R) -> (R, Measured) {
    start_profiling();

    let result = {
        let _region = heapscope::region(name);
        work()
    };

    let breakdown = match heapscope::RegionBreakdown::get() {
        Ok(breakdown) => breakdown,
        Err(e) => panic!("the profiler has no exact figures for {name:?}: {e}"),
    };
    assert_eq!(
        breakdown.dropped_blocks, 0,
        "the live-block table filled up, so every figure for {name:?} is missing \
         however many allocations it turned away"
    );

    // Match all of `name`: `RegionBreakdown::region` compares only its first 64 bytes.
    let stats = breakdown
        .regions
        .iter()
        .find(|r| r.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no region named {name:?} in the profile"));

    let measured = Measured {
        blocks: stats.counts.total_blocks,
        bytes: stats.counts.total_bytes,
        peak_bytes: stats.counts.max_bytes,
        live_bytes: stats.counts.curr_bytes,
    };
    eprintln!("{name}: {measured}");
    (result, measured)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::Measured;

    #[test]
    fn snapshot_report_lists_size_sections_before_allocations_and_bytes() {
        assert_eq!(
            MEASURED.snapshot_report(
                "Append chunks",
                &[
                    ("elements", &[(16_384, "existing"), (512, "per chunk")]),
                    ("chunks", &[(16, "appended")]),
                ],
            ),
            concat!(
                "Append chunks\n",
                "\n",
                "elements\n",
                "      16,384  existing\n",
                "         512  per chunk\n",
                "\n",
                "chunks\n",
                "          16  appended\n",
                "\n",
                "allocations\n",
                "      11,668  total\n",
                "\n",
                "bytes\n",
                "   1,082,754  total\n",
                "   1,082,720  peak\n",
                "           0  retained",
            )
        );
    }

    #[rstest]
    #[case::blocks(Measured { blocks: 0, ..MEASURED })]
    #[case::bytes(Measured { bytes: 0, ..MEASURED })]
    #[case::peak_bytes(Measured { peak_bytes: 0, ..MEASURED })]
    #[should_panic(expected = "\"Open a file\" allocated nothing")]
    fn snapshot_report_rejects_zero_blocks_bytes_or_peak_bytes(#[case] measured: Measured) {
        measured.snapshot_report("Open a file", &[]);
    }

    const MEASURED: Measured = Measured {
        blocks: 11_668,
        bytes: 1_082_754,
        peak_bytes: 1_082_720,
        live_bytes: 0,
    };
}
