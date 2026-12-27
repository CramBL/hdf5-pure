#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#![cfg(test)]

use rstest::rstest;
use test_util::allocation;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

#[test]
fn zero_allocation_work_returns_its_output() {
    assert_eq!(
        allocation::assert_no_allocations("zero_allocation_output", 1024, || [3, 5, 8]),
        [3, 5, 8]
    );
}

#[rstest]
#[case::retained(true)]
#[case::released(false)]
#[should_panic(expected = "assertion `left == right` failed")]
fn zero_allocation_assertion_rejects_retained_and_released_allocations(#[case] retained: bool) {
    allocation::assert_no_allocations(&format!("unexpected_allocation_{retained}"), 1024, || {
        let bytes = core::hint::black_box(vec![7_u8; 2048]);
        retained.then_some(bytes)
    });
}

#[test]
fn verified_measurement_records_work_without_including_the_control() {
    let (output, measured) = allocation::measure_with_control("verified_allocation", 4096, || {
        core::hint::black_box(vec![7_u8; 64])
    });
    assert_eq!(output, [7; 64]);
    assert_eq!(measured.blocks, 1, "{measured}");
    assert_eq!(measured.bytes, 64, "{measured}");
    assert_eq!(measured.peak_bytes, 64, "{measured}");
    assert_eq!(measured.live_bytes, 64, "{measured}");
}

#[test]
fn profiler_controls_use_distinct_regions_and_release_their_allocations() {
    for probe_len in [128, 256, 512] {
        let measured = allocation::assert_profiler_active("distinct_controls", probe_len);
        assert_eq!(measured.blocks, 1, "{measured}");
        assert_eq!(
            measured.bytes,
            u64::try_from(probe_len).unwrap(),
            "{measured}"
        );
        assert_eq!(measured.peak_bytes, measured.bytes, "{measured}");
        assert_eq!(measured.live_bytes, measured.bytes, "{measured}");
    }
    let breakdown = heapscope::RegionBreakdown::get().unwrap();
    let controls = breakdown
        .regions
        .iter()
        .filter(|region| {
            region
                .name
                .as_deref()
                .is_some_and(|region| region.ends_with("_profiler_control_distinct_controls"))
        })
        .collect::<Vec<_>>();
    assert_eq!(controls.len(), 3);
    for control in controls {
        assert_eq!(control.counts.curr_bytes, 0);
    }
}

#[rstest]
#[case::ascii("long_profiler_control_label_".repeat(4))]
#[case::unicode("🦀".repeat(32))]
fn profiler_controls_distinguish_repeated_long_labels(#[case] region: String) {
    for _ in 0..2 {
        let measured = allocation::assert_profiler_active(&region, 1024);
        assert_eq!(measured.blocks, 1, "{measured}");
        assert_eq!(measured.bytes, 1024, "{measured}");
    }
}

#[test]
#[should_panic(expected = "the profiler control requires a positive byte size")]
fn profiler_control_rejects_zero_probe_length() {
    allocation::assert_profiler_active("empty_control", 0);
}
