#![cfg(test)]

extern crate alloc;

use alloc::vec;
use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::num::NonZeroU32;
use core::ptr;
use core::slice;
use std::alloc::System;
use std::panic;
use std::thread;

use hdf5_pure_core::__private::{
    self as core_private, CheckedCompoundBuilder, FixedAsciiWidth, ReadAt as _,
};
use hdf5_pure_core::{
    AttrValue, CompoundMember, CompoundType, CompoundTypeBuilder, Datatype, DatatypeByteOrder,
    EnumMember, EnumTypeBuilder, ExternalLink, FixedAscii, FixedPointType, FormatError, H5Compound,
    H5CompoundField, MetadataBytes, PhysicalAddress, Source as _, UserDefinedLink, UserLinkKind,
};
use test_util_io::{
    CountingReadAt, CountingSource, FailRule, FailingSource, MemorySource, UnreachableReadAt,
};

#[global_allocator]
static ALLOC: ThresholdAllocator = ThresholdAllocator;

#[test]
fn alloc_entry_point_rejects_requests_above_threshold() {
    let ok = with_allocation_limit(64, || core_private::zeroed_bytes(64)).unwrap();
    assert_eq!(ok.len(), 64);

    let err =
        with_allocation_limit(64, || core_private::vec_with_exact_capacity::<u8>(65)).unwrap_err();
    assert_allocation_failed(&err, 65);

    let err = with_allocation_limit(64, || core_private::vec_with_capacity::<u32>(32)).unwrap_err();
    assert_allocation_failed(&err, 32);

    let err = with_allocation_limit(64, || core_private::zeroed_bytes(128)).unwrap_err();
    assert_allocation_failed(&err, 128);

    let err = with_allocation_limit(64, || core_private::filled_vec(128, 0xABu8)).unwrap_err();
    assert_allocation_failed(&err, 128);

    let input = [0x5Au8; 128];
    let err = with_allocation_limit(64, || core_private::copy_slice(&input)).unwrap_err();
    assert_allocation_failed(&err, 128);

    let err =
        with_allocation_limit(64, || core_private::string_with_exact_capacity(128)).unwrap_err();
    assert_allocation_failed(&err, 128);

    let err = with_allocation_limit(64, || core_private::string_with_capacity(128)).unwrap_err();
    assert_allocation_failed(&err, 128);
}

#[test]
fn alloc_zeroed_entry_point_enforces_threshold_and_zeroes_bytes() {
    let large = Layout::from_size_align(256, 8).unwrap();
    let rejected = with_allocation_limit(128, || {
        // SAFETY: `large` has a nonzero size and valid power-of-two alignment.
        unsafe { ALLOC.alloc_zeroed(large) }
    });
    assert!(rejected.is_null());

    let allowed = Layout::from_size_align(128, 8).unwrap();
    let ptr = with_allocation_limit(128, || {
        // SAFETY: `allowed` has a nonzero size and valid power-of-two alignment.
        unsafe { ALLOC.alloc_zeroed(allowed) }
    });
    assert!(!ptr.is_null());
    // SAFETY: `ptr` was just allocated with `allowed` (128 zeroed bytes) and is not aliased.
    let bytes = unsafe { slice::from_raw_parts(ptr, allowed.size()) };
    assert!(bytes.iter().all(|&byte| byte == 0));
    // SAFETY: `ptr` was allocated through `ALLOC` with `allowed` and is no longer referenced.
    unsafe {
        ALLOC.dealloc(ptr, allowed);
    }
}

#[test]
fn realloc_entry_point_rejects_in_place_growth_above_threshold() {
    let mut exact = core_private::filled_vec(32, 0x11u8).unwrap();
    let err = with_allocation_limit(64, || core_private::resize_vec_exact(&mut exact, 128, 0))
        .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(exact, [0x11u8; 32]);

    let mut amortized = core_private::filled_vec(32, 0x22u8).unwrap();
    let err =
        with_allocation_limit(64, || core_private::resize_vec(&mut amortized, 128, 0)).unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(amortized, [0x22u8; 32]);

    let mut reserved = core_private::filled_vec(32, 0x33u8).unwrap();
    let err = with_allocation_limit(64, || core_private::reserve_vec_exact(&mut reserved, 96))
        .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(reserved, [0x33u8; 32]);

    let mut extended = core_private::filled_vec(32, 0x44u8).unwrap();
    let err = with_allocation_limit(64, || {
        core_private::extend_vec_from_slice(&mut extended, &[0x55u8; 96])
    })
    .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(extended, [0x44u8; 32]);

    let mut full = core_private::filled_vec(64, 0x66u8).unwrap();
    assert_eq!(full.capacity(), 64);
    let err = with_allocation_limit(64, || core_private::push_vec(&mut full, 0x77)).unwrap_err();
    assert_allocation_failed(&err, 65);
    assert_eq!(full, [0x66u8; 64]);

    let mut bounded = core_private::filled_vec(64, 0x88u8).unwrap();
    assert_eq!(bounded.capacity(), 64);
    let err = with_allocation_limit(64, || {
        core_private::push_vec_bounded(&mut bounded, 256, 0x99)
    })
    .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(bounded, [0x88u8; 64]);

    let mut text = core_private::string_with_exact_capacity(32).unwrap();
    text.push_str("0123456789abcdef0123456789abcdef");
    let err = with_allocation_limit(64, || core_private::reserve_string_exact(&mut text, 96))
        .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(text, "0123456789abcdef0123456789abcdef");

    let err = with_allocation_limit(64, || {
        core_private::collect_exact_size(OverYieldingBytes {
            yielded: 0,
            actual: 65,
            reported: 64,
        })
    })
    .unwrap_err();
    assert_allocation_failed(&err, 65);
}

#[test]
fn allocation_limit_guard_restores_threshold_across_panic_and_nesting() {
    with_allocation_limit(256, || {
        assert_eq!(ALLOCATION_LIMIT.get(), 256);
        let err = with_allocation_limit(32, || {
            assert_eq!(ALLOCATION_LIMIT.get(), 32);
            core_private::zeroed_bytes(64)
        })
        .unwrap_err();
        assert_allocation_failed(&err, 64);
        assert_eq!(ALLOCATION_LIMIT.get(), 256);
        let ok = core_private::zeroed_bytes(128).unwrap();
        assert_eq!(ok.len(), 128);
    });
    assert_eq!(ALLOCATION_LIMIT.get(), usize::MAX);

    let caught = panic::catch_unwind(|| {
        with_allocation_limit(32, || {
            let err = core_private::zeroed_bytes(64).unwrap_err();
            assert_allocation_failed(&err, 64);
            panic!("injected panic");
        });
    });
    let payload = caught.unwrap_err();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"injected panic"));
    assert_eq!(ALLOCATION_LIMIT.get(), usize::MAX);

    let recovered = core_private::zeroed_bytes(4096).unwrap();
    assert_eq!(recovered.len(), 4096);
}

#[test]
fn metadata_bytes_into_vec_fails_fallibly_when_copying_and_reuses_unique_owner() {
    let raw = [0xA5u8; 256];
    let borrowed = MetadataBytes::from_slice(512, &raw).unwrap();
    let err = with_allocation_limit(64, || borrowed.into_vec()).unwrap_err();
    assert_allocation_failed(&err, 256);

    let shared = MetadataBytes::from_vec(512, vec![0x5Au8; 256]).unwrap();
    let alias = shared.clone();
    let err = with_allocation_limit(64, || shared.into_vec()).unwrap_err();
    assert_allocation_failed(&err, 256);
    assert_eq!(alias.as_ref(), &[0x5Au8; 256]);

    let pointer = alias.as_ptr();
    let moved = with_allocation_limit(0, || alias.into_vec()).unwrap();
    assert_eq!(moved.as_ptr(), pointer);
    assert_eq!(moved, [0x5Au8; 256]);
}

#[test]
fn attr_value_plural_accessors_fail_fallibly_for_scalars_and_arrays() {
    let i32_array = AttrValue::I32Array(vec![-7; 64]);
    let err = with_allocation_limit(64, || i32_array.to_i64s()).unwrap_err();
    assert_allocation_failed(&err, 64);

    let err = with_allocation_limit(4, || AttrValue::I32(-7).to_i64s()).unwrap_err();
    assert_allocation_failed(&err, 1);

    let u32_array = AttrValue::U32Array(vec![7; 64]);
    let err = with_allocation_limit(64, || u32_array.to_u64s()).unwrap_err();
    assert_allocation_failed(&err, 64);

    let err = with_allocation_limit(4, || AttrValue::U32(7).to_u64s()).unwrap_err();
    assert_allocation_failed(&err, 1);

    let f32_array = AttrValue::F32Array(vec![1.5; 64]);
    let err = with_allocation_limit(64, || f32_array.to_f64s()).unwrap_err();
    assert_allocation_failed(&err, 64);

    let f64_array = AttrValue::F64Array(vec![1.5; 64]);
    let err = with_allocation_limit(64, || f64_array.to_f64s()).unwrap_err();
    assert_allocation_failed(&err, 64);

    let err = with_allocation_limit(4, || AttrValue::F32(1.5).to_f64s()).unwrap_err();
    assert_allocation_failed(&err, 1);

    let err = with_allocation_limit(4, || AttrValue::F64(1.5).to_f64s()).unwrap_err();
    assert_allocation_failed(&err, 1);
}

#[test]
fn source_read_exact_at_fails_fallibly_without_calling_backend() {
    let source = CountingSource::new(FailingSource::with_source_error(
        MemorySource::new([0u8; 1024]),
        FailRule::Always,
        "unexpected backend read",
    ));
    let err = with_allocation_limit(64, || source.read_exact_at(0, 256)).unwrap_err();
    assert_allocation_failed(&err, 256);
    assert_eq!(source.read_count(), 0);
}

#[test]
fn read_at_read_bytes_fails_fallibly_for_default_and_slice_implementations() {
    let reader = CountingReadAt::new(UnreachableReadAt::with_internal_error(
        1024,
        "unexpected backend read",
    ));
    let err =
        with_allocation_limit(64, || reader.read_bytes(PhysicalAddress::new(0), 256)).unwrap_err();
    assert_allocation_failed(&err, 256);
    assert_eq!(reader.read_count(), 0);

    let backing = vec![0xCDu8; 256];
    let slice = backing.as_slice();
    let err =
        with_allocation_limit(64, || slice.read_bytes(PhysicalAddress::new(0), 256)).unwrap_err();
    assert_allocation_failed(&err, 256);
}

#[test]
fn compound_type_builders_defer_and_report_allocation_failures_on_build() {
    let long_name = "x".repeat(256);
    let err = with_allocation_limit(64, || {
        CompoundTypeBuilder::new()
            .i32_field(&long_name)
            .u32_field("after")
            .build()
    })
    .unwrap_err();
    assert_allocation_failed(&err, 256);

    let mut staged = CompoundTypeBuilder::new();
    for index in 0..32u32 {
        staged = staged.u32_field(format!("f{index}"));
    }
    let err = with_allocation_limit(64, || staged.build()).unwrap_err();
    assert_allocation_failed(&err, 32);

    let member_limit = size_of::<CompoundMember>() - 1;
    let err = with_allocation_limit(member_limit, || {
        CompoundType::with_size(const { NonZeroU32::new(8).unwrap() })
            .u32_field("a", 0)
            .u32_field(&long_name, 4)
            .build()
    })
    .unwrap_err();
    assert_allocation_failed(&err, 1);

    let mut checked = CheckedCompoundBuilder::new(const { NonZeroU32::new(64).unwrap() }, 16);
    for (index, name) in [c"m0", c"m1", c"m2", c"m3"].into_iter().enumerate() {
        checked
            .push_checked(
                name,
                u64::try_from(index * 4).unwrap(),
                const { NonZeroU32::new(4).unwrap() },
                || Ok(Datatype::u32()),
            )
            .unwrap();
    }
    let growth_limit = 4 * size_of::<CompoundMember>();
    let err = with_allocation_limit(growth_limit, || {
        checked.push_checked(c"m4", 16, const { NonZeroU32::new(4).unwrap() }, || {
            Ok(Datatype::u32())
        })
    })
    .unwrap_err();
    assert_allocation_failed(&err, 8);
}

#[test]
fn enum_type_builder_defers_and_reports_allocation_failures_on_build() {
    let raw_payload = [0x11u8; 256];
    let err = with_allocation_limit(64, || {
        EnumTypeBuilder::i32_based()
            .raw_value("wide", &raw_payload)
            .i32_value("after", 1)
            .build()
    })
    .unwrap_err();
    assert_allocation_failed(&err, 256);

    let long_name = "m".repeat(256);
    let err = with_allocation_limit(64, || {
        EnumTypeBuilder::i32_based()
            .i32_value(&long_name, 1)
            .build()
    })
    .unwrap_err();
    assert_allocation_failed(&err, 256);

    let mut staged = EnumTypeBuilder::i32_based();
    for value in 0..32i32 {
        staged = staged.i32_value(format!("v{value}"), value);
    }
    let err = with_allocation_limit(64, || staged.build()).unwrap_err();
    assert_allocation_failed(&err, 32);

    let wide_base =
        FixedPointType::new(512, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap();
    let staged_wide = EnumTypeBuilder::new(wide_base).u32_value("one", 1);
    let member_cap_limit = size_of::<EnumMember>().max(128);
    let err = with_allocation_limit(member_cap_limit, || staged_wide.build()).unwrap_err();
    assert_allocation_failed(&err, 512);
}

#[test]
fn link_constructors_fail_fallibly_on_payload_and_error_allocations() {
    let kind = UserLinkKind::new(65).unwrap();
    let payload = [0xABu8; 256];
    let err = with_allocation_limit(64, || UserDefinedLink::new(kind, &payload)).unwrap_err();
    assert_allocation_failed(&err, 257);

    let filename = [b'a'; 128];
    let object_path = [b'b'; 128];
    let err = with_allocation_limit(64, || {
        core_private::external_link_from_bytes(&filename, &object_path)
    })
    .unwrap_err();
    assert_allocation_failed(&err, 258);

    let filename_str = "a".repeat(128);
    let path_str = "b".repeat(128);
    let err =
        with_allocation_limit(64, || ExternalLink::new(&filename_str, &path_str)).unwrap_err();
    assert_allocation_failed(&err, 258);

    let invalid_name = [b'/'; 256];
    let err = with_allocation_limit(64, || core_private::link_name_from_bytes(&invalid_name))
        .unwrap_err();
    assert_allocation_failed(&err, 256);
}

#[test]
fn h5_compound_array_and_tuple_datatypes_fail_fallibly() {
    let err = with_allocation_limit(0, <[i32; 4] as H5CompoundField>::datatype).unwrap_err();
    assert_allocation_failed(&err, 1);

    let err = with_allocation_limit(0, <(i32, u64) as H5Compound>::datatype).unwrap_err();
    assert_allocation_failed(&err, 2);
}

#[test]
fn fixed_ascii_width_append_decoded_fails_fallibly_without_modifying_output() {
    let width = FixedAsciiWidth::<4>::parse().unwrap();
    let existing = vec![
        FixedAscii::<4>::new("ab").unwrap(),
        FixedAscii::<4>::new("cd").unwrap(),
    ];
    let mut output = existing.clone();
    let raw = [b'x'; 256];
    let err = with_allocation_limit(64, || width.append_decoded(&raw, &mut output)).unwrap_err();
    assert_allocation_failed(&err, existing.len() + 64);
    assert_eq!(output, existing);
}

fn with_allocation_limit<T>(limit: usize, operation: impl FnOnce() -> T) -> T {
    let _guard = AllocationLimitGuard::new(limit);
    operation()
}

fn assert_allocation_failed(error: &FormatError, expected_values: usize) {
    let FormatError::AllocationFailed { values, .. } = error else {
        panic!("expected FormatError::AllocationFailed, got {error:?}");
    };
    assert_eq!(*values, expected_values);
}

struct AllocationLimitGuard {
    previous: usize,
}

impl AllocationLimitGuard {
    fn new(limit: usize) -> Self {
        Self {
            previous: ALLOCATION_LIMIT.replace(limit),
        }
    }
}

impl Drop for AllocationLimitGuard {
    fn drop(&mut self) {
        ALLOCATION_LIMIT.set(self.previous);
    }
}

struct ThresholdAllocator;

// SAFETY: `ThresholdAllocator` returns null when a request exceeds the thread-local limit and
// otherwise delegates directly to `std::alloc::System`, upholding all `GlobalAlloc` invariants.
unsafe impl GlobalAlloc for ThresholdAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if exceeds_limit(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: The caller upholds the `GlobalAlloc::alloc` contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller upholds the `GlobalAlloc::dealloc` contract for `ptr` and `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if exceeds_limit(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: The caller upholds the `GlobalAlloc::alloc_zeroed` contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if exceeds_limit(new_size) {
            return ptr::null_mut();
        }
        // SAFETY: The caller upholds the `GlobalAlloc::realloc` contract for `ptr`, `layout`, and
        // `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn exceeds_limit(size: usize) -> bool {
    let limit = ALLOCATION_LIMIT.get();
    limit != usize::MAX && size > limit && !thread::panicking()
}

thread_local! {
    static ALLOCATION_LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct OverYieldingBytes {
    yielded: usize,
    actual: usize,
    reported: usize,
}

impl Iterator for OverYieldingBytes {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.yielded >= self.actual {
            return None;
        }
        let value = u8::try_from(self.yielded & 0xFF).unwrap();
        self.yielded += 1;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.reported.saturating_sub(self.yielded);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for OverYieldingBytes {}
