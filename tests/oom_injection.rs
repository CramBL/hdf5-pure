#![cfg(test)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::num::NonZeroU32;
use core::ptr;
use core::slice;
use std::alloc::System;
use std::fs;
use std::panic;
use std::thread;

use hdf5_pure::{Error, File, FileBuilder, FileSpaceSettings, MaxExtent};
use hdf5_pure_core::__private::{
    self as core_private, ByteLength, CheckedCompoundBuilder, FileRange, FixedAsciiWidth,
    NonZeroByteLength, ReadAt as _,
};
use hdf5_pure_core::{
    AttrValue, BaseAddress, CompoundMember, CompoundType, CompoundTypeBuilder, Datatype,
    DatatypeByteOrder, EnumMember, EnumTypeBuilder, ExternalLink, FileSpacePageSize,
    FileSpaceStrategy, FixedAscii, FixedPointType, FormatError, H5Compound, H5CompoundField,
    MetadataBytes, PhysicalAddress, RelativeAddress, Source as _, UserDefinedLink, UserLinkKind,
};
use hdf5_pure_fs::__private::FileBackend;
use hdf5_pure_io::__private::{
    BufferedWrites, ByteWriter, ChunkSpanReader, EmissionError, InMemoryBackend, StorageBackend,
    StorageError, WriteBuffering, zeros,
};
use hdf5_pure_space::__private::{
    AdmittedFreeSnapshot, AllocationClass, ClassicAggregators, Extent, FreeClass, FreeList,
    FreeListError, IndexedFlatSpace, ManagerKind, ManagerSections, PageTransition, PageType,
    ReservationRequest, ReturnedExtents, SessionSpace,
};
use test_util_io::{
    CountingReadAt, CountingSource, FailRule, FailingSource, MemorySource, NonResidentBytes,
    UnreachableReadAt,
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

#[test]
fn vec_byte_writer_methods_fail_fallibly_without_mutating_buffer() {
    let mut put_buf = core_private::filled_vec(32, 0x11u8).unwrap();
    let err =
        with_allocation_limit(64, || ByteWriter::put(&mut put_buf, &[0x22u8; 96])).unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(put_buf, [0x11u8; 32]);

    let mut zero_buf = core_private::filled_vec(32, 0x33u8).unwrap();
    let err = with_allocation_limit(64, || ByteWriter::put_zeros(&mut zero_buf, 96)).unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(zero_buf, [0x33u8; 32]);

    let mut reserve_buf = core_private::filled_vec(32, 0x44u8).unwrap();
    let err = with_allocation_limit(64, || {
        ByteWriter::reserve(&mut reserve_buf, ByteLength::new(96))
    })
    .unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(reserve_buf, [0x44u8; 32]);

    let propagated = EmissionError::<FormatError>::Writer(err).into_format();
    assert_allocation_failed(&propagated, 128);
}

#[test]
fn zeros_emit_succeeds_without_heap_allocation() {
    let mut emitted = 0u64;
    let range = FileRange::new(PhysicalAddress::new(0), 131_072).unwrap();
    with_allocation_limit(0, || {
        zeros::emit(range, |_offset, slice| {
            assert!(slice.iter().all(|&byte| byte == 0));
            emitted += u64::try_from(slice.len()).unwrap();
            Ok::<(), FormatError>(())
        })
    })
    .unwrap();
    assert_eq!(emitted, 131_072);
}

#[test]
fn in_memory_backend_growth_and_resize_fail_fallibly_with_total_target_values() {
    let mut backend = InMemoryBackend::from_vec(core_private::filled_vec(32, 0xAAu8).unwrap());
    let err = with_allocation_limit(64, || backend.write_all_at(96, &[0xBBu8; 32])).unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(StorageBackend::len(&backend).unwrap(), 32);
    assert_eq!(backend.as_slice(), &[0xAAu8; 32]);

    let err = with_allocation_limit(64, || backend.set_len(128)).unwrap_err();
    assert_allocation_failed(&err, 128);
    assert_eq!(StorageBackend::len(&backend).unwrap(), 32);
    assert_eq!(backend.as_slice(), &[0xAAu8; 32]);
}

#[test]
fn buffered_writes_fail_fallibly_and_preserve_pending_runs() {
    let disk_buffered = BufferedWrites::new(InMemoryBackend::from_vec(vec![0x5Au8; 256]), 256);
    let StorageError::Format(err) =
        with_allocation_limit(64, || disk_buffered.disk_bytes()).unwrap_err()
    else {
        panic!("expected StorageError::Format from disk_bytes");
    };
    assert_allocation_failed(&err, 256);

    let mut insert_buffered = BufferedWrites::new(InMemoryBackend::from_vec(vec![0u8; 256]), 256);
    insert_buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 4096,
            max_bytes: 8192,
        })
        .unwrap();
    let StorageError::Format(err) =
        with_allocation_limit(64, || insert_buffered.write_at(0, &[0xCCu8; 128])).unwrap_err()
    else {
        panic!("expected StorageError::Format from new pending run");
    };
    assert_allocation_failed(&err, 128);
    assert_eq!(insert_buffered.pending_bytes(), 0);

    let mut extend_buffered = BufferedWrites::new(InMemoryBackend::from_vec(vec![0u8; 256]), 256);
    extend_buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 4096,
            max_bytes: 8192,
        })
        .unwrap();
    extend_buffered.write_at(0, &[0x11u8; 32]).unwrap();
    let StorageError::Format(err) =
        with_allocation_limit(64, || extend_buffered.write_at(32, &[0x22u8; 96])).unwrap_err()
    else {
        panic!("expected StorageError::Format from extending pending run");
    };
    assert_allocation_failed(&err, 128);
    assert_eq!(extend_buffered.pending_bytes(), 32);
    extend_buffered.flush().unwrap();
    assert_eq!(&extend_buffered.store().as_slice()[0..32], &[0x11u8; 32]);
    assert_eq!(&extend_buffered.store().as_slice()[32..128], &[0u8; 96]);

    let mut flush_buffered = BufferedWrites::new(InMemoryBackend::from_vec(vec![0x77u8; 256]), 256);
    flush_buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 4096,
            max_bytes: 8192,
        })
        .unwrap();
    flush_buffered.write_at(0, &[0x33u8; 16]).unwrap();
    flush_buffered.write_at(112, &[0x44u8; 16]).unwrap();
    let StorageError::Format(err) =
        with_allocation_limit(64, || flush_buffered.flush()).unwrap_err()
    else {
        panic!("expected StorageError::Format from flush gap growth");
    };
    assert_allocation_failed(&err, 112);
    assert_eq!(flush_buffered.pending_bytes(), 32);
    flush_buffered.flush().unwrap();
    assert_eq!(&flush_buffered.store().as_slice()[0..16], &[0x33u8; 16]);
    assert_eq!(&flush_buffered.store().as_slice()[16..112], &[0x77u8; 96]);
    assert_eq!(&flush_buffered.store().as_slice()[112..128], &[0x44u8; 16]);

    let mut append_buffered =
        BufferedWrites::new(InMemoryBackend::from_vec(vec![0x88u8; 256]), 256);
    append_buffered
        .set_mode(WriteBuffering::Operation {
            page_size: 4096,
            max_bytes: 8192,
        })
        .unwrap();
    append_buffered.write_at(0, &[0x55u8; 16]).unwrap();
    append_buffered.write_at(32, &[0x66u8; 64]).unwrap();
    let StorageError::Format(err) =
        with_allocation_limit(64, || append_buffered.flush()).unwrap_err()
    else {
        panic!("expected StorageError::Format from flush append_first growth");
    };
    assert_allocation_failed(&err, 96);
    assert_eq!(append_buffered.pending_bytes(), 80);
    assert_eq!(append_buffered.run_len(0), Some(16));
    assert_eq!(append_buffered.run_len(32), Some(64));
    append_buffered.flush().unwrap();
    assert_eq!(&append_buffered.store().as_slice()[0..16], &[0x55u8; 16]);
    assert_eq!(&append_buffered.store().as_slice()[16..32], &[0x88u8; 16]);
    assert_eq!(&append_buffered.store().as_slice()[32..96], &[0x66u8; 64]);
}

#[test]
fn chunk_span_reader_falls_back_on_oom_and_reports_chunk_buffer_oom() {
    let many_chunks: Vec<_> = (0..32u64)
        .map(|index| (RelativeAddress::new(index * 64), 64u64))
        .collect();
    let reader = with_allocation_limit(64, || ChunkSpanReader::new(many_chunks));
    assert!(reader.is_none());

    let mut planned = ChunkSpanReader::new([
        (RelativeAddress::new(0), 128u64),
        (RelativeAddress::new(128), 128u64),
    ])
    .unwrap();
    let source = NonResidentBytes::new(vec![0x99u8; 512]);
    let err = with_allocation_limit(64, || {
        planned.chunk_bytes(&source, RelativeAddress::new(0), 128)
    })
    .unwrap_err();
    assert_allocation_failed(&err, 256);

    let err = with_allocation_limit(64, || {
        planned.chunk_bytes(&source, RelativeAddress::new(300), 128)
    })
    .unwrap_err();
    assert_allocation_failed(&err, 128);
}

#[test]
fn file_backend_read_exact_at_live_fails_fallibly_above_threshold() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("live_read.bin");
    fs::write(&path, [0xE1u8; 256]).unwrap();

    let backend = FileBackend::open(&path).unwrap();
    let err = with_allocation_limit(64, || backend.read_exact_at_live(0, 256)).unwrap_err();
    assert_allocation_failed(&err, 256);
    drop(backend);
}

#[test]
fn free_list_operations_fail_fallibly_and_preserve_state() {
    let sorted: Vec<_> = (0..32u64)
        .map(|index| Extent::new(RelativeAddress::new(index * 256), ByteLength::new(128)).unwrap())
        .collect();
    let FreeListError::Allocation(err) =
        with_allocation_limit(64, || FreeList::from_sorted(sorted.iter().copied())).unwrap_err()
    else {
        panic!("expected FreeListError::Allocation from FreeList::from_sorted");
    };
    assert_allocation_failed(&err, 5);

    let mut small = FreeList::from_sorted(sorted[..8].iter().copied()).unwrap();
    let small_before = small.extents().to_vec();
    let small_bytes_before = small.total_bytes();
    let split_removed =
        FreeList::from_sorted(
            [Extent::new(RelativeAddress::new(32), ByteLength::new(32)).unwrap()],
        )
        .unwrap();
    let err = with_allocation_limit(small_before.len() * size_of::<Extent>(), || {
        small.take_ranges(&split_removed)
    })
    .unwrap_err();
    assert_allocation_failed(&err, small_before.len() + 1);
    assert_eq!(small.extents(), small_before);
    assert_eq!(small.total_bytes(), small_bytes_before);

    let large_sorted: Vec<_> = (0..70u64)
        .map(|index| Extent::new(RelativeAddress::new(index * 256), ByteLength::new(128)).unwrap())
        .collect();
    let mut large = FreeList::from_sorted(large_sorted.iter().copied()).unwrap();
    let large_before = large.extents().to_vec();
    let large_bytes_before = large.total_bytes();
    let large_removed = FreeList::from_sorted((0..70u64).map(|index| {
        Extent::new(RelativeAddress::new(index * 256 + 32), ByteLength::new(32)).unwrap()
    }))
    .unwrap();
    let err = with_allocation_limit(64, || large.take_ranges(&large_removed)).unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(large.extents(), large_before);
    assert_eq!(large.total_bytes(), large_bytes_before);

    let other = FreeList::from_sorted(sorted.iter().copied()).unwrap();
    let err = with_allocation_limit(64, || large.intersection(&other)).unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let mut release_list = FreeList::from_sorted(sorted[..8].iter().copied()).unwrap();
    let release_before = release_list.extents().to_vec();
    let release_bytes_before = release_list.total_bytes();
    let extra = [Extent::new(RelativeAddress::new(100_000), ByteLength::new(128)).unwrap()];
    let err = with_allocation_limit(release_before.len() * size_of::<Extent>(), || {
        release_list.release_all(ByteLength::new(1), RelativeAddress::new(200_000), extra)
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(release_list.extents(), release_before);
    assert_eq!(release_list.total_bytes(), release_bytes_before);
}

#[test]
fn returned_extents_and_indexed_flat_space_fail_fallibly_and_preserve_state() {
    let initial: Vec<_> = (0..8u64)
        .map(|index| {
            (
                Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap(),
                FreeClass::Dead,
            )
        })
        .collect();
    let mut returned = ReturnedExtents::from_sorted(initial.clone()).unwrap();
    let FreeListError::Allocation(err) =
        with_allocation_limit(initial.len() * size_of::<(Extent, FreeClass)>(), || {
            returned.insert(
                Extent::new(RelativeAddress::new(10_000), ByteLength::new(64)).unwrap(),
                FreeClass::Dead,
            )
        })
        .unwrap_err()
    else {
        panic!("expected FreeListError::Allocation from ReturnedExtents::insert");
    };
    assert_allocation_failed(&err, initial.len() + 1);
    assert_eq!(returned.entries(), initial);

    let mut indexed = IndexedFlatSpace::new(ByteLength::new(1));
    let batch: Vec<_> = (0..32u64)
        .map(|index| Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap())
        .collect();
    let err = with_allocation_limit(64, || {
        indexed.release_freed(RelativeAddress::new(100_000), batch)
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(indexed.reusable_sections().count(), 0);
}

#[test]
fn session_space_flat_and_paged_mutations_preserve_state_under_oom() {
    let page = FileSpacePageSize::DEFAULT;
    let page_bytes = page.get();

    let flat_entries: Vec<_> = (0..32u64)
        .map(|index| {
            (
                Some(ManagerKind::Flat),
                Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap(),
            )
        })
        .collect();
    let FreeListError::Allocation(err) = with_allocation_limit(64, || {
        SessionSpace::from_persisted(
            Some(FileSpaceStrategy::FsmAggr),
            ByteLength::new(1),
            page,
            flat_entries.iter().copied(),
        )
    })
    .unwrap_err() else {
        panic!("expected FreeListError::Allocation from flat SessionSpace::from_persisted");
    };
    assert_allocation_failed(&err, 5);

    let mut flat = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        page,
        flat_entries[..8].iter().copied(),
    )
    .unwrap();
    let flat_before: Vec<_> = flat.reusable_sections().collect();
    let flat_bytes_before = flat.reusable_bytes().unwrap();
    let eoa = RelativeAddress::new(100_000);
    let extra_flat: Vec<_> = (0..32u64)
        .map(|index| {
            (
                Extent::new(
                    RelativeAddress::new(10_000 + index * 256),
                    ByteLength::new(64),
                )
                .unwrap(),
                FreeClass::Dead,
            )
        })
        .collect();
    let err = with_allocation_limit(64, || {
        flat.record_freed_batch(eoa, extra_flat.iter().copied())
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(flat.reusable_sections().collect::<Vec<_>>(), flat_before);
    assert_eq!(flat.reusable_bytes().unwrap(), flat_bytes_before);

    let err = with_allocation_limit(64, || {
        flat.flat_post_free(
            eoa,
            [Extent::new(RelativeAddress::new(50_000), ByteLength::new(64)).unwrap()],
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let mut non_persistent = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(4_096),
        page,
    );
    let np_eoa = RelativeAddress::new(20_000);
    let np_batch: Vec<_> = (0..32u64)
        .map(|index| Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap())
        .collect();
    let err = with_allocation_limit(64, || {
        non_persistent.record_non_persistent_freed(np_eoa, None, np_batch.iter().copied())
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(non_persistent.reusable_bytes().unwrap(), ByteLength::new(0));

    let mut aggregates = ClassicAggregators::new();
    let meta = aggregates
        .allocate(
            RelativeAddress::new(1_000),
            NonZeroByteLength::new(64).unwrap(),
            AllocationClass::Metadata,
        )
        .unwrap();
    let raw = aggregates
        .allocate(
            meta.end_of_allocation(),
            NonZeroByteLength::new(64).unwrap(),
            AllocationClass::Raw,
        )
        .unwrap();
    let agg_before = aggregates;
    let mut trunc_space =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::FsmAggr), ByteLength::new(1), page);
    let err = with_allocation_limit(0, || {
        trunc_space.truncate_non_persistent_tail(raw.end_of_allocation(), Some(&mut aggregates))
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(aggregates, agg_before);
    assert_eq!(trunc_space.reusable_bytes().unwrap(), ByteLength::new(0));

    let paged_entries: Vec<_> = (1..=16u64)
        .map(|index| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                Extent::new(
                    RelativeAddress::new(index * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
            )
        })
        .collect();
    let mut paged = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page,
        paged_entries.iter().copied(),
    )
    .unwrap();
    let paged_before = paged.paged_sections().unwrap().unwrap();
    let paged_before_parts = (
        paged_before.metadata().to_vec(),
        paged_before.raw().to_vec(),
        paged_before.unclassified().to_vec(),
    );
    let paged_bytes_before = paged.reusable_bytes().unwrap();
    let paged_eoa = RelativeAddress::new(100 * page_bytes);

    let err = with_allocation_limit(0, || {
        paged.record_freed(
            paged_eoa,
            Extent::new(
                RelativeAddress::new(50 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Meta),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    let paged_after = paged.paged_sections().unwrap().unwrap();
    assert_eq!(
        (
            paged_after.metadata(),
            paged_after.raw(),
            paged_after.unclassified(),
        ),
        (
            paged_before_parts.0.as_slice(),
            paged_before_parts.1.as_slice(),
            paged_before_parts.2.as_slice(),
        ),
    );
    assert_eq!(paged.reusable_bytes().unwrap(), paged_bytes_before);

    let large_paged_batch: Vec<_> = (20..60u64)
        .map(|index| {
            (
                Extent::new(
                    RelativeAddress::new(index * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
                FreeClass::Page(PageType::Raw),
            )
        })
        .collect();
    let err = with_allocation_limit(64, || {
        paged.record_freed_batch(paged_eoa, large_paged_batch.iter().copied())
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    let paged_after_batch = paged.paged_sections().unwrap().unwrap();
    assert_eq!(
        (
            paged_after_batch.metadata(),
            paged_after_batch.raw(),
            paged_after_batch.unclassified(),
        ),
        (
            paged_before_parts.0.as_slice(),
            paged_before_parts.1.as_slice(),
            paged_before_parts.2.as_slice(),
        ),
    );
    assert_eq!(paged.reusable_bytes().unwrap(), paged_bytes_before);

    let err = with_allocation_limit(64, || paged.paged_sections()).unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let err = with_allocation_limit(64, || {
        paged.plan_paged_tail(paged_eoa, &[], &[], ByteLength::new(128), false)
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let err =
        with_allocation_limit(64, || paged.plan_paged_append(paged_eoa, &[], &[])).unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let tail = paged
        .plan_paged_tail(paged_eoa, &[], &[], ByteLength::new(128), false)
        .unwrap()
        .unwrap();
    let err = with_allocation_limit(0, || {
        tail.with_metadata_padding(&[
            Extent::new(RelativeAddress::new(page_bytes + 64), ByteLength::new(32)).unwrap(),
            Extent::new(RelativeAddress::new(page_bytes + 128), ByteLength::new(32)).unwrap(),
        ])
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
}

#[test]
fn session_space_snapshots_fail_fallibly_for_flat_and_paged() {
    let page = FileSpacePageSize::DEFAULT;
    let page_bytes = page.get();
    let flat = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        page,
        (0..16u64).map(|index| {
            (
                Some(ManagerKind::Flat),
                Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap(),
            )
        }),
    )
    .unwrap();
    let err = with_allocation_limit(64, || flat.allocation_snapshot())
        .err()
        .unwrap();
    assert_allocation_failed(&err, 16);
    let err = with_allocation_limit(64, || flat.append_snapshot())
        .err()
        .unwrap();
    assert_allocation_failed(&err, 16);

    let paged = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page,
        (1..=16u64).map(|index| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                Extent::new(
                    RelativeAddress::new(index * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
            )
        }),
    )
    .unwrap();
    let err = with_allocation_limit(64, || paged.allocation_snapshot())
        .err()
        .unwrap();
    assert_allocation_failed(&err, 16);
    let err = with_allocation_limit(64, || paged.append_snapshot())
        .err()
        .unwrap();
    assert_allocation_failed(&err, 16);
}

#[test]
fn session_space_release_aggregate_and_eof_padding_preserve_state_under_oom() {
    let page = FileSpacePageSize::DEFAULT;
    let page_bytes = page.get();
    let mut flat = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::FsmAggr),
        ByteLength::new(1),
        page,
        (0..8u64).map(|index| {
            (
                Some(ManagerKind::Flat),
                Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap(),
            )
        }),
    )
    .unwrap();
    let flat_before: Vec<_> = flat.reusable_sections().collect();
    let flat_bytes_before = flat.reusable_bytes().unwrap();
    let flat_limit = flat_before.len() * size_of::<Extent>();

    let mut batch = flat.reservation_batch(1);
    let err = with_allocation_limit(flat_limit, || {
        batch.release_aggregate(
            RelativeAddress::new(100_000),
            Extent::new(RelativeAddress::new(50_000), ByteLength::new(64)).unwrap(),
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    batch.finish();
    assert_eq!(flat.reusable_sections().collect::<Vec<_>>(), flat_before);
    assert_eq!(flat.reusable_bytes().unwrap(), flat_bytes_before);

    let err = with_allocation_limit(flat_limit, || {
        flat.record_eof_alignment_gap(
            RelativeAddress::new(100_000),
            Extent::new(RelativeAddress::new(60_000), ByteLength::new(64)).unwrap(),
            PageType::Raw,
        )
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    assert_eq!(flat.reusable_sections().collect::<Vec<_>>(), flat_before);
    assert_eq!(flat.reusable_bytes().unwrap(), flat_bytes_before);

    let mut paged =
        SessionSpace::from_strategy(Some(FileSpaceStrategy::Page), ByteLength::new(1), page);
    let err = with_allocation_limit(0, || {
        paged.record_eof_alignment_gap(
            RelativeAddress::new(4 * page_bytes),
            Extent::new(
                RelativeAddress::new(2 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            PageType::Meta,
        )
    })
    .unwrap_err();
    assert_allocation_failed(&err, 1);
    assert_eq!(paged.pending_padding(PageType::Meta), Some([].as_slice()));

    let err = with_allocation_limit(0, || {
        paged.record_transition(
            PageType::Raw,
            PageTransition::Pad {
                extent: Extent::new(
                    RelativeAddress::new(2 * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
                track_as: Some(PageType::Meta),
            },
        )
    })
    .unwrap_err();
    assert_allocation_failed(&err, 1);
    assert_eq!(paged.paged_tail_type(), Some(None));
    assert_eq!(paged.pending_padding(PageType::Meta), Some([].as_slice()));

    let mut placement_space = SessionSpace::from_strategy(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        FileSpacePageSize::try_from(1000).unwrap(),
    );
    placement_space
        .record_transition(PageType::Meta, PageTransition::Unchanged)
        .unwrap();
    let seed_pad = Extent::new(RelativeAddress::new(100), ByteLength::new(20)).unwrap();
    placement_space
        .record_page_padding(PageTransition::Pad {
            extent: seed_pad,
            track_as: Some(PageType::Meta),
        })
        .unwrap();
    let eof = placement_space
        .plan_eof_placement(
            RelativeAddress::new(500),
            ReservationRequest::new(NonZeroByteLength::new(512).unwrap(), AllocationClass::Raw)
                .for_block()
                .within_physical_sector(BaseAddress::new(37)),
        )
        .unwrap();
    assert!(eof.transition().is_some());
    assert!(eof.alignment_gap().is_some());
    let err = with_allocation_limit(0, || placement_space.record_eof_placement(eof)).unwrap_err();
    assert_allocation_failed(&err, 1);
    assert_eq!(
        placement_space.paged_tail_type(),
        Some(Some(PageType::Meta))
    );
    assert_eq!(
        placement_space.pending_padding(PageType::Meta),
        Some([seed_pad].as_slice())
    );
    assert_eq!(
        placement_space.pending_padding(PageType::Raw),
        Some([].as_slice())
    );

    let mut multi_pad = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page,
        (1..=16u64).map(|index| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                Extent::new(
                    RelativeAddress::new(index * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
            )
        }),
    )
    .unwrap();
    let meta_pads = [
        Extent::new(
            RelativeAddress::new(20 * page_bytes + 64),
            ByteLength::new(128),
        )
        .unwrap(),
        Extent::new(
            RelativeAddress::new(21 * page_bytes + 64),
            ByteLength::new(128),
        )
        .unwrap(),
    ];
    let raw_pads = [
        Extent::new(
            RelativeAddress::new(22 * page_bytes + 64),
            ByteLength::new(128),
        )
        .unwrap(),
        Extent::new(
            RelativeAddress::new(23 * page_bytes + 64),
            ByteLength::new(128),
        )
        .unwrap(),
    ];
    for pad in meta_pads {
        multi_pad
            .record_page_padding(PageTransition::Pad {
                extent: pad,
                track_as: Some(PageType::Meta),
            })
            .unwrap();
    }
    for pad in raw_pads {
        multi_pad
            .record_page_padding(PageTransition::Pad {
                extent: pad,
                track_as: Some(PageType::Raw),
            })
            .unwrap();
    }
    let multi_before = multi_pad.paged_sections().unwrap().unwrap();
    let multi_meta_before = multi_before.metadata().to_vec();
    let multi_raw_before = multi_before.raw().to_vec();
    let multi_bytes_before = multi_pad.reusable_bytes().unwrap();
    let small_batch = [
        (
            Extent::new(
                RelativeAddress::new(30 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Meta),
        ),
        (
            Extent::new(
                RelativeAddress::new(31 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Raw),
        ),
        (
            Extent::new(
                RelativeAddress::new(32 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Meta),
        ),
        (
            Extent::new(
                RelativeAddress::new(33 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Raw),
        ),
        (
            Extent::new(
                RelativeAddress::new(34 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Meta),
        ),
        (
            Extent::new(
                RelativeAddress::new(35 * page_bytes + 64),
                ByteLength::new(128),
            )
            .unwrap(),
            FreeClass::Page(PageType::Raw),
        ),
    ];
    let err = with_allocation_limit(6 * size_of::<(Extent, FreeClass)>(), || {
        multi_pad.record_freed_batch(RelativeAddress::new(100 * page_bytes), small_batch)
    })
    .unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
    let multi_after = multi_pad.paged_sections().unwrap().unwrap();
    assert_eq!(multi_after.metadata(), multi_meta_before);
    assert_eq!(multi_after.raw(), multi_raw_before);
    assert_eq!(multi_pad.reusable_bytes().unwrap(), multi_bytes_before);
    assert_eq!(
        multi_pad.pending_padding(PageType::Meta),
        Some(meta_pads.as_slice())
    );
    assert_eq!(
        multi_pad.pending_padding(PageType::Raw),
        Some(raw_pads.as_slice())
    );
}

#[test]
fn manager_sections_and_snapshot_raw_merge_fail_fallibly() {
    let page = FileSpacePageSize::DEFAULT;
    let page_bytes = page.get();
    let flat_extents: Vec<_> = (0..32u64)
        .map(|index| Extent::new(RelativeAddress::new(index * 256), ByteLength::new(64)).unwrap())
        .collect();
    let err = with_allocation_limit(64, || ManagerSections::flat(flat_extents.iter().copied()))
        .unwrap_err();
    assert_allocation_failed(&err, 32);

    let free = FreeList::from_sorted(flat_extents.iter().copied()).unwrap();
    let flat_snapshot = AdmittedFreeSnapshot::flat(&free);
    let err =
        with_allocation_limit(64, || ManagerSections::from_snapshot(flat_snapshot)).unwrap_err();
    assert_allocation_failed(&err, 32);

    let err = with_allocation_limit(64, || {
        ManagerSections::for_kind(flat_snapshot, ManagerKind::Flat)
    })
    .unwrap_err();
    assert_allocation_failed(&err, 32);

    let err = with_allocation_limit(64, || {
        flat_snapshot.reusable_sections_with_raw([Extent::new(
            RelativeAddress::new(100_000),
            ByteLength::new(64),
        )
        .unwrap()])
    })
    .err()
    .unwrap();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );

    let paged_entries: Vec<_> = (1..=16u64)
        .map(|index| {
            (
                Some(ManagerKind::PagedSmallMetadata),
                Extent::new(
                    RelativeAddress::new(index * page_bytes + 64),
                    ByteLength::new(128),
                )
                .unwrap(),
            )
        })
        .collect();
    let paged = SessionSpace::from_persisted(
        Some(FileSpaceStrategy::Page),
        ByteLength::new(1),
        page,
        paged_entries,
    )
    .unwrap();
    let sections = paged.paged_sections().unwrap().unwrap();
    let err = with_allocation_limit(64, || ManagerSections::paged(&sections, page)).unwrap_err();
    assert!(
        matches!(err, FormatError::AllocationFailed { .. }),
        "{err:?}"
    );
}

#[test]
fn prepare_append_allocation_preserves_state_on_oom() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append_oom.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder
        .create_dataset("values")
        .with_data::<i32>(&[10, 20, 30, 40])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    for group_index in 0..16u32 {
        let group_name = alloc::format!("g{group_index}");
        let group = builder.create_group(&group_name);
        for item_index in 0..24u32 {
            let item_name = alloc::format!("d{item_index}");
            group
                .create_dataset(&item_name)
                .with_data::<u8>(&[0x5Au8; 16]);
        }
    }
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    for group_index in 0..16u32 {
        let group = file.group(&alloc::format!("g{group_index}")).unwrap();
        for item_index in (0..24u32).step_by(2) {
            group.delete(&alloc::format!("d{item_index}")).unwrap();
        }
    }
    file.commit().unwrap();
    file.close().unwrap();

    let inspected = File::open(&path).unwrap();
    let free_count = inspected
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .sections()
        .count();
    drop(inspected);
    assert!(
        (257..450).contains(&free_count),
        "expected 257..450 persisted free sections, got {free_count}"
    );

    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    dataset.append(&[50i32, 60, 70, 80]).unwrap();
    drop(dataset);
    for seed in 0..4u32 {
        file.root()
            .create_dataset(&alloc::format!("agg_seed_{seed}"), |dataset| {
                dataset.with_data::<u8>(&[7u8; 1_500]);
                dataset.set_attr("pad", AttrValue::U8Array(vec![0xA5u8; 1_500]));
            })
            .unwrap();
    }
    file.commit().unwrap();

    let mut dataset = file.dataset("values").unwrap();
    let before_size = file.file_size();

    let snapshot_limit = (free_count - 20) * size_of::<Extent>();
    let snapshot_err =
        with_allocation_limit(snapshot_limit, || dataset.append(&[90i32, 100, 110, 120]))
            .unwrap_err();
    let Error::Format(FormatError::AllocationFailed { values, .. }) = snapshot_err else {
        panic!("expected FormatError::AllocationFailed, got {snapshot_err:?}");
    };
    assert!(
        (free_count - 20..=free_count + 4).contains(&values),
        "expected append_snapshot allocation near {free_count}, got {values}"
    );
    assert_eq!(file.file_size(), before_size);
    assert_eq!(dataset.shape().unwrap(), [8]);
    assert_eq!(
        dataset.read::<i32>().unwrap(),
        [10, 20, 30, 40, 50, 60, 70, 80]
    );

    let record_freed_limit = (free_count + 8) * size_of::<Extent>();
    assert!(record_freed_limit < free_count.next_power_of_two() * size_of::<Extent>());
    for _ in 0..2 {
        let record_err = with_allocation_limit(record_freed_limit, || {
            dataset.append(&[90i32, 100, 110, 120])
        })
        .unwrap_err();
        let Error::Format(FormatError::AllocationFailed { values, .. }) = record_err else {
            panic!("expected FormatError::AllocationFailed, got {record_err:?}");
        };
        assert_eq!(values, 257);
        assert_eq!(file.file_size(), before_size);
        assert_eq!(dataset.shape().unwrap(), [8]);
        assert_eq!(
            dataset.read::<i32>().unwrap(),
            [10, 20, 30, 40, 50, 60, 70, 80]
        );
    }

    dataset.append(&[90i32, 100, 110, 120]).unwrap();
    drop(dataset);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let reopened_values = reopened.dataset("values").unwrap();
    assert_eq!(
        reopened_values.read::<i32>().unwrap(),
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    );
    assert_eq!(
        reopened
            .dataset("agg_seed_3")
            .unwrap()
            .read::<u8>()
            .unwrap(),
        [7u8; 1_500]
    );
    let final_free = reopened.persisted_free_sections().unwrap().unwrap();
    let chunks = reopened_values.chunks().unwrap();
    assert_eq!(chunks.len(), 3);
    for chunk in &chunks {
        let chunk_start = chunk.address().get();
        let chunk_end = chunk_start + chunk.storage_size();
        for section in final_free.sections() {
            assert!(
                section.address().get() >= chunk_end || chunk_start >= section.end_address().get(),
                "free section {section:?} overlaps chunk {chunk:?}"
            );
        }
    }
    drop(reopened_values);
    drop(reopened);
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
