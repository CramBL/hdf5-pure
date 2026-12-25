//! The File Space Info messages the writers write, with and without persisted free space.

use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::FileSpaceInfoVersion1Fields;
use hdf5_pure_core::DecodedRelativeAddress;
pub use hdf5_pure_core::FileSpaceInfo;
pub use hdf5_pure_core::FileSpacePageSize;
pub use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
pub use hdf5_pure_format::__private::DEFAULT_THRESHOLD;
pub use hdf5_pure_format::__private::NUM_FILE_FSM_MANAGERS;
use hdf5_pure_format::__private::SECTION_CLASS_LARGE;
use hdf5_pure_format::__private::SECTION_CLASS_SIMPLE;
use hdf5_pure_format::__private::SECTION_CLASS_SMALL;
use hdf5_pure_space::__private::ManagerKind;

/// Returns a non-persisting message with an undefined end-of-allocation marker.
///
/// The message has no manager slots.
pub fn non_persistent(
    _offsets: OffsetWidth,
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist: false,
        threshold: threshold.get(),
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: Vec::new(),
    }
    .build()
}

/// Returns a persisting message with an undefined end-of-allocation address and undefined manager
/// slots for a newly initialized file before free space is allocated.
pub fn persistent_placeholder(
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist: true,
        threshold: threshold.get(),
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    }
    .build()
}

/// Returns a persisting message with no free-space managers that records `eoa_pre_fsm` as the
/// end of allocation.
///
/// The persist flag is set, and every manager address is undefined.
/// `FileBuilder` writes this form for a new
/// [`FileSpaceStrategy::FsmAggr`] file with no reusable free sections. The editor
/// writes it for a persisting commit with no free space to record, using the EOA it publishes.
/// libhdf5
/// reads `eoa_pre_fsm` into `eoa_fsm_fsalloc`, and an assertion-enabled build aborts in
/// `H5F__super_read` (`H5Fsuper.c`, HDF5 1.14.6) on a persisting file whose `eoa_pre_fsm` is
/// undefined (issue #178).
pub fn persistent_empty(
    _offsets: OffsetWidth,
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
    eoa_pre_fsm: RelativeAddress,
) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist: true,
        threshold: threshold.get(),
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(eoa_pre_fsm),
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    }
    .build()
}

/// Returns a persisting message with one manager at `manager_addr` in the DRAW slot.
///
/// The other manager addresses are undefined. The caller passes the final stored end of
/// allocation as `eoa_pre_fsm`, including the complete manager storage. The writer and editor
/// call this constructor for a nonempty flat free list.
pub fn persistent_single_manager(
    _offsets: OffsetWidth,
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
    manager_addr: RelativeAddress,
    eoa_pre_fsm: RelativeAddress,
) -> FileSpaceInfo {
    let mut manager_addrs = vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS];
    manager_addrs[manager_wire(ManagerKind::Flat).0] =
        DecodedRelativeAddress::Defined(manager_addr);
    FileSpaceInfoFields {
        strategy,
        persist: true,
        threshold: threshold.get(),
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(eoa_pre_fsm),
        }),
        manager_addrs,
    }
    .build()
}

/// Returns a persisting message with per-page-type manager addresses.
///
/// `slots[k]` is the `FSHD` address of the manager for
/// page type `k + 1` (or undefined when that page type tracks no free space).
/// `eoa_pre_fsm` is the page-aligned end-of-allocation. This is the form the
/// paged writer emits: metadata free space lives in the SUPER manager
/// (`slots[0]`), small raw data in DRAW (`slots[2]`), and the trailing
/// fragments of large multi-page allocations in the generic-large manager
/// (`slots[6]`).
/// Inactive slots use [`DecodedRelativeAddress::Undefined`].
pub fn persistent_managers(
    strategy: FileSpaceStrategy,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
    slots: [DecodedRelativeAddress; NUM_FILE_FSM_MANAGERS],
    eoa_pre_fsm: RelativeAddress,
) -> FileSpaceInfo {
    let manager_addrs = slots.into_iter().collect();
    FileSpaceInfoFields {
        strategy,
        persist: true,
        threshold: threshold.get(),
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(eoa_pre_fsm),
        }),
        manager_addrs,
    }
    .build()
}

/// Returns the File Space Info slot and section class for `kind`.
// The writer writes flat sections in DRAW to preserve unused space through native raw appends.
// The C library persists non-self-referential managers in `H5MF_settle_raw_data_fsm`
// (`H5MF.c`, HDF5 2.2.0).
pub fn manager_wire(kind: ManagerKind) -> (usize, u8) {
    match kind {
        ManagerKind::Flat => (DRAW_MANAGER_SLOT, SECTION_CLASS_SIMPLE),
        ManagerKind::PagedLargeGeneric => (6, SECTION_CLASS_LARGE),
        ManagerKind::PagedSmallMetadata => (0, SECTION_CLASS_SMALL),
        ManagerKind::PagedSmallRaw => (DRAW_MANAGER_SLOT, SECTION_CLASS_SMALL),
    }
}

/// The zero-based slot for the small DRAW manager in a version 1 File Space Info message.
///
/// Defined in "The File Space Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
const DRAW_MANAGER_SLOT: usize = 2;

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_format::__private::{DecodeFrame as _, Encode as _, write};
    use rstest::rstest;

    use super::*;

    const WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };

    #[rstest]
    #[case::free_space_manager(FileSpaceStrategy::FsmAggr)]
    #[case::page(FileSpaceStrategy::Page)]
    #[case::aggregators(FileSpaceStrategy::Aggr)]
    #[case::none(FileSpaceStrategy::None)]
    fn non_persistent_roundtrip_29_bytes(#[case] strategy: FileSpaceStrategy) {
        let info = non_persistent(
            OffsetWidth::Eight,
            strategy,
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        let bytes = write::FileSpaceInfo::new(WIDTHS, &info)
            .unwrap()
            .to_bytes()
            .unwrap();
        assert_eq!(bytes.len(), 29, "non-persistent message is 29 bytes");
        let parsed = FileSpaceInfo::decode_frame(&bytes, WIDTHS).unwrap();
        assert_eq!(parsed, info);
        assert_eq!(
            parsed.eoa_pre_fsm(),
            Some(DecodedRelativeAddress::Undefined)
        );
        assert!(parsed.manager_addrs().is_empty());
    }

    #[test]
    fn matches_c_library_none_bytes() {
        // Exact bytes libhdf5 (HDF5 1.14.6) wrote for strategy
        // NONE, captured via tmp/probe_fsinfo.py.
        let expected = [
            0x01u8, 0x03, 0x00, // version=1, strategy=NONE(3), persist=0
            0x01, 0, 0, 0, 0, 0, 0, 0, // threshold=1
            0x00, 0x10, 0, 0, 0, 0, 0, 0, // page_size=4096
            0x00, 0x00, // page end meta threshold
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // end of allocation, undefined
        ];
        let info = non_persistent(
            OffsetWidth::Eight,
            FileSpaceStrategy::None,
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );
        assert_eq!(
            write::FileSpaceInfo::new(WIDTHS, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
            expected
        );
    }

    #[test]
    fn persistent_managers_roundtrips_multiple_slots() {
        // The paged writer's form: SUPER (slot 0), DRAW (slot 2), and the
        // generic-large manager (slot 6) defined, the rest undefined.
        let mut slots = [u64::MAX; NUM_FILE_FSM_MANAGERS];
        slots[0] = 841;
        slots[2] = 18384;
        slots[6] = 806;
        let info = persistent_managers(
            FileSpaceStrategy::Page,
            ByteLength::new(0),
            FileSpacePageSize::try_from(16384).unwrap(),
            slots.map(|address| {
                if address == u64::MAX {
                    DecodedRelativeAddress::Undefined
                } else {
                    DecodedRelativeAddress::Defined(RelativeAddress::new(address))
                }
            }),
            RelativeAddress::new(65536),
        );
        assert!(info.persist());
        assert_eq!(
            info.eoa_pre_fsm(),
            Some(DecodedRelativeAddress::Defined(RelativeAddress::new(65536)))
        );
        let bytes = write::FileSpaceInfo::new(WIDTHS, &info)
            .unwrap()
            .to_bytes()
            .unwrap();
        // 29-byte head + 12 * 8 manager slots.
        assert_eq!(bytes.len(), 29 + NUM_FILE_FSM_MANAGERS * 8);
        let parsed = FileSpaceInfo::decode_frame(&bytes, WIDTHS).unwrap();
        assert_eq!(parsed, info);
        assert_eq!(
            parsed.manager_addrs()[0],
            DecodedRelativeAddress::Defined(RelativeAddress::new(841))
        );
        assert_eq!(
            parsed.manager_addrs()[2],
            DecodedRelativeAddress::Defined(RelativeAddress::new(18384))
        );
        assert_eq!(
            parsed.manager_addrs()[6],
            DecodedRelativeAddress::Defined(RelativeAddress::new(806))
        );
        assert_eq!(parsed.manager_addrs()[1], DecodedRelativeAddress::Undefined);
    }

    #[rstest]
    #[case::two(OffsetWidth::Two)]
    #[case::four(OffsetWidth::Four)]
    #[case::eight(OffsetWidth::Eight)]
    fn a_single_manager_message_leaves_its_other_slots_undefined_at_the_offset_width(
        #[case] offsets: OffsetWidth,
    ) {
        let info = persistent_single_manager(
            offsets,
            FileSpaceStrategy::FsmAggr,
            ByteLength::new(DEFAULT_THRESHOLD),
            FileSpacePageSize::DEFAULT,
            RelativeAddress::new(0x0a48),
            RelativeAddress::new(0x0a48),
        );

        assert_eq!(
            info.manager_addrs(),
            [
                vec![DecodedRelativeAddress::Undefined; 2],
                vec![DecodedRelativeAddress::Defined(RelativeAddress::new(
                    0x0a48
                ))],
                vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS - 3]
            ]
            .concat()
        );
    }

    #[rstest]
    #[case::two(OffsetWidth::Two)]
    #[case::four(OffsetWidth::Four)]
    #[case::eight(OffsetWidth::Eight)]
    fn an_empty_message_records_its_managers_undefined_at_the_offset_width(
        #[case] offsets: OffsetWidth,
    ) {
        let info = persistent_empty(
            offsets,
            FileSpaceStrategy::FsmAggr,
            ByteLength::new(DEFAULT_THRESHOLD),
            FileSpacePageSize::DEFAULT,
            RelativeAddress::new(0x0a48),
        );

        assert_eq!(
            (info.eoa_pre_fsm(), info.manager_addrs()),
            (
                Some(DecodedRelativeAddress::Defined(RelativeAddress::new(
                    0x0a48
                ))),
                vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS].as_slice()
            )
        );
    }
}
