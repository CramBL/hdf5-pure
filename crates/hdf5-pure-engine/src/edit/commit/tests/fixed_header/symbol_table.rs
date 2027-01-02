use alloc::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hdf5_pure_core::__private::{FileRange, PHYSICAL_SECTOR_SIZE};
use hdf5_pure_core::{
    AttrValue, CharacterSet, Dataspace, Datatype, MessageType, OffsetWidth, PhysicalAddress,
    RelativeAddress, SuperblockVersion,
};
use hdf5_pure_format::__private::{
    Encode as _, FormatWidths, LinkInfoMessage, MessageFlags, ObjectHeaderV1RootBlock,
    SymbolTableEntry, write,
};
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::disk_log::{self, DiskOp, IoEvent};
use test_util::image::Image;
use test_util::local_heap::Segment as LocalHeapSegment;
use test_util::object_header::v1 as v1_header;
use test_util::object_header::v2 as v2_header;
use test_util::object_header::{Message, MessageType as RecordType};
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util::superblock::v0 as v0_superblock;
use test_util::superblock::v2 as v2_superblock;
use test_util::symbol_table;
use test_util::widths::Widths;

use super::support;
use crate::attribute_request::AttributeName;
use crate::edit::WriteEngine;
use crate::edit::object_header::{self, OhRegion};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{File, SyncPolicy};

const WIDTHS: FormatWidths = FormatWidths::EIGHT;

#[derive(Clone, Copy)]
struct SymbolTableLayout {
    heap_data: FileRange,
    heap_header: FileRange,
    snod: Option<FileRange>,
    btree: FileRange,
    btree_addr: u64,
    heap_addr: u64,
    first_entry_tail: Option<FileRange>,
}

impl SymbolTableLayout {
    fn all_spans(self) -> Vec<FileRange> {
        let mut out = vec![self.heap_data, self.heap_header, self.btree];
        if let Some(snod) = self.snod {
            out.push(snod);
        }
        out
    }

    fn body_bytes(self, widths: Widths) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 * widths.offset);
        match widths.offset {
            2 => {
                out.extend_from_slice(&(self.btree_addr as u16).to_le_bytes());
                out.extend_from_slice(&(self.heap_addr as u16).to_le_bytes());
            }
            4 => {
                out.extend_from_slice(&(self.btree_addr as u32).to_le_bytes());
                out.extend_from_slice(&(self.heap_addr as u32).to_le_bytes());
            }
            8 => {
                out.extend_from_slice(&self.btree_addr.to_le_bytes());
                out.extend_from_slice(&self.heap_addr.to_le_bytes());
            }
            other => panic!("unexpected offset width {other}"),
        }
        out
    }

    fn scratch_pad(self, widths: Widths) -> [u8; 16] {
        let body = self.body_bytes(widths);
        let mut pad = [0u8; 16];
        pad[..body.len()].copy_from_slice(&body);
        pad
    }
}

enum SymEntrySpec<'a> {
    Hard {
        name: &'a str,
        addr: u64,
        cached_stab: Option<[u8; 16]>,
    },
    Soft {
        name: &'a str,
        target: &'a str,
    },
}

impl<'a> SymEntrySpec<'a> {
    fn name(&self) -> &'a str {
        match *self {
            Self::Hard { name, .. } | Self::Soft { name, .. } => name,
        }
    }
}

fn append_symbol_table_with_snod_at(
    image: &mut Image,
    widths: Widths,
    entries: &[SymEntrySpec<'_>],
    snod_alignment_offset: Option<usize>,
) -> SymbolTableLayout {
    for pair in entries.windows(2) {
        assert!(
            pair[0].name() < pair[1].name(),
            "symbol table entries must be sorted by name: {:?} before {:?}",
            pair[0].name(),
            pair[1].name(),
        );
    }
    let mut names = vec![""];
    for entry in entries {
        match *entry {
            SymEntrySpec::Hard { name, .. } => names.push(name),
            SymEntrySpec::Soft { name, target } => {
                names.push(name);
                names.push(target);
            }
        }
    }
    let mut heap_segment = LocalHeapSegment::of_names(0, &names);
    heap_segment
        .bytes
        .resize(heap_segment.bytes.len().next_multiple_of(8), 0);
    let heap_data_addr = image.append_aligned(&heap_segment.bytes, 8) as u64;
    heap_segment.at = heap_data_addr;
    let heap_data = FileRange::new(
        PhysicalAddress::new(heap_data_addr),
        heap_segment.bytes.len() as u64,
    )
    .unwrap();

    let heap_header_bytes = heap_segment.header(widths);
    let heap_addr = image.append_aligned(&heap_header_bytes, 8) as u64;
    let heap_header = FileRange::new(
        PhysicalAddress::new(heap_addr),
        heap_header_bytes.len() as u64,
    )
    .unwrap();

    let undefined = u64::MAX >> (64 - 8 * widths.offset);
    let mut name_index = 1usize;
    let mut snod_entries = Vec::with_capacity(entries.len());
    let mut last_name_offset = 0u64;
    for entry in entries {
        let name_offset = heap_segment.offset_of(name_index);
        last_name_offset = name_offset;
        name_index += 1;
        match *entry {
            SymEntrySpec::Hard {
                addr, cached_stab, ..
            } => {
                let mut raw = symbol_table::Entry::new(name_offset, addr);
                if let Some(pad) = cached_stab {
                    raw.cache_type = 1;
                    raw.scratch_pad = pad;
                }
                snod_entries.push(raw);
            }
            SymEntrySpec::Soft { .. } => {
                let target_offset = heap_segment.offset_of(name_index);
                name_index += 1;
                let mut pad = [0u8; 16];
                pad[..4].copy_from_slice(&(target_offset as u32).to_le_bytes());
                snod_entries.push(symbol_table::Entry {
                    link_name_offset: name_offset,
                    header_address: undefined,
                    cache_type: symbol_table::SYMBOLIC_LINK,
                    scratch_pad: pad,
                });
            }
        }
    }

    let (snod, first_entry_tail, tree_bytes) = if snod_entries.is_empty() {
        let tree = btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0], &[], widths);
        (None, None, tree)
    } else {
        let snod_bytes = symbol_table::node(&snod_entries, widths);
        let addr = match snod_alignment_offset {
            Some(target) => {
                assert!(
                    image.as_bytes().len() <= target,
                    "image len {} already past requested SNOD offset {target}",
                    image.as_bytes().len()
                );
                let pad = target - image.as_bytes().len();
                image.append(&vec![0u8; pad]);
                image.append(&snod_bytes) as u64
            }
            None => image.append_aligned(&snod_bytes, 8) as u64,
        };
        let snod_range =
            FileRange::new(PhysicalAddress::new(addr), snod_bytes.len() as u64).unwrap();
        let tail_start = addr
            + symbol_table::NODE_PREFIX as u64
            + symbol_table::Entry::cache_type_at(widths) as u64;
        let tail_range = FileRange::new(
            PhysicalAddress::new(tail_start),
            SymbolTableEntry::TAIL_LEN as u64,
        )
        .unwrap();
        let tree = btree_v1::node_with_group_keys(
            btree_v1::NodeType::GROUP,
            0,
            &[0, last_name_offset],
            &[addr],
            widths,
        );
        (Some(snod_range), Some(tail_range), tree)
    };
    let btree_addr = image.append_aligned(&tree_bytes, 8) as u64;
    let btree = FileRange::new(PhysicalAddress::new(btree_addr), tree_bytes.len() as u64).unwrap();

    SymbolTableLayout {
        heap_data,
        heap_header,
        snod,
        btree,
        btree_addr,
        heap_addr,
        first_entry_tail,
    }
}

fn append_symbol_table(
    image: &mut Image,
    widths: Widths,
    entries: &[SymEntrySpec<'_>],
) -> SymbolTableLayout {
    append_symbol_table_with_snod_at(image, widths, entries, None)
}

fn datatype_i32_le_bytes(offsets: OffsetWidth) -> Vec<u8> {
    write::Datatype::new(&Datatype::i32(), offsets)
        .unwrap()
        .to_bytes()
}

fn dataspace_bytes(dims: &[u64], widths: FormatWidths) -> Vec<u8> {
    let ds = Dataspace::simple(dims.to_vec(), None).unwrap();
    let msg = write::Dataspace::new(&ds, widths.lengths).unwrap();
    let mut out = vec![0u8; msg.encoded_len()];
    msg.encode_into(&mut out).unwrap();
    out
}

fn contiguous_layout_bytes(addr: u64, size: u64, widths: FormatWidths) -> Vec<u8> {
    let layout = write::DataLayout::contiguous(
        hdf5_pure_format::__private::LayoutVersion::Three,
        (size > 0).then_some(RelativeAddress::new(addr)),
        size,
        widths,
    )
    .unwrap();
    let mut out = vec![0u8; layout.encoded_len()];
    layout.encode_into(&mut out).unwrap();
    out
}

fn attr_bytes(name: &str, value: &AttrValue, widths: FormatWidths) -> Vec<u8> {
    let message = AttributeName::try_from(name)
        .unwrap()
        .build_value(value)
        .unwrap();
    write::AttributeBody::new(&message, widths)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn build_v1_root_block_bytes(
    widths: FormatWidths,
    reference_count: u32,
    chunk_len: u64,
    messages: &[(MessageType, &[u8])],
) -> Vec<u8> {
    let mut region = OhRegion::empty_v1(widths);
    for &(msg_type, body) in messages {
        region
            .push_raw_record(msg_type, MessageFlags::NONE, 0, body)
            .unwrap();
    }
    ObjectHeaderV1RootBlock::new(reference_count, chunk_len, &region)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn append_v1_i32_dataset(
    image: &mut Image,
    widths: FormatWidths,
    reference_count: u32,
    values: &[i32],
    chunk_len: u64,
) -> (u64, FileRange, FileRange) {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_addr = image.append_aligned(&raw, 8) as u64;
    let data_range = FileRange::new(PhysicalAddress::new(data_addr), raw.len() as u64).unwrap();
    let dt = datatype_i32_le_bytes(widths.offsets);
    let ds = dataspace_bytes(&[values.len() as u64], widths);
    let dl = contiguous_layout_bytes(data_addr, raw.len() as u64, widths);
    let header_bytes = build_v1_root_block_bytes(
        widths,
        reference_count,
        chunk_len,
        &[
            (MessageType::DATATYPE, &dt),
            (MessageType::DATASPACE, &ds),
            (MessageType::DATA_LAYOUT, &dl),
        ],
    );
    let header_addr = image.append_aligned(&header_bytes, 512) as u64;
    let header_range =
        FileRange::new(PhysicalAddress::new(header_addr), header_bytes.len() as u64).unwrap();
    (header_addr, header_range, data_range)
}

fn write_v0_or_v1_superblock(
    path: &Path,
    mut image: Image,
    version: SuperblockVersion,
    widths: Widths,
    root_addr: u64,
    root_cached_stab: Option<[u8; 16]>,
) -> FileRange {
    let eof = image.as_bytes().len() as u64;
    let mut builder = v0_superblock::Superblock::new(widths)
        .root_group(0, root_addr)
        .eof_address(eof);
    if version == SuperblockVersion::One {
        builder = builder.version_1();
    }
    let mut sb = builder.build();
    let fields = v0_superblock::Fields::read(&sb, 0);
    let cache_type_offset = fields.root_header_address_at + widths.offset;
    if let Some(pad) = root_cached_stab {
        sb[cache_type_offset..cache_type_offset + 4].copy_from_slice(&1u32.to_le_bytes());
        sb[cache_type_offset + 8..cache_type_offset + 24].copy_from_slice(&pad);
    }
    image.place(0, &sb);
    fs::write(path, image.build()).unwrap();
    FileRange::new(
        PhysicalAddress::new(cache_type_offset as u64),
        SymbolTableEntry::TAIL_LEN as u64,
    )
    .unwrap()
}

fn extent_is_reusable(engine: &WriteEngine, range: FileRange) -> bool {
    let stored = engine
        .context
        .address_map()
        .to_stored(range.start())
        .unwrap();
    let end = stored.get() + range.length();
    engine
        .space
        .reusable_sections()
        .any(|section| section.start().get() <= stored.get() && end <= section.end().get())
}

fn open_always_unbuffered(path: &Path) -> WriteEngine {
    support::open_engine(
        path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    )
}

#[rstest]
#[case::v0_superblock(SuperblockVersion::Zero)]
#[case::v1_superblock(SuperblockVersion::One)]
fn root_symbol_table_conversion_clears_superblock_scratch_pad_before_switch_reclaims_storage_and_survives_power_loss(
    #[case] version: SuperblockVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("root_stab_{version:?}.h5"));
    let mut image = Image::new();
    let placeholder = if version == SuperblockVersion::One {
        v0_superblock::Superblock::new(Widths::EIGHT)
            .version_1()
            .build()
    } else {
        v0_superblock::Superblock::new(Widths::EIGHT).build()
    };
    image.append(&vec![0u8; placeholder.len()]);

    let (keep_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[10, 20], 128);
    let (replace_addr, old_replace_hdr, old_replace_data) =
        append_v1_i32_dataset(&mut image, WIDTHS, 1, &[30, 40], 128);
    let (delete_addr, old_delete_hdr, old_delete_data) =
        append_v1_i32_dataset(&mut image, WIDTHS, 1, &[50, 60], 128);

    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[
            SymEntrySpec::Soft {
                name: "alias",
                target: "keep",
            },
            SymEntrySpec::Hard {
                name: "keep",
                addr: keep_addr,
                cached_stab: None,
            },
            SymEntrySpec::Hard {
                name: "remove",
                addr: delete_addr,
                cached_stab: None,
            },
            SymEntrySpec::Hard {
                name: "replace",
                addr: replace_addr,
                cached_stab: None,
            },
        ],
    );
    let sym_body = root_stab.body_bytes(Widths::EIGHT);
    let root_attr = attr_bytes("root_tag", &AttrValue::I32(99), WIDTHS);
    let root_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        128,
        &[
            (MessageType::SYMBOL_TABLE, &sym_body),
            (MessageType::ATTRIBUTE, &root_attr),
        ],
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    let tail_range = write_v0_or_v1_superblock(
        &path,
        image,
        version,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut added = DatasetBuilder::new("added");
    added.with_data::<i32>(&[100, 200]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("added").unwrap(), added)
        .unwrap();
    let mut replacement = DatasetBuilder::new("replace");
    replacement.with_data::<i32>(&[300, 400]);
    engine
        .delete(&ObjectPathBuf::parse("replace").unwrap())
        .unwrap();
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("replace").unwrap(), replacement)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("remove").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    for span in root_stab.all_spans() {
        assert!(
            extent_is_reusable(&engine, span),
            "retired root symbol-table span {span:?} was not reclaimed"
        );
    }
    for span in [
        old_replace_hdr,
        old_replace_data,
        old_delete_hdr,
        old_delete_data,
    ] {
        assert!(
            extent_is_reusable(&engine, span),
            "replaced or deleted child span {span:?} was not reclaimed"
        );
    }

    let clear_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write {
                    offset,
                    written: 24,
                    operation: Some(op),
                    ..
                } if *offset == tail_range.start().get()
                    && matches!(&recording.operations[*op], DiskOp::Write { bytes, .. } if bytes == &[0u8; 24])
            )
        })
        .expect("superblock scratch-pad clear write must be recorded");
    let switch_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write { offset, .. }
                    if *offset >= root_addr && *offset < root_addr + 128
            )
        })
        .expect("root header switch write must be recorded");
    assert!(
        clear_pos < switch_pos,
        "superblock scratch-pad clear ({clear_pos}) must precede root switch ({switch_pos})"
    );
    assert!(
        recording.events[clear_pos + 1..switch_pos]
            .iter()
            .any(|event| matches!(event, IoEvent::Synchronize { .. })),
        "a barrier must separate superblock scratch-pad clear from root header switch"
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let final_bytes = fs::read(&path).unwrap();
    let tail_start = tail_range.start().get() as usize;
    assert_eq!(&final_bytes[tail_start..tail_start + 24], &[0u8; 24]);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let keep = f
            .dataset("keep")
            .and_then(|d| d.read::<i32>())
            .map_err(|error| format!("keep failed: {error:?}"))?;
        if keep != [10, 20] {
            return Err(format!("unexpected keep values: {keep:?}"));
        }
        let tag = f
            .root()
            .attrs()
            .and_then(crate::reader::collect_attrs)
            .map_err(|error| format!("root attrs failed: {error:?}"))?
            .get("root_tag")
            .cloned();
        if tag != Some(AttrValue::I32(99)) {
            return Err(format!("root_tag lost: {tag:?}"));
        }
        let replace = f
            .dataset("replace")
            .and_then(|d| d.read::<i32>())
            .map_err(|error| format!("replace failed: {error:?}"))?;
        let added_vals = match f.dataset("added") {
            Ok(ds) => Some(
                ds.read::<i32>()
                    .map_err(|error| format!("added failed: {error:?}"))?,
            ),
            Err(Error::Format(FormatError::PathNotFound(_))) => None,
            Err(error) => return Err(format!("added lookup failed: {error:?}")),
        };
        let removed_vals = match f.dataset("remove") {
            Ok(ds) => Some(
                ds.read::<i32>()
                    .map_err(|error| format!("remove failed: {error:?}"))?,
            ),
            Err(Error::Format(FormatError::PathNotFound(_))) => None,
            Err(error) => return Err(format!("remove lookup failed: {error:?}")),
        };
        if replace == [30, 40] && added_vals.is_none() && removed_vals.as_deref() == Some(&[50, 60])
        {
            observed.insert("old");
            Ok(())
        } else if replace == [300, 400]
            && added_vals.as_deref() == Some(&[100, 200])
            && removed_vals.is_none()
        {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!(
                "inconsistent state: replace={replace:?}, added={added_vals:?}, \
                 removed={removed_vals:?}"
            ))
        }
    });
    report.assert_clean("root-symbol-table-conversion");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        [10, 20]
    );
    assert_eq!(
        reopened.dataset("replace").unwrap().read::<i32>().unwrap(),
        [300, 400]
    );
    assert_eq!(
        reopened.dataset("added").unwrap().read::<i32>().unwrap(),
        [100, 200]
    );
    assert_eq!(
        reopened.dataset("alias").unwrap().read::<i32>().unwrap(),
        [10, 20]
    );
    assert!(matches!(
        reopened.dataset("remove"),
        Err(Error::Format(FormatError::PathNotFound(_)))
    ));
    reopened.close().unwrap();
}

#[test]
fn root_symbol_table_conversion_to_dense_links_stays_fixed_and_reclaims_old_storage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("root_stab_dense.h5");
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (d0_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[0], 128);
    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "d00",
            addr: d0_addr,
            cached_stab: None,
        }],
    );
    let sym_body = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 40, &[(MessageType::SYMBOL_TABLE, &sym_body)]);
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    let tail_range = write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );

    let mut engine = open_always_unbuffered(&path);
    for idx in 1..=10_i32 {
        let name = format!("d{idx:02}");
        let mut ds = DatasetBuilder::new(&name);
        ds.with_data::<i32>(&[idx]);
        engine
            .stage_created_dataset(&ObjectPathBuf::parse(&name).unwrap(), ds)
            .unwrap();
    }
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    for span in root_stab.all_spans() {
        assert!(extent_is_reusable(&engine, span));
    }
    engine.close_session(false).unwrap();
    drop(engine);

    let disk = fs::read(&path).unwrap();
    let tail_start = tail_range.start().get() as usize;
    assert_eq!(&disk[tail_start..tail_start + 24], &[0u8; 24]);

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    for idx in 0..=10_i32 {
        let name = format!("d{idx:02}");
        assert_eq!(
            reopened.dataset(&name).unwrap().read::<i32>().unwrap(),
            [idx]
        );
    }
    reopened.close().unwrap();
}

#[test]
fn undersized_32_byte_v1_root_symbol_table_relocates_once_clears_superblock_tail_and_survives_power_loss()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("undersized_v1_root_stab.h5");
    let widths = Widths::new(4, 8);
    let fmt_widths = FormatWidths::from_sizes(4, 8).unwrap();
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(widths).build().len();
    image.append(&vec![0u8; sb_len]);

    let (d_addr, _, _) = append_v1_i32_dataset(&mut image, fmt_widths, 1, &[7, 8], 128);
    let root_stab = append_symbol_table(
        &mut image,
        widths,
        &[SymEntrySpec::Hard {
            name: "existing",
            addr: d_addr,
            cached_stab: None,
        }],
    );
    let sym_body = root_stab.body_bytes(widths);
    let root_v1 = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(RecordType::SYMBOL_TABLE, &sym_body))
        .build();
    assert_eq!(root_v1.len(), 32);
    let old_root_addr = image.append_aligned(&root_v1, 8) as u64;
    let old_root_range =
        FileRange::new(PhysicalAddress::new(old_root_addr), root_v1.len() as u64).unwrap();
    let tail_range = write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        widths,
        old_root_addr,
        Some(root_stab.scratch_pad(widths)),
    );
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut added = DatasetBuilder::new("added");
    added.with_data::<i32>(&[42]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("added").unwrap(), added)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    let new_root_addr = engine.context.superblock().root_group_address().get();
    assert_ne!(new_root_addr, old_root_addr);
    assert!(extent_is_reusable(&engine, old_root_range));
    for span in root_stab.all_spans() {
        assert!(extent_is_reusable(&engine, span));
    }

    let mut second = DatasetBuilder::new("second");
    second.with_data::<i32>(&[99]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("second").unwrap(), second)
        .unwrap();
    engine.commit().unwrap();
    assert_eq!(
        engine.context.superblock().root_group_address().get(),
        new_root_addr
    );
    engine.close_session(false).unwrap();
    drop(engine);

    let disk = fs::read(&path).unwrap();
    let tail_start = tail_range.start().get() as usize;
    assert_eq!(&disk[tail_start..tail_start + 24], &[0u8; 24]);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let existing = f
            .dataset("existing")
            .and_then(|d| d.read::<i32>())
            .map_err(|error| format!("existing failed: {error:?}"))?;
        if existing != [7, 8] {
            return Err(format!("unexpected existing: {existing:?}"));
        }
        match f.dataset("added") {
            Ok(ds) => {
                let vals = ds
                    .read::<i32>()
                    .map_err(|error| format!("added failed: {error:?}"))?;
                if vals != [42] {
                    return Err(format!("unexpected added: {vals:?}"));
                }
                observed.insert("new");
                Ok(())
            }
            Err(Error::Format(FormatError::PathNotFound(_))) => {
                observed.insert("old");
                Ok(())
            }
            Err(other) => Err(format!("unexpected error for added: {other:?}")),
        }
    });
    report.assert_clean("undersized-v1-root-symbol-table");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.superblock().root_group_address().get(),
        new_root_addr
    );
    assert_eq!(
        reopened.dataset("existing").unwrap().read::<i32>().unwrap(),
        [7, 8]
    );
    assert_eq!(
        reopened.dataset("added").unwrap().read::<i32>().unwrap(),
        [42]
    );
    assert_eq!(
        reopened.dataset("second").unwrap().read::<i32>().unwrap(),
        [99]
    );
    reopened.close().unwrap();
}

#[rstest]
#[case::child_only_converts(false)]
#[case::parent_and_child_both_convert(true)]
fn nested_symbol_table_clears_parent_snod_scratch_pad_before_switch_and_survives_power_loss(
    #[case] convert_parent_too: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("nested_stab_{convert_parent_too}.h5"));
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (leaf_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[1, 2, 3], 128);
    let child_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "leaf",
            addr: leaf_addr,
            cached_stab: None,
        }],
    );
    let child_sym_body = child_stab.body_bytes(Widths::EIGHT);
    let child_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        40,
        &[(MessageType::SYMBOL_TABLE, &child_sym_body)],
    );
    let child_addr = image.append_aligned(&child_bytes, 512) as u64;

    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "sub",
            addr: child_addr,
            cached_stab: Some(child_stab.scratch_pad(Widths::EIGHT)),
        }],
    );
    let root_snod_tail = root_stab.first_entry_tail.unwrap();
    let root_sym_body = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        40,
        &[(MessageType::SYMBOL_TABLE, &root_sym_body)],
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    let sb_tail = write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut child_ds = DatasetBuilder::new("new_leaf");
    child_ds.with_data::<i32>(&[4, 5]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("sub/new_leaf").unwrap(), child_ds)
        .unwrap();
    if convert_parent_too {
        let mut root_ds = DatasetBuilder::new("top");
        root_ds.with_data::<i32>(&[9]);
        engine
            .stage_created_dataset(&ObjectPathBuf::parse("top").unwrap(), root_ds)
            .unwrap();
    }
    engine.plan_fixed_header_edits().unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();

    for span in child_stab.all_spans() {
        assert!(extent_is_reusable(&engine, span));
    }
    if convert_parent_too {
        for span in root_stab.all_spans() {
            assert!(extent_is_reusable(&engine, span));
        }
    }

    let snod_clear_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write {
                    offset,
                    written: 24,
                    operation: Some(op),
                    ..
                } if *offset == root_snod_tail.start().get()
                    && matches!(&recording.operations[*op], DiskOp::Write { bytes, .. } if bytes == &[0u8; 24])
            )
        })
        .expect("parent SNOD scratch-pad clear must be recorded");
    let child_switch_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write { offset, .. }
                    if *offset >= child_addr && *offset < child_addr + 40
            )
        })
        .expect("child continuation switch must be recorded");
    assert!(snod_clear_pos < child_switch_pos);
    assert!(
        recording.events[snod_clear_pos + 1..child_switch_pos]
            .iter()
            .any(|event| matches!(event, IoEvent::Synchronize { .. }))
    );

    engine.close_session(false).unwrap();
    drop(engine);

    let final_bytes = fs::read(&path).unwrap();
    let snod_tail_off = root_snod_tail.start().get() as usize;
    assert_eq!(&final_bytes[snod_tail_off..snod_tail_off + 24], &[0u8; 24]);
    let sb_tail_off = sb_tail.start().get() as usize;
    if convert_parent_too {
        assert_eq!(&final_bytes[sb_tail_off..sb_tail_off + 24], &[0u8; 24]);
    } else {
        assert_eq!(
            &final_bytes[sb_tail_off..sb_tail_off + 4],
            &1u32.to_le_bytes()
        );
    }

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let leaf = f
            .dataset("sub/leaf")
            .and_then(|d| d.read::<i32>())
            .map_err(|error| format!("sub/leaf failed: {error:?}"))?;
        if leaf != [1, 2, 3] {
            return Err(format!("unexpected sub/leaf: {leaf:?}"));
        }
        let new_leaf = match f.dataset("sub/new_leaf") {
            Ok(ds) => {
                let vals = ds
                    .read::<i32>()
                    .map_err(|error| format!("sub/new_leaf failed: {error:?}"))?;
                if vals != [4, 5] {
                    return Err(format!("unexpected sub/new_leaf: {vals:?}"));
                }
                true
            }
            Err(Error::Format(FormatError::PathNotFound(_))) => false,
            Err(error) => return Err(format!("sub/new_leaf lookup failed: {error:?}")),
        };
        if convert_parent_too {
            let top = match f.dataset("top") {
                Ok(ds) => {
                    let vals = ds
                        .read::<i32>()
                        .map_err(|error| format!("top failed: {error:?}"))?;
                    if vals != [9] {
                        return Err(format!("unexpected top: {vals:?}"));
                    }
                    true
                }
                Err(Error::Format(FormatError::PathNotFound(_))) => false,
                Err(error) => return Err(format!("top lookup failed: {error:?}")),
            };
            match (new_leaf, top) {
                (false, false) => {
                    observed.insert("old");
                }
                (true, true) => {
                    observed.insert("new");
                }
                (true, false) => {
                    observed.insert("child_only");
                }
                (false, true) => {
                    observed.insert("parent_only");
                }
            }
        } else if new_leaf {
            observed.insert("new");
        } else {
            observed.insert("old");
        }
        Ok(())
    });
    report.assert_clean("nested-symbol-table-conversion");
    assert!(
        observed.contains("old") && observed.contains("new"),
        "expected both pre-switch and post-switch states, observed {observed:?}"
    );

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    assert_eq!(
        reopened.group("sub").unwrap().header_address().unwrap(),
        child_addr
    );
    assert_eq!(
        reopened
            .dataset("sub/new_leaf")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [4, 5]
    );
    if convert_parent_too {
        assert_eq!(reopened.dataset("top").unwrap().read::<i32>().unwrap(), [9]);
    }
    reopened.close().unwrap();
}

#[rstest]
#[case::scratch_pad_straddles_sector_boundary(500)]
#[case::cache_type_straddles_sector_boundary(510)]
fn sector_straddling_snod_entry_clears_cache_type_then_barrier_then_scratch_pad_then_barrier_then_switch(
    #[case] target_tail_start: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("straddling_snod_{target_tail_start}.h5"));
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (leaf_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[11, 22], 128);
    let child_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "leaf",
            addr: leaf_addr,
            cached_stab: None,
        }],
    );
    let child_sym_body = child_stab.body_bytes(Widths::EIGHT);
    let child_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        40,
        &[(MessageType::SYMBOL_TABLE, &child_sym_body)],
    );
    let child_addr = image.append_aligned(&child_bytes, 512) as u64;

    let entry_tail_offset =
        symbol_table::NODE_PREFIX + symbol_table::Entry::cache_type_at(Widths::EIGHT);
    let snod_sector_base = ((image.as_bytes().len() + 256) / PHYSICAL_SECTOR_SIZE as usize + 1)
        * PHYSICAL_SECTOR_SIZE as usize;
    let exact_tail_start = snod_sector_base - (PHYSICAL_SECTOR_SIZE as usize - target_tail_start);
    let snod_start = exact_tail_start - entry_tail_offset;

    let root_stab = append_symbol_table_with_snod_at(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "sub",
            addr: child_addr,
            cached_stab: Some(child_stab.scratch_pad(Widths::EIGHT)),
        }],
        Some(snod_start),
    );
    let snod_tail = root_stab.first_entry_tail.unwrap();
    assert_eq!(snod_tail.start().get(), exact_tail_start as u64);
    assert!(
        !snod_tail.within_single_physical_sector(),
        "test fixture must straddle a 512-byte sector boundary: {snod_tail:?}"
    );

    let root_sym_body = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        40,
        &[(MessageType::SYMBOL_TABLE, &root_sym_body)],
    );
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );
    let base_bytes = fs::read(&path).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut added = DatasetBuilder::new("extra");
    added.with_data::<i32>(&[33, 44]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("sub/extra").unwrap(), added)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();

    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    let cache_type_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write {
                    offset,
                    written: 4,
                    operation: Some(op),
                    ..
                } if *offset == snod_tail.start().get()
                    && matches!(&recording.operations[*op], DiskOp::Write { bytes, .. } if bytes == &[0u8; 4])
            )
        })
        .expect("4-byte cache_type = 0 write must be recorded");
    let pad_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write {
                    offset,
                    written: 16,
                    operation: Some(op),
                    ..
                } if *offset == snod_tail.start().get() + 8
                    && matches!(&recording.operations[*op], DiskOp::Write { bytes, .. } if bytes == &[0u8; 16])
            )
        })
        .expect("16-byte scratch_pad = 0 write must be recorded");
    let switch_pos = recording
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                IoEvent::Write { offset, .. }
                    if *offset >= child_addr && *offset < child_addr + 40
            )
        })
        .expect("child continuation switch must be recorded");

    assert!(cache_type_pos < pad_pos);
    assert!(pad_pos < switch_pos);
    assert!(
        recording.events[cache_type_pos + 1..pad_pos]
            .iter()
            .any(|event| matches!(event, IoEvent::Synchronize { .. })),
        "a barrier must separate cache_type = 0 from scratch_pad = 0"
    );
    assert!(
        recording.events[pad_pos + 1..switch_pos]
            .iter()
            .any(|event| matches!(event, IoEvent::Synchronize { .. })),
        "a barrier must separate scratch_pad = 0 from child continuation switch"
    );

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        let f = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let leaf = f
            .dataset("sub/leaf")
            .and_then(|d| d.read::<i32>())
            .map_err(|error| format!("sub/leaf failed: {error:?}"))?;
        if leaf != [11, 22] {
            return Err(format!("unexpected sub/leaf: {leaf:?}"));
        }
        match f.dataset("sub/extra") {
            Ok(ds) => {
                let vals = ds
                    .read::<i32>()
                    .map_err(|error| format!("sub/extra failed: {error:?}"))?;
                if vals != [33, 44] {
                    return Err(format!("unexpected sub/extra: {vals:?}"));
                }
                observed.insert("new");
                Ok(())
            }
            Err(Error::Format(FormatError::PathNotFound(_))) => {
                observed.insert("old");
                Ok(())
            }
            Err(other) => Err(format!("unexpected error for sub/extra: {other:?}")),
        }
    });
    report.assert_clean("sector-straddling-snod-clear");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));
}

#[rstest]
#[case::multi_link_rc_two(2, "cannot convert a symbol-table group with multiple hard links")]
#[case::zero_stored_rc(0, "object header has a zero stored reference count")]
fn multi_link_or_zero_count_symbol_table_rejects_conversion_in_phase_zero_with_zero_writes(
    #[case] reference_count: u32,
    #[case] expected_reason: &str,
) {
    #[derive(Clone, Copy, Debug)]
    enum LinkOp {
        Add,
        Delete,
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir
        .path()
        .join(format!("multi_link_stab_{reference_count}.h5"));
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (leaf_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[1, 2], 128);
    let shared_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "leaf",
            addr: leaf_addr,
            cached_stab: None,
        }],
    );
    let shared_sym = shared_stab.body_bytes(Widths::EIGHT);
    let shared_bytes = build_v1_root_block_bytes(
        WIDTHS,
        reference_count,
        128,
        &[(MessageType::SYMBOL_TABLE, &shared_sym)],
    );
    let shared_addr = image.append_aligned(&shared_bytes, 512) as u64;

    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[
            SymEntrySpec::Hard {
                name: "g1",
                addr: shared_addr,
                cached_stab: None,
            },
            SymEntrySpec::Hard {
                name: "g2",
                addr: shared_addr,
                cached_stab: None,
            },
        ],
    );
    let root_sym = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 128, &[(MessageType::SYMBOL_TABLE, &root_sym)]);
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );
    let before = fs::read(&path).unwrap();

    for operation in [LinkOp::Add, LinkOp::Delete] {
        let mut engine = open_always_unbuffered(&path);
        match operation {
            LinkOp::Add => {
                let mut ds = DatasetBuilder::new("extra");
                ds.with_data::<i32>(&[7]);
                engine
                    .stage_created_dataset(&ObjectPathBuf::parse("g1/extra").unwrap(), ds)
                    .unwrap();
            }
            LinkOp::Delete => {
                engine
                    .delete(&ObjectPathBuf::parse("g1/leaf").unwrap())
                    .unwrap();
            }
        }
        disk_log::start();
        let err = engine.commit().unwrap_err();
        let recording = disk_log::finish();
        assert!(recording.events.is_empty(), "{recording:?}");
        let Error::EditUnsupported(reason) = err else {
            panic!("expected EditUnsupported for {operation:?}, got {err:?}");
        };
        assert_eq!(reason, expected_reason);
        engine.close_session(false).unwrap();
        drop(engine);
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    if reference_count == 2 {
        let mut engine = open_always_unbuffered(&path);
        engine
            .set_group_attr(
                &ObjectPathBuf::parse("g1").unwrap(),
                "note",
                AttrValue::I32(55),
            )
            .unwrap();
        engine.plan_fixed_header_edits().unwrap();
        engine.commit().unwrap();
        let chunks = object_header::read_header_chunks(
            &BytesSource::new(engine.image.disk_bytes().unwrap()),
            PhysicalAddress::new(shared_addr),
            engine.context.address_map(),
            WIDTHS,
        )
        .unwrap();
        assert!(chunks.has_symbol_table().unwrap());
        engine.close_session(false).unwrap();
        drop(engine);

        let reopened = File::open(&path).unwrap();
        assert_eq!(
            reopened.group("g1").unwrap().header_address().unwrap(),
            shared_addr
        );
        assert_eq!(
            crate::reader::attrs_map(reopened.group("g2").unwrap().attrs().unwrap())["note"],
            AttrValue::I32(55)
        );
        assert_eq!(
            reopened.dataset("g2/leaf").unwrap().read::<i32>().unwrap(),
            [1, 2]
        );
        reopened.close().unwrap();
    }
}

#[test]
fn symbol_table_reached_through_symbolic_link_rejects_conversion_in_phase_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("soft_link_stab.h5");
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (leaf_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[5], 128);
    let real_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "leaf",
            addr: leaf_addr,
            cached_stab: None,
        }],
    );
    let real_sym = real_stab.body_bytes(Widths::EIGHT);
    let real_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 128, &[(MessageType::SYMBOL_TABLE, &real_sym)]);
    let real_addr = image.append_aligned(&real_bytes, 512) as u64;

    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[
            SymEntrySpec::Soft {
                name: "alias",
                target: "/real",
            },
            SymEntrySpec::Hard {
                name: "real",
                addr: real_addr,
                cached_stab: Some(real_stab.scratch_pad(Widths::EIGHT)),
            },
        ],
    );
    let root_sym = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 128, &[(MessageType::SYMBOL_TABLE, &root_sym)]);
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );
    let before = fs::read(&path).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut ds = DatasetBuilder::new("extra");
    ds.with_data::<i32>(&[6]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("alias/extra").unwrap(), ds)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let recording = disk_log::finish();
    assert!(recording.events.is_empty(), "{recording:?}");
    let Error::Format(FormatError::PathNotFound(missing)) = err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "alias");
    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn deleting_symbol_table_subtree_reclaims_storage_decrements_surviving_hard_links_and_preserves_cycles()
 {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delete_stab_subtree.h5");
    let mut image = Image::new();
    let sb_len = v0_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (surviving_addr, surviving_hdr, surviving_data) =
        append_v1_i32_dataset(&mut image, WIDTHS, 2, &[101, 102], 128);
    let (diamond_addr, diamond_hdr, diamond_data) =
        append_v1_i32_dataset(&mut image, WIDTHS, 2, &[201, 202], 128);
    let (sibling_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[301], 128);

    let branch_a_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "shared",
            addr: diamond_addr,
            cached_stab: None,
        }],
    );
    let branch_a_sym = branch_a_stab.body_bytes(Widths::EIGHT);
    let branch_a_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        128,
        &[(MessageType::SYMBOL_TABLE, &branch_a_sym)],
    );
    let branch_a_addr = image.append_aligned(&branch_a_bytes, 512) as u64;
    let branch_a_hdr = FileRange::new(
        PhysicalAddress::new(branch_a_addr),
        branch_a_bytes.len() as u64,
    )
    .unwrap();

    let branch_b_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "shared",
            addr: diamond_addr,
            cached_stab: None,
        }],
    );
    let branch_b_sym = branch_b_stab.body_bytes(Widths::EIGHT);
    let branch_b_bytes = build_v1_root_block_bytes(
        WIDTHS,
        1,
        128,
        &[(MessageType::SYMBOL_TABLE, &branch_b_sym)],
    );
    let branch_b_addr = image.append_aligned(&branch_b_bytes, 512) as u64;
    let branch_b_hdr = FileRange::new(
        PhysicalAddress::new(branch_b_addr),
        branch_b_bytes.len() as u64,
    )
    .unwrap();

    let cycle_placeholder_addr = image.as_bytes().len().next_multiple_of(512) as u64;
    let pad = cycle_placeholder_addr as usize - image.as_bytes().len();
    image.append(&vec![0u8; pad]);
    image.append(&[0u8; 128]);
    let cycle_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "self_loop",
            addr: cycle_placeholder_addr,
            cached_stab: None,
        }],
    );
    let cycle_sym = cycle_stab.body_bytes(Widths::EIGHT);
    let cycle_bytes =
        build_v1_root_block_bytes(WIDTHS, 2, 128, &[(MessageType::SYMBOL_TABLE, &cycle_sym)]);
    image.place(cycle_placeholder_addr as usize, &cycle_bytes);
    let cycle_hdr = FileRange::new(
        PhysicalAddress::new(cycle_placeholder_addr),
        cycle_bytes.len() as u64,
    )
    .unwrap();

    let doomed_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[
            SymEntrySpec::Hard {
                name: "a",
                addr: branch_a_addr,
                cached_stab: Some(branch_a_stab.scratch_pad(Widths::EIGHT)),
            },
            SymEntrySpec::Hard {
                name: "b",
                addr: branch_b_addr,
                cached_stab: Some(branch_b_stab.scratch_pad(Widths::EIGHT)),
            },
            SymEntrySpec::Hard {
                name: "cycle",
                addr: cycle_placeholder_addr,
                cached_stab: None,
            },
            SymEntrySpec::Soft {
                name: "soft_to_sibling",
                target: "/sibling",
            },
            SymEntrySpec::Hard {
                name: "surviving_link",
                addr: surviving_addr,
                cached_stab: None,
            },
        ],
    );
    let doomed_sym = doomed_stab.body_bytes(Widths::EIGHT);
    let doomed_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 128, &[(MessageType::SYMBOL_TABLE, &doomed_sym)]);
    let doomed_addr = image.append_aligned(&doomed_bytes, 512) as u64;
    let doomed_hdr =
        FileRange::new(PhysicalAddress::new(doomed_addr), doomed_bytes.len() as u64).unwrap();

    let root_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[
            SymEntrySpec::Hard {
                name: "doomed",
                addr: doomed_addr,
                cached_stab: Some(doomed_stab.scratch_pad(Widths::EIGHT)),
            },
            SymEntrySpec::Hard {
                name: "keep_shared",
                addr: surviving_addr,
                cached_stab: None,
            },
            SymEntrySpec::Hard {
                name: "sibling",
                addr: sibling_addr,
                cached_stab: None,
            },
        ],
    );
    let root_sym = root_stab.body_bytes(Widths::EIGHT);
    let root_bytes =
        build_v1_root_block_bytes(WIDTHS, 1, 128, &[(MessageType::SYMBOL_TABLE, &root_sym)]);
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;
    write_v0_or_v1_superblock(
        &path,
        image,
        SuperblockVersion::Zero,
        Widths::EIGHT,
        root_addr,
        Some(root_stab.scratch_pad(Widths::EIGHT)),
    );

    let mut engine = open_always_unbuffered(&path);
    engine
        .delete(&ObjectPathBuf::parse("doomed").unwrap())
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();

    for span in [
        doomed_hdr,
        branch_a_hdr,
        branch_b_hdr,
        diamond_hdr,
        diamond_data,
    ]
    .into_iter()
    .chain(doomed_stab.all_spans())
    .chain(branch_a_stab.all_spans())
    .chain(branch_b_stab.all_spans())
    .chain(root_stab.all_spans())
    {
        assert!(
            extent_is_reusable(&engine, span),
            "expected dying span {span:?} to be reclaimed"
        );
    }

    assert!(!extent_is_reusable(&engine, surviving_hdr));
    assert!(!extent_is_reusable(&engine, surviving_data));
    assert!(!extent_is_reusable(&engine, cycle_hdr));

    let disk = engine.image.disk_bytes().unwrap();
    let surviving_chunks = object_header::read_header_chunks(
        &BytesSource::new(&disk),
        PhysicalAddress::new(surviving_addr),
        engine.context.address_map(),
        WIDTHS,
    )
    .unwrap();
    assert_eq!(surviving_chunks.reference_count().unwrap(), 1);
    let cycle_chunks = object_header::read_header_chunks(
        &BytesSource::new(&disk),
        PhysicalAddress::new(cycle_placeholder_addr),
        engine.context.address_map(),
        WIDTHS,
    )
    .unwrap();
    assert_eq!(cycle_chunks.reference_count().unwrap(), 1);
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.superblock().root_group_address().get(), root_addr);
    assert!(matches!(
        reopened.group("doomed"),
        Err(Error::Format(FormatError::PathNotFound(_)))
    ));
    assert_eq!(
        reopened
            .dataset("keep_shared")
            .unwrap()
            .header_address()
            .unwrap(),
        surviving_addr
    );
    assert_eq!(
        reopened
            .dataset("keep_shared")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [101, 102]
    );
    assert_eq!(
        reopened
            .dataset("sibling")
            .unwrap()
            .header_address()
            .unwrap(),
        sibling_addr
    );
    assert_eq!(
        reopened.dataset("sibling").unwrap().read::<i32>().unwrap(),
        [301]
    );
    reopened.close().unwrap();
}

#[test]
fn undersized_v1_child_under_multi_link_symbol_table_parent_rejects_in_phase_zero_and_single_link_parent_relocates_cleanly()
 {
    let dir = tempfile::tempdir().unwrap();
    let widths = Widths::new(4, 8);
    let fmt_widths = FormatWidths::from_sizes(4, 8).unwrap();

    for (parent_rc, expect_ok) in [(2u32, false), (1u32, true)] {
        let path = dir
            .path()
            .join(format!("undersized_v1_parent_rc_{parent_rc}.h5"));
        let mut image = Image::new();
        let sb_len = v0_superblock::Superblock::new(widths).build().len();
        image.append(&vec![0u8; sb_len]);

        let child_stab = append_symbol_table(&mut image, widths, &[]);
        let child_sym = child_stab.body_bytes(widths);
        let child_v1 = v1_header::Header::new()
            .reference_count(1)
            .message(Message::new(RecordType::SYMBOL_TABLE, &child_sym))
            .build();
        assert_eq!(child_v1.len(), 32);
        let old_child_addr = image.append_aligned(&child_v1, 8) as u64;

        let parent_stab = append_symbol_table(
            &mut image,
            widths,
            &[SymEntrySpec::Hard {
                name: "child",
                addr: old_child_addr,
                cached_stab: Some(child_stab.scratch_pad(widths)),
            }],
        );
        let parent_sym = parent_stab.body_bytes(widths);
        let parent_bytes = build_v1_root_block_bytes(
            fmt_widths,
            parent_rc,
            64,
            &[(MessageType::SYMBOL_TABLE, &parent_sym)],
        );
        let parent_addr = image.append_aligned(&parent_bytes, 512) as u64;

        let root_entries: Vec<SymEntrySpec<'_>> = if parent_rc == 2 {
            vec![
                SymEntrySpec::Hard {
                    name: "p1",
                    addr: parent_addr,
                    cached_stab: None,
                },
                SymEntrySpec::Hard {
                    name: "p2",
                    addr: parent_addr,
                    cached_stab: None,
                },
            ]
        } else {
            vec![SymEntrySpec::Hard {
                name: "p1",
                addr: parent_addr,
                cached_stab: Some(parent_stab.scratch_pad(widths)),
            }]
        };
        let root_stab = append_symbol_table(&mut image, widths, &root_entries);
        let root_sym = root_stab.body_bytes(widths);
        let root_bytes =
            build_v1_root_block_bytes(fmt_widths, 1, 64, &[(MessageType::SYMBOL_TABLE, &root_sym)]);
        let root_addr = image.append_aligned(&root_bytes, 512) as u64;
        write_v0_or_v1_superblock(
            &path,
            image,
            SuperblockVersion::Zero,
            widths,
            root_addr,
            Some(root_stab.scratch_pad(widths)),
        );
        let before = fs::read(&path).unwrap();

        let mut engine = open_always_unbuffered(&path);
        engine
            .set_group_attr(
                &ObjectPathBuf::parse("p1/child").unwrap(),
                "tag",
                AttrValue::I32(77),
            )
            .unwrap();
        if expect_ok {
            engine.plan_fixed_header_edits().unwrap();
            engine.commit().unwrap();
            engine.close_session(false).unwrap();
            drop(engine);

            let disk = fs::read(&path).unwrap();
            let root_snod_tail = root_stab.first_entry_tail.unwrap();
            let off = root_snod_tail.start().get() as usize;
            assert_eq!(&disk[off..off + 24], &[0u8; 24]);

            let reopened = File::open(&path).unwrap();
            assert_eq!(
                reopened.group("p1").unwrap().header_address().unwrap(),
                parent_addr
            );
            let new_child_addr = reopened
                .group("p1/child")
                .unwrap()
                .header_address()
                .unwrap();
            assert_ne!(new_child_addr, old_child_addr);
            assert_eq!(
                crate::reader::attrs_map(reopened.group("p1/child").unwrap().attrs().unwrap())["tag"],
                AttrValue::I32(77)
            );
            reopened.close().unwrap();
        } else {
            disk_log::start();
            let err = engine.commit().unwrap_err();
            let recording = disk_log::finish();
            assert!(recording.events.is_empty(), "{recording:?}");
            let Error::EditUnsupported(reason) = err else {
                panic!("expected EditUnsupported, got {err:?}");
            };
            assert_eq!(
                reason,
                "cannot convert a symbol-table group with multiple hard links"
            );
            engine.close_session(false).unwrap();
            drop(engine);
            assert_eq!(fs::read(&path).unwrap(), before);
        }
    }
}

#[test]
fn v2_object_header_with_symbol_table_converts_at_fixed_v2_chunk_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2_with_stab.h5");
    let mut image = Image::new();
    let sb_len = v2_superblock::Superblock::new(Widths::EIGHT).build().len();
    image.append(&vec![0u8; sb_len]);

    let (leaf_addr, _, _) = append_v1_i32_dataset(&mut image, WIDTHS, 1, &[12, 34], 128);
    let sym_stab = append_symbol_table(
        &mut image,
        Widths::EIGHT,
        &[SymEntrySpec::Hard {
            name: "leaf",
            addr: leaf_addr,
            cached_stab: None,
        }],
    );
    let sym_body = sym_stab.body_bytes(Widths::EIGHT);
    let v2_sym_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::SYMBOL_TABLE, &sym_body))
        .message(Message::new(RecordType::NIL, &[0u8; 32]))
        .build();
    let v2_sym_addr = image.append_aligned(&v2_sym_bytes, 512) as u64;

    let link_info = LinkInfoMessage::compact(OffsetWidth::Eight, None, false)
        .to_bytes()
        .unwrap();
    let hard_link = write::Link::hard(
        OffsetWidth::Eight,
        "sym_v2",
        RelativeAddress::new(v2_sym_addr),
        None,
        CharacterSet::Ascii,
    )
    .unwrap()
    .to_bytes();
    let root_bytes = v2_header::Header::new()
        .message(Message::new(RecordType::LINK_INFO, &link_info))
        .message(Message::new(RecordType::GROUP_INFO, &[0, 0]))
        .message(Message::new(RecordType::LINK, &hard_link))
        .message(Message::new(RecordType::NIL, &[0u8; 32]))
        .build();
    let root_addr = image.append_aligned(&root_bytes, 512) as u64;

    let eof = image.as_bytes().len() as u64;
    let sb = v2_superblock::Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&path, image.build()).unwrap();

    let mut engine = open_always_unbuffered(&path);
    let mut added = DatasetBuilder::new("new_ds");
    added.with_data::<i32>(&[56]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("sym_v2/new_ds").unwrap(), added)
        .unwrap();
    engine.plan_fixed_header_edits().unwrap();
    engine.commit().unwrap();
    for span in sym_stab.all_spans() {
        assert!(extent_is_reusable(&engine, span));
    }
    engine.close_session(false).unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.group("sym_v2").unwrap().header_address().unwrap(),
        v2_sym_addr
    );
    assert_eq!(
        reopened
            .dataset("sym_v2/leaf")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [12, 34]
    );
    assert_eq!(
        reopened
            .dataset("sym_v2/new_ds")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [56]
    );
    reopened.close().unwrap();
}
