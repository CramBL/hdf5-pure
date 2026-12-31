use core::num::NonZeroUsize;
use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CompoundTypeBuilder;
use hdf5_pure_core::Datatype;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexFields;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::ExtensibleArrayHeader;
use hdf5_pure_format::__private::FixedArrayDataBlockRef;
use hdf5_pure_format::__private::FixedArrayHeaderLocator;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;
use test_util::object_header::MessageType as FixtureMessage;
use test_util::object_header::v2;
use test_util::widths::Widths;

use super::support::{self, Recording, Verdict};
use crate::edit::{AppendBuilder, AppendTarget, WriteEngine};
use crate::file_lock::FileLocking;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::{ChunkIndex, Error, File, FileAccessProperties, FileBuilder, SyncPolicy};

#[rstest]
#[case::single(Index::Single, 2, 4, 2, Payload::Unfiltered, false)]
#[case::fixed(Index::Fixed, 6, 4, 5, Payload::Unfiltered, false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::fixed_filtered(Index::Fixed, 6, 4, 5, Payload::Filtered, false)
)]
#[case::ea_aligned(Index::Extensible, 8, 2, 6, Payload::Unfiltered, false)]
#[case::ea_partial(Index::Extensible, 6, 4, 5, Payload::Unfiltered, false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::ea_deflated_partial(Index::Extensible, 6, 4, 5, Payload::Deflate, false)
)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::ea_filtered_partial(Index::Extensible, 9, 4, 3, Payload::Filtered, false)
)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::ea_filtered_new_tail(Index::Extensible, 8, 4, 9, Payload::Filtered, false)
)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::ea_filtered_empty(Index::Extensible, 0, 4, 3, Payload::Filtered, false)
)]
#[case::ea_indirect_blocks(Index::Extensible, 50, 1, 200, Payload::Unfiltered, false)]
#[case::ea_data_block_pages(Index::Extensible, 131_000, 1, 1_000, Payload::Unfiltered, false)]
#[case::persisted_page(Index::Extensible, 9, 2, 6, Payload::Unfiltered, true)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::compound(Index::Extensible, 6, 4, 5, Payload::Compound, true)
)]
fn append_keeps_the_published_extent_at_each_completed_write(
    #[case] index: Index,
    #[case] initial: i32,
    #[case] chunk: u64,
    #[case] extra: i32,
    #[case] payload: Payload,
    #[case] paged: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append.h5");
    let (index, maximum) = match index {
        Index::Single => (ChunkIndex::SingleChunk, MaxExtent::fixed(chunk).unwrap()),
        Index::Fixed => (ChunkIndex::FixedArray, MaxExtent::fixed(chunk * 8).unwrap()),
        Index::Extensible => (ChunkIndex::ExtensibleArray, MaxExtent::unlimited()),
    };
    let mut builder = FileBuilder::new();
    if paged {
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    }
    let dataset = builder
        .create_dataset("d")
        .with_maxshape(&[maximum])
        .with_chunks(&[chunk]);
    if payload.is_compound() {
        let datatype = CompoundTypeBuilder::new()
            .i32_field("count")
            .i32_field("difference")
            .build()
            .unwrap()
            .into();
        dataset.with_compound_data(datatype, payload.encode(0..initial), initial as u64);
    } else {
        dataset.with_data::<i32>(&(0..initial).collect::<Vec<_>>());
    }
    match payload {
        Payload::Unfiltered => {}
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        Payload::Deflate => {
            dataset.with_deflate(DeflateLevel::Six);
        }
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        Payload::Filtered | Payload::Compound => {
            dataset.with_shuffle().with_deflate(DeflateLevel::Four);
        }
    }
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().chunk_index().unwrap(),
        Some(index)
    );
    if paged {
        assert_eq!(
            file.file_space_settings().unwrap().unwrap().strategy(),
            FileSpaceStrategy::Page
        );
    }
    file.close().unwrap();

    let before = payload.encode(0..initial);
    let end = initial + extra;
    let after = payload.encode(0..end);
    let recording = Recording::of("append", &path, |path| {
        let file = open_for_append(path).unwrap();
        let mut dataset = file.dataset("d").unwrap();
        if payload.is_compound() {
            dataset.append_raw(&payload.encode(initial..end)).unwrap();
        } else {
            dataset.append(&(initial..end).collect::<Vec<_>>()).unwrap();
        }
        drop(dataset);
        file.close().unwrap();
    });
    let saw_extent_change = core::cell::Cell::new(false);
    recording.replay_every_prefix(
        directory.path(),
        |path| {
            if let Err(reason) = support::recorded_eof_covers_the_file(path) {
                return Verdict::Silent(reason);
            }
            if paged {
                match support::persisted_free_space_holds_nothing_live(path) {
                    Verdict::Clean => {}
                    other @ (Verdict::Loud(_) | Verdict::Silent(_)) => return other,
                }
            }
            Verdict::of(read(path), |(extent, values)| {
                if !saw_extent_change.get() && extent == [initial as u64] && values == before {
                    return Ok(());
                }
                if extent == [end as u64] && values == after {
                    saw_extent_change.set(true);
                    return Ok(());
                }
                Err(format!("unexpected extent or values at {extent:?}"))
            })
        },
        |path| {
            let (extent, values) = read(path).map_err(|error| format!("{error:?}"))?;
            if extent == [end as u64] && values == after {
                Ok(())
            } else {
                Err(format!("append did not publish {end} values"))
            }
        },
    );
    assert!(saw_extent_change.get());
}

#[test]
fn interrupted_append_can_be_reopened_with_different_values() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("abandoned.h5");
    super::super::common::build_appendable(&path, 50, 1);
    let recording = Recording::of("abandoned", &path, |path| {
        let file = open_for_append(path).unwrap();
        file.dataset("d")
            .unwrap()
            .append(&(1000..1200).collect::<Vec<i32>>())
            .unwrap();
        file.close().unwrap();
    });
    let initial = Payload::Unfiltered.encode(0..50);
    let abandoned = [&initial, &Payload::Unfiltered.encode(1000..1200)[..]].concat();
    let retry = Payload::Unfiltered.encode(0..150);
    let [header] = test_util::bytes::signature_offsets(&recording.base, b"EAHD")[..] else {
        panic!("expected one Extensible Array header");
    };
    let max_index = |bytes: &[u8]| {
        ExtensibleArrayHeader::parse_at(bytes, header, FormatWidths::from_sizes(8, 8).unwrap())
            .unwrap()
            .stored_statistics()
            .max_idx_set
    };
    assert_eq!(max_index(&recording.base), 50);
    assert_eq!(max_index(&std::fs::read(&path).unwrap()), 250);

    let retried_after_index_growth = core::cell::Cell::new(false);
    recording.replay_every_prefix(
        directory.path(),
        |path| {
            let observed = match read(path) {
                Ok(observed) => observed,
                Err(error) => return Verdict::Loud(format!("{error:?}")),
            };
            if observed.0 == [250] && observed.1 == abandoned {
                return Verdict::Clean;
            }
            if observed.0 != [50] || observed.1 != initial {
                return Verdict::Silent(format!("unexpected extent or values at {:?}", observed.0));
            }
            if max_index(&std::fs::read(path).unwrap()) == 250 {
                retried_after_index_growth.set(true);
            }
            let result = (|| {
                let file = open_for_append(path)?;
                file.dataset("d")?
                    .append(&(50..150).collect::<Vec<i32>>())?;
                file.close()?;
                read(path)
            })();
            Verdict::of(result, |(extent, values)| {
                if extent == [150] && values == retry {
                    Ok(())
                } else {
                    Err(format!(
                        "retry published unexpected extent or values at {extent:?}"
                    ))
                }
            })
        },
        |path| {
            let (extent, values) = read(path).map_err(|error| format!("{error:?}"))?;
            if extent == [250] && values == abandoned {
                Ok(())
            } else {
                Err("the uninterrupted append did not finish".into())
            }
        },
    );
    assert!(
        retried_after_index_growth.get(),
        "no prefix with the grown index and original extent admitted a retry"
    );
}

#[rstest]
#[case::paged_crossing_gather_page(600, 1, 2_000, 1)]
#[case::paged_over_gather_page(400, 1, 2_000, 1)]
#[case::unpaged_over_gather_page(400, 1, 1_000, 1)]
fn fixed_array_wide_entry_append_keeps_valid_checksum_at_each_write(
    #[case] initial: i32,
    #[case] chunk: u64,
    #[case] maximum: u64,
    #[case] extra: i32,
    #[values(false, true)] gathered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fixed_wide_entry.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_maxshape(&[MaxExtent::fixed(maximum).unwrap()])
        .with_chunks(&[chunk])
        .with_data::<i32>(&(0..initial).collect::<Vec<_>>());
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    file.close().unwrap();

    let end = initial + extra;
    let recording = record_fixed_append(
        "fixed-wide-entry",
        &path,
        gathered,
        &(initial..end).collect::<Vec<_>>(),
    );
    let bytes = std::fs::read(&path).unwrap();
    let block = fixed_array_data_block(&bytes);
    let slot = u64::try_from(initial).unwrap() / chunk;
    let suffix = if let Some(page) = block.page_for_slot(slot).unwrap() {
        let window = page.window(slot, NonZeroUsize::MIN).unwrap().unwrap();
        let checksum = page.checksum_range().unwrap();
        FileRange::new(
            window.parse_range().start(),
            checksum.end().get() - window.parse_range().start().get(),
        )
        .unwrap()
    } else {
        let prefix = block.prefix_range().unwrap();
        let window = block
            .parse_unpaged_prefix(FileRegion::new(prefix, prefix.slice(&bytes).unwrap()).unwrap())
            .unwrap()
            .window(slot, NonZeroUsize::MIN)
            .unwrap()
            .unwrap();
        let checksum = block.checksum_range().unwrap();
        FileRange::new(
            window.parse_range().start(),
            checksum.end().get() - window.parse_range().start().get(),
        )
        .unwrap()
    };
    assert_ne!(
        suffix.start().get() / support::GATHER_PAGE,
        (suffix.end().get() - 1) / support::GATHER_PAGE,
        "expected {suffix:?} to cross a {}-byte gather page",
        support::GATHER_PAGE
    );
    recording.assert_single_write_covering(suffix);
    replay_fixed_append(directory.path(), &recording, initial, end);
}

#[rstest]
fn fixed_array_wide_bitmap_initialization_keeps_valid_checksum_at_each_write(
    #[values(false, true)] gathered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fixed_wide_bitmap.h5");
    build_wide_bitmap_fixed_array(&path, 33_000);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        [0_i32; 0]
    );
    file.close().unwrap();

    {
        let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        engine.set_sync_policy(SyncPolicy::OnClose);
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[0]);
        engine
            .append_inplace_gathered(
                AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()),
                &append,
            )
            .unwrap();
        drop(engine);
    }

    let recording = record_fixed_append("fixed-wide-bitmap", &path, gathered, &[1, 2]);
    let bytes = std::fs::read(&path).unwrap();
    let block = fixed_array_data_block(&bytes);
    let (bitmap_byte, _) = block.page_bitmap_byte(1).unwrap().unwrap();
    let checksum = block.checksum_range().unwrap();
    let suffix = FileRange::new(
        bitmap_byte.start(),
        checksum.end().get() - bitmap_byte.start().get(),
    )
    .unwrap();
    assert!(
        suffix.length() > support::GATHER_PAGE,
        "expected bitmap suffix {suffix:?} to exceed {} bytes",
        support::GATHER_PAGE
    );
    assert_ne!(
        suffix.start().get() / support::GATHER_PAGE,
        (suffix.end().get() - 1) / support::GATHER_PAGE
    );
    recording.assert_single_write_covering(suffix);
    replay_fixed_append(directory.path(), &recording, 1, 3);
}

fn record_fixed_append(label: &str, path: &Path, gathered: bool, values: &[i32]) -> Recording {
    Recording::of(label, path, |path| {
        let mut engine = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
        engine.set_sync_policy(SyncPolicy::Always);
        if !gathered {
            engine
                .set_write_buffering(WriteBuffering::Unbuffered)
                .unwrap();
        }
        let mut append = AppendBuilder::new();
        append.append::<i32>(values);
        engine
            .append_inplace_gathered(
                AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()),
                &append,
            )
            .unwrap();
        drop(engine);
    })
}

fn replay_fixed_append(directory: &Path, recording: &Recording, initial: i32, end: i32) {
    let before = Payload::Unfiltered.encode(0..initial);
    let after = Payload::Unfiltered.encode(0..end);
    let saw_extent_change = core::cell::Cell::new(false);
    recording.replay_every_prefix(
        directory,
        |path| {
            if let Err(reason) = support::recorded_eof_covers_the_file(path) {
                return Verdict::Silent(reason);
            }
            Verdict::of(read(path), |(extent, values)| {
                if !saw_extent_change.get() && extent == [initial as u64] && values == before {
                    return Ok(());
                }
                if extent == [end as u64] && values == after {
                    saw_extent_change.set(true);
                    return Ok(());
                }
                Err(format!("unexpected extent or values at {extent:?}"))
            })
        },
        |path| {
            let (extent, values) = read(path).map_err(|error| format!("{error:?}"))?;
            if extent == [end as u64] && values == after {
                Ok(())
            } else {
                Err(format!("append did not publish {end} values"))
            }
        },
    );
    assert!(saw_extent_change.get());
}

fn fixed_array_data_block(bytes: &[u8]) -> FixedArrayDataBlockRef {
    let file = File::from_bytes(bytes.to_vec()).unwrap();
    let DataLayout::Chunked {
        index: ChunkIndexLayout::FixedArray {
            address: Some(address),
        },
        ..
    } = file.dataset("d").unwrap().data_layout().unwrap()
    else {
        panic!("expected an allocated Fixed Array layout")
    };
    let widths = hdf5_pure_metadata::__private::superblock::read(bytes)
        .unwrap()
        .widths;
    let locator = FixedArrayHeaderLocator::new(widths, BaseAddress::ZERO, address);
    let range = locator.parse_range().unwrap();
    locator
        .parse(FileRegion::new(range, range.slice(bytes).unwrap()).unwrap())
        .unwrap()
        .data_block()
        .unwrap()
}

fn build_wide_bitmap_fixed_array(path: &Path, entries: usize) {
    let widths = Widths::EIGHT;
    let client = test_util::fixed_array::Client::Unfiltered;
    let page_bits = 0;
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_unallocated_storage(Datatype::i32(), &[0])
        .with_maxshape(&[MaxExtent::fixed(entries as u64).unwrap()])
        .with_chunks(&[1]);
    builder.write(path).unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    let (header_offset, mut layout) = test_util::bytes::signature_offsets(&bytes, v2::SIGNATURE)
        .into_iter()
        .find_map(|at| {
            hdf5_pure_metadata::__private::object_header::parse(
                &bytes,
                AccessMode::ReadOnly,
                at,
                crate::file_writer::WIDTHS,
            )
            .unwrap()
            .messages
            .into_iter()
            .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
            .map(|message| (at, message.data))
        })
        .unwrap();
    let fa_header_address = bytes.len() as u64;
    let fa_header_len =
        test_util::fixed_array::header(widths, client, page_bits, entries as u64, None).len()
            as u64;
    let fa_block_address = fa_header_address + fa_header_len;
    let fa_header = test_util::fixed_array::header(
        widths,
        client,
        page_bits,
        entries as u64,
        Some(fa_block_address),
    );
    let fa_block = test_util::fixed_array::empty_data_block(
        widths,
        client,
        page_bits,
        entries,
        fa_header_address,
    );
    bytes.extend_from_slice(&fa_header);
    bytes.extend_from_slice(&fa_block);
    let (_, fields) = DataLayout::decode_prefix(&layout, crate::file_writer::WIDTHS)
        .unwrap()
        .into_value()
        .into_parts();
    let Some(ChunkIndexFields::FixedArray {
        page_bits: _,
        address: field,
    }) = fields
    else {
        panic!("expected a Fixed Array layout field");
    };
    let pointer = field.range();
    layout[pointer.start - 1] = page_bits;
    layout[pointer].copy_from_slice(&fa_header_address.to_le_bytes());
    v2::replace_message(
        &mut bytes,
        header_offset,
        FixtureMessage::DATA_LAYOUT,
        &layout,
    );
    let located = hdf5_pure_metadata::__private::superblock::read(bytes.as_slice()).unwrap();
    let superblock = test_util::superblock::v2::Superblock::new(widths)
        .root_header_address(located.superblock.root_group_address().get())
        .eof_address(bytes.len() as u64)
        .build();
    bytes[..superblock.len()].copy_from_slice(&superblock);
    std::fs::write(path, bytes).unwrap();
}

enum Index {
    Single,
    Fixed,
    Extensible,
}

enum Payload {
    Unfiltered,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    Deflate,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    Filtered,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    Compound,
}

impl Payload {
    fn is_compound(&self) -> bool {
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        {
            matches!(self, Self::Compound)
        }
        #[cfg(not(any(feature = "deflate", feature = "fast-deflate")))]
        {
            false
        }
    }

    fn encode(&self, values: core::ops::Range<i32>) -> Vec<u8> {
        if self.is_compound() {
            values
                .flat_map(|value| {
                    value
                        .to_le_bytes()
                        .into_iter()
                        .chain((!value).to_le_bytes())
                })
                .collect()
        } else {
            values.flat_map(i32::to_le_bytes).collect()
        }
    }
}

fn open_for_append(path: &Path) -> Result<File, Error> {
    File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
    )
}

fn read(path: &Path) -> Result<(Vec<u64>, Vec<u8>), Error> {
    let file = File::open(path)?;
    let dataset = file.dataset("d")?;
    Ok((dataset.shape()?, dataset.read_raw()?))
}
