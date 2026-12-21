[`File::open_rw`](crate::File::open_rw) opens an existing HDF5 file for reading **and** writing.
Owned [`Dataset`](crate::Dataset) and [`Group`](crate::Group) handles reach objects by name to add,
copy, delete, or overwrite them and edit their attributes.

New data, new objects, and any rebuilt object headers are allocated according to the file-space
strategy. For commits without copies over version 1 and version 2 object headers (except
creations, deletions, and undersized relocations under non-persistent
[`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page)), the editor updates anchor-sized
headers at their existing addresses without rebuilding untouched ancestors, converts symbol-table
groups on link changes when single-linked, and relocates only undersized single-link headers. For
commits with copies, or creations, deletions, or undersized headers under non-persistent `Page`
allocation, the editor publishes the rebuilt path through the superblock after writing its
content.
Failure and interruption guarantees depend on
[publication ordering](crate::_guide::file_space#allocation-publication) and the selected
[synchronization policy](#choosing-the-fsync-cadence).

This page mirrors [`examples/edit_in_place.rs`](https://github.com/CramBL/hdf5-pure/blob/main/examples/edit_in_place.rs). Run it with:

```console
$ cargo run --example edit_in_place
```

## Choosing a write path

[`File::open_rw`](crate::File::open_rw) uses bounded positioned I/O for every file supported for
editing, including files with a pre-v2 superblock, a userblock, or nonpersistent
[`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page) allocation. The session holds
configured caches and the content an edit builds without buffering the whole file in memory.

The editor preserves independent address and length widths of 2, 4, or 8 bytes.
Select widths for a new file through [`FileCreateProperties`](crate::FileCreateProperties).
The writer checks addresses and complete allocations against the offset width and encoded lengths
against the length width. At 2- and 4-byte lengths, it stores an unlimited maximum extent as the
largest length the width holds.

The editor allocates according to the file-space strategy and publishes rebuilt trees through the
superblock. Tail truncation and hole reuse depend on the allocation strategy: under persistent
managers, tail truncation and manager rewriting coexist.
Nonpersistent [`Aggr`](crate::FileSpaceStrategy::Aggr) and [`None`](crate::FileSpaceStrategy::None)
discard freed interior space without truncation.

Durability guarantees depend on publication ordering, synchronization policy, page buffering,
lossy-tail settings, and uncertain outcomes. An interrupted write can leave preceding allocations
unreferenced or yield an unreadable file when torn metadata writes occur.

[`File::open_swmr_writer`](crate::File::open_swmr_writer) also uses bounded positioned I/O and applies configured metadata caches through [`File::open_swmr_writer_with_options`](crate::File::open_swmr_writer_with_options).

One bounded engine serves the complete edit vocabulary: reads, immediate [`Dataset::append`](crate::Dataset::append) / [`append_raw`](crate::Dataset::append_raw), buffered [`Dataset::buffered_appender`](crate::Dataset::buffered_appender), [`Dataset::write`](crate::Dataset::write), [`append_staged`](crate::Dataset::append_staged), [`set_attr`](crate::Dataset::set_attr) / [`remove_attr`](crate::Dataset::remove_attr), [`Group::create_dataset`](crate::Group::create_dataset) / [`create_group`](crate::Group::create_group) / [`create_group_with`](crate::Group::create_group_with) / [`delete`](crate::Group::delete), [`File::copy`](crate::File::copy) / [`copy_from`](crate::File::copy_from), [`commit`](crate::File::commit), [`reusable_space_stats`](crate::File::reusable_space_stats), and [`reusable_free_sections`](crate::File::reusable_free_sections). A large [`Dataset::append`](crate::Dataset::append) runs in ~1 MiB whole-chunk batches, so a crash mid-call leaves a valid shorter dataset. A commit's resident memory scales with the edit, independent of file size, with [`File::copy`](crate::File::copy) as the exception because copying an object reads the whole object into memory first.

Immediate [`Dataset::append`](crate::Dataset::append) is stricter than the staged surface. It requires a file with no userblock and, for [`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page), persisted free space. For a userblock, [`Error::AppendInPlaceUnsupported`](crate::Error::AppendInPlaceUnsupported) points at [`Dataset::append_staged`](crate::Dataset::append_staged) as the fallback.

The file's file-space strategy gates which edit operations a session supports:

| File-space strategy | Staged edits + [`commit`](crate::File::commit) | Immediate append |
| --- | --- | --- |
| None recorded, or [`FsmAggr`](crate::FileSpaceStrategy::FsmAggr) with `persist = false` | Yes | Yes |
| [`Aggr`](crate::FileSpaceStrategy::Aggr) / [`None`](crate::FileSpaceStrategy::None) | Yes | Yes |
| [`FsmAggr`](crate::FileSpaceStrategy::FsmAggr) with `persist = true` | Yes: freed space is recorded on disk | Yes: managers rewritten at [`close`](crate::File::close) |
| [`Page`](crate::FileSpaceStrategy::Page) with `persist = true` | Yes: page-aware commit, per-page-type managers rewritten | Yes: appends stay page-homogeneous |
| [`Page`](crate::FileSpaceStrategy::Page) with `persist = false` | Yes, in fresh typed pages, with the restrictions below | Rejected |

With PAGE persistence disabled, [`File::open_rw`](crate::File::open_rw) supports staged edits through bounded positioned I/O. Before writing or consuming staged edits, a relocating commit (creations, deletions, copies, or undersized object headers) requires compact attribute storage and a complete tree proved free of object references, rejecting dense attributes. For commits staging only attribute edits, dataset overwrites, and staged dataset appends on version 1 or version 2 object headers with anchor-sized first blocks, the editor updates headers at their existing addresses, writes same-length contiguous overwrites in place, places new data and header blocks in fresh typed pages, and supports dense attributes and reference-bearing trees. Immediate append, SWMR writing, and page buffering are unsupported.

The editor appends allocations in typed pages at or beyond the first page boundary covering both the original EOA and physical extent, computed in relative addresses. All existing pages, holes, and tails remain unavailable for allocation. Deletion and replacement retain old bytes, including across repeated commits and reopen. The editor preserves the File Space Info message with `persist = false`, keeps the manager address list empty, and leaves the userblock unchanged. It writes new content before publishing the root and EOA through the superblock, using the selected synchronization policy. This mode can grow the file on each commit.

An I/O error can occur after the complete batch is published. While PAGE publication recovery is unresolved, session reads are insufficient to determine the publication outcome. A subsequent commit first drains retained writes under the selected synchronization policy and verifies the issued superblock against the accepted image and expected framing. Explicit [`File::sync`](crate::File::sync) performs that verification after a durable synchronization barrier. Successful recovery adopts the verified root. A recovery failure in a commit discards the staged edits, and one in [`File::sync`](crate::File::sync) leaves them pending. Byte or framing mismatches return [`Error::EditUnsupported`](crate::Error::EditUnsupported) and require closing and reopening the file. An interrupted file can fail to reopen.

PAGE separates raw-data allocations from metadata allocations. An array chunk index allocated beside its chunk data shares that raw-data allocation. Version 2 B-tree chunk indexes remain metadata. A paged commit also page-aligns the end of allocation, so libhdf5 reopens the result as a paged file. With persistence enabled, a free hole belongs to the page type of the page it sits in, and an allocation draws only on holes of its own type. A page holding nothing at all belongs to neither, so either type may open one. The page types are set out in the [file-space strategy](crate::_guide::file_space) guide.

For a brand-new file, use [`FileBuilder`](crate::FileBuilder), which [Writing files](crate::_guide::writing) walks. To append while readers are live, use the [SWMR writer](crate::_guide::swmr). To compact a file or drop objects across a reopen, use [`repack`](crate::repack()). The [file-creation](crate::FileCreateProperties#supported-properties) and [file-access](crate::FileAccessProperties#supported-properties) property tables list what each path supports.

## Staging and committing edits

An edit session is transactional: you stage operations on an open file, then apply them all at once with [`commit()`](crate::File::commit). The editor records staged operations in memory and writes them only in [`commit()`](crate::File::commit) or [`close()`](crate::File::close). Dropping every handle to the file discards them, as does a commit that fails before it publishes. [`discard_staged_edits()`](crate::File::discard_staged_edits) discards them on request and leaves immediate [`append`](crate::Dataset::append) calls, which are already written, in place.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# let mut sensors = builder.create_group("sensors");
# sensors.create_dataset("pressure").with_data(&[101.3_f32]);
# builder.add_group(sensors.finish());
# builder.write(&path)?;
use hdf5_pure::{AttrValue, File};

let file = File::open_rw(&path)?;
let root = file.root();

root.create_group_with("run2", |g| {
    g.set_attr("kind", AttrValue::AsciiString("trial".into()));
})?;
root.create_dataset("run2/signal", |b| {
    b.with_data(&[1.0, 2.0, 3.0]);
})?;
file.copy("temperature", "temperature_backup")?; // H5Ocopy
root.delete("sensors/pressure")?;                // H5Ldelete

file.commit()?; // apply everything in place
# drop(root);
# drop(file);
# let reopened = File::open(&path)?;
# assert_eq!(reopened.dataset("run2/signal")?.read::<f64>()?, vec![1.0, 2.0, 3.0]);
# Ok::<(), hdf5_pure::Error>(())
```

After a successful [`commit()`](crate::File::commit), the staged set is cleared and the open file can be reused for further edits.

### Handles across a commit

[`Dataset`](crate::Dataset) and [`Group`](crate::Group) handles stay usable across [`commit()`](crate::File::commit). Relocating commits and undersized header relocations move edited object headers, while fixed-header updates on anchor-sized version 1 and version 2 object headers update each edited header at its existing address. In both cases, each path-based handle looks its object up again by path on its next use, so a handle held in a struct or a cache reads the committed state of the file. An edit made through *another* handle to the same object reaches it the same way. Both types are `Clone`.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# let mut run2 = builder.create_group("run2");
# run2.create_dataset("signal").with_data(&[1.0, 2.0, 3.0]);
# builder.add_group(run2.finish());
# builder.write(&path)?;
use hdf5_pure::{AttrValue, File};

let file = File::open_rw(&path)?;
let mut signal = file.dataset("run2/signal")?;

signal.set_attr("units", AttrValue::AsciiString("V".into()))?;
file.commit()?;

assert_eq!(signal.attrs()?["units"], AttrValue::AsciiString("V".into())); // same handle, new file
# Ok::<(), hdf5_pure::Error>(())
```

Three cases return an error:

- **Reading** through a handle onto an object the commit **deleted** fails the way opening it by name would ([`FormatError::PathNotFound`](crate::FormatError::PathNotFound)). Onto one the commit **replaced with an object of a different kind**, it is [`Error::NotADataset`](crate::Error::NotADataset) or [`Error::NotAGroup`](crate::Error::NotAGroup). The bytes a deleted object leaves behind still parse as the object that left them, so reading them would return data the file no longer holds. Its write methods address the file by path, so they still stage, and the commit rejects them.
- A handle reached by **object reference** ([`Dataset::dereference`](crate::Dataset::dereference)) stores an object-header address. It returns [`Error::StaleHandle`](crate::Error::StaleHandle) after a commit, staging an edit, closing the file, or publication recovery that changes the root. Dereference again from a fresh read after these operations. Ordinary [`sync`](crate::File::sync) and immediate [`append`](crate::Dataset::append) preserve the handle when the root stays unchanged.
- A handle onto an object the session has **staged** and not yet committed returns [`Error::NotCommitted`](crate::Error::NotCommitted) for anything that reads bytes, and serves everything else. The commit is what turns it into an ordinary handle. See [Staged objects are addressable straight away](#staged-objects-are-addressable-straight-away).

## Operations

| Method | Effect | HDF5 analog |
| --- | --- | --- |
| [`File::open_rw(path)`](crate::File::open_rw) | Open an existing file for reading and writing | none |
| [`Group::create_group(name)`](crate::Group::create_group) | Stage a new empty group, returning a [`Group`](crate::Group) handle onto it | `H5Gcreate` |
| [`Group::create_group_with(name, build)`](crate::Group::create_group_with) | Stage a new group, configured through `build` (attributes, nested objects), returning a [`Group`](crate::Group) handle onto it | `H5Gcreate` |
| [`Group::create_dataset(name, build)`](crate::Group::create_dataset) | Stage a new dataset, configured through a [`DatasetBuilder`](crate::DatasetBuilder), returning a [`Dataset`](crate::Dataset) handle onto it | `H5Dcreate` |
| [`Dataset::append_staged(build)`](crate::Dataset::append_staged) | Stage appending elements within the maximum extent of a rank-1 chunked dataset, via an [`AppendBuilder`](crate::AppendBuilder) | `H5Dset_extent` + write |
| [`Dataset::append(data)`](crate::Dataset::append) | Append immediately and durably, no [`commit`](crate::File::commit) needed | `H5Dset_extent` + write |
| [`Dataset::buffered_appender()`](crate::Dataset::buffered_appender) | Buffer appended elements and write them a whole chunk at a time | `H5Pset_chunk_cache` (write side) |
| [`Dataset::write(data)`](crate::Dataset::write) / [`write_staged(build)`](crate::Dataset::write_staged) | Stage a value overwrite of the same datatype and shape | `H5Dwrite` |
| [`Group::set_attr(name, value)`](crate::Group::set_attr) / [`Dataset::set_attr`](crate::Dataset::set_attr) | Stage adding or replacing an attribute | none |
| [`Group::remove_attr(name)`](crate::Group::remove_attr) / [`Dataset::remove_attr`](crate::Dataset::remove_attr) | Stage removing an attribute | none |
| [`File::copy(src, dst)`](crate::File::copy) | Stage a deep copy of a dataset or whole group subtree within this file | `H5Ocopy` |
| [`File::copy_from(source, src, dst)`](crate::File::copy_from) | Copy a dataset or subtree out of another open [`File`](crate::File) into this one | `H5Ocopy` (across files) |
| [`Group::delete(name)`](crate::Group::delete) | Stage removing the link at `name` (and, for a group, its whole subtree) | `H5Ldelete` |
| [`File::commit()`](crate::File::commit) | Apply all staged operations in place and flush | none |
| [`File::discard_staged_edits()`](crate::File::discard_staged_edits) | Discard all staged operations without applying them | none |

[`create_dataset`](crate::Group::create_dataset) hands you the same [`DatasetBuilder`](crate::DatasetBuilder) used by [`FileBuilder`](crate::FileBuilder), so you configure the new dataset exactly as you would when creating a file from scratch:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# hdf5_pure::FileBuilder::new().write(&path)?;
# let file = hdf5_pure::File::open_rw(&path)?;
# let root = file.root();
# root.create_group("run2")?;
root.create_dataset("run2/signal", |b| {
    b.with_data(&[1.0, 2.0, 3.0]);
})?;
# file.commit()?;
# Ok::<(), hdf5_pure::Error>(())
```

A new dataset may be created **empty**, with zero elements, chunked, with or without an unlimited maximum, which is how a schema-first writer declares its columns before any data has arrived and then grows each one with [`append_staged`](#appending-to-an-unlimited-dataset) as batches come in:

```rust
# use hdf5_pure::MaxExtent;
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("schema.h5");
# hdf5_pure::FileBuilder::new().write(&path)?;
# let file = hdf5_pure::File::open_rw(&path)?;
# let root = file.root();
root.create_dataset("col", |b| {
    b.with_data::<f64>(&[])
        .with_shape(&[0])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[512]);
})?;
# file.commit()?;
# Ok::<(), hdf5_pure::Error>(())
```

The chunk dimensions have to be given: auto-chunking derives them from the shape, and a zero-element shape has none to derive from.

The [`create_group_with`](crate::Group::create_group_with) / [`create_dataset`](crate::Group::create_dataset) / [`write_staged`](crate::Dataset::write_staged) / [`append_staged`](crate::Dataset::append_staged) closures configure a builder and leave the file itself alone, so a closure may read the same [`File`](crate::File): staging a dataset whose contents depend on one already there works. What it reads is the file as it was before the call, since the closure runs before its edits are recorded.

[`set_attr`](crate::Group::set_attr) takes an [`AttrValue`](crate::AttrValue), fixed-size or variable-length. [`File::root()`](crate::File::root) returns the root group. Attributes stay inline in the object header while they fit the compact threshold (eight attributes by default, or the header's attribute phase-change settings) and the object-header message size limit. Past that, the whole set moves to a fractal heap, and an object already storing its attributes in one rebuilds the heap on edit, returning to compact storage if the count drops below the dense minimum (six by default) and every remaining message fits inline ([#102](https://github.com/CramBL/hdf5-pure/issues/102)). A rebuilt heap re-encodes the attributes it carries over: name, datatype, dataspace, and value survive, with the name encoded as ASCII or UTF-8 according to its content, and the edit reclaims the heap it replaces when complete ownership and supported metadata are established. An object that tracks attribute creation order keeps it across the rebuild, creation-order index and all ([#416](https://github.com/CramBL/hdf5-pure/issues/416)). A dataset or group *created* in place may carry a dense set the same way.

When a commit stages edits without [`copy`](crate::File::copy) or [`copy_from`](crate::File::copy_from) over version 1 or version 2 object headers (excluding creations, deletions, and undersized relocations under non-persistent [`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page)), the editor updates anchor-sized headers at their existing addresses without rebuilding untouched ancestor groups or siblings. Edits staged to the same object through distinct hard links are merged at that object's header: overwrites and staged appends on one dataset execute in staging order, with an overwrite replacing prior values and trailing appends extending the result, and repeated overwrites validate every staged value before writing the final one. If the updated messages fit in a single-block header within one 512-byte physical sector, the editor rewrites that block in place without allocating a new header block, performing zero file allocations when no new data, dense attribute storage, or variable-length heap placement is needed. If the header outgrows its first block or already uses continuations, the editor writes new continuation chunks (retaining an extensible chunked dataset's dataspace message in chunk 0 when it fits so immediate [`Dataset::append`](crate::Dataset::append) can update chunk 0 directly) and switches the first block in place into an anchor, or updates an existing continuation body in place when it fits.

For dataset overwrites on that fixed-header path, a same-length contiguous overwrite writes directly into the existing data allocation without pre-reading prior bytes, without touching the header when no attribute edits or header timestamps require it, and without writing the superblock when no allocation or EOF change occurs. Mismatched-length or unallocated contiguous overwrites and chunked overwrites write new storage before updating the dataset's layout message at its existing header address: chunked overwrites always encode new chunks and a new chunk index, keeping previous chunks untouched until the header updates, while compact overwrites rewrite the inline layout message directly in the object header. For staged appends on that fixed-header path, the editor writes new and rewritten partial-tail chunks and the rebuilt chunk index before updating the dataspace and layout messages at the existing header address. For creations and replacements, the editor places new datasets and groups as sector-aligned anchor-sized version 2 headers before updating parent group links at their existing addresses. When a link change targets a symbol-table group, the editor requires a single hard link, clears any cached symbol-table entry in the parent symbol-table node or version 0/1 superblock root entry before switching the header, converts the group to compact or dense link storage (or relocates it if undersized), and reclaims the superseded symbol-table storage. Attribute-only edits on a symbol-table group keep its symbol-table storage. For hard-link deletions, the editor removes the target link, decrements surviving hard-linked objects' reference counts after live switches, and reclaims dying version 1 and version 2 objects' headers, data storage, chunk indexes, dense attribute, link, and symbol-table storage (local heap, version 1 B-tree, and symbol-table nodes), and session-local variable-length global heap collections without scanning pre-session global heap collections. Superseded chunks, replaced partial tail chunks, chunk indexes, contiguous allocations, continuation chunks, excess tail space, and replaced dense attribute and link storage are reclaimed under the session's space rules. When an edited or link-updated object has an undersized first block that cannot hold an anchor, the editor relocates only that header as an anchor-sized header of the same version and repoints its parent link, cascading only through undersized ancestors (or relocating the root when the root itself is undersized), and rejects undersized headers with multiple hard links. For commits with [`copy`](crate::File::copy) or [`copy_from`](crate::File::copy_from), or creations, deletions, or undersized headers under non-persistent `Page` allocation, the editor falls back to the relocating path, which converts version 1 group headers to version 2 and returns [`Error::EditUnsupported`](crate::Error::EditUnsupported) for version 1 dataset headers.

An object that tracks **attribute creation order** is edited like any other ([#416](https://github.com/CramBL/hdf5-pure/issues/416)). A new attribute takes the object's next creation index, overwriting one keeps the index it had, and deleting one leaves a gap and renumbers nothing, so an iteration by creation order reads the same afterwards. A group that tracks **link** creation order works the same way: a dataset or group created inside it takes the next link creation index (several added in one commit take consecutive ones, in the order they are placed), a deletion leaves a gap without lowering the group's counter, and copying the group keeps the order it had. A group *created* that way is a plain group and does not itself track the order, since the tracking is a property of the group whose links are being numbered. Storage transitions preserve the tracking and indexing policy, per-link indexes, and counter. Dense groups have a creation-order index when their policy enables indexing.

[`File::commit`](crate::File::commit) selects link storage from the final count after all staged additions and deletions. Compact groups become dense above the Group Info maximum, and dense groups become compact below its minimum. The defaults are eight and six links. Root and nested groups follow the same rules. Supported hard, soft, and external targets and name encodings are preserved. With persistent free-space management, superseded link heaps and indexes become reusable after publication when their complete ownership is established.

Updating or rebuilding a version 2 object header preserves the two optional blocks its prefix may carry: the optional four **timestamps** (access, modification, change, birth) that libhdf5 stores on headers that track them, and the **attribute phase-change thresholds** set with `H5Pset_attr_phase_change` ([#422](https://github.com/CramBL/hdf5-pure/pull/422)). The modification and change times are moved to the time of the edit, since a rewrite is a modification. The access and birth times are copied as they were, and a `no_std` build, having no clock, copies all four. A header this crate creates from nothing leaves the timestamp block out, so its whole-file output stays byte-for-byte reproducible. The thresholds are preserved and govern compact-to-dense and dense-to-compact transitions, defaulting to eight and six attributes when omitted.

[`copy`](crate::File::copy) performs a deep copy: fresh copies of every object's data and header are written, internal links and the contiguous data address are repointed to the copies, and a link named by the last component of `dst` is added to its parent group. The original is untouched. `src` must exist and `dst` must not (and may not lie inside `src`). Compact attributes are carried over byte-for-byte, including the latest-format form the C library and h5py write, where a handful of inline attributes are accompanied by an Attribute Info message. Dense (fractal-heap) attribute storage, which an object takes on above eight attributes or when a single attribute is too large for an object-header message, is also reproduced: the source attributes are read out of the source heap and re-emitted into a fresh fractal heap and version 2 B-tree name index in the destination, with a creation-order index beside it where the source object declared one. Multi-level B-tree indexes and managed and huge storage are supported without an artificial capacity ceiling, preserving attribute names and value bytes. Name character sets are selected from their content. An attribute too large even for a managed heap object is re-emitted as a *huge* object, as it was in the source. Rebuilt heaps size their blocks to content.

[`copy_from`](crate::File::copy_from) is the same operation **across two open files**, the cross-file form of `H5Ocopy`. The source lives in a separate [`File`](crate::File) reader, apart from the file being edited:

```rust
# let dir = tempfile::tempdir()?;
# let library_path = dir.path().join("library.h5");
# let path = dir.path().join("output.h5");
# let mut source = hdf5_pure::FileBuilder::new();
# source.create_dataset("calibration").with_data(&[0.5, 1.5]);
# source.write(&library_path)?;
# let mut builder = hdf5_pure::FileBuilder::new();
# let mut run2 = builder.create_group("run2");
# run2.create_dataset("signal").with_data(&[1.0]);
# builder.add_group(run2.finish());
# builder.write(&path)?;
use hdf5_pure::File;

let library = File::open(&library_path)?;
let file = File::open_rw(&path)?;
file.copy_from(&library, "calibration", "run2/calibration")?;
file.commit()?;
# drop(file);
# assert_eq!(File::open(&path)?.dataset("run2/calibration")?.read::<f64>()?, vec![0.5, 1.5]);
# Ok::<(), hdf5_pure::Error>(())
```

[`copy_from`](crate::File::copy_from) reads and checks the source subtree before returning, so the source handle need not outlive the call. The destination is published by [`File::commit`](crate::File::commit). The source can be any open [`File`](crate::File): buffered, streaming, [`Source`](crate::Source)-backed, or read-write. For a read-write source, [`copy_from`](crate::File::copy_from) reads its committed state. The source must have no userblock and use the same address and length widths as the destination.

Cross-file copies reject variable-length and reference datasets and attributes, including dense attributes, and shared header messages. Their encoded references would otherwise retain addresses in the source file. Same-file [`copy`](crate::File::copy) can share the file's existing global heaps and referenced objects.

### Replacing an object

Deleting a path and creating something new at that same path in one commit replaces it. The removal is applied before the addition, and a single link switch on the parent group (or the commit's single superblock write on a relocating commit) publishes both, so a rotating store, a ring buffer of tables or a rolling window of daily datasets, expresses a rotation as one commit, and the path is never momentarily absent:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("ring.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("t0").with_data(&[0]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open_rw(&path)?;
let root = file.root();

root.delete("t0")?;
root.create_dataset("t0", |b| { b.with_data(&[1, 2, 3]); })?;
file.commit()?;
# drop(root);
# drop(file);
# assert_eq!(File::open(&path)?.dataset("t0")?.read::<i32>()?, vec![1, 2, 3]);
# Ok::<(), hdf5_pure::Error>(())
```

The replacement need not resemble the original: a dataset may replace a group or the reverse, and replacing a group discards its whole subtree.

Everything the commit adds *below* a replaced path lands in the replacement, whatever order the calls were made in: staging [`create_dataset("g/x")`](crate::Group::create_dataset) and then replacing `g` puts `x` in the new group, never in the one being removed. What is rejected is a staged edit that could only mean the *original*:

| staged beside [`delete("g")`](crate::Group::delete) | |
| --- | --- |
| [`create_dataset("g/x")`](crate::Group::create_dataset) with no replacement of `g` | rejected: it would add into a group whose own link the commit removes |
| a group under `g` that the commit does not itself create | rejected |
| an attribute set on `g`, or a value overwrite inside it | rejected |
| [`copy("g/inner", "backup")`](crate::File::copy), a copy reading from the replaced subtree | rejected: a copy takes its bytes from the pre-commit file, so this would place the original at `backup` while the replacement lands at `g` |

A source that is deleted but *not* replaced is unambiguous, since that is a move, and stays allowed.

The new object's storage is placed before the link update runs, and the original's bytes stay where they are until the parent group's header switch (or the superblock repoint on a relocating commit) publishes the replacement. The space the deletion released is therefore reclaimed in the same commit's cleanup phase for a *later* commit to draw on, by the two mechanisms [Space reuse and truncation](#space-reuse-and-truncation) describes: reuse for an interior region, truncation for one that reaches the end of the file. A rotation loop in one session reaches a steady file size.

## Staged objects are addressable straight away

[`create_group`](crate::Group::create_group), [`create_group_with`](crate::Group::create_group_with) and [`create_dataset`](crate::Group::create_dataset) each return a handle onto the object they stage, and [`File::group`](crate::File::group) / [`File::dataset`](crate::File::dataset) / [`Group::group`](crate::Group::group) / [`Group::dataset`](crate::Group::dataset) find it by name from the same session. A nested schema is therefore built and its handles cached in one pass, with no commit in the middle:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("runs.h5");
# hdf5_pure::FileBuilder::new().write(&path)?;
use hdf5_pure::{File, MaxExtent};

let file = File::open_rw(&path)?;
let epoch = file.root().create_group_with("epoch", |g| {
    g.create_dataset("sys_time", |b| {
        b.with_data::<u64>(&[])
            .with_shape(&[0])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[512]);
    });
})?;

let mut sys_time = epoch.dataset("sys_time")?; // before the commit
assert_eq!(sys_time.shape()?, vec![0]);
sys_time.append_staged(|a| { a.append(&[1u64, 2, 3]); })?;

file.commit()?;
assert_eq!(sys_time.read::<u64>()?, vec![1, 2, 3]); // the same handle
# Ok::<(), hdf5_pure::Error>(())
```

Such a handle *addresses* the object: it cannot read bytes the file has yet to hold. What it does before the commit:

| Through a handle onto a staged object | Before [`commit`](crate::File::commit) |
| --- | --- |
| [`Group::create_group`](crate::Group::create_group) / [`create_group_with`](crate::Group::create_group_with) / [`create_dataset`](crate::Group::create_dataset) / [`delete`](crate::Group::delete) / [`set_attr`](crate::Group::set_attr) / [`remove_attr`](crate::Group::remove_attr) | stages, exactly as on a committed group |
| [`Group::group`](crate::Group::group) / [`dataset`](crate::Group::dataset), [`groups()`](crate::Group::groups) / [`datasets()`](crate::Group::datasets) / [`iter_groups()`](crate::Group::iter_groups) / [`iter_datasets()`](crate::Group::iter_datasets) | the staged members |
| [`Dataset::shape`](crate::Dataset::shape) / [`maxshape`](crate::Dataset::maxshape) / [`dtype`](crate::Dataset::dtype) / [`datatype`](crate::Dataset::datatype) / [`is_chunked`](crate::Dataset::is_chunked) / [`filters`](crate::Dataset::filters) | what the builder settled |
| [`Dataset::append_staged`](crate::Dataset::append_staged) | the elements join the pending creation |
| [`Dataset`](crate::Dataset) reads ([`read`](crate::Dataset::read) and related readers, [`attrs`](crate::Dataset::attrs)), [`Group::attrs`](crate::Group::attrs) | [`Error::NotCommitted`](crate::Error::NotCommitted) |
| [`Dataset::append`](crate::Dataset::append) / [`append_raw`](crate::Dataset::append_raw) / [`buffered_appender`](crate::Dataset::buffered_appender) | [`Error::NotCommitted`](crate::Error::NotCommitted): no bytes to grow in place |
| [`Dataset::write`](crate::Dataset::write) / [`write_staged`](crate::Dataset::write_staged) / [`set_attr`](crate::Dataset::set_attr) / [`remove_attr`](crate::Dataset::remove_attr) | [`Error::NotCommitted`](crate::Error::NotCommitted) |

[`append_staged`](crate::Dataset::append_staged) on a pending dataset extends its staged element buffer. This supports contiguous datasets and finite maximum extents. Supply variable-length or object-reference elements through the creation builder.

After [`commit`](crate::File::commit) the same handles read and write the objects in the file. A commit that fails before it publishes discards the staged edits instead, as does [`discard_staged_edits()`](crate::File::discard_staged_edits), and the same handles then return [`StagingWithdrawn`](crate::Error::StagingWithdrawn).

These handles are ordinary [`Group`](crate::Group) and [`Dataset`](crate::Dataset) handles, so each **holds the file's exclusive OS lock alive**: `let ds = root.create_dataset(..)?` holds the lock for as long as `ds` lives, where `root.create_dataset(..)?;` drops it at the semicolon. Reopening the file (mandatory on Windows, where the lock is not advisory) fails until the handle is dropped. See [`File::close`](crate::File::close) for the rule.

Only a path the session **named** is addressable this way, and every group on the way to an addition has to be in the file already or staged in the same session. [`create_dataset("a/b")`](crate::Group::create_dataset) with no `a` anywhere stages, and the commit rejects the whole batch with [`Error::EditUnsupported`](crate::Error::EditUnsupported) ([#533](https://github.com/CramBL/hdf5-pure/issues/533)). Stage the group by name ([`create_group("a")`](crate::Group::create_group)) before the dataset, which gives the commit its parent and hands you a handle on it.

Two more rules follow from what [`commit`](crate::File::commit) itself does. A creation whose name **collides** with a link the commit keeps is rejected *where it is staged*, before the commit runs, because there would be no new object for the handle to address: [`create_dataset("existing")`](crate::Group::create_dataset) returns [`Error::EditUnsupported`](crate::Error::EditUnsupported) unless the same session also deletes that link. A second creation at a path the session **already staged** one at is rejected there too, since one name cannot mean two objects: the staged set is indexed by path, so the handle would report the first creation's shape and datatype as the second one's. Staging the same *group* twice is the exception and stays allowed, since both calls refer to one group, which is how attributes and children are added to a group already staged. And deleting something the session staged and has not committed **withdraws** that staging, its attributes, appends and staged children with it, since there is no link in the file to unlink. Where the file does hold a link at the path, the plain deletion of it is what remains. A handle onto a withdrawn creation reports [`Error::StagingWithdrawn`](crate::Error::StagingWithdrawn) from then on: it refers to nothing, and never resolves to whatever the file holds at that path. A commit that fails before it publishes and [`discard_staged_edits()`](crate::File::discard_staged_edits) withdraw every staged creation in the same way.

A deletion carries a group's whole subtree away, but only a commit that builds that group **again** puts anything back under it. So [`delete("g")`](crate::Group::delete) plus [`create_dataset("g/x")`](crate::Group::create_dataset) with no new `g` is a batch the commit rejects, and until then `g`'s own children still own their names, so reads and listings of them keep working. The root cannot be deleted.

[Replacing an object](#replacing-an-object) reads the same before the commit as after: the path refers to the replacement, and not to the object being removed. A deletion on its own hides nothing, since the object is in the file until the commit runs, and reads through it keep working.

[`StagedGroup`](crate::StagedGroup), which [`create_group_with`](crate::Group::create_group_with)'s closure receives, describes a whole subtree in one call, and a group that is not committed is reachable by name as well. Its methods return `&mut Self` for chaining and hand back no handles, so look the object up by name once the closure has returned.

## Appending to an unlimited dataset

[`Dataset::append_staged`](crate::Dataset::append_staged) grows an existing rank-1 chunked dataset within its finite or unlimited maximum extent, including filtered datasets. The closure configures an [`AppendBuilder`](crate::AppendBuilder), whose append methods concatenate input in call order.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("log.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data(&[5, 6, 7])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[4]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let file = File::open_rw(&path)?;
file.dataset("samples")?
    .append_staged(|a| {
        a.append(&[8, 9, 10, 11]);
    })?;
file.commit()?;
# drop(file);
# assert_eq!(File::open(&path)?.dataset("samples")?.read::<i32>()?, vec![5, 6, 7, 8, 9, 10, 11]);
# Ok::<(), hdf5_pure::Error>(())
```

Complete chunks retain their addresses. The writer encodes appended chunks and a partial trailing chunk when present, then rebuilds the index from their records. Growth is limited by the maximum first dimension, and the datatype, fill value, filter pipeline, and attributes are preserved.

On anchor-sized version 2 object headers without creations, deletions, or copies in the same commit, [`File::commit`](crate::File::commit) writes new and rewritten partial-tail chunks and the rebuilt chunk index before updating the dataspace and layout messages at the dataset's existing header address. Relocating commits write replacement storage before publishing the grown dataset through the root. Publication uses the file's exclusive lock.

### Eligibility

The engine supports single-chunk, Fixed Array, and Extensible Array indexes on rank-1 datasets. Multiple hard links are supported on fixed-header commits over anchor-sized version 2 object headers, while relocating commits require a single hard link. Unsupported indexes, incompatible filters, sparse chunk grids, and growth beyond that maximum return [`Error::AppendUnsupported`](crate::Error::AppendUnsupported) before publication. Inspect storage with [`is_chunked`](crate::Dataset::is_chunked), [`maxshape`](crate::Dataset::maxshape), [`chunk_shape`](crate::Dataset::chunk_shape), and [`filters`](crate::Dataset::filters) before staging an append. The [reading guide](crate::_guide::reading#chunking-filters-and-append-eligibility) lists these accessors.

Typed appends require compatible datatypes and preserve the stored datatype. Fixed byte arrays
require matching dimensions and base types, with byte order ignored for one-byte fixed-point
leaves. [`FixedAscii`](crate::FixedAscii) strings require null-padded ASCII storage of the same
width. Other typed datatypes must match exactly. Mixing element types in one builder is rejected.
The [generic I/O guide](crate::_guide::generic_io#appending-fixed-width-elements) has examples for
fixed-width elements.

[`append_raw`](crate::Dataset::append_raw) appends element bytes in the dataset's datatype.
Its length must be a whole multiple of the element size. One-byte fixed-point leaves are
byte-order agnostic. Other numeric leaves must be little-endian. Variable-length and reference
leaves are rejected.

This section mirrors [`examples/append_dataset.rs`](https://github.com/CramBL/hdf5-pure/blob/main/examples/append_dataset.rs). Run it with `cargo run --example append_dataset`.

### Streaming appends

[`append_staged`](crate::Dataset::append_staged) rebuilds the dataset's chunk index on each
[`commit`](crate::File::commit) and updates an anchor-sized version 2 header at its existing
address (while the editor relocates the header for undersized single-link version 2 headers,
copies, or creations, deletions, or undersized headers under non-persistent `Page` allocation). For
version 1 dataset headers, the editor falls back to the relocating path and returns
[`Error::EditUnsupported`](crate::Error::EditUnsupported). For repeated immediate writes,
open the file once with [`File::open_rw`](crate::File::open_rw) and append through a
[`Dataset`](crate::Dataset) handle, which works on single-block and continuation-backed version
2 headers whether the dataspace message resides in chunk 0 or a continuation block. For an unlimited Extensible Array, the writer extends the index without rebuilding it and
reads the affected blocks and trailing chunk. For a finite Single Chunk index, the writer prepares
the whole chunk and replaces it separately from its predecessor.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("log.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data(&[5, 6, 7])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[4]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let file = File::open_rw(&path)?;
let mut samples = file.dataset("samples")?;
samples.append(&[8i32, 9, 10, 11])?;
samples.append(&[12i32, 13])?; // any length, from any length
file.close()?;
# drop(samples);
# assert_eq!(File::open(&path)?.dataset("samples")?.read::<i32>()?.len(), 9);
# Ok::<(), hdf5_pure::Error>(())
```

The caller addresses datasets by name through one open file. With ordinary write buffering, the
writer orders payloads before their references and publishes the new dataspace dimension after the
index updates. The writer preserves publication order under either [`SyncPolicy`](crate::SyncPolicy)
and forces durability at each barrier under the default policy.
[Choosing the fsync cadence](#choosing-the-fsync-cadence) describes durability timing.
Explicit [page buffering](#letting-pages-live-longer) has separate interruption guarantees.

An eligible empty dataset may have an undefined Extensible Array header address. The first
nonempty write initializes its header and index block using the layout's creation parameters.
The editor publishes ownership and EOF for the complete pair before linking it from the dataset
layout, then synchronizes the reference before appending values. Construction of either buffered
appender, buffering without a write, empty operations, and dropping an empty appender leave index
and element storage unallocated.

An append may start at an unaligned length under a lossless pipeline. The writer decodes the partial
tail, extends it, and places the replacement separately from its predecessor. It publishes the new
index record after placing the payload and recording the EOF needed to cover it. After confirming
the index publication, the editor retires the predecessor's complete allocation: the full chunk
size for unfiltered storage, or the index record's actual stored size for filtered storage, including
filter-exempt payloads. Under a lossless pipeline, the live prefix is preserved.

A partial tail stored under a lossy pipeline (ZFP or float D-scale scale-offset) is rejected by
default, because re-encoding it can change values already published in that tail. Under
[`PartialEdgeFiltering::Skip`](crate::PartialEdgeFiltering::Skip), the writer stores partial tails
unfiltered and permits them to grow. With a lossy pipeline, completing an exempt tail requires two
reference replacements. The editor retires the original allocation after confirming its raw
replacement, then retires the intermediate raw allocation after confirming the filtered record
published after the new extent.

[`Dataset::append_with_options`](crate::Dataset::append_with_options) and its raw and staged counterparts accept [`AppendOptions`](crate::AppendOptions). Setting [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow) through [`with_lossy_tail_reencoding`](crate::AppendOptions::with_lossy_tail_reencoding) permits rewriting a filtered lossy partial tail. Each rewrite can introduce additional quantization error in previously published values. The options apply to the supplied append, or to every write during a buffered appender's lifetime. They are not stored in the file, so reopening the file does not change the default.

An immediate append with that permission can publish the replacement tail's index record before its new length. If interrupted there, a reader at the old length can observe re-quantized values. The file remains readable, but preserving old tail values and publishing the length is not one atomic operation. Complete chunks preceding the tail retain their storage.

The appended length may be unaligned under a lossless pipeline. Finite-index growth must remain
within the maximum first dimension. A Single Chunk maximum must also fit within one chunk. The
writer checks the complete request before writing a batch.

The SWMR writer requires an unfiltered Extensible Array and chunk-aligned lengths and appends.
It leaves published chunks unchanged while concurrent readers may access them.

Immediate appends require a rank-1 chunked dataset with an unlimited Extensible Array or a finite
Single Chunk or Fixed Array index and a re-encodable filter pipeline. Finite datasets may have
several hard links to the same object. The editor checks complete, disjoint storage ownership
before replacing finite chunk storage and caches reachable object-header identities until a
commit. The file-level gates are listed in [the tables above](#choosing-a-write-path).

For an eligible empty Extensible Array, the writer initializes an unallocated index on the first
nonempty write. For absent chunks in a finite index, it fills the existing prefix from the
dataset's fill value before appending. Missing Fixed Array headers, data blocks, and pages are
initialized from the recorded geometry before publishing their references. Empty operations leave
unallocated storage unchanged.

Eligible retired tails are reusable during the session. Admission and persistence follow the
[space-reuse rules](#space-reuse-and-truncation), including strategy, threshold, and PAGE class
requirements. The editor consumes retirement records after confirmed replacements and coalesces
eligible ranges into allocator state.

This section mirrors [`examples/append_streaming.rs`](https://github.com/CramBL/hdf5-pure/blob/main/examples/append_streaming.rs). Run it with `cargo run --example append_streaming`.

### Buffered appends

[`Dataset::append`](crate::Dataset::append) writes each batch immediately, with barriers governed by [`SyncPolicy`](crate::SyncPolicy). A caller appending fewer elements than a chunk holds can buffer them to reduce file writes.

[`Dataset::buffered_appender`](crate::Dataset::buffered_appender) returns a [`BufferedAppender`](crate::BufferedAppender) that buffers appended elements in memory. It is this crate's equivalent of libhdf5's raw-data chunk cache: buffered elements remain in memory and are written to the file only when the appender flushes or writes a completed chunk.

[`Dataset::into_buffered_appender`](crate::Dataset::into_buffered_appender) consumes the dataset and returns an [`OwnedBufferedAppender`](crate::OwnedBufferedAppender). It can be stored in a struct without a lifetime parameter and retains the editing session after the original [`File`](crate::File) is dropped. Both ownership forms use the same buffering and recovery rules.

[`Dataset::buffered_appender_with_options`](crate::Dataset::buffered_appender_with_options) and its [consuming counterpart](crate::Dataset::into_buffered_appender_with_options) use the supplied policy for automatic writes, partial flushes, finish, and drop. With [`LossyTailReencoding::Allow`](crate::LossyTailReencoding::Allow), an appender can resume a filtered lossy partial tail and repeatedly publish partial chunks. That policy applies for the appender's lifetime and does not change other append calls, including calls made after reopening the file.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("telemetry.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data::<f64>(&[])
#     .with_shape(&[0])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[1024]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let file = File::open_rw(&path)?;
let mut samples = file.dataset("samples")?;
let mut appender = samples.buffered_appender()?;
for batch in 0..1000 {
    appender.append(&[f64::from(batch); 100])?; // buffered; writes once a chunk fills
}
appender.finish()?;                             // the partial tail reaches the file here
# drop(samples);
# drop(file);
# assert_eq!(File::open(&path)?.dataset("samples")?.shape()?, vec![100_000]);
# Ok::<(), hdf5_pure::Error>(())
```

Once at least one chunk's worth of new elements is buffered, the appender writes a prefix ending at a chunk boundary and retains the remainder. An explicit flush can write the partial tail, subject to the filter policy. Completing an existing partial chunk with fewer new elements does not auto-trigger writing. Each write uses the immediate append path, including its quantization and interruption behavior when lossy-tail re-encoding is permitted.

Elements kept only in the buffer are lost on a crash. [`flush`](crate::BufferedAppender::flush) publishes the buffered tail and retains recovery access. [`finish`](crate::BufferedAppender::finish) flushes and consumes the appender, including on error. [`discard`](crate::BufferedAppender::discard) consumes it and returns the pending bytes without writing them. Dropping attempts a terminal flush unless a write has failed, and ignores its error. These operations have the same behavior for both ownership forms.

During automatic writes, partial flushes, and terminal flushes, the editor applies the immediate
append's allocation retirement contract. Manager publication and synchronization follow the
[space-reuse rules](#space-reuse-and-truncation) for both ownership forms.

By default, the writer rejects an existing filtered lossy partial tail during construction. A
default partial flush that would leave such a tail is rejected with its buffer retained. A partial
flush permitted by the selected policy can leave a tail for the next write to rewrite. Under
[`PartialEdgeFiltering::Skip`](crate::PartialEdgeFiltering::Skip), partial tails stay unfiltered until
complete.

The session rejects staged edits to a live appender's dataset or an ancestor, and a second appender on the same dataset, with [`Error::EditUnsupported`](crate::Error::EditUnsupported). For datasets opened by path, unrelated edits and commits are allowed. Appender writes leave those edits pending, and unrelated commits preserve the buffer and claim. An appender over a dataset handle reached by object reference blocks all staged edits and other appenders.

[`File::close`](crate::File::close) closes the shared session without flushing live appender buffers. Appending, flushing, and finishing after closure return [`Error::FileClosed`](crate::Error::FileClosed), including with empty input or an empty buffer. Previously buffered bytes remain available through [`unwritten`](crate::BufferedAppender::unwritten) or [`discard`](crate::BufferedAppender::discard).

A **SWMR** writer requires the appended length to be chunk-aligned as well, so it can never write a partial trailing chunk. [`buffered_appender`](crate::Dataset::buffered_appender) rejects such a session outright, and never takes elements it could not flush.

The appender copies each call's input into its pending buffer. Before writing, it also copies the write prefix. For a large batch, two batch-sized internal buffers can coexist with the caller's input and the append operation's working memory. Removing written elements does not shrink the pending buffer's capacity. That is a different bound from the one [`Dataset::append`](crate::Dataset::append) gives ([Bounded-memory appends](#bounded-memory-appends)), which is independent of how much a single call appends.

This section mirrors [`examples/append_buffered.rs`](https://github.com/CramBL/hdf5-pure/blob/main/examples/append_buffered.rs). Run it with `cargo run --example append_buffered`.

### Bounded-memory appends

[`File::open_rw`](crate::File::open_rw) appends to a latest-format file through bounded positioned I/O.
The writer uses positioned I/O to read and patch the object header, affected index blocks, and
trailing chunk. For large Extensible Array appends, the writer batches whole chunks and publishes
each extent after its data and references. The writer holds caches and a few chunks for payload
preparation, independently of the complete input length.

For Single Chunk appends, the writer prepares the whole logical chunk. Before the first append,
the editor analyzes reachable storage, with temporary allocation facts and cached object-header
identities. This metadata memory can grow with the number of identified objects and allocations.
The editor retains the header identities until a commit. The editor uses the same
ownership analysis for Fixed Arrays. The writer prepares the affected chunks and entry windows,
then emits missing pages with bounded scratch. Checksum updates read each affected checksummed body
in bounded
windows, including a whole unpaged data block when necessary.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("huge-log.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data(&[5, 6, 7])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[4]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let file = File::open_rw(&path)?;
let mut samples = file.dataset("samples")?;
samples.append(&[8i32, 9, 10, 11])?;
file.close()?;
# drop(samples);
# assert_eq!(File::open(&path)?.dataset("samples")?.read::<i32>()?.len(), 7);
# Ok::<(), hdf5_pure::Error>(())
```

Bounded editing **does** grow a file that persists its free space, a genuine paged file (`H5F_FSPACE_STRATEGY_PAGE`) included, seeding the on-disk free-space managers on open and rewriting them at [`File::close`](crate::File::close), with paged appends kept page-homogeneous (raw and metadata in separate pages). The [file-space strategy](crate::_guide::file_space) guide walks the paged details. Memory budgets are set with the same [`FileAccessProperties`](crate::FileAccessProperties) as the streaming reader, and cached metadata windows touched by an append are invalidated automatically, so reads through the same file never observe stale bytes.

The metadata cache is **off** by default, which is why a bounded session's resident memory starts near zero and not near the file's size. [`FileAccessProperties::with_metadata_cache(MetadataCacheConfig::new(bytes))`](crate::FileAccessProperties::with_metadata_cache) turns it on to pin the metadata a long append loop keeps re-reading, against a byte budget you choose and that never scales with the file's length. [`File::metadata_cache_stats`](crate::File::metadata_cache_stats) reports the hit rate and occupancy that say whether the budget was the right one.

## How it works

For commits without copies over version 1 and version 2 object headers (excluding creations, deletions, and undersized relocations under non-persistent [`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page)), [`commit()`](crate::File::commit) plans each edited object and touched parent group without reading or rewriting untouched ancestors or siblings. It writes any new datasets, new groups, relocated headers for undersized single-link objects, new chunks, chunk indexes, contiguous allocations, continuation chunks, global heap collections, or dense attribute and link storage first, publishes any EOF growth or updated free-space managers, clears any cached symbol-table entry in the parent symbol-table node or version 0/1 superblock root entry before switching a converted group, writes the live header updates, same-length contiguous overwrites, and new or replaced links (followed by any relocated root superblock write, link removals, and reference-count decrements), updates supported stored references to relocated headers, and finally reclaims dying storage, superseded chunks, chunk indexes, replaced partial tail chunks, contiguous extents, continuations, dense storage, symbol-table storage, and session-local variable-length global heap collections. On a failure before live publication or in-place mutation begins, the editor rolls back allocator state and truncates any growth. On a failure after live publication or in-place mutation begins, it returns [`Error::CommitInterrupted`](crate::Error::CommitInterrupted) and marks the editing session uncertain until close and reopen.

For commits with copies, or creations, deletions, or undersized headers under non-persistent `Page` allocation, [`commit()`](crate::File::commit) falls back to the relocating path: it appends each new dataset (its data blob and object header) and each new group, then appends rewritten object headers for every touched group and its ancestors up to the root (omitting any deleted links), and finally repoints the superblock at the new root.

With persistent [`FsmAggr`](crate::FileSpaceStrategy::FsmAggr), the editor can reuse the original
root-header allocation when it is below the free-section threshold and both headers occupy one
chunk of the same size. It first publishes the replacement root, then copies that header into
the reserved original extent and publishes its location. This requires a tree proved free of
object references and an original root without an incoming hard link. Other object headers
follow ordinary threshold admission.

Without an explicit page buffer, the editor writes and `fsync`s each replacement before publishing
its address in the superblock. A failure before the first publication leaves the previous root
readable. During root-header reclamation under [`SyncPolicy::Always`](crate::SyncPolicy::Always),
the committed replacement root remains readable while the editor copies it into the reserved
original extent. Under [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose), the editor orders
writes against process failures, defers synchronization until explicit sync or close, and holds
freed space back from reuse, manager updates, and truncation until a durability barrier runs.
See [Choosing the fsync cadence](#choosing-the-fsync-cadence).

Staged commits can reorder writes across publication barriers when using an
[explicit page buffer](#letting-pages-live-longer). Immediate appends drain pending writes at
allocation and reference publication boundaries.

**Edit validation runs before the first content write.** A validation error leaves the file on disk untouched. In a non-persistent PAGE session recovering from a publication error, the editor first drains pending writes from the preceding attempt.

A rejected [`commit()`](crate::File::commit) leaves the file as it found it and discards the staged set: [`has_staged_edits()`](crate::File::has_staged_edits) returns `false`, and a later commit applies none of the rejected batch. A staging call that returns an error stages nothing, a [`create_group_with`](crate::Group::create_group_with) whose closure had already recorded several edits included.

Which errors arrive where follows from that: a dataset is validated as it is staged, so a bad shape, a missing datatype or an unsupported combination is reported by [`create_dataset`](crate::Group::create_dataset) or [`write_staged`](crate::Dataset::write_staged) itself, while anything that has to read the file is reported by [`commit()`](crate::File::commit): a value overwrite that is not the on-disk datatype or shape, a deletion that overlaps another edit, a target that does not exist.

A value overwrite replaces element bytes and nothing else, so a builder that sets more than that, chunking, filters, an extensible shape, an attribute, a fill value, or a fill time, is rejected by the staging call. [`with_vlen_strings`](crate::DatasetBuilder::with_vlen_strings) is not one of them: overwriting a variable-length-string dataset places a fresh global heap collection and resolves the staged element references against it, on a contiguous, compact, or chunked (including filtered) dataset alike.

Overwriting the same dataset again reclaims the collection the previous overwrite placed, so rotating a dataset's strings within a session reaches a steady file size. An overwrite reclaims only this session's own placements, and only while nothing else can reach them: an in-file [`copy`](crate::File::copy) of a variable-length dataset re-emits its element references verbatim, so the copy refers to the same collections the source does. Any copy, or any raw-bytes write ([`with_raw_data`](crate::DatasetBuilder::with_raw_data)) over a datatype that reaches a heap address, gives up the reclaim for the rest of the session. Supplying raw bytes also drops whatever staging described the bytes they replace, so the two cannot be combined to slip past that. An overwrite never reclaims the collections a dataset held when the session *opened*, since whatever wrote the file owns them, so [`repack`](crate::repack()) is what recovers those.

[`with_path_references`](crate::DatasetBuilder::with_path_references) is rejected, because its staged element bytes are placeholder addresses only a newly created dataset resolves. That is a rejection of the builder, not of the datatype it produces: a reference dataset is still overwritten by supplying bytes that need no resolving ([`with_reference_data`](crate::DatasetBuilder::with_reference_data), [`with_raw_data`](crate::DatasetBuilder::with_raw_data)). An object reference supplied as an address is screened at [`commit`](crate::File::commit) against the objects that commit deletes and the headers it rewrites elsewhere, the same ground a path target is checked on. [Object references the file already stores](#object-references-the-file-already-stores) has the screening rules.

## Choosing the fsync cadence

By default, the editor calls `fsync` at every durability barrier and at
[`File::close`](crate::File::close). Recycling root or manager metadata can require several
publications in one commit, each with barriers before and after the superblock write. A caller
configures the cadence with [`SyncPolicy`](crate::SyncPolicy) through
[`FileAccessProperties`](crate::FileAccessProperties).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("log.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data::<f64>(&[])
#     .with_shape(&[0])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[256]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::{File, FileAccessProperties, SyncPolicy};

let file = File::open_rw_with_options(
    &path,
    FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
)?;

let mut samples = file.dataset("samples")?;
for batch in 0..1000 {
    samples.append(&[f64::from(batch); 64])?;  // no fsync
}
drop(samples);
file.close()?;   // applies staged edits and requests durability
assert_eq!(File::open(&path)?.dataset("samples")?.shape()?, vec![64_000]);
# Ok::<(), hdf5_pure::Error>(())
```

With ordinary write buffering, successful commits and appends issue their writes to the operating
system under either policy. Immediate appends also drain explicit page buffers at publication
boundaries. Staged commits can retain page-buffered writes after returning.
[Write gathering](#write-gathering) describes these boundaries. Because
[`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose) holds freed space back from reuse until
synchronization and skips root-header reclamation and flat manager tail recycling during ordinary
commits, the resulting file layout can differ from [`SyncPolicy::Always`](crate::SyncPolicy::Always)
while holding the same objects and values.

Under [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose), the editor keeps space freed by commits
and immediate append retirements excluded from session reuse, persisted free-space manager updates,
and file truncation until a durability synchronization makes the freeing superblock durable. Without
this holdback, a later allocation or truncation could overwrite or discard bytes referenced by the
last durable superblock. [`File::sync()`](crate::File::sync) synchronizes pending writes and
releases deferred freed space into reusable session space, and the editor synchronizes
automatically once deferred freed bytes reach 16 MiB during a commit or immediate append.

Three things are given up, and they are worth separating:

- **Power-loss ordering.** With the barriers gone, a machine that loses power mid-commit can have the superblock repoint on disk without the data it points at.
- **Deferred write errors.** On a filesystem that allocates late, a write that will fail at writeback still returns success, and the `fsync` is where the `ENOSPC` or `EIO` surfaces. Skip it and a commit the filesystem cannot complete returns `Ok`, with nothing left to report it.
- **Cross-host visibility.** "Another process sees it" is the page cache, so it holds on a local filesystem. Under NFS's close-to-open semantics a client may hold writes until a flush, so a reader on another host, a SWMR reader included, may not see them.

### Why the last one is not optional

[`File::sync()`](crate::File::sync) issues pending writes and synchronizes file content and metadata
to durable storage under every synchronization policy. After an unconfirmed editing operation,
the editor can reject appends, commits, or synchronization with
[`Error::AllocationPublicationUncertain`](crate::Error::AllocationPublicationUncertain). The editor
discards queued storage writes in that state, excluding them from later teardown. Close and reopen
the file before editing again. An interrupted file can fail to reopen.

New staged edits remain pending for [`commit()`](crate::File::commit), and elements held by a
[`BufferedAppender`](crate::BufferedAppender) require its [`flush()`](crate::BufferedAppender::flush)
first.

In a non-persistent PAGE session, a successful sync also verifies and adopts pending publication. If recovery changes the root, existing dataset and group handles opened by path resolve their objects again on their next read. Address-only handles return [`Error::StaleHandle`](crate::Error::StaleHandle). An ordinary sync with no root change preserves handle revisions.

Successful [`close()`](crate::File::close) applies staged edits, finalizes free-space managers and
tail truncation with durability barriers, and synchronizes the final writes under either policy.
When deferred freed space is pending under [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose),
teardown first synchronizes pending writes and releases that freed space before finalizing.
Dropping the last handle discards staged edits and attempts the same finalization and
synchronization without reporting errors. The editor excludes
discarded writes from teardown in sessions rejected with
[`Error::AllocationPublicationUncertain`](crate::Error::AllocationPublicationUncertain). In
nonpersistent PAGE sessions, the editor verifies pending publication through its separate
recovery path.

Clearing the SWMR-write flags requires a barrier at teardown. If the clear is lost, plain
opens return [`Error::FileMarkedInUse`](crate::Error::FileMarkedInUse) until
[`File::clear_status_flags`](crate::File::clear_status_flags) clears the flags after the writer
has stopped. SWMR readers can follow the flagged file.

The whole-file paths are outside all of this: [`FileBuilder::write`](crate::FileBuilder::write) and [`repack`](crate::repack()) never `fsync` under either policy, since each writes a file and hands it over, with no editing session to hold.

The default is [`SyncPolicy::Always`](crate::SyncPolicy::Always), which is every guarantee described above this section.

## Write gathering

The editor gathers pending byte ranges and combines those within the same page when flushing.
With default buffering, general editor barriers drain the gathered writes. Immediate appends also
use allocation and reference publication boundaries: payloads and new index blocks are issued
before their references, and recorded EOF covers complete allocations before those references
are published. Dataspace growth follows the data and index updates.

Under [`SyncPolicy::Always`](crate::SyncPolicy::Always), the editor synchronizes content before
references and synchronizes file metadata when EOF changes. Under
[`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose), these boundaries issue writes without
requesting durability. The ordering applies to process interruption. Torn physical metadata
writes can produce an unreadable file.

### Letting pages live longer

An explicit page buffer permits staged commit writes to remain buffered across general ordering
barriers and across operations:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("ring.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("t0").with_data(&[0]);
# builder.write(&path)?;
use hdf5_pure::{File, FileAccessProperties, SyncPolicy};

let file = File::open_rw_with_options(
    &path,
    FileAccessProperties::new()
        .with_sync_policy(SyncPolicy::OnClose)
        .with_page_buffer_size(4 << 20),
)?;
# file.close()?;
# Ok::<(), hdf5_pure::Error>(())
```

Immediate appends drain this buffer at their allocation and reference publication boundaries.
A successful append has issued its writes to the operating system. Staged commits can retain
writes until the byte budget is reached, explicit synchronization is requested, or the session
closes. The final file bytes are independent of the buffering budget.

A page buffer requires:

- A budget of at least the file-space page size on PAGE files, or 4 KiB on other files
- Persisted free space on PAGE files
- A version-3 superblock
- [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose)

The editor rejects incompatible settings with [`Error::EditUnsupported`](crate::Error::EditUnsupported).
SWMR writers reject page buffering. [`File::create_with_options`](crate::File::create_with_options)
rejects an incompatible creation/access pair before writing the file.

### Choosing a budget

The byte budget limits pending ranges. Reaching it drains every range, so a smaller budget can
increase the number of writes within a long append batch. Separate small append calls drain at
their own publication boundaries even when the budget could hold more.

A nonzero page-buffer budget replaces the default gathering budget. Staged commit writes can
remain resident across operations, while successful appends drain pending writes before returning.

### Interrupted page-buffered sessions

Staged commit references can be issued before their content when an explicit page buffer is
flushed in address order. An interruption can leave a root pointing at missing metadata or a
dataset pointing at incomplete values.

The editor marks the superblock for the lifetime of a page-buffered session. It synchronizes the
mark at open and clears it during successful closure. After an interruption, ordinary opens
return [`Error::FileMarkedInUse`](crate::Error::FileMarkedInUse) while the mark remains.
[`File::clear_status_flags`](crate::File::clear_status_flags) permits inspection after the writer
has stopped, without guaranteeing data integrity.

[`WriteMarkPolicy::AllowSnapshot`](crate::WriteMarkPolicy::AllowSnapshot) permits a read-only open
on the caller's assertion that the writer has flushed and the stored bytes form a readable state.
It does not permit a second writer. [`File::sync`](crate::File::sync) or successful closure issues
pending writes and requests durability.

## Supported targets and formats

Contiguous and chunked datasets (with any filter the whole-file writer supports), compact-link groups, and dense-link groups are supported. The editor accepts the following formats:

- Version 0, 1, 2, and 3 superblocks.
- Single- and multi-chunk object headers. Relocating rewrites collapse multi-chunk headers into a single chunk, while fixed-header updates on anchor-sized version 1 and version 2 headers rewrite single-block headers in place or switch between single-chunk and continuation-backed layouts at the existing header address.
- A symbol-table group keeps its symbol-table storage across attribute-only edits on the fixed-header path and converts to compact or dense link storage behind its header when its links change (requiring a single hard link). On the relocating fallback path, a version 1 group converts to a version 2 header. Adding and deleting are supported on these older files, and copying a version-1 object is not.

The editor rejects anything it cannot reproduce faithfully, with [`Error::EditUnsupported`](crate::Error::EditUnsupported), and never degrades a file silently:

- A file whose superblock is not located at its base address, a relocated or malformed userblock layout. (A canonical userblock, such as a MATLAB v7.3 `.mat` file's 512-byte userblock, is supported: addresses are read and written relative to the base and the userblock bytes are preserved.)
- Dense link storage with heap filters, huge or tiny heap objects, heap IDs other than seven bytes, or Link messages longer than 4096 bytes. Link names must be valid UTF-8 for the editor's paths.
- Editing a **group with more than one hard link**, or one whose link count cannot be established because the file's links cannot be walked, on a relocating commit. A relocating commit rebuilds a dirty group's object header at a fresh address and repoints the link it resolved the group through, and every other link would be left pointing at the old header, which the same commit frees. The rejection reaches an edit *below* such a group too, since every ancestor on the edited path is rebuilt. The same rule governs a relocating dataset write, append, or attribute edit. On commits without copies over anchor-sized version 1 and version 2 object headers (excluding creations, deletions, and undersized relocations under non-persistent `Page` allocation), the editor updates headers at their existing addresses without rebuilding ancestors, so multi-hard-linked groups and datasets remain editable unless an undersized header requires relocation or a symbol-table group converts its links. The root group is exempt, since the superblock addresses it and no link does. Deleting a link is unaffected, since it relocates nothing.
- Copying an existing version-1 object.
- Across files ([`copy_from`](crate::File::copy_from)): variable-length or reference datasets and attributes, and shared (committed/SOHM) header messages, which cannot be reproduced verbatim in another file.
- Editing the attributes of an object whose attribute message is a **shared (SOHM) record**, and moving or removing an object header the file's shared-message index lists. A file that shares messages is read and edited otherwise. What a commit cannot do is change the table's reference count or repoint the index, so it rejects the two edits that would need to. [`repack`](crate::repack()) rewrites such a file with every message stored inline ([#417](https://github.com/CramBL/hdf5-pure/issues/417)).
- Copying a dataset whose elements live in **external files** (`H5Pset_external`), in either direction. It carries the same address-less contiguous layout a never-written dataset does, which is copied as the empty storage it is, so the External Data Files message tells the two apart, where the address cannot ([#336](https://github.com/CramBL/hdf5-pure/issues/336)).

[`Error::EditUnsupported`](crate::Error::EditUnsupported) carries the reason as its payload.

## Object references the file already stores

Non-persistent PAGE commits require a tree proved free of object references. The reference updates described below apply to other editing sessions.

An object reference is an object-header address stored in a dataset element or an attribute value.
On fixed-header commits over anchor-sized version 1 and version 2 object headers, the editor keeps each edited header at its existing
address, so stored references to those objects remain valid without repointing. When a fixed-header
commit relocates an undersized version 1 or version 2 header, or when a relocating commit rebuilds dirty object headers
at fresh addresses and updates their hard links, the editor walks
the committed tree after publication and updates supported stored references to the relocated objects. Fixed-header
commits clear the session's reference-free proof so a subsequent relocating commit or undersized-header relocation checks for
stored references.

Two things decide what the repointing walk reaches. **Where the bytes are**: a contiguous or compact dataset's elements, and an attribute held in the object header, and none of a chunked dataset's chunks, a dense (fractal-heap) attribute, or one held as a shared (SOHM) record. A version 1 object header is read by a different parser that reaches element data and stops short of an attribute's value. Version 1 is the format libhdf5 and h5py write by default, so this is the common case, and not a legacy corner. And **what the datatype is**: an 8-byte object reference, an array of them, a compound holding one, and any nesting of those two, and none of an object reference wider than 8 bytes, a dataset-region reference, a variable-length reference (how the dimension-scale attribute `DIMENSION_LIST` is encoded), or an enumeration over one.

Everything outside that is left exactly as it was, since rejecting it would ban editing such a file at all, because every relocating commit rebuilds its root group ([#324](https://github.com/CramBL/hdf5-pure/issues/324)).

That argument covers what a file already is, and not what an edit makes it. An attribute edit that would move an attribute holding a *repointable* reference out of the object header, where this walk reaches it, into a heap, where it would not, is **rejected** ([#102](https://github.com/CramBL/hdf5-pure/issues/102)): a later relocating commit could no longer repoint that reference when its target moves. The rejection costs one edit, and the file stays editable. An attribute whose references this walk never repointed anyway, a `DIMENSION_LIST`, a region reference, one wider than 8 bytes, moves freely, and an object the file already stored densely is rebuilt as it is.

A reference whose target the commit **deletes** is left alone too, and for a different reason: the object is gone, and HDF5 has no rule that turns a reference to it into something else. libhdf5 behaves the same way.

The cost is one pass over the file's objects per commit, so it scales with the object count and not with the file's size. A session that proves a file is free of references skips the pass on every later commit, until it stages something that could introduce one.

## Space reuse and truncation

With persistence enabled under PAGE, or under `FsmAggr`, the space a deletion frees is reused for later writes within a session, so add/delete churn keeps the file bounded. If a freed run reaches the end of the file, the file is truncated to where that run starts, so [`File::file_size()`](crate::File::file_size) reports the shorter length and not a high-water mark. On a paged file the end of allocation stays a whole number of pages, so what comes back is whole pages. Under [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose), the editor holds freed space back from reuse, manager updates, and truncation until [`File::sync()`](crate::File::sync), session closure, or an automatic synchronization at 16 MiB of deferred freed bytes.

Under [`FileSpaceStrategy::Aggr`](crate::FileSpaceStrategy::Aggr), staged edits and immediate appends use separate metadata and raw aggregates with 2048-byte refill blocks. Unused reservations remain available across commits within the session. A clean close or drop releases unused aggregate space at EOA after publishing the shorter EOA with the current root, unless publication is uncertain. Both `Aggr` and [`FileSpaceStrategy::None`](crate::FileSpaceStrategy::None) discard freed extents. `None` allocates at the end of the file and retains its length after deletion.

Under [`FileSpaceStrategy::FsmAggr`](crate::FileSpaceStrategy::FsmAggr), ordinary read-write sessions
try reusable freed space before the metadata or raw aggregate for staged edits and nonpersistent
appends, including when the file has no recorded strategy. During persistent appends, the editor
releases aggregate spare through manager publication and allocates exact extents. Abandoned aggregate spare is tracked subject to
the free-section threshold. Active reservations are excluded from persisted free sections. A commit
may surrender both windows when their spare permits releasing a larger dead suffix, or when recycling
sub-threshold persistent manager storage. Persistent close or drop returns unused spare through
replacement managers before truncating, provided publication completed successfully. Reopening starts
with empty aggregate windows. SWMR sessions under `FsmAggr` use no classic aggregates.

Two things stay behind. A file that persists its free space rewrites its free-space managers on every commit and cannot put them where the previous set still is, so a few of those blocks' worth of the run is kept for the commits that follow. A run that would give back less than it keeps is left where it is, since trimming the top off a hole the next write was about to fill costs more than it returns. The result is that the file ends just above its last live allocation, and a delete can still make a file longer: recording free space on disk costs metadata that has to go somewhere, and libhdf5 grows a file to persist its managers too.

With persistence enabled under PAGE, or under `FsmAggr`, everything a commit writes can go into freed space: object headers, contiguous data, a chunked dataset's chunk data and index, and a dense attribute heap. Each needs a region large enough to hold it whole, so a dataset larger than every free region is written past the end of the file, never split across two holes.

Contiguous and chunked datasets (chunk index plus chunk data) and whole group subtrees, with compact or dense link storage, are reclaimed. Version 2 B-tree chunk indexes are reclaimed with their raw chunk allocations. Dense attribute and link storage that becomes dead is reclaimed: its name index, its optional creation-order index, and its fractal heap. On a paged file all of these B-tree blocks remain metadata, while dataset chunks remain raw data. For global heap collections that hold variable-length data, fixed-header commits reclaim session-local collections placed for deleted or replaced datasets once their last hard link is removed (without scanning pre-session collections, provided no copy or raw-bytes address write invalidated session heap tracking), while relocating commits scan reachable objects and reclaim any collection when only deleted objects refer to it, leaving every collection allocated when the editor cannot read each object that can refer to one. Reclaim is best-effort: storage whose blocks cannot be enumerated exhaustively, such as a managed heap block with an active filter this crate does not decode, is left as dead bytes, which never risks freeing a region still in use. Supported huge objects and fractal heaps with their own free-space managers are reclaimed when complete ownership and valid metadata are established.

For a fractal heap with a managed-space free-space manager, reclamation includes the manager
header and the complete allocated section list, including reserved capacity. The editor
validates the header, the used section-list bytes, and their checksums. The sections
recorded within that manager describe logical heap space and are excluded from file-space
reclamation. Invalid or unsupported manager metadata prevents reclamation of the heap.

Before editing or reclaiming a checksummed fractal-heap direct block, the editor verifies the
complete block's checksum. Read-only heap
object lookups may read only a block prefix and the object bytes. Those bounded reads
validate structural fields and object bounds without establishing the complete block's checksum
integrity. In a filtered heap, the whole direct block is read and decoded for a lookup, and the
editor validates the checksum on the decoded bytes.

In a persistent paged file ([`FileSpaceStrategy::Page`](crate::FileSpaceStrategy::Page)), PAGE separates raw-data allocations from metadata allocations. An array chunk index allocated beside its chunk data shares that raw-data allocation. Version 2 B-tree chunk indexes remain metadata. An allocation is served from free space of the page type it is writing, or from a page that is wholly free, so reuse cannot make metadata and raw data share a page. From a recognized generic-large PAGE section, complete interior pages are seeded as raw pages, while partial edges remain unclassified. Freed index storage with an established metadata page type follows the metadata reuse rules. A partial-page region whose type remains unknown or has conflicting evidence is unavailable for reuse until the whole page is free.

The editor places persistent extension and manager blocks in reusable free space where they fit,
or appends them when no region is large enough. Under `FsmAggr`, it can recycle a contiguous allocation
for its extension and managers that is smaller than the threshold by publishing a replacement
elsewhere first. It then rewrites the reserved allocation and publishes it again if the metadata fits,
without admitting that allocation as ordinary free space. Larger replacements follow ordinary
allocation and threshold admission. After publication, the editor may move trailing managers into
earlier free space and truncate the file. The [file-space guide](crate::_guide::file_space)
describes the conditions for fixed-width root updates to reach a stable length across sessions.

An immediate [`Dataset::append`](crate::Dataset::append), including a
[`BufferedAppender`](crate::BufferedAppender) flush, draws on reusable free space. In a persistent
session, the editor writes provisional payloads and new index blocks before publishing replacement
free-space managers that exclude their complete allocations. It publishes the extension and EOF
and completes the allocation barrier before linking references. Unissued free intervals remain
recorded under the configured threshold policy, including reusable PAGE tails. The object root
and unrelated staged edits are preserved.

During persistent appends, the editor releases aggregate spare through manager publication and
allocates exact extents.
Manager rewrites occur at allocation boundaries, and loading and serialization depend on the number
of free sections. An interruption after ownership publication can leave actual allocations
unreferenced. Previously stranded speculative space cannot be recovered from missing ownership
records. The [file-space guide](crate::_guide::file_space) describes these publication boundaries.

The SWMR writer allocates at the end of the file because readers can be using earlier storage.
A dataset written into a fragmented file can occupy several holes. Sequential reads fetch each
chunk separately, while adjacent chunks can be coalesced. [`repack`](crate::repack()) restores a
single run.

For persistent files, the editor publishes remaining retirement changes in the free-space managers
during [`File::commit`](crate::File::commit) or clean session closure. A commit with no staged edits
includes this work, even when replacements reused existing storage and left EOF unchanged. The
editor retains confirmed retirements if a later phase or manager cleanup fails. Allocations that
may remain referenced after uncertain publication stay unavailable for reuse, and the editor may
defer manager cleanup. Under [`SyncPolicy::Always`](crate::SyncPolicy::Always), call
[`File::commit`](crate::File::commit) before [`File::sync`](crate::File::sync) to include pending
manager updates in an explicit synchronization. Under [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose),
call [`File::sync`](crate::File::sync) first to release deferred freed space into reusable space,
then [`File::commit`](crate::File::commit) or [`File::close`](crate::File::close) to publish the
updated managers.

Non-persistent PAGE sessions retain freed extents without reuse or truncation. Under the default strategy, freed space is reused within the open session and forgotten on close. For a file created with `H5Pset_file_space_strategy(persist = true)`, freed space is recorded on disk and survives a reopen, which the [file-space strategy](crate::_guide::file_space) guide sets out. For a guaranteed shrink that rewrites the whole file compact across a reopen, use [`repack`](crate::repack()), and the [repack](crate::_guide::repack) guide has the options.

## Verifying edits

Reopen the file with [`File::open`](crate::File::open) to confirm the edits landed:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# let mut sensors = builder.create_group("sensors");
# sensors.create_dataset("pressure").with_data(&[101.3_f32]);
# builder.add_group(sensors.finish());
# builder.write(&path)?;
# let editing = File::open_rw(&path)?;
# let editing_root = editing.root();
# editing_root.create_group_with("run2", |g| {
#     g.set_attr("kind", AttrValue::AsciiString("trial".into()));
# })?;
# editing_root.create_dataset("run2/signal", |b| {
#     b.with_data(&[1.0, 2.0, 3.0]);
# })?;
# editing.copy("temperature", "temperature_backup")?;
# editing_root.delete("sensors/pressure")?;
# editing.commit()?;
# drop(editing_root);
# drop(editing);
use hdf5_pure::{AttrValue, Error, File, FormatError};

let file = File::open(&path)?;
let signal = file.dataset("run2/signal")?.read::<f64>()?;
let backup = file.dataset("temperature_backup")?.read::<f64>()?;
let run2_attrs = file.group("run2")?.attrs()?;

assert_eq!(signal, vec![1.0, 2.0, 3.0]);
assert_eq!(backup, vec![22.5, 23.1, 21.8]);
assert_eq!(run2_attrs["kind"], AttrValue::AsciiString("trial".into()));

let err = file.dataset("sensors/pressure").unwrap_err();
let Error::Format(FormatError::PathNotFound(missing)) = &err else {
    panic!("expected PathNotFound, got {err:?}");
};
assert_eq!(missing, "sensors/pressure");
# Ok::<(), hdf5_pure::Error>(())
```

For background on the append-and-repoint design, see the [crate documentation](crate).
