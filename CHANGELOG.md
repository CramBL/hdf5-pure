# Changelog

All notable changes to this crate are documented here.

Entries from `[Unreleased]` onward are grouped by change kind (`### Breaking changes`, `### Added`,
`### Changed`, `### Deprecated`, `### Fixed`, and `### Performance`), with `####` topic subheadings
on large sections. This crate follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
under Cargo's pre-1.0 conventions: a `0.x.0` bump may be breaking, `0.x.y` is not.

## [Unreleased]

### Breaking changes

- `Group::attrs` and the matching dataset method replace `BTreeMap` with a lazy `Attrs`
  iterator, and `attr_datatypes` is removed
  ([#1850](https://github.com/hdf5-pure/hdf5-pure/pull/1850)).
- `Attribute::value` rejects earlier variable-length string attribute handles with elements using
  `Error::StaleHandle` after a commit or a committing `File::close_weak`
  ([#1849](https://github.com/hdf5-pure/hdf5-pure/pull/1849)).
- `MetadataBytes::into_vec`, `AttrValue::to_i64s`, and the other allocating `AttrValue` numeric
  accessors are now fallible and report allocation failures as errors
  ([#1833](https://github.com/hdf5-pure/hdf5-pure/pull/1833)).
- `FileBuilder::create_group` and related group, attribute, and committed-datatype builder methods
  no longer return a detached builder, `Result`, or `()`, and `FinishedGroup` and `add_group`
  are removed
  ([#1827](https://github.com/hdf5-pure/hdf5-pure/pull/1827)).
- `LinkPhaseChange::builder` and its builder types are replaced by direct compile-time and
  runtime constructors on `LinkPhaseChange` and `LinkThresholds`
  ([#1819](https://github.com/hdf5-pure/hdf5-pure/pull/1819)).
- `DatasetBuilder::with_compound_values` and the fixed-width string and data-producer setters
  no longer return `Result`, deferring errors to finalization or staging
  ([#1817](https://github.com/hdf5-pure/hdf5-pure/pull/1817)).

### Added

- `Group::timestamps` and the matching dataset and named-datatype methods read stored object
  header timestamps as `ObjectTimestamps` ([#1855](https://github.com/hdf5-pure/hdf5-pure/pull/1855)).
- `Group::attrs_in_order` and the matching dataset method iterate attributes in a selected
  `IterationOrder` ([#1850](https://github.com/hdf5-pure/hdf5-pure/pull/1850)).
- `Attribute::raw_data` and the matching name and creation-order accessors inspect an opened
  attribute's stored bytes, name, and creation-order index
  ([#1849](https://github.com/hdf5-pure/hdf5-pure/pull/1849)).
- `Group::attribute_creation_order` and the matching dataset method inspect attribute
  creation-order policies ([#1849](https://github.com/hdf5-pure/hdf5-pure/pull/1849)).
- `Group::commit_datatype` and the matching staged-group, committed-attribute, and dataset-creation
  methods stage committed datatypes and reference them from attributes and new datasets when editing
  HDF5 files ([#1836](https://github.com/hdf5-pure/hdf5-pure/pull/1836)).
- `StagedGroup::with_link_phase_change` and the matching link creation-order method configure link
  policies for groups staged during in-place editing
  ([#1835](https://github.com/hdf5-pure/hdf5-pure/pull/1835)).
- `Group::create_soft_link` and the matching external-link and staged-group methods stage soft and
  external links when editing HDF5 files
  ([#1834](https://github.com/hdf5-pure/hdf5-pure/pull/1834)).
- `FileBuilder::create_soft_link` and the matching external-link and group-builder methods stage
  soft and external links when creating new HDF5 files
  ([#1830](https://github.com/hdf5-pure/hdf5-pure/pull/1830)).
- `File::create_properties` reads creation properties from an open file, and `FileBuilder`
  configures root-group link policies directly
  ([#1829](https://github.com/hdf5-pure/hdf5-pure/pull/1829)).
- `Group::links` and related link and object methods lazily inspect group links through `Link`,
  read link creation-order policies, and open groups, datasets, and committed datatypes through
  `Object` ([#1807](https://github.com/hdf5-pure/hdf5-pure/pull/1807),
  [#1813](https://github.com/hdf5-pure/hdf5-pure/pull/1813)).

### Fixed

- Fixed `File::commit` assigning link creation-order values out of staging order when multiple
  links are staged on a tracked group in one commit
  ([#1835](https://github.com/hdf5-pure/hdf5-pure/pull/1835)).
- Fixed `File::dataset` and related path operations accepting object paths containing NUL bytes
  ([#1808](https://github.com/hdf5-pure/hdf5-pure/pull/1808)).

### Performance

- Reduced metadata I/O and lookup work for `File::dataset` and related path lookups in
  symbol-table groups ([#1812](https://github.com/hdf5-pure/hdf5-pure/pull/1812)).
- Reduced repeated metadata reads during `Group::datasets` and related dense group and attribute
  scans ([#1811](https://github.com/hdf5-pure/hdf5-pure/pull/1811)).

## [0.49.0] - 2026-12-30

This is the first release in a long time to focus on API ergonomics and durability, and with that come many breaking changes. The in-place editing engine is rewritten to fix a defect present since 0.28.0, where a commit could leave a stored object reference pointing at freed space and made every commit slower as the file grew. Editing already held up to power loss better than libhdf5, and this release takes another major step: object headers are updated at their existing addresses, and metadata writes and edits are aligned to 512-byte physical sectors so that a torn write cannot corrupt them, while an editing session uses bounded memory however large the file is. Across the public API, error-prone types and methods are replaced with validated types, accessors, and stricter signatures. Most replaced APIs are deprecated and keep working, while APIs that were broken or partly broken are removed. The coming releases continue to refine and clean up the API, and a later rewrite of the editing engine is planned to add a metadata write-ahead log, with the goal of reaching the durability of databases such as SQLite and PostgreSQL.

### Breaking changes

#### Reading

- `File::close` drops the storage handle and releases any OS file lock immediately, so
  reads, writes, and `File::refresh` through surviving handles return `Error::FileClosed`.
  `File::close_weak` keeps reads open across surviving handles until they drop
  ([#1771](https://github.com/hdf5-pure/hdf5-pure/pull/1771)).
- `File::open` takes a shared OS lock, so editing or overwriting a file that is open for reading,
  even in the same process, fails with `Error::FileLocked`, as does reading a file being edited.
  Drop every reader handle first, or read through the `File::open_rw` file
  ([#1653](https://github.com/hdf5-pure/hdf5-pure/pull/1653)).
- `Dataset::read_raw_region` and the string region reader replace their `start` and
  `count` slices with a `Hyperslab` selection, and region reads reject datasets with rank above 32
  ([#1598](https://github.com/hdf5-pure/hdf5-pure/pull/1598)).
- `Dataset::read_raw_rows` and the string row reader replace their clamped
  `start_row` and `num_rows` parameters with a strict `RangeBounds<u64>` row range
  ([#1598](https://github.com/hdf5-pure/hdf5-pure/pull/1598)).
- `Layout::Contiguous` replaces its optional `u64` address field with
  `ContiguousStorage` to distinguish allocated, external, and unallocated storage, and
  `Layout::Chunked` adds a partial-edge filtering policy field. Staged datasets report their
  planned layout, chunk shape, and chunk index before commit
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `Chunk` replaces its public fields with accessors returning borrowed coordinates,
  a `PhysicalAddress`, and a byte count, storing coordinates up to rank 4 inline
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `ChunkFilterView` inspection methods take `self` by value
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `Group::attrs` and related attribute-reading methods replace `HashMap` with
  `BTreeMap` ([#1557](https://github.com/hdf5-pure/hdf5-pure/pull/1557)).
- `File::open` and `File::open_with_options` read files on demand with positioned I/O
  without buffering the whole file in memory. Configured metadata caches apply, and reads fetch live
  regions as accessed ([#1515](https://github.com/hdf5-pure/hdf5-pure/pull/1515)).
- `File::open_swmr` and `File::open_swmr_with_options` read files on demand with
  positioned I/O without buffering the whole file in memory. Configured metadata caches apply, and
  `File::refresh` updates the file length and superblock without re-reading dataset storage while
  invalidating cached metadata on success ([#1515](https://github.com/hdf5-pure/hdf5-pure/pull/1515)).
- `File::as_bytes` is removed ([#1515](https://github.com/hdf5-pure/hdf5-pure/pull/1515)).

#### Writing and repacking

- `FileBuilder` rejects `DatasetBuilder::with_reference_data` and raw bytes of a datatype that
  contains references. `DatasetBuilder::with_path_references` writes object references in a new
  file ([#1655](https://github.com/hdf5-pure/hdf5-pure/pull/1655)).

#### In-place editing and durability

- `Error::StagingWithdrawn` is renamed to `Error::CreationDiscarded`
  ([#1663](https://github.com/hdf5-pure/hdf5-pure/pull/1663)).
- `File::open_rw` and related read-write and SWMR-writer constructors always edit
  through bounded positioned I/O without buffering the whole file in memory, and read-write opens
  support files with version 0 or 1 superblocks, userblocks, and nonpersistent paged file-space
  allocation. These sessions apply configured metadata caches and split large non-SWMR immediate
  appends into chunk-aligned batches ([#1516](https://github.com/hdf5-pure/hdf5-pure/pull/1516)).
- `MemoryStrategy` is removed, with its access property and the type and `File`
  method that reported a session's backing
  ([#1516](https://github.com/hdf5-pure/hdf5-pure/pull/1516)).

#### File-space management

- `FileSpaceInfo` replaces its public fields with getters, and its page size and
  page-end metadata threshold become optional
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FileSpaceSettings::new` is replaced by a constructor per strategy, and
  `with_persistence` and `with_threshold` move to `ManagedFileSpaceSettings`
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `PersistedFreeSections` replaces its combined free-section container with direct
  section iteration, emptiness, count, and free-byte accessors across its managers
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FreeSpaceManagerRole` is marked `#[non_exhaustive]` and implements `Display`
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `AddressRange` and the free-section types bound their address type parameter with
  `Address` on the type definitions ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).

#### Datatypes, dataspaces, and filters

- `Filter::parameters` replaces its borrowed return type with a value and is `const`
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `FilterParameters` implements `Copy`, replaces its scale-offset wrapper payload
  with `ScaleOffset`, removes `Pending`, and adds LZF and fixed-rate ZFP variants. Staged datasets
  report their configured filter parameters before commit, and empty Deflate client data parses as
  level 6 ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `ScaleOffsetParameters` is removed from the public API
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `Filter::name` is renamed to `Filter::recorded_name`
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `FormatError::UnsupportedFilter` replaces its raw `u16` filter identifier with a
  typed `FilterId` and optional recorded filter name
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `H5Compound` and its field-level trait replace per-element datatype decoding with
  an associated `Decoder` type and decoder constructor, write encoded bytes into `&mut [u8]`
  slices, and return `CompoundType` from `H5Compound::datatype`
  ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `CompoundTypeBuilder::with_size` replaces `u32` with `NonZeroU32`, and
  `CompoundTypeBuilder::build` and its explicit-offset counterpart return `CompoundType`
  ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `EnumTypeBuilder::build` returns `EnumerationType`, and
  `FormatError::EnumMemberValueRange` replaces its `i64` member value with `Box<i128>`
  ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `EnumTypeBuilder::with_base` and `EnumTypeBuilder::value` are removed
  ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- The `CompoundType` trait is renamed to `H5Compound`, and `CompoundField` to
  `H5CompoundField` ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `Datatype` wraps its string, opaque, compound, reference, enumeration, and array
  variants, along with variable-length sequences, in validated payload structs
  ([#1375](https://github.com/hdf5-pure/hdf5-pure/pull/1375),
  [#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- The `ReferenceType` enum is renamed to `ReferenceKind`
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `CompoundMember` and `EnumMember` replace their public fields with accessors and
  change member names from `String` to `DatatypeMemberName` checked byte strings
  ([#1390](https://github.com/hdf5-pure/hdf5-pure/pull/1390),
  [#1393](https://github.com/hdf5-pure/hdf5-pure/pull/1393),
  [#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `Datatype::type_size` and `Datatype::element_size` are removed
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `FixedPointLayout::bit_precision` and the floating-point layout precision accessor
  replace `u16` with `NonZeroU16` ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FixedPointLayout::precision` is removed
  ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FloatingPointType::new` is removed
  ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `VariableLengthStringType::padding` and the character-set accessor replace
  borrowed references with values and are `const`
  ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `MaxExtent` replaces its enum variants with a validated struct whose finite
  constructor rejects `u64::MAX` with `FormatError::InvalidMaxExtent`
  ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FillTime` removes its `#[repr(u8)]` representation, raw-byte conversions, and
  variant predicate methods ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FilterDisposition::BypassedRaw` is renamed to `PipelineBypassed`
  ([#1474](https://github.com/hdf5-pure/hdf5-pure/pull/1474)).

#### Core types

- `Superblock` replaces its public fields with `const` accessors and types its
  end-of-file address as `EofAddress` ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `SuperblockStatus` is removed from the public API, along with the internal
  superblock status accessor, setters, and write-mark flag constructors
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `OBJECT_HEADER_MESSAGE_MAX` is removed from the public API
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `MessageType::Unknown` and the deprecated CamelCase constants on `MessageType`
  are removed ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).

#### MATLAB (.mat)

- The `mat` module is gated behind the opt-in `mat` Cargo feature, and `serde`
  enables MATLAB serialization only when combined with `mat` without implying `std`. In-memory
  `mat` and `num-complex` operations build in `no_std` with `alloc`, while writer and file-path
  entry points require `std` ([#1563](https://github.com/hdf5-pure/hdf5-pure/pull/1563)).
- `mat::Options` replaces its public fields with `const` builders and accessors,
  implements `Copy`, and removes its unused unsupported-value and row-major policy fields and
  enums ([#1563](https://github.com/hdf5-pure/hdf5-pure/pull/1563)).
- `mat::userblock::verify_header` replaces its `&'static str` error with
  `MatError::InvalidUserblock` ([#1563](https://github.com/hdf5-pure/hdf5-pure/pull/1563)).
- Internal submodules of `mat` are private, removing duplicate module paths and
  low-level helper submodules while keeping public MATLAB items at `mat`, `mat::userblock`, and
  `mat::complex` ([#1563](https://github.com/hdf5-pure/hdf5-pure/pull/1563)).

#### `no_std` and Cargo features

- The `checksum` Cargo feature is removed across the workspace. The library
  verifies metadata checksums in every configuration
  ([#1560](https://github.com/hdf5-pure/hdf5-pure/pull/1560)).
- Removed the `std` Cargo feature from `hdf5-pure-core`. Its error types, including
  `FormatError`, implement `core::error::Error` in every configuration
  ([#1316](https://github.com/hdf5-pure/hdf5-pure/pull/1316)).

### Added

#### Reading

- `Hyperslab` represents dataset region selections inline for up to 32 dimensions from range
  arrays, slices, tuples, or start and count slices, with optional per-dimension strides
  ([#1598](https://github.com/hdf5-pure/hdf5-pure/pull/1598)).
- `Dataset::read_region` and the matching row-window method decode selected elements into any
  `H5Element` type from a `Hyperslab` or row range, checking bounds and datatype compatibility
  without clamping ([#1598](https://github.com/hdf5-pure/hdf5-pure/pull/1598)).
- `FormatError::InvalidRegionRange` and the related stride error variants report invalid ranges,
  zero strides, mismatched stride counts, and out-of-bounds strided regions in dataset selections
  ([#1598](https://github.com/hdf5-pure/hdf5-pure/pull/1598)).
- `Group::attr` and the matching dataset method open a single attribute by name as an
  `Attribute` handle that exposes its stored dataspace, datatype, and decoded value without
  decoding sibling attributes. Value decoding returns `Error::AttributeDatatypeUnsupported` for
  datatypes without an `AttrValue` representation
  ([#1592](https://github.com/hdf5-pure/hdf5-pure/pull/1592)).
- `ChunkCacheConfig::is_enabled` reports whether decompressed chunk or chunk-index caching is
  enabled ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `MetadataCacheConfig::with_max_bytes` sets the total metadata-cache byte budget while clamping
  the entry cap ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FormatError::BTreeV1ChunkKeyOrder` reports a version 1 chunk B-tree node with a child whose
  left key is greater than or equal to its right key
  ([#1460](https://github.com/hdf5-pure/hdf5-pure/pull/1460)).
- `FormatError::InvalidAttributePadding` reports a nonzero padding byte between the fields of a
  version 1 attribute message ([#1435](https://github.com/hdf5-pure/hdf5-pure/pull/1435)).

#### Writing and repacking

- `CreationOrder` configures link creation-order tracking and indexing for new root and nested
  groups, numbering links in attachment order and leaving creation order untracked by default
  ([#1594](https://github.com/hdf5-pure/hdf5-pure/pull/1594)).
- `LibVer::V200` names HDF5 2.0 and is the new `LibVer::LATEST`, and an upper bound of `V200`
  allows native complex datatypes ([#1588](https://github.com/hdf5-pure/hdf5-pure/pull/1588)).
- `DatasetBuilder::with_vlen_ascii_strings` writes variable-length strings with the ASCII
  character set, without checking that the text is ASCII
  ([#1662](https://github.com/hdf5-pure/hdf5-pure/pull/1662)).
- `DatasetBuilder::with_data_producer` stages a contiguous dataset whose raw element bytes are
  generated on demand in fixed-element blocks during file emission, avoiding full-dataset
  buffering. It requires a fixed-size, self-contained datatype without variable-length or
  reference elements, unfiltered contiguous storage with fixed geometry, and no element checksum
  ([#1488](https://github.com/hdf5-pure/hdf5-pure/pull/1488)).
- `FileBuilder` and the related builder, writer, and source types implement `Debug`, leaving out
  element data ([#1683](https://github.com/hdf5-pure/hdf5-pure/pull/1683)).

#### In-place editing and durability

- `DatasetBuilder::with_path_references` resolves object references to copy destinations staged in
  the same commit when the copy is placed in the same parent group, a deeper parent group, or a
  lexicographically earlier parent group at the same depth. Copy destinations in shallower or
  lexicographically later parents and descendants inside copied group subtrees remain rejected
  ([#1753](https://github.com/hdf5-pure/hdf5-pure/pull/1753)).
- `Error::CommitInterrupted` reports a commit failure after mutating live metadata and exposes
  the interrupting error as its source, leaving the editing session uncertain
  ([#1608](https://github.com/hdf5-pure/hdf5-pure/pull/1608)).
- `File::discard_staged_edits` discards the staged edits without committing and leaves immediate
  appends in place ([#1583](https://github.com/hdf5-pure/hdf5-pure/pull/1583)).
- `File::copy_from` accepts streaming, custom-source, and read-write files as copy sources in
  addition to buffered files, reading the committed state of a read-write source
  ([#1515](https://github.com/hdf5-pure/hdf5-pure/pull/1515)).

#### File-space management

- `FileSpaceInfo::settings` returns the effective `FileSpaceSettings` of a recorded message
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FileSpacePageSize` converts into `u64`, and it and `FileSpaceStrategy` implement `Display`
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FileBuilder::with_file_space_settings` and `RepackOptions::with_file_space_settings` accept a
  `ManagedFileSpaceSettings` without a `build` call
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `FreeSections::iter` and its emptiness and `IntoIterator` methods support direct iteration over
  free sections ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).

#### Datatypes, dataspaces, and filters

- `FilterId::name` returns the canonical lowercase name of a named filter variant in `const`
  contexts, `FilterId` implements `Display`, and the filter identifier types implement lossless
  `From` conversions ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `ZfpRate` is exported unconditionally without the `zfp` feature, and `ZfpRate` and the Deflate
  compression level type implement ordering, `Display`, and lossless numeric `From` conversions
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `ScaleOffset` implements `Display`, formatting integer modes as `integer(<minbits>)` and
  floating-point decimal-scaling modes as `float-dscale(<decimals>)`
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- `H5CompoundField` is implemented for `FixedAscii<N>` and fixed-size arrays `[T; N]` of
  compound fields, allowing fixed-width ASCII strings and fixed-size arrays as tuple and compound
  fields ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `CompoundType::builder` and the matching explicit-size and offset-width builder methods
  construct validated `CompoundType` values from `hdf5-pure-core`, including `no_std` builds with
  `alloc` ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `EnumerationType::builder` and the typed integer member setters on `EnumTypeBuilder` construct
  validated `EnumerationType` values over any `FixedPointType` from `hdf5-pure-core`
  ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- `Datatype::numeric_kind` classifies a standard little-endian or big-endian IEEE 754 binary32 or
  binary64 or full-width integer datatype into a `NumericKind` variant in `const` contexts
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `Datatype::f32` and the matching `const` scalar constructors build little-endian floating-point
  and signed and unsigned integer `Datatype` values
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `Datatype::stored_size` and the offset-independent fixed-size query return the nonzero element
  size of a `Datatype` in bytes, using the supplied `OffsetWidth` for variable-length descriptors
  and arrays of them ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `Datatype` implements `From` for each of its twelve variant payload types, and `Datatype` and
  the related compound, enumeration, and variable-length types implement `Eq`
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `EnumMember::from_bytes` constructs an enumeration member from a byte slice, storing values up
  to eight bytes inline ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `FormatError::InvalidArrayRank` reports an array datatype with an invalid rank
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `FixedPointType::signed` reports whether a fixed-point datatype uses two's complement
  representation ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FloatingPointType::f32` and the matching `const` IEEE 754 floating-point and native complex
  constructors, along with the IEEE 754 binary16 layout constant, are available on the numeric
  datatype types ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `StringPadding`, `CharacterSet`, and `ReferenceKind` implement `Copy`, `Eq`, and `Hash`, and
  `DatatypeByteOrder` implements `Hash`
  ([#1454](https://github.com/hdf5-pure/hdf5-pure/pull/1454),
  [#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `Dataspace` and its kind enum are exported as public types for validated scalar, simple, and
  null shapes ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).
- `FillTime` implements `Hash` ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).

#### Core types

- `EofAddress` is exported as a public address type for a superblock's encoded end-of-file
  address ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `Address` is exported as a public sealed trait for generic checked byte arithmetic across
  coordinate address types ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `BaseAddress::new` and the matching `const` constructor, zero constants, and zero-base query
  are available on the public address types
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `BaseAddress` implements `Ord`, and the public address, address-range, and superblock-width
  types and the superblock-version and status-flag enums implement `Hash`
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- `DecodedRelativeAddress::to_relative` in `hdf5-pure-core` converts decoded addresses to relative
  address bits at a selected address width, rejecting oversized defined addresses and collisions
  with the undefined marker ([#1236](https://github.com/hdf5-pure/hdf5-pure/pull/1236)).

#### MATLAB (.mat)

- `MatTimetable::row_times` returns the row times of a timetable built from a sample rate or time
  step, computed from its start and step as MATLAB does
  ([#1207](https://github.com/hdf5-pure/hdf5-pure/pull/1207)).

#### `no_std` and Cargo features

- `File` and related portable reading, building, streaming-source, data-producer, and dataset-hash
  verification APIs are available in `no_std` builds with `alloc`. Filesystem paths, in-place
  editing, `std::io` adapters, and repacking require the `std` feature
  ([#1559](https://github.com/hdf5-pure/hdf5-pure/pull/1559)).
- `Box<S>` implements `Source` in `no_std` builds with `alloc`. `hdf5-pure-core` exports
  `Source` with its metadata-cache configuration and statistics types
  ([#1499](https://github.com/hdf5-pure/hdf5-pure/pull/1499)).

### Changed

#### Reading

- `File::open` and related opening and SWMR refresh methods reject malformed superblock
  extension headers, shared-message table errors, and unsupported must-understand extension
  messages, while leaving File Space Info decoding lazy on read-only opens
  ([#1789](https://github.com/hdf5-pure/hdf5-pure/pull/1789)).
- `ChunkCacheStats::misses` and its derived lookup and hit-rate accessors exclude chunks counted
  as oversize ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- `Dataset::read_raw_region` and related region reads prune version 1 chunk B-tree traversal to
  intersecting subtrees when chunk index caching is disabled. Version 1 chunk B-tree reads also
  validate internal key order, chunk offset alignment, and zero trailing offsets across full and
  pruned traversals ([#1460](https://github.com/hdf5-pure/hdf5-pure/pull/1460)).

#### Writing and repacking

- `FileBuilder::finish` and the related file-writing and repacking operations pad each emitted
  group, dataset, and committed-datatype object header chunk 0 to at least the minimum size
  needed for an Object Header Continuation message and place those of at most 512 bytes within
  one 512-byte physical sector, falling back to single-page placement under paged allocation
  when neither the current nor the next page holds a single-sector slot. The writer tracks
  alignment gaps according to the configured file-space strategy and threshold
  ([#1613](https://github.com/hdf5-pure/hdf5-pure/pull/1613)).
- `FileBuilder::with_libver_bounds` writes the format of the lower bound, where it wrote the
  newest one the bounds allow. Newer content such as a chunked dataset uses its own format while
  the upper bound allows it, and the other writers follow the same rule
  ([#1588](https://github.com/hdf5-pure/hdf5-pure/pull/1588)).
- `FileBuilder` stores the strings of variable-length string attributes in global heap collections
  shared across the file, and `repack` in collections shared across each object. Each starts
  another 4096-byte collection once a string does not fit the newest one
  ([#881](https://github.com/hdf5-pure/hdf5-pure/pull/881)).

#### In-place editing and durability

- `File::commit` reclaims only session-local global-heap collections placed or superseded by
  datasets and leaves pre-session collections and variable-length attribute collections allocated.
  `repack` reclaims dead pre-session heap space
  ([#1612](https://github.com/hdf5-pure/hdf5-pure/pull/1612)).
- `File::commit` updates version 1 and version 2 object headers whose chunk 0 is large enough
  for an Object Header Continuation message at their existing addresses across all staged edits,
  including same-file and cross-file copies and non-persistent paged files, preserving stored
  object references and avoiding whole-file object-graph walks or ancestor rebuilds. Relocations
  remain limited to undersized single-link headers, symbol-table link conversions require a
  single hard link, and copying version 1 objects remains unsupported
  ([#1608](https://github.com/hdf5-pure/hdf5-pure/pull/1608),
  [#1609](https://github.com/hdf5-pure/hdf5-pure/pull/1609),
  [#1610](https://github.com/hdf5-pure/hdf5-pure/pull/1610),
  [#1611](https://github.com/hdf5-pure/hdf5-pure/pull/1611),
  [#1612](https://github.com/hdf5-pure/hdf5-pure/pull/1612)).
- `Dataset::append` and the buffered append methods support files with version 0 or version 1
  superblocks and version 1 object headers on files without a userblock or non-persistent paged
  allocation ([#1611](https://github.com/hdf5-pure/hdf5-pure/pull/1611)).
- `Dataset::append_staged` supports rank-1 datasets with version 1 B-tree chunk indexes when
  appending from a chunk boundary or with a staged overwrite
  ([#1611](https://github.com/hdf5-pure/hdf5-pure/pull/1611)).
- A `File::commit` that returns an error clears the staged edits. A rejected commit used to keep
  them for another commit ([#1583](https://github.com/hdf5-pure/hdf5-pure/pull/1583)).

#### Datatypes, dataspaces, and filters

- `Dataset::filters` reads filter identifiers directly from the filter pipeline message without
  validating filter client data ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- Scale-offset integer encoding (`ScaleOffset::Integer`) honors explicit positive minimum bit
  widths below the datatype's bit width, truncating offsets that exceed that width, and rejects
  widths larger than the datatype's bit width. Repacking and lossless-filter checks treat only
  automatic (`0`) and full-width integer scale-offset modes as lossless
  ([#1572](https://github.com/hdf5-pure/hdf5-pure/pull/1572)).
- Pure constructors, builder setters, and accessors on `FixedPointType` and the related numeric,
  complex, and variable-length datatype types are marked `#[must_use]`
  ([#1568](https://github.com/hdf5-pure/hdf5-pure/pull/1568)).

#### Core types

- Pure constructors, builder setters, and accessors on `ChunkCacheConfig` and the related
  metadata-cache and free-section types are marked `#[must_use]`
  ([#1573](https://github.com/hdf5-pure/hdf5-pure/pull/1573)).
- Builder methods on `FileAccessProperties` and the related option types are marked `#[must_use]`
  ([#1683](https://github.com/hdf5-pure/hdf5-pure/pull/1683)).
- `MessageType` formats recognized identifiers as `MessageType::CONSTANT` and unrecognized
  identifiers as `MessageType::from_u16(0x...)` in `Debug` output
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- Pure getters and query methods on `PhysicalAddress` and the related address, range, width,
  superblock, message-type, and filter-mask primitives are marked `#[must_use]`
  ([#1567](https://github.com/hdf5-pure/hdf5-pure/pull/1567)).
- Error messages put each hint on its own line after `HINT: `. More of them quote paths, and fewer
  contain the names of types and functions
  ([#1664](https://github.com/hdf5-pure/hdf5-pure/pull/1664)).

#### `no_std` and Cargo features

- `DatasetBuilder::with_deflate` and related Deflate reads and writes work in `no_std` builds
  with `alloc` under the `deflate` Cargo feature (`miniz_oxide`). The `fast-deflate` feature
  enables the `flate2` (`zlib-ng`) backend on targets with the Rust standard library without
  implying `deflate`, taking precedence when both features are enabled
  ([#1561](https://github.com/hdf5-pure/hdf5-pure/pull/1561)).

### Deprecated

- `Error::HeapCompactionFailed` and its restoration-state enum are deprecated. Editing commits do
  not compact global-heap collections ([#1612](https://github.com/hdf5-pure/hdf5-pure/pull/1612)).
- `Error::CommitPartiallyApplied` and `Error::InconsistentReferenceCount` are deprecated. Editing
  commits do not produce these variants ([#1612](https://github.com/hdf5-pure/hdf5-pure/pull/1612)).
- `Dataset::read_f64` and the matching typed numeric whole-dataset, region, and row-window readers
  are deprecated in favor of `Dataset::read` and its generic region and row-window counterparts
  ([#1601](https://github.com/hdf5-pure/hdf5-pure/pull/1601)).
- `DatasetBuilder::with_f64_data` and the matching typed numeric dataset setters are deprecated in
  favor of `DatasetBuilder::with_data` ([#1601](https://github.com/hdf5-pure/hdf5-pure/pull/1601)).
- `DatasetBuilder::with_dtype` is deprecated in favor of setters that take the datatype with the
  contents. Path references in arrays or compounds have no other setter
  ([#1662](https://github.com/hdf5-pure/hdf5-pure/pull/1662)).
- `AppendBuilder::append_f64` and the matching typed numeric append methods are deprecated in favor
  of `AppendBuilder::append` ([#1601](https://github.com/hdf5-pure/hdf5-pure/pull/1601)).
- `DType` and `Dataset::dtype` are deprecated in favor of `Datatype` and `Datatype::numeric_kind`
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `make_f64_type` and the matching root scalar datatype constructor functions are deprecated in
  favor of the `const` scalar constructors on `Datatype`
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- `StoredAddress` and `DecodedStoredAddress` are deprecated aliases for `RelativeAddress` and
  `DecodedRelativeAddress` ([#1565](https://github.com/hdf5-pure/hdf5-pure/pull/1565)).
- `File::open_streaming` and its options constructor are deprecated aliases for `File::open`
  ([#1515](https://github.com/hdf5-pure/hdf5-pure/pull/1515)).

### Fixed

#### Reading

- Fixed `Group::datasets` and related group lookups returning `FormatError::PathNotFound` for a
  dense group without a name index or a non-group object header, which now return
  `FormatError::MissingDenseLinkNameIndex` and `FormatError::ObjectHeaderNotAGroup`
  ([#1699](https://github.com/hdf5-pure/hdf5-pure/pull/1699)).
- Fixed `Dataset::verify_provenance` failing when an unrelated attribute on the dataset is
  malformed or cannot be decoded
  ([#1698](https://github.com/hdf5-pure/hdf5-pure/pull/1698)).
- Fixed `Group::named_datatypes` and related datatype lookups failing on staged groups or
  ignoring staged edits and discarded group handles
  ([#1697](https://github.com/hdf5-pure/hdf5-pure/pull/1697)).
- Fixed `Group::datasets` and other group listings omitting staged children and replacements on
  groups reached by object reference
  ([#1697](https://github.com/hdf5-pure/hdf5-pure/pull/1697)).
- Fixed `Dataset::read` and other reads of datasets, attributes, and committed datatypes failing or
  returning wrong values while another thread edits the same file
  ([#1651](https://github.com/hdf5-pure/hdf5-pure/pull/1651)).
- Fixed `Group::datasets` and the other group listings omitting members, reporting them as another
  kind, or failing while another thread commits edits to the same file
  ([#1657](https://github.com/hdf5-pure/hdf5-pure/pull/1657)).
- Fixed `Group::iter_datasets` and related methods returning handles that report
  a discarded creation for a staged object committed before the handle is returned
  ([#1659](https://github.com/hdf5-pure/hdf5-pure/pull/1659)).
- Fixed `File::dataset` and related lookups failing while another thread commits edits to the same
  file ([#1659](https://github.com/hdf5-pure/hdf5-pure/pull/1659)).
- Fixed `Dataset::dereference` rejecting 2-byte and 4-byte object references and checking
  undefined or out-of-range reference addresses only against `u64::MAX`
  ([#1617](https://github.com/hdf5-pure/hdf5-pure/pull/1617)).
- Fixed `Group::datasets` and related group listings, path lookups, and group deletions failing
  when a group contains a user-defined link. Listings skip user-defined links and lookups report
  them as missing ([#1593](https://github.com/hdf5-pure/hdf5-pure/pull/1593)).
- Fixed `File::open` and related file-opening operations reporting a format error or losing I/O
  error details when determining the file length fails
  ([#1513](https://github.com/hdf5-pure/hdf5-pure/pull/1513)).
- Fixed `Group::attrs` silently omitting attributes when decoding a supported value fails.
  Attribute reads report the name and original error
  ([#1225](https://github.com/hdf5-pure/hdf5-pure/pull/1225)).
- Fixed `Dataset::read_string` rejecting global-heap collections with nonzero bytes in terminal
  free space without an object header ([#1224](https://github.com/hdf5-pure/hdf5-pure/pull/1224)).

#### Writing and repacking

- Fixed `DatasetBuilder::with_unallocated_storage_for` losing its error when element data was
  set afterwards
  ([#1662](https://github.com/hdf5-pure/hdf5-pure/pull/1662)).
- Fixed `repack_to_path` and related repacking failing on chunked datasets of a `File::open_rw`
  file, which also truncated an existing destination
  ([#1660](https://github.com/hdf5-pure/hdf5-pure/pull/1660)).
- Fixed `repack_to_path` and related repacking writing a mix of two versions of a source edited
  during the repack, which now returns `Error::RepackSourceChanged`
  ([#1660](https://github.com/hdf5-pure/hdf5-pure/pull/1660)).
- Fixed `DatasetBuilder::with_path_references` writing object addresses as region references,
  integers, or parts of other elements after a later call set a datatype that contains anything
  other than 8-byte object references, which is now an error
  ([#1658](https://github.com/hdf5-pure/hdf5-pure/pull/1658)).
- Fixed `DatasetBuilder::with_vlen_strings` writing a dataset that cannot be read back as strings
  after a later call set an unsuitable datatype, which is now an error
  ([#1661](https://github.com/hdf5-pure/hdf5-pure/pull/1661)).
- Fixed `FileBuilder` writing unreadable variable-length datasets from
  `DatasetBuilder::with_raw_data` and related methods, which is now an error
  ([#1650](https://github.com/hdf5-pure/hdf5-pure/pull/1650)).
- Fixed `FileBuilder::finish` and related file-writing methods emitting duplicate link names in
  compact groups ([#1593](https://github.com/hdf5-pure/hdf5-pure/pull/1593)).
- Fixed `FileBuilder::write` and the other writers of a whole file replacing a file that another
  handle holds locked, which now returns `Error::FileLocked`
  ([#1585](https://github.com/hdf5-pure/hdf5-pure/pull/1585)).
- Fixed `repack` truncating its source when the destination is the same file, which now returns
  `Error::RepackUnsupported` ([#1585](https://github.com/hdf5-pure/hdf5-pure/pull/1585)).
- Fixed `repack` allocating memory for each embedded reference position in a dataset element
  before reading any values, even for unallocated datasets
  ([#1370](https://github.com/hdf5-pure/hdf5-pure/pull/1370)).
- Fixed `repack` dropping explicitly stored default link thresholds from Group Info messages
  ([#1320](https://github.com/hdf5-pure/hdf5-pure/pull/1320)).

#### In-place editing and durability

- Fixed `Dataset::append` and the related immediate append methods dropping trailing aligned
  whole pages from tracked free space on paged files whose free-space threshold exceeds their
  page size, preventing reclamation on commit or close
  ([#1748](https://github.com/hdf5-pure/hdf5-pure/pull/1748)).
- Fixed `Group::create_dataset` and related creation methods staging multi-component creations
  after a staged ancestor was discarded
  ([#1697](https://github.com/hdf5-pure/hdf5-pure/pull/1697)).
- Fixed a handle onto a discarded staged creation reading or editing a later object at the same path
  ([#1663](https://github.com/hdf5-pure/hdf5-pure/pull/1663),
  [#1667](https://github.com/hdf5-pure/hdf5-pure/pull/1667)).
- Fixed reads of one `File::open_rw` file on several threads taking turns, which could keep an
  append waiting indefinitely
  ([#1652](https://github.com/hdf5-pure/hdf5-pure/pull/1652)).
- Fixed `File::close` letting an edit on another thread return `Ok` and then write to the closed
  file or be discarded
  ([#1652](https://github.com/hdf5-pure/hdf5-pure/pull/1652)).
- Fixed `Dataset::append` and the related file-writing and editing paths placing an extensible
  chunked dataset's dataspace dimension fields and trailing chunk checksum across a 512-byte
  physical sector boundary in version 2 object headers, which could leave a torn dataspace update
  or header checksum mismatch after power loss during an append. These paths keep the dataspace
  tail within one 512-byte sector in emitted and rewritten version 2 headers
  ([#1622](https://github.com/hdf5-pure/hdf5-pure/pull/1622)).
- Fixed `Dataset::append` and the buffered append methods rejecting appends on finite-maxshape
  datasets when unrelated objects use version 1 headers, shared messages, object comments, object
  references, or deep group chains ([#1619](https://github.com/hdf5-pure/hdf5-pure/pull/1619)).
- Fixed `File::copy` copying shared-heap object-header messages and attribute fields verbatim
  without inlining them or clearing shareable flags, and failing to resolve shared-heap messages
  in chunked datasets, dense attributes, and narrow-offset copies
  ([#1618](https://github.com/hdf5-pure/hdf5-pure/pull/1618)).
- Fixed `Dataset::write` replacing the target dataset's shape with a one-dimensional slice shape,
  which rejected scalar and multidimensional overwrites and deferred element-count mismatches until
  `File::commit`. It preserves the dataset's existing or staged-append shape and rejects
  element-count mismatches and null dataspaces before staging
  ([#1616](https://github.com/hdf5-pure/hdf5-pure/pull/1616)).
- Fixed `File::commit` rejecting staged edits on datasets with version 1 object headers
  ([#1611](https://github.com/hdf5-pure/hdf5-pure/pull/1611)).
- Fixed `Dataset::write` and the staged dataset overwrite method modifying chunk payloads and
  chunk indexes in place, which could leave torn chunk storage after an interrupted commit.
  Chunked overwrites write new chunks and a new chunk index before updating the dataset layout
  ([#1609](https://github.com/hdf5-pure/hdf5-pure/pull/1609)).
- Fixed `Dataset::append` and related Fixed Array updates writing modified entry or
  page-initialization bitmap bytes separately from their trailing checksum, which left a
  checksum mismatch after an interrupted write
  ([#1603](https://github.com/hdf5-pure/hdf5-pure/pull/1603)).
- Fixed `StagedGroup::create_group` and related staged-group creation methods accepting relative
  paths without a link name, such as `""` or `"."`, and running nested builder callbacks on paths
  without a link name ([#1593](https://github.com/hdf5-pure/hdf5-pure/pull/1593)).
- Fixed an editing session under an upper bound of `LibVer::V18` writing 1.10 content when it
  copied a version 4 layout message or replaced a version 1 chunk B-tree
  ([#1588](https://github.com/hdf5-pure/hdf5-pure/pull/1588)).
- Fixed `File::create` and `File::create_with_options` truncating an existing file before they
  took the lock and checked the library-version bounds of the access properties
  ([#1585](https://github.com/hdf5-pure/hdf5-pure/pull/1585)).
- Fixed `Dataset::append_staged` replacing a version 1 dataspace with version 2 and dropping
  trailing record bytes when growing a chunked dataset
  ([#1432](https://github.com/hdf5-pure/hdf5-pure/pull/1432)).
- Fixed `File::commit` reporting a format error for edits of groups with well-formed user-defined
  links ([#1216](https://github.com/hdf5-pure/hdf5-pure/pull/1216)).

#### Datatypes, dataspaces, and filters

- Fixed `EnumTypeBuilder::build` ignoring bit offset, bit precision, padding bits, and byte order
  when encoding integer enumeration members, and panicking on fixed-point bases wider than eight
  bytes ([#1570](https://github.com/hdf5-pure/hdf5-pure/pull/1570)).
- Fixed `Dataset::dtype` classifying 4- and 8-byte VAX or non-IEEE floating-point datatypes and
  partial-precision or shifted integer datatypes as standard `DType` numeric variants
  ([#1569](https://github.com/hdf5-pure/hdf5-pure/pull/1569)).
- Fixed `FileBuilder::finish` accepting enumeration members whose value widths differ from
  the stored size of the base datatype ([#1371](https://github.com/hdf5-pure/hdf5-pure/pull/1371)).
- Fixed `FileBuilder::finish_to` writing compounds with overlapping members and enumerations
  whose declared size differs from their base datatype's stored size. Fixed rejection of valid
  committed compounds whose variable-length members fit at the selected two- or four-byte offset
  width ([#1362](https://github.com/hdf5-pure/hdf5-pure/pull/1362)).
- Fixed `Dataset::datatype` rejecting valid version 1 compounds with variable-length members
  that use two- or four-byte heap addresses
  ([#1359](https://github.com/hdf5-pure/hdf5-pure/pull/1359)).

#### MATLAB (.mat)

- Fixed `mat::from_file` and related deserialization silently dropping trailing elements or rows
  when reading into fixed-size arrays, tuples, or tuple structs
  ([#1689](https://github.com/hdf5-pure/hdf5-pure/pull/1689)).
- Fixed `mat::from_file` and related deserialization returning a wrong integer, such as 44 for
  300 read as `u8`. Such a read returns an error
  ([#1676](https://github.com/hdf5-pure/hdf5-pure/pull/1676)).
- Fixed `mat::from_file` and related deserialization clamping or truncating numbers that do not fit
  their dataset's `MATLAB_class`, in files from other programs
  ([#1676](https://github.com/hdf5-pure/hdf5-pure/pull/1676)).
- Fixed `mat::from_file` and related deserialization failing on a file that holds an anonymous
  function, which also made its other variables unreadable
  ([#1291](https://github.com/hdf5-pure/hdf5-pure/pull/1291)).
- Fixed `mat::from_file` and related deserialization failing on a MATLAB `string` stored after
  another object, such as a `duration` in the same file
  ([#1214](https://github.com/hdf5-pure/hdf5-pure/pull/1214)).
- Fixed `mat::from_file` and related deserialization rejecting MATLAB R2022b v7.3 files that hold
  objects ([#1003](https://github.com/hdf5-pure/hdf5-pure/pull/1003)).

#### Format validation

- Fixed a panic when deleting datasets that share storage in a damaged file
  ([#1684](https://github.com/hdf5-pure/hdf5-pure/pull/1684)).
- Fixed `Dataset::read_raw` and related dataset read methods allocating output buffers before
  checking chunk sizes and storage bounds, or aborting when reserving an output buffer fails
  ([#1597](https://github.com/hdf5-pure/hdf5-pure/pull/1597)).
- Fixed `Dataset::fill_time` and related reads accepting trailing bytes after a fill value or
  filter pipeline stored in the shared-message heap
  ([#1439](https://github.com/hdf5-pure/hdf5-pure/pull/1439)).
- Fixed `Group::datasets` and related metadata reads accepting trailing bytes inside a fractal
  heap header's encoded filter pipeline ([#1439](https://github.com/hdf5-pure/hdf5-pure/pull/1439)).
- Fixed `Dataset::shape` and related reads accepting trailing bytes after a dataspace or datatype
  stored in the shared-message heap ([#1435](https://github.com/hdf5-pure/hdf5-pure/pull/1435)).
- Fixed `Group::attrs` and related attribute reads accepting nonzero padding between the fields
  of a version 1 attribute message, bytes after a shared datatype or dataspace reference, and
  bytes after a dense attribute or an attribute stored in the shared-message heap
  ([#1435](https://github.com/hdf5-pure/hdf5-pure/pull/1435)).
- Fixed `File::dataset` and related metadata reads on a file held in memory reporting a
  truncated object header, or a header past the end of the file, with a different error than
  on a streaming file ([#1434](https://github.com/hdf5-pure/hdf5-pure/pull/1434)).
- Fixed `File::dataset` and related reads ignoring a partial message prefix at the end of the
  first chunk of a version 1 object header before its declared message count is reached
  ([#1434](https://github.com/hdf5-pure/hdf5-pure/pull/1434)).
- Fixed `Dataset::append` ignoring a damaged checksum in the first chunk or a continuation
  block of an object header ([#1434](https://github.com/hdf5-pure/hdf5-pure/pull/1434)).
- Fixed `Dataset::shape` and related reads accepting a rank inconsistent with the dataspace
  kind, an unlimited current dimension, or a maximum smaller than its current dimension
  ([#1432](https://github.com/hdf5-pure/hdf5-pure/pull/1432)).
- Fixed `Dataset::shape` and related reads accepting truncated version 1 dataspace permutation
  index lists. Attribute reads also reject trailing bytes in an inline dataspace field beyond
  8-byte zero alignment padding in version 1 messages
  ([#1432](https://github.com/hdf5-pure/hdf5-pure/pull/1432),
  [#1591](https://github.com/hdf5-pure/hdf5-pure/pull/1591),
  [#1592](https://github.com/hdf5-pure/hdf5-pure/pull/1592)).
- Fixed `Group::attrs` and related attribute reads accepting trailing bytes in an inline
  datatype field ([#1431](https://github.com/hdf5-pure/hdf5-pure/pull/1431)).
- Fixed `Dataset::fill_time` reporting field errors for truncated version 1 fill value
  message prefixes ([#1373](https://github.com/hdf5-pure/hdf5-pure/pull/1373)).
- Fixed `Group::groups` reserving space for decoded messages while reading a truncated version 1
  object header root chunk from a source ([#1373](https://github.com/hdf5-pure/hdf5-pure/pull/1373)).
- Fixed `File::persisted_free_sections` reporting an invalid count for a truncated free-space
  section-group prefix or an invalid class for an incomplete group of records
  ([#1372](https://github.com/hdf5-pure/hdf5-pure/pull/1372)).
- Fixed `Dataset::datatype` omitting bytes before a nested description or opaque tag from EOF
  byte counts in a truncated datatype message
  ([#1369](https://github.com/hdf5-pure/hdf5-pure/pull/1369)).
- Fixed `File::file_space_info` excluding the message prefix from EOF byte counts for incomplete
  version 1 free-space manager lists ([#1369](https://github.com/hdf5-pure/hdf5-pure/pull/1369)).
- Fixed `Dataset::filter_pipeline` and related operations losing structured error details for
  invalid filter names and out-of-range filter counts
  ([#1368](https://github.com/hdf5-pure/hdf5-pure/pull/1368)).
- Fixed `File::dataset` and related metadata reads reporting truncation for version 1 object
  header records with an unaligned declared body size and an incomplete body
  ([#1367](https://github.com/hdf5-pure/hdf5-pure/pull/1367)).
- Fixed `Dataset::chunks` and related reads reporting signature or node type errors for
  truncated version 1 chunk B-tree headers
  ([#1367](https://github.com/hdf5-pure/hdf5-pure/pull/1367)).
- Fixed `File::commit` accepting undersized shared-message B-tree records in files with two- or
  four-byte addresses ([#1365](https://github.com/hdf5-pure/hdf5-pure/pull/1365)).
- Fixed `Group::datasets` and related metadata reads returning a filter pipeline error for a
  fractal heap header with a checksum mismatch
  ([#1364](https://github.com/hdf5-pure/hdf5-pure/pull/1364)).
- Fixed `Group::datasets` and related metadata reads accepting unsupported fractal heap ID
  versions or set reserved bits in managed and unfiltered huge IDs
  ([#1364](https://github.com/hdf5-pure/hdf5-pure/pull/1364)).
- Fixed `Dataset::datatype` reserving memory for a compound's declared member count before
  reading any members ([#1363](https://github.com/hdf5-pure/hdf5-pure/pull/1363)).
- Fixed `Dataset::datatype` accepting overlapping compound members, out-of-bounds members
  in version 2 and later compound messages, and enumerations whose declared size differs
  from their base datatype's stored size ([#1362](https://github.com/hdf5-pure/hdf5-pure/pull/1362)).
- Fixed `Dataset::chunks` and related metadata reads reporting signature or version errors for
  truncated version 2 B-tree headers ([#1361](https://github.com/hdf5-pure/hdf5-pure/pull/1361)).
- Fixed `File::dataset` and related metadata reads accepting version 1 object header
  continuations with incomplete address or length fields
  ([#1360](https://github.com/hdf5-pure/hdf5-pure/pull/1360)).
- Fixed `Group::groups` and related metadata reads accepting version 2 object header records
  whose bodies exceed the chunk's message region
  ([#1360](https://github.com/hdf5-pure/hdf5-pure/pull/1360)).
- Fixed `Dataset::datatype` accepting inconsistent array sizes, unsupported variable-length
  descriptor sizes, and more than 64 descriptions on one nesting path. Truncation errors report
  the required byte extent for complex components and enumeration value lists
  ([#1359](https://github.com/hdf5-pure/hdf5-pure/pull/1359)).
- Fixed `Dataset::datatype` accepting datatype messages with unsupported version numbers
  ([#1358](https://github.com/hdf5-pure/hdf5-pure/pull/1358)).
- Fixed `Group::attrs` reporting an undefined address when a version 2 object header's
  continuation message is missing all or part of its length field
  ([#1333](https://github.com/hdf5-pure/hdf5-pure/pull/1333)).
- Fixed `Dataset::filter_pipeline` accepting set bits in positions 8 through 15 of the filter
  flags, nonzero version 1 reserved header bytes, and nonzero version 1 client data padding
  ([#1330](https://github.com/hdf5-pure/hdf5-pure/pull/1330)).
- Fixed `Group::groups` accepting malformed external-link targets in version 1 Link messages
  ([#1329](https://github.com/hdf5-pure/hdf5-pure/pull/1329)).
- Fixed `Group::groups` and related group operations accepting Link Info messages with reserved
  flag bits set ([#1328](https://github.com/hdf5-pure/hdf5-pure/pull/1328)).
- Fixed `Group::attrs` and related attribute reads accepting reserved flag bits in Attribute Info
  messages. The reader also reports the first incomplete field and its byte extent in a truncated
  message ([#1315](https://github.com/hdf5-pure/hdf5-pure/pull/1315)).
- Fixed `Dataset::read_raw` and other reads of unallocated storage aborting the process when the
  fill buffer cannot be allocated ([#1237](https://github.com/hdf5-pure/hdf5-pure/pull/1237)).
- Fixed `Dataset::datatype` interpreting reserved floating-point byte-order bits as VAX,
  including in nested descriptions ([#1231](https://github.com/hdf5-pure/hdf5-pure/pull/1231)).

### Performance

- Reduced chunk-cache lock contention for concurrent reads across cloned `Dataset` handles
  ([#1700](https://github.com/hdf5-pure/hdf5-pure/pull/1700)).
- Reduced exclusive session-lock contention during `Dataset::append` alongside concurrent readers
  ([#1700](https://github.com/hdf5-pure/hdf5-pure/pull/1700)).
- Reduced temporary allocations during `File::commit` and session closure on paged files with
  many free sections ([#1694](https://github.com/hdf5-pure/hdf5-pure/pull/1694)).
- `File::commit` keeps non-persistent trailing free space in the session until the
  reclaimable tail reaches 16 MiB or session closure (reusable when meeting the threshold),
  avoiding superblock rewrites, extra synchronization barriers, and file truncations across
  repeated commits ([#1623](https://github.com/hdf5-pure/hdf5-pure/pull/1623)).
- `Dataset::append` and the buffered append methods inspect only the target dataset's object
  header, chunk index, and affected chunks on finite-maxshape datasets, eliminating
  whole-file object-graph walks on first append and after commits
  ([#1619](https://github.com/hdf5-pure/hdf5-pure/pull/1619)).
- Reduced the time of repeated `Dataset::read_raw` and related reads through one handle
  ([#1654](https://github.com/hdf5-pure/hdf5-pure/pull/1654)).
- Reduced temporary allocations when `FileBuilder::finish` writes version 2 or 3 superblocks,
  object headers, compact group links, and compact or dense attributes, and when preparing
  in-place attribute edits ([#1329](https://github.com/hdf5-pure/hdf5-pure/pull/1329),
  [#1331](https://github.com/hdf5-pure/hdf5-pure/pull/1331),
  [#1332](https://github.com/hdf5-pure/hdf5-pure/pull/1332),
  [#1357](https://github.com/hdf5-pure/hdf5-pure/pull/1357)).
- Reduced dimension-list decoding time when reading nonempty dataset dataspaces such as through
  `Dataset::shape` ([#1236](https://github.com/hdf5-pure/hdf5-pure/pull/1236)).
- `File::file_space_info` allocates persistent free-space manager lists once during decoding
  ([#1236](https://github.com/hdf5-pure/hdf5-pure/pull/1236)).
- Reduced the time and temporary allocations of `mat::from_file` and related deserialization for
  complex values and for matrices with many rows read into nested vectors
  ([#1671](https://github.com/hdf5-pure/hdf5-pure/pull/1671)).

## [0.48.0] - 2026-11-11

`hdf5-pure` is now organized as a workspace, with `hdf5-pure` as the top-level crate. This release ships a feature-complete free space manager that tracks, coalesces, and reuses space from deleted objects, replaced chunks, modified headers, and B-tree indexes across flat and page-allocated files. With support for persisted section lists, aggregate management, and strict validation, in-place editing, appends, and repacking sustain bounded file sizes under continuous write churn. Format coverage expands substantially, adding dense link storage, version 2 B-tree chunk indexes, fractal heap reads, complex datatypes, and paged file editing. Numerous fixes address edge cases in object header decoding, chunk index geometry, free-space recovery, and 32-bit platforms.

### Added

- `Dataset::append_staged` supports finite maximum extents and single-chunk or Fixed Array indexes for rank-1 datasets, including filtered storage ([#1091](https://github.com/hdf5-pure/hdf5-pure/pull/1091)).
- `FileCreateProperties::{with_offset_width, with_length_width}` and the matching `FileBuilder` setters configure independent 2-, 4-, or 8-byte address and length fields. Both default to eight bytes ([#1091](https://github.com/hdf5-pure/hdf5-pure/pull/1091)).
- Supported in-place edits preserve the file's recorded address and length widths. Unlimited dimensions in files with 2- or 4-byte length fields use that field's maximum value ([#1091](https://github.com/hdf5-pure/hdf5-pure/pull/1091), [#1143](https://github.com/hdf5-pure/hdf5-pure/pull/1143)).
- Whole-file creation writes dense links for root and nested groups with more than eight links by default ([#925](https://github.com/hdf5-pure/hdf5-pure/pull/925), [#931](https://github.com/hdf5-pure/hdf5-pure/pull/931), [#935](https://github.com/hdf5-pure/hdf5-pure/pull/935)).
- `LinkPhaseChange` configures compact and dense link thresholds, always-dense storage, and compact reversion. Group inspection reports the effective policy ([#1041](https://github.com/hdf5-pure/hdf5-pure/pull/1041)).
- In-place edits preserve link creation order and indexing across compact and dense transitions. Encoded dense Link messages remain limited to 4096 bytes ([#931](https://github.com/hdf5-pure/hdf5-pure/pull/931), [#935](https://github.com/hdf5-pure/hdf5-pure/pull/935), [#1044](https://github.com/hdf5-pure/hdf5-pure/pull/1044)).
- `repack_into` and `repack_to_path` repack an open `File` to a writer or a new path. Files with staged edits are rejected ([#772](https://github.com/hdf5-pure/hdf5-pure/pull/772)).
- Repacking preserves encoded group links, link creation-order metadata, phase-change thresholds, and stored entry estimates ([#772](https://github.com/hdf5-pure/hdf5-pure/pull/772), [#1044](https://github.com/hdf5-pure/hdf5-pure/pull/1044)).
- `H5Element` implements dataset creation, reads, and appends for `[u8; N]` fixed byte arrays and `FixedAscii<N>` strings, preserving each datatype and element width. `H5Element::datatype` reports the write representation without constructing an element ([#979](https://github.com/hdf5-pure/hdf5-pure/pull/979), [#1050](https://github.com/hdf5-pure/hdf5-pure/pull/1050)).
- `Dataset::append` supports finite Single Chunk and Fixed Array indexes and initializes eligible empty Extensible Array indexes, including through buffered appenders, with matching chunk-index append-capability reporting. Empty operations leave unallocated storage unchanged ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973), [#1091](https://github.com/hdf5-pure/hdf5-pure/pull/1091), [#1147](https://github.com/hdf5-pure/hdf5-pure/pull/1147)).
- `Error::AllocationPublicationUncertain` reports append, commit, or synchronization requests rejected after an unconfirmed editing operation ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- `Dataset::into_buffered_appender` creates an owned buffered appender that can be stored without a lifetime parameter and retains the editing session after the original file handle is dropped. Explicit file closure makes further appender writes fail ([#945](https://github.com/hdf5-pure/hdf5-pure/pull/945)).
- `RepackOptions::with_file_space_settings` selects the output allocation policy while preserving eligible encoded chunks verbatim ([#946](https://github.com/hdf5-pure/hdf5-pure/pull/946)).
- `FileAccessProperties::with_persisted_free_space_policy` enables strict writable opening that rejects invalid persisted free-space metadata before changing the file. Tolerant recovery remains the default ([#941](https://github.com/hdf5-pure/hdf5-pure/pull/941)).
- `Error::TraversalLimitExceeded` reports an object graph that exceeds copy or repack traversal limits for object counts, hard links, or group nesting depth ([#922](https://github.com/hdf5-pure/hdf5-pure/pull/922), [#926](https://github.com/hdf5-pure/hdf5-pure/pull/926), [#928](https://github.com/hdf5-pure/hdf5-pure/pull/928)).
- `AppendOptions` permits explicitly re-encoding a filtered lossy partial tail through immediate, staged, and buffered appends. Each rewrite can introduce additional quantization error in previously published tail values ([#916](https://github.com/hdf5-pure/hdf5-pure/pull/916)).
- `FileSpaceSettings` groups file-space configuration in a portable value, with normalized settings for strategies without free-space managers ([#700](https://github.com/hdf5-pure/hdf5-pure/pull/700), [#894](https://github.com/hdf5-pure/hdf5-pure/pull/894)).
- `File::reusable_space_stats` reads a writable session's logical size and reusable free bytes without allocations after platform mutex initialization. The reusable total includes unused aggregates and does not guarantee that a particular write fits ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- `File::persisted_free_sections` returns checked base-relative sections and per-manager reports through buffered or streaming read-only handles. Repeated manager addresses and overlapping sections are rejected ([#906](https://github.com/hdf5-pure/hdf5-pure/pull/906), [#941](https://github.com/hdf5-pure/hdf5-pure/pull/941), [#997](https://github.com/hdf5-pure/hdf5-pure/pull/997), [#1000](https://github.com/hdf5-pure/hdf5-pure/pull/1000)).
- `PersistedFreeSections::manager_metadata_bytes` reports allocated manager-header and section-list bytes, including unused section-list capacity ([#906](https://github.com/hdf5-pure/hdf5-pure/pull/906), [#941](https://github.com/hdf5-pure/hdf5-pure/pull/941), [#997](https://github.com/hdf5-pure/hdf5-pure/pull/997), [#1000](https://github.com/hdf5-pure/hdf5-pure/pull/1000)).
- `File::reusable_free_sections` enumerates a writable session's reusable sections in physical coordinates ([#906](https://github.com/hdf5-pure/hdf5-pure/pull/906), [#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- `DatasetCreateProperties` configures a dataset's chunk dimensions, filters, partial edge chunk filtering, and fill settings as a dataset creation property list. Applying it replaces the settings the builder methods made earlier ([#879](https://github.com/hdf5-pure/hdf5-pure/pull/879), [#892](https://github.com/hdf5-pure/hdf5-pure/pull/892)).
- `FixedPointType::with_padding` and related numeric APIs configure padding bits that survive metadata reads and writes ([#862](https://github.com/hdf5-pure/hdf5-pure/pull/862)).
- `FormatError::ChunkElementSizeMismatch` reports a chunk layout whose element size disagrees with its datatype ([#845](https://github.com/hdf5-pure/hdf5-pure/pull/845)).
- `File::dataset` and related lookups follow relative, absolute, and chained soft links ([#771](https://github.com/hdf5-pure/hdf5-pure/pull/771), [#849](https://github.com/hdf5-pure/hdf5-pure/pull/849)).
- `DatasetBuilder::with_unallocated_storage_for` and `with_unallocated_storage` create datasets without element storage in whole-file and in-place creation. Supplying element payloads or a data provider with this storage mode is rejected ([#840](https://github.com/hdf5-pure/hdf5-pure/pull/840), [#1050](https://github.com/hdf5-pure/hdf5-pure/pull/1050)).
- Empty chunked datasets declared with unallocated storage and an unlimited dimension defer their index allocation until a nonempty append ([#912](https://github.com/hdf5-pure/hdf5-pure/pull/912), [#978](https://github.com/hdf5-pure/hdf5-pure/pull/978)).
- `FileBuilder::create_group_with` and nested group creation attach groups after a successful callback ([#837](https://github.com/hdf5-pure/hdf5-pure/pull/837)).
- `Dataset::read_raw_region` and related typed reads select unit-stride regions across every dimension ([#836](https://github.com/hdf5-pure/hdf5-pure/pull/836)).
- `File::open_rw` supports mirrored staged edits of non-persistent PAGE files with supported attribute storage and no object references. Old storage is not reused ([#793](https://github.com/hdf5-pure/hdf5-pure/pull/793), [#800](https://github.com/hdf5-pure/hdf5-pure/pull/800)).
- `Group::groups` and related link and attribute reads support filtered managed fractal heaps with supported active filters ([#776](https://github.com/hdf5-pure/hdf5-pure/pull/776)).
- `Group::groups` and related link and attribute reads support directly and indirectly accessed filtered huge objects with supported active filters ([#776](https://github.com/hdf5-pure/hdf5-pure/pull/776), [#939](https://github.com/hdf5-pure/hdf5-pure/pull/939)).
- `File::open_rw` reclaims dense link and attribute B-tree indexes when groups or attributes are removed ([#720](https://github.com/hdf5-pure/hdf5-pure/pull/720), [#721](https://github.com/hdf5-pure/hdf5-pure/pull/721)).
- `File::open_rw` reclaims managed fractal heaps and deleted group subtrees. Unsupported heaps remain allocated ([#734](https://github.com/hdf5-pure/hdf5-pure/pull/734), [#758](https://github.com/hdf5-pure/hdf5-pure/pull/758)).
- `File::open_rw` reclaims supported filtered managed-object and huge-object allocations ([#776](https://github.com/hdf5-pure/hdf5-pure/pull/776), [#939](https://github.com/hdf5-pure/hdf5-pure/pull/939)).
- `File::commit` reclaims global-heap collections left unreferenced by object deletion or replacement or removal of variable-length attributes. Reclamation requires proved collection ownership and complete analysis of surviving references ([#779](https://github.com/hdf5-pure/hdf5-pure/pull/779), [#1063](https://github.com/hdf5-pure/hdf5-pure/pull/1063)).
- `DatasetBuilder::with_fill_time` configures the fill-write policy, which dataset inspection reports and repacking preserves, including for scale-offset encoded datasets with explicitly written fill values ([#752](https://github.com/hdf5-pure/hdf5-pure/pull/752), [#755](https://github.com/hdf5-pure/hdf5-pure/pull/755), [#980](https://github.com/hdf5-pure/hdf5-pure/pull/980)).
- `StoredAddress` and `PhysicalAddress` expose checked base-relative and physical file positions, address conversions, checked byte displacements and distances, and width-aware undefined-address inspection ([#732](https://github.com/hdf5-pure/hdf5-pure/pull/732), [#768](https://github.com/hdf5-pure/hdf5-pure/pull/768), [#1000](https://github.com/hdf5-pure/hdf5-pure/pull/1000)).
- `Dataset::chunks` and dataset reads support version 2 B-tree chunk indexes ([#718](https://github.com/hdf5-pure/hdf5-pure/pull/718)).
- `File::open_rw` reclaims version 2 B-tree chunk indexes and raw chunks when deleting the final hard link ([#719](https://github.com/hdf5-pure/hdf5-pure/pull/719)).
- `File::open_rw` and read-write creation support paged files with userblocks through a whole-file mirror ([#751](https://github.com/hdf5-pure/hdf5-pure/pull/751)).
- `Source::read_metadata` returns `MetadataBytes`, allowing source implementations to borrow resident bytes or share immutable metadata storage. `Source::metadata_origin` reports the physical origin of source offsets, and both methods have default implementations ([#958](https://github.com/hdf5-pure/hdf5-pure/pull/958), [#981](https://github.com/hdf5-pure/hdf5-pure/pull/981)).
- `Datatype::Complex` represents homogeneous rectangular complex metadata and its floating-point component type, which was previously decoded as a compound datatype. File creation, repacking, and editing reject newly emitted native complex datatypes under explicit library-version bounds ([#1039](https://github.com/hdf5-pure/hdf5-pure/pull/1039), [#1147](https://github.com/hdf5-pure/hdf5-pure/pull/1147)).

### Changed

- **Breaking:** The `__heap-baseline` Cargo feature is removed ([#937](https://github.com/hdf5-pure/hdf5-pure/pull/937)).
- **Breaking:** `File::clear_swmr_flag` is renamed to `File::clear_status_flags`, with documented recovery limits for interrupted writers ([#911](https://github.com/hdf5-pure/hdf5-pure/pull/911)).
- **Breaking:** `File::space_accounting` and `SpaceAccounting` are replaced by `File::reusable_space_stats` and `File::reusable_free_sections` ([#903](https://github.com/hdf5-pure/hdf5-pure/pull/903)).
- **Breaking:** The split file-space setters and getters on `FileCreateProperties` and file-space builder setters are replaced by `FileSpaceSettings`, `FileCreateProperties::with_file_space_settings`, and `FileCreateProperties::file_space_settings` ([#898](https://github.com/hdf5-pure/hdf5-pure/pull/898)).
- **Breaking:** `File::file_space_info` replaces optional borrowed inspection with fallible owned inspection, and the strategy-only getter is removed. Malformed file-space metadata returns an error while absent metadata remains distinct ([#894](https://github.com/hdf5-pure/hdf5-pure/pull/894)).
- **Breaking:** `Datatype::VariableLength` wraps `VariableLengthType` with typed payload inspection, and variable-length string payloads use `VariableLengthStringType` ([#862](https://github.com/hdf5-pure/hdf5-pure/pull/862)).
- **Breaking:** The public `Chunk::filter_mask` field is replaced by `Chunk::filter_mask() -> FilterMask`, and `Chunk::filters` supplies pipeline-bound filter dispositions ([#855](https://github.com/hdf5-pure/hdf5-pure/pull/855)).
- **Breaking:** The rate argument of `DatasetBuilder::with_zfp` changes from a floating-point number to `ZfpRate` ([#855](https://github.com/hdf5-pure/hdf5-pure/pull/855)).
- **Breaking:** Page-size fields and settings replace integers with `FileSpacePageSize`, including file-space inspection. Supported sizes range from 512 bytes through 1 GiB, including values that are not powers of two ([#702](https://github.com/hdf5-pure/hdf5-pure/pull/702), [#855](https://github.com/hdf5-pure/hdf5-pure/pull/855)).
- **Breaking:** Userblock settings in `FileBuilder::with_userblock` and related creation properties replace integers with `UserblockSize` ([#855](https://github.com/hdf5-pure/hdf5-pure/pull/855)).
- **Breaking:** `Datatype::FixedPoint` and `Datatype::FloatingPoint` wrap checked `FixedPointType` and `FloatingPointType` payloads with immutable layout accessors ([#826](https://github.com/hdf5-pure/hdf5-pure/pull/826), [#855](https://github.com/hdf5-pure/hdf5-pure/pull/855), [#1015](https://github.com/hdf5-pure/hdf5-pure/pull/1015)).
- **Breaking:** `Datatype::BitField` and `Datatype::Time` wrap checked `BitFieldType` and `TimeType` payloads with immutable layout accessors ([#862](https://github.com/hdf5-pure/hdf5-pure/pull/862)).
- **Breaking:** `Dataset::filters` and `Dataset::filter_pipeline` become fallible, returning `Result<Vec<FilterId>, Error>` and `Result<Vec<Filter>, Error>` ([#852](https://github.com/hdf5-pure/hdf5-pure/pull/852), [#1005](https://github.com/hdf5-pure/hdf5-pure/pull/1005)).
- **Breaking:** `Filter` replaces public struct fields with immutable accessors ([#852](https://github.com/hdf5-pure/hdf5-pure/pull/852)).
- **Breaking:** The version and consistency-flag fields of `Superblock` are replaced by `SuperblockVersion` and status accessors with checked setters. Observed status bits are preserved at the version's field width ([#733](https://github.com/hdf5-pure/hdf5-pure/pull/733), [#852](https://github.com/hdf5-pure/hdf5-pure/pull/852)).
- **Breaking:** `Superblock` width and address fields replace integers with `OffsetWidth`, `LengthWidth`, and stored addresses. Root addresses are base-relative, while base and end-of-file addresses remain absolute ([#850](https://github.com/hdf5-pure/hdf5-pure/pull/850)).
- **Breaking:** Compression settings in `DatasetBuilder::with_deflate` and related APIs replace integer levels with `DeflateLevel` ([#833](https://github.com/hdf5-pure/hdf5-pure/pull/833)).
- **Breaking:** `FileSpaceInfo::eoa_pre_fsm` and `manager_addrs` replace integers with `DecodedStoredAddress` ([#769](https://github.com/hdf5-pure/hdf5-pure/pull/769)).
- **Breaking:** The `flate2` and implicit `sha2` Cargo features are removed ([#689](https://github.com/hdf5-pure/hdf5-pure/pull/689)).
- **Breaking:** `FormatError::InvalidFreeSpaceManager` changes from a unit variant to a variant with a diagnostic message ([#697](https://github.com/hdf5-pure/hdf5-pure/pull/697)).
- **Breaking:** `File::persisted_free_space` is replaced by fallible `File::persisted_free_sections`, which distinguishes absent persistence from a configured empty report ([#698](https://github.com/hdf5-pure/hdf5-pure/pull/698), [#903](https://github.com/hdf5-pure/hdf5-pure/pull/903)).
- `FileBuilder` uses separate metadata and raw aggregates when creating files under the classic aggregation strategies ([#785](https://github.com/hdf5-pure/hdf5-pure/pull/785), [#787](https://github.com/hdf5-pure/hdf5-pure/pull/787), [#789](https://github.com/hdf5-pure/hdf5-pure/pull/789)).
- `File::open_rw` shares metadata and raw aggregates between staged edits and immediate appends under the classic aggregation strategies ([#777](https://github.com/hdf5-pure/hdf5-pure/pull/777), [#778](https://github.com/hdf5-pure/hdf5-pure/pull/778), [#781](https://github.com/hdf5-pure/hdf5-pure/pull/781), [#783](https://github.com/hdf5-pure/hdf5-pure/pull/783)).

### Performance

- Chunked dataset creation through `File::commit` reuses fragmented free space, reducing file growth from unaligned chunk allocations ([#1088](https://github.com/hdf5-pure/hdf5-pure/pull/1088)).
- Chunked dataset creation through `File::commit` writes retained encoded chunks directly, removing a combined payload temporary. Direct output can require more physical writes ([#1090](https://github.com/hdf5-pure/hdf5-pure/pull/1090)).
- `File::commit` patches relocated group links in batches, reducing repeated record scans and temporary allocations ([#1074](https://github.com/hdf5-pure/hdf5-pure/pull/1074)).
- `File::commit` reduces repeated header copying and attribute encoding in staged attribute batches, selecting compact or dense storage before rebuilding the header ([#1072](https://github.com/hdf5-pure/hdf5-pure/pull/1072)).
- `FileBuilder` encodes nested datatype metadata in one buffer, reducing temporary allocations and repeated copying ([#1064](https://github.com/hdf5-pure/hdf5-pure/pull/1064)).
- In-place editing through `File::commit` and immediate appends reduces temporary memory for PAGE padding with bounded zero batches, though large padding writes can require more physical I/O calls ([#1053](https://github.com/hdf5-pure/hdf5-pure/pull/1053)).
- `File::commit` reduces repeated pending-list scans and individual free-list insertions during threshold admission of returned allocations in flat and PAGE files ([#1051](https://github.com/hdf5-pure/hdf5-pure/pull/1051)).
- `File::open` and related constructors reduce temporary allocations and repeated reads of superblock extensions ([#1046](https://github.com/hdf5-pure/hdf5-pure/pull/1046)).
- `File::commit` reduces temporary memory and source reads when reconstructing padded PAGE superblock extensions ([#1043](https://github.com/hdf5-pure/hdf5-pure/pull/1043)).
- Staged appends through `File::commit` share free-space lookup state across chunk and index reservations ([#1035](https://github.com/hdf5-pure/hdf5-pure/pull/1035)).
- Persistent metadata writes through `File::commit` reuse measured manager projections through placement and encoding ([#1036](https://github.com/hdf5-pure/hdf5-pure/pull/1036)).
- `File::commit` reduces repeated object-graph and reference traversals during relocation checks, deletion planning, and collection reclamation ([#1034](https://github.com/hdf5-pure/hdf5-pure/pull/1034)).
- Writable free-space recovery through `File::open_rw` builds free lists in bulk and processes free-space extents in bounded passes ([#1018](https://github.com/hdf5-pure/hdf5-pure/pull/1018)).
- Chunked reads through `Dataset::read_raw` and related writes reuse intermediate allocations for shuffle and LZF, avoid intermediate Fletcher32 copies, and preserve scale-offset pass-through and raw-payload views ([#983](https://github.com/hdf5-pure/hdf5-pure/pull/983)).
- Deflate decoding during chunked reads reuses initialized output buffers within each chunk's limit ([#990](https://github.com/hdf5-pure/hdf5-pure/pull/990)).
- `File::dataset` and related group operations use less memory for hard-link targets. Soft and external targets require a separate target allocation ([#971](https://github.com/hdf5-pure/hdf5-pure/pull/971)).
- `Source::read_metadata` shares immutable metadata bytes through cached reads, including version 1 chunk-node bodies, reducing memory copies. Cache byte budgets count retained payload capacity, and outside owners can extend allocation lifetimes ([#958](https://github.com/hdf5-pure/hdf5-pure/pull/958), [#981](https://github.com/hdf5-pure/hdf5-pure/pull/981)).
- `File::commit` transfers staged overwrite buffers directly and patches deferred variable-length references in place, reducing buffer copies ([#953](https://github.com/hdf5-pure/hdf5-pure/pull/953)).
- `repack` reduces peak metadata memory by retaining compact layout records and reconstructing one object's metadata at a time. Metadata is read again during planning and emission ([#959](https://github.com/hdf5-pure/hdf5-pure/pull/959)).
- `FileBuilder::finish` and in-place edits reuse dense-attribute heap and index plans during reference resolution and emission, reducing planning allocations ([#947](https://github.com/hdf5-pure/hdf5-pure/pull/947)).
- `Dataset::read_f64` and related chunked reads reuse logical chunk lookups across row and region reads, and selections spanning the leading dimension can inspect every descriptor ([#943](https://github.com/hdf5-pure/hdf5-pure/pull/943)).
- Numeric dataset reads and writes, typed appends, and numeric attribute arrays use bulk byte copies when their primitive representation matches the host. `Dataset::read_f64` and related reads retain scalar decoding for conversions, opposite byte orders, and nonstandard layouts ([#936](https://github.com/hdf5-pure/hdf5-pure/pull/936)).
- `Dataset::read_raw` and related whole reads skip output initialization when chunks completely cover the selection. Nonempty sparse reads retain fill initialization ([#921](https://github.com/hdf5-pure/hdf5-pure/pull/921)).
- `Dataset::read_raw` and related reads traverse a retained chunk index without an allocation per chunk and load an implicit index without an additional list of chunk positions ([#902](https://github.com/hdf5-pure/hdf5-pure/pull/902)).
- `File::dataset` and related lookups use the dense-group name index to avoid traversing every link ([#900](https://github.com/hdf5-pure/hdf5-pure/pull/900)).
- `FileBuilder::finish` and related output methods emit encoded chunks directly from their retained buffers ([#895](https://github.com/hdf5-pure/hdf5-pure/pull/895)).
- `FileBuilder::finish` and related writers encode filtered chunks incrementally, borrowing contiguous input or reusing one raw chunk buffer. Encoded chunks remain in memory for layout planning and emission ([#910](https://github.com/hdf5-pure/hdf5-pure/pull/910)).
- `Dataset::chunks` and related reads bound metadata memory when traversing unpaged Fixed Array indexes ([#805](https://github.com/hdf5-pure/hdf5-pure/pull/805)).

### Fixed

- Fixed `File::commit` leaving supported object allocations unreclaimed when a batch removes all their hard links. The editor retains storage when reference-count or ownership evidence is incomplete ([#1146](https://github.com/hdf5-pure/hdf5-pure/pull/1146)).
- Fixed `File::copy` and `File::copy_from` retaining source reference counts in newly copied objects. Destination counts follow the copied links, allowing storage to be reclaimed when the copy's final link is deleted ([#1146](https://github.com/hdf5-pure/hdf5-pure/pull/1146)).
- Fixed loss of stored reference counts when `File::commit` converts supported version 1 group headers ([#1099](https://github.com/hdf5-pure/hdf5-pure/pull/1099)).
- Fixed unbounded version 1 object-header continuation traversal in `File::from_bytes` and related metadata reads. Each header is limited to 256 continuation visits ([#1069](https://github.com/hdf5-pure/hdf5-pure/pull/1069)).
- Fixed `File::commit` dropping dense attributes when converting a version 1 group header containing Attribute Info. Such conversions return `Error::EditUnsupported` before writing changes ([#1068](https://github.com/hdf5-pure/hdf5-pure/pull/1068)).
- Fixed `FileBuilder::finish` truncating Extensible Array block offsets for sparse chunk grids whose logical offsets exceed the encoded field width. The writer rejects geometry that does not fit the block offset fields ([#1070](https://github.com/hdf5-pure/hdf5-pure/pull/1070)).
- Fixed whole-file creation and repacking placing small metadata blocks across PAGE boundaries or large blocks at unaligned addresses ([#1083](https://github.com/hdf5-pure/hdf5-pure/pull/1083), [#1086](https://github.com/hdf5-pure/hdf5-pure/pull/1086)).
- Fixed `File::commit` placing supported object-header, dense-attribute, and persisted-manager blocks outside legal PAGE metadata boundaries ([#1056](https://github.com/hdf5-pure/hdf5-pure/pull/1056), [#1057](https://github.com/hdf5-pure/hdf5-pure/pull/1057), [#1065](https://github.com/hdf5-pure/hdf5-pure/pull/1065)).
- Fixed staged and immediate append or index growth placing supported array-index blocks outside legal PAGE metadata boundaries. Index allocations with unproved page classification remain unavailable for reuse ([#1079](https://github.com/hdf5-pure/hdf5-pure/pull/1079), [#1081](https://github.com/hdf5-pure/hdf5-pure/pull/1081), [#1082](https://github.com/hdf5-pure/hdf5-pure/pull/1082)).
- Fixed `Group::datasets` and related metadata reads accepting contradictory version 2 B-tree root counts, repeated nodes, incomplete link-index records, or an index with the wrong client type. Full metadata walks use a bounded work allowance ([#1058](https://github.com/hdf5-pure/hdf5-pure/pull/1058)).
- Fixed `Group::datasets` and chunk enumeration returning duplicate entries through repeated version 1 B-tree nodes. Metadata walks reject repeated nodes and inconsistent child levels, with a bounded work allowance ([#1054](https://github.com/hdf5-pure/hdf5-pure/pull/1054)).
- Fixed `Group::datasets` and related streaming reads reporting an invalid signature before truncation for an incomplete version 1 group B-tree header. Buffered and streaming reads check the complete header first ([#1052](https://github.com/hdf5-pure/hdf5-pure/pull/1052)).
- Fixed `DatasetBuilder::with_fill_value` accepting equal-width fill values with incompatible storage datatypes, including through creation properties. Dataset preparation rejects mismatched encodings before writing storage ([#1052](https://github.com/hdf5-pure/hdf5-pure/pull/1052)).
- Fixed `File::commit` ignoring stored attribute thresholds when compact sets grow or dense sets shrink ([#1048](https://github.com/hdf5-pure/hdf5-pure/pull/1048)).
- Fixed repacking dropping stored attribute thresholds and attribute creation metadata ([#1049](https://github.com/hdf5-pure/hdf5-pure/pull/1049)).
- Fixed invalid tag lengths and padded logical tags in `Datatype::Opaque` metadata. Reading rejects malformed tag properties, and writing rejects tags with NULs or more than 247 bytes ([#1045](https://github.com/hdf5-pure/hdf5-pure/pull/1045)).
- Fixed `File::commit` accepting oversized hard Link messages during staged edits ([#1047](https://github.com/hdf5-pure/hdf5-pure/pull/1047)).
- Fixed `File::commit` splitting contiguous PAGE free runs into page-sized records, preventing reuse for larger allocations and inflating manager storage ([#1040](https://github.com/hdf5-pure/hdf5-pure/pull/1040)).
- Fixed `Dataset::datatype` reporting version 1 compound array members as scalars, omitting their dimensions and full byte sizes ([#1027](https://github.com/hdf5-pure/hdf5-pure/pull/1027)).
- Fixed `File::copy` and cross-file copies rejecting a compact group with soft or external links ([#1006](https://github.com/hdf5-pure/hdf5-pure/pull/1006)).
- Fixed `File::copy` and cross-file copies marking the UTF-8 names of a copied group's hard links as ASCII ([#1006](https://github.com/hdf5-pure/hdf5-pure/pull/1006)).
- Fixed `Group::delete` leaving a compact group with soft or external links and the objects below it unreclaimed ([#1006](https://github.com/hdf5-pure/hdf5-pure/pull/1006)).
- Fixed `File::commit` corrupting or dropping symbolic links when converting version-1 groups, including symbol-table groups and groups containing Link messages. Conversion preserves supported link targets and link creation-order metadata ([#771](https://github.com/hdf5-pure/hdf5-pure/pull/771), [#1001](https://github.com/hdf5-pure/hdf5-pure/pull/1001)).
- Fixed `Group::attrs` and related streaming metadata reads reporting truncation errors for invalid object-header versions when alignment padding is absent ([#1000](https://github.com/hdf5-pure/hdf5-pure/pull/1000)).
- Fixed `Group::attrs` reading shared dense attributes from the object's private heap in buffered and streaming files ([#998](https://github.com/hdf5-pure/hdf5-pure/pull/998)).
- Fixed `Dataset::attrs` and related metadata reads accepting version 2 B-tree nodes with a nonzero version, a client type that differs from the owning header, or an incomplete checksum field ([#995](https://github.com/hdf5-pure/hdf5-pure/pull/995)).
- Fixed `Dataset::read_raw` panicking on 32-bit targets for malformed scale-offset raw payloads whose declared size is near `usize::MAX` ([#983](https://github.com/hdf5-pure/hdf5-pure/pull/983)).
- Fixed `Dataset::append` accepting malformed Extensible Array metadata required to plan the append, including when checksum verification is disabled for reads ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- Fixed premature publication of Extensible Array page initialization bits in `Dataset::append`. The editor flushes page contents before writing the bit and requests a durability barrier under the Always synchronization policy ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- Fixed `File::open_rw` leaving complete pages inside unaligned generic-large PAGE free sections unavailable for reuse, while partial edges remain unclassified ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- Fixed unused reserved space being lost after interrupted `Dataset::append` calls in files with persisted free space. Allocations are published through the free-space managers before new references, with more frequent manager rewrites ([#973](https://github.com/hdf5-pure/hdf5-pure/pull/973)).
- Fixed storage growth from superseded partial tails in `Dataset::append` and buffered flushes when the file-space strategy admits reclamation ([#957](https://github.com/hdf5-pure/hdf5-pure/pull/957)).
- Fixed `File::commit` making superseded storage reusable after an uncertain nonpersistent root publication ([#957](https://github.com/hdf5-pure/hdf5-pure/pull/957)).
- Fixed `FileBuilder::finish` and related dataset creation writing incompatible chunk dimension widths for dimensions from 65,536 through 16,777,215 ([#952](https://github.com/hdf5-pure/hdf5-pure/pull/952)).
- Fixed `Dataset::chunk_shape` and related reads rejecting chunk dimensions encoded in three, five, six, or seven bytes ([#952](https://github.com/hdf5-pure/hdf5-pure/pull/952)).
- Fixed `Dataset::read_f64_rows` and related row reads copying incorrect values from malformed chunk records with nonzero trailing offsets ([#950](https://github.com/hdf5-pure/hdf5-pure/pull/950)).
- Fixed `repack` rejecting unallocated datasets with lossy or unsupported filters ([#948](https://github.com/hdf5-pure/hdf5-pure/pull/948)).
- Fixed lost structured causes for invalid dataset requests in `Group::create_dataset` during in-place creation ([#949](https://github.com/hdf5-pure/hdf5-pure/pull/949)).
- Fixed invalid attribute names being accepted by `File::commit` during in-place attribute edits ([#949](https://github.com/hdf5-pure/hdf5-pure/pull/949)).
- Fixed `BufferedAppender` accepting input or completing empty flushes after file closure. Pending bytes remain available for recovery ([#945](https://github.com/hdf5-pure/hdf5-pure/pull/945)).
- Fixed `repack` disabling file-space persistence in the output ([#946](https://github.com/hdf5-pure/hdf5-pure/pull/946)).
- Fixed `Dataset::read_f64` and related chunked reads rejecting completely covered selections with unreadable fill metadata. Readable fill is required when complete coverage is unproven ([#943](https://github.com/hdf5-pure/hdf5-pure/pull/943)).
- Fixed `Group::create_dataset` rejecting deflate compression when `fast-deflate` was enabled with default features disabled ([#941](https://github.com/hdf5-pure/hdf5-pure/pull/941)).
- Fixed `Dataset::fill_value` decoding eight-bit targets as raw bytes and accepting multi-element payloads. Numeric element conversions honor the source datatype, including on empty input ([#940](https://github.com/hdf5-pure/hdf5-pure/pull/940)).
- Fixed `File::commit` deleting distinct compact links whose encoded names decode to the same UTF-8 replacement character. Groups with invalid UTF-8 link names are rejected before writing ([#927](https://github.com/hdf5-pure/hdf5-pure/pull/927)).
- Fixed `Group::groups` and related reads misinterpreting tiny objects in 18-byte fractal-heap IDs ([#924](https://github.com/hdf5-pure/hdf5-pure/pull/924)).
- Fixed `File::commit` overflowing tracked group link creation counters or changing file bytes before rejecting an exhausted counter. Unsupported counters in rebuilt groups are rejected during planning ([#920](https://github.com/hdf5-pure/hdf5-pure/pull/920)).
- Fixed `File::copy` overflowing the stack on a hard-link cycle and copying an object reached through two hard links as two objects. Such a source is rejected ([#922](https://github.com/hdf5-pure/hdf5-pure/pull/922)).
- Fixed `File::copy` rejecting a source nested 1000 groups deep ([#922](https://github.com/hdf5-pure/hdf5-pure/pull/922)).
- Fixed `repack` overflowing the stack on a hard-link cycle and writing an object reached through two hard links as two objects. Such a source is rejected unless the drop paths remove the extra links ([#926](https://github.com/hdf5-pure/hdf5-pure/pull/926)).
- Fixed `repack` overflowing the stack on deeply nested groups. A source with groups nested more than 128 levels deep is rejected ([#928](https://github.com/hdf5-pure/hdf5-pure/pull/928)).
- Fixed `repack` leaving out an object that is not a group, a dataset, or a committed datatype. Such an object is rejected ([#926](https://github.com/hdf5-pure/hdf5-pure/pull/926)).
- Fixed `repack` rejecting a drop path under a dropped group ([#926](https://github.com/hdf5-pure/hdf5-pure/pull/926)).
- Fixed `repack` rejecting a committed datatype in a file with a userblock ([#926](https://github.com/hdf5-pure/hdf5-pure/pull/926)).
- Fixed `Group::groups` and related reads misinterpreting managed heap IDs with non-byte-aligned offsets or trailing padding ([#917](https://github.com/hdf5-pure/hdf5-pure/pull/917)).
- Fixed `FileBuilder::finish` and related dataset creation writing chunks of 4 GiB or more ([#892](https://github.com/hdf5-pure/hdf5-pure/pull/892)).
- Fixed `mat::from_file` and related deserialization pairing the wrong elements of struct arrays whose fields have different dimensions ([#877](https://github.com/hdf5-pure/hdf5-pure/pull/877)).
- Fixed `Dataset::shape` and related reads or edits panicking on invalid fractal-heap identifiers or misinterpreting heap ID framing ([#722](https://github.com/hdf5-pure/hdf5-pure/pull/722), [#724](https://github.com/hdf5-pure/hdf5-pure/pull/724)).
- Fixed `Dataset::shape` and related reads accepting malformed fractal-heap block and header metadata that exceed declared bounds ([#749](https://github.com/hdf5-pure/hdf5-pure/pull/749), [#750](https://github.com/hdf5-pure/hdf5-pure/pull/750)).
- Fixed inconsistent error classification when reading truncated superblocks ([#780](https://github.com/hdf5-pure/hdf5-pure/pull/780)).
- Fixed `FormatError` end-of-file diagnostics omitting full-width source positions ([#813](https://github.com/hdf5-pure/hdf5-pure/pull/813)).
- Fixed overflowing or saturated chunk byte counts in `Dataset::write_staged` and related chunked edits ([#868](https://github.com/hdf5-pure/hdf5-pure/pull/868)).
- Fixed `Dataset::write_staged` overwriting the wrong layout or values when an object header contains multiple Data Layout messages ([#861](https://github.com/hdf5-pure/hdf5-pure/pull/861)).
- Fixed `Dataset::datatype` accepting reserved variable-length metadata or string metadata on sequences ([#862](https://github.com/hdf5-pure/hdf5-pure/pull/862)).
- Fixed `Dataset::append` overstating allocated blocks and capacity in sparse Extensible Array indexes ([#857](https://github.com/hdf5-pure/hdf5-pure/pull/857)).
- Fixed overflowing Extensible Array ranges and statistics in `Dataset::append` ([#856](https://github.com/hdf5-pure/hdf5-pure/pull/856)).
- Fixed `DatasetBuilder::with_path_references` writing unresolved references in chunked datasets, including filtered output ([#854](https://github.com/hdf5-pure/hdf5-pure/pull/854)).
- Fixed `FileBuilder::finish` hashing unresolved variable-length and object-reference values with the `provenance` feature ([#853](https://github.com/hdf5-pure/hdf5-pure/pull/853)).
- Fixed `Dataset::append` using incorrect geometry when Extensible Array secondary blocks use parameters other than the defaults ([#848](https://github.com/hdf5-pure/hdf5-pure/pull/848)).
- Fixed `Dataset::append` and related edits, copies, and repacks dropping or ignoring the partial-edge chunk filter exemption. Exempt partial tails accept appends under lossy pipelines and are filtered when complete ([#845](https://github.com/hdf5-pure/hdf5-pure/pull/845), [#846](https://github.com/hdf5-pure/hdf5-pure/pull/846), [#847](https://github.com/hdf5-pure/hdf5-pure/pull/847), [#909](https://github.com/hdf5-pure/hdf5-pure/pull/909)).
- Fixed `Dataset::read_raw` and related reads accepting present chunks with incorrect decoded lengths ([#839](https://github.com/hdf5-pure/hdf5-pure/pull/839)).
- Fixed `FileBuilder::finish` and related attribute writers omitting or declaring an incorrect character set for non-ASCII attribute names ([#838](https://github.com/hdf5-pure/hdf5-pure/pull/838)).
- Fixed `FileBuilder::finish` and related output methods accepting empty, null-containing, or oversized attribute names ([#835](https://github.com/hdf5-pure/hdf5-pure/pull/835)).
- Fixed `FileBuilder::set_attr` and related setters writing duplicate attributes for repeated names ([#834](https://github.com/hdf5-pure/hdf5-pure/pull/834)).
- Fixed truncated variable-length element counts in `FileBuilder::finish` and related output methods ([#830](https://github.com/hdf5-pure/hdf5-pure/pull/830)).
- Fixed `Dataset::read_raw` and related filter operations rejecting shuffle input with incomplete trailing elements ([#828](https://github.com/hdf5-pure/hdf5-pure/pull/828)).
- Fixed lost logical byte counts in `FormatError` dataset size-mismatch diagnostics on 32-bit targets ([#824](https://github.com/hdf5-pure/hdf5-pure/pull/824)).
- Fixed `Dataset::read_raw_rows` rejecting small or empty windows because dataset extents or coordinates exceed the host pointer width ([#797](https://github.com/hdf5-pure/hdf5-pure/pull/797), [#799](https://github.com/hdf5-pure/hdf5-pure/pull/799), [#822](https://github.com/hdf5-pure/hdf5-pure/pull/822)).
- Fixed `Dataset::read_f64` and related numeric reads omitting offset integer values or misinterpreting unsupported floating-point layouts ([#826](https://github.com/hdf5-pure/hdf5-pure/pull/826)).
- Fixed `FileBuilder::write` losing reusable manager-page tails in whole-file creation after reopening ([#815](https://github.com/hdf5-pure/hdf5-pure/pull/815)).
- Fixed persistent PAGE edits through `File::commit` losing reusable manager-page tails after reopening ([#820](https://github.com/hdf5-pure/hdf5-pure/pull/820)).
- Fixed `FormatError` classifying fixed-width integer overflow as a platform limit ([#810](https://github.com/hdf5-pure/hdf5-pure/pull/810)).
- Fixed `Group::groups` and related reads accepting malformed version 1 group metadata or an invalid superblock leaf-node capacity ([#811](https://github.com/hdf5-pure/hdf5-pure/pull/811)).
- Fixed `Dataset::chunks` and related reads accepting malformed or inconsistent Extensible Array metadata ([#806](https://github.com/hdf5-pure/hdf5-pure/pull/806)).
- Fixed `Dataset::chunks` and related reads misreading Extensible Array super blocks with eight or more data-block addresses ([#806](https://github.com/hdf5-pure/hdf5-pure/pull/806)).
- Fixed `File::commit` returning ambiguous tails of large PAGE object headers to small free lists ([#808](https://github.com/hdf5-pure/hdf5-pure/pull/808)).
- Fixed `mat::from_file` and related deserialization failing on unset MATLAB struct-array fields ([#774](https://github.com/hdf5-pure/hdf5-pure/pull/774)).
- Fixed `Dataset::chunks` and related reads accepting invalid Fixed Array metadata or rejecting empty indexes ([#782](https://github.com/hdf5-pure/hdf5-pure/pull/782)).
- Fixed `Dataset::write_staged` rejecting equivalent one-byte integer datatypes with different byte-order metadata ([#763](https://github.com/hdf5-pure/hdf5-pure/pull/763)).
- Fixed `Dataset::read_string` and related reads misinterpreting 2- and 4-byte lengths in string datasets ([#760](https://github.com/hdf5-pure/hdf5-pure/pull/760)).
- Fixed string and object reads accepting malformed global-heap collections with invalid header or object bounds ([#760](https://github.com/hdf5-pure/hdf5-pure/pull/760)).
- Fixed `FileBuilder::finish` and editing placing global-heap collections in metadata pages under PAGE allocation ([#763](https://github.com/hdf5-pure/hdf5-pure/pull/763)).
- Fixed `File::open_rw` ignoring persisted free space in files with userblocks ([#747](https://github.com/hdf5-pure/hdf5-pure/pull/747)).
- Fixed `File::commit` losing ownership of persistent section-list capacity across reopen or leaving replaced capacity unreclaimed ([#740](https://github.com/hdf5-pure/hdf5-pure/pull/740), [#741](https://github.com/hdf5-pure/hdf5-pure/pull/741)).
- Fixed `File::open` and related snapshot reads using incorrect addresses after image relocation ([#737](https://github.com/hdf5-pure/hdf5-pure/pull/737)).
- Fixed `File::open` and related snapshot reads accepting truncated files after image relocation ([#739](https://github.com/hdf5-pure/hdf5-pure/pull/739)).
- Fixed `Group::groups` and related listings returning members out of order across multiple object-header continuations ([#730](https://github.com/hdf5-pure/hdf5-pure/pull/730)).
- Fixed reads and `Dataset::append` accepting malformed version 2 object headers and continuation messages ([#695](https://github.com/hdf5-pure/hdf5-pure/pull/695), [#729](https://github.com/hdf5-pure/hdf5-pure/pull/729)).
- Fixed `Dataset::chunks` and related reads failing on sparse Extensible Array indexes above `u32::MAX` on 32-bit targets ([#717](https://github.com/hdf5-pure/hdf5-pure/pull/717)).
- Fixed `File::commit` tracking isolated freed regions below the free-space threshold in flat and PAGE files ([#701](https://github.com/hdf5-pure/hdf5-pure/pull/701), [#705](https://github.com/hdf5-pure/hdf5-pure/pull/705)).
- Fixed `Dataset::read_raw_rows` accepting compact or contiguous storage extents inconsistent with the dataset shape and datatype ([#704](https://github.com/hdf5-pure/hdf5-pure/pull/704)).
- Fixed `File::open_rw` reusing freed object storage under strategies without free-space managers ([#700](https://github.com/hdf5-pure/hdf5-pure/pull/700)).
- Fixed `File::file_space_info` omitting version 0 file-space settings ([#699](https://github.com/hdf5-pure/hdf5-pure/pull/699)).
- Fixed edits through `File::open_rw` reusing unverified free regions or freeing live data through malformed free-space managers ([#698](https://github.com/hdf5-pure/hdf5-pure/pull/698)).
- Fixed persisted free-space parsing and editing misinterpreting 2- and 4-byte address or length fields ([#696](https://github.com/hdf5-pure/hdf5-pure/pull/696), [#697](https://github.com/hdf5-pure/hdf5-pure/pull/697)).
- Fixed `Dataset::append` panicking on unsupported Extensible Array bit geometry ([#693](https://github.com/hdf5-pure/hdf5-pure/pull/693)).
- Fixed incorrect member offset widths in `Datatype::Compound` elements from 65,536 through 16,777,215 bytes ([#688](https://github.com/hdf5-pure/hdf5-pure/pull/688)).
- Fixed `AttrValue` missing from the crate root under `no_std` with `alloc` ([#635](https://github.com/hdf5-pure/hdf5-pure/pull/635)).
- Fixed truncated ZFP chunks decoding to zeros in `Dataset::read` and ZFP float output exceeding its header budget ([#620](https://github.com/hdf5-pure/hdf5-pure/pull/620)).
- Fixed `Dataset::read` failing on partial ZFP blocks followed by Deflate ([#632](https://github.com/hdf5-pure/hdf5-pure/pull/632)).
- Fixed `FileBuilder::finish` and related writers truncating length fields for oversized link names or first version 2 object-header chunks ([#675](https://github.com/hdf5-pure/hdf5-pure/pull/675)).
- Fixed `Dataset::shape` and related reads accepting unaligned version 1 object-header message sizes ([#615](https://github.com/hdf5-pure/hdf5-pure/pull/615)).
- Fixed `repack` and editing truncating stored chunk sizes that exceed the chunk index field width ([#690](https://github.com/hdf5-pure/hdf5-pure/pull/690)).
- Fixed `Dataset::fill_value` and reads requiring fill data accepting malformed fill-value policy metadata ([#748](https://github.com/hdf5-pure/hdf5-pure/pull/748), [#752](https://github.com/hdf5-pure/hdf5-pure/pull/752)).
- Fixed `File::open_rw` accepting malformed file-space settings before editing ([#793](https://github.com/hdf5-pure/hdf5-pure/pull/793)).
- Fixed `repack` replacing malformed file-space settings with defaults ([#702](https://github.com/hdf5-pure/hdf5-pure/pull/702)).

## [0.47.0] - 2026-09-20

### Changed

- **Breaking:** `DatatypeByteOrder` implements `Copy`.
- **Breaking:** `Datatype::FixedPoint` and `Datatype::FloatingPoint` group layout fields into new `FixedPointLayout` and `FloatingPointLayout` structs.
- **Breaking:** `MessageType` uses a transparent `u16` representation and preserves unknown message type identifiers without an enum payload. The former CamelCase variants and `Unknown(u16)` constructor remain as deprecated compatibility APIs. `Unknown(id)` pattern matching must use `unknown_id()`.
- Lossy reads of numeric datatypes (e.g. `i32` to `u32`) use soft clamping conversions, matching `libhdf5`.

### Fixed

- `Dataset::read` decodes partial edge chunks stored with skipped filters. Unfiltered edge chunks bypass the inverse filter pipeline, while full chunks process through the pipeline ([#589](https://github.com/hdf5-pure/hdf5-pure/pull/589)).
- `Dataset::read` calculates chunk addresses for datasets whose implicit indices span expanded maximum chunk grids. Repacking these datasets preserves chunk data. Version 4 chunk sizes exceeding 32 bits remain intact until read or allocation operations require host-sized values ([#587](https://github.com/hdf5-pure/hdf5-pure/pull/587)).
- `Dataset::read` converts numeric values when destination and stored datatypes differ ([#597](https://github.com/hdf5-pure/hdf5-pure/pull/597)).
- Version 1 object-header parsing rejects message records whose bodies extend beyond the declared chunk boundary (matching `libhdf5`) ([#607](https://github.com/hdf5-pure/hdf5-pure/pull/607)).
- Version 1 object-header parsing rejects incomplete message prefixes at continuation boundaries (matching `libhdf5` 1.14+) ([#608](https://github.com/hdf5-pure/hdf5-pure/pull/608)).

## [0.46.1] - 2026-09-15

### Fixed

- `DatasetBuilder::with_path_references` resolves a target whose path contains a `.` component against the identified object. Targets written or deleted in the same commit are rejected ([#573](https://github.com/hdf5-pure/hdf5-pure/pull/573)).
- `Group::create_group_with` rejects group creation at the root group path from inside its closure and stages no edits. Group creations staged through group handles report paths lacking link names as invalid ([#573](https://github.com/hdf5-pure/hdf5-pure/pull/573)).
- `FileBuilder::write`, group builders, and in-memory write methods report `FormatError::InvalidLinkName` when a dataset, group, or committed-datatype identifier does not form a valid object path component ([#580](https://github.com/hdf5-pure/hdf5-pure/pull/580)).
- `DatasetBuilder::with_path_references` resolves reference targets regardless of equivalent path formatting when writing complete files ([#580](https://github.com/hdf5-pure/hdf5-pure/pull/580)).
- `RepackOptions::drop_path` accepts target paths across equivalent path formatting. Specifying the root group as a drop path, or providing a source link that does not form a path component, returns `Error::RepackUnsupported` ([#580](https://github.com/hdf5-pure/hdf5-pure/pull/580)).
- `File::persisted_free_space` reports free regions for files with address widths narrower than 8 bytes, enabling subsequent edits to reuse those space regions ([#581](https://github.com/hdf5-pure/hdf5-pure/pull/581)).
- `File::commit` reads the superblock extension at its absolute address when persisting free-space managers ([#584](https://github.com/hdf5-pure/hdf5-pure/pull/584)).

## [0.46.0] - 2026-09-14

### Added

- `RepackOptions::reject_unknown_messages_only_a_writer_must_understand` configures `repack` to reject a source whose object header holds an unknown message type requiring writer support ([#564](https://github.com/hdf5-pure/hdf5-pure/pull/564)).

### Changed

- **Breaking:** A dataspace's unlimited maximum dimension evaluates as `MaxExtent::Unlimited`. The bytes stored in a file remain unchanged ([#562](https://github.com/hdf5-pure/hdf5-pure/pull/562)).
- **Breaking:** The test-only feature checking allocation baselines is renamed to `__heap-baseline` ([#558](https://github.com/hdf5-pure/hdf5-pure/pull/558)).
- Operations on malformed or missing inputs (reads, edits, appends, and copies) return errors describing the specific failure condition ([#566](https://github.com/hdf5-pure/hdf5-pure/pull/566)).
- A chunked dataset whose layout contains an unknown chunk indexing type is rejected with `FormatError::InvalidChunkIndexType` ([#560](https://github.com/hdf5-pure/hdf5-pure/pull/560)).
- The `provenance` feature builds on `sha2` `0.11` ([#559](https://github.com/hdf5-pure/hdf5-pure/pull/559)).

### Fixed

- A lookup or staged write through a file or group handle accepts a complete object path. Repeated or trailing separators and `.` components normalize out, while a leading `/` resolves relative to the root group. Errors identify target objects by their path from the root group ([#567](https://github.com/hdf5-pure/hdf5-pure/pull/567)).
- `Group::delete` and associated staged creation methods reject paths that do not specify a link, including `""`, `"."`, and `"/"` ([#567](https://github.com/hdf5-pure/hdf5-pure/pull/567)).
- `File::open_rw` edits files whose addresses exceed `usize::MAX` on 32-bit target architectures using bounded backing. Address values exceeding platform pointer widths return `FormatError::ValueTooLargeForPlatform`. Files with pre-v2 superblocks or userblocks use whole-file mirroring bounded by platform pointer width ([#561](https://github.com/hdf5-pure/hdf5-pure/pull/561), [#563](https://github.com/hdf5-pure/hdf5-pure/pull/563)).
- An object header holding an unknown message type marked mandatory for readers is rejected with `FormatError::UnsupportedMessage` ([#555](https://github.com/hdf5-pure/hdf5-pure/pull/555)).
- Read-only open operations (`File::open` and related read-only entry points) successfully read objects whose headers contain unknown messages marked mandatory for writers only. Read-write open operations continue to reject these objects ([#564](https://github.com/hdf5-pure/hdf5-pure/pull/564)).

## [0.45.0] - 2026-09-11

### Changed

- **Breaking:** The published crate ships without a build script, mitigating supply-chain attack risks from `build.rs` execution during compilation ([#548](https://github.com/hdf5-pure/hdf5-pure/pull/548)). The libmatio integration test and its linker directives move to the unpublished `hdf5-pure-crosscheck` package behind the private `__matio` feature, removing the internal `matio-crosscheck` feature.

### Fixed

- `Dataset::read` and `Group::get` read files whose superblock specifies unequal address and length widths. Raw data chunk B-tree v1 keys, symbol table entries, and group B-tree keys size correctly according to their respective widths ([#546](https://github.com/hdf5-pure/hdf5-pure/issues/546)).
- Fletcher32 checksum calculation folds running sums to 16 bits, matching `libhdf5`'s `H5_checksum_fletcher32`. Chunks with running sums folding to non-zero multiples of 65,535 calculate valid checksums interoperable with `libhdf5` ([#428](https://github.com/hdf5-pure/hdf5-pure/issues/428)).
- `Group::attrs` and `Dataset::attrs` read an attribute with a null dataspace in a version 1 object header as an empty array. Truncated attribute payloads are rejected with `FormatError::UnexpectedEof` ([#448](https://github.com/hdf5-pure/hdf5-pure/issues/448)).

## [0.44.2] - 2026-09-10

### Changed

- Crate documentation is hosted on docs.rs, covering crate-level pages, task guides in the `_guide` module, and API references. Guide pages ship within the crate package, and <https://hdf5-pure.github.io/hdf5-pure/> redirects to docs.rs ([#531](https://github.com/hdf5-pure/hdf5-pure/pull/531), [#532](https://github.com/hdf5-pure/hdf5-pure/pull/532), [#535](https://github.com/hdf5-pure/hdf5-pure/pull/535), [#536](https://github.com/hdf5-pure/hdf5-pure/pull/536), [#537](https://github.com/hdf5-pure/hdf5-pure/pull/537), [#538](https://github.com/hdf5-pure/hdf5-pure/pull/538)).

## [0.44.1] - 2026-09-08

### Fixed

- HDF5 2.0 files written under latest library bounds read successfully, including compound and array datatypes.
- `Group::named_datatype_references` reports accurate reference counts stored in version 1 object headers.

### Changed

- Dual-licensed under MIT or Apache-2.0 at the user's option ([#511](https://github.com/hdf5-pure/hdf5-pure/pull/511)).
- The repository location updated to `hdf5-pure/hdf5-pure`, and documentation site redirects to <https://hdf5-pure.github.io/hdf5-pure/>.
- Releases publish to crates.io via Trusted Publishing from the repository Release workflow without long-lived tokens.
- The published crate package size decreases from 7.1 MiB to 5.2 MiB by including only the library, examples, licenses, README, and CHANGELOG, while retaining tests, test data, tooling, and documentation source in the repository.

## [0.44.0] - 2026-09-04

In-place editing supports files created by h5py and netCDF-4. `File::open_rw` edits objects tracking attribute creation order and adds datasets or groups to objects tracking link creation order (`track_order=True`). Rewrites preserve object header timestamps and `H5Pset_attr_phase_change` thresholds ([#416](https://github.com/hdf5-pure/hdf5-pure/issues/416), [#422](https://github.com/hdf5-pure/hdf5-pure/pull/422)). `File::open` and `File::open_streaming` read files with shared object header messages (`H5Pset_shared_mesg_index`), resolving datatypes, dataspaces, fill values, filter pipelines, and attributes from the shared-message heap, while `repack` converts shared messages to inline storage ([#417](https://github.com/hdf5-pure/hdf5-pure/issues/417)). Object deletions truncate trailing file space to match active allocations ([#418](https://github.com/hdf5-pure/hdf5-pure/issues/418)). `WriteMarkPolicy::AllowSnapshot` enables read-only path-based snapshots of files active under page-buffered writers ([#419](https://github.com/hdf5-pure/hdf5-pure/issues/419)).

### Added

- `File::open_rw` edits objects tracking attribute creation order (h5py `track_order=True` and netCDF-4 files). New attributes receive the next creation index, overwrites retain existing indices, deletions leave index gaps, and dense attribute sets construct a creation-order B-tree alongside the name index ([#416](https://github.com/hdf5-pure/hdf5-pure/issues/416)).
- `File::open_rw` creates datasets and groups inside groups tracking **link** creation order (h5py `track_order=True` groups and netCDF-4 groups). Additions receive the next link creation index. Additions exceeding the compact-storage threshold (8 links by default) are rejected ([#422](https://github.com/hdf5-pure/hdf5-pure/pull/422)).
- `FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)` enables read-only path-based snapshots of files held by page-buffered writers without in-memory copying via `File::from_bytes`. Callers assert the writer has synchronized. SWMR pairs and read-write opens remain rejected ([#419](https://github.com/hdf5-pure/hdf5-pure/issues/419)).
- `File::open` and `File::open_streaming` read files with shared object header messages (`H5Pset_shared_mesg_index`), resolving datatype, dataspace, fill value, filter pipeline, or attribute messages from the shared-message heap. The `repack` utility rewrites these files with inline messages. Edits that invalidate shared-message tables are rejected ([#417](https://github.com/hdf5-pure/hdf5-pure/issues/417)).

### Fixed

- `Error::FileMarkedInUse` for files marked by page-buffered writers directs callers to `WriteMarkPolicy::AllowSnapshot`, `File::from_bytes`, and `File::clear_swmr_flag` ([#419](https://github.com/hdf5-pure/hdf5-pure/issues/419)).
- Object deletions truncate trailing file space to the filesystem across files with persisted free-space managers and paged files. Commits shorten the file to the end of the last live allocation, aligned to page boundaries when required by the space strategy ([#418](https://github.com/hdf5-pure/hdf5-pure/issues/418)).
- `File::open_rw` preserves object header timestamps and `H5Pset_attr_phase_change` thresholds during in-place edits on files created by `libhdf5`, h5py, or netCDF-4. Modification and change timestamps update to match the edit operation. Phase change thresholds remain preserved ([#422](https://github.com/hdf5-pure/hdf5-pure/pull/422)).

## [0.43.1] - 2026-09-03

A file that deletes and re-appends objects smaller than a megabyte no longer grows without bound: `Dataset::append` and `BufferedAppender` now reuse a freed hole of any size on a paged file and on a file that persists its free-space managers ([#413](https://github.com/hdf5-pure/hdf5-pure/issues/413)). Patch release, no API change.

### Fixed

- `Dataset::append` and `BufferedAppender` reuse a freed hole of any size on a paged file and on a file that persists its free-space managers, where holes under a megabyte were left alone and a file that deleted and re-appended objects smaller than that grew without bound. One manager rewrite now takes every hole the appended chunk fits in, up to a megabyte of them, and places its own tail inside that space rather than at end-of-file ([#413](https://github.com/hdf5-pure/hdf5-pure/issues/413)).

## [0.43.0] - 2026-09-02

Staged edits are addressable while they are still staged. `Group::create_group`, `create_group_with` and `create_dataset` hand back a handle onto the object they stage, so a nested schema is built and its handles kept without a `commit` in between; such a handle stages further edits and answers a staged dataset's shape, maxshape, datatype and filters, reports the new `Error::NotCommitted` for anything that reads bytes, and reports the new `Error::StagingWithdrawn` once `Group::delete` withdraws the staging rather than answering for another object ([#392](https://github.com/hdf5-pure/hdf5-pure/issues/392)). Appends improved on three fronts: `Dataset::append_staged` folds elements into a pending creation, which needs neither an unlimited dimension nor a chunked layout; a filtered dataset grows from a length that is not chunk-aligned by re-encoding its trailing chunk, except under a lossy pipeline where that would change committed values ([#393](https://github.com/hdf5-pure/hdf5-pure/issues/393), [#407](https://github.com/hdf5-pure/hdf5-pure/issues/407)); and `Dataset::append` reuses space an earlier commit freed instead of always extending end-of-file ([#387](https://github.com/hdf5-pure/hdf5-pure/issues/387)). A `FileSpaceStrategy::Page` file also stops growing under delete-and-recreate churn ([#388](https://github.com/hdf5-pure/hdf5-pure/issues/388)), and `with_libver_bounds` and `with_page_buffer_size` accept bounds and budgets they used to refuse ([#390](https://github.com/hdf5-pure/hdf5-pure/issues/390), [#391](https://github.com/hdf5-pure/hdf5-pure/issues/391)). **Breaking:** the three `create_*` methods return a handle instead of `()`, and a handle kept alive holds the file's exclusive lock like any other.

### Added

- A group or dataset staged by `Group::create_group`, `create_group_with` or `create_dataset` is addressable by name in the same session, so a nested schema is built and its handles cached without a `commit` in between. Such a handle stages further edits and answers a staged dataset's shape, maxshape, datatype and filters; anything that reads bytes reports the new `Error::NotCommitted` until the commit, and a handle whose staging `Group::delete` later withdraws reports the new `Error::StagingWithdrawn` rather than answering for another object ([#392](https://github.com/hdf5-pure/hdf5-pure/issues/392)).
- `Dataset::append_staged` on a dataset staged in the same session folds the elements into the pending creation, so it needs neither an unlimited dimension nor a chunked layout, and `Group::delete` of an object staged in the same session withdraws the staging rather than staging a deletion the commit would refuse. Creating over a name the file already holds, or one this session already staged a creation at, is refused at the call — `delete` first to make it a replacement, or to withdraw the staging — so a returned handle never answers for another object. Staging the same group twice stays allowed and hands back another handle onto that one group ([#392](https://github.com/hdf5-pure/hdf5-pure/issues/392)).

### Changed

- **Breaking:** `Group::create_group`, `create_group_with` and `create_dataset` return a handle to the object they stage instead of `()`; a handle kept alive holds the file's exclusive lock like any other, so drop it before reopening the file ([#392](https://github.com/hdf5-pure/hdf5-pure/issues/392)).

### Fixed

- `FileBuilder::with_libver_bounds`, `FileCreateProperties::with_libver_bounds` and `FileAccessProperties::with_libver_bounds` accept a lower bound of `LibVer::V112`, `V114` or `LATEST` and write the 1.10 format, matching `H5Pset_libver_bounds`, where those bounds were refused as unsatisfiable ([#390](https://github.com/hdf5-pure/hdf5-pure/issues/390)).
- `FileAccessProperties::with_page_buffer_size` accepts any budget of at least the file's page size, where it refused one below 1 MiB. A smaller buffer holds less resident memory in exchange for more writes on long contiguous runs; `0` still turns it off ([#391](https://github.com/hdf5-pure/hdf5-pure/issues/391)).
- A `FileSpaceStrategy::Page` file stops growing under delete-and-recreate churn: deleting a group of empty resizable datasets, and repeatedly flushing `Dataset::append_staged`, now return the chunk indexes involved instead of stranding one per cycle. Space whose page type cannot be established is still held back until the whole page around it is free, so `space_accounting().reusable_free_bytes` can lag a delete by up to a page ([#388](https://github.com/hdf5-pure/hdf5-pure/issues/388)).
- `Dataset::append` and `append_raw` grow a filtered dataset whose length is not a whole multiple of its chunk length, re-encoding the trailing chunk into a fresh allocation, so a `BufferedAppender` no longer pays a commit per unaligned flush or excludes staged edits while it owes one. The SWMR writer still refuses filtered appends ([#393](https://github.com/hdf5-pure/hdf5-pure/issues/393)).
- `Dataset::append` and `Dataset::append_staged` refuse to grow a partial trailing chunk under a **lossy** filter pipeline (ZFP, or float D-scale scale-offset), where re-encoding it would change values that are already committed, and `BufferedAppender::flush` will not leave such a dataset off a chunk boundary; such a dataset takes whole-chunk appends from a chunk-aligned length ([#393](https://github.com/hdf5-pure/hdf5-pure/issues/393), [#407](https://github.com/hdf5-pure/hdf5-pure/issues/407)).
- `Dataset::append` and `BufferedAppender` reuse space an earlier commit freed on a paged file and on a file that persists its free-space managers, where they always extended end-of-file; the session takes that space out of the on-disk managers before writing into it, so a crash can strand it but never hand it out twice. Holes smaller than a megabyte are left alone, and the SWMR writer still appends at end-of-file ([#387](https://github.com/hdf5-pure/hdf5-pure/issues/387)).

## [0.42.0] - 2026-08-29

Reading a file no longer needs a filesystem path. `File::from_source` and `File::from_source_with_options` open a file for streaming reads over anything implementing `Source`, exported now along with `ReadSeekSource` — an object store addressed by range request, a WebAssembly guest handed byte ranges by its host, a decrypting layer over a file — with the same on-demand metadata and chunk reads `File::open_streaming` gives a path, so peak memory tracks what a read touches rather than the size of the file ([#27](https://github.com/hdf5-pure/hdf5-pure/issues/27)). A file the superblock marks as held by a writer is refused here as it is by the path opens, naming the recovery a caller without a path can actually reach, and a source that answers a read short is refused rather than followed into a parser. Additive minor bump.

### Added

- `File::from_source` and `File::from_source_with_options` open a file for streaming reads from any `Source` — an object store addressed by range request, a WebAssembly guest handed byte ranges by its host — with the same on-demand metadata and chunk reads `File::open_streaming` gives a path. `Source` and `ReadSeekSource` are exported to implement and to reuse; a file the superblock marks as held by a writer is refused here too, and a source that answers a read short is refused rather than followed into a parser ([#27](https://github.com/hdf5-pure/hdf5-pure/issues/27)).

## [0.41.0] - 2026-08-27

Variable-length string attributes and oversized attribute sets are supported. `AttrValue::VarLenString` and its three variants write the standard variable-length string datatype (`H5T_STRING` with `STRSIZE = H5T_VARIABLE`), matching h5py and `libhdf5` ([#383](https://github.com/hdf5-pure/hdf5-pure/issues/383)). `Group::set_attr` and `Dataset::set_attr` write attribute sets exceeding object header capacity into a fractal heap on `commit` and rebuild objects already storing dense attributes ([#102](https://github.com/hdf5-pure/hdf5-pure/issues/102)). `Superblock`, `MessageType`, and `BaseAddress` are exported from the crate root, enabling direct access to `File::superblock().base_address` as a numeric value ([#323](https://github.com/hdf5-pure/hdf5-pure/issues/323)). **Breaking:** Variable-length string attributes decode as `VarLenString` variants, `AttrValue::VarLenAsciiArray` is renamed `VarLenAsciiCharArray`, and `Superblock::serialize` is internal.

### Added

- `AttrValue::VarLenString`, `VarLenStringArray`, `VarLenAsciiString`, and `VarLenAsciiStringArray` write attributes in the standard variable-length string datatype (`H5T_STRING` with `STRSIZE = H5T_VARIABLE`), matching h5py and `libhdf5`. `VarLenAsciiCharArray` writes MATLAB's sequence-of-one-byte-strings shape ([#383](https://github.com/hdf5-pure/hdf5-pure/issues/383)).
- `Superblock`, `MessageType`, and `BaseAddress` are exported from the crate root, so types returned by `File::superblock` and `Error::MissingMessage` can be referenced in type signatures and stored. Both `Superblock` and `MessageType` are `#[non_exhaustive]` to accommodate future format extensions ([#323](https://github.com/hdf5-pure/hdf5-pure/issues/323)).
- `Group::set_attr` and `Dataset::set_attr` write attribute sets exceeding object header capacity - more than eight attributes or messages overflowing the 2-byte size field - into a fractal heap on `commit`, and rebuild objects already storing dense attributes. Datasets and groups created in place support dense attribute sets. Moving an attribute holding a repointable object reference out of the header is rejected to maintain reference repointing during commits. Replaced heaps are retained for `repack` reclamation, and dense (fractal-heap) _link_ storage is rejected ([#102](https://github.com/hdf5-pure/hdf5-pure/issues/102)).

### Fixed

- `File::superblock().base_address` provides numeric value access via `BaseAddress::get` ([#323](https://github.com/hdf5-pure/hdf5-pure/issues/323)).
- `FileBuilder::set_attr_committed` and related `DatasetBuilder` and `GroupBuilder` methods stage variable-length string attributes into the file's global heap, writing valid string addresses readable by `libhdf5` ([#383](https://github.com/hdf5-pure/hdf5-pure/issues/383)).

### Changed

- **Breaking:** `Superblock::serialize` and associated `parse` constructors are crate-internal ([#323](https://github.com/hdf5-pure/hdf5-pure/issues/323)).
- **Breaking:** Variable-length string attributes decode as `VarLenString` variants, preserving the on-disk datatype across round-trip writes ([#383](https://github.com/hdf5-pure/hdf5-pure/issues/383)).
- **Breaking:** `AttrValue::VarLenAsciiArray` is renamed `VarLenAsciiCharArray` with `type_name` `"vlen_ascii_char[]"`. It writes MATLAB's VLEN sequence of one-byte strings, while `VarLenAsciiStringArray` writes variable-length ASCII strings ([#383](https://github.com/hdf5-pure/hdf5-pure/issues/383)).

## [0.40.0] - 2026-08-26

A read-write session gathers small writes into one per dirty page. A commit of eight staged dataset creations issues 4 write operations. `FileAccessProperties::with_page_buffer_size` adds an opt-in write-back page buffer for long sessions on paged or unpaged files, whereas `H5Pset_page_buffer_size` requires a paged file ([#288](https://github.com/hdf5-pure/hdf5-pure/issues/288), [#308](https://github.com/hdf5-pure/hdf5-pure/issues/308), [#357](https://github.com/hdf5-pure/hdf5-pure/issues/357)). Free-space management reuses space freed by earlier commits across paged files, persisted free-space managers, `Dataset::append`, `BufferedAppender`, and variable-length overwrites ([#286](https://github.com/hdf5-pure/hdf5-pure/issues/286), [#321](https://github.com/hdf5-pure/hdf5-pure/issues/321), [#349](https://github.com/hdf5-pure/hdf5-pure/issues/349), [#358](https://github.com/hdf5-pure/hdf5-pure/issues/358)). Typed whole-dataset readers decode a single row window at a time ([#289](https://github.com/hdf5-pure/hdf5-pure/issues/289)). Increasing a `MetadataCacheConfig` budget maintains read performance by indexing entries ([#367](https://github.com/hdf5-pure/hdf5-pure/issues/367)). `File::metadata_cache_stats` and `Dataset::chunk_cache_stats` expose cache performance statistics ([#353](https://github.com/hdf5-pure/hdf5-pure/issues/353), [#356](https://github.com/hdf5-pure/hdf5-pure/issues/356)). A `File::open_rw` commit performs atomic object replacements in a single commit ([#305](https://github.com/hdf5-pure/hdf5-pure/issues/305)). Datasets are validated when staged. A rejected commit preserves the staged set and restores pre-existing values ([#316](https://github.com/hdf5-pure/hdf5-pure/issues/316), [#344](https://github.com/hdf5-pure/hdf5-pure/issues/344)). Object references are screened against deleted or relocated objects ([#314](https://github.com/hdf5-pure/hdf5-pure/issues/314), [#317](https://github.com/hdf5-pure/hdf5-pure/issues/317), [#318](https://github.com/hdf5-pure/hdf5-pure/issues/318), [#324](https://github.com/hdf5-pure/hdf5-pure/issues/324)). `DatasetBuilder::with_ascii_strings` writes fixed-width string datasets ([#355](https://github.com/hdf5-pure/hdf5-pure/issues/355)). `Dataset::write_staged` overwrites variable-length string datasets on any layout ([#321](https://github.com/hdf5-pure/hdf5-pure/issues/321)). `MatError::from_source` carries embedded error types through MAT builder closures ([#378](https://github.com/hdf5-pure/hdf5-pure/pull/378)). **Breaking:** A `Dataset` or `Group` handle remains valid across commits by re-resolving its path ([#351](https://github.com/hdf5-pure/hdf5-pure/issues/351)). `File::group`, `Group::named_datatype`, and path resolution reject targets pointing to invalid object types with `Error::NotAGroup` and `Error::NotANamedDatatype`, matching `H5Gopen` and `H5Topen` ([#352](https://github.com/hdf5-pure/hdf5-pure/issues/352), [#364](https://github.com/hdf5-pure/hdf5-pure/issues/364), [#365](https://github.com/hdf5-pure/hdf5-pure/issues/365)). Attributes maintain stored widths, adding 8-, 16-, and 32-bit integer variants, `F32`, and sized fixed-width string variants to `AttrValue` ([#350](https://github.com/hdf5-pure/hdf5-pure/issues/350), [#354](https://github.com/hdf5-pure/hdf5-pure/issues/354), [#359](https://github.com/hdf5-pure/hdf5-pure/issues/359)). Invalid file structures are rejected: numeric elements wider than 8 bytes ([#361](https://github.com/hdf5-pure/hdf5-pure/issues/361)), Extensible or Fixed Array indices with mismatched checksums ([#312](https://github.com/hdf5-pure/hdf5-pure/issues/312)), and datasets with external storage ([#293](https://github.com/hdf5-pure/hdf5-pure/issues/293), [#331](https://github.com/hdf5-pure/hdf5-pure/issues/331), [#336](https://github.com/hdf5-pure/hdf5-pure/issues/336)). Interrupted in-place appends publish values and checksums atomically in one write ([#307](https://github.com/hdf5-pure/hdf5-pure/issues/307)).

### Added

- A `File::open_rw` commit accepts a delete and a create at the same path, completing object replacement in a single commit and linearization point. A dataset can replace a group or vice versa. Replacing a group discards its subtree. Staged edits to an object undergoing replacement are rejected ([#305](https://github.com/hdf5-pure/hdf5-pure/issues/305)).
- `Dataset::write_staged` overwrites variable-length string datasets configured with `with_vlen_strings` across contiguous, compact, and chunked (including filtered) layouts. Configurations using `with_path_references` are rejected ([#321](https://github.com/hdf5-pure/hdf5-pure/issues/321)).
- Overwriting a variable-length dataset reclaims the global heap collection placed by the preceding overwrite in the current session. String rotations within a session reuse global heap allocations. Reclaim applies to collections placed by the active session ([#321](https://github.com/hdf5-pure/hdf5-pure/issues/321)).
- `File::metadata_cache_stats` reports `MetadataCacheConfig` performance metrics including hit rate, evictions, and occupancy. `File::reset_metadata_cache_stats` resets these counters without evicting cached entries. The adaptive-resize policy of `H5AC_cache_config_t` is not modeled ([#353](https://github.com/hdf5-pure/hdf5-pure/issues/353)).
- `DatasetBuilder::with_ascii_strings` and `with_strings` write fixed-width string datasets, sizing the datatype to the longest value and padding shorter entries. `with_ascii_strings_sized` and `with_strings_sized` set an explicit width to accommodate future values. Values exceeding the declared width trigger `FormatError::FixedStringTooLong` ([#355](https://github.com/hdf5-pure/hdf5-pure/issues/355)).
- `Dataset::chunk_cache_stats` reports `ChunkCacheConfig` metrics including hit rate, rejections, evictions, and invalidations. `Dataset::reset_chunk_cache_stats` clears these counters without dropping cached chunks. Full dataset reads update `rejections()`, while row-window reads update `evictions()`. `H5Pset_cache`'s `rdcc_w0` parameter is not modeled ([#356](https://github.com/hdf5-pure/hdf5-pure/issues/356)).
- `FileAccessProperties::with_page_buffer_size` configures a write-back page buffer for read-write sessions, operating as the `H5Pset_page_buffer_size` equivalent on paged or unpaged files. Executing 32 chunk appends and a commit performs 5 write operations. The session marks the superblock during execution. If interrupted during a flush, both this crate and `libhdf5` reject the resulting file ([#308](https://github.com/hdf5-pure/hdf5-pure/issues/308), [#357](https://github.com/hdf5-pure/hdf5-pure/issues/357)).
- `MatError::from_source` carries custom error types through builder closures and `DataProducer` as `MatError::Source`. Embedding crates recover the inner error via `Error::source` and `downcast_ref` ([#378](https://github.com/hdf5-pure/hdf5-pure/pull/378)).

### Changed

- Read-write sessions gather write operations into one per dirty page. A commit of eight staged dataset creations on a paged file issues 4 writes. On-disk byte layouts and error recovery states remain identical. The SWMR writer does not gather writes ([#288](https://github.com/hdf5-pure/hdf5-pure/issues/288)).
- Typed whole-dataset readers (`Dataset::read_f64` and related methods) decode data in row windows. Peak memory usage equals the returned dataset plus approximately 1 MiB. Reading an 8 MiB `f64` dataset allocates 10.1 MiB peak memory ([#289](https://github.com/hdf5-pure/hdf5-pure/issues/289)).
- Steady-state in-place appends in unbuffered sessions and SWMR operations execute 5 write operations per append. Each checksummed structure publishes in a single write ([#307](https://github.com/hdf5-pure/hdf5-pure/issues/307)).
- Row-window reads extract target chunks from the cached chunk index. Windowed reads incur a constant memory allocation per chunk ([#289](https://github.com/hdf5-pure/hdf5-pure/issues/289)).
- **Breaking:** Value overwrites specifying chunking, filters, extensible shapes, attributes, or fill values are rejected by `Dataset::write` and `Dataset::write_staged` at the time the write is staged ([#318](https://github.com/hdf5-pure/hdf5-pure/issues/318)).
- **Breaking:** Datasets staged in `File::open_rw` sessions are validated upon staging. Invalid shapes, missing datatypes, or unsupported write options report errors immediately from `Group::create_dataset`, `Dataset::write_staged`, or `create_group_with` closures ([#316](https://github.com/hdf5-pure/hdf5-pure/issues/316)).

### Fixed

- **Breaking:** Numeric elements wider than 8 bytes are rejected with `FormatError::NumericElementTooWide`. This rule applies to typed numeric readers for datasets and attributes. Rejected attributes are omitted from `attrs()` but remain visible via `attr_datatypes()`. `read_raw` remains unchanged ([#361](https://github.com/hdf5-pure/hdf5-pure/issues/361)).
- Metadata cache lookups use index structures. Increasing `MetadataCacheConfig` memory limits maintains constant-time read performance regardless of cached entry counts ([#367](https://github.com/hdf5-pure/hdf5-pure/issues/367)).
- **Breaking:** `Dataset` and `Group` handles remain valid following a `File::commit` by resolving their objects by path. Reads using handles for deleted objects fail as path lookup errors. Handles acquired via `Dataset::dereference` return `Error::StaleHandle` after commit operations execute. Both handle types implement `Clone` ([#351](https://github.com/hdf5-pure/hdf5-pure/issues/351)).
- **Breaking:** `File::group` and `Group::group` reject paths targeting non-group objects with `Error::NotAGroup`, matching `H5Gopen`. Replacing a group with a dataset leaves handles reporting `Error::NotAGroup` ([#352](https://github.com/hdf5-pure/hdf5-pure/issues/352)).
- **Breaking:** `Group::named_datatype` and `Group::named_datatype_references` reject paths targeting non-committed-datatype objects with `Error::NotANamedDatatype`, matching `H5Topen` ([#364](https://github.com/hdf5-pure/hdf5-pure/issues/364)).
- **Breaking:** Path resolution through a non-group object returns `Error::NotAGroup` identifying the non-group path segment. For example, `File::group("a/b/c")` stopped by a dataset at `a/b` reports `a/b`. Unresolved components return `FormatError::PathNotFound` ([#365](https://github.com/hdf5-pure/hdf5-pure/issues/365)).
- **Breaking:** Integer attributes preserve their stored bit widths. `AttrValue` adds 8-, 16-, and 32-bit integer and array variants. A 16-bit attribute decodes as `AttrValue::I16` and serializes in two bytes. Bit widths lacking direct Rust integer counterparts convert to 64-bit representations ([#350](https://github.com/hdf5-pure/hdf5-pure/issues/350)).
- **Breaking:** Floating-point attributes preserve their stored bit widths via `AttrValue::F32` and `F32Array`. A 4-byte attribute decodes as `F32`. `as_f64` and `to_f64s` convert both 32-bit and 64-bit float attributes ([#354](https://github.com/hdf5-pure/hdf5-pure/issues/354)).
- **Breaking:** Fixed-width string attributes preserve stored slot widths. Padded attribute slots decode as `AttrValue::AsciiStringSized`. Constructors like `AttrValue::ascii_string_sized` set explicit slot sizes (`H5T_C_S1` with `H5Tset_size(N)`). Slots sized exactly to string content decode as `AsciiString` ([#359](https://github.com/hdf5-pure/hdf5-pure/issues/359)).
- Invalid link targets in files with userblocks are rejected. Address calculations relative to the superblock base address use checked arithmetic, reporting overflow or invalid bounds as `FormatError::OffsetOverflow` or `FormatError::AddressBelowBase` ([#323](https://github.com/hdf5-pure/hdf5-pure/issues/323)).
- Files persisting free space reuse space freed by earlier commits for extension and free-space-manager metadata blocks during commits. `FileSpaceStrategy::FsmAggr` files reuse freed allocations ([#358](https://github.com/hdf5-pure/hdf5-pure/issues/358)).
- Repeated reads of chunked datasets exceeding cache capacity retain active chunks. Reads preserve both served and placed chunks in cache ([#356](https://github.com/hdf5-pure/hdf5-pure/issues/356)).
- Sequential whole-dataset reads of memory-backed chunked datasets iterate chunks in file offset order ([#356](https://github.com/hdf5-pure/hdf5-pure/issues/356)).
- `Dataset::append` and `BufferedAppender` allocate chunks and index blocks from free space freed by preceding commits. Files with persisted free-space managers append at end-of-file to maintain free-space record consistency ([#349](https://github.com/hdf5-pure/hdf5-pure/issues/349)).
- A `File::commit` rejected prior to publication restores overwritten data values, preserving pre-commit dataset states. If restoration fails, the operation returns `Error::CommitPartiallyApplied` ([#344](https://github.com/hdf5-pure/hdf5-pure/issues/344)).
- `File::create_with_options` rejects userblocks combined with `FileSpaceStrategy::Page`. Non-zero base address files do not persist free space, preventing paged files without free space from opening in read-write mode ([#308](https://github.com/hdf5-pure/hdf5-pure/issues/308)).
- `DatasetBuilder` clears previous staging state when supplied with new element data, preventing address patching conflicts between sequential data calls ([#321](https://github.com/hdf5-pure/hdf5-pure/issues/321)).
- `repack` preserves the filter pipeline order and filter optional flags from source datasets ([#333](https://github.com/hdf5-pure/hdf5-pure/issues/333)).
- `File::copy` and `File::copy_from` copy datasets with unallocated storage by creating matching unallocated storage in the target file, aligning with `repack` ([#336](https://github.com/hdf5-pure/hdf5-pure/issues/336)).
- `File::copy` and `File::copy_from` reject datasets stored in external files (`H5Pset_external`) by name. Deleting an external dataset retains its object header as dead space ([#336](https://github.com/hdf5-pure/hdf5-pure/issues/336)).
- **Breaking:** `FileBuilder` rejects datasets staging element data with zero-element shapes. Staging zero data elements for zero-element shapes remains valid ([#332](https://github.com/hdf5-pure/hdf5-pure/issues/332)).
- **Breaking:** Reading datasets stored in external files (`H5Pset_external`) returns `FormatError::UnsupportedExternalStorage`. Shape, datatype, and layout metadata remain readable ([#331](https://github.com/hdf5-pure/hdf5-pure/issues/331)).
- **Breaking:** Overwriting or appending to datasets with external storage is rejected. Attribute edits remain supported. Replacing an external dataset via deletion and recreation in a single commit is supported ([#331](https://github.com/hdf5-pure/hdf5-pure/issues/331)).
- **Breaking:** `repack` rejects datasets stored in external files (`H5Pset_external`) ([#293](https://github.com/hdf5-pure/hdf5-pure/issues/293)).
- `repack` preserves unallocated datasets as unallocated storage in the target file. Resizable destination datasets maintain chunk index structures ([#293](https://github.com/hdf5-pure/hdf5-pure/issues/293)).
- Editing a group referenced by multiple hard links is rejected, matching the rule for relocating dataset writes ([#327](https://github.com/hdf5-pure/hdf5-pure/issues/327)).
- Object references update target addresses when a `File::open_rw` commit relocates the referenced object header. Unreachable addresses in chunked dataset data, dense attributes, or variable-length references remain unmodified ([#324](https://github.com/hdf5-pure/hdf5-pure/issues/324)).
- `Dataset::write_staged` rejects builders configured with `with_path_references`. Overwriting with `with_reference_data` remains supported ([#318](https://github.com/hdf5-pure/hdf5-pure/issues/318)).
- A rejected `File::commit` preserves the staged edit batch. Staging calls that fail stage no partial edits, including `create_group_with` closures ([#316](https://github.com/hdf5-pure/hdf5-pure/issues/316)).
- Object references pointing to children of groups deleted in the same commit are rejected ([#314](https://github.com/hdf5-pure/hdf5-pure/issues/314)).
- **Breaking:** Object references supplied as raw addresses (`with_reference_data`, `with_raw_data`, or `File::copy`) are screened at `commit` against deleted objects. Supplied addresses referring to headers relocated by the commit are rejected. Datatypes with unparseable references (widths over 8 bytes, dataset-region references, variable-length references, or complex compounds) are rejected ([#317](https://github.com/hdf5-pure/hdf5-pure/issues/317)).
- `File::open_rw` commits adding object-reference datasets that target paths created in the same commit execute cleanly on files with userblocks ([#317](https://github.com/hdf5-pure/hdf5-pure/issues/317)).
- **Breaking:** Extensible-Array and Fixed-Array chunk index checksums are validated, matching `libhdf5`. Indices with mismatched checksums are rejected during reads and free-space reclamation, returning `ChecksumMismatch` ([#312](https://github.com/hdf5-pure/hdf5-pure/issues/312)).
- In-place appends to datasets with Extensible Array headers specifying element widths larger than contained fields are rejected ([#307](https://github.com/hdf5-pure/hdf5-pure/issues/307)).
- In-place appends publish data values and covering checksums in a single atomic write operation ([#307](https://github.com/hdf5-pure/hdf5-pure/issues/307)).
- Paged files (`FileSpaceStrategy::Page`) allocate updated free-space managers in existing free space. Unallocated pages can be reassigned between page types upon release ([#286](https://github.com/hdf5-pure/hdf5-pure/issues/286)).

## [0.39.0] - 2026-08-17

Unallocated storage evaluates to the dataset's fill value, aligning with `libhdf5`. Unallocated chunks in partly written datasets also return the fill value ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)). A `File::open_rw` session can create empty chunked and extensible datasets, enabling schema-first writers to declare resizable datasets up front and grow them with `Dataset::append_staged`. Chunked datasets with `maxshape` exceeding shape in dimensions past the first write chunk-index slot numbering aligned with `libhdf5` layout requirements. An Extensible Array allocates only the data blocks containing chunks, so a 256-chunk dataset with `maxshape [unlimited, 65536]` writes 376 KB ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)). A chunk covering the dataset's edge pads with the fill value ([#296](https://github.com/hdf5-pure/hdf5-pure/issues/296)). Scale-offset records the dataset's fill value in its filter parameters, matching `libhdf5`. `DatasetBuilder::with_fill_value` configures the encoder, `Dataset::append_staged` grows scale-offset datasets written by `libhdf5` or h5py, and `repack` re-encodes scale-offset data ([#287](https://github.com/hdf5-pure/hdf5-pure/issues/287), [#297](https://github.com/hdf5-pure/hdf5-pure/issues/297), [#300](https://github.com/hdf5-pure/hdf5-pure/issues/300)). Opening a dataset or group by path isolates child lookups, with a lookup in a 1,024-child group allocating 23 KiB across 16 blocks ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)). **Breaking:** `FormatError::NoDataAllocated` is removed because unallocated storage evaluates successfully.

### Added

- A `File::open_rw` session can create an empty (zero-element) chunked or extensible dataset, so a schema-first writer declares its resizable datasets up front and grows them with `Dataset::append_staged`. Explicit `with_chunks` dimensions are required ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).
- `FormatError::UnreadableFillValue` reports a Fill Value message this parser cannot read on an unallocated dataset requiring that message. A dataset with fully allocated storage reads normally ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).

### Changed

- Opening a dataset or group by path (`File::dataset`, `File::group`) or by name (`Group::dataset`, `Group::group`) performs targeted lookups. A single lookup in a 1,024-child group allocates 23 KiB in 16 blocks. Opening each member of a large group incurs the group lookup cost once per open. A link with a malformed target does not affect lookups for different names. Listing the group continues to report the link ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- `DatasetBuilder::with_vlen_strings` stages strings directly without creating per-element copies. Writing 32,768 strings allocates 6.6 MiB across 104 blocks ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- `Dataset::append` reserves memory for its batch up front. Performing 512 appends of a 4 KiB chunk allocates 6.7 MiB across 14,469 blocks ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- A scale-offset dataset records its fill value in the filter's parameters, matching `libhdf5`. `DatasetBuilder::with_fill_value` configures the encoder to store elements equal to the fill value as a reserved code. A dataset without an explicit fill value records the default value of zero, matching `libhdf5`. In lossy float D-scale mode, elements within one decimal quantum of the recorded fill value decode as that fill value ([#297](https://github.com/hdf5-pure/hdf5-pure/issues/297)).

### Removed

- **Breaking:** `FormatError::NoDataAllocated` is removed. Unallocated storage evaluates successfully ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).

### Fixed

- `repack` re-encodes scale-offset datasets whose filters record a fill value. This includes datasets created by `libhdf5` or h5py, as `libhdf5` records a fill value on all scale-offset datasets. Lossy float mode remains rejected ([#297](https://github.com/hdf5-pure/hdf5-pure/issues/297)).
- Scale-offset rounds scaled residuals using the `llround` implementation from `libhdf5` ([#300](https://github.com/hdf5-pure/hdf5-pure/issues/300)).
- A chunked dataset whose `maxshape` exceeds its shape in any dimension past the first writes with the chunk-index slot numbering required by `libhdf5`. Index slots are numbered over the dataset's maximum chunk grid, and Extensible Array unlimited dimensions rotate to the front ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A page of an Extensible Array data block holding no chunks is recorded as present, ensuring chunks in subsequent pages are read ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- Both chunked readers step over uninitialized pages in an Extensible Array data block. Files with pages written out of order by `libhdf5` read completely ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A chunked dataset specifying a maximum extent of zero alongside a non-zero current extent is rejected ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A chunked dataset storing one chunk with a `maxshape` permitting growth uses a Fixed Array layout ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A `maxshape` with multiple unlimited dimensions is rejected. Version-2 B-tree chunk indices are not supported for writing ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- An Extensible Array allocates only the data blocks containing chunks, matching `libhdf5`. A 256-chunk dataset with `maxshape [unlimited, 65536]` writes 376 KB ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A `maxshape` whose chunk index would allocate over 32 MiB for unallocated chunk descriptors is rejected. Memory limits evaluate in bytes so filtered indices with wider elements receive an identical memory allocation ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A chunk indexed beyond the 8,589,934,580 element slots addressable by an Extensible Array is rejected ([#299](https://github.com/hdf5-pure/hdf5-pure/issues/299)).
- A chunk covering a dataset edge fills padding slots past that edge with the dataset fill value. A Fill Value message that cannot be parsed rejects the write ([#296](https://github.com/hdf5-pure/hdf5-pure/issues/296)).
- Reading a dataset with unallocated storage returns its fill value for contiguous and chunked layouts across whole reads and row windows. Unallocated chunks in partly written datasets evaluate to the fill value. Datasets with Fill Value messages setting `H5D_FILL_TIME_NEVER` return zeros. A `repack` operation on an unwritten dataset writes fill values ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).
- An empty **filtered** chunked dataset configures its chunk-index element width to support compressed chunks ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).
- An empty **fixed-shape** chunked dataset writes with no chunk index, matching `libhdf5` ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).
- `Dataset::append_staged` grows scale-offset datasets written by `libhdf5` or h5py. Repacking a scale-offset dataset with a defined fill value remains rejected ([#287](https://github.com/hdf5-pure/hdf5-pure/issues/287)).
- A scale-offset chunk whose values span too much of the datatype to pack writes the header format matching `libhdf5` ([#287](https://github.com/hdf5-pure/hdf5-pure/issues/287)).
- `ScaleOffset::Integer(n)` with `n` equal to the datatype's bit width stores the chunk unfiltered, matching `libhdf5`. Specifying `n` larger than the datatype is rejected on read and write paths ([#287](https://github.com/hdf5-pure/hdf5-pure/issues/287)).
- A scale-offset chunk whose header declares zero bits per element while its filter declares a fill value reads as that fill value, matching `libhdf5` ([#287](https://github.com/hdf5-pure/hdf5-pure/issues/287)).
- Requesting an extensible zero-element dataset without `with_chunks` is rejected with `FormatError::InvalidChunkGeometry` ([#284](https://github.com/hdf5-pure/hdf5-pure/issues/284)).

## [0.38.0] - 2026-08-16

Reading and writing cost substantially less memory. A chunked read allocates about half as much, a variable-length read is roughly an order of magnitude faster over a large heap collection and allocates forty times less often, a deflated write allocates thirty-five times less, and writing a chunked dataset allocates a quarter as often for about 25% fewer bytes: the zlib codec is built once per call rather than once per chunk, sizing a structure no longer builds it once to measure and again to keep, and a whole read fills the chunk cache instead of evicting its own chunks ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228), [#265](https://github.com/hdf5-pure/hdf5-pure/issues/265), [#275](https://github.com/hdf5-pure/hdf5-pure/issues/275)). Two test binaries hold those figures in place: `tests/allocation_bounds.rs` states the scaling rules and runs in every configuration, and `tests/allocation_baseline.rs` pins the exact numbers on one platform behind the new `heap-baseline` feature. On the writing side, `Dataset::buffered_appender` holds appended elements in memory and writes them a whole chunk at a time, so a filtered dataset takes an append of any length ([#262](https://github.com/hdf5-pure/hdf5-pure/issues/262)); `FileAccessProperties::with_sync_policy(SyncPolicy::OnClose)` drops the `fsync` from every commit and append in favour of one at `close`, with the new `File::sync` for checkpoints in between ([#263](https://github.com/hdf5-pure/hdf5-pure/issues/263)); and a `File::open_rw` commit reuses freed space for chunk data, chunk indexes and dense attribute heaps where it always appended, paged files included ([#261](https://github.com/hdf5-pure/hdf5-pure/issues/261)). Four kinds of malformed file that used to panic or decode as valid are now refused: a datatype declaring a zero-byte element size ([#268](https://github.com/hdf5-pure/hdf5-pure/issues/268)), an Extensible Array element too narrow to hold the address it must contain, a truncated Extensible Array index block ([#278](https://github.com/hdf5-pure/hdf5-pure/pull/278)), and a deflated chunk whose zlib stream ends before its checksum, which read as valid data whenever it happened to decode to the expected length ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)). **Breaking:** the `parallel` cargo feature and its `rayon` dependency are gone — the feature gated a chunked-read path no public entry point reached, so no read changes behavior — along with seven names deprecated in 0.26.0 and 0.28.0 and five error variants that were never constructed ([#280](https://github.com/hdf5-pure/hdf5-pure/pull/280)); `CompoundTypeBuilder::build` returns a `Result`, and `FormatError::ShapeDataMismatch` carries its element size as a `NonZeroUsize`. Files written by earlier versions still read.

### Added

- The `heap-baseline` cargo feature enables a maintainer-only test that checks this crate's recorded allocation figures; it is not a run-time dependency ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- `Dataset::buffered_appender` returns a `BufferedAppender` that holds appended elements in memory and writes them a whole chunk at a time, so a filtered dataset takes any append length; buffered elements reach the file only on `flush`, `finish`, or `discard`, and a SWMR session is refused ([#262](https://github.com/hdf5-pure/hdf5-pure/issues/262)).
- `FileAccessProperties::with_sync_policy(SyncPolicy::OnClose)` drops the `fsync` from every commit and append, leaving one at `close`, with the new `File::sync` for checkpoints in between; writes still reach the operating system as they are made, so what moves to the caller is power-loss durability within the session ([#263](https://github.com/hdf5-pure/hdf5-pure/issues/263)).
- A staged edit that would stop a live `BufferedAppender` from flushing — one naming its dataset or an ancestor, any edit at all while it still owes a realignment, or a second appender on the same dataset — is refused with `Error::EditUnsupported` at the call that makes it, rather than losing the buffered elements when the appender drops ([#262](https://github.com/hdf5-pure/hdf5-pure/issues/262)).
- `Datatype::element_size` returns the element width as a `NonZeroU32`, refusing a zero-width type; prefer it to `type_size` wherever the width is about to be divided by ([#272](https://github.com/hdf5-pure/hdf5-pure/pull/272)).

### Changed

- **Breaking:** `CompoundTypeBuilder::build` returns `Result<Datatype, FormatError>`, refusing a compound of no fields and one whose fields pack to zero bytes, the way `ExplicitCompoundTypeBuilder::build` already did ([#268](https://github.com/hdf5-pure/hdf5-pure/issues/268)).
- **Breaking:** `FormatError::ShapeDataMismatch`'s `element_size` field is a `NonZeroUsize`, so the element counts its message reports are well defined by type rather than by convention ([#272](https://github.com/hdf5-pure/hdf5-pure/pull/272)).
- `Dataset::append` accepts a filtered append of any length, where it required a whole number of chunks; the dataset's own length must still be chunk-aligned ([#262](https://github.com/hdf5-pure/hdf5-pure/issues/262)).
- Writing a chunked dataset, appending to one, and writing a dense attribute heap no longer build a structure twice to measure it, so high chunk counts and large attribute sets cost less to write ([#265](https://github.com/hdf5-pure/hdf5-pure/issues/265), [#275](https://github.com/hdf5-pure/hdf5-pure/issues/275)).
- `Dataset::read_raw` and the typed whole-dataset reads allocate about half as much on a chunked dataset. A whole read now fills the chunk cache and stops rather than evicting its own chunks, so it retains the chunks it reached first where it used to retain the last ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- `Dataset::read_string_rows` and the other variable-length reads are roughly an order of magnitude faster on a large heap collection, and allocate about forty times less often; a collection of uniformly small objects moves more transient bytes in exchange, and one of mixed sizes moves no more than before ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- `FileBuilder::write` allocates about thirty-five times less on a deflated dataset, and `Dataset::read_raw` about ten times less reading one back: the zlib codec is built once per call rather than once per chunk. Output is byte-identical ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- Writing a chunked dataset allocates a quarter as often and about 25% fewer bytes: sizing a dataset's object header no longer builds the whole data region only to discard it, and the chunk splitter keeps its scratch across chunks ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).

### Removed

- **Breaking:** The `parallel` cargo feature and its `rayon` dependency are gone. The feature gated a chunked-read path no public entry point reached, so no read changes behavior; the `parallel_read` and `lane_partition` modules go with it ([#280](https://github.com/hdf5-pure/hdf5-pure/pull/280)).
- **Breaking:** `FileAccessOptions`, `DatasetAccessOptions`, `FileCreateOptions`, `FileBuilder::with_create_options`, and `File::access_options` are gone; use the `Properties` spellings they were deprecated for in 0.26.0 ([#280](https://github.com/hdf5-pure/hdf5-pure/pull/280)).
- **Breaking:** `File::open_rw_bounded` and `File::open_rw_bounded_with_options` are gone; pass `MemoryStrategy::Bounded` to `File::open_rw_with_options` for the same strict refusal ([#280](https://github.com/hdf5-pure/hdf5-pure/pull/280)).
- **Breaking:** `FormatError::CompressionError`, `FormatError::ChunkAssemblyError`, `FormatError::DuplicateDatasetName`, `Error::AlignmentError`, and `MatError::RaggedMatrix` are gone. The first was constructed at two sites that now report `FormatError::FilterError`, the variant every other filter already used; the rest were never constructed ([#280](https://github.com/hdf5-pure/hdf5-pure/pull/280)).

### Fixed

- An Extensible Array header naming a filtered element too narrow to hold the address and filter mask it must contain is refused; the size arithmetic previously underflowed, panicking under the overflow checks tests and fuzz targets build with ([#278](https://github.com/hdf5-pure/hdf5-pure/pull/278)).
- A truncated Extensible Array index block is refused when the file is read whole, where the reader returned the chunks it had and reported success; reading the same file through `File::open_streaming` already refused it ([#278](https://github.com/hdf5-pure/hdf5-pure/pull/278)).
- A deflated chunk whose zlib stream ends without reaching its checksum is refused rather than decoded. Such a chunk read as valid data whenever it happened to decode to the expected length, since the adler32 that would have caught it was never reached ([#228](https://github.com/hdf5-pure/hdf5-pure/issues/228)).
- A datatype declaring a zero-byte element size is refused with the new `FormatError::ZeroSizedDatatype` when its message is parsed; reading such a dataset previously panicked on a division by that size ([#268](https://github.com/hdf5-pure/hdf5-pure/issues/268)).
- Writing a dataset or committed datatype whose element size is zero is refused with the same error, on both the whole-file and `File::open_rw` paths; a chunked write of one previously panicked, and a contiguous one produced a file this crate refuses to read ([#268](https://github.com/hdf5-pure/hdf5-pure/issues/268)).
- A `File::open_rw` commit reuses freed space for a chunked dataset's chunk data and index, and for a dense attribute heap, where both were always appended at the end of the file; a replacement needs one free region large enough to hold it whole ([#261](https://github.com/hdf5-pure/hdf5-pure/issues/261)).
- A paged file (`FileSpaceStrategy::Page`) reuses its freed space too, drawing only from the page type being written so metadata and raw data cannot come to share a page; it previously appended for every allocation. Free space another writer recorded whose page type cannot be established is kept but never reused ([#261](https://github.com/hdf5-pure/hdf5-pure/issues/261)).
- A commit that fails before its superblock repoint returns the free regions it had drawn from, instead of leaking them for the rest of the session ([#261](https://github.com/hdf5-pure/hdf5-pure/issues/261)).

## [0.36.0] - 2026-08-13

Writing complex data to a `.mat` file gets substantially faster. `mat::complex::i16_array`, and one helper per component class, write a large complex array in bulk from a `#[serde(serialize_with = ...)]` field — roughly twenty-five times faster than the per-element path for the same bytes — and an ordinary complex write, `MatBuilder`'s writers included, is about five times faster than before ([#260](https://github.com/hdf5-pure/hdf5-pure/pull/260)). The bulk helpers accept anything implementing `mat::ComplexElement`, a new unsafe layout trait implemented for this crate's `Complex*` types and, under the new `num-complex` feature, for `num_complex::Complex<T>`. Reading a group's members now costs one walk rather than one per member: `Group::iter_datasets` and `Group::iter_groups` yield opened handles paired with their names, where opening each name from `datasets()` re-walks the group every time ([#259](https://github.com/hdf5-pure/hdf5-pure/pull/259)). Additive minor bump.

### Added

- `mat::complex::i16_array`, and one helper per component class, write a large complex array in bulk from a `#[serde(serialize_with = ...)]` field, roughly twenty-five times faster than the per-element path for the same bytes; an empty slice keeps its component class, where a plain `Vec` writes an empty `double` ([#260](https://github.com/hdf5-pure/hdf5-pure/pull/260)).
- `mat::ComplexElement`, the unsafe layout trait those helpers accept, is implemented for the `Complex*` types and — under the new `num-complex` feature — for `num_complex::Complex<T>` ([#260](https://github.com/hdf5-pure/hdf5-pure/pull/260)).
- `Group::iter_datasets` and `Group::iter_groups` yield a group's members as opened handles paired with their names, walking the group once where opening each name from `datasets()` re-walks it per member ([#259](https://github.com/hdf5-pure/hdf5-pure/pull/259)).

### Changed

- Writing a complex array is about five times faster, `MatBuilder`'s writers included ([#260](https://github.com/hdf5-pure/hdf5-pure/pull/260)).

## [0.35.0] - 2026-08-10

A MAT cell array takes its shape and its metadata from the same rules as every other value this crate writes. An empty cell array is `0x0`, MATLAB's own `{}`, where it was `0x1`, and a cell array follows `mat::Options::one_dimensional_mode` like every other 1-D value, so `RowVector` writes `1xN` where a cell used to be a column whatever the option asked for; both are reachable only under non-default options, and `isempty` held under either empty shape, so a reader that only tested emptiness is unaffected. Every object a MAT write interns under `#refs#` — cell elements, struct elements, the MCOS subsystem's helpers — now carries the `H5PATH` attribute MATLAB writes on all but one of its own, which this crate wrote on none ([#258](https://github.com/hdf5-pure/hdf5-pure/pull/258)). Files written by earlier versions still read.

### Changed

- **Breaking:** an empty cell array is written `0x0` rather than `0x1`, matching MATLAB's own `{}` and every other empty this crate writes. Reachable only under `EmptySequencePolicy::Cell` ([#258](https://github.com/hdf5-pure/hdf5-pure/pull/258)).
- **Breaking:** a cell array takes the orientation `mat::Options::one_dimensional_mode` asks for, as every other 1-D value already did, so `RowVector` writes `1xN` where it used to write `Nx1` ([#258](https://github.com/hdf5-pure/hdf5-pure/pull/258)).

### Fixed

- Every object a `.mat` write interns under `#refs#` — cell elements, struct elements, the MCOS subsystem's helpers — carries the `H5PATH` attribute MATLAB writes on all but one of its own; this crate wrote it on none ([#258](https://github.com/hdf5-pure/hdf5-pure/pull/258)).

## [0.34.0] - 2026-08-08

A `.mat` file written by this crate opens under MATLAB's `load`. MATLAB's MAT reader rejects a version-3 superblock, so `mat::Options` defaults to the HDF5 1.8 format. Set `mat::Options::libver` to `LibVer::V110` for the 1.10 format required by compression. Format selection is available across the API. `FileBuilder::with_libver_bounds`, `FileAccessProperties::with_libver_bounds`, and `RepackOptions::with_libver_bounds` configure output formats for builds, edit sessions, and repack operations. `FormatError::LibverTooOldForContent` reports content that a `LibVer` bound cannot express. When specified without bounds, `repack` preserves the source file's format. Two smaller breaking changes are included. `LibVer::WRITER_OUTPUT` is renamed to `LibVer::WRITER_DEFAULT`. An empty MAT value is written with `EmptyMarkerEncoding::DataAsDims`, matching MATLAB and `matio`, so `isempty` evaluates to true on read ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)). Committed (`H5Tcommit`) datatypes are supported for reading and writing. `FileBuilder::commit_datatype` writes named type objects. `DatasetBuilder::with_committed_datatype` and the `set_attr_committed` methods reference them. `Group::named_datatypes` lists committed types. Datasets and attributes referencing a committed datatype resolve directly to that type, matching the layout netCDF-4 and h5py write for user-defined types ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)). Attribute handling preserves on-disk representations. `repack` preserves each attribute's datatype and shape ([#241](https://github.com/hdf5-pure/hdf5-pure/issues/241)). Enumeration attributes decode for the caller, preserving h5py `np.bool_` attributes ([#248](https://github.com/hdf5-pure/hdf5-pure/pull/248)). `Group::attr_datatypes` and `Dataset::attr_datatypes` expose the on-disk `Datatype` ([#253](https://github.com/hdf5-pure/hdf5-pure/pull/253)). `File::open_streaming` fetches adjacent chunks in a single read, optimizing row-by-row chunked access ([#250](https://github.com/hdf5-pure/hdf5-pure/pull/250)). Files written by earlier versions read successfully.

### Added

- `FileBuilder::with_libver_bounds` configures the output on-disk format. An upper bound of `LibVer::V18` writes the HDF5 1.8 format, while bounds reaching 1.10 write the HDF5 1.10 format ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `FormatError::LibverTooOldForContent` reports content that a `LibVer` bound cannot express, including chunked, filtered, or resizable datasets and file-space settings ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `FileAccessProperties::with_libver_bounds` constrains an editing session to a format. `File::open_rw` rejects modifications that require a newer library version ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `RepackOptions::with_libver_bounds` explicitly sets the repack output format. Without this option, `repack` preserves the source file's format, upgrading only when required by content ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `LibVer::WRITER_OLDEST` names the oldest format the writer produces ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `mat::Options::libver` sets the newest HDF5 format a `.mat` file may use, defaulting to `LibVer::V18`. `mat::MatError::CompressionNeedsNewerFormat` reports incompatible settings ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `FileBuilder::commit_datatype` and `GroupBuilder::commit_datatype` write a committed (`H5Tcommit`) datatype, creating a named type object that multiple objects can share. `DatasetBuilder::with_committed_datatype` and the `set_attr_committed` methods reference named types. An uncommitted name or a type mismatch fails the operation ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)).
- `Group::named_datatypes`, `Group::named_datatype`, and `Group::named_datatype_references` read committed datatype objects. These objects do not appear in `datasets()` or `groups()` ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)).
- `Group::attr_datatypes` and `Dataset::attr_datatypes` return an attribute's on-disk `Datatype`. This includes the stored width and the `enum[FALSE, TRUE]` that designates an h5py `np.bool_` as boolean. Every attribute is reported, including attributes lacking an `AttrValue` ([#253](https://github.com/hdf5-pure/hdf5-pure/pull/253)).

### Changed

- **Breaking:** MAT files write in the HDF5 1.8 format by default to allow MATLAB `load` compatibility. MATLAB releases before R2021b used HDF5 1.8.12 and do not open version-3 superblocks. Set `mat::Options::libver` to `LibVer::V110` for compressed files ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- **Breaking:** `mat::Options::default` uses `EmptyMarkerEncoding::DataAsDims`, matching what MATLAB and `matio` write. Empty values read back as empty under `isempty` ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- **Breaking:** `LibVer::WRITER_OUTPUT` is renamed `LibVer::WRITER_DEFAULT`. Its value remains unchanged ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `FileBuilder::with_create_properties` resets properties omitted from its argument. A bound set prior to the call does not affect a file whose property list specifies no version ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `FileBuilder::write` creates the destination file after data serialization finishes. A rejected build leaves any existing file at that path untouched ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- An edit session writes a contiguous dataset's data-layout message matching the format of the opened file. A `.mat` file edited through `File::open_rw` remains readable by MATLAB ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `File::open_streaming` fetches adjacent dataset chunks in a single read. This optimizes read performance for files written row-by-row with small chunk sizes. A read fetches target chunks and caps buffer usage at 256 KiB ([#250](https://github.com/hdf5-pure/hdf5-pure/pull/250)).

### Fixed

- An object header holding compact attributes declares its attribute count. `H5Oget_info().num_attrs` matches attribute iteration, preserving `MATLAB_*` attributes during `h5repack` round trips ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- Files with userblocks containing object-header continuation blocks or dense link storage read successfully ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- An empty MAT value encodes `MATLAB_class` and `MATLAB_empty`. Both emitters output consistent dimension metadata, including for empty `Matrix` instances ([#247](https://github.com/hdf5-pure/hdf5-pure/pull/247)).
- `repack` preserves each attribute's datatype and shape. Enumeration, compound, bit-field, and opaque attributes are copied during repack operations. Reference attributes are rejected ([#241](https://github.com/hdf5-pure/hdf5-pure/issues/241)).
- An enumeration attribute decodes through its integer base type and returns to the caller, preserving `np.bool_` attributes from h5py files ([#248](https://github.com/hdf5-pure/hdf5-pure/pull/248)).
- A committed (`H5Tcommit`) datatype resolves to the named type. `Dataset::datatype`, `Dataset::read_*`, `attrs()`, and `attr_datatypes()` return the target named type ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)).
- `repack` recreates committed datatypes and maintains references from datasets and attributes to the shared named object. Dropping a referenced committed datatype is rejected ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)).
- `FormatError::UnsupportedSohmReference` rejects messages stored in the shared-message (SOHM) heap ([#254](https://github.com/hdf5-pure/hdf5-pure/issues/254)).

## [0.33.0] - 2026-08-02

A file whose superblock marks it as held by a writer is rejected. `File::open`, `open_streaming`, `open_rw`, `open_swmr_writer`, and `repack` report the new `Error::FileMarkedInUse`. This matches the check `H5Fopen` makes of the same byte. `File::open_swmr` successfully follows a flagged file. `File::from_bytes` ignores the status byte, allowing a caller holding the bytes to read a flagged file on a read-only mount where the `File::clear_swmr_flag` recovery command lacks write access. The check applies to version-3 superblocks, matching `libhdf5`. `open_swmr_writer` requires a version-3 superblock. A read-write open validates the superblock before building its backing. Rejecting a mirrored file requires a few bounded reads. A version-1 superblock's status flags and chunk B-tree K load from the exact offsets written by `libhdf5`. Files written by earlier versions read successfully.

### Added

- `Error::FileMarkedInUse` reports an open rejected by the superblock's status-flags byte. This status flag outlives the process that set it. It indicates an active writer or a writer that exited without closing the file ([#245](https://github.com/hdf5-pure/hdf5-pure/issues/245)).

### Changed

- **Breaking:** `File::open`, `File::open_streaming`, `File::open_rw`, `File::open_swmr_writer`, and `repack` reject a file whose superblock marks it as held by a writer, matching `H5Fopen`. `File::open_swmr` successfully follows such a file. `File::from_bytes` skips the check. `File::clear_swmr_flag` recovers a stale flag ([#245](https://github.com/hdf5-pure/hdf5-pure/issues/245)).
- **Breaking:** `File::open_swmr_writer` requires a version-3 superblock, aligning with `libhdf5` ([#245](https://github.com/hdf5-pure/hdf5-pure/issues/245)).
- A read-write open validates the superblock before allocating the file backing. `File::open_rw` checks the superblock through the handle and builds its backing only when the file passes validation. Rejecting a mirrored file requires only a few bounded reads ([#245](https://github.com/hdf5-pure/hdf5-pure/issues/245)).

### Fixed

- A version-1 superblock's status flags and chunk B-tree K map to the exact offsets written by `libhdf5`. `File::superblock()` accurately assigns a v1 file's `indexed_storage_internal_node_k` and `consistency_flags` ([#245](https://github.com/hdf5-pure/hdf5-pure/issues/245)).

## [0.32.0] - 2026-07-31

`Display` now covers the types that describe what a file holds — `AttrValue`, `Datatype` and its component enums, `MessageType`, `Layout`, `ChunkIndex` and `Filter` — so a message quoting one reads as HDF5 rather than as a Rust value ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)). A name the file records is escaped and truncated wherever it is written, and a member list elided past sixteen. `DType::Other` carries the `Datatype` itself, which is the only view a caller gets of a type nested in a compound field or an array base ([#244](https://github.com/hdf5-pure/hdf5-pure/pull/244)).

### Added

- `Display` for `AttrValue`, `Datatype`, `DatatypeByteOrder`, `StringPadding`, `CharacterSet`, `ReferenceType`, `MessageType`, `Layout`, `ChunkIndex` and `Filter`. `AttrValue` writes the value — `1.5`, `"metres"`, `[1, 2, 3]` — and elides an array past eight elements, reporting how many it dropped ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)).
- `AttrValue::type_name` gives the name of the type a value holds, such as `f64` or `ascii_string[]`. It names every variant, so a caller that matched on this `#[non_exhaustive]` enum and reached its `_` arm can still report what it received ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)).

### Changed

- **Breaking:** `DType::Other` carries the `Datatype` rather than a string describing it, so a type nested in a compound field or an array base can be matched on. It writes as `other(opaque[3] "rgb")` ([#244](https://github.com/hdf5-pure/hdf5-pure/pull/244)).
- **Breaking:** `DType::Array` writes its shape as `array<f32, 2x3>` rather than `array<f32, [2, 3]>` ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)).
- **Breaking:** a name a file records — a compound member's, an enum label's, a filter's — is escaped and truncated wherever it is written, and a member list is elided past sixteen ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)).
- **Breaking:** `Error::MissingMessage` names the message — `missing required message: data layout` — instead of its Rust variant, and the unrecognized-chunk-index error reports the raw index-type byte ([#242](https://github.com/hdf5-pure/hdf5-pure/pull/242)).

## [0.31.0] - 2026-07-30

An attribute now reads back as the `AttrValue` variant it was written from: the dataspace kind decides scalar against array, so a one-element array stays an array, and the charset selects the `Ascii` variants, so `MATLAB_class` reads as `AsciiString` and `MATLAB_fields` as `VarLenAsciiArray` ([#239](https://github.com/hdf5-pure/hdf5-pure/pull/239)). That fidelity means several variants can carry one logical value, so read through the new accessors — `AttrValue::as_str`, `as_strings`, `as_i64`, `as_u64`, `as_f64`, `to_i64s`, `to_u64s`, `to_f64s` — each of which spans every variant that can hold the shape it names and applies its range rule per element ([#238](https://github.com/hdf5-pure/hdf5-pure/pull/238)). Two data-correctness fixes come with it: an unsigned array reads as the new `AttrValue::U64Array` rather than an `I64Array` of reinterpreted bits, so a value above `i64::MAX` no longer reads back negative, and `repack` stops re-encoding the attributes it copies — a fixed-width ASCII string used to come out UTF-8 and a variable-length array fixed-width, which is the encoding MATLAB and matio require. Separately, an attribute holding an empty string is written with a one-byte-wide string datatype instead of a zero-size one, which libhdf5 rejects while iterating an object's attributes: a single empty-string attribute made every attribute on that object unreadable to the C library ([#240](https://github.com/hdf5-pure/hdf5-pure/pull/240)). Widths, true variable-length strings, dataspace rank and fixed-string padding are still not recovered on read, and are tracked in [#241](https://github.com/hdf5-pure/hdf5-pure/issues/241). Files written by earlier versions still read.

### Added

- `AttrValue::as_str`, `as_strings`, `as_i64`, `as_u64`, `as_f64`, `to_i64s`, `to_u64s` and `to_f64s` read an attribute value without matching on its variant. Each spans every variant that can carry the shape asked for — both string charsets and all four integer widths, scalar or one-element array — and applies its range rule per element, so a value that does not fit reports `None` rather than a wrapped number. The prefix states the cost: `as_*` borrows or copies, `to_*` allocates ([#238](https://github.com/hdf5-pure/hdf5-pure/pull/238)).
- `AttrValue::U64Array` writes an unsigned 64-bit array attribute, which `I64Array` could not represent above `i64::MAX` ([#238](https://github.com/hdf5-pure/hdf5-pure/pull/238)).

### Changed

- **Breaking:** an attribute reads back as the `AttrValue` variant it was written from: the dataspace kind decides scalar against array, so a one-element array stays an array, and the charset selects the `Ascii` variants. `MATLAB_class` reads as `AsciiString` rather than `String` and `MATLAB_fields` as `VarLenAsciiArray` rather than `StringArray`. Read values through `AttrValue::as_str`/`as_strings`/`as_i64`/`to_i64s`, which span every shape. Widths are still widened, and a true variable-length string reads as the fixed-width variant of its charset ([#239](https://github.com/hdf5-pure/hdf5-pure/pull/239)).
- **Breaking:** an unsigned integer array reads as `AttrValue::U64Array` instead of an `I64Array` holding reinterpreted bits, so a value above `i64::MAX` no longer reads back negative ([#239](https://github.com/hdf5-pure/hdf5-pure/pull/239)).

### Fixed

- An attribute holding an empty string is written with a one-byte-wide string datatype rather than a zero-size one, which libhdf5 rejects while iterating an object's attributes — a single empty-string attribute made every attribute on that object unreadable to the C library ([#240](https://github.com/hdf5-pure/hdf5-pure/pull/240)).
- `repack` no longer re-encodes an attribute it copies: a variable-length ASCII array stays variable-length, and a fixed-width ASCII string keeps its charset, where both previously came out as UTF-8 fixed-width ([#239](https://github.com/hdf5-pure/hdf5-pure/pull/239)).
- A MAT file honors `MATLAB_class` and `MATLAB_empty` whichever integer width, charset, or one-element shape its writer chose, rather than reporting an unexpected attribute type or reading the flag as absent ([#238](https://github.com/hdf5-pure/hdf5-pure/pull/238), [#239](https://github.com/hdf5-pure/hdf5-pure/pull/239)).

## [0.30.0] - 2026-07-30

`DatasetBuilder::with_lzf` writes h5py's LZF filter (id 32000), a fast lossless compressor h5py reads without any plugin installed. LZF datasets - including h5py-written ones - can be read, edited in place, and repacked ([#231](https://github.com/hdf5-pure/hdf5-pure/pull/231)). The MAT serde writer honors `Options::null_policy`. `None`, `()`, a unit struct, and `Value::Null` write MATLAB `struct([])`. MATLAB code can reference it unconditionally. A Rust reader relying on `#[serde(default)]` for a non-`Option` field finds the field present. `NullPolicy::Omit` omits the field entirely. Two new options are added. `Options::unit_variant_encoding` writes a fieldless enum variant as its name or as its declaration index. `Options::empty_sequence_policy` selects `[]` or `{}` for a sequence that evaluates to empty ([#232](https://github.com/hdf5-pure/hdf5-pure/pull/232)). The writer collects a flat numeric or complex sequence packed, one element wide. Serializing a `Vec<f64>` or `Vec<ComplexI16>` allocates approximately 1x its own size in memory. The empty-value paths for both emitters produce identical byte output. Requesting a filter that another would displace is rejected. Failing streams return `FilterError`. Decoding a chunk limits memory reservation to the stream's theoretical maximum expansion bounds ([#233](https://github.com/hdf5-pure/hdf5-pure/issues/233)). Files written by earlier versions read successfully.

### Added

- `DatasetBuilder::with_lzf` writes h5py's LZF filter (id 32000), a fast lossless compressor h5py reads without any plugin. LZF datasets - including h5py-written ones - can be read, edited in place, and repacked. Combining LZF with deflate is rejected ([#231](https://github.com/hdf5-pure/hdf5-pure/pull/231)).
- `Options::unit_variant_encoding` selects whether a fieldless enum variant is written as its name (`UnitVariantEncoding::Name`, the default) or as its declaration index in a `uint32` (`UnitVariantEncoding::Index`). Serde provides both to the serializer, making either reachable. `Index` outputs a numeric value for a reader configured to decode an integer. An index cannot be interpreted without the schema that fixes the ordering. `Name` serves as the safe default. The index originates from serde, counted from zero. An explicit discriminant (`enum E { A = 5 }`) does not dictate the serialized value.
- `Options::empty_sequence_policy` selects the MATLAB class of an empty sequence. `EmptySequencePolicy::DoubleArray` (the default) writes `[]`. `Cell` writes `{}`. An empty `serialize_seq` carries no element type. `Cell` applies correctly when the sequence would have held structs.
- `NullPolicy::Omit` omits the field entirely.

### Changed

- **Breaking:** Requesting a filter that another would displace is rejected. Calling `with_zfp` alongside `with_shuffle`, `with_deflate`, or `with_lzf`, or calling `with_scale_offset` alongside `with_shuffle`, fails with a filter error naming both conflicting filters ([#233](https://github.com/hdf5-pure/hdf5-pure/issues/233)).
- **Breaking:** `FormatError::DecompressionError` is removed. A deflate stream that fails to decode reports `FormatError::FilterError`. Shuffle, scale-offset, and LZF share this error variant, allowing a single match arm for all decode failures ([#233](https://github.com/hdf5-pure/hdf5-pure/issues/233)).
- The serde writer collects a flat numeric or complex sequence packed, one element wide. Serializing a `Vec<f64>` or `Vec<ComplexI16>` allocates approximately 1x its own size in memory. A sequence whose elements do not all agree falls back to the per-element form at the point of divergence. Cell arrays and matrices built from equal-length rows serialize reliably. This optimization produces the identical byte output.
- The serde writer assigns an empty cell array the MATLAB shape `[0, 1]`. This applies the `[n, 1]` rule consistently for both empty and non-empty arrays, matching the conversion of an empty BEVE array. The `isempty` condition evaluates to true. The result of `size(x, 2)` remains stable.
- **Breaking:** The serde writer honors `Options::null_policy`. `None`, `()`, a unit struct, and `serde_json::Value::Null` write MATLAB `struct([])` by default. The `isfield` function reports true. MATLAB code can reference the field unconditionally with `isempty(fieldnames(x))`. Set `NullPolicy::Omit` to drop the field entirely.

    For the reader, a populated field does not require `#[serde(default)]`. A reader configured with `#[serde(default)]` for a non-`Option` field fails on these files. The field contains a struct value, preventing the default from triggering. `struct([])` deserializes into `Option<T>`, `Vec<T>`, `serde_json::Value`, and `()`. It yields a type error for a bare scalar, `String`, struct, or map. Define such a field as `Option<T>`, or serialize using `NullPolicy::Omit`.

### Fixed

- Decoding a chunk bounds its memory reservation to the stream's theoretical maximum expansion. Deflate and LZF reserve at most what their own stream can expand to. Scale-offset rejects a chunk claiming more bytes than the chunk physically holds ([#233](https://github.com/hdf5-pure/hdf5-pure/issues/233)).
- An empty `Matrix<T>` serializes properly without triggering `EmptySequencePolicy::Cell` internally. The policy application is isolated from the `Matrix` wrapper type's internal `data` field lowering. This prevents an empty numeric or complex matrix from erroneously converting to a cell array and failing type recovery. A caller's explicitly defined empty sequence continues to honor the policy.
- An `Options` struct persisted by an earlier version deserializes correctly. The two new fields define a serde default directly on the struct. This design ensures missing fields map safely to their defaults during load.
- `NullPolicy::Error` rejects a null at the file root. The root serializer routes through the standard lowering pipeline and reports the designated error. The root namespace lacks a slot name. A null there represents an empty variable _namespace_. The `Omit` and `DoubleArray` policies write a valid file with no variables, producing identical bytes to an empty root map or a fieldless struct. Such a file reads back as a struct, not as `None`, because the deserializer treats the root as a struct.
- A fieldless enum variant reads back from either encoding. The deserializer resolves a name or an index. It processes indices from any numeric class, supporting an index typed natively in MATLAB (a `double`).
- An empty marker produces a consistent element type across serde emitters. Both `to_bytes` and `to_bytes_with_options` write a `uint64` zero-element dataset for `struct([])`, matching the empty marker convention of `libhdf5`. The encoding logic evaluates in a single shared path. An empty cell array written through `MatBuilder` under `EmptyMarkerEncoding::ZeroElement` outputs `uint64`. The class attributes identifying the array remain standard, and `libhdf5` reads the result successfully.

## [0.29.0] - 2026-07-28

Dense attributes take on the reference library's geometry: both indexes are multi-level B-trees of 512-byte nodes, and the heap is a doubling table of direct blocks reached through indirect blocks, so a large attribute set grows by adding blocks rather than rounding one up to a power of two. The two attribute-count ceilings go with it, along with the errors that reported them, and the remaining heap-size error now bounds the heap's address space rather than one direct block — the release's only breaking changes ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)). MAT v7.3 files no longer have to be held in memory to be written: `MatBuilder::finish_to` assembles onto any `io::Write`, `MatBuilder::write_blocks` stages a numeric array whose bytes a `DataProducer` supplies one block at a time, `mat::to_file` streams rather than buffering, and `FileBuilder::with_userblock_content` keeps a wrapper format's header reachable on those paths ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)). Chunked datasets are written back to back instead of padded to the host's cache line, which aligned nothing measurable and made the same dataset larger on `aarch64` than on `x86_64` ([#227](https://github.com/hdf5-pure/hdf5-pure/issues/227)). One soundness fix: a MATLAB matrix shape whose `rows * cols` wraps `usize` is refused at every entry point, where the wrapped product could previously match a short data vector and the writer's transpose then wrote past its allocation ([#230](https://github.com/hdf5-pure/hdf5-pure/pull/230)). Two dense attributes whose names hash alike are also now indexed in the order the reference library searches, which every earlier version got wrong ([#225](https://github.com/hdf5-pure/hdf5-pure/issues/225)). Files written by earlier versions still read.

### Added

- An object carries any number of dense (fractal-heap) attributes: both the name index and the huge-object index use multi-level B-trees of fixed 512-byte nodes, matching what libhdf5 emits ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- Dense attributes are held in a doubling table of direct blocks reached through indirect blocks, the same heap geometry libhdf5 uses, so a large attribute set no longer rounds its storage up to a power of two ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- `MatBuilder::finish_to` assembles a `.mat` onto any `io::Write` (`MatBuilder::write` onto a path), as do `mat::to_writer` / `mat::to_writer_with_options` for the serde entry points. Byte-for-byte what the buffered calls produce, on a sink that need not be seekable ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)).
- `MatBuilder::write_blocks` stages a numeric array whose bytes a `DataProducer` supplies one `Block` at a time during the write, so a dataset larger than memory can be written. Uncompressed only, since the layout needs the region's exact size before it writes anything ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)).
- `FileBuilder::with_userblock_content` makes the userblock part of the file the writer emits, so a wrapper format's header survives the streaming output paths that leave nothing to patch afterwards ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)).

### Changed

- `FileBuilder::with_userblock` now refuses a size the format does not define — it must be zero or a power of two of at least 512 — with the new `FormatError::InvalidUserblockSize`, instead of writing a file whose superblock nothing can find ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)).
- **Breaking:** `FormatError::TooManyDenseAttributes` and `FormatError::TooManyHugeDenseAttributes` are removed along with the 61,680- and 43,690-attribute limits that produced them ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- **Breaking:** `FormatError::DenseAttributeHeapTooLarge` now carries only `limit`, and bounds the heap's 40-bit address space rather than a single 2 GiB direct block ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- Every dense attribute set has different bytes: its name index is a tree of 512-byte nodes, and its attributes sit in a doubling table whose blocks start at 1 KiB and grow by adding blocks rather than by rounding one up to a power of two. Files written by earlier versions still read ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- `mat::to_file` and `mat::to_file_with_options` stream to disk rather than building the whole file in memory first. Same bytes ([#226](https://github.com/hdf5-pure/hdf5-pure/pull/226)).
- Chunks are written back to back instead of padded to the host's cache line, so a chunked dataset no longer occupies more space on `aarch64` than on `x86_64`, and chunk placement no longer varies by target. Files written by earlier versions still read ([#227](https://github.com/hdf5-pure/hdf5-pure/issues/227)).

### Fixed

- A MATLAB matrix shape whose `rows * cols` wraps `usize` is refused everywhere it can enter: `Matrix::from_row_major` and `Matrix::zeros` panic, while the serde and file-reading paths return an error. Previously the wrapped product could match a short data vector, and the writer's transpose then wrote past its allocation ([#230](https://github.com/hdf5-pure/hdf5-pure/pull/230)).
- Two dense attributes whose names hash alike are indexed in name order, so libhdf5 can open both by name. Earlier ordering made one inaccessible by name, although iteration still reported both. A file written by 0.28.0 or earlier is corrected by `repack` ([#225](https://github.com/hdf5-pure/hdf5-pure/issues/225)).

## [0.28.0] - 2026-07-28

`File::open_rw` picks its own backing. A latest-format file with no userblock is edited in bounded memory rather than through a whole-file mirror, and the mirror is now the fallback for the files the bounded engine cannot edit rather than the default for everything. Nothing about a file's space strategy decides which open a caller reaches for any more, so `File::open_rw_bounded` is deprecated: it survives only as the strict default, now expressible as `MemoryStrategy::Bounded` on `FileAccessProperties`, and `File::edit_backing` reports which backend an open actually resolved to. Two guarantees that used to be silently ignored are refused before any work happens: the SWMR writer will not accept a `Bounded` it cannot honor, and `File::create_with_options` checks a creation/access pair up front rather than leaving a file on disk and returning the reopen's error.

### Added

- `FileAccessProperties::with_memory_strategy` and `MemoryStrategy` say how much memory a read-write open may spend holding the file: `Bounded` refuses a file the bounded engine cannot edit rather than mirroring it, `Auto` falls back to the mirror, and `Mirrored` always mirrors. `File::edit_backing` reports which backend an open resolved to, as an `EditBacking` ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).

### Changed

- `File::open_rw` now edits a latest-format file with no userblock in **bounded memory** instead of building a whole-file mirror, and falls back to the mirror only for a file the bounded engine cannot edit. Nothing about a file's space strategy decides which open a caller reaches for any more. A large `Dataset::append` is applied in whole-chunk batches on the bounded backing, so a crash mid-call leaves a valid shorter dataset; pass `MemoryStrategy::Mirrored` for the previous unconditional mirror ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `File::open_rw` refuses a paged file without persisted free space at open rather than at commit, since neither backing can edit one. This includes a paged file with a userblock, whose free-space managers go unseeded for the same reason ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `File::open_rw` now applies `FileAccessProperties::with_metadata_cache`, which the whole-file mirror ignored, and its reads are served from the file rather than from a snapshot taken at open — visible only to a session sharing a file with a lock-free writer ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `File::open_swmr_writer_with_options` refuses an explicit `MemoryStrategy::Bounded` instead of silently mirroring; this writer always mirrors, and `Auto` or unset is satisfied by that ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `File::create_with_options` refuses a creation/access pair it could not then reopen — a paged file with `persist = false`, or a userblock under `MemoryStrategy::Bounded` — before writing anything, instead of leaving a file on disk and returning an error ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- A userblock that is not a whole number of file-space pages now reports `FormatError::UserblockNotPageAligned` naming both sizes, rather than an `InvalidFileSpacePageSize` that called a valid page size invalid ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).

### Deprecated

- `File::open_rw_bounded` and `open_rw_bounded_with_options`: `File::open_rw` now picks the bounded engine on its own, so these survive only as the strict `MemoryStrategy::Bounded` default. Pass that strategy to `File::open_rw_with_options` to keep the refusal ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).

## [0.27.0] - 2026-07-27

The two read-write engines converge. `File::open_rw` now commits staged edits to a genuine paged file, and `File::open_rw_bounded` offers the full staged edit surface — `Dataset::write`, attribute edits, `create_*`/`delete`, `copy`, `space_accounting` — while holding only what a commit is building rather than a whole-file mirror. Neither the file's internal space strategy nor the kind of edit being made decides which open a caller reaches for, and `Dataset::append` grows a free-space-persisting file from either one. `Error::BoundedStagedUnsupported` is gone along with the refusals that returned it, the single breaking change here. Separately, MAT v7.3 complex arrays gain integer components across the serde, `Matrix<T>`, and `MatBuilder` surfaces, so a capture that samples as 16-bit integer pairs stores four bytes per sample instead of eight; three defects on the complex path are fixed with it, one of which changes the stored shape of a 1-D complex array written through `to_bytes_with_options`.

### Added

- `File::open_rw` commits staged edits to a genuine paged file (`H5F_FSPACE_STRATEGY_PAGE`), through a commit that keeps each page homogeneous and rewrites the per-page-type free-space managers, so the full edit surface is no longer limited to `File::open_rw_bounded`'s appends. A paged file is still refused unless it persists its free space and has no userblock ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `File::open_rw_bounded` offers the full staged edit surface — `Dataset::write`, attribute edits, `create_*`/`delete`, `copy`, `commit`, `space_accounting` — at bounded memory: a commit holds only what it is building rather than a whole-file mirror. It still requires a latest-format file with 8-byte offsets and no userblock ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- `Dataset::append` grows a file that persists its free space, including a paged one, from `File::open_rw` as well as `File::open_rw_bounded`; the on-disk free-space managers are re-homed when the file is closed ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- A `Dataset` reached by object reference can append on either read-write open, not only `File::open_rw_bounded`. It is refused once the session stages or commits an edit, because a commit can move the object header the handle names ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- MAT v7.3 complex arrays with integer components: `mat::ComplexI8`/`I16`/`I32`/`I64` and the `ComplexU*` counterparts join `Complex64`/`Complex32` across the serde, `Matrix<T>`, and `MatBuilder::write_complex_*` surfaces, so a capture that samples as 16-bit integer pairs stores four bytes per sample instead of eight. Components are never converted between widths: an `int16` complex dataset deserializes into `ComplexI16` and nothing else, in either direction.

### Changed

- Dropping a read-write `File` without `close` now re-homes the on-disk free-space managers of a persisting file and flushes, matching what `close` does; previously only `File::open_rw_bounded` handles did this. Staged edits are still discarded on drop ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- **Breaking:** `Error::BoundedStagedUnsupported` is removed, along with the refusals that returned it ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).
- A MAT complex vector written through `to_bytes_with_options` now takes the configured `OneDimensionalMode` like every other 1-D array; it was always a MATLAB row vector before, so existing callers of that path get columns under the default and their stored shape changes.
- A MAT complex dataset whose `MATLAB_class` disagrees with its `{real, imag}` compound is refused instead of decoded, including a `{imag, real}` compound that used to read back swapped.

### Fixed

- A one-element MAT complex array deserializes into a `Vec<Complex*>`, matching the allowance the real numeric path already makes for a one-element numeric array.
- An empty MAT complex array of an integer class reads back as an empty complex array of that class rather than as an untyped empty vector.

## [0.26.0] - 2026-07-27

Attributes have no size ceiling. One too large for an object-header message selects fractal-heap storage on its own. One too large even for a managed heap object becomes a _huge_ object. `FormatError::DenseAttributeTooLarge` is removed, allowing shapes that `libhdf5` writes ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)). This release fixes three defects on that path involving variable-length attributes in a fractal heap, dense attributes in a file with a userblock, and quadratic read times for large attribute sets ([#214](https://github.com/hdf5-pure/hdf5-pure/pull/214), [#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)). The property-list types are renamed to reflect the HDF5 configuration objects they represent - `FileAccessProperties`, `FileCreateProperties`, and `DatasetAccessProperties`. Checking each one's settings against the official group pages caught two properties documented under the wrong class ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)). The release includes breaking changes where every break is a one-line call-site edit. Deprecated aliases keep 0.25.0 code compiling for this cycle.

### Added

- An attribute of any size is written successfully. One too large for an object-header message selects fractal-heap storage on its own. One too large for a managed heap object becomes a _huge_ object. A name, datatype, or dataspace longer than the 2-byte field describing it is rejected with the new `FormatError::AttributeFieldTooLong` ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- `FormatError::TooManyHugeDenseAttributes` defines the bound on how many huge attributes a single object may carry ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- `FormatError::UnexpectedHugeObjectBTree` rejects a fractal heap whose huge-objects B-tree is not the record layout this reader decodes ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).

### Changed

- **Breaking:** `FileAccessOptions`, `FileCreateOptions`, and `DatasetAccessOptions` are renamed `FileAccessProperties`, `FileCreateProperties`, and `DatasetAccessProperties`. A type standing in for a whole HDF5 property list says so in its name. `FileBuilder::with_create_properties` and `File::access_properties` follow suit. Deprecated aliases under the old names keep 0.25.0 code compiling for this cycle. `H5Pset_libver_bounds` is documented as the file-access property it is ([#198](https://github.com/hdf5-pure/hdf5-pure/issues/198)).

### Fixed

- Reading an object with many huge dense attributes parses the heap's huge-object index once per walk. The read time scales linearly with their number (1,600 such attributes load in ~75 ms) ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).
- A variable-length attribute stored in a fractal heap retains its values across writes and reads ([#214](https://github.com/hdf5-pure/hdf5-pure/pull/214)).
- Dense (fractal-heap) attributes are readable in a file with a userblock through `File::open`, `File::open_streaming`, `repack`, and `copy`. The heap address computes as relative to the base address. This successfully reads files generated by `libhdf5` ([#214](https://github.com/hdf5-pure/hdf5-pure/pull/214)).

### Removed

- **Breaking:** `FormatError::DenseAttributeTooLarge` is removed. The library supports all valid attribute sizes ([#195](https://github.com/hdf5-pure/hdf5-pure/issues/195)).

## [0.25.0] - 2026-07-26

An API-consolidation release. File properties are now reusable values. One `FileAccessOptions` (the `fapl` analogue) carries cache budgets and the locking policy to every open. The new `FileCreateOptions` (the `fcpl` analogue) lets a file layout be defined once and applied to any write, including through `File::create_with_options`. The read-write mirror backend now honors access options. The bounded backend honors the locking policy. Public types the HDF5 format will keep growing are now `#[non_exhaustive]`. A future datatype class, reference kind, or MATLAB class is an additive change. A test guards each seal against silent removal. Enumerations can be built over any integer base type. This release fixes `repack` corruption on datasets with variable-length or reference members. It also fixes a hang when reading a file from inside a builder closure. The release includes a number of breaking changes listed below. Most are one-line call-site edits.

### Added

- `FileCreateOptions` collects the file-creation properties (userblock, file-space strategy and page size, library-version bounds) into one reusable value - the `fcpl` analogue. This is applied with `FileBuilder::with_create_options` or the new `File::create_with_options`. This maps to `H5Fcreate(name, flags, fcpl, fapl)` and provides the first way to reach creation properties from the owned-handle path ([#205](https://github.com/hdf5-pure/hdf5-pure/issues/205)).
- `FileAccessOptions::with_locking` carries the file-locking policy. `File::open_rw_with_options` and `open_swmr_writer_with_options` accept the options, so one `fapl` value serves every open. The mirror backend honors the configured chunk cache. `open_rw_bounded*` honors the locking policy ([#204](https://github.com/hdf5-pure/hdf5-pure/issues/204)).
- `EnumTypeBuilder::with_base` builds an enumeration over any integer base type. The `raw_value` for a member is given as its raw little-endian bytes and `i64_value` is used for wider integers ([#208](https://github.com/hdf5-pure/hdf5-pure/issues/208)).
- Chunked, filtered, and resizable variable-length datasets now write. `DatasetBuilder::with_vlen_strings` accepts `with_chunks`, `with_deflate`, and `with_maxshape`. The `repack` utility reproduces such a dataset with its chunk geometry, filters, and unlimited dimension intact. Adding one to an existing file through the in-place edit engine is rejected ([#109](https://github.com/hdf5-pure/hdf5-pure/issues/109)).
- `Dataset::write_staged` overwrites a dataset through its full `DatasetBuilder`. This is the builder-level counterpart of `Dataset::write` for element kinds that are not `H5Element` ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- `Group::create_group_with` stages a new group configured through a `StagedGroup` closure. A group's attributes and children land with its creation. `set_attr` cannot reach it, since it requires a group that already resolves ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).

### Fixed

- Reading the same `File` from inside a builder closure (`Group::create_dataset`, `create_group_with`, `Dataset::write_staged`, `append_staged`) completes successfully. The closures configure a builder off the session lock, allowing a staged dataset to depend on data already in the file. It sees the file as it was before the call, since staged edits resolve only on `commit` ([#200](https://github.com/hdf5-pure/hdf5-pure/issues/200)).
- `repack` safely copies a dataset whose datatype _contains_ a variable-length member, an object-reference member, or both - such as a compound with a variable-length string field. The process rewrites embedded addresses like top-level ones. `libhdf5` reads the destination file successfully ([#201](https://github.com/hdf5-pure/hdf5-pure/issues/201)).

### Changed

- **Breaking:** `EnumTypeBuilder::build` returns `Result<Datatype, FormatError>`. It rejects a non-integer base type, a member value too wide for the base, and raw bytes whose length disagrees with it ([#208](https://github.com/hdf5-pure/hdf5-pure/issues/208)).
- **Breaking:** `EnumMember` is now `#[non_exhaustive]`. Build enumerations through the builder ([#208](https://github.com/hdf5-pure/hdf5-pure/issues/208)).
- **Breaking:** Three rejections on the owned write path report specific errors. An unaligned SWMR append returns `SwmrAppendUnsupported`. An ineligible immediate append returns `AppendInPlaceUnsupported`. A missing edit target returns `PathNotFound` when the handle is resolved ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- **Breaking:** `AttrValue`, `DType`, `Datatype`, `ReferenceType`, `LibVer`, `Object`, `CompoundMember`, `FileSpaceInfo`, `VerifyResult`, `mat::MatClass`, and the four `mat::opaque` decode structs are now `#[non_exhaustive]`. A new datatype, reference kind, library-version bound, or MATLAB class is an additive change. Add a `_` arm when matching a read-back value. Constructing the existing variants is unaffected, including `Datatype` literals for types this crate has no constructor for ([#206](https://github.com/hdf5-pure/hdf5-pure/pull/206)).
- **Breaking:** `RepackOptions` is built only through `new` and `drop_path`, matching `FileAccessOptions`. The `drop` field is private and readable with `RepackOptions::drop_paths` ([#206](https://github.com/hdf5-pure/hdf5-pure/pull/206)).

### Removed

- **Breaking:** `File::open_rw_with_locking` is removed. Pass the policy on the open via `File::open_rw_with_options(path, FileAccessOptions::new().with_locking(..))` ([#204](https://github.com/hdf5-pure/hdf5-pure/issues/204)).
- **Breaking:** `Datatype::parse` and `Datatype::serialize` are now crate-internal. Read a dataset's type with `Dataset::datatype` and pass a `Datatype` to `DatasetBuilder::with_dtype`, which encodes it. `Datatype::type_size` stays public ([#206](https://github.com/hdf5-pure/hdf5-pure/pull/206)).
- **Breaking:** `FormatError::ChunkedVlenStringUnsupported` is removed. The library supports these datasets ([#109](https://github.com/hdf5-pure/hdf5-pure/issues/109)).
- **Breaking:** `AppendWriter`, `SwmrWriter`, and `EditSession` are removed. Use `File::open_rw` (or `File::open_swmr_writer`) with owned `Dataset` and `Group` handles. `File::open_rw_with_options` combined with `FileAccessOptions::with_locking` replaces `AppendWriter::open_with_locking`. `File::clear_swmr_flag` replaces `SwmrWriter::clear_swmr_flag`. The former `EditSession` methods map to `Dataset::append`/`append_staged`/`write`/`write_staged`/`set_attr`/`remove_attr`, `Group::create_group`/`create_dataset`/`delete`/`set_attr`, and `File::copy`/`copy_from`/`space_accounting`. An object staged in an uncommitted batch is reachable only through `create_group_with` ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).

## [0.24.0] - 2026-07-24

Variable-length writes lose their 65,535-element cap: `DatasetBuilder::with_vlen_strings` and `repack` now split across as many global heap collections as they need, and resolving an element is no longer quadratic ([#189](https://github.com/hdf5-pure/hdf5-pure/issues/189)). Attributes too large for compact or dense storage are now refused by name instead of silently dropped or written unreadable ([#190](https://github.com/hdf5-pure/hdf5-pure/issues/190), [#191](https://github.com/hdf5-pure/hdf5-pure/issues/191)). Reads gain bounds: a chunked dataset declaring an impossible per-chunk size is refused rather than allocated, with the new `Dataset::element_size` to size a read up front ([#185](https://github.com/hdf5-pure/hdf5-pure/issues/185)), and row windows of inner-chunked and variable-length string datasets stream instead of falling back to a whole read ([#183](https://github.com/hdf5-pure/hdf5-pure/pull/183), [#186](https://github.com/hdf5-pure/hdf5-pure/pull/186)). Additive minor bump.

### Added

- `OBJECT_HEADER_MESSAGE_MAX` is the largest message a version 2 object header can describe (65,535 bytes), the bound behind the new oversized-message refusals ([#190](https://github.com/hdf5-pure/hdf5-pure/issues/190)).
- `Dataset::element_size` returns the on-disk byte width of one element (HDF5's `H5Tget_size`), so a caller reading an untrusted file can multiply it by the element count from `shape` to bound a read's allocation before requesting it, rather than trusting the file's declared extent ([#185](https://github.com/hdf5-pure/hdf5-pure/issues/185)).

### Fixed

- Reading a chunked dataset whose datatype or chunk extent declares an impossible per-chunk logical size (over the 4 GiB format limit, e.g. a fixed-length string element of billions of bytes) is now refused with an `InvalidChunkGeometry` error instead of eagerly allocating the whole declared extent, so a crafted file can no longer drive a multi-gigabyte out-of-memory allocation from a few kilobytes ([#185](https://github.com/hdf5-pure/hdf5-pure/issues/185)).
- Variable-length datasets and attributes with more than 65,535 elements now write correctly, split across as many global heap collections as they need, so `DatasetBuilder::with_vlen_strings` and `repack` are no longer capped there ([#189](https://github.com/hdf5-pure/hdf5-pure/issues/189)).
- Resolving a variable-length element now binary-searches its heap collection's directory instead of scanning it, so reading a large variable-length string dataset is no longer quadratic in its element count ([#189](https://github.com/hdf5-pure/hdf5-pure/issues/189)).
- `Dataset::read_raw_rows` and the typed `read_*_rows` now stream a row window of an inner-chunked dataset by decoding only the chunks the window overlaps, instead of falling back to a whole read, so peak memory scales with the window plus one chunk rather than the dataset ([#183](https://github.com/hdf5-pure/hdf5-pure/pull/183)).
- `Dataset::read_string_rows` on variable-length strings now resolves only the window's heap references instead of reading and resolving the whole dataset before slicing, so the row-window memory bound holds for every windowed read: peak allocation is the window's references, its text, and the metadata of the heap collections it touches ([#186](https://github.com/hdf5-pure/hdf5-pure/pull/186)).
- `FileBuilder::write`/`finish` and `repack` now refuse a compact attribute whose object-header message exceeds `OBJECT_HEADER_MESSAGE_MAX` (the new `FormatError::AttributeMessageTooLarge`, naming the attribute) instead of truncating its size field, which silently dropped the attribute or left the file unreadable ([#190](https://github.com/hdf5-pure/hdf5-pure/issues/190)).
- An attribute too large for dense (fractal-heap) storage is now refused with the new `FormatError::DenseAttributeTooLarge` naming it, instead of being written into a heap that read back empty and aborted an assertion-enabled reference C library; more than 61,680 attributes on one object is likewise refused with `FormatError::TooManyDenseAttributes` ([#191](https://github.com/hdf5-pure/hdf5-pure/issues/191)).
- Dense attribute sets whose total passes 64 KiB are no longer refused by `EditSession` copies: the bound now tracks each attribute's size, which is what the emitter is actually limited by, so multi-megabyte sets of individually small attributes are written and copied normally. The dense-copy refusal now reports `FormatError` rather than `Error::EditUnsupported`, so it can name the attribute ([#191](https://github.com/hdf5-pure/hdf5-pure/issues/191)).
- A dense attribute heap larger than 64 KiB now records a maximum direct block size covering the block it actually contains, instead of a fixed 65,536 that its own block exceeded. Such files already read correctly in both libraries, so this changes their bytes without changing their meaning; heaps at or below 64 KiB are byte-for-byte unchanged ([#191](https://github.com/hdf5-pure/hdf5-pure/issues/191)).

## [0.23.2] - 2026-07-23

Two fixes to the windowed row-read API introduced in 0.23.0: a full-range `Dataset::read_raw_rows` / `read_*_rows` window now delegates to the whole read instead of paying a full-size copy on top of it on layouts whose windowed reads fall back to one (inner-chunked storage, variable-length strings), and `Dataset::read_string_rows` now slices a multi-dimensional variable-length string dataset by row rather than by first-dimension index. Non-breaking patch.

### Fixed

- `Dataset::read_raw_rows` and the typed `read_*_rows` now delegate to a whole read when the window covers every row, so full-range windows on layouts whose windowed reads fall back to a whole read (inner-chunked storage, variable-length strings) no longer pay a full-size copy on top of it ([#181](https://github.com/hdf5-pure/hdf5-pure/pull/181)).
- `Dataset::read_string_rows` on a multi-dimensional variable-length string dataset now slices by row — each row spanning its inner dimensions — instead of treating the flat element array as one string per row, so a windowed read returns the same rows as `read_raw_rows` ([#182](https://github.com/hdf5-pure/hdf5-pure/pull/182)).

## [0.23.1] - 2026-07-23

Two file-space fixes result from documenting and fuzz-testing the paged and persisted surface ([#178](https://github.com/hdf5-pure/hdf5-pure/issues/178)). A fresh `persist = true` file with a non-paged strategy now records a defined end-of-allocation. An assertion-enabled build of `libhdf5` opens it successfully. The `File::open_rw_bounded` rejection for a non-persisting paged file now advises the correct recovery. Non-breaking patch.

### Fixed

- A fresh file written with `persist = true` and a non-paged file-space strategy (`FsmAggr`/`Aggr`/`None`) now records a defined end-of-allocation in its File Space Info message. An assertion-enabled build of `libhdf5` opens it successfully. Release builds already tolerated this state ([#178](https://github.com/hdf5-pure/hdf5-pure/issues/178)).
- The rejection when opening a _non-persisting_ paged file with `File::open_rw_bounded` advises recreating the file with `persist = true`, the correct method to grow a paged file in place. `File::open_rw` also rejects paged files ([#178](https://github.com/hdf5-pure/hdf5-pure/issues/178)).

## [0.23.0] - 2026-07-22

Paged file-space support lands ([#173](https://github.com/hdf5-pure/hdf5-pure/issues/173)): `FileBuilder::with_file_space_strategy(FileSpaceStrategy::Page, …)` now writes a **genuine paged file** - page-aligned allocations with metadata and raw data in separate pages and per-page-type free-space managers - and `File::open_rw_bounded` grows a file that persists its free space, including a paged one, with bounded memory, rewriting its managers at `File::close` so libhdf5 reads the result. Also new: `Dataset::read_raw_rows` and the typed `read_*_rows` stream a `[start, start + count)` leading-dimension row window without materializing the whole dataset ([#170](https://github.com/hdf5-pure/hdf5-pure/pull/170)). Additive minor bump.

### Added

- `FileBuilder::with_file_space_strategy(FileSpaceStrategy::Page, …)` now writes a **genuine paged file**: allocations are aligned to `with_file_space_page_size`, metadata and raw data occupy separate pages, and each page's free tail is tracked in a per-page-type free-space manager, so libhdf5 reads it as a paged file, parses the managers (`H5Fget_freespace`), and re-paginates it on write ([#173](https://github.com/hdf5-pure/hdf5-pure/issues/173)).
- `File::open_rw_bounded` now grows a file that persists its free space (`H5Pset_file_space_strategy(persist = true)`): its on-disk free-space managers are seeded on open and rewritten at `File::close`, so bounded-memory appends round-trip through libhdf5. This includes a genuine **paged** file (`H5F_FSPACE_STRATEGY_PAGE`), whose appends are kept page-homogeneous (raw and metadata in separate pages) and whose per-page-type managers are rewritten at close. A paged file without persisted free space is rejected ([#173](https://github.com/hdf5-pure/hdf5-pure/issues/173)).
- `Dataset::read_raw_rows` and the typed `read_f64_rows`/`read_f32_rows`/`read_i8_rows`/`read_i16_rows`/`read_i32_rows`/`read_i64_rows`/`read_u8_rows`/`read_u16_rows`/`read_u32_rows`/`read_u64_rows`/`read_string_rows` read a leading-dimension row window `[start, start + count)` without materializing the whole dataset, so a large dataset can be streamed a fixed number of rows at a time; inner-chunked and variable-length string windows fall back to a whole read sliced to the window ([#170](https://github.com/hdf5-pure/hdf5-pure/pull/170)).

## [0.22.0] - 2026-07-22

The owned-handle API lands ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)): `Dataset`, `Group`, and `Object` are now owned handles with no `<'f>` lifetime and `File` is cheaply cloneable, so a handle can be stored, cached, sent across threads, and outlive its `File`. A file opened with `File::open_rw` or `File::create` reads, appends, edits, and commits through those handles (`Dataset::append` is immediate and crash-atomic), with `File::open_swmr_writer` for lock-free SWMR appends and `File::open_rw_bounded` for reading and appending with memory bounded independent of file size. The legacy `EditSession`, `SwmrWriter`, and `AppendWriter` are deprecated in favor of it. Also new: filtered in-place append ([#144](https://github.com/hdf5-pure/hdf5-pure/issues/144)), layout/filter and live-space introspection ([#149](https://github.com/hdf5-pure/hdf5-pure/issues/149), [#150](https://github.com/hdf5-pure/hdf5-pure/issues/150)), and configurable fill values ([#151](https://github.com/hdf5-pure/hdf5-pure/issues/151)). **Breaking:** the handle lifetime is gone (drop `Dataset<'_>`), and `File::refresh` now reports outstanding handles at runtime with `Error::HandlesOutstanding`.

### Breaking

- **Breaking:** `Dataset`, `Group`, and `Object` are now owned handles with no `<'f>` lifetime — `File::dataset`/`group`/`root` hand back handles that share ownership of the open file (internally `Arc`), so a handle can be stored in a struct, cached, sent across threads, and outlive the `File` value it came from, and `File` is now cheaply cloneable. Code that never named the handle lifetime is unaffected; code that wrote `Dataset<'_>` should drop the lifetime, and `File::refresh` now returns `Error::HandlesOutstanding` when a handle or `File` clone is still alive instead of enforcing it at compile time ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).

### Added

- `File::open_rw_bounded` (and `_with_options`) opens a file for reading and appending with **bounded memory** — no whole-file mirror: streaming-grade reads plus the same immediate, crash-atomic `Dataset::append` as `open_rw`, with large appends applied in whole-chunk batches so peak memory stays at the configured caches plus a few chunks regardless of file or call size. The staged edit surface returns the new `Error::BoundedStagedUnsupported` ([#147](https://github.com/hdf5-pure/hdf5-pure/issues/147)).
- `File::open_rw` opens a file for reading **and** writing through owned handles, and `File::create` builds a new file the same way: `Dataset::append` grows a chunked, unlimited, Extensible-Array-indexed dataset in place (immediate and crash-atomic, reading back through the same handle), while `Dataset::write`/`set_attr`/`remove_attr`, `Group::create_dataset`/`create_group`/`delete`, and `File::copy` stage edits that `File::commit` applies as one transaction. A write on a read-only file returns `Error::ReadOnly` ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- The owned-handle write surface reaches parity with `EditSession`: `Dataset::append_staged` grows a dataset with a rebuilt index staged until `commit` — including the **filtered** and non-chunk-aligned appends the immediate `Dataset::append` refuses; `File::copy_from` stages a cross-file `H5Ocopy` from a buffered read-only file; `Group::set_attr`/`remove_attr` edit a group's (or the root's) compact attributes; `File::space_accounting` and `File::has_staged_edits` report live space use and whether a commit is pending; and `File::open_rw_with_locking` opens with an explicit `FileLocking` policy. `File::close` now seals the file, so a write through a surviving handle returns the new `Error::FileClosed` ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- `File::open_swmr_writer` opens a file for SWMR (single-writer/multiple-reader) appending through owned handles: it takes **no** OS lock (so concurrent readers, and Windows' mandatory locks, are never blocked) and raises the superblock's SWMR-write flag, cleared on `File::close`. Only immediate `Dataset::append` is allowed, over the unfiltered, chunk-aligned SWMR subset; the staged edit surface returns the new `Error::SwmrStagedUnsupported`, and `File::clear_swmr_flag` recovers a flag left set by a crashed writer ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- `EditSession::append_inplace` grows an existing **chunked, unlimited, Extensible-Array dataset** in place at amortized `O(1)` cost — immediate and crash-atomic, needing no `commit` — and can be interleaved with the session's staged group/dataset/attribute/delete edits on one open file, with no reopening between the fast appends and the tree edits. Unfiltered datasets accept any-length appends, filtered datasets whole chunks only; a userblock or pre-v2 file, an unallocated or non-Extensible-Array index, or a multi-hard-link dataset is refused with `Error::AppendInPlaceUnsupported` (use `append_dataset` instead) ([#146](https://github.com/hdf5-pure/hdf5-pure/issues/146)).
- `EditSession::set_dataset_attr` / `remove_dataset_attr` add, update, or remove a compact **dataset** attribute — fixed-size or variable-length string — staged until `commit`; a dense (fractal-heap) attribute store or a multi-hard-link dataset is refused ([#146](https://github.com/hdf5-pure/hdf5-pure/issues/146)).
- `EditSession::append_dataset` grows an existing **chunked, unlimited dataset** in place along its first dimension - **filtered** (deflate/shuffle/fletcher32/scale-offset, and ZFP with the `zfp` feature) or not, and of any length (a trailing partial chunk is rewritten) - without requiring SWMR. Existing chunk data stays put while the appended chunks and a rebuilt Extensible-Array index are added, and the result reads back in libhdf5 and h5py. Datasets that are not Extensible-Array-indexed (a version-1 B-tree, fixed-array, or single-chunk index), higher than rank 1, use a filter this engine cannot re-encode, or have more than one hard link are rejected ([#144](https://github.com/hdf5-pure/hdf5-pure/issues/144)).
- `Dataset` gains read-only introspection — `is_chunked`, `maxshape`, `chunk_shape`, and `filters` — so callers can check a dataset's storage, extensibility, and filter pipeline (for example append eligibility) without decoding any data ([#144](https://github.com/hdf5-pure/hdf5-pure/issues/144)).
- `Dataset::layout`, `chunk_index`, `chunks`, and `filter_pipeline` expose the full storage layout and filter pipeline through the curated `Layout`, `ChunkIndex`, `Chunk`, and `Filter` types — the storage class, chunk-index kind (with `ChunkIndex::supports_inplace_append`), and each chunk's absolute file address, on-disk size, and filter mask, plus each filter's id, name, optional flag, and client data — so a caller can locate and read one chunk at a time without materializing the dataset. Enumerating a version-2 B-tree index's chunks is not yet supported ([#149](https://github.com/hdf5-pure/hdf5-pure/issues/149)).
- `EditSession::space_accounting` reports a mutating session's live space usage as a `SpaceAccounting` — the current logical file size, the total reusable free bytes, and the reusable free regions as absolute `(offset, length)` pairs — the active-editor counterpart of `File::file_size` and `persisted_free_space`; it reflects committed state plus immediate in-place appends, not edits still staged for `commit` ([#150](https://github.com/hdf5-pure/hdf5-pure/issues/150)).
- `DatasetBuilder::with_fill_value` records a dataset's fill value - the value HDF5 reports for never-written elements - and `Dataset::fill_value` reads one back, from this crate's files as well as libhdf5's and h5py's. The fill value's type must match the dataset datatype ([#151](https://github.com/hdf5-pure/hdf5-pure/issues/151)).

### Deprecated

- `AppendWriter` is deprecated in favor of `File::open_rw` plus `Dataset::append`, which offers the same amortized `O(1)` in-place append through one open file that also reads and edits; it still works and will be removed in a later release ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).
- `SwmrWriter` and `EditSession` are deprecated in favor of the owned-handle API and will be removed in a later release: open with `File::open_swmr_writer` or `File::open_rw` and mutate through owned `Dataset`/`Group` handles that read and write one file by name (`Dataset::append`/`append_staged`/`write`, `Group::create_dataset`/`create_group`/`delete`, `File::copy_from`/`commit`/`clear_swmr_flag`) ([#148](https://github.com/hdf5-pure/hdf5-pure/issues/148)).

### Fixed

- Reading through a `Dataset` handle after appending through that same handle no longer returns stale data: the append now invalidates the handle's cached chunk index, which previously still pointed at the relocated trailing chunk ([#147](https://github.com/hdf5-pure/hdf5-pure/issues/147)).
- Variable-length string/sequence reads and `Dataset::chunks` introspection now work on read-write files (`File::open_rw` and the new bounded mode): these paths previously read the global heap through an empty byte view on the mirror backend and failed with an EOF error ([#147](https://github.com/hdf5-pure/hdf5-pure/issues/147)).
- Reading an attribute or dataset whose dataspace declares dimensions whose product overflows `u64` no longer panics: the element count now saturates so the size and limit checks reject the file as a format error ([#142](https://github.com/hdf5-pure/hdf5-pure/issues/142)).
- docs.rs now documents the full public API — the `ndarray`, `serde` (`mat`), `zfp`, `provenance`, and `parallel` surfaces, previously hidden by a default-features-only build — and repairs the broken rustdoc intra-doc links across the public API ([#154](https://github.com/hdf5-pure/hdf5-pure/pull/154)).

## [0.21.2] - 2026-07-14

The `.mat` serializer now drops a struct field that serializes as a Rust unit `()` — most commonly a `serde_json::Value::Null` — like `Option::None` instead of aborting the encode. Parser hardening: the buffered and streaming readers agree on a malformed v1 object header, and crafted files return a format error instead of panicking on an arithmetic overflow across the metadata parsers. Non-breaking patch.

### Fixed

- `mat::to_bytes` no longer aborts the whole encode when a struct field serializes as a Rust unit `()` — most commonly a `serde_json::Value::Null` field: the field is now dropped like `Option::None` (read it back with `#[serde(default)]`) instead of failing with `UnsupportedType("() / unit")` ([#141](https://github.com/hdf5-pure/hdf5-pure/pull/141)).
- The buffered and streaming readers now agree on a malformed v1 object header: the buffered path stops at the declared object-header size instead of reading (and following) a chunk-0 message that overruns it ([#140](https://github.com/hdf5-pure/hdf5-pure/pull/140)).
- Parsing a crafted file now returns a format error instead of panicking on an arithmetic overflow, hardening address and size computations across the metadata parsers (local heap, symbol table, datatype sizing, and the chunk/fixed-array/extensible-array indexes) ([#140](https://github.com/hdf5-pure/hdf5-pure/pull/140)).

## [0.21.1] - 2026-07-08

Base-address normalization now rejects a `u64` overflow with an `OffsetOverflow` error instead of panicking or silently wrapping, hardening the parser against a crafted superblock base address. The check covers the superblock root-group address on both the read and edit paths and group-child object-header addresses. Non-breaking patch.

### Fixed

- Reject base-address normalization that overflows `u64` instead of panicking or wrapping, covering the superblock root-group address (read and edit paths) and group-child object-header addresses.

## [0.21.0] - 2026-07-02

`EditSession` gains three in-place additions: an **empty (zero-element) contiguous dataset** and a **provenance-tagged dataset** (`DatasetBuilder::with_provenance`, behind the `provenance` feature); a **variable-length attribute value** (`AttrValue::VarLenAsciiArray`) and a **variable-length-string dataset** (`DatasetBuilder::with_vlen_strings`); and an **object-reference dataset** (`DatasetBuilder::with_path_references`). Chunked/extensible variants of each stay refused. Additive minor bump.

### Added

- `EditSession` now adds, in place, an **empty (zero-element) contiguous dataset** and a **provenance-tagged dataset** (`DatasetBuilder::with_provenance`, behind the `provenance` feature); a chunked/extensible empty dataset stays refused ([#105](https://github.com/hdf5-pure/hdf5-pure/issues/105)).
- `EditSession` now adds, in place, a dataset, group, or root attribute with a **variable-length value** (`AttrValue::VarLenAsciiArray`) and a **variable-length-string dataset** (`DatasetBuilder::with_vlen_strings`); dense-attribute storage and a chunked/extensible variable-length-string dataset stay refused ([#105](https://github.com/hdf5-pure/hdf5-pure/issues/105)).
- `EditSession` now adds, in place, an **object-reference dataset** (`DatasetBuilder::with_path_references`); a target the same commit is still writing is refused rather than resolved to a stale address, and a chunked/extensible reference dataset stays refused ([#105](https://github.com/hdf5-pure/hdf5-pure/issues/105)).

### Fixed

- `EditSession::create_dataset(...).with_vlen_strings(...)` no longer silently corrupts the added dataset: `commit()` now writes and patches its global heap collection, so the dataset reads back instead of failing with `InvalidGlobalHeapSignature` ([#105](https://github.com/hdf5-pure/hdf5-pure/issues/105)).

## [0.20.1] - 2026-07-01

HDF5 **enumeration datasets** now read back through the typed integer/float readers via their integer base type, so an enum dataset written with `EnumTypeBuilder` / `DatasetBuilder::with_enum_i32_data` reads its codes instead of failing with a `TypeMismatch`. Non-breaking patch.

### Fixed

- Typed integer and float readers (`Dataset::read_i32`, `read_u8`, …) now decode an **HDF5 enumeration dataset** as its integer base type, so an enum dataset written with `EnumTypeBuilder` / `DatasetBuilder::with_enum_i32_data` reads its codes back instead of failing with a `TypeMismatch`; member names stay available via `DType::Enum`, and no name-based enum-to-enum conversion is performed ([#129](https://github.com/hdf5-pure/hdf5-pure/issues/129)).

## [0.20.0] - 2026-06-24

MATLAB **struct arrays** now read: a `MATLAB_class="struct"` group whose fields are datasets of per-element object references is transposed into an array-of-structs, so `mat::from_file` / `mat::from_bytes` read a `1×N` / `N×1` struct array into `Vec<T>` and an `M×N` array into `Vec<Vec<T>>`. Additive minor bump.

### Added

- MATLAB **struct arrays** now deserialize: a `MATLAB_class="struct"` group whose fields are datasets of per-element object references is transposed into an array-of-structs, so `mat::from_bytes` / `mat::from_file` read a `1×N` / `N×1` struct array into `Vec<T>` and an `M×N` array into `Vec<Vec<T>>` — previously refused with a `Reference` type mismatch. A scalar struct still reads as a single struct ([#127](https://github.com/hdf5-pure/hdf5-pure/issues/127)).

## [0.19.0] - 2026-06-22

`EditSession` now edits files that carry a **userblock** (non-zero base address), such as MATLAB v7.3 `.mat` files. It reads and writes addresses relative to the base and preserves the userblock bytes, so every edit works - value overwrites, additions, relocating overwrites of every layout with old storage reclaimed, object deletion, in-file and cross-file copy, group creation, and compact attributes. Cross-file copy from a userblock _source_ is rejected. This release also fixes reading and repacking a chunked dataset from such a file. Additive minor bump.

### Added

- `EditSession` now opens and edits files that carry a **userblock** (non-zero base address), such as MATLAB v7.3 `.mat` files. It reads and writes addresses relative to the base and preserves the userblock bytes verbatim. Every edit is supported - value overwrites, additions, relocating overwrites of every layout (with old storage reclaimed), object deletion, in-file and cross-file copy, group creation, and compact attributes. Cross-file copy from a userblock _source_ is rejected ([#104](https://github.com/hdf5-pure/hdf5-pure/issues/104)).

### Fixed

- Reading and repacking a **chunked dataset from a file with a userblock** (non-zero base address) now works. The base address applies correctly to chunked data during reads ([#104](https://github.com/hdf5-pure/hdf5-pure/issues/104)).

## [0.18.0] - 2026-06-20

Broad MATLAB v7.3 read support for MCOS opaque types — cell arrays, the modern `string` class, `datetime` / `duration` / `categorical`, `table` / `timetable`, enumeration arrays, and `containers.Map`, including objects nested inside structs, cells, and table columns, all resolved through the file's `#subsystem#`/MCOS store. Also adds in-place overwrite and copy of chunked & filtered datasets in `EditSession`, a faster MAT write path, and two compound-datatype read fixes. **Breaking:** `MatError` is now `#[non_exhaustive]`; minor bump.

### Added

- `EditSession::write_dataset` now overwrites **chunked and filtered** datasets in place: unfiltered chunks (and filtered chunks that re-encode to the same size or smaller) are written into their existing slots — a shrinking filtered overwrite rebuilds the fixed-/extensible-array index in place to record the new sizes — while one whose re-encoded chunks no longer fit is rebuilt and relocated with the old storage reclaimed. A version-2 B-tree chunk index is still refused ([#101](https://github.com/hdf5-pure/hdf5-pure/issues/101)).
- `EditSession::copy` / `copy_from` now copy a **chunked or filtered** dataset, preserving its chunk payloads and filter pipeline byte-for-byte (the chunk index is rebuilt at the new location, so a B-tree-v1 or implicit-indexed source becomes an equivalent v4 index); a version-2 B-tree index or a sparse chunk grid is still refused ([#101](https://github.com/hdf5-pure/hdf5-pure/issues/101)).
- MATLAB **cell arrays** now deserialize: `mat::from_bytes` / `mat::from_file` resolve each element's `#refs#` object reference and rebuild the sequence, so `Vec<Struct>`, ragged `Vec<Vec<T>>`, `Vec<Option<T>>` (with `None` slots restored), and nested cells round-trip — previously refused with `UnsupportedType("cell array")`. New public `Dataset::dereference` and `Object` resolve an HDF5 object reference (`H5R_OBJECT`) to the group or dataset it names, and MATLAB's reserved `#refs#` / `#subsystem#` groups are skipped on read ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- The modern MATLAB **`string`** class now deserializes: an opaque (`MATLAB_object_decode=3`) `string` dataset's object id is resolved against the `#subsystem#/MCOS` store and its UTF-16 saveobj payload decoded, so values written with `Options::with_modern_strings()` round-trip and a scalar `string` reads back as a Rust `String` ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- MATLAB **`datetime`**, **`duration`**, and **`categorical`** now deserialize into the new public `MatDatetime` / `MatDuration` / `MatCategorical` types (Unix-epoch millisecond instants, durations in milliseconds, and category codes plus names — lossless, with `nanoseconds()` / `seconds()` / `labels()` helpers). Any other MCOS opaque class (`table`, `containers.Map`, `dictionary`, user `classdef`s, …) is surfaced losslessly as its raw property map rather than refused, so unknown opaque variables still read; function handles and legacy objects (`MATLAB_object_decode` 1/2) remain refused by name. **Breaking:** `MatError` is now `#[non_exhaustive]` ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- Nested MATLAB **MCOS objects now decode**: a `string` / `datetime` / `duration` / `categorical` / struct / user-class value embedded inside another opaque object resolves to its real value instead of the raw `uint32` reference metadata, so a nested `datetime` (in a struct, a cell, or a table column) reads back decoded ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- MATLAB **`table`** and **`timetable`** variables now read. Each column is addressable by its variable name, so a table deserializes straight into your own struct (field name = column name) — `string` / `datetime` / `duration` / `categorical` / struct / user-class columns included — or into the new public `MatTable` / `MatTimetable` for schema-agnostic access through the `MatColumn` enum, with row names and timetable row-times exposed. Numeric columns surface as `f64` through `MatColumn` (read the typed-struct path for exact integer width); a table's `Properties` (units, descriptions, …) is not yet surfaced ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- MATLAB **enumeration** arrays now deserialize into the new public `MatEnum` (the class name plus each element's member name, row-major), wherever they appear — a top-level variable, a user-class property, a cell, or a struct field. The underlying value backing each member is not surfaced ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- MATLAB **`containers.Map`** variables now deserialize as a `key -> value` map: a string/char-keyed map reads straight into a `HashMap<String, V>` / `BTreeMap<String, V>` or a struct keyed by the map's keys, and numeric keys are presented as strings (`1.0` -> `"1"`). The `dictionary` type still reads losslessly as its raw property map; a typed `MatMap` introspection view is not yet provided ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).

### Fixed

- Read HDF5 **version-1 and version-2 compound datatypes** correctly: the member layout was misparsed (the v1 dimension block skipped one 4-byte reserved field, and v2 names were left unpadded), so complex data written by MATLAB and older HDF5 writers — including real-MATLAB `datetime` arrays — now decodes instead of failing with a type mismatch ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).
- An empty `datetime` or `duration` object stored with no `data` / `millis` property (e.g. a zero-row timetable's row-times) now decodes as empty instead of aborting the whole-file read ([#114](https://github.com/hdf5-pure/hdf5-pure/issues/114)).

### Performance

- Serializing a MATLAB v7.3 file is faster: the default `mat::to_bytes` write path now shares the cache-tiled column-major transpose (≈8% faster on a 512×512 `f64` matrix) instead of a strided copy, and numeric/field buffers across the read and write paths are pre-sized or filled in a single pass. Reading a numeric array no longer materializes an intermediate boxed-scalar buffer, and a `uint32` array nested under an MCOS object is decoded once instead of twice ([#122](https://github.com/hdf5-pure/hdf5-pure/pull/122)).

## [0.17.0] - 2026-06-18

Repack now reproduces three more datatype classes faithfully — non-string variable-length sequences, object-reference datasets, and time datatypes — and the dataset read and write hot paths are several times faster (bulk numeric decode, contiguous-row chunk scatter, compress-once filtered writes). **Breaking:** `Datatype::Time` gained a `byte_order` field, so code matching that variant must account for it; minor bump.

### Added

- Repack now reproduces three more datatype classes faithfully: non-string variable-length sequences (re-staged through a fresh global heap), object-reference datasets (each address rewritten to its target's new location in the compacted file), and time datatypes (byte order preserved). Chunked/filtered/resizable VL and reference datasets, region or non-8-byte object references, and an object reference to a dropped or out-of-hierarchy target are still refused by name ([#107](https://github.com/hdf5-pure/hdf5-pure/issues/107)).
- **Breaking:** `Datatype::Time` gained a `byte_order` field so a time type's byte order survives a read/serialize round-trip (it was previously dropped on read and forced little-endian); code matching the `Time` variant must account for the new field ([#107](https://github.com/hdf5-pure/hdf5-pure/issues/107)).

### Fixed

- A null or empty variable-length element now writes a zero heap address (HDF5's null-reference convention). libhdf5 rejects the all-ones undefined-address value as a bad heap index when reading such an element ([#107](https://github.com/hdf5-pure/hdf5-pure/issues/107)).

### Performance

- Decoding a numeric dataset into a typed `Vec` (`Dataset::read_i32`/`read_u16`/`read_f64` and siblings) now bulk-decodes native-/big-endian standard-layout values instead of going element by element, making integer reads several times faster (≈15× for `read_i32`, ≈9× for `read_u16` on a 1M-element array); sub-byte-precision and unusual layouts keep the exact same results ([#113](https://github.com/hdf5-pure/hdf5-pure/pull/113)).
- Reading a chunked dataset now scatters each chunk into the output one contiguous row at a time rather than element by element, ≈3× faster chunk assembly (a 1024×1024 uncompressed read drops from ~7.6 ms to ~2.2 ms) ([#113](https://github.com/hdf5-pure/hdf5-pure/pull/113)).
- Writing a chunked, filtered dataset now compresses each chunk once instead of twice (the object-header sizing pass no longer recompresses), ≈2–3× faster compressed writes (a 1024×1024 shuffle+deflate write drops from ~45 ms to ~16 ms) ([#113](https://github.com/hdf5-pure/hdf5-pure/pull/113)).
- The byte-shuffle filter is specialized for the common element widths, the chunk cache no longer copies decompressed chunks in and out on the hot path, and the deflate decoder pre-sizes its output buffer ([#113](https://github.com/hdf5-pure/hdf5-pure/pull/113)).

## [0.16.0] - 2026-06-18

Centers on `repack`: it now copies compressed chunks **verbatim** (so lossy filters survive byte-exact) and runs **fully out-of-core**, and gains variable-length-string support. Also adds in-place dataset-value overwrite, dense-attribute and cross-file object copy, in-place addition of chunked/filtered/extensible datasets, and free-space reclaim for chunked deletes. It includes reader hardening (a multi-filter chunk-mask corruption fix, sub-byte integer precision, decompression-bomb bounds, and safer B-tree/heap rejections). Additive minor bump.

### Added

- Repack now copies a chunked dataset's compressed chunks **verbatim**, eliminating the per-dataset decompression blowup and the decompress→recompress round-trip. Lossy filters now survive byte-exact - float D-scale scale-offset, ZFP, SZIP, and even filters this crate cannot itself apply ([#82](https://github.com/hdf5-pure/hdf5-pure/issues/82), [#84](https://github.com/hdf5-pure/hdf5-pure/issues/84), [#85](https://github.com/hdf5-pure/hdf5-pure/issues/85)). The verbatim path covers a fully-allocated chunk grid. A sparse chunked or a contiguous/compact filtered dataset still re-encodes and rejects a lossy filter by name.
- Repack is now **fully out-of-core**, closing [#82](https://github.com/hdf5-pure/hdf5-pure/issues/82): it streams the source (`File::open_streaming`) and the output (`FileBuilder::finish_to`, a `std::io::Write` sink), so peak memory is bounded by one chunk plus the file's metadata regardless of dataset size. This extended the streaming reader to also read attributes (compact, shared, dense, and VL-string) and traverse v1 symbol-table groups ([#27](https://github.com/hdf5-pure/hdf5-pure/issues/27)).
- Variable-length string dataset writing and repack: `DatasetBuilder::with_vlen_strings(&[&str])` writes a contiguous VL UTF-8 string dataset (1D, or ND via `with_shape`), matching the C library's `H5Tvlen_create(H5T_C_S1)` layout so the C library and h5py read it back. Repack now round-trips contiguous/compact VL-string datasets, preserving charset, padding, the null-vs-empty distinction, embedded NULs, and non-UTF-8 bytes. Chunked, filtered, or resizable VL-string datasets and non-string VL datatypes are still rejected by name ([#83](https://github.com/hdf5-pure/hdf5-pure/issues/83)).
- In-place overwrite of dataset values: `EditSession::write_dataset(path)` replaces an existing contiguous or compact dataset's values (HDF5's `H5Dwrite` whole-dataset write), returning the same `DatasetBuilder` as `create_dataset`. The replacement must match the on-disk datatype and shape. A same-length contiguous overwrite writes straight into the existing data block, while a length change or a compact dataset relocates the header like an addition. Chunked and filtered datasets, and a relocating overwrite of a multiply-hard-linked dataset, are rejected by name ([#79](https://github.com/hdf5-pure/hdf5-pure/issues/79)).
- Object copy now reproduces dense (fractal-heap) attribute storage: above the compact threshold of 8 attributes HDF5 stores attributes in a fractal heap indexed by a B-tree v2. `EditSession::copy` and `copy_from` now read the source attributes and re-emit them into a fresh destination-local heap, same-file and cross-file ([#87](https://github.com/hdf5-pure/hdf5-pure/issues/87)). For now a single direct block is emitted: a set too large for one direct block is rejected by name, as is a cross-file dense set whose values are variable-length or reference data.
- Cross-file object copy: `EditSession::copy_from` copies a dataset or whole group subtree out of a _separate_ open `File` into the file being edited - the cross-file form of HDF5's `H5Ocopy`, alongside the same-file `EditSession::copy` ([#78](https://github.com/hdf5-pure/hdf5-pure/issues/78)). The source is read and validated eagerly, so it returns a `Result`. Because the copy is verbatim, it rejects by name anything whose stored bytes embed a source-file address - variable-length and reference data or attributes, and any shared header message. The source must be a buffered file (`File::open` / `File::from_bytes`, not `open_streaming`) with 8-byte offsets and no userblock.
- Free-space reclaim for chunked datasets on in-place delete: deleting a chunked dataset (or a group whose subtree contains one) now returns its chunk data blocks and chunk-index structure to the free list, reused by a later commit and truncated away when the freed run reaches end-of-file. This covers single-chunk, implicit, fixed array, extensible array, and v1 B-tree indexes. A v2 B-tree index, an out-of-bounds or overlapping span, or VL global-heap data is left in place to avoid freeing live bytes ([#77](https://github.com/hdf5-pure/hdf5-pure/issues/77)).
- In-place add of chunked, filtered, and extensible datasets: `EditSession::create_dataset` now accepts `with_chunks`, the writer's filters (`with_deflate`, `with_shuffle`, `with_fletcher32`, `with_scale_offset`, `with_zfp`), and `with_maxshape` (optionally unlimited). The added object header is byte-identical to a freshly written one, and the prior root stays intact until the superblock is repointed last ([#76](https://github.com/hdf5-pure/hdf5-pure/issues/76)).

### Fixed

- Reading a virtual (VDS) dataset now fails with a clear `FormatError::UnsupportedVirtualLayout`. VDS reading is tracked as a planned feature ([#111](https://github.com/hdf5-pure/hdf5-pure/issues/111)).
- Multi-filter chunks where only _some_ filters were skipped for a chunk (the per-chunk `filter_mask`, e.g. shuffle+gzip on an incompressible chunk that the C library stores shuffled but not deflated) now have the surviving filters reversed, fixing silent value corruption on spec-valid files ([#97](https://github.com/hdf5-pure/hdf5-pure/issues/97)).
- Integers with sub-byte precision or a non-zero bit offset (`H5Tset_precision` / `H5Tset_offset`) now decode correctly in the dataset and attribute readers - masked to the significant bits and sign-extended at the precision boundary. Compound fields with such layouts are still rejected by name ([#97](https://github.com/hdf5-pure/hdf5-pure/issues/97)).
- A malformed v1 B-tree with a cyclic or pathologically deep internal node - in either the chunk index or a group's symbol table - now errors. Traversal is bounded by a depth cap ([#97](https://github.com/hdf5-pure/hdf5-pure/issues/97)).
- Deflate-compressed chunks are now bounded to their expected decompressed size: a chunk that inflates past it (a decompression bomb) or decodes to the wrong length is rejected with `FormatError::DecompressionError` or `FormatError::DataSizeMismatch` ([#97](https://github.com/hdf5-pure/hdf5-pure/issues/97)).
- A truncated or corrupt fixed-rate ZFP chunk now decodes without panicking (`zfp` feature) ([#97](https://github.com/hdf5-pure/hdf5-pure/issues/97)).
- Reading an object from a _filtered_ fractal managed heap is now rejected cleanly with `FormatError::UnsupportedFilteredHeapObject`. The indirect-block child-pointer walk used the wrong stride for filter-encoded blocks ([#80](https://github.com/hdf5-pure/hdf5-pure/issues/80)).
- Object copy (`EditSession::copy` and `copy_from`) no longer rejects an object whose Attribute Info message carries an _undefined_ fractal-heap address - libhdf5 and h5py emit that message (to record attribute creation order) alongside compact, inline attributes, and the editor mistook its mere presence for dense storage. It now inspects the heap address and rejects only genuine dense storage, on both the same-file and cross-file paths ([#78](https://github.com/hdf5-pure/hdf5-pure/issues/78)).
- In-place delete now reclaims an object's storage only when the link being removed is its _last_ hard link. The editor counts every hard link before reclaiming and leaves a multiply-linked object's storage in place (a safe leak the repack path still compacts) ([#77](https://github.com/hdf5-pure/hdf5-pure/issues/77)).
- Malformed chunk geometry is now rejected up front by both `FileBuilder` and `EditSession` (`FormatError::InvalidChunkGeometry` or `Error::EditUnsupported`): a chunk rank that disagrees with the shape, a zero chunk dimension, a max shape of the wrong rank or smaller than the current shape, chunking a scalar, and an element count that overflows `u64` ([#76](https://github.com/hdf5-pure/hdf5-pure/issues/76)). Zero-element extensible datasets remain valid.

## [0.15.0] - 2026-06-16

Adds generic element-typed dataset I/O, file- and dataset-level cache tuning, in-place group attribute editing, OS advisory file locking for the editor, and a gallery of runnable examples; also hardens the 32-bit/WASM readers against silent truncation. Additive minor bump, with two intended behavior changes (editor file locking and the new truncation guards) noted below.

### Added

- Generic, type-parameterized dataset I/O: `DatasetBuilder::with_data(&[T])` writes any supported scalar and `Dataset::read::<T>()` reads one back, so you can write code generic over the element type instead of reaching for `with_i64_data` / `read_i64` and friends. Backed by the now feature-independent `H5Element` bound (previously available only with the `ndarray` feature). Both delegate to the existing typed methods, so behavior is unchanged ([#53](https://github.com/hdf5-pure/hdf5-pure/issues/53)).
- File-access options applied at open time via `FileAccessOptions` and the matching `*_with_options` constructors (`File::open_with_options`, `open_streaming_with_options`, `open_swmr_with_options`, `from_bytes_with_options`): `MetadataCacheConfig` bounds the streaming reader's metadata cache and `ChunkCacheConfig` tunes the chunk cache ([#65](https://github.com/hdf5-pure/hdf5-pure/pull/65)).
- Per-dataset chunk-cache control: `File::dataset_with_options` / `Group::dataset_with_options` take a `DatasetAccessOptions` that overrides the file-wide chunk-cache default for a single dataset, mirroring HDF5's `H5Pset_chunk_cache` access property list. `Dataset::chunk_cache_config()` reports the effective setting ([#48](https://github.com/hdf5-pure/hdf5-pure/issues/48)).
- `ChunkCacheConfig::from_h5p_cache(rdcc_nslots, rdcc_nbytes)` builds a chunk-cache config straight from HDF5's `H5Pset_cache` raw-data parameters ([#66](https://github.com/hdf5-pure/hdf5-pure/pull/66)).
- `Dataset::chunk_cache_stats()` reports a read-only snapshot of a dataset's chunk-cache occupancy (index loaded, retained chunks, retained bytes), so callers can confirm their chunk-cache tuning is taking effect ([#68](https://github.com/hdf5-pure/hdf5-pure/pull/68)).
- In-place group attribute editing: `EditSession::set_group_attr` adds or replaces a compact group attribute and `EditSession::remove_group_attr` removes one, without rewriting the file ([#64](https://github.com/hdf5-pure/hdf5-pure/pull/64)).
- OS advisory file locking for the in-place editor, the crash-safe half of HDF5's concurrency model and the analogue of `H5Pset_file_locking`. `EditSession::open` takes an exclusive lock, so a second editor (or any concurrent writer) gets the new `Error::FileLocked`; the kernel releases it on any process exit, including a crash, so a crashed editor never leaves a stale lock. Control it with the new `FileLocking` policy (`EditSession::open_with_locking`) or `HDF5_USE_FILE_LOCKING=FALSE` for filesystems where locking is unavailable. `SwmrWriter` and the readers intentionally take no lock: SWMR is single-writer-by-contract and built for concurrent reads, and `std`'s whole-file lock would block readers (fatally on Windows, where locks are mandatory) ([#73](https://github.com/hdf5-pure/hdf5-pure/issues/73)).
- A gallery of runnable, self-checking examples in `examples/` covering the core API: write/read, generic element I/O, groups & attributes, compression, compound & complex types, ndarray, in-place editing, repack, SWMR, and file-space strategy. Run any with `cargo run --example <name>` ([#54](https://github.com/hdf5-pure/hdf5-pure/issues/54)).

### Changed

- 32-bit / WASM hardening: the chunked-data and MATLAB matrix readers now return an error instead of silently truncating when a file-derived dimension or element count exceeds the platform's pointer width. Every remaining narrowing `as` cast in the library is now either a checked conversion or carries an `#[expect(…, reason = "…")]` justifying why it is bounded, enforced by a hard deny of the narrowing-cast lints on a 32-bit CI target — replacing the previous count-based ratchet, which a new cast could slip past by removing an unrelated one ([#72](https://github.com/hdf5-pure/hdf5-pure/issues/72)).

### Fixed

- Read dense groups and dense attributes whose link/attribute names are very long (stored as fractal-heap "huge" objects); previously failed with `InvalidObjectHeaderVersion` ([#63](https://github.com/hdf5-pure/hdf5-pure/pull/63)).
- `EditSession` now clears the superblock's write/SWMR consistency flag on commit, so files left flagged by an interrupted SWMR writer can be reopened with libhdf5 ([#73](https://github.com/hdf5-pure/hdf5-pure/issues/73)).

## [0.14.0] - 2026-06-15

Completes free-space management ([#21](https://github.com/hdf5-pure/hdf5-pure/issues/21)) and closes several interoperability gaps with the reference HDF5 C library. Additive minor bump.

### Added

- File-space strategy on the file-creation property list: `FileBuilder::with_file_space_strategy` and `with_file_space_page_size`, read back with `File::file_space_strategy()` / `File::file_space_info()` ([#55](https://github.com/hdf5-pure/hdf5-pure/pull/55)). Mirrors `H5Pset_file_space_strategy` / `H5Pset_file_space_page_size`.
- `File::persisted_free_space()` reads the on-disk free-space managers of a file written with `persist = true` ([#56](https://github.com/hdf5-pure/hdf5-pure/pull/56)).
- `EditSession` persists free space across reopen: it seeds its free list from the on-disk managers and writes it back on commit, so freed space is reused by later sessions instead of leaking ([#58](https://github.com/hdf5-pure/hdf5-pure/pull/58)).

### Fixed

- libhdf5 can now add objects to files this crate writes (group headers were missing a Group Info message, which the C library requires before inserting a link) ([#59](https://github.com/hdf5-pure/hdf5-pure/pull/59)).
- Read large dense groups whose fractal heap grows a multi-row root indirect block (~150+ links) ([#60](https://github.com/hdf5-pure/hdf5-pure/pull/60)).
- Read large dense groups whose name index is a 3-or-more-level v2 B-tree (~26k+ links) ([#62](https://github.com/hdf5-pure/hdf5-pure/pull/62)).

## [0.13.0] - 2026-06-15

Free-space management ([#21](https://github.com/hdf5-pure/hdf5-pure/issues/21), [#45](https://github.com/hdf5-pure/hdf5-pure/pull/45)).

### Added

- `EditSession` now reuses space freed by earlier commits and truncates the file when free space reaches the end, so add/delete churn stays bounded instead of growing the file every commit.
- Whole-file `repack(src, dst, &RepackOptions)` rewrites a file with no dead space, optionally dropping objects (`RepackOptions::new().drop_path("grp/old")`). It refuses with `Error::RepackUnsupported` rather than silently degrade anything it cannot reproduce exactly (e.g. variable-length, reference, or lossy-filtered data).

### Fixed

- `Datatype::serialize` produced empty bytes for the time, bit-field, and opaque datatype classes, corrupting any datatype message that used one of them ([#45](https://github.com/hdf5-pure/hdf5-pure/pull/45)).

## [0.12.1] - 2026-06-10

Internal robustness and tests ([#26](https://github.com/hdf5-pure/hdf5-pure/issues/26)); no public API or on-disk-format change.

### Added

- Property-based tests for the write/read roundtrip and parser robustness ([#44](https://github.com/hdf5-pure/hdf5-pure/pull/44)).
- A Miri CI job covering the crate's only non-trivial `unsafe` (the aligned chunk buffer) ([#43](https://github.com/hdf5-pure/hdf5-pure/pull/43)).

### Changed

- Internal cleanup of B-tree v1 size arithmetic into named helpers ([#42](https://github.com/hdf5-pure/hdf5-pure/pull/42)).

## [0.12.0] - 2026-06-10

### Added

- `EditSession` edits object headers that span multiple chunks (e.g. objects carrying several attributes) ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)).
- `EditSession` edits version 0/1 (symbol-table) files in place — the default format from the C library and h5py ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)). Adding and deleting is supported; copying a version-1 object is not.

### Fixed

- `EditSession::commit` now `fsync`s appended data before repointing the root, making its "repoint last" crash-safety guarantee real ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)).

## [0.11.0] - 2026-06-09

### Added

- In-place file editing via `EditSession` ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)): `open(path)`, then `create_dataset` / `create_group` / `delete` / `copy`, applied by `commit()`. Changes are appended and the superblock repointed last, so cost scales with the edit, not the file size, and a failed commit leaves the file valid. It refuses with `Error::EditUnsupported` cases it cannot reproduce faithfully (userblocks, pre-1.10 formats, dense storage, chunked/compressed new datasets). Freed space is not reclaimed (see [#21](https://github.com/hdf5-pure/hdf5-pure/issues/21)).
- File inspection: `is_hdf5(path)` / `is_hdf5_bytes(&[u8])`, `File::file_size()`, and `File::libver_bound()` (new `LibVer` enum) ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)).
- `FileBuilder::with_libver_bounds(low, high)`, mirroring `H5Pset_libver_bounds` ([#32](https://github.com/hdf5-pure/hdf5-pure/issues/32)). This crate writes one format (the 1.10+ version-3 superblock), so it acts as a compatibility guard: `finish()` fails with `FormatError::LibverBoundsUnsatisfiable` if the bounds exclude that format.

## [0.10.0] - 2026-06-09

### Changed

- **Breaking:** internal format modules such as `hdf5_pure::object_header` are `pub(crate)`, leaving documented reader, writer and builder APIs unchanged ([#33](https://github.com/hdf5-pure/hdf5-pure/issues/33)).

### Added

- `Dataset::verify_provenance` (feature `provenance`) checks a dataset against the `_provenance_sha256` hash written by `with_provenance`.

### Removed

- The `fast-checksum` feature and its `crc32fast` dependency — it gated unused CRC32 code (HDF5 uses lookup3). Drop it from any feature list that named it.
- Several internal subsystems that were never wired into the reader or writer.

## [0.9.0] - 2026-06-08

### Removed

- **Breaking:** `parallel_read::decompress_chunks_parallel` and `decompress_chunks_sequential` — public but unused ([#33](https://github.com/hdf5-pure/hdf5-pure/issues/33)). Reader/writer code is unaffected. CI now runs `cargo-semver-checks` to catch unintended API changes.

## [0.8.0] - 2026-06-05

### Added

- Streaming reads for files too large to buffer: `File::open_streaming(path)` reads metadata and chunks on demand instead of loading the whole file ([#27](https://github.com/hdf5-pure/hdf5-pure/issues/27)). Streams contiguous, compact, and all chunk-index layouts; limited to latest-format groups, and attribute reading is not yet supported. The buffered `File::open` path is unchanged.
- 32-bit and bare-metal robustness ([#27](https://github.com/hdf5-pure/hdf5-pure/issues/27)): file offsets/lengths that do not fit the platform now error (`ValueTooLargeForPlatform` / `OffsetOverflow`) instead of truncating. CI runs the suite on 32-bit (i686) and builds for `thumbv7em-none-eabi` `no_std`.
- N-dimensional array I/O via the optional `ndarray` feature ([#24](https://github.com/hdf5-pure/hdf5-pure/issues/24)): `DatasetBuilder::with_ndarray` and `Dataset::read_array` / `read_array_dyn`. Off by default; implies `std`.

### Changed

- Writing a dataset whose shape disagrees with the data now fails with `FormatError::ShapeDataMismatch` instead of producing an unreadable file.

### Removed

- The `mmap` feature and its `memmap2` dependency — declared but never implemented ([#24](https://github.com/hdf5-pure/hdf5-pure/issues/24)). Drop it if you named it.

## [0.7.0] - 2026-06-03

### Added

- SWMR (single-writer / multiple-reader) support for 1-D, unlimited, Extensible-Array-indexed datasets ([#17](https://github.com/hdf5-pure/hdf5-pure/issues/17)):
    - `File::open_swmr(path)` and `File::refresh()` re-read data appended by a concurrent writer.
    - `SwmrWriter::open(path)` appends chunks in place (`append_i32`, `append_f64`, `append_raw`). The writer orders operations so concurrent readers only see a consistent prefix.
    - `close()` clears the SWMR flag. The standalone `clear_swmr_flag(path)` function recovers files left flagged by a crash.
    - Append operations require `std` and are limited to unfiltered, chunk-aligned, single-dimension datasets. The library rejects unsupported targets with `Error::SwmrAppendUnsupported`.

### Changed

- **Breaking:** `Error` and `FormatError` are now `#[non_exhaustive]`; `match` over them needs a wildcard arm. Future variant additions are now non-breaking.

### Fixed

- Extensible Array chunk index: reading more than 20 chunks returned wrong data and writing more than 244 silently dropped the excess ([#17](https://github.com/hdf5-pure/hdf5-pure/issues/17)).

## [0.6.0]

### Added

- Scale-offset filter (HDF5 filter id 6), read and write, via `.with_scale_offset(mode)` ([#13](https://github.com/hdf5-pure/hdf5-pure/issues/13)). Integer mode is lossless; float decimal-scaling is lossy. Datasets compressed with it by other tools now decode instead of failing with `UnsupportedFilter(6)`.

## [0.5.1]

### Fixed

- Chunked datasets indexed by a Fixed Array now use the paged data block layout above the page size (>1024 chunks at the default), and the reader decodes them; previously such files were written corrupt and rejected on read ([#14](https://github.com/hdf5-pure/hdf5-pure/issues/14)).

## [0.5.0]

### Added

- serde roundtrip for `Matrix<Complex64>` / `Matrix<Complex32>`, including empty matrices (which previously lost their complex class).
- Sealed `mat::MatElement` trait, so an unsupported element type is a compile error rather than a silent class loss.

### Changed

- **Breaking:** `Matrix<T>` serde now requires `T: MatElement` instead of `T: 'static`. Such uses previously produced malformed MAT files at runtime.
- The MAT deserializer flattens 1×N and N×1 values to a 1-D sequence in `deserialize_any` (matching `deserialize_seq`).
- Numeric/complex readers preserve 1×N / N×1 shape at the value layer; any flattening happens at the serde level.

[Unreleased]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.49.0...HEAD
[0.49.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.48.0...v0.49.0
[0.48.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.47.0...v0.48.0
[0.47.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.46.1...v0.47.0
[0.46.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.46.0...v0.46.1
[0.46.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.45.0...v0.46.0
[0.45.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.44.2...v0.45.0
[0.44.2]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.44.1...v0.44.2
[0.44.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.44.0...v0.44.1
[0.44.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.43.1...v0.44.0
[0.43.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.43.0...v0.43.1
[0.43.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.42.0...v0.43.0
[0.42.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.41.0...v0.42.0
[0.41.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.40.0...v0.41.0
[0.40.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.39.0...v0.40.0
[0.39.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.38.0...v0.39.0
[0.38.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.36.0...v0.38.0
[0.36.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.35.0...v0.36.0
[0.35.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.34.0...v0.35.0
[0.34.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.23.2...v0.24.0
[0.23.2]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.23.1...v0.23.2
[0.23.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.23.0...v0.23.1
[0.23.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.21.2...v0.22.0
[0.21.2]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.21.1...v0.21.2
[0.21.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.20.1...v0.21.0
[0.20.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.20.0...v0.20.1
[0.20.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hdf5-pure/hdf5-pure/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hdf5-pure/hdf5-pure/releases/tag/v0.6.0
[0.5.1]: https://github.com/hdf5-pure/hdf5-pure/releases/tag/v0.5.1
[0.5.0]: https://github.com/hdf5-pure/hdf5-pure/commit/1afca3c
