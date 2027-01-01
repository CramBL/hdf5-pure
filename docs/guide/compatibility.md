# HDF5 compatibility

This page lists HDF5 features supported by `hdf5-pure`.

The tables cover file-format compatibility and HDF5 behavior. Unlisted features have not been audited for this page.

| Status | Meaning |
|:---:|---|
| ✅ | Supported |
| 🟡 | Partially supported. See the detail column. |
| ❌ | Unsupported |
| ⬆️ | Not emitted. Output uses another supported encoding. |

## Core HDF5 compatibility

### Groups

| Storage | Read | Create | Modify | Detail |
|---|:---:|:---:|:---:|---|
| Version 1 symbol table | ✅ | ⬆️ | 🟡 | Link edits require a single hard link and convert storage to compact or dense link storage. Conversion rejects links whose complete serialized Link message exceeds 65,535 bytes (`u16::MAX`). |
| Compact link storage | ✅ | ✅ | ✅ | |
| Dense link storage | ✅ | 🟡 | 🟡 | Edits: unfiltered managed heaps with seven-byte IDs. Encoded links up to 4096 bytes. |
| Link creation-order tracking | ✅ | ✅ | ✅ | Tracked and indexed policies. Preserved across compact/dense transitions. |
| Link phase-change thresholds | ✅ | ✅ | ✅ | Default 8/6. |

### Link resolution

| Link | Resolve | Detail |
|---|:---:|---|
| Hard link | ✅ | |
| Soft link | ✅ | |
| External link | ❌ | |

### Object copying

| Feature | Status | Detail |
|---|:---:|---|
| Copy within a file | 🟡 | [Copy API](https://docs.rs/hdf5-pure/latest/hdf5_pure/struct.File.html#method.copy). Excludes version-1 object headers, dense-link groups, and version-2 B-tree, sparse, or empty chunked sources. |
| Copy between files | 🟡 | [Cross-file copy API](https://docs.rs/hdf5-pure/latest/hdf5_pure/struct.File.html#method.copy_from). Same exclusions as same-file copy, plus variable-length or reference datasets and attributes, and shared header messages. |
| Preserve soft/external link targets | ✅ | Copy and repack. |
| Preserve hard-link aliases/cycles | ❌ | Copy and repack. |

### Attributes

| Feature | Read | Create | Modify | Detail |
|---|:---:|:---:|:---:|---|
| Compact storage | ✅ | ✅ | ✅ | |
| Dense storage | ✅ | ✅ | ✅ | Deletion and attribute edits may leave heap storage allocated. |
| Attribute creation-order tracking | ✅ | ❌ | ✅ | |
| Attribute phase-change thresholds | ✅ | ❌ | ✅ | Existing thresholds are preserved. |
| Null dataspace | ✅ | ❌ | ❌ | Reading returns an empty value. |
| Variable-length strings | ✅ | ✅ | ✅ | |

### Dataspaces

| Feature | Read | Write | Detail |
|---|:---:|:---:|---|
| Scalar dataspace | ✅ | ✅ | |
| Simple dataspace | ✅ | ✅ | |
| Zero-length dimension | ✅ | ✅ | |
| Maximum dimensions | ✅ | ✅ | |
| Unlimited dimension | ✅ | ✅ | |
| Multiple unlimited dimensions | ✅ | ❌ | |
| Null dataspace | ✅ | ❌ | |

### Dataset layouts

`Inspect` means that the layout metadata can be read without reading dataset values.

| Layout | Inspect | Read data | Write | Detail |
|---|:---:|:---:|:---:|---|
| Compact | ✅ | ✅ | ⬆️ | Output uses contiguous or chunked storage. |
| Contiguous | ✅ | ✅ | ✅ | |
| Chunked | ✅ | ✅ | ✅ | |
| Unallocated contiguous/chunked | ✅ | ✅ | ✅ | Fill-value reads. |
| Virtual | ✅ | ❌ | ❌ | |
| External raw storage | ✅ | ❌ | ❌ | |

### Dataset selections

| Selection | Read | Write | Detail |
|---|:---:|:---:|---|
| Whole dataset | ✅ | ✅ | Overwrites require the existing shape and datatype. |
| Leading-dimension rows | ✅ | ❌ | Checks bounds against the current extent without clamping. Deprecated typed row readers clamp. |
| Unit-stride multidimensional region | ✅ | ❌ | |
| Strided multidimensional region | ✅ | ❌ | |
| Repeated-block selection | ❌ | ❌ | |
| Point selection | ❌ | ❌ | |

### Dataset extension

| Feature | Status | Detail |
|---|:---:|---|
| Dataset geometry | 🟡 | Rank-one and chunked, with a finite or unlimited maximum. |
| Staged append | ✅ | Single Chunk, Fixed Array, Extensible Array, or version 1 B-tree indexes. A version 1 B-tree requires a chunk-aligned length, or an overwrite in the same commit. Multiple hard links require an object header whose chunk 0 has room for a continuation message. |
| In-place append | ✅ | Unlimited Extensible Array or finite Single Chunk and Fixed Array indexes, allocated or unallocated. |
| Buffered append | 🟡 | Same geometry as in-place append. No SWMR. |
| Filtered append | ✅ | Re-encodable pipelines only. |
| Non-chunk-aligned lossless filtered append | ✅ | |
| Lossy filtered partial-chunk append | ✅ | Opt-in with `LossyTailReencoding::Allow`. |
| Unfiltered partial tails with lossy filters | ✅ | `PartialEdgeFiltering::Skip`. |
| Multiple unlimited dimensions | ❌ | |

### Chunk semantics

| Feature | Read | Configure | Detail |
|---|:---:|:---:|---|
| Unallocated chunks | ✅ | ✅ | |
| Sparse chunk grids | ✅ | ✅ | |
| Partial edge chunks | ✅ | ✅ | |
| Per-chunk filter masks | ✅ | ✅ | Positional skip bits. Preserved for unchanged chunks and verbatim copy/repack. |
| `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS` | ✅ | ✅ | |
| Fill value | ✅ | ✅ | |
| `H5D_FILL_TIME_NEVER` | ✅ | ✅ | |

### Filters

`Verbatim repack` means that encoded chunk bytes can be copied without decoding the filter.

| Filter | Decode | Encode | Verbatim repack | Detail |
|---|:---:|:---:|:---:|---|
| Deflate | ✅ | ✅ | ✅ | Requires the `deflate` or `fast-deflate` feature. |
| Shuffle | ✅ | ✅ | ✅ | |
| Fletcher32 | ✅ | ✅ | ✅ | |
| SZIP | ❌ | ❌ | ✅ | |
| Scale-offset, integer | ✅ | ✅ | ✅ | |
| Scale-offset, floating-point D-scale | ✅ | ✅ | ✅ | |
| LZF | ✅ | ✅ | ✅ | |
| ZFP | 🟡 | 🟡 | ✅ | Requires the `zfp` feature. Fixed-rate `f32`, `f64`, `i32`, and `i64` are supported for ranks 1 through 4. |
| Unknown filter | ❌ | ❌ | ✅ | |

| Chunk allocation | Repack | Detail |
|---|:---:|---|
| Fully allocated | ✅ | Verbatim copy for types without VLEN or object references. |
| Partially allocated | 🟡 | Lossless re-encoding only. |
| Unallocated | ✅ | Filter metadata preserved, even for unsupported filters. |

### Datatypes

| Datatype class | Read | Write | Detail |
|---|:---:|:---:|---|
| Fixed-point | ✅ | ✅ | Numeric conversion: element sizes up to 64 bits. |
| Floating-point | ✅ | ✅ | Numeric conversion: IEEE 754 binary32 and binary64 only. |
| Time | ✅ | ✅ | |
| Fixed-length string | ✅ | ✅ | |
| Variable-length string | ✅ | ✅ | |
| Bit field | ✅ | ✅ | |
| Opaque | ✅ | ✅ | |
| Compound | ✅ | ✅ | |
| Enumeration | ✅ | ✅ | |
| Variable-length sequence | ✅ | 🟡 | General sequence writing requires repack. |
| Array | ✅ | ✅ | |
| Object reference | ✅ | ✅ | 8-byte object references. |
| Dataset-region reference | ❌ | ❌ | |
| Native complex (class 11) | 🟡 | 🟡 | Homogeneous rectangular form. Metadata inspection and raw dataset access only. |

#### Fixed-point layouts

| Feature | Read | Write |
|---|:---:|:---:|
| Signed integers | ✅ | ✅ |
| Unsigned integers | ✅ | ✅ |
| Little-endian byte order | ✅ | ✅ |
| Big-endian byte order | ✅ | ✅ |
| Sub-byte precision | ✅ | ✅ |
| Nonzero bit offset | ✅ | ✅ |

#### Floating-point layouts

| Feature | Read | Write | Detail |
|---|:---:|:---:|---|
| IEEE 754 binary32 | ✅ | ✅ | |
| IEEE 754 binary64 | ✅ | ✅ | |
| Little-endian byte order | ✅ | ✅ | |
| Big-endian byte order | ✅ | ✅ | |
| Arbitrary HDF5 floating-point layouts | 🟡 | 🟡 | Raw access only. No numeric conversion. |

#### Native complex datatypes

`Datatype::Complex` represents the homogeneous rectangular form introduced in HDF5 2.0.
Dataset and attribute inspection preserve the floating-point component layout and byte order.
The parser returns a structured format error for other complex forms.

Dataset raw reads and writes preserve both components. Scalar numeric readers return
`TypeMismatch`. Fixed-size datasets and attributes can be repacked, including complex types
nested in arrays or compounds. Raw append requires little-endian components. Repacking
variable-length complex attributes returns `RepackUnsupported`.

The MATLAB complex helpers use the class-6 compound `{real, imag}` convention.

### Compound datatypes

| Feature | Read | Write | Repack | Detail |
|---|:---:|:---:|:---:|---|
| Explicit member offsets | ✅ | ✅ | ✅ | |
| Padding between members | ✅ | ✅ | ✅ | |
| Nested compound types | ✅ | ✅ | ✅ | |
| Array members | ✅ | ✅ | ✅ | |
| Variable-length members | ✅ | ❌ | 🟡 | Lossless, re-encodable filters. Object references impose additional restrictions. |
| Object-reference members | ✅ | ❌ | 🟡 | For allocated storage, repack supports contiguous and compact layouts, and rejects chunked, filtered, and resizable layouts. |

### Strings

| Feature | Read | Write | Detail |
|---|:---:|:---:|---|
| Fixed-length ASCII | ✅ | ✅ | |
| Fixed-length UTF-8 | ✅ | ✅ | |
| Variable-length ASCII | ✅ | ✅ | |
| Variable-length UTF-8 | ✅ | ✅ | |
| Null-padded fixed strings | ✅ | ✅ | |
| Null-terminated fixed strings | ✅ | ✅ | Writing requires raw datatype and data APIs. |
| Space-padded fixed strings | ✅ | ✅ | Writing requires raw datatype and data APIs. |

## Extended HDF5 compatibility

### Enumeration datatypes

| Feature | Read | Write |
|---|:---:|:---:|
| Signed integer base | ✅ | ✅ |
| Unsigned integer base | ✅ | ✅ |
| Arbitrary integer base width up to 64 bits | ✅ | ✅ |

### Committed datatypes

| Feature | Read | Create | Modify | Repack | Detail |
|---|:---:|:---:|:---:|:---:|---|
| Named datatype object | ✅ | ✅ | ✅ | ✅ | |
| Dataset using a committed datatype | ✅ | ✅ | 🟡 | ✅ | Creates, deletes, overwrites, and stages appends on datasets using a committed datatype. Overwrites cannot assign a committed datatype, and immediate appends reject them. |
| Attribute using a committed datatype | ✅ | ✅ | ✅ | ✅ | |

### References

| Feature | Read | Write | Dereference |
|---|:---:|:---:|:---:|
| 8-byte object reference | ✅ | ✅ | ✅ |
| Dataset-region reference | ❌ | ❌ | ❌ |
| Object reference wider than 8 bytes | ❌ | ❌ | ❌ |

### Variable-length data

| Feature | Read | Write | Repack | Detail |
|---|:---:|:---:|:---:|---|
| Variable-length UTF-8 string | ✅ | ✅ | ✅ | |
| Variable-length ASCII string | ✅ | ✅ | ✅ | |
| Chunked variable-length string | ✅ | ✅ | ✅ | |
| Filtered variable-length string | ✅ | ✅ | ✅ | |
| Resizable variable-length string | ✅ | ✅ | ✅ | |
| Variable-length sequence | ✅ | ❌ | 🟡 | Lossless, re-encodable filters. No VLEN or reference base types. |
| Variable-length member in a compound type | ✅ | ❌ | 🟡 | Lossless, re-encodable filters. Object references impose additional restrictions. |

### Datatype conversion

| Feature | Status | Detail |
|---|:---:|---|
| Integer to integer | ✅ | |
| Integer to floating-point | ✅ | |
| Floating-point to integer | ✅ | |
| Floating-point to floating-point | ✅ | |
| Enumeration through integer base type | ✅ | |
| Soft numeric clamping | ✅ | Matches `libhdf5` numeric read conversion. |
| User-registered conversion function | ❌ | |
| Conversion exception callback | ❌ | |
| Hard conversion registration | ❌ | |
| Soft conversion registration | ❌ | |

## Advanced HDF5 compatibility

### SWMR

| Feature | Status | Detail |
|---|:---:|---|
| SWMR reader | 🟡 | Supports refreshing reads for the append-oriented subset. |
| SWMR writer | 🟡 | v3 superblock. Unfiltered rank-one Extensible Array datasets. Chunk-aligned length and appends. |

### File-space management

| Feature | Read | Configure | Detail |
|---|:---:|:---:|---|
| `H5F_FSPACE_STRATEGY_FSM_AGGR` | ✅ | ✅ | Aggregation is unavailable in SWMR sessions. |
| `H5F_FSPACE_STRATEGY_PAGE` | ✅ | ✅ | Without persistence: staged edits only, with supported attribute storage. Object references, page buffering, and space reuse are unsupported. |
| `H5F_FSPACE_STRATEGY_AGGR` | ✅ | ✅ | Deleted object storage remains unavailable for reuse. |
| `H5F_FSPACE_STRATEGY_NONE` | ✅ | ✅ | Freed storage remains allocated. |
| Aggregators | ✅ | ✅ | `FsmAggr` and `Aggr` only. Disabled in SWMR under `FsmAggr`. |
| Persistent free-space managers | ✅ | ✅ | |
| Free-space threshold | ✅ | ✅ | Page tails are tracked regardless of threshold. |
| File-space page size | ✅ | ✅ | Writing and editing require a size from 512 bytes to 1 GiB. |
| Persisted free-space reuse | ✅ | ✅ | |

| Feature | Status | Detail |
|---|:---:|---|
| Dataset/group storage reclamation after deletion | ✅ | Commit-wide final-link reclamation when counts and allocation ownership are established. Admission follows the file-space policy. |
| Free-tail truncation | ✅ | `FsmAggr` and persistent `Page`. Follows allocation/page boundaries and retains space needed for commit metadata. |

## HDF5 file-format compatibility

### File structure

| Feature | Read | Emit | Detail |
|---|:---:|:---:|---|
| User block | ✅ | ✅ | |
| Superblock v0 | ✅ | ⬆️ | New files use v2 or v3. |
| Superblock v1 | ✅ | ⬆️ | New files use v2 or v3. |
| Superblock v2 | ✅ | ✅ | |
| Superblock v3 | ✅ | ✅ | |
| Object header v1 | ✅ | ⬆️ | New object headers use v2. |
| Object header v2 | ✅ | ✅ | |
| Object-header continuation blocks | ✅ | ✅ | |
| Shared object-header messages | ✅ | ⬆️ | Edits that invalidate shared-message tables are rejected. |
| File Space Info v0 | ✅ | ⬆️ | New messages use v1. |
| File Space Info v1 | ✅ | ✅ | |
| Metadata checksums | ✅ | ✅ | |
| Independent address/length widths: 2, 4, or 8 bytes | ✅ | ✅ | |

Shared object-header messages are supported for datatypes, dataspaces, fill values, filter pipelines, and attributes.

### Chunk indexes

| Index | Read data | Emit | Enumerate | Detail |
|---|:---:|:---:|:---:|---|
| Version 1 B-tree | ✅ | ⬆️ | ✅ | Rewritten with a version 4 chunk index. |
| Single chunk | ✅ | ✅ | ✅ | |
| Implicit | ✅ | ⬆️ | ✅ | Rewritten with another version 4 chunk index. |
| Fixed array | ✅ | ✅ | ✅ | |
| Extensible array | ✅ | ✅ | ✅ | |
| Version 2 B-tree | ✅ | ❌ | ✅ | Index mutation is unsupported. |

`Enumerate` refers to `Dataset::chunks()`.

### Fractal heaps

| Feature | Read | Emit | Detail |
|---|:---:|:---:|---|
| Managed objects | ✅ | ✅ | |
| Huge objects | ✅ | ✅ | Emitted for dense attributes. |
| Tiny objects | ✅ | ⬆️ | Output uses managed objects. |
| Filtered managed blocks and huge objects | ✅ | ❌ | Reading requires the decoder for the heap's filter pipeline. See the [filters table](#filters). |

### Unknown metadata

| Feature | Read-only | Read-write | Repack | Detail |
|---|:---:|:---:|:---:|---|
| Unknown optional object-header message | ✅ | 🟡 | 🟡 | Write and repack support depends on the message flags. |
| Unknown message mandatory for readers | ❌ | ❌ | ❌ | |
| Unknown message mandatory for writers only | ✅ | ❌ | ✅ | Default repack omits the message from the output file. `RepackOptions::reject_unknown_messages_only_a_writer_must_understand` configures repack to reject the file. |
