This page covers building HDF5 files with [`FileBuilder`](crate::FileBuilder): creating datasets from typed Rust slices, attaching attributes, and serializing the result either to memory or to disk. It is the foundation for everything else you write to a file.

A complete, self-checking version of this workflow lives in [`examples/quickstart.rs`](https://github.com/hdf5-pure/hdf5-pure/blob/master/examples/quickstart.rs). Run it with:

```console
$ cargo run --example quickstart
```

## The `FileBuilder` workflow

A file is assembled with [`FileBuilder`](crate::FileBuilder). You start one with [`FileBuilder::new()`](crate::FileBuilder::new), add datasets and groups, attach attributes, and finally serialize. [`create_dataset(name)`](crate::FileBuilder::create_dataset) returns a [`DatasetBuilder`](crate::DatasetBuilder) whose typed setters supply both the data and (by default) the shape:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
use hdf5_pure::{FileBuilder, AttrValue};

let mut builder = FileBuilder::new();

builder
    .create_dataset("temperature")
    .with_data(&[22.5, 23.1, 21.8])
    .set_attr("unit", AttrValue::AsciiString("degC".into()));

builder.set_attr("version", AttrValue::I64(2));

builder.write(&path)?;
# assert!(hdf5_pure::is_hdf5(&path)?);
# Ok::<(), hdf5_pure::Error>(())
```

[`create_dataset`](crate::FileBuilder::create_dataset) returns a `&mut DatasetBuilder`, so the typed setters chain. The builder owns the dataset until the file is serialized: a dataset needs no "commit" step of its own.

## Typed data setters and shape

[`DatasetBuilder::with_data`](crate::DatasetBuilder::with_data) sets both the element datatype and the data for any [`H5Element`](crate::H5Element) slice. The shape defaults to `[len]`, the one-dimensional shape matching the slice length, so [`with_shape`](crate::DatasetBuilder::with_shape) is optional for flat 1-D data and only needed when you want a different rank:

```rust
use hdf5_pure::FileBuilder;

let mut builder = FileBuilder::new();

// 1-D: shape defaults to [6].
builder.create_dataset("flat").with_data(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

// 2-D: same six values laid out row-major as [2, 3].
builder
    .create_dataset("grid")
    .with_data(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    .with_shape(&[2, 3]);
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.dataset("flat")?.shape()?, vec![6]);
# assert_eq!(file.dataset("grid")?.shape()?, vec![2, 3]);
# Ok::<(), hdf5_pure::Error>(())
```

The element type of a dataset comes from the setter and element type you pass:

| Method | HDF5 type |
|---|---|
| [`with_data`](crate::DatasetBuilder::with_data) (`f64`, `f32`) | IEEE 64-bit or 32-bit float |
| [`with_data`](crate::DatasetBuilder::with_data) (`i8`, `i16`, `i32`, `i64`) | Signed integers (8/16/32/64-bit) |
| [`with_data`](crate::DatasetBuilder::with_data) (`u8`, `u16`, `u32`, `u64`) | Unsigned integers (8/16/32/64-bit) |
| [`with_data`](crate::DatasetBuilder::with_data) (`[u8; N]`, [`FixedAscii`](crate::FixedAscii)) | Fixed byte arrays or null-padded ASCII strings |
| [`with_ascii_strings`](crate::DatasetBuilder::with_ascii_strings) / [`with_strings`](crate::DatasetBuilder::with_strings) | Fixed-width strings, ASCII or UTF-8 |

This is the common subset. Compound, enumeration, array, complex, and object-reference datatypes have their own setters, one class at a time, in the [compound and complex types](crate::_guide::compound_types) guide.

Data is stored row-major (C order), which is what HDF5 uses on disk. When you provide a multi-dimensional [`with_shape`](crate::DatasetBuilder::with_shape), the flat slice is interpreted in row-major order.

## Generic writing over the element type

[`with_data(&[T])`](crate::DatasetBuilder::with_data) infers the datatype from `T`, which must
implement the sealed [`H5Element`](crate::H5Element) trait. Supported elements include numeric
scalars, fixed byte arrays, and [`FixedAscii`](crate::FixedAscii) strings:

```rust
use hdf5_pure::{FileBuilder, H5Element};

fn store<T: H5Element>(fb: &mut FileBuilder, name: &str, values: &[T]) {
    fb.create_dataset(name).with_data(values);
}

let mut fb = FileBuilder::new();
store(&mut fb, "counts", &[1u32, 2, 3]);
# let file = hdf5_pure::File::from_bytes(fb.finish()?)?;
# assert_eq!(file.dataset("counts")?.read::<u32>()?, vec![1, 2, 3]);
# Ok::<(), hdf5_pure::Error>(())
```

The full [`with_data`](crate::DatasetBuilder::with_data) / [`read::<T>()`](crate::Dataset::read) round trip and the types implementing [`H5Element`](crate::H5Element) are in the [generic I/O](crate::_guide::generic_io) guide.

## Strings

[`with_ascii_strings(&[&str])`](crate::DatasetBuilder::with_ascii_strings) writes a fixed-width string dataset, sizing the datatype to the longest value and zero-padding the rest. [`with_strings`](crate::DatasetBuilder::with_strings) writes the same dataset under a UTF-8 charset, where [`with_ascii_strings`](crate::DatasetBuilder::with_ascii_strings) writes ASCII. Both defer [`FormatError::FixedStringTooLong`](crate::FormatError::FixedStringTooLong) until file finalization or editor staging if any string exceeds `u32::MAX` bytes.

```rust
use hdf5_pure::FileBuilder;

let mut fb = FileBuilder::new();
fb.create_dataset("station")
    .with_ascii_strings(&["north", "s", "east"]);
# let file = hdf5_pure::File::from_bytes(fb.finish()?)?;
# assert_eq!(file.dataset("station")?.read_string()?, vec!["north", "s", "east"]);
# Ok::<(), hdf5_pure::Error>(())
```

[`with_ascii_strings_sized(&[&str], width)`](crate::DatasetBuilder::with_ascii_strings_sized) and [`with_strings_sized`](crate::DatasetBuilder::with_strings_sized) take the width from the caller, where the two above derive it from the values. Reach for those when the values in hand are not all the values the dataset will hold: a dataset can be extended, and a width taken from the first batch leaves a later, longer string with nowhere to go. Both defer validation errors until file finalization or editor staging unless a later data setter replaces them. A value that does not fit the declared width is rejected with [`FormatError::FixedStringTooLong`](crate::FormatError::FixedStringTooLong), never stored as a truncated prefix, and a width of zero is rejected with [`FormatError::ZeroFixedStringWidth`](crate::FormatError::ZeroFixedStringWidth), since no HDF5 string datatype may be zero bytes wide.

[`with_ascii_strings`](crate::DatasetBuilder::with_ascii_strings), [`AsciiString`](crate::AttrValue::AsciiString), and [`AsciiStringArray`](crate::AttrValue::AsciiStringArray) use ASCII and `NULLPAD`. They derive the element width from the longest string, with a minimum of one byte, and zero-pad shorter strings. An explicitly sized dataset can use a different width. Dataset and attribute dataspaces may also differ.

For strings that should not share a width at all, [`with_vlen_strings`](crate::DatasetBuilder::with_vlen_strings) writes a variable-length dataset whose payloads live in the file's global heap. [`with_vlen_ascii_strings`](crate::DatasetBuilder::with_vlen_ascii_strings) writes it under the ASCII character set and, like [`with_ascii_strings`](crate::DatasetBuilder::with_ascii_strings), does not check that the text is ASCII. Either kind reads back through [`Dataset::read_string`](crate::Dataset::read_string), which dispatches on the datatype and trims the padding for you. The [variable-length strings](crate::_guide::vlen_strings) guide has the read side in full.

Other paddings (`NULLTERM`, `SPACEPAD`, as `H5T_C_S1` and `H5T_FORTRAN_S1` carry) are left to [`with_raw_data`](crate::DatasetBuilder::with_raw_data) with a hand-built [`Datatype::String`](crate::Datatype::String).

## Attributes

Attributes attach metadata to a dataset or to a group. On a dataset, [`set_attr`](crate::DatasetBuilder::set_attr) is part of the builder chain. On the file root or a group, [`FileBuilder::set_attr`](crate::FileBuilder::set_attr) and [`GroupBuilder::set_attr`](crate::GroupBuilder::set_attr) return `&mut Self` for chaining:

```rust
use hdf5_pure::{FileBuilder, AttrValue};

let mut builder = FileBuilder::new();

builder
    .create_dataset("temperature")
    .with_data(&[22.5, 23.1, 21.8])
    .set_attr("unit", AttrValue::AsciiString("degC".into()));

// Root-group attribute.
builder.set_attr("version", AttrValue::I64(2));
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.root().attr("version")?.unwrap().value()?, AttrValue::I64(2));
# Ok::<(), hdf5_pure::Error>(())
```

Attribute values are [`AttrValue`](crate::AttrValue) variants ([`F64`](crate::AttrValue::F64), [`I64`](crate::AttrValue::I64), [`AsciiString`](crate::AttrValue::AsciiString), and others). The full set of variants and their HDF5 encodings is in the [groups and attributes](crate::_guide::groups_attributes) guide.

## Groups

[`create_group(name)`](crate::FileBuilder::create_group) creates and attaches a group and returns a mutable [`GroupBuilder`](crate::GroupBuilder) you populate the same way as the root:

```rust
use hdf5_pure::{FileBuilder, AttrValue};

let mut builder = FileBuilder::new();

let grp = builder.create_group("sensors");
grp.create_dataset("pressure").with_data(&[101.3_f32, 101.5]);
grp.set_attr("location", AttrValue::AsciiString("lab_a".into()));
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.dataset("sensors/pressure")?.read::<f32>()?, vec![101.3, 101.5]);
# Ok::<(), hdf5_pure::Error>(())
```

[`FileBuilder::create_group_with`](crate::FileBuilder::create_group_with) and [`GroupBuilder::create_group_with`](crate::GroupBuilder::create_group_with) configure and attach a group in one call and return `&mut Self` for chaining. Nested hierarchies and group attributes are the subject of the [groups and attributes](crate::_guide::groups_attributes) guide.

Link creation order is untracked by default. Set [`CreationOrder::Tracked`](crate::CreationOrder::Tracked) or [`CreationOrder::Indexed`](crate::CreationOrder::Indexed) for the root group with [`FileBuilder::with_root_group_link_creation_order`](crate::FileBuilder::with_root_group_link_creation_order) or [`FileCreateProperties::with_root_group_link_creation_order`](crate::FileCreateProperties::with_root_group_link_creation_order), and for a nested group with [`GroupBuilder::with_link_creation_order`](crate::GroupBuilder::with_link_creation_order) when creating a file or [`StagedGroup::with_link_creation_order`](crate::StagedGroup::with_link_creation_order) when editing in place. When tracking is enabled, the writer assigns zero-based creation-order values in the order datasets, committed datatypes, and groups are attached to that group:

```rust
use hdf5_pure::{CreationOrder, File, FileBuilder, FileCreateProperties};

let mut builder = FileBuilder::new();
builder.with_create_properties(
    FileCreateProperties::new()
        .with_root_group_link_creation_order(CreationOrder::Indexed),
);
builder.create_dataset("second").with_data(&[2]);
builder.create_group_with("sensors", |group| {
    group.with_link_creation_order(CreationOrder::Tracked);
    group.create_dataset("pressure").with_data(&[101.3_f32, 101.5]);
});

let file = File::from_bytes(builder.finish()?)?;
assert_eq!(file.dataset("sensors/pressure")?.read::<f32>()?, vec![101.3, 101.5]);
# Ok::<(), hdf5_pure::Error>(())
```

## Committed (named) datatypes

[`commit_datatype`](crate::FileBuilder::commit_datatype) writes a datatype as an object of its own, as `H5Tcommit` does. Datasets and attributes then *name* it, so one encoding of the type serves them all:

```rust
use hdf5_pure::{AttrValue, Datatype, FileBuilder};

let mut builder = FileBuilder::new();
builder.commit_datatype("reading_t", Datatype::i32());

builder
    .create_dataset("readings")
    .with_data(&[3, 1, 4])
    .with_committed_datatype("reading_t")
    .set_attr_committed("baseline", AttrValue::I32(0), "reading_t");
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.root().named_datatypes()?, vec!["reading_t"]);
# assert_eq!(file.dataset("readings")?.read::<i32>()?, vec![3, 1, 4]);
# Ok::<(), hdf5_pure::Error>(())
```

`h5dump` reports such a dataset as `DATATYPE "/reading_t"`, and every object that refers to the type shares the one object. This is what netCDF-4 writes for a user-defined type, and what `h5py` writes for `create_dataset(..., dtype=f["reading_t"])`.

[`GroupBuilder::commit_datatype`](crate::GroupBuilder::commit_datatype) commits a type inside a group, which a dataset refers to by path, as in [`with_committed_datatype("sensors/reading_t")`](crate::DatasetBuilder::with_committed_datatype). A leading `/` is accepted.

Writing returns [`FormatError::UnknownCommittedDatatype`](crate::FormatError::UnknownCommittedDatatype) if the path does not identify a committed datatype. It returns [`FormatError::CommittedDatatypeMismatch`](crate::FormatError::CommittedDatatypeMismatch) if the referring dataset or attribute declares a different datatype. The comparison includes the serialized datatype encoding.

Committed datatypes survive [`repack`](crate::repack()), and [`Group::commit_datatype`](crate::Group::commit_datatype) and [`StagedGroup::commit_datatype`](crate::StagedGroup::commit_datatype) add committed datatypes to an existing file in place. [`Group::set_attr_committed`](crate::Group::set_attr_committed), [`StagedGroup::set_attr_committed`](crate::StagedGroup::set_attr_committed), and [`Dataset::set_attr_committed`](crate::Dataset::set_attr_committed) stage attributes that reference existing or same-commit committed datatypes, and [`Group::create_dataset`](crate::Group::create_dataset) and [`StagedGroup::create_dataset`](crate::StagedGroup::create_dataset) accept [`DatasetBuilder::with_committed_datatype`](crate::DatasetBuilder::with_committed_datatype) and [`DatasetBuilder::set_attr_committed`](crate::DatasetBuilder::set_attr_committed) when creating datasets in place, while [`Dataset::write_staged`](crate::Dataset::write_staged) rejects them on overwrites. Read committed datatypes back with [`Group::named_datatypes`](crate::Group::named_datatypes) and [`Group::named_datatype`](crate::Group::named_datatype), and inspect their reference count with [`Group::named_datatype_references`](crate::Group::named_datatype_references). A name that reaches anything else, a dataset included, is [`Error::NotANamedDatatype`](crate::Error::NotANamedDatatype).

## Empty and zero-dimension datasets

To create a dataset without elements, pass an empty slice to [`with_data`](crate::DatasetBuilder::with_data) and a zero-element shape to [`with_shape`](crate::DatasetBuilder::with_shape). For a datatype known only at run time, pass it to [`with_raw_data`](crate::DatasetBuilder::with_raw_data) with an empty buffer and an element count of 0:

```rust
use hdf5_pure::{Datatype, FileBuilder};

let mut builder = FileBuilder::new();

builder
    .create_dataset("placeholder")
    .with_data::<f64>(&[])
    .with_shape(&[0, 3]);

let datatype = Datatype::i32();
builder
    .create_dataset("runtime")
    .with_raw_data(datatype, Vec::new(), 0)
    .with_shape(&[0]);
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.dataset("placeholder")?.shape()?, vec![0, 3]);
# assert_eq!(file.dataset("runtime")?.datatype()?, Datatype::i32());
# Ok::<(), hdf5_pure::Error>(())
```

An empty dataset may also be **chunked and resizable**, which is how you declare a dataset up front and grow it later with [`Dataset::append_staged`](crate::Dataset::append_staged), as [Editing files](crate::_guide::editing#appending-to-an-unlimited-dataset) shows:

```rust
use hdf5_pure::{FileBuilder, MaxExtent};

let mut builder = FileBuilder::new();

builder
    .create_dataset("stream")
    .with_data::<f64>(&[])
    .with_shape(&[0])
    .with_maxshape(&[MaxExtent::unlimited()])
    .with_chunks(&[512]);
# let file = hdf5_pure::File::from_bytes(builder.finish()?)?;
# assert_eq!(file.dataset("stream")?.chunk_shape()?, Some(vec![512]));
# Ok::<(), hdf5_pure::Error>(())
```

[`with_chunks`](crate::DatasetBuilder::with_chunks) is required here: auto-chunking derives the chunk from the shape, and a zero-element shape has nothing to derive from. A dataset staged without it is rejected with [`FormatError::InvalidChunkGeometry`](crate::FormatError::InvalidChunkGeometry).

The shape and the data have to agree on the element count. The writer returns [`FormatError::LogicalShapeDataMismatch`](crate::FormatError::LogicalShapeDataMismatch) if a zero-element shape has element data, or if a shape with elements has an empty slice. A zero-dimension (scalar) shape has one element.

To declare a datatype and a shape without any data, use [`with_unallocated_storage`](crate::DatasetBuilder::with_unallocated_storage). For a zero-element chunked dataset with one unlimited dimension it differs from an empty slice: it also leaves the chunk index unallocated until the first nonempty append.

## Dataset creation properties

A dataset's creation properties set how it is stored: its chunk dimensions, its filters, whether its partial edge chunks are filtered, and its fill settings. [`DatasetCreateProperties`](crate::DatasetCreateProperties) holds them apart from the dataset's data and shape, like an HDF5 dataset creation property list, and [`with_create_properties`](crate::DatasetBuilder::with_create_properties) applies them to a dataset:

```rust
use hdf5_pure::{DatasetCreateProperties, File, FileBuilder, FillTime};

let properties = DatasetCreateProperties::new()
    .with_chunks(&[4])
    .with_fill_value(-1_i32)
    .with_fill_time(FillTime::Alloc);

let mut builder = FileBuilder::new();
builder
    .create_dataset("counts")
    .with_data(&[3, 1, 4, 1, 5, 9, 2, 6])
    .with_create_properties(properties);

let file = File::from_bytes(builder.finish()?)?;
assert_eq!(file.dataset("counts")?.fill_value::<i32>()?, Some(-1));
# Ok::<(), hdf5_pure::Error>(())
```

The builder methods such as [`with_chunks`](crate::DatasetBuilder::with_chunks) and [`with_deflate`](crate::DatasetBuilder::with_deflate) set the same properties one at a time, apart from the filtering of partial edge chunks, and a dataset written either way has the same bytes. [`with_create_properties`](crate::DatasetBuilder::with_create_properties) describes how the two combine on one dataset, and the reference for [`DatasetCreateProperties`](crate::DatasetCreateProperties) lists the HDF5 dataset creation properties it supports and the ones it does not.

## Serializing: `finish()` vs `write(path)`

When the file is fully assembled, choose how to materialize it:

| Method | Returns | Use when |
|---|---|---|
| [`finish()`](crate::FileBuilder::finish) | `Result<Vec<u8>, Error>` | You want the file image in memory (WASM-friendly, no filesystem) |
| [`write(path)`](crate::FileBuilder::write) | `Result<(), Error>` | You want the file written to disk |
| [`finish_to(w)`](crate::FileBuilder::finish_to) | `Result<(), Error>` | You want the file on any `io::Write`: a socket, a pipe, a compressing wrapper |

```rust
use hdf5_pure::FileBuilder;

let mut builder = FileBuilder::new();
builder.create_dataset("x").with_data(&[1.0, 2.0]);

// In memory: no filesystem touched, just the serialized bytes. `write(path)`
// and `finish_to(w)` consume the same builder and emit the same bytes.
let bytes: Vec<u8> = builder.finish()?;
# assert!(hdf5_pure::is_hdf5_bytes(&bytes));
# Ok::<(), hdf5_pure::Error>(())
```

The in-memory `Vec<u8>` is exactly the bytes that [`write`](crate::FileBuilder::write) would put on disk, so it round-trips through [`File::from_bytes`](crate::File::from_bytes). This is what makes writing usable in environments without a filesystem.

All three produce the same file. [`finish`](crate::FileBuilder::finish) is the only one that holds it: [`write`](crate::FileBuilder::write) and [`finish_to`](crate::FileBuilder::finish_to) assemble it front-to-back onto their destination, never seeking, so peak memory does not include the output. [`write`](crate::FileBuilder::write) opens its destination itself: it locks the file and truncates it before the first byte, and a failure partway through leaves a partial file. A file that a [`File::open`](crate::File::open) reader or an editor holds stays unchanged, and `write` returns [`Error::FileLocked`](crate::Error::FileLocked). See [writing without buffering](crate::_guide::streaming#writing-without-buffering) for what that makes possible.

[`FileBuilder`](crate::FileBuilder) and [`finish`](crate::FileBuilder::finish) work in `no_std` builds with `alloc`, returning the file image in memory without touching a filesystem. [`finish_to`](crate::FileBuilder::finish_to) and [`write`](crate::FileBuilder::write) require the `std` feature (enabled by default), writing those same bytes to an `io::Write` sink or a filesystem path.

## Next steps

- [Reading files](crate::_guide::reading) loads what you wrote back, including from the in-memory bytes.
- Chunking, deflate, shuffle, LZF, and scale-offset filters are in the [compression](crate::_guide::compression) guide.
- The [portability guide](crate::_guide::portability) walks through how the reference HDF5 C library, h5py, and MATLAB read these files.
