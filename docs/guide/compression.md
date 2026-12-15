This page covers the storage filters hdf5-pure can apply to a dataset: deflate, shuffle, scale-offset, LZF, and (behind a feature flag) ZFP. Filters shrink on-disk size while keeping the file readable by any standard HDF5 tool, because every filter here is either a built-in HDF5 filter or a registered third-party one.

A complete, runnable program lives at [`examples/compression.rs`](https://github.com/CramBL/hdf5-pure/blob/main/examples/compression.rs). Run it with:

```console
$ cargo run --example compression
```

It writes the same signal with several filter combinations, reports the resulting file sizes, and verifies that the lossless paths reproduce the input exactly.

## Filters require a chunked layout

Filters apply per chunk, so a dataset must use chunked storage before it can be compressed. Enable chunking with [`with_chunks`](crate::DatasetBuilder::with_chunks) and pass the chunk dimensions. Each compression method ([`with_deflate`](crate::DatasetBuilder::with_deflate), [`with_lzf`](crate::DatasetBuilder::with_lzf), [`with_scale_offset`](crate::DatasetBuilder::with_scale_offset), [`with_zfp`](crate::DatasetBuilder::with_zfp)) implies chunked storage if you have not already set it, but choosing the chunk shape explicitly is recommended since it determines the unit of compression and of partial reads.

```rust
# use hdf5_pure::DeflateLevel;
use hdf5_pure::FileBuilder;

let data: Vec<f64> = (0..10_000).map(|i| (f64::from(i) / 50.0).sin() * 1000.0).collect();

let mut builder = FileBuilder::new();
builder
    .create_dataset("signal")
    .with_f64_data(&data)
    .with_chunks(&[1000])
    .with_deflate(DeflateLevel::Six);
let bytes = builder.finish()?;
# assert!(bytes.len() < data.len() * 8);
# Ok::<(), hdf5_pure::Error>(())
```

See [Writing files](crate::_guide::writing) for the full dataset builder API. The chunk dimensions and the filters can also be set through [`DatasetCreateProperties`](crate::DatasetCreateProperties), a dataset creation property list, as an alternative to the builder methods this page uses.

## Deflate

[`with_deflate`](crate::DatasetBuilder::with_deflate) enables zlib (Deflate) compression with a [`DeflateLevel`](crate::DeflateLevel). The variants represent levels zero through nine. Numeric conversions from [`u8`] or [`u32`] return [`FormatError::InvalidDeflateLevel`](crate::FormatError::InvalidDeflateLevel) for values above nine.

```rust
# use hdf5_pure::DeflateLevel;
# use hdf5_pure::FileBuilder;
# let data: Vec<f64> = (0..1_000).map(f64::from).collect();
# let mut builder = FileBuilder::new();
builder
    .create_dataset("compressed")
    .with_f64_data(&data)
    .with_chunks(&[100])
    .with_deflate(DeflateLevel::Six);
# builder.finish()?;
# Ok::<(), hdf5_pure::Error>(())
```

By default the `deflate` feature is on (it is part of the crate's default features) and uses a pure-Rust backend. See [the `fast-deflate` feature](#fast-deflate-backend) below to swap in a faster backend.

## Shuffle

[`with_shuffle()`](crate::DatasetBuilder::with_shuffle) enables the shuffle filter, which reorders the bytes within each chunk so that bytes of like significance sit together. Shuffle does not compress on its own. It rearranges data so a following deflate pass usually compresses better. Chain it before [`with_deflate`](crate::DatasetBuilder::with_deflate):

```rust
# use hdf5_pure::DeflateLevel;
# use hdf5_pure::FileBuilder;
# let data: Vec<f64> = (0..1_000).map(f64::from).collect();
# let mut builder = FileBuilder::new();
builder
    .create_dataset("shuffled")
    .with_f64_data(&data)
    .with_chunks(&[100])
    .with_shuffle()
    .with_deflate(DeflateLevel::Six);
# builder.finish()?;
# Ok::<(), hdf5_pure::Error>(())
```

## LZF

[`with_lzf()`](crate::DatasetBuilder::with_lzf) enables the LZF filter (id 32000), the fast lossless compressor h5py registers and ships with. It trades compression ratio for speed relative to deflate, and it is the natural choice for files exchanged with h5py, which reads and writes LZF out of the box (the plain C library needs h5py's filter plugin). Like deflate, it pairs well with shuffle. Combining it with deflate on the same dataset is rejected, since stacking two byte compressors is never useful.

```rust
# use hdf5_pure::FileBuilder;
# let data: Vec<f64> = (0..1_000).map(f64::from).collect();
# let mut builder = FileBuilder::new();
builder
    .create_dataset("fast")
    .with_f64_data(&data)
    .with_chunks(&[100])
    .with_shuffle()
    .with_lzf();
# builder.finish()?;
# Ok::<(), hdf5_pure::Error>(())
```

## Scale-offset

Scale-offset (HDF5 filter id 6) stores each chunk's values as offsets from that chunk's minimum, packed into the fewest bits the chunk's range needs. It has two modes, selected by the [`ScaleOffset`](crate::ScaleOffset) enum passed to [`with_scale_offset`](crate::DatasetBuilder::with_scale_offset):

| Mode | Datatype | Loss |
|---|---|---|
| [`ScaleOffset::Integer(minbits)`](crate::ScaleOffset::Integer) | signed / unsigned integers | lossless for `0` or full datatype width, lossy for narrower explicit widths |
| [`ScaleOffset::FloatDScale(decimals)`](crate::ScaleOffset::FloatDScale) | `f32` / `f64` | lossy, to `decimals` decimal digits |

[`ScaleOffset::Integer(minbits)`](crate::ScaleOffset::Integer) is lossless when `minbits` is `0` or equals the datatype's bit width. Pass `0` so the encoder computes the minimum bit width from each chunk's non-fill range, which is the usual choice. Passing a value equal to the datatype's bit width stores each chunk unchanged in pass-through mode. Passing a value between `1` and one less than the datatype's bit width packs offsets into that bit width, truncating high bits of offsets that do not fit. The writer rejects values greater than the datatype's bit width.

```rust
# use hdf5_pure::FileBuilder;
# let counts: Vec<i32> = (0..10_000).map(|i| i % 97).collect();
# let mut builder = FileBuilder::new();
use hdf5_pure::ScaleOffset;

// Integer(0) is lossless: the encoder computes the bit width per chunk.
builder
    .create_dataset("counts")
    .with_i32_data(&counts)
    .with_chunks(&[1000])
    .with_scale_offset(ScaleOffset::Integer(0));
# let bytes = builder.finish()?;
# assert_eq!(hdf5_pure::File::from_bytes(bytes)?.dataset("counts")?.read_i32()?, counts);
# Ok::<(), hdf5_pure::Error>(())
```

[`ScaleOffset::FloatDScale(decimals)`](crate::ScaleOffset::FloatDScale) is lossy for float datasets: values are multiplied by `10^decimals`, rounded to integers, and then packed like integer mode, so the read-back is close but not exact within the retained digits. It may be followed by [`with_deflate`](crate::DatasetBuilder::with_deflate) for additional savings:

```rust
# use hdf5_pure::DeflateLevel;
# use hdf5_pure::{FileBuilder, ScaleOffset};
# let readings: Vec<f64> = (0..10_000).map(|i| f64::from(i) / 8.0).collect();
# let mut builder = FileBuilder::new();
// Float D-scale is lossy: values are rounded to N decimal digits before packing.
builder
    .create_dataset("readings")
    .with_f64_data(&readings)
    .with_chunks(&[1000])
    .with_scale_offset(ScaleOffset::FloatDScale(3)) // keep 3 decimal digits
    .with_deflate(DeflateLevel::Six);                               // may be followed by deflate
# builder.finish()?;
# Ok::<(), hdf5_pure::Error>(())
```

The filter records the dataset's fill value, and an element equal to it is stored as a reserved code, so a chunk that is mostly fill packs to the width of what is left. libhdf5 (and h5py) records one on *every* scale-offset dataset, since an untouched fill value still counts as defined, and this crate does the same: [`with_fill_value`](crate::DatasetBuilder::with_fill_value) is carried into the filter's parameters, and a dataset without one records the library default of zero. Reserving that code costs one bit per element on a chunk whose values span an exact power of two, which is what the reference pays for it too. In the lossy float D-scale mode an element counts as a fill value when it lands within one decimal quantum of it, so a value that close decodes as the fill value.

Both forms are read and written, so appending to or repacking a dataset whose filter has no fill value keeps it that way.

**Mode must match the datatype.** The datatype class, sign, and byte order are derived from the dataset's datatype when the file is written, so the mode must match the data: integer mode on the `with_i*` and `with_u*` data, float mode on [`with_f32_data`](crate::DatasetBuilder::with_f32_data) and [`with_f64_data`](crate::DatasetBuilder::with_f64_data) data. A mismatch makes [`finish`](crate::FileBuilder::finish) / [`write`](crate::FileBuilder::write) return a [`FormatError`](crate::FormatError). Scale-offset is mutually exclusive with ZFP and with shuffle, but may be followed by [`with_deflate`](crate::DatasetBuilder::with_deflate) or [`with_lzf`](crate::DatasetBuilder::with_lzf).

## Filter chaining

Filters compose. Shuffle is meant to be chained before deflate, and scale-offset may be followed by deflate. The builder methods return `&mut Self`, so chain them in order:

```rust
# use hdf5_pure::DeflateLevel;
# use hdf5_pure::{FileBuilder, ScaleOffset};
# let data: Vec<f64> = (0..10_000).map(|i| f64::from(i) / 8.0).collect();
# let mut builder = FileBuilder::new();
// shuffle then deflate
builder
    .create_dataset("a")
    .with_f64_data(&data)
    .with_chunks(&[1000])
    .with_shuffle()
    .with_deflate(DeflateLevel::Six);

// scale-offset then deflate
builder
    .create_dataset("b")
    .with_f64_data(&data)
    .with_chunks(&[1000])
    .with_scale_offset(ScaleOffset::FloatDScale(2))
    .with_deflate(DeflateLevel::Six);
# builder.finish()?;
# Ok::<(), hdf5_pure::Error>(())
```

### Combinations that are rejected

The filter pipeline rejects conflicting filter combinations when [`finish`](crate::FileBuilder::finish), [`finish_to`](crate::FileBuilder::finish_to), or [`write`](crate::FileBuilder::write) serializes the dataset, returning [`FormatError::FilterError`](crate::FormatError::FilterError). Supported pairs include scale-offset followed by Deflate or LZF. The table below lists the rejected pairs:

| Requested with | Rejected |
| --- | --- |
| [`with_zfp`](crate::DatasetBuilder::with_zfp) | [`with_shuffle`](crate::DatasetBuilder::with_shuffle), [`with_scale_offset`](crate::DatasetBuilder::with_scale_offset), [`with_deflate`](crate::DatasetBuilder::with_deflate), [`with_lzf`](crate::DatasetBuilder::with_lzf) |
| [`with_scale_offset`](crate::DatasetBuilder::with_scale_offset) | [`with_shuffle`](crate::DatasetBuilder::with_shuffle), [`with_zfp`](crate::DatasetBuilder::with_zfp) |
| [`with_lzf`](crate::DatasetBuilder::with_lzf) | [`with_deflate`](crate::DatasetBuilder::with_deflate) |

Deflate and LZF are both general-purpose byte compressors. Combining them on the same dataset is rejected with [`FormatError::FilterError`](crate::FormatError::FilterError).

```rust
# use hdf5_pure::{Error, FileBuilder, FormatError, ScaleOffset};
# let mut builder = FileBuilder::new();
builder
    .create_dataset("contradiction")
    .with_f64_data(&[1.0, 2.0, 3.0])
    .with_chunks(&[3])
    .with_shuffle()
    .with_scale_offset(ScaleOffset::FloatDScale(2));

let err = builder.finish().unwrap_err();
let Error::Format(FormatError::FilterError(reason)) = &err else {
    panic!("expected FilterError, got {err:?}");
};
assert_eq!(reason, "shuffle and scale-offset cannot be combined on one dataset");
```

## Reads are transparent

Decompression is automatic. Whatever filters a dataset was written with, the same `read_*` call returns the decoded values. There is nothing to configure on the read side, and lossless paths reproduce the input exactly.

```rust
# use hdf5_pure::DeflateLevel;
# use hdf5_pure::FileBuilder;
# let data: Vec<f64> = (0..10_000).map(|i| (f64::from(i) / 50.0).sin() * 1000.0).collect();
# let mut builder = FileBuilder::new();
# builder
#     .create_dataset("signal")
#     .with_f64_data(&data)
#     .with_chunks(&[1000])
#     .with_deflate(DeflateLevel::Six);
# let bytes = builder.finish()?;
use hdf5_pure::File;

let back = File::from_bytes(bytes)?.dataset("signal")?.read_f64()?;
assert_eq!(back, data);
# Ok::<(), hdf5_pure::Error>(())
```

## Portability

Deflate, shuffle, and scale-offset are all built-in HDF5 filters, so files hdf5-pure writes with them stay readable by the reference HDF5 C library, h5py, and MATLAB, and files those tools produce with the same filters are readable by hdf5-pure. LZF is a filter h5py registers, and the C library has no built-in for it: h5py reads it natively, while the plain C library and MATLAB need h5py's filter plugin. This crate's LZF crosscheck decodes h5py's own streams and checks the filter pipeline hdf5-pure writes against the one h5py records. The compressed stream itself is not byte-compared, since LZF has many valid encodings of the same data, so the script that regenerates the h5py LZF fixtures reads hdf5-pure's output back through h5py. The [portability guide](crate::_guide::portability) has the broader interoperability picture and what each direction covers.

## ZFP

ZFP support is gated behind the `zfp` Cargo feature. Enable it in `Cargo.toml`:

```toml
[dependencies]
hdf5-pure = { version = "0.47.0", features = ["zfp"] }
```

Or, for the runnable example, `cargo run --example compression --features zfp` if you extend it to exercise ZFP.

[`with_zfp`](crate::DatasetBuilder::with_zfp) enables fixed-rate ZFP compression with a
[`ZfpRate`](crate::ZfpRate), measured in compressed bits per scalar. Convert a numeric request
with `ZfpRate::try_from` before passing it to the builder. The constructor accepts finite,
positive rates through 64.

```rust
# #[cfg(feature = "zfp")] {
# use hdf5_pure::FileBuilder;
use hdf5_pure::ZfpRate;
# let (ny, nx) = (32u64, 64u64);
# let data: Vec<f32> = (0..2048u16).map(f32::from).collect();
# let mut builder = FileBuilder::new();
builder
    .create_dataset("temperature")
    .with_f32_data(&data)
    .with_shape(&[ny, nx])
    .with_chunks(&[ny, nx])
    .with_zfp(ZfpRate::try_from(16.0)?); // 16 bits per value
# builder.finish()?;
# }
# Ok::<(), hdf5_pure::Error>(())
```

The supported slice is:

- Scalar types: `f32`, `f64`, `i32`, `i64`
- Ranks: 1D, 2D, 3D, 4D
- Mode: fixed-rate (`rate` bits per value)

The writer resolves the rate against the dataset's datatype and chunk dimensions.
The maximum is 32 bits per scalar for `f32` and `i32`, or 64 for `f64` and `i64`. An excessive
rate returns [`FormatError::InvalidZfpRateForScalar`](crate::FormatError::InvalidZfpRateForScalar).
The encoder uses the integral part of `rate * 4^rank` as the bit budget per block. A zero budget
returns [`FormatError::InvalidZfpBitBudget`](crate::FormatError::InvalidZfpBitBudget). A positive
budget can be too small for floating-point block headers, depending on the data. Compression
reports that failure through [`FormatError::FilterError`](crate::FormatError::FilterError).

[`finish`](crate::FileBuilder::finish) and [`write`](crate::FileBuilder::write) return
[`FormatError::UnsupportedZfp`](crate::FormatError::UnsupportedZfp) for unsupported scalar types
or chunk geometry. Combining ZFP with shuffle, scale-offset, deflate, or LZF on the same dataset
returns a filter error. Files written with ZFP are compatible with the H5Z-ZFP plugin, filter
ID 32013, including `h5py` with `hdf5plugin` installed.

## `fast-deflate` backend

The `fast-deflate` feature enables Deflate compression through `flate2` with the native zlib-ng backend without pulling in `miniz_oxide` when `deflate` is disabled. When both `deflate` and `fast-deflate` are enabled, `fast-deflate` takes precedence. Add `std` alongside `fast-deflate` when default features are disabled if you also use filesystem or `std::io` APIs. [Cargo features](crate#cargo-features) has the full feature matrix.
