//! Reading and writing datasets generically over the element type with
//! `DatasetBuilder::with_data` and `Dataset::read`.
//!
//! [`H5Element`] supports numeric scalars, fixed byte arrays, and
//! [`FixedAscii`](hdf5_pure::FixedAscii) strings. Numeric conversions can lose precision.
//! Byte arrays and ASCII strings require compatible datatypes and matching element widths.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example generic_io
//! ```

use hdf5_pure::{Error, File, FileBuilder, H5Element};

/// Copies elements into a dataset with the datatype inferred from `T`.
fn store<T: H5Element>(builder: &mut FileBuilder, name: &str, values: &[T]) {
    builder.create_dataset(name).with_data(values);
}

/// Reads elements using the conversions and compatibility rules of [`Dataset::read`](hdf5_pure::Dataset::read).
///
/// # Errors
///
/// Returns the errors described by [`Dataset::read`](hdf5_pure::Dataset::read).
///
/// # Panics
///
/// Panics under the conditions described by [`Dataset::read`](hdf5_pure::Dataset::read).
fn load<T: H5Element>(file: &File, name: &str) -> Result<Vec<T>, Error> {
    file.dataset(name)?.read::<T>()
}

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    let mut builder = FileBuilder::new();
    store(&mut builder, "u32s", &[1u32, 2, 3]);
    store(&mut builder, "i16s", &[-1i16, 0, 7]);
    store(&mut builder, "f64s", &[1.5f64, 2.5, 3.5]);

    let file = File::from_bytes(builder.finish()?)?;

    // The element type is usually inferred from the binding...
    let counts: Vec<u32> = load(&file, "u32s")?;
    let offsets: Vec<i16> = load(&file, "i16s")?;
    // ...or named with turbofish.
    let readings = file.dataset("f64s")?.read::<f64>()?;

    println!("u32s: {counts:?}");
    println!("i16s: {offsets:?}");
    println!("f64s: {readings:?}");

    assert_eq!(counts, vec![1, 2, 3]);
    assert_eq!(offsets, vec![-1, 0, 7]);
    assert_eq!(readings, vec![1.5, 2.5, 3.5]);

    // Cross-type coercion: an i16 dataset read as f64 widens without losing
    // precision.
    let widened: Vec<f64> = load(&file, "i16s")?;
    assert_eq!(widened, vec![-1.0, 0.0, 7.0]);
    println!("\ngeneric round-trip verified (including i16 -> f64 widening)");
    Ok(())
}
