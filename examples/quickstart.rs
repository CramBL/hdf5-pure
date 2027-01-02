//! The shortest path through `hdf5-pure`: build a file in memory, then read it
//! back. No filesystem and no C library are involved.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example quickstart
//! ```

use hdf5_pure::{AttrValue, Error, File, FileBuilder};

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    // ---- Write ----------------------------------------------------------
    let mut builder = FileBuilder::new();

    // A dataset. The shape defaults to `[len]`, so `with_shape` is optional
    // for a flat 1-D array; it is shown here for clarity.
    builder
        .create_dataset("temperature")
        .with_data(&[22.5, 23.1, 21.8])
        .with_shape(&[3])
        .set_attr("unit", AttrValue::AsciiString("degC".into()));

    // An attribute on the root group.
    builder.set_attr("version", AttrValue::I64(2));

    // `finish` returns the file image as bytes; `write(path)` would instead
    // put them on disk. The in-memory form is what makes this WASM-friendly.
    let bytes = builder.finish()?;
    println!("wrote {} bytes", bytes.len());

    // ---- Read -----------------------------------------------------------
    let file = File::from_bytes(bytes)?;

    let ds = file.dataset("temperature")?;
    println!("shape: {:?}", ds.shape()?);
    println!("data:  {:?}", ds.read::<f64>()?);
    println!(
        "unit:  {:?}",
        ds.attr("unit")?.map(|attr| attr.value()).transpose()?
    );

    let root_version = file
        .root()
        .attr("version")?
        .map(|attr| attr.value())
        .transpose()?;
    println!("version: {root_version:?}");

    // The example doubles as a self-check.
    assert_eq!(ds.read::<f64>()?, vec![22.5, 23.1, 21.8]);
    assert_eq!(root_version, Some(AttrValue::I64(2)));
    println!("\nround-trip verified");
    Ok(())
}
