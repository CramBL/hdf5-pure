//! Building a nested group hierarchy with attributes of several types, then
//! walking it back: listing child groups and datasets and reading attributes.
//!
//! Run with:
//!
//! ```bash
//! cargo run --example groups_and_attributes
//! ```

#![expect(
    clippy::std_instead_of_alloc,
    reason = "users copy the examples into programs that use `std`"
)]

use std::collections::BTreeMap;

use hdf5_pure::{AttrValue, Error, File, FileBuilder};

#[expect(
    clippy::panic_in_result_fn,
    reason = "the example checks its own output"
)]
fn main() -> Result<(), Error> {
    let mut builder = FileBuilder::new();

    // Root-level metadata. Attributes come in many flavors; a representative
    // spread is shown here.
    builder.set_attr("title", AttrValue::String("experiment 7".into()));
    builder.set_attr("run", AttrValue::I64(7));
    builder.set_attr("calibration", AttrValue::F64Array(vec![0.1, 0.2, 0.3]));

    // A group with its own datasets and attributes.
    let mut sensors = builder.create_group("sensors");
    sensors.set_attr("location", AttrValue::AsciiString("lab_a".into()));
    sensors.set_attr("channels", AttrValue::I64Array(vec![0, 1, 2]));
    sensors
        .create_dataset("pressure")
        .with_data(&[101.3_f32, 101.5, 101.4]);
    sensors
        .create_dataset("humidity")
        .with_data(&[40.0_f32, 41.5]);

    // A nested sub-group. Build it, finish it, and attach it to its parent.
    let mut imu = sensors.create_group("imu");
    imu.set_attr("model", AttrValue::String("MPU-9250".into()));
    imu.create_dataset("accel").with_data(&[0.0, 0.0, 9.81]);
    sensors.add_group(imu.finish());

    builder.add_group(sensors.finish());

    let file = File::from_bytes(builder.finish()?)?;

    // ---- Walk the hierarchy --------------------------------------------
    let root = file.root();
    println!("root attributes:");
    print_attrs(&root.attrs()?);

    let sensors = file.group("sensors")?;
    println!("\n/sensors");
    println!("  child groups:   {:?}", sorted(sensors.groups()?));
    println!("  datasets:       {:?}", sorted(sensors.datasets()?));
    println!("  attributes:");
    print_attrs_indented(&sensors.attrs()?, "    ");

    // Datasets are addressable by full path from the file, or by name from
    // their parent group.
    let accel = file.dataset("sensors/imu/accel")?;
    println!("\n/sensors/imu/accel = {:?}", accel.read::<f64>()?);

    assert_eq!(sorted(sensors.datasets()?), ["humidity", "pressure"]);
    assert_eq!(sensors.groups()?, ["imu"]);
    assert_eq!(accel.read::<f64>()?, vec![0.0, 0.0, 9.81]);
    println!("\nhierarchy verified");
    Ok(())
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

fn print_attrs(attrs: &BTreeMap<String, AttrValue>) {
    print_attrs_indented(attrs, "  ");
}

fn print_attrs_indented(attrs: &BTreeMap<String, AttrValue>, indent: &str) {
    for (name, value) in attrs {
        println!("{indent}{name} = {value:?}");
    }
}
