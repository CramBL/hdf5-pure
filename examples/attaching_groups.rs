use hdf5_pure::AttrValue;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;

fn main() -> Result<(), Error> {
    let mut builder = FileBuilder::new();
    builder.create_group_with("run", |run| {
        run.set_attr("version", AttrValue::I32(1));
        run.create_dataset("time").with_data(&[0.0, 1.0]);
        run.create_group_with("sensor", |sensor| {
            sensor.create_dataset("values").with_data(&[12, 15]);
        });
    });
    let file = File::from_bytes(builder.finish()?)?;
    println!("{:?}", file.dataset("run/sensor/values")?.read::<i32>()?);
    for attr in file.group("run")?.attrs()? {
        let attr = attr?;
        println!("{} = {:?}", attr.name(), attr.value()?);
    }
    Ok(())
}
