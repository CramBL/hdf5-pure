use hdf5_pure_core::DatatypeByteOrder;

use super::super::*;

#[test]
fn repack_preserves_big_endian_time_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let src = dir.join("hdf5_pure_repack_time_src.h5");
    let dst = dir.join("hdf5_pure_repack_time_dst.h5");

    let dt = Datatype::Time(TimeType::new(4, DatatypeByteOrder::BigEndian, 32).unwrap());
    let raw: Vec<u8> = vec![
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03,
    ];
    {
        let mut b = FileBuilder::new();
        b.create_dataset("t")
            .with_raw_data(dt.clone(), raw.clone(), 3)
            .with_shape(&[3]);
        b.write(&src).unwrap();
    }

    repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = File::open(&dst).unwrap();
    let ds = f.dataset("t").unwrap();
    assert_eq!(
        ds.datatype().unwrap(),
        dt,
        "time datatype incl. byte order must survive repack"
    );
    assert_eq!(
        ds.read_raw().unwrap(),
        raw,
        "time element bytes must be preserved"
    );

    std::fs::remove_file(&src).ok();
    std::fs::remove_file(&dst).ok();
}
