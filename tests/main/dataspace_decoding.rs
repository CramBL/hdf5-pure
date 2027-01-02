use hdf5_pure::{AttrValue, File};
use test_util::attribute::Attribute;
use test_util::datatype;
use test_util::datatype::leaf;
use test_util::image::Image;
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util::{data_layout, dataspace};

#[test]
fn dataset_shape_and_attribute_read_version_one_dataspace_permutation_indices() {
    let mut dataset_space = dataspace::v1(2, dataspace::Flags::PERMUTATION, &[3, 5], None);
    dataset_space.extend_from_slice(&1u64.to_le_bytes());
    dataset_space.extend_from_slice(&0u64.to_le_bytes());

    let mut attribute_space = dataspace::v1(1, dataspace::Flags::PERMUTATION, &[2], None);
    attribute_space.extend_from_slice(&7u64.to_le_bytes());

    let attribute_values = [11.0f64, 13.0];
    let attribute = Attribute::new(
        "values",
        &datatype::f64_le(),
        &attribute_space,
        &attribute_values
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .build();

    let payload: Vec<_> = (0_u8..15).collect();
    let image = Image::starting_with(&vec![0; Superblock::new(Widths::EIGHT).build().len()]);
    let bytes = image.build_with_dataset(
        "value",
        [
            Message::new(MessageType::DATASPACE, &dataset_space),
            Message::new(
                MessageType::DATATYPE,
                &leaf::unsigned_byte(leaf::Version::One),
            ),
            Message::new(MessageType::DATA_LAYOUT, &data_layout::compact(&payload)),
            Message::new(MessageType::ATTRIBUTE, &attribute),
        ],
    );

    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("value").unwrap();
    assert_eq!(dataset.shape().unwrap(), [3, 5]);
    assert_eq!(dataset.read_raw().unwrap(), payload);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["values"],
        AttrValue::F64Array(vec![11.0, 13.0])
    );
}
