//! Compound array observations through the dataset API.
//!
//! # Examples
//!
//! ```
//! use hdf5_pure_core::DatatypeByteOrder;
//! use hdf5_pure_engine::File;
//! use test_util_hdf5::legacy_compound;
//!
//! let file = File::from_bytes(test_util::legacy_compound::file())?;
//! legacy_compound::assert_contents(&file, DatatypeByteOrder::LittleEndian);
//! # Ok::<(), hdf5_pure_engine::Error>(())
//! ```

use hdf5_pure_core::ArrayType;
use hdf5_pure_core::CompoundType;
use hdf5_pure_core::CompoundTypeBuilder;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::H5Compound;
use hdf5_pure_core::H5CompoundField;
use hdf5_pure_engine::File;

/// Asserts `data` has one compound element with the complete `arr` array and its values.
///
/// # Panics
///
/// Panics if metadata, payload bytes, or decoded values differ from the fixture, or if scalar
/// field decoding accepts the array member.
pub fn assert_contents(file: &File, order: DatatypeByteOrder) {
    let dataset = file.dataset("data").unwrap();
    let datatype = dataset.datatype().unwrap();
    assert_eq!(datatype, array_compound(order));
    assert_eq!(datatype.fixed_size().unwrap().get(), 16);
    let Datatype::Compound(compound) = &datatype else {
        panic!("expected compound, got {datatype:?}");
    };
    let members = compound.members();
    assert_eq!(members[0].datatype().fixed_size().unwrap().get(), 16);
    assert_eq!(dataset.shape().unwrap(), [1]);
    let raw = dataset.read_raw().unwrap();
    let expected: Vec<_> = [11i32, 22, 33, 44]
        .into_iter()
        .flat_map(|value| match order {
            DatatypeByteOrder::LittleEndian => value.to_le_bytes(),
            DatatypeByteOrder::BigEndian => value.to_be_bytes(),
            DatatypeByteOrder::Vax => panic!("fixture requires integer byte order"),
        })
        .collect();
    assert_eq!(raw, expected);
    assert_eq!(
        dataset.read_compound::<ArrayRecord>().unwrap(),
        [ArrayRecord([11, 22, 33, 44])]
    );
    assert_eq!(
        i32::field_decoder(members[0].datatype()).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::new()),
    );
}

#[derive(Debug, PartialEq)]
struct ArrayRecord([i32; 4]);

struct ArrayRecordDecoder {
    values: <[i32; 4] as H5CompoundField>::Decoder,
}

impl H5Compound for ArrayRecord {
    type Decoder = ArrayRecordDecoder;

    fn datatype() -> Result<CompoundType, FormatError> {
        Ok(array_compound_type(DatatypeByteOrder::LittleEndian))
    }

    fn decoder(datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
        let [member] = datatype.members() else {
            return Err(FormatError::CompoundFieldMissing("arr".into()));
        };
        if member.byte_offset() != 0 || datatype.size().get() != 16 {
            return Err(FormatError::CompoundFieldTypeMismatch("arr".into()));
        }
        let values = <[i32; 4] as H5CompoundField>::field_decoder(member.datatype())?;
        Ok(ArrayRecordDecoder { values })
    }

    fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
        self.0.encode_field(output)
    }

    fn decode(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
        Ok(Self(<[i32; 4] as H5CompoundField>::decode_field(
            &decoder.values,
            bytes,
        )?))
    }
}

fn array_compound(order: DatatypeByteOrder) -> Datatype {
    array_compound_type(order).into()
}

fn array_compound_type(order: DatatypeByteOrder) -> CompoundType {
    CompoundTypeBuilder::with_size(const { core::num::NonZeroU32::new(16).unwrap() })
        .field(
            "arr",
            0,
            Datatype::Array(
                ArrayType::new(
                    Datatype::FixedPoint(FixedPointType::new(4, order, true, 0, 32).unwrap()),
                    vec![4],
                )
                .unwrap(),
            ),
        )
        .build()
        .unwrap()
}
