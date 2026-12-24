use alloc::boxed::Box;
use alloc::vec::Vec;

use super::definition::Datatype;
use super::stored_size;
use crate::{FormatError, OffsetWidth};

/// A fixed-size array datatype with a base datatype and positive dimension extents.
///
/// The rank is between 1 and 255, every dimension extent is positive, and the total element
/// size fits in a [`u32`].
///
/// Class 10 of the datatype message is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArrayType {
    base_type: Box<Datatype>,
    dimensions: Vec<u32>,
}

impl ArrayType {
    /// Constructs a fixed-size array datatype from its base datatype and dimension extents.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidArrayRank`] if `dimensions` is empty,
    /// [`FormatError::ValueTooLargeForRepresentation`] if `dimensions` has more than [`u8::MAX`]
    /// axes, [`FormatError::ZeroSizedDatatype`] if any dimension extent is zero, or
    /// [`FormatError::LengthTooLarge`] if the total element size exceeds [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{ArrayType, Datatype, FixedPointType, FormatError};
    ///
    /// let array = ArrayType::new(FixedPointType::i32().into(), vec![2, 3])?;
    /// assert_eq!(array.dimensions(), &[2, 3]);
    /// assert_eq!(Datatype::from(array).fixed_size().unwrap().get(), 24);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn new(base_type: Datatype, dimensions: Vec<u32>) -> Result<Self, FormatError> {
        if dimensions.is_empty() {
            return Err(FormatError::InvalidArrayRank { rank: 0 });
        }
        if u8::try_from(dimensions.len()).is_err() {
            return Err(FormatError::ValueTooLargeForRepresentation {
                value: dimensions.len() as u64,
                target: "8 bits",
            });
        }
        if dimensions.contains(&0) {
            return Err(FormatError::ZeroSizedDatatype { class: ARRAY_CLASS });
        }
        let base_size = base_type.stored_size(OffsetWidth::Two)?;
        let _ = stored_size::array_type_size(base_size.get(), &dimensions)?;
        Ok(Self {
            base_type: Box::new(base_type),
            dimensions,
        })
    }

    /// Returns the datatype of each element in the array.
    #[must_use]
    pub fn base_type(&self) -> &Datatype {
        &self.base_type
    }

    /// Returns the extent of each array axis.
    #[must_use]
    pub fn dimensions(&self) -> &[u32] {
        &self.dimensions
    }
}

// "The Datatype Message" of the format specification, version 4.0, defines class 10 as Array.
const ARRAY_CLASS: u8 = 10;
