//! MATLAB class names stored in the `MATLAB_class` attribute.

use alloc::string::String;

use crate::error::MatError;

/// A MATLAB class stored in a `MATLAB_class` attribute.
///
/// Covers MATLAB's built-in numeric, character, logical, struct, and cell classes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatClass {
    /// A heterogeneous cell array (`"cell"`), stored as HDF5 object references.
    Cell,
    /// A UTF-16 character array (`"char"`), stored as `uint16` code units.
    Char,
    /// An IEEE 754 64-bit floating-point array (`"double"`).
    Double,
    /// A signed 8-bit integer array (`"int8"`).
    Int8,
    /// A signed 16-bit integer array (`"int16"`).
    Int16,
    /// A signed 32-bit integer array (`"int32"`).
    Int32,
    /// A signed 64-bit integer array (`"int64"`).
    Int64,
    /// A boolean array (`"logical"`), stored as `uint8`.
    Logical,
    /// An IEEE 754 32-bit floating-point array (`"single"`).
    Single,
    /// A structure (`"struct"`), stored as an HDF5 group with a `MATLAB_fields` attribute.
    Struct,
    /// An unsigned 8-bit integer array (`"uint8"`).
    UInt8,
    /// An unsigned 16-bit integer array (`"uint16"`).
    UInt16,
    /// An unsigned 32-bit integer array (`"uint32"`).
    UInt32,
    /// An unsigned 64-bit integer array (`"uint64"`).
    UInt64,
}

impl MatClass {
    /// Parses a `MATLAB_class` attribute value.
    ///
    /// Trims trailing NUL bytes and whitespace before matching.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::UnknownClass`] if `value` does not match a supported MATLAB class.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_mat::MatClass;
    ///
    /// assert_eq!(MatClass::parse("double\0\0")?, MatClass::Double);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    pub fn parse(value: &str) -> Result<Self, MatError> {
        let trimmed = trim_null_padding(value);
        Ok(match trimmed {
            "cell" => Self::Cell,
            "char" => Self::Char,
            "double" => Self::Double,
            "int8" => Self::Int8,
            "int16" => Self::Int16,
            "int32" => Self::Int32,
            "int64" => Self::Int64,
            "logical" => Self::Logical,
            "single" => Self::Single,
            "struct" => Self::Struct,
            "uint8" => Self::UInt8,
            "uint16" => Self::UInt16,
            "uint32" => Self::UInt32,
            "uint64" => Self::UInt64,
            other => return Err(MatError::UnknownClass(String::from(other))),
        })
    }

    /// Returns the exact string stored in the `MATLAB_class` attribute.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cell => "cell",
            Self::Char => "char",
            Self::Double => "double",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Logical => "logical",
            Self::Single => "single",
            Self::Struct => "struct",
            Self::UInt8 => "uint8",
            Self::UInt16 => "uint16",
            Self::UInt32 => "uint32",
            Self::UInt64 => "uint64",
        }
    }

    /// Returns the size in bytes of one fixed-width element, or `None` for container classes.
    ///
    /// Returns `Some` for numeric classes, [`MatClass::Char`] (2 bytes per UTF-16 code unit), and
    /// [`MatClass::Logical`] (1 byte), and `None` for [`MatClass::Struct`] and [`MatClass::Cell`].
    pub const fn elem_size(self) -> Option<usize> {
        Some(match self {
            Self::Double | Self::Int64 | Self::UInt64 => 8,
            Self::Single | Self::Int32 | Self::UInt32 => 4,
            Self::Int16 | Self::UInt16 | Self::Char => 2,
            Self::Int8 | Self::UInt8 | Self::Logical => 1,
            Self::Struct | Self::Cell => return None,
        })
    }
}

fn trim_null_padding(value: &str) -> &str {
    value.trim_end_matches('\0').trim_end()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::cell(MatClass::Cell, "cell", None)]
    #[case::char(MatClass::Char, "char", Some(2))]
    #[case::double(MatClass::Double, "double", Some(8))]
    #[case::int8(MatClass::Int8, "int8", Some(1))]
    #[case::int16(MatClass::Int16, "int16", Some(2))]
    #[case::int32(MatClass::Int32, "int32", Some(4))]
    #[case::int64(MatClass::Int64, "int64", Some(8))]
    #[case::logical(MatClass::Logical, "logical", Some(1))]
    #[case::single(MatClass::Single, "single", Some(4))]
    #[case::struct_class(MatClass::Struct, "struct", None)]
    #[case::uint8(MatClass::UInt8, "uint8", Some(1))]
    #[case::uint16(MatClass::UInt16, "uint16", Some(2))]
    #[case::uint32(MatClass::UInt32, "uint32", Some(4))]
    #[case::uint64(MatClass::UInt64, "uint64", Some(8))]
    fn roundtrip_and_element_size_match_matlab_class(
        #[case] class: MatClass,
        #[case] expected_str: &str,
        #[case] expected_elem_size: Option<usize>,
    ) {
        assert_eq!(class.as_str(), expected_str);
        assert_eq!(MatClass::parse(expected_str).unwrap(), class);
        assert_eq!(class.elem_size(), expected_elem_size);
    }

    #[test]
    fn parse_trims_trailing_null_and_whitespace() {
        assert_eq!(MatClass::parse("double\0\0\0").unwrap(), MatClass::Double);
        assert_eq!(MatClass::parse("char  \0").unwrap(), MatClass::Char);
    }

    #[test]
    fn parse_rejects_unknown_class() {
        let err = MatClass::parse("datetime").unwrap_err();
        let MatError::UnknownClass(class_name) = err else {
            panic!("expected UnknownClass, got {err:?}");
        };
        assert_eq!(class_name, "datetime");
    }
}
