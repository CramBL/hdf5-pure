//! Top-level MAT v7.3 `serde` deserialization entry points and HDF5 dataset reader.
//!
//! Reads the HDF5 root group, decodes MATLAB classes, struct arrays, cell arrays, complex
//! compounds, and MCOS opaque objects into [`MatValue`], and passes the root struct to
//! [`MatValueDeserializer`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
#[cfg(feature = "fs")]
use std::path::Path;

use hdf5_pure_core::{
    AttrValue, Datatype, FormatError, NumericKind, ReferenceKind, VariableLengthType,
};
use hdf5_pure_engine::{Dataset, Error as Hdf5Error, File, Group, Object};
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::{self as file_io, FileError, LockMode};
use serde::de::DeserializeOwned;

use super::mcos_reader::{self, ClassId, Mcos, NameIndex, ObjectId, PropValue};
use super::value_de::MatValueDeserializer;
use crate::class::MatClass;
use crate::error::MatError;
use crate::string_object::MCOS_MAGIC_NUMBER;
use crate::utf16;
use crate::value::{ComplexTag, ComplexVec, MatValue, NumVec, ScalarNum, ScalarTag};

/// Deserializes a MAT v7.3 file from `bytes` into `T`.
///
/// Root variables in the MAT file deserialize as fields of a struct or entries of a string-keyed
/// map. Internal HDF5 groups and datasets whose names start with `#` (such as `#refs#` and
/// `#subsystem#`) are skipped as root variables.
///
/// A number deserializes into an integer type only if the type holds its exact value. For `u8`,
/// a `double` of `3.0` gives 3, while `2.5`, `300`, and NaN return an error. Deserializing into
/// `f32` or `f64` rounds a number that the type cannot represent exactly. Where `serde` buffers a
/// value before converting it, as for `#[serde(flatten)]` and for untagged and internally tagged
/// enums, an integer type rejects a floating-point number, even a whole one.
///
/// # Errors
///
/// Returns [`MatError::Hdf5`] if `bytes` cannot be parsed as an HDF5 file or reading a dataset
/// fails. Returns [`MatError::Format`] if nesting exceeds the recursion limit or a stored
/// dimension exceeds `usize`, [`MatError::UnknownClass`] for an unrecognized `MATLAB_class`,
/// [`MatError::UnsupportedMatlabClass`] for an unsupported legacy object encoding,
/// [`MatError::StructArrayFieldShape`] if struct-array fields have mismatched dimensions,
/// [`MatError::Utf16Decode`] for invalid UTF-16 text, [`MatError::UnsupportedType`] if `T`
/// requests an unsupported enum representation, or [`MatError::Custom`] for malformed MAT
/// metadata, a number that its integer type in `T` cannot hold, or `serde` deserialization errors.
///
/// # Examples
///
/// ```
/// use hdf5_pure_mat::{from_bytes, to_bytes};
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Debug, Deserialize, PartialEq, Serialize)]
/// struct Sample {
///     gain: f64,
///     values: Vec<i32>,
/// }
///
/// let sample = Sample {
///     gain: 2.5,
///     values: vec![1, 2, 3],
/// };
/// let bytes = to_bytes(&sample)?;
/// let decoded: Sample = from_bytes(&bytes)?;
/// assert_eq!(decoded, sample);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
pub fn from_bytes<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, MatError> {
    from_owned_bytes(bytes.to_vec())
}

/// Reads and deserializes a MAT v7.3 file at `path` into `T`.
///
/// Reads the file at `path` into memory and deserializes it the same way as [`from_bytes`].
///
/// Holds a shared OS lock on the file while it reads it, and reads without one on a filesystem
/// without locks. The `HDF5_USE_FILE_LOCKING` environment variable overrides this, as
/// [`FileLocking`](hdf5_pure_engine::FileLocking) describes.
///
/// # Errors
///
/// Returns [`MatError::Io`] if opening or reading `path` fails, or if locking it fails while
/// `HDF5_USE_FILE_LOCKING` enables locking. Returns [`MatError::Hdf5`] with
/// [`Error::FileLocked`](hdf5_pure_engine::Error::FileLocked) if another handle holds an exclusive
/// lock on the file, such as that of a file open for editing. Returns the same HDF5, format, and
/// deserialization errors as [`from_bytes`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_mat::{from_file, to_file};
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Debug, Deserialize, PartialEq, Serialize)]
/// struct Sample {
///     gain: f64,
/// }
///
/// # let dir = tempfile::tempdir()?;
/// let path = dir.path().join("sample.mat");
/// let sample = Sample { gain: 2.5 };
/// to_file(&sample, &path)?;
///
/// let decoded: Sample = from_file(&path)?;
/// assert_eq!(decoded, sample);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
#[cfg(feature = "fs")]
pub fn from_file<T: DeserializeOwned, P: AsRef<Path>>(path: P) -> Result<T, MatError> {
    let bytes =
        file_io::read_file(path.as_ref(), LockMode::BestEffort).map_err(|error| match error {
            FileError::Io(error) => MatError::Io(error),
            error @ (FileError::SameAsSource(_) | FileError::WouldBlock(_)) => {
                MatError::Hdf5(error.into())
            }
        })?;
    from_owned_bytes(bytes)
}

fn from_owned_bytes<T: DeserializeOwned>(bytes: Vec<u8>) -> Result<T, MatError> {
    let fields = read_file(bytes)?;
    T::deserialize(MatValueDeserializer::new(MatValue::Struct(fields)))
}

fn read_file(bytes: Vec<u8>) -> Result<Vec<(String, MatValue)>, MatError> {
    let file = File::from_bytes(bytes).map_err(MatError::Hdf5)?;
    let mcos = Mcos::parse(&file)?;
    let root = file.root();
    read_group(&root, mcos.as_ref(), false, 0)
}

fn read_group(
    group: &Group,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<Vec<(String, MatValue)>, MatError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(MatError::Format(FormatError::NestingDepthExceeded));
    }
    let mut out = Vec::new();

    for name in group.datasets().map_err(MatError::Hdf5)? {
        if name.starts_with('#') {
            continue;
        }
        let ds = group.dataset(&name).map_err(MatError::Hdf5)?;
        out.push((name, read_dataset(&ds, mcos, in_heap, depth)?));
    }
    for name in group.groups().map_err(MatError::Hdf5)? {
        if name.starts_with('#') {
            continue;
        }
        let sub = group.group(&name).map_err(MatError::Hdf5)?;
        out.push((name, read_group_as_value(&sub, mcos, in_heap, depth + 1)?));
    }
    Ok(out)
}

fn read_group_as_value(
    group: &Group,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<MatValue, MatError> {
    if let Some(mcos) = mcos
        && let Some(value) = try_decode_enum_instance(group, mcos, depth)?
    {
        return Ok(value);
    }
    if is_struct_array(group)? {
        return read_struct_array(group, mcos, in_heap, depth);
    }
    Ok(MatValue::Struct(read_group(group, mcos, in_heap, depth)?))
}

/// Returns `true` if `group` matches MATLAB's struct-array layout: zero subgroups and one or more
/// non-`#` field datasets, all storing object references without a `MATLAB_class` attribute.
///
/// # Errors
///
/// Returns [`MatError::Hdf5`] if reading `group`'s children, datatypes, or attributes fails.
fn is_struct_array(group: &Group) -> Result<bool, MatError> {
    if !group.groups().map_err(MatError::Hdf5)?.is_empty() {
        return Ok(false);
    }
    let mut saw_field = false;
    for name in group.datasets().map_err(MatError::Hdf5)? {
        if name.starts_with('#') {
            continue;
        }
        saw_field = true;
        let ds = group.dataset(&name).map_err(MatError::Hdf5)?;
        if !matches!(
            ds.datatype().map_err(MatError::Hdf5)?,
            Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object
        ) {
            return Ok(false);
        }
        if ds.attr("MATLAB_class").map_err(MatError::Hdf5)?.is_some() {
            return Ok(false);
        }
    }
    Ok(saw_field)
}

fn read_struct_array(
    group: &Group,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<MatValue, MatError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(MatError::Format(FormatError::NestingDepthExceeded));
    }
    let field_names: Vec<String> = group
        .datasets()
        .map_err(MatError::Hdf5)?
        .into_iter()
        .filter(|name| !name.starts_with('#'))
        .collect();
    let first_name = field_names
        .first()
        .ok_or_else(|| MatError::Custom(String::from("struct array group has no fields")))?;

    let first = group.dataset(first_name).map_err(MatError::Hdf5)?;
    let shape = first.shape().map_err(MatError::Hdf5)?;
    let (rows, cols, total) = shape_decomposition(&shape)?;

    let mut columns: Vec<(String, Vec<Option<MatValue>>)> = Vec::with_capacity(field_names.len());
    for name in &field_names {
        let ds = group.dataset(name).map_err(MatError::Hdf5)?;
        let field_shape = ds.shape().map_err(MatError::Hdf5)?;
        if field_shape != shape {
            return Err(MatError::StructArrayFieldShape {
                field: name.clone(),
                expected: shape,
                actual: field_shape,
            });
        }
        let members = ds.dereference().map_err(MatError::Hdf5)?;
        if members.len() != total {
            return Err(MatError::Custom(format!(
                "struct array field {name:?} has {} elements; expected {total} to match the array \
                 shape",
                members.len()
            )));
        }
        let mut col = Vec::with_capacity(total);
        for member in &members {
            col.push(Some(read_object(member, mcos, in_heap, depth + 1)?));
        }
        columns.push((name.clone(), col));
    }

    let mut elements: Vec<Vec<(String, MatValue)>> = Vec::with_capacity(total);
    for r in 0..rows {
        for c in 0..cols {
            let storage = c * rows + r;
            let mut fields = Vec::with_capacity(columns.len());
            for (name, col) in &mut columns {
                let value = col.get_mut(storage).and_then(Option::take).ok_or_else(|| {
                    MatError::Format(FormatError::Internal(String::from(
                        "struct array storage slot consumed more than once",
                    )))
                })?;
                fields.push((name.clone(), value));
            }
            elements.push(fields);
        }
    }

    Ok(MatValue::StructArray {
        rows,
        cols,
        elements,
    })
}

fn try_decode_enum_instance(
    group: &Group,
    mcos: &Mcos,
    depth: usize,
) -> Result<Option<MatValue>, MatError> {
    let Ok(tag_ds) = group.dataset("EnumerationInstanceTag") else {
        return Ok(None);
    };
    let tag = tag_ds.read::<u32>().map_err(MatError::Hdf5)?;
    if tag.first() != Some(&MCOS_MAGIC_NUMBER) {
        return Ok(None);
    }

    let class_id = read_enum_scalar_u32(group, "ClassName")?;
    let class_name = mcos
        .class_name(ClassId::new(class_id))
        .ok()
        .filter(|name| !name.is_empty())
        .or_else(|| enum_class_from_attr(group))
        .ok_or_else(|| {
            MatError::Custom(format!(
                "enum ClassName id {class_id} did not resolve and no MATLAB_class fallback was \
                 usable"
            ))
        })?;

    let pool: Vec<String> = read_enum_u32_vec(group, "ValueNames")?
        .iter()
        .map(|&idx| mcos.name(NameIndex::new(idx)))
        .collect::<Result<_, _>>()?;

    let names = enum_member_names(&pool, &read_enum_indices(group, depth)?)?;
    Ok(Some(mcos_reader::build_enum_value(class_name, names)))
}

fn enum_member_names(pool: &[String], indices: &[usize]) -> Result<Vec<String>, MatError> {
    indices
        .iter()
        .map(|&i| {
            pool.get(i).cloned().ok_or_else(|| {
                MatError::Custom(format!(
                    "enum ValueIndices index {i} out of range (pool has {} members)",
                    pool.len()
                ))
            })
        })
        .collect()
}

fn enum_dataset(group: &Group, field: &str) -> Result<Dataset, MatError> {
    group.dataset(field).map_err(|error| {
        MatError::Custom(format!(
            "malformed enum instance: cannot read required dataset {field:?}: {error}"
        ))
    })
}

fn read_enum_scalar_u32(group: &Group, field: &str) -> Result<u32, MatError> {
    let ds = enum_dataset(group, field)?;
    Ok(ds
        .read::<u32>()
        .map_err(MatError::Hdf5)?
        .first()
        .copied()
        .unwrap_or(0))
}

fn read_enum_u32_vec(group: &Group, field: &str) -> Result<Vec<u32>, MatError> {
    enum_dataset(group, field)?
        .read::<u32>()
        .map_err(MatError::Hdf5)
}

fn read_enum_indices(group: &Group, depth: usize) -> Result<Vec<usize>, MatError> {
    let ds = enum_dataset(group, "ValueIndices")?;
    let datatype = ds.datatype().map_err(MatError::Hdf5)?;
    if datatype.numeric_kind() != Some(NumericKind::U32) {
        return Err(MatError::Custom(format!(
            "enum ValueIndices has datatype {datatype}; expected uint32"
        )));
    }
    let value = read_dataset(&ds, None, false, depth)?;
    enum_indices_to_usize(&value)
}

fn enum_indices_to_usize(value: &MatValue) -> Result<Vec<usize>, MatError> {
    match value {
        MatValue::Scalar(ScalarNum::U32(x)) => Ok(vec![usize_from_u32(*x)?]),
        MatValue::Vec1D(NumVec::U32(v))
        | MatValue::Matrix {
            vec: NumVec::U32(v),
            ..
        } => v
            .iter()
            .map(|&x| usize_from_u32(x).map_err(MatError::from))
            .collect(),
        MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Matrix { .. }
        | MatValue::Opaque { .. }
        | MatValue::Scalar(_)
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }
        | MatValue::Vec1D(_) => Err(MatError::Custom(format!(
            "enum ValueIndices is not a uint32 array (got {})",
            value.kind()
        ))),
    }
}

fn enum_class_from_attr(group: &Group) -> Option<String> {
    let attr = group.attr("MATLAB_class").ok()??;
    let value = attr.value().ok()?;
    let class = value.as_str()?;
    (class != "struct").then(|| String::from(class))
}

fn read_dataset(
    ds: &Dataset,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<MatValue, MatError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(MatError::Format(FormatError::NestingDepthExceeded));
    }
    let attrs = read_dataset_attrs(ds)?;

    if let Some(decode) = mcos_reader::matlab_object_decode(&attrs) {
        return decode_opaque(ds, &attrs, decode, mcos, depth);
    }

    if is_empty_attr(&attrs)
        && attrs.get("MATLAB_class").and_then(AttrValue::as_str) == Some("canonical empty")
    {
        return Ok(empty_value_for_class(MatClass::Double));
    }

    let class = matlab_class_from_attrs(&attrs)?;
    let shape = ds.shape().map_err(MatError::Hdf5)?;
    let datatype = ds.datatype().map_err(MatError::Hdf5)?;
    let is_empty = is_empty_attr(&attrs) || shape.contains(&0);

    // Nested MCOS object properties in the heap omit `MATLAB_object_decode` and store raw
    // `uint32` metadata.
    let mut probed_u32: Option<Vec<u32>> = None;
    if in_heap
        && !is_empty
        && datatype.numeric_kind() == Some(NumericKind::U32)
        && let Some(mcos) = mcos
    {
        let raw = ds.read::<u32>().map_err(MatError::Hdf5)?;
        if let Ok(meta) = mcos_reader::parse_opaque_metadata(&raw)
            && !meta.object_ids.is_empty()
        {
            return decode_object_ids(mcos, &meta.object_ids, meta.class_id, depth);
        }
        probed_u32 = Some(raw);
    }

    let class = class.unwrap_or_else(|| class_from_datatype(&datatype));

    if is_empty {
        if is_complex_datatype(&datatype)
            && let Some(tag) = ComplexTag::from_class(class)
        {
            return empty_complex_value(tag, &shape);
        }
        if class == MatClass::Struct {
            return Ok(MatValue::EmptyStructArray);
        }
        return Ok(empty_value_for_class(class));
    }

    if class == MatClass::UInt32
        && let Some(raw) = probed_u32
    {
        return numeric_value_from_flat(NumVec::U32(raw), &shape);
    }

    match class {
        MatClass::Char => {
            let units = ds.read::<u16>().map_err(MatError::Hdf5)?;
            Ok(MatValue::String(utf16::decode_utf16(&units)?))
        }
        MatClass::Logical => read_numeric(ds, &shape, class),
        MatClass::Double
        | MatClass::Single
        | MatClass::Int8
        | MatClass::Int16
        | MatClass::Int32
        | MatClass::Int64
        | MatClass::UInt8
        | MatClass::UInt16
        | MatClass::UInt32
        | MatClass::UInt64 => {
            if is_complex_datatype(&datatype) {
                read_complex(ds, &shape, class, &datatype)
            } else {
                read_real(ds, &shape, class, &datatype)
            }
        }
        MatClass::Struct => Err(MatError::Custom(String::from(
            "dataset has MATLAB_class='struct'; expected a group",
        ))),
        MatClass::Cell => read_cell(ds, mcos, in_heap, depth),
    }
}

fn read_dataset_attrs(ds: &Dataset) -> Result<BTreeMap<String, AttrValue>, MatError> {
    let mut attrs = BTreeMap::new();
    for attr in ds.attrs().map_err(MatError::Hdf5)? {
        let attr = attr.map_err(MatError::Hdf5)?;
        match attr.value() {
            Ok(value) => {
                attrs.insert(String::from(attr.name()), value);
            }
            Err(Hdf5Error::AttributeDatatypeUnsupported { .. }) => {}
            Err(error) => return Err(MatError::Hdf5(error)),
        }
    }
    Ok(attrs)
}

fn read_cell(
    ds: &Dataset,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<MatValue, MatError> {
    let members = ds.dereference().map_err(MatError::Hdf5)?;
    let mut elems = Vec::with_capacity(members.len());
    for member in members {
        elems.push(read_object(&member, mcos, in_heap, depth + 1)?);
    }
    Ok(MatValue::Cell(elems))
}

fn read_object(
    obj: &Object,
    mcos: Option<&Mcos>,
    in_heap: bool,
    depth: usize,
) -> Result<MatValue, MatError> {
    match obj {
        Object::Dataset(ds) => read_dataset(ds, mcos, in_heap, depth),
        Object::Group(group) => read_group_as_value(group, mcos, in_heap, depth),
        Object::NamedDatatype(_) | _ => Err(MatError::Custom(String::from(
            "unsupported HDF5 object kind referenced from MAT file",
        ))),
    }
}

fn decode_opaque(
    ds: &Dataset,
    attrs: &BTreeMap<String, AttrValue>,
    decode: i64,
    mcos: Option<&Mcos>,
    depth: usize,
) -> Result<MatValue, MatError> {
    let class = mcos_reader::raw_matlab_class(attrs).ok_or_else(|| {
        MatError::Custom(String::from(
            "opaque object (MATLAB_object_decode set) has no MATLAB_class",
        ))
    })?;
    if !mcos_reader::is_mcos_decode(decode) {
        return Err(MatError::UnsupportedMatlabClass(class));
    }
    let mcos = mcos.ok_or_else(|| {
        MatError::Custom(String::from(
            "file references an MCOS opaque object but has no #subsystem# store",
        ))
    })?;

    if mcos_reader::is_string_class(&class, decode) {
        return mcos.decode_string(ds);
    }

    let meta = ds.read::<u32>().map_err(MatError::Hdf5)?;
    let parsed = mcos_reader::parse_opaque_metadata(&meta)?;
    if parsed.object_ids.is_empty() {
        let class_name = mcos.class_name(parsed.class_id).unwrap_or(class);
        return Ok(MatValue::Opaque {
            class_name,
            fields: Vec::new(),
        });
    }

    decode_object_ids(mcos, &parsed.object_ids, parsed.class_id, depth)
}

fn decode_object_ids(
    mcos: &Mcos,
    object_ids: &[u32],
    class_id: Option<ClassId>,
    depth: usize,
) -> Result<MatValue, MatError> {
    let mut values = Vec::with_capacity(object_ids.len());
    for &object_id in object_ids {
        if object_id == 0 {
            values.push(MatValue::Opaque {
                class_name: mcos.class_name(class_id)?,
                fields: Vec::new(),
            });
            continue;
        }
        values.push(decode_opaque_object(mcos, object_id, depth)?);
    }
    Ok(match <[MatValue; 1]>::try_from(values) {
        Ok([single]) => single,
        Err(values) => MatValue::Cell(values),
    })
}

fn decode_opaque_object(mcos: &Mcos, object_id: u32, depth: usize) -> Result<MatValue, MatError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(MatError::Format(FormatError::NestingDepthExceeded));
    }
    let object_id = ObjectId::parse(object_id)?;
    let class_name = mcos.object_class_name(object_id)?;
    let mut fields = Vec::new();
    for prop in mcos.properties(object_id)? {
        let value = match prop.value {
            PropValue::Heap(v) => read_object(mcos.heap_object(v)?, Some(mcos), true, depth + 1)?,
            PropValue::Inline(n) => MatValue::Scalar(mcos_reader::inline_to_scalar(n)),
            PropValue::Name(s) => MatValue::String(s),
        };
        fields.push((prop.name, value));
    }
    mcos_reader::decode_object_fields(class_name, fields)
}

fn matlab_class_from_attrs(
    attrs: &BTreeMap<String, AttrValue>,
) -> Result<Option<MatClass>, MatError> {
    let Some(value) = attrs.get("MATLAB_class") else {
        return Ok(None);
    };
    let raw = value.as_str().ok_or_else(|| {
        MatError::Custom(format!("MATLAB_class attribute is not a string: {value}"))
    })?;
    Ok(Some(MatClass::parse(raw)?))
}

fn is_empty_attr(attrs: &BTreeMap<String, AttrValue>) -> bool {
    attrs
        .get("MATLAB_empty")
        .and_then(AttrValue::as_i64)
        .is_some_and(|v| v != 0)
}

fn empty_complex_value(tag: ComplexTag, shape: &[u64]) -> Result<MatValue, MatError> {
    let (rows, cols, _total) = shape_decomposition(shape)?;
    Ok(MatValue::ComplexMatrix {
        rows,
        cols,
        pairs: ComplexVec::empty_with_tag(tag),
    })
}

fn empty_value_for_class(class: MatClass) -> MatValue {
    match class {
        MatClass::Char => MatValue::String(String::new()),
        MatClass::Logical => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::Bool)),
        MatClass::Double => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::F64)),
        MatClass::Single => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::F32)),
        MatClass::Int8 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::I8)),
        MatClass::Int16 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::I16)),
        MatClass::Int32 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::I32)),
        MatClass::Int64 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::I64)),
        MatClass::UInt8 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::U8)),
        MatClass::UInt16 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::U16)),
        MatClass::UInt32 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::U32)),
        MatClass::UInt64 => MatValue::Vec1D(NumVec::empty_with_tag(ScalarTag::U64)),
        MatClass::Struct => MatValue::Struct(Vec::new()),
        MatClass::Cell => MatValue::Cell(Vec::new()),
    }
}

fn class_from_datatype(datatype: &Datatype) -> MatClass {
    if let Some(class) = class_of_stored_numbers(datatype) {
        return class;
    }
    if matches!(
        datatype,
        Datatype::String(_) | Datatype::VariableLength(VariableLengthType::String(_))
    ) {
        MatClass::Char
    } else {
        MatClass::Double
    }
}

/// Returns the class for the numbers of `datatype`, the widest one for a non-standard layout.
fn class_of_stored_numbers(datatype: &Datatype) -> Option<MatClass> {
    let Some(kind) = datatype.numeric_kind() else {
        return match datatype {
            Datatype::Enumeration(enumeration) => class_of_stored_numbers(enumeration.base_type()),
            Datatype::FixedPoint(integer) if integer.layout().signed() => Some(MatClass::Int64),
            Datatype::FixedPoint(_) => Some(MatClass::UInt64),
            Datatype::FloatingPoint(_) => Some(MatClass::Double),
            Datatype::Time(_)
            | Datatype::String(_)
            | Datatype::BitField(_)
            | Datatype::Opaque(_)
            | Datatype::Compound(_)
            | Datatype::Reference(_)
            | Datatype::VariableLength(_)
            | Datatype::Array(_)
            | Datatype::Complex(_)
            | _ => None,
        };
    };
    Some(match kind {
        NumericKind::F32 => MatClass::Single,
        NumericKind::F64 => MatClass::Double,
        NumericKind::I8 => MatClass::Int8,
        NumericKind::I16 => MatClass::Int16,
        NumericKind::I32 => MatClass::Int32,
        NumericKind::I64 => MatClass::Int64,
        NumericKind::U8 => MatClass::UInt8,
        NumericKind::U16 => MatClass::UInt16,
        NumericKind::U32 => MatClass::UInt32,
        NumericKind::U64 => MatClass::UInt64,
    })
}

fn is_complex_datatype(datatype: &Datatype) -> bool {
    let Datatype::Compound(compound) = datatype else {
        return false;
    };
    let members = compound.members();
    members.len() == 2
        && members
            .iter()
            .any(|member| member.name().as_bytes() == b"real")
        && members
            .iter()
            .any(|member| member.name().as_bytes() == b"imag")
}

fn complex_component_tag(datatype: &Datatype) -> Option<ComplexTag> {
    Some(match datatype.numeric_kind()? {
        NumericKind::F64 => ComplexTag::F64,
        NumericKind::F32 => ComplexTag::F32,
        NumericKind::I64 => ComplexTag::I64,
        NumericKind::I32 => ComplexTag::I32,
        NumericKind::I16 => ComplexTag::I16,
        NumericKind::I8 => ComplexTag::I8,
        NumericKind::U64 => ComplexTag::U64,
        NumericKind::U32 => ComplexTag::U32,
        NumericKind::U16 => ComplexTag::U16,
        NumericKind::U8 => ComplexTag::U8,
    })
}

fn validate_complex_datatype(datatype: &Datatype, tag: ComplexTag) -> Result<(), MatError> {
    let Datatype::Compound(compound) = datatype else {
        return Err(MatError::Custom(format!(
            "complex {} dataset has a non-compound datatype {datatype}",
            tag.class().as_str()
        )));
    };
    let members = compound.members();
    let (Some(first), Some(second)) = (members.first(), members.get(1)) else {
        return Err(MatError::Custom(format!(
            "complex {} compound has {} fields, expected 2",
            tag.class().as_str(),
            members.len()
        )));
    };
    if first.name().as_bytes() != b"real" || second.name().as_bytes() != b"imag" {
        return Err(MatError::Custom(format!(
            "complex {} compound is ordered {{{}, {}}}, expected {{real, imag}}",
            tag.class().as_str(),
            first.name(),
            second.name(),
        )));
    }
    for member in [first, second] {
        if complex_component_tag(member.datatype()) != Some(tag) {
            return Err(MatError::Custom(format!(
                "complex {} dataset stores its {} component as {}, \
                 which is a different class than MATLAB_class claims",
                tag.class().as_str(),
                member.name(),
                member.datatype(),
            )));
        }
    }
    Ok(())
}

/// Reads real numbers in the type of `class` if it holds each one exactly, else as stored.
fn read_real(
    ds: &Dataset,
    shape: &[u64],
    class: MatClass,
    datatype: &Datatype,
) -> Result<MatValue, MatError> {
    let stored_class = class_of_stored_numbers(datatype).unwrap_or(class);
    if stored_class == class {
        return read_numeric(ds, shape, class);
    }
    let stored = read_all_elements(ds, stored_class)?;
    let numbers = stored.to_class(class).unwrap_or(stored);
    numeric_value_from_flat(numbers, shape)
}

fn read_numeric(ds: &Dataset, shape: &[u64], class: MatClass) -> Result<MatValue, MatError> {
    let (_, _, total) = shape_decomposition(shape)?;
    if total == 1 {
        return Ok(MatValue::Scalar(read_scalar(ds, class)?));
    }
    let flat = read_all_elements(ds, class)?;
    numeric_value_from_flat(flat, shape)
}

fn numeric_value_from_flat(flat: NumVec, shape: &[u64]) -> Result<MatValue, MatError> {
    let (rows, cols, total) = shape_decomposition(shape)?;

    if total == 1 {
        return flat.get(0).map(MatValue::Scalar).ok_or_else(|| {
            MatError::Custom(String::from("single-element dataset had no element"))
        });
    }

    if shape.len() <= 1 {
        return Ok(MatValue::Vec1D(flat));
    }

    if flat.len() != total {
        return Err(MatError::Custom(format!(
            "dataset length {} does not match shape {shape:?} ({total} elements)",
            flat.len()
        )));
    }

    let matrix = if rows == 1 || cols == 1 {
        flat
    } else {
        flat.transposed(cols, rows)
    };
    Ok(MatValue::Matrix {
        rows,
        cols,
        vec: matrix,
    })
}

/// Maps an HDF5 dataset `shape` to `(rows, cols, total)` in MATLAB dimension order.
///
/// HDF5 stores 2-D MATLAB arrays with dimensions reversed (`[cols, rows]`). Higher-rank shapes
/// flatten into `(1, total, total)`.
///
/// # Errors
///
/// Returns [`MatError::Format`] if a dimension exceeds `usize::MAX`, or [`MatError::Custom`] if
/// the total element count overflows `usize`.
fn shape_decomposition(shape: &[u64]) -> Result<(usize, usize, usize), MatError> {
    Ok(match shape {
        [] => (1, 1, 1),
        [n] => {
            let n = usize_from_u64(*n)?;
            (1, n, n)
        }
        [cols_hdf5, rows_hdf5] => {
            let cols_hdf5 = usize_from_u64(*cols_hdf5)?;
            let rows_hdf5 = usize_from_u64(*rows_hdf5)?;
            let total = checked_element_count(cols_hdf5, rows_hdf5, shape)?;
            (rows_hdf5, cols_hdf5, total)
        }
        _ => {
            let mut total: usize = 1;
            for &d in shape {
                total = checked_element_count(total, usize_from_u64(d)?, shape)?;
            }
            (1, total, total)
        }
    })
}

fn checked_element_count(a: usize, b: usize, shape: &[u64]) -> Result<usize, MatError> {
    a.checked_mul(b).ok_or_else(|| {
        MatError::Custom(format!(
            "shape {shape:?} declares more elements than the address space holds"
        ))
    })
}

fn read_all_elements(ds: &Dataset, class: MatClass) -> Result<NumVec, MatError> {
    Ok(match class {
        MatClass::Double => NumVec::F64(ds.read::<f64>().map_err(MatError::Hdf5)?),
        MatClass::Single => NumVec::F32(ds.read::<f32>().map_err(MatError::Hdf5)?),
        MatClass::Int8 => NumVec::I8(ds.read::<i8>().map_err(MatError::Hdf5)?),
        MatClass::Int16 => NumVec::I16(ds.read::<i16>().map_err(MatError::Hdf5)?),
        MatClass::Int32 => NumVec::I32(ds.read::<i32>().map_err(MatError::Hdf5)?),
        MatClass::Int64 => NumVec::I64(ds.read::<i64>().map_err(MatError::Hdf5)?),
        MatClass::UInt8 => NumVec::U8(ds.read::<u8>().map_err(MatError::Hdf5)?),
        MatClass::UInt16 => NumVec::U16(ds.read::<u16>().map_err(MatError::Hdf5)?),
        MatClass::UInt32 => NumVec::U32(ds.read::<u32>().map_err(MatError::Hdf5)?),
        MatClass::UInt64 => NumVec::U64(ds.read::<u64>().map_err(MatError::Hdf5)?),
        MatClass::Logical => {
            let bytes = ds.read::<u8>().map_err(MatError::Hdf5)?;
            NumVec::Bool(bytes.into_iter().map(|b| b != 0).collect())
        }
        MatClass::Cell | MatClass::Char | MatClass::Struct => {
            return Err(MatError::Custom(format!(
                "MATLAB class {} is not numeric",
                class.as_str()
            )));
        }
    })
}

fn read_scalar(ds: &Dataset, class: MatClass) -> Result<ScalarNum, MatError> {
    let missing = || MatError::Custom(String::from("single-element dataset had no element"));
    Ok(match class {
        MatClass::Double => ScalarNum::F64(
            ds.read::<f64>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Single => ScalarNum::F32(
            ds.read::<f32>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int8 => ScalarNum::I8(
            ds.read::<i8>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int16 => ScalarNum::I16(
            ds.read::<i16>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int32 => ScalarNum::I32(
            ds.read::<i32>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int64 => ScalarNum::I64(
            ds.read::<i64>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt8 => ScalarNum::U8(
            ds.read::<u8>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt16 => ScalarNum::U16(
            ds.read::<u16>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt32 => ScalarNum::U32(
            ds.read::<u32>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt64 => ScalarNum::U64(
            ds.read::<u64>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Logical => ScalarNum::Bool(
            ds.read::<u8>()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?
                != 0,
        ),
        MatClass::Cell | MatClass::Char | MatClass::Struct => {
            return Err(MatError::Custom(format!(
                "MATLAB class {} is not numeric",
                class.as_str()
            )));
        }
    })
}

fn read_complex(
    ds: &Dataset,
    shape: &[u64],
    class: MatClass,
    datatype: &Datatype,
) -> Result<MatValue, MatError> {
    let (rows, cols, total) = shape_decomposition(shape)?;
    let Some(tag) = ComplexTag::from_class(class) else {
        return Err(MatError::Custom(format!(
            "complex {{real, imag}} compound on class {}, which has no complex form",
            class.as_str()
        )));
    };
    validate_complex_datatype(datatype, tag)?;
    let pairs = ComplexVec::from_le_bytes(tag, total, &ds.read_raw().map_err(MatError::Hdf5)?)?;

    if total == 1 {
        return pairs.get(0).map(MatValue::ComplexScalar).ok_or_else(|| {
            MatError::Custom(String::from(
                "single-element complex dataset had no element",
            ))
        });
    }
    let row_major = if rows == 1 || cols == 1 {
        pairs
    } else {
        pairs.transposed(cols, rows)
    };
    Ok(MatValue::ComplexMatrix {
        rows,
        cols,
        pairs: row_major,
    })
}

/// Converts `value` to `usize`.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if `value` exceeds `usize::MAX`.
pub(super) fn usize_from_u64(value: u64) -> Result<usize, FormatError> {
    usize::try_from(value).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value,
        target: "usize",
    })
}

/// Converts `value` to `usize`.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if `value` exceeds `usize::MAX`.
pub(super) fn usize_from_u32(value: u32) -> Result<usize, FormatError> {
    usize::try_from(value).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value: u64::from(value),
        target: "usize",
    })
}

/// Maximum recursion depth when traversing groups, cells, struct arrays, and MCOS objects.
const MAX_NESTING_DEPTH: usize = 256;

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;

    use hdf5_pure_engine::FileBuilder;

    use super::*;

    #[test]
    fn shape_decomposition_rejects_a_wrapping_two_dimensional_shape() {
        let wraps_to_four = (usize::MAX / 4 + 2) as u64;
        let err = shape_decomposition(&[wraps_to_four, 4]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            format!(
                "shape [{wraps_to_four}, 4] declares more elements than the address space holds"
            )
        );
    }

    #[test]
    fn shape_decomposition_rejects_a_wrapping_high_rank_shape() {
        let err = shape_decomposition(&[1 << 31, 1 << 31, 1 << 31, 4]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "shape [2147483648, 2147483648, 2147483648, 4] declares more elements than the address space holds"
        );
    }

    #[test]
    fn shape_decomposition_accepts_ordinary_shapes() {
        assert_eq!(shape_decomposition(&[]).unwrap(), (1, 1, 1));
        assert_eq!(shape_decomposition(&[7]).unwrap(), (1, 7, 7));
        assert_eq!(shape_decomposition(&[3, 5]).unwrap(), (5, 3, 15));
        assert_eq!(shape_decomposition(&[2, 3, 4]).unwrap(), (1, 24, 24));
    }

    #[test]
    fn enum_dataset_error_ends_with_the_cause() {
        let file = File::from_bytes(FileBuilder::new().finish().unwrap()).unwrap();
        let err = enum_dataset(&file.root(), "ValueNames").unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "malformed enum instance: cannot read required dataset \"ValueNames\": \
             HDF5 format error: path not found: \"ValueNames\""
        );
    }

    #[test]
    fn enum_member_names_maps_indices_to_pool() {
        let pool = vec![
            String::from("enum1"),
            String::from("enum2"),
            String::from("enum3"),
        ];
        let names = enum_member_names(&pool, &[0, 2, 1, 0]).unwrap();
        assert_eq!(names, ["enum1", "enum3", "enum2", "enum1"]);
    }

    #[test]
    fn enum_member_names_rejects_out_of_range_index() {
        let pool = vec![String::from("enum1")];
        let err = enum_member_names(&pool, &[0, 5]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "enum ValueIndices index 5 out of range (pool has 1 members)"
        );
    }

    #[test]
    fn enum_indices_to_usize_accepts_uint32_shapes() {
        assert_eq!(
            enum_indices_to_usize(&MatValue::Scalar(ScalarNum::U32(4))).unwrap(),
            [4]
        );
        assert_eq!(
            enum_indices_to_usize(&MatValue::Vec1D(NumVec::U32(vec![1, 2, 3]))).unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            enum_indices_to_usize(&MatValue::Matrix {
                rows: 2,
                cols: 2,
                vec: NumVec::U32(vec![0, 1, 2, 3]),
            })
            .unwrap(),
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn enum_indices_to_usize_rejects_non_uint32() {
        let err = enum_indices_to_usize(&MatValue::Vec1D(NumVec::F64(vec![1.0]))).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "enum ValueIndices is not a uint32 array (got 1-D vector)"
        );
    }
}
