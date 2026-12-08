//! HDF5 reader that decodes MATLAB v7.3 groups and datasets into the value tree.

use std::collections::HashMap;

use hdf5_pure::{AttrValue, DType, Dataset, File, FormatError, Group, Object};

use super::mcos_reader::{self, ClassId, Mcos, NameIndex, ObjectId, PropValue};
use crate::builder::ComplexComponent;
use crate::class::MatClass;
use crate::error::MatError;
use crate::string_object::MCOS_MAGIC_NUMBER;
use crate::utf16;
use crate::value::{ComplexTag, ComplexVec, MatValue, NumVec, ScalarNum, ScalarTag};

const MAX_NESTING_DEPTH: usize = 256;

pub(super) fn read_file(bytes: Vec<u8>) -> Result<Vec<(String, MatValue)>, MatError> {
    let file = File::from_bytes(bytes).map_err(MatError::Hdf5)?;
    let mcos = Mcos::parse(&file)?;
    let root = file.root();
    read_group(&root, mcos.as_ref(), false, 0)
}

pub(super) fn u64_to_usize(value: u64) -> Result<usize, FormatError> {
    usize::try_from(value).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value,
        target: "usize",
    })
}

pub(super) fn u32_to_usize(value: u32) -> Result<usize, FormatError> {
    usize::try_from(value).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value: u64::from(value),
        target: "usize",
    })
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
    let fields = read_group(group, mcos, in_heap, depth)?;
    Ok(MatValue::Struct(fields))
}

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
        if ds.dtype().map_err(MatError::Hdf5)? != DType::ObjectReference {
            return Ok(false);
        }
        if ds
            .attrs()
            .map_err(MatError::Hdf5)?
            .contains_key("MATLAB_class")
        {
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
        .filter(|n| !n.starts_with('#'))
        .collect();
    let first_name = field_names
        .first()
        .ok_or_else(|| MatError::Custom("struct array group has no fields".into()))?;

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
                "struct array field {name:?} has {} elements; expected {total} to match the array shape",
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
                let value = col[storage]
                    .take()
                    .expect("each storage slot is consumed exactly once");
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
    let tag = tag_ds.read_u32().map_err(MatError::Hdf5)?;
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
                "enum ClassName id {class_id} did not resolve and no MATLAB_class fallback was usable"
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
    group.dataset(field).map_err(|e| {
        MatError::Custom(format!(
            "malformed enum instance: cannot read required dataset {field:?} ({e})"
        ))
    })
}

fn read_enum_scalar_u32(group: &Group, field: &str) -> Result<u32, MatError> {
    let ds = enum_dataset(group, field)?;
    Ok(ds
        .read_u32()
        .map_err(MatError::Hdf5)?
        .first()
        .copied()
        .unwrap_or(0))
}

fn read_enum_u32_vec(group: &Group, field: &str) -> Result<Vec<u32>, MatError> {
    let ds = enum_dataset(group, field)?;
    ds.read_u32().map_err(MatError::Hdf5)
}

fn read_enum_indices(group: &Group, depth: usize) -> Result<Vec<usize>, MatError> {
    let ds = enum_dataset(group, "ValueIndices")?;
    let dtype = ds.dtype().map_err(MatError::Hdf5)?;
    if dtype != DType::U32 {
        return Err(MatError::Custom(format!(
            "enum ValueIndices has datatype {dtype}; expected uint32"
        )));
    }
    let value = read_dataset(&ds, None, false, depth)?;
    enum_indices_to_usize(&value)
}

fn enum_indices_to_usize(value: &MatValue) -> Result<Vec<usize>, MatError> {
    match value {
        MatValue::Scalar(ScalarNum::U32(x)) => Ok(vec![u32_to_usize(*x)?]),
        MatValue::Vec1D(NumVec::U32(v))
        | MatValue::Matrix {
            vec: NumVec::U32(v),
            ..
        } => v.iter().map(|&x| Ok(u32_to_usize(x)?)).collect(),
        other => Err(MatError::Custom(format!(
            "enum ValueIndices is not a uint32 array (got {})",
            other.kind()
        ))),
    }
}

fn enum_class_from_attr(group: &Group) -> Option<String> {
    let attrs = group.attrs().ok()?;
    let class = mcos_reader::raw_matlab_class(&attrs)?;
    (class != "struct").then_some(class)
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
    let attrs = ds.attrs().map_err(MatError::Hdf5)?;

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
    let dtype = ds.dtype().map_err(MatError::Hdf5)?;
    let is_empty = is_empty_attr(&attrs) || shape.contains(&0);

    let mut probed_u32: Option<Vec<u32>> = None;
    if in_heap
        && !is_empty
        && dtype == DType::U32
        && let Some(mcos) = mcos
    {
        let raw = ds.read_u32().map_err(MatError::Hdf5)?;
        if let Ok(meta) = mcos_reader::parse_opaque_metadata(&raw)
            && !meta.object_ids.is_empty()
        {
            return decode_object_ids(mcos, &meta.object_ids, meta.class_id, depth);
        }
        probed_u32 = Some(raw);
    }

    let class = class.unwrap_or_else(|| class_from_dtype(&dtype));

    if is_empty {
        if is_complex_dtype(&dtype)
            && let Some(tag) = ComplexTag::from_class(class)
        {
            validate_complex_dtype(&dtype, tag)?;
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
            let units = ds.read_u16().map_err(MatError::Hdf5)?;
            let s = utf16::decode_utf16(&units)?;
            Ok(MatValue::String(s))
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
            if is_complex_dtype(&dtype) {
                read_complex(ds, &shape, class, &dtype)
            } else {
                read_numeric(ds, &shape, class)
            }
        }
        MatClass::Struct => Err(MatError::Custom(
            "dataset has MATLAB_class='struct'; expected a group".into(),
        )),
        MatClass::Cell => read_cell(ds, mcos, in_heap, depth),
    }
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
        Object::Dataset(d) => read_dataset(d, mcos, in_heap, depth),
        Object::Group(g) => read_group_as_value(g, mcos, in_heap, depth),
        _ => Err(MatError::Custom(
            "referenced HDF5 object has an unsupported object kind".into(),
        )),
    }
}

fn decode_opaque(
    ds: &Dataset,
    attrs: &HashMap<String, AttrValue>,
    decode: i64,
    mcos: Option<&Mcos>,
    depth: usize,
) -> Result<MatValue, MatError> {
    let class = mcos_reader::raw_matlab_class(attrs).ok_or_else(|| {
        MatError::Custom("opaque object (MATLAB_object_decode set) has no MATLAB_class".into())
    })?;
    if !mcos_reader::is_mcos_decode(decode) {
        return Err(MatError::UnsupportedMatlabClass(class));
    }
    let mcos = mcos.ok_or_else(|| {
        MatError::Custom(
            "file references an MCOS opaque object but has no #subsystem# store".into(),
        )
    })?;

    if mcos_reader::is_string_class(&class, decode) {
        return mcos.decode_string(ds);
    }

    let meta = ds.read_u32().map_err(MatError::Hdf5)?;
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
    if values.len() == 1 {
        Ok(values.pop().expect("len checked"))
    } else {
        Ok(MatValue::Cell(values))
    }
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
    attrs: &HashMap<String, AttrValue>,
) -> Result<Option<MatClass>, MatError> {
    let raw = match attrs.get("MATLAB_class") {
        None => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| {
                    MatError::Custom(format!(
                        "MATLAB_class attribute has unexpected type: {value:?}"
                    ))
                })?
                .to_string(),
        ),
    };
    match raw {
        Some(s) => Ok(Some(MatClass::parse(&s)?)),
        None => Ok(None),
    }
}

fn is_empty_attr(attrs: &HashMap<String, AttrValue>) -> bool {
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

fn class_from_dtype(dtype: &DType) -> MatClass {
    match dtype {
        DType::F64 => MatClass::Double,
        DType::F32 => MatClass::Single,
        DType::I8 => MatClass::Int8,
        DType::I16 => MatClass::Int16,
        DType::I32 => MatClass::Int32,
        DType::I64 => MatClass::Int64,
        DType::U8 => MatClass::UInt8,
        DType::U16 => MatClass::UInt16,
        DType::U32 => MatClass::UInt32,
        DType::U64 => MatClass::UInt64,
        DType::String | DType::VariableLengthString => MatClass::Char,
        _ => MatClass::Double,
    }
}

fn is_complex_dtype(dtype: &DType) -> bool {
    match dtype {
        DType::Compound(fields) => {
            fields.len() == 2
                && fields.iter().any(|(n, _)| n.as_bytes() == b"real")
                && fields.iter().any(|(n, _)| n.as_bytes() == b"imag")
        }
        _ => false,
    }
}

fn complex_component_tag(dtype: &DType) -> Option<ComplexTag> {
    Some(match dtype {
        DType::F64 => ComplexTag::F64,
        DType::F32 => ComplexTag::F32,
        DType::I64 => ComplexTag::I64,
        DType::I32 => ComplexTag::I32,
        DType::I16 => ComplexTag::I16,
        DType::I8 => ComplexTag::I8,
        DType::U64 => ComplexTag::U64,
        DType::U32 => ComplexTag::U32,
        DType::U16 => ComplexTag::U16,
        DType::U8 => ComplexTag::U8,
        _ => return None,
    })
}

fn validate_complex_dtype(dtype: &DType, tag: ComplexTag) -> Result<(), MatError> {
    let DType::Compound(fields) = dtype else {
        return Err(MatError::Custom(format!(
            "complex {} dataset has a non-compound datatype {dtype}",
            tag.class().as_str()
        )));
    };
    let (Some((first, first_ty)), Some((second, second_ty))) = (fields.first(), fields.get(1))
    else {
        return Err(MatError::Custom(format!(
            "complex {} compound has {} fields, expected 2",
            tag.class().as_str(),
            fields.len()
        )));
    };
    if first.as_bytes() != b"real" || second.as_bytes() != b"imag" {
        return Err(MatError::Custom(format!(
            "complex {} compound is ordered {{{first}, {second}}}, expected {{real, imag}}",
            tag.class().as_str(),
        )));
    }
    for (name, member) in [(first, first_ty), (second, second_ty)] {
        if complex_component_tag(member) != Some(tag) {
            return Err(MatError::Custom(format!(
                "complex {} dataset stores its {name} component as {member}, \
                 which is a different class than MATLAB_class claims",
                tag.class().as_str(),
            )));
        }
    }
    Ok(())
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
        return flat
            .get(0)
            .map(MatValue::Scalar)
            .ok_or_else(|| MatError::Custom("single-element dataset had no element".into()));
    }

    if shape.len() <= 1 {
        return Ok(MatValue::Vec1D(flat));
    }

    let matrix = if rows == 1 || cols == 1 {
        flat
    } else {
        transpose_col_major_to_row_major(flat, rows, cols)?
    };
    Ok(MatValue::Matrix {
        rows,
        cols,
        vec: matrix,
    })
}

fn shape_decomposition(shape: &[u64]) -> Result<(usize, usize, usize), MatError> {
    Ok(match shape.len() {
        0 => (1, 1, 1),
        1 => {
            let n = u64_to_usize(shape[0])?;
            (1, n, n)
        }
        2 => {
            let cols_hdf5 = u64_to_usize(shape[0])?;
            let rows_hdf5 = u64_to_usize(shape[1])?;
            let total = checked_element_count(cols_hdf5, rows_hdf5, shape)?;
            (rows_hdf5, cols_hdf5, total)
        }
        _ => {
            let mut total: usize = 1;
            for &d in shape {
                total = checked_element_count(total, u64_to_usize(d)?, shape)?;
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
        MatClass::Double => NumVec::F64(ds.read_f64().map_err(MatError::Hdf5)?),
        MatClass::Single => NumVec::F32(ds.read_f32().map_err(MatError::Hdf5)?),
        MatClass::Int8 => NumVec::I8(ds.read_i8().map_err(MatError::Hdf5)?),
        MatClass::Int16 => NumVec::I16(ds.read_i16().map_err(MatError::Hdf5)?),
        MatClass::Int32 => NumVec::I32(ds.read_i32().map_err(MatError::Hdf5)?),
        MatClass::Int64 => NumVec::I64(ds.read_i64().map_err(MatError::Hdf5)?),
        MatClass::UInt8 => NumVec::U8(ds.read_u8().map_err(MatError::Hdf5)?),
        MatClass::UInt16 => NumVec::U16(ds.read_u16().map_err(MatError::Hdf5)?),
        MatClass::UInt32 => NumVec::U32(ds.read_u32().map_err(MatError::Hdf5)?),
        MatClass::UInt64 => NumVec::U64(ds.read_u64().map_err(MatError::Hdf5)?),
        MatClass::Logical => {
            let bytes = ds.read_u8().map_err(MatError::Hdf5)?;
            NumVec::Bool(bytes.into_iter().map(|b| b != 0).collect())
        }
        _ => return Err(MatError::Custom(format!("read_numeric: class {class:?}"))),
    })
}

fn read_scalar(ds: &Dataset, class: MatClass) -> Result<ScalarNum, MatError> {
    let missing = || MatError::Custom("single-element dataset had no element".into());
    Ok(match class {
        MatClass::Double => ScalarNum::F64(
            ds.read_f64()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Single => ScalarNum::F32(
            ds.read_f32()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int8 => ScalarNum::I8(
            ds.read_i8()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int16 => ScalarNum::I16(
            ds.read_i16()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int32 => ScalarNum::I32(
            ds.read_i32()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Int64 => ScalarNum::I64(
            ds.read_i64()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt8 => ScalarNum::U8(
            ds.read_u8()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt16 => ScalarNum::U16(
            ds.read_u16()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt32 => ScalarNum::U32(
            ds.read_u32()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::UInt64 => ScalarNum::U64(
            ds.read_u64()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?,
        ),
        MatClass::Logical => ScalarNum::Bool(
            ds.read_u8()
                .map_err(MatError::Hdf5)?
                .into_iter()
                .next()
                .ok_or_else(missing)?
                != 0,
        ),
        _ => return Err(MatError::Custom(format!("read_scalar: class {class:?}"))),
    })
}

fn transpose_col_major_to_row_major(
    col_major: NumVec,
    rows: usize,
    cols: usize,
) -> Result<NumVec, MatError> {
    debug_assert_eq!(col_major.len(), rows * cols);

    fn transpose<T: Copy>(v: Vec<T>, rows: usize, cols: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                out.push(v[c * rows + r]);
            }
        }
        out
    }

    Ok(match col_major {
        NumVec::F64(v) => NumVec::F64(transpose(v, rows, cols)),
        NumVec::F32(v) => NumVec::F32(transpose(v, rows, cols)),
        NumVec::I8(v) => NumVec::I8(transpose(v, rows, cols)),
        NumVec::I16(v) => NumVec::I16(transpose(v, rows, cols)),
        NumVec::I32(v) => NumVec::I32(transpose(v, rows, cols)),
        NumVec::I64(v) => NumVec::I64(transpose(v, rows, cols)),
        NumVec::U8(v) => NumVec::U8(transpose(v, rows, cols)),
        NumVec::U16(v) => NumVec::U16(transpose(v, rows, cols)),
        NumVec::U32(v) => NumVec::U32(transpose(v, rows, cols)),
        NumVec::U64(v) => NumVec::U64(transpose(v, rows, cols)),
        NumVec::Bool(v) => NumVec::Bool(transpose(v, rows, cols)),
    })
}

fn read_complex(
    ds: &Dataset,
    shape: &[u64],
    class: MatClass,
    dtype: &DType,
) -> Result<MatValue, MatError> {
    let (rows, cols, total) = shape_decomposition(shape)?;
    let Some(tag) = ComplexTag::from_class(class) else {
        return Err(MatError::Custom(format!(
            "complex {{real, imag}} compound on class {}, which has no complex form",
            class.as_str()
        )));
    };
    validate_complex_dtype(dtype, tag)?;
    let bytes = ds.read_raw().map_err(MatError::Hdf5)?;
    let pairs = parse_complex_vec(&bytes, total, tag)?;

    if total == 1 {
        return Ok(MatValue::ComplexScalar(pairs.get(0).expect("one pair")));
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

fn parse_complex_vec(bytes: &[u8], count: usize, tag: ComplexTag) -> Result<ComplexVec, MatError> {
    macro_rules! arms {
        ($($variant:ident => $ty:ty),* $(,)?) => {
            match tag {
                $(ComplexTag::$variant => {
                    ComplexVec::$variant(parse_complex_pairs::<$ty>(bytes, count, tag)?)
                })*
            }
        };
    }
    Ok(arms! {
        F64 => f64,
        F32 => f32,
        I64 => i64,
        I32 => i32,
        I16 => i16,
        I8 => i8,
        U64 => u64,
        U32 => u32,
        U16 => u16,
        U8 => u8,
    })
}

fn parse_complex_pairs<T: ComplexComponent>(
    bytes: &[u8],
    count: usize,
    tag: ComplexTag,
) -> Result<Vec<(T, T)>, MatError> {
    let component = size_of::<T>();
    let element = component * 2;
    let needed = count.checked_mul(element).ok_or_else(|| {
        MatError::Custom(format!(
            "complex {} payload size overflows address space",
            tag.class().as_str()
        ))
    })?;
    if bytes.len() < needed {
        return Err(MatError::Custom(format!(
            "complex {} raw bytes too short: need {needed}, have {}",
            tag.class().as_str(),
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * element;
        out.push((
            T::decode_le(&bytes[off..off + component])?,
            T::decode_le(&bytes[off + component..off + element])?,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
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
    fn enum_member_names_maps_indices_to_pool() {
        let pool = vec!["enum1".to_owned(), "enum2".to_owned(), "enum3".to_owned()];
        let names = enum_member_names(&pool, &[0, 2, 1, 0]).unwrap();
        assert_eq!(names, ["enum1", "enum3", "enum2", "enum1"]);
    }

    #[test]
    fn enum_member_names_rejects_out_of_range_index() {
        let pool = vec!["enum1".to_owned()];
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
