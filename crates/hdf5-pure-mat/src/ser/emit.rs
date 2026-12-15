//! Direct HDF5 emitter for MAT v7.3 serialization under [`Options::default`].
//!
//! Emits a [`Value`] field list into a [`FileBuilder`] with default MAT v7.3 settings, interning
//! cell array elements under `#refs#` and writing the 512-byte userblock header.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::io::Write;
#[cfg(feature = "fs")]
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::__private::type_builders::{DatasetBuilderExt, GroupBuilderExt};
use hdf5_pure_engine::DatasetBuilder;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::FinishedGroup;
use hdf5_pure_engine::GroupBuilder;
use hdf5_pure_engine::LibVer;

use super::value::{Leaf, Value};
use crate::builder::{self, RefsH5Path};
use crate::class::MatClass;
use crate::dims;
use crate::error::MatError;
use crate::options::{EmptyMarkerEncoding, Options};
use crate::transpose;
use crate::userblock;
use crate::utf16;
use crate::value::{ComplexVec, NumVec, ScalarNum};

pub(crate) fn emit_file(fields: Vec<(String, Value)>) -> Result<Vec<u8>, MatError> {
    build_file(fields).finish().map_err(MatError::Hdf5)
}

#[cfg(feature = "std")]
pub(crate) fn emit_file_to<W: Write>(fields: Vec<(String, Value)>, w: W) -> Result<(), MatError> {
    build_file(fields).finish_to(w).map_err(MatError::Hdf5)
}

#[cfg(feature = "fs")]
pub(crate) fn emit_file_to_path(fields: Vec<(String, Value)>, path: &Path) -> Result<(), MatError> {
    build_file(fields).write(path).map_err(MatError::Hdf5)
}

fn build_file(fields: Vec<(String, Value)>) -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_libver_bounds(LibVer::Earliest, Options::default().libver());
    let mut refs = RefsAccumulator::new();

    for (name, value) in fields {
        if matches!(value, Value::Omit) {
            continue;
        }
        emit_at_root(&mut builder, &name, value, &mut refs);
    }

    if refs.has_any() {
        let mut refs_group = builder.create_group(REFS_GROUP);
        while let Some((name, value)) = refs.pop_front() {
            emit_into_group(&mut refs_group, &name, value, &mut refs, RefsH5Path::Own);
        }
        builder.add_group(refs_group.finish());
    }

    builder.with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
    builder
}

fn emit_at_root(builder: &mut FileBuilder, name: &str, value: Value, refs: &mut RefsAccumulator) {
    match value {
        Value::Cell(elements) => apply_cell(builder.create_dataset(name), elements, refs),
        Value::Leaf(leaf) => apply_leaf_to_dataset(builder.create_dataset(name), leaf),
        Value::Omit => {}
        Value::Struct(fields) => {
            let group = build_struct_group(name, fields, refs, RefsH5Path::Omit);
            builder.add_group(group);
        }
    }
}

fn emit_into_group(
    group: &mut GroupBuilder,
    name: &str,
    value: Value,
    refs: &mut RefsAccumulator,
    h5path: RefsH5Path,
) {
    match value {
        Value::Cell(elements) => apply_cell(dataset_for(group, name, h5path), elements, refs),
        Value::Leaf(leaf) => apply_leaf_to_dataset(dataset_for(group, name, h5path), leaf),
        Value::Omit => {}
        Value::Struct(fields) => {
            let sub = build_struct_group(name, fields, refs, h5path);
            group.add_group(sub);
        }
    }
}

fn dataset_for<'a>(
    group: &'a mut GroupBuilder,
    name: &str,
    h5path: RefsH5Path,
) -> &'a mut DatasetBuilder {
    let ds = group.create_dataset(name);
    if h5path == RefsH5Path::Own {
        ds.set_attr("H5PATH", builder::refs_h5path(name));
    }
    ds
}

fn build_struct_group(
    name: &str,
    fields: Vec<(String, Value)>,
    refs: &mut RefsAccumulator,
    h5path: RefsH5Path,
) -> FinishedGroup {
    let mut group = GroupBuilder::new(name);
    if h5path == RefsH5Path::Own {
        group.set_attr("H5PATH", builder::refs_h5path(name));
    }
    let mut live_names: Vec<String> = Vec::with_capacity(fields.len());
    for (fname, value) in fields {
        if matches!(value, Value::Omit) {
            continue;
        }
        emit_into_group(&mut group, &fname, value, refs, RefsH5Path::Omit);
        live_names.push(fname);
    }
    group.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from(MatClass::Struct.as_str())),
    );
    group.set_attr("MATLAB_fields", AttrValue::VarLenAsciiCharArray(live_names));
    group.finish()
}

fn apply_leaf_to_dataset(ds: &mut DatasetBuilder, leaf: Leaf) {
    match leaf {
        Leaf::ComplexMatrix { rows, cols, pairs } => {
            let col_major = pairs.transposed(rows, cols);
            apply_complex(ds, col_major, &[cols as u64, rows as u64]);
        }
        Leaf::ComplexScalar(n) => apply_complex(ds, ComplexVec::from_single(n), &[1, 1]),
        Leaf::ComplexVec1D(pairs) => {
            let shape = match pairs.len() as u64 {
                0 => [0, 0],
                n => [1, n],
            };
            apply_complex(ds, pairs, &shape);
        }
        Leaf::EmptyStructArray => apply_empty_struct_array(ds),
        Leaf::Matrix { rows, cols, vec } => apply_matrix(ds, rows, cols, vec),
        Leaf::Scalar(n) => apply_scalar(ds, n),
        Leaf::String(s) => apply_char_string(ds, &s),
        Leaf::Vec1D(v) => apply_vec_1d(ds, v),
    }
}

fn apply_cell(ds: &mut DatasetBuilder, elements: Vec<Value>, refs: &mut RefsAccumulator) {
    let paths: Vec<String> = elements.into_iter().map(|el| refs.intern(el)).collect();
    let matlab_dims = dims::vector_dims(paths.len(), Options::default().one_dimensional_mode());
    if paths.is_empty() {
        emit_empty(ds, MatClass::Cell, &matlab_dims);
        return;
    }
    let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
    ds.with_path_references(&path_refs)
        .with_shape(&dims::storage_dims_u64(&matlab_dims));
    set_class(ds, MatClass::Cell);
}

fn default_empty_encoding() -> EmptyMarkerEncoding {
    Options::default().empty_marker_encoding()
}

fn apply_empty_struct_array(ds: &mut DatasetBuilder) {
    emit_empty(ds, MatClass::Struct, &[0, 0]);
}

fn apply_complex(ds: &mut DatasetBuilder, pairs: ComplexVec, shape: &[u64]) {
    let class = pairs.tag().class();
    macro_rules! arms {
        ($($variant:ident),* $(,)?) => {
            match pairs {
                $(ComplexVec::$variant(v) => {
                    ds.with_complex_data(&v).with_shape(shape);
                })*
            }
        };
    }
    arms!(F32, F64, I8, I16, I32, I64, U8, U16, U32, U64);
    set_class(ds, class);
}

fn apply_scalar(ds: &mut DatasetBuilder, n: ScalarNum) {
    match n {
        ScalarNum::Bool(b) => {
            ds.with_u8_data(&[u8::from(b)]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Logical);
            set_logical_decode(ds);
        }
        ScalarNum::F32(x) => {
            ds.with_f32_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Single);
        }
        ScalarNum::F64(x) => {
            ds.with_f64_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Double);
        }
        ScalarNum::I8(x) => {
            ds.with_i8_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Int8);
        }
        ScalarNum::I16(x) => {
            ds.with_i16_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Int16);
        }
        ScalarNum::I32(x) => {
            ds.with_i32_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Int32);
        }
        ScalarNum::I64(x) => {
            ds.with_i64_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::Int64);
        }
        ScalarNum::U8(x) => {
            ds.with_u8_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::UInt8);
        }
        ScalarNum::U16(x) => {
            ds.with_u16_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::UInt16);
        }
        ScalarNum::U32(x) => {
            ds.with_u32_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::UInt32);
        }
        ScalarNum::U64(x) => {
            ds.with_u64_data(&[x]).with_shape(&[1, 1]);
            set_class(ds, MatClass::UInt64);
        }
    }
}

fn apply_vec_1d(ds: &mut DatasetBuilder, v: NumVec) {
    let n = v.len() as u64;
    if n == 0 {
        emit_empty(ds, v.tag().class(), &[0, 0]);
        return;
    }
    let shape = [1u64, n];
    match v {
        NumVec::Bool(vec) => {
            let bytes: Vec<u8> = vec.into_iter().map(u8::from).collect();
            ds.with_u8_data(&bytes).with_shape(&shape);
            set_class(ds, MatClass::Logical);
            set_logical_decode(ds);
        }
        NumVec::F32(vec) => {
            ds.with_f32_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Single);
        }
        NumVec::F64(vec) => {
            ds.with_f64_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Double);
        }
        NumVec::I8(vec) => {
            ds.with_i8_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Int8);
        }
        NumVec::I16(vec) => {
            ds.with_i16_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Int16);
        }
        NumVec::I32(vec) => {
            ds.with_i32_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Int32);
        }
        NumVec::I64(vec) => {
            ds.with_i64_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::Int64);
        }
        NumVec::U8(vec) => {
            ds.with_u8_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::UInt8);
        }
        NumVec::U16(vec) => {
            ds.with_u16_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::UInt16);
        }
        NumVec::U32(vec) => {
            ds.with_u32_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::UInt32);
        }
        NumVec::U64(vec) => {
            ds.with_u64_data(&vec).with_shape(&shape);
            set_class(ds, MatClass::UInt64);
        }
    }
}

fn apply_matrix(ds: &mut DatasetBuilder, rows: usize, cols: usize, vec: NumVec) {
    debug_assert_eq!(vec.len(), rows * cols);
    if rows * cols == 0 {
        emit_empty(ds, vec.tag().class(), &[rows, cols]);
        return;
    }
    let shape = [cols as u64, rows as u64];
    match vec {
        NumVec::Bool(row_major) => {
            let mut bytes = Vec::with_capacity(rows * cols);
            for c in 0..cols {
                for r in 0..rows {
                    bytes.push(u8::from(row_major[r * cols + c]));
                }
            }
            ds.with_u8_data(&bytes).with_shape(&shape);
            set_class(ds, MatClass::Logical);
            set_logical_decode(ds);
        }
        NumVec::F32(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_f32_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Single);
        }
        NumVec::F64(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_f64_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Double);
        }
        NumVec::I8(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_i8_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Int8);
        }
        NumVec::I16(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_i16_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Int16);
        }
        NumVec::I32(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_i32_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Int32);
        }
        NumVec::I64(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_i64_data(&col).with_shape(&shape);
            set_class(ds, MatClass::Int64);
        }
        NumVec::U8(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_u8_data(&col).with_shape(&shape);
            set_class(ds, MatClass::UInt8);
        }
        NumVec::U16(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_u16_data(&col).with_shape(&shape);
            set_class(ds, MatClass::UInt16);
        }
        NumVec::U32(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_u32_data(&col).with_shape(&shape);
            set_class(ds, MatClass::UInt32);
        }
        NumVec::U64(row_major) => {
            let col = transpose::transpose_scalars(rows, cols, &row_major);
            ds.with_u64_data(&col).with_shape(&shape);
            set_class(ds, MatClass::UInt64);
        }
    }
}

fn apply_char_string(ds: &mut DatasetBuilder, s: &str) {
    let units = utf16::encode_utf16(s);
    let n = units.len() as u64;
    if n == 0 {
        emit_empty(ds, MatClass::Char, &[0, 0]);
        return;
    }
    ds.with_u16_data(&units).with_shape(&[n, 1]);
    set_class(ds, MatClass::Char);
    set_char_decode(ds);
}

fn emit_empty(ds: &mut DatasetBuilder, class: MatClass, matlab_dims: &[usize]) {
    builder::emit_empty_storage(ds, default_empty_encoding(), class, matlab_dims);
    set_class(ds, class);
    ds.set_attr("MATLAB_empty", AttrValue::U32(1));
}

fn set_class(ds: &mut DatasetBuilder, class: MatClass) {
    ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from(class.as_str())),
    );
}

fn set_logical_decode(ds: &mut DatasetBuilder) {
    ds.set_attr("MATLAB_int_decode", AttrValue::I32(1));
}

fn set_char_decode(ds: &mut DatasetBuilder) {
    ds.set_attr("MATLAB_int_decode", AttrValue::I32(2));
}

struct RefsAccumulator {
    next_id: u64,
    pending: VecDeque<(String, Value)>,
}

impl RefsAccumulator {
    fn new() -> Self {
        Self {
            next_id: 0,
            pending: VecDeque::new(),
        }
    }

    fn intern(&mut self, value: Value) -> String {
        let name = format!("ref_{:016x}", self.next_id);
        self.next_id += 1;
        let path = format!("{REFS_GROUP}/{name}");
        self.pending.push_back((name, value));
        path
    }

    fn pop_front(&mut self) -> Option<(String, Value)> {
        self.pending.pop_front()
    }

    fn has_any(&self) -> bool {
        !self.pending.is_empty()
    }
}

const REFS_GROUP: &str = "#refs#";

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_engine::__private::type_builders::AttrSpec;
    use rstest::rstest;

    use super::*;
    use crate::ser::emit_with_builder;

    #[rstest]
    #[case::double(MatClass::Double)]
    #[case::single(MatClass::Single)]
    #[case::int8(MatClass::Int8)]
    #[case::int16(MatClass::Int16)]
    #[case::int32(MatClass::Int32)]
    #[case::int64(MatClass::Int64)]
    #[case::uint8(MatClass::UInt8)]
    #[case::uint16(MatClass::UInt16)]
    #[case::uint32(MatClass::UInt32)]
    #[case::uint64(MatClass::UInt64)]
    #[case::char(MatClass::Char)]
    #[case::logical(MatClass::Logical)]
    #[case::structure(MatClass::Struct)]
    #[case::cell(MatClass::Cell)]
    fn empty_marker_sets_only_matlab_class_and_matlab_empty_attrs(#[case] class: MatClass) {
        let mut ds = DatasetBuilder::new("x");
        emit_empty(&mut ds, class, &[0, 0]);
        let mut names: Vec<&str> = ds.attrs().iter().map(|(n, _)| n.as_str()).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["MATLAB_class", "MATLAB_empty"],
            "{class:?} empty marker has a non-MATLAB attribute set"
        );
    }

    #[test]
    fn empty_matrix_preserves_matlab_dims() {
        for (rows, cols) in [(0, 0), (0, 3), (3, 0)] {
            let mut ds = DatasetBuilder::new("m");
            apply_matrix(&mut ds, rows, cols, NumVec::F64(Vec::new()));
            assert_eq!(
                ds.staged_data().map(|data| data.as_deref().unwrap()),
                Some(
                    [rows as u64, cols as u64]
                        .iter()
                        .flat_map(|d| d.to_le_bytes())
                        .collect::<Vec<u8>>()
                        .as_slice()
                ),
                "{rows}x{cols} empty matrix records the wrong dimension vector"
            );
            assert!(
                ds.attrs().iter().any(|(n, _)| n == "MATLAB_empty"),
                "{rows}x{cols} empty matrix is not marked empty"
            );
        }
    }

    #[test]
    fn empty_cell_writes_zero_by_zero_marker() {
        let mut ds = DatasetBuilder::new("c");
        apply_cell(&mut ds, Vec::new(), &mut RefsAccumulator::new());
        assert_eq!(
            ds.staged_data().map(|data| data.as_deref().unwrap()),
            Some(
                [0u64, 0]
                    .iter()
                    .flat_map(|d| d.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .as_slice()
            ),
            "empty cell records the wrong dimension vector"
        );
        let attrs: Vec<(&str, AttrValue)> = ds
            .attrs()
            .iter()
            .map(|(name, spec)| {
                let AttrSpec::Value(value) = spec else {
                    panic!("empty cell has a pre-encoded {name:?} attribute");
                };
                (name.as_str(), value.clone())
            })
            .collect();
        assert_eq!(
            attrs,
            [
                ("MATLAB_class", AttrValue::AsciiString(String::from("cell"))),
                ("MATLAB_empty", AttrValue::U32(1)),
            ]
        );
    }

    #[test]
    fn empty_cell_matches_options_emitter_bytes() {
        let fields = || vec![(String::from("c"), Value::Cell(Vec::new()))];
        assert_eq!(
            emit_file(fields()).unwrap(),
            emit_with_builder::emit_file_with_options(fields(), &Options::default()).unwrap(),
        );
    }
}
