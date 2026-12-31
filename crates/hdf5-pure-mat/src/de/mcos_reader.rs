//! Parser and class decoders for MATLAB MCOS opaque objects stored under `#subsystem#/MCOS`.
//!
//! MATLAB stores opaque class instances (such as `string`, `datetime`, `duration`, `categorical`,
//! `table`, `timetable`, and `containers.Map`) and enumeration class metadata in a `FileWrapper__`
//! blob and cell heap under `#subsystem#/MCOS`. [`Mcos`] parses that store and resolves class
//! names, property blocks, and heap objects for [`super::reader`].

use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::ops::Range;

use hdf5_pure_core::{AttrValue, NumericKind};
use hdf5_pure_engine::{Dataset, File, Object};

use super::reader;
use crate::error::MatError;
use crate::string_object::{
    MATLAB_CLASS_STRING, MATLAB_OBJECT_DECODE_OPAQUE, MATLAB_STRING_SAVEOBJ_VERSION,
    MCOS_MAGIC_NUMBER,
};
use crate::table::TABLE_META_KEY;
use crate::utf16;
use crate::value::{ComplexNum, ComplexVec, MatValue, NumVec, ScalarNum};

/// Parsed `#subsystem#/MCOS` object store and its `FileWrapper__` metadata tables.
pub(super) struct Mcos {
    cells: Vec<Object>,
    wrapper: FileWrapper,
}

impl Mcos {
    /// Parses `#subsystem#/MCOS` from `file`, returning `Ok(None)` if `#subsystem#` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Hdf5`] if reading the `#subsystem#/MCOS` dataset or its metadata blob
    /// fails, or [`MatError::Custom`] if cell 0 is missing, is not a dataset, or contains a
    /// malformed `FileWrapper__` blob.
    pub(super) fn parse(file: &File) -> Result<Option<Self>, MatError> {
        let Ok(subsystem) = file.group("#subsystem#") else {
            return Ok(None);
        };
        let mcos = subsystem.dataset("MCOS").map_err(MatError::Hdf5)?;
        let cells = mcos.dereference().map_err(MatError::Hdf5)?;

        let blob = match cells.first() {
            Some(Object::Dataset(ds)) => ds.read::<u8>().map_err(MatError::Hdf5)?,
            Some(Object::Group(_)) => {
                return Err(MatError::Custom(String::from(
                    "#subsystem#/MCOS cell 0 is a group; expected the FileWrapper metadata blob",
                )));
            }
            Some(Object::NamedDatatype(_) | _) => {
                return Err(MatError::Custom(String::from(
                    "#subsystem#/MCOS cell 0 is not a dataset; expected the FileWrapper metadata \
                     blob",
                )));
            }
            None => {
                return Err(MatError::Custom(String::from(
                    "#subsystem#/MCOS store is empty; expected at least the FileWrapper blob",
                )));
            }
        };
        let wrapper = FileWrapper::parse(&blob)?;
        Ok(Some(Self { cells, wrapper }))
    }

    /// Resolves `class_id` to a MATLAB class name, prefixing its namespace when present.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `class_id` or its name-heap index is out of range, or
    /// [`MatError::Format`] if an index exceeds `usize::MAX`.
    pub(super) fn class_name(&self, class_id: Option<ClassId>) -> Result<String, MatError> {
        let class_id = class_id.map_or(0, |ClassId(class_id)| class_id.get());
        let entry = self
            .wrapper
            .classes
            .get(reader::usize_from_u32(class_id)?)
            .ok_or_else(|| MatError::Custom(format!("MCOS class id {class_id} out of range")))?;
        let name = self.name(entry.name)?;
        if entry.namespace.is_some() {
            Ok(format!("{}.{name}", self.name(entry.namespace)?))
        } else {
            Ok(name)
        }
    }

    /// Resolves the MATLAB class name of the object at `object_id`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `object_id`, its class ID, or a name-heap index is out of
    /// range, or [`MatError::Format`] if an index exceeds `usize::MAX`.
    pub(super) fn object_class_name(&self, object_id: ObjectId) -> Result<String, MatError> {
        self.class_name(self.object_record(object_id)?.class_id)
    }

    /// Resolves the property entries of the object at `object_id` from its `saveobj` or normal
    /// property block.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Custom`] if `object_id`, its property block ID, or a name-heap index is
    /// out of range, or if a property triple has an unknown field type. Returns [`MatError::Format`]
    /// if an index exceeds `usize::MAX`.
    pub(super) fn properties(&self, object_id: ObjectId) -> Result<Vec<PropRef>, MatError> {
        let record = self.object_record(object_id)?;
        let (blocks, PropertyBlockId(block_id)) = match record.properties {
            Some(PropertyBlockRef::Normal(block_id)) => (&self.wrapper.normal_blocks, block_id),
            Some(PropertyBlockRef::Saveobj(block_id)) => (&self.wrapper.saveobj_blocks, block_id),
            None => return Ok(Vec::new()),
        };
        let block = blocks
            .get(reader::usize_from_u32(block_id.get())?)
            .ok_or_else(|| {
                MatError::Custom(format!(
                    "MCOS object {} references property block {block_id} out of range",
                    object_id.0
                ))
            })?;

        let mut out = Vec::with_capacity(block.props.len());
        for triple in &block.props {
            let name = self.name(triple.name)?;
            let value = match triple.value {
                TripleValue::Heap(index) => PropValue::Heap(index),
                TripleValue::Inline(value) => PropValue::Inline(value),
                TripleValue::Name(index) => PropValue::Name(self.name(index)?),
                TripleValue::Unknown { field_type } => {
                    return Err(MatError::Custom(format!(
                        "MCOS property {name:?} has unknown field_type {field_type}"
                    )));
                }
            };
            out.push(PropRef { name, value });
        }
        Ok(out)
    }

    /// Returns the HDF5 object in `#subsystem#/MCOS` referenced by `value`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Format`] if `value` exceeds `usize::MAX`, or [`MatError::Custom`] if
    /// the mapped cell index overflows `usize` or is out of range.
    pub(super) fn heap_object(&self, HeapIndex(value): HeapIndex) -> Result<&Object, MatError> {
        let idx = MCOS_RESERVED_CELL_PREFIX
            .checked_add(reader::usize_from_u32(value)?)
            .ok_or_else(|| MatError::Custom(String::from("MCOS heap index overflow")))?;
        self.cells.get(idx).ok_or_else(|| {
            MatError::Custom(format!(
                "MCOS heap value {value} maps to cell {idx}, but the store has {} cells",
                self.cells.len()
            ))
        })
    }

    /// Resolves a 1-based name-heap `index`, returning an empty string for `None`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Format`] if `index - 1` exceeds `usize::MAX`, or [`MatError::Custom`]
    /// if `index` is out of range.
    pub(super) fn name(&self, index: Option<NameIndex>) -> Result<String, MatError> {
        let Some(NameIndex(index)) = index else {
            return Ok(String::new());
        };
        self.wrapper
            .names
            .get(reader::usize_from_u32(index.get() - 1)?)
            .cloned()
            .ok_or_else(|| MatError::Custom(format!("MCOS name index {index} out of range")))
    }

    /// Decodes a MATLAB `string` opaque dataset into a scalar [`MatValue::String`] or a cell of
    /// strings.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Hdf5`] if reading `ds` or its heap payload fails, [`MatError::Format`]
    /// if a stored dimension or index exceeds `usize::MAX`, [`MatError::Utf16Decode`] if the
    /// payload contains invalid UTF-16 code units, or [`MatError::Custom`] if the opaque metadata,
    /// object table entry, or `saveobj` payload is malformed.
    pub(super) fn decode_string(&self, ds: &Dataset) -> Result<MatValue, MatError> {
        let metadata = ds.read::<u32>().map_err(MatError::Hdf5)?;
        let object_ids = parse_opaque_metadata(&metadata)?.object_ids;

        let mut values: Vec<String> = Vec::new();
        for object_id in object_ids {
            let payload = self.saveobj_payload(ObjectId::parse(object_id)?)?;
            values.extend(decode_string_saveobj(&payload)?);
        }

        Ok(match <[String; 1]>::try_from(values) {
            Ok([single]) => MatValue::String(single),
            Err(values) => MatValue::Cell(values.into_iter().map(MatValue::String).collect()),
        })
    }

    fn object_record(&self, ObjectId(object_id): ObjectId) -> Result<&ObjectRecord, MatError> {
        self.wrapper
            .objects
            .get(reader::usize_from_u32(object_id.get())?)
            .ok_or_else(|| {
                MatError::Custom(format!(
                    "MCOS object id {object_id} out of range ({} objects)",
                    self.wrapper.objects.len().saturating_sub(1)
                ))
            })
    }

    fn saveobj_payload(&self, object_id: ObjectId) -> Result<Vec<u64>, MatError> {
        let props = self.properties(object_id)?;
        let Some(&PropValue::Heap(index)) = props.first().map(|prop| &prop.value) else {
            return Err(MatError::Custom(format!(
                "MCOS string object {} has no saveobj heap property",
                object_id.0
            )));
        };
        match self.heap_object(index)? {
            Object::Dataset(ds) => {
                let datatype = ds.datatype().map_err(MatError::Hdf5)?;
                if datatype.numeric_kind() != Some(NumericKind::U64) {
                    return Err(MatError::Custom(format!(
                        "MCOS saveobj heap value {} has datatype {datatype}; expected uint64",
                        index.0
                    )));
                }
                ds.read::<u64>().map_err(MatError::Hdf5)
            }
            Object::Group(_) => Err(MatError::Custom(format!(
                "MCOS saveobj heap value {} is a group; expected a dataset",
                index.0
            ))),
            Object::NamedDatatype(_) | _ => Err(MatError::Custom(format!(
                "MCOS saveobj heap value {} is not a dataset",
                index.0
            ))),
        }
    }
}

/// One-based index into the `FileWrapper__` name heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct NameIndex(NonZeroU32);

impl NameIndex {
    pub(super) fn new(index: u32) -> Option<Self> {
        NonZeroU32::new(index).map(Self)
    }
}

/// One-based index into the `FileWrapper__` class table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ClassId(NonZeroU32);

impl ClassId {
    pub(super) fn new(id: u32) -> Option<Self> {
        NonZeroU32::new(id).map(Self)
    }
}

/// One-based index into the `FileWrapper__` object table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ObjectId(NonZeroU32);

impl ObjectId {
    pub(super) fn parse(id: u32) -> Result<Self, MatError> {
        NonZeroU32::new(id).map(Self).ok_or_else(|| {
            MatError::Custom(String::from(
                "opaque object id 0 is invalid (ids are 1-based)",
            ))
        })
    }
}

/// Zero-based index into the `#subsystem#/MCOS` heap cells after the reserved prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct HeapIndex(u32);

/// Resolved MCOS property name and value reference.
pub(super) struct PropRef {
    pub(super) name: String,
    pub(super) value: PropValue,
}

/// Property payload read from an MCOS property triple.
pub(super) enum PropValue {
    Heap(HeapIndex),
    Inline(u32),
    Name(String),
}

/// Object IDs and class ID parsed from an MCOS opaque variable's `uint32` metadata array.
#[derive(Debug)]
pub(super) struct OpaqueMeta {
    pub(super) object_ids: Vec<u32>,
    pub(super) class_id: Option<ClassId>,
}

#[derive(Debug)]
struct FileWrapper {
    names: Vec<String>,
    classes: Vec<ClassEntry>,
    objects: Vec<ObjectRecord>,
    saveobj_blocks: Vec<PropBlock>,
    normal_blocks: Vec<PropBlock>,
}

impl FileWrapper {
    fn parse(blob: &[u8]) -> Result<Self, MatError> {
        let Some([_version, num_strings, offsets @ ..]) =
            records::<FILEWRAPPER_HEADER_WORDS>(blob).next()
        else {
            return Err(MatError::Custom(format!(
                "FileWrapper blob too short: {} bytes (need at least {FILEWRAPPER_HEADER_LEN})",
                blob.len()
            )));
        };
        let num_strings = reader::usize_from_u32(num_strings)?;
        let regions = Regions::parse(blob.len(), offsets)?;

        let names = parse_names(blob, regions.names, num_strings)?;
        let classes = parse_class_table(blob, regions.classes)?;
        let saveobj_blocks = parse_property_blocks(blob, regions.saveobj_properties)?;
        let objects = parse_object_table(blob, regions.objects)?;
        let normal_blocks = parse_property_blocks(blob, regions.normal_properties)?;

        Ok(Self {
            names,
            classes,
            objects,
            saveobj_blocks,
            normal_blocks,
        })
    }
}

#[derive(Debug)]
struct ClassEntry {
    namespace: Option<NameIndex>,
    name: Option<NameIndex>,
}

#[derive(Debug)]
struct ObjectRecord {
    class_id: Option<ClassId>,
    properties: Option<PropertyBlockRef>,
}

#[derive(Debug)]
struct PropBlock {
    props: Vec<Triple>,
}

#[derive(Debug)]
struct Triple {
    name: Option<NameIndex>,
    value: TripleValue,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PropertyBlockRef {
    Normal(PropertyBlockId),
    Saveobj(PropertyBlockId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TripleValue {
    Heap(HeapIndex),
    Inline(u32),
    Name(Option<NameIndex>),
    Unknown { field_type: u32 },
}

impl TripleValue {
    fn parse(field_type: u32, value: u32) -> Self {
        match field_type {
            FIELD_TYPE_NAME => Self::Name(NameIndex::new(value)),
            FIELD_TYPE_HEAP => Self::Heap(HeapIndex(value)),
            FIELD_TYPE_INLINE => Self::Inline(value),
            field_type => Self::Unknown { field_type },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PropertyBlockId(NonZeroU32);

impl PropertyBlockId {
    fn new(id: u32) -> Option<Self> {
        NonZeroU32::new(id).map(Self)
    }
}

struct Regions {
    names: Range<usize>,
    classes: Range<usize>,
    saveobj_properties: Range<usize>,
    objects: Range<usize>,
    normal_properties: Range<usize>,
}

impl Regions {
    fn parse(blob_len: usize, offsets: [u32; FILEWRAPPER_NUM_OFFSETS]) -> Result<Self, MatError> {
        let mut ends = [0usize; FILEWRAPPER_NUM_OFFSETS];
        for (i, (end, offset)) in ends.iter_mut().zip(offsets).enumerate() {
            let offset = reader::usize_from_u32(offset)?;
            if offset > blob_len {
                return Err(MatError::Custom(format!(
                    "FileWrapper region offset {i} = {offset} exceeds blob length {blob_len}"
                )));
            }
            *end = offset;
        }
        let [decoded @ .., _, _, _] = ends;
        let [names_end, classes_end, saveobj_end, objects_end, normal_end] = decoded;
        if names_end < FILEWRAPPER_HEADER_LEN {
            return Err(MatError::Custom(String::from(
                "FileWrapper name-heap offset overlaps the header",
            )));
        }
        if !decoded.is_sorted() {
            return Err(MatError::Custom(String::from(
                "FileWrapper region offsets are not non-decreasing",
            )));
        }
        Ok(Self {
            names: FILEWRAPPER_HEADER_LEN..names_end,
            classes: names_end..classes_end,
            saveobj_properties: classes_end..saveobj_end,
            objects: saveobj_end..objects_end,
            normal_properties: objects_end..normal_end,
        })
    }
}

/// Converts an inline MCOS property word to `bool` for `0` or `1`, or `u32` otherwise.
pub(super) fn inline_to_scalar(value: u32) -> ScalarNum {
    if value <= 1 {
        ScalarNum::Bool(value != 0)
    } else {
        ScalarNum::U32(value)
    }
}

/// Decodes resolved MCOS object properties into class-specific [`MatValue`] layouts.
///
/// # Errors
///
/// Returns [`MatError::Custom`] if a `string`, `datetime`, or `duration` property has an
/// unexpected kind or malformed `saveobj` payload, [`MatError::Format`] if a `string` payload
/// dimension or length exceeds `usize::MAX`, or [`MatError::Utf16Decode`] if a `string` payload
/// contains invalid UTF-16 code units.
pub(super) fn decode_object_fields(
    class_name: String,
    fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    match class_name.as_str() {
        "string" => decode_string_object(fields),
        "datetime" => decode_datetime(class_name, fields),
        "duration" => decode_duration(class_name, fields),
        "categorical" => Ok(decode_categorical(class_name, fields)),
        "table" => Ok(decode_table(class_name, fields)),
        "timetable" => Ok(decode_timetable(class_name, fields)),
        "containers.Map" => Ok(decode_containermap(class_name, fields)),
        _ => Ok(MatValue::Opaque { class_name, fields }),
    }
}

/// Builds the [`MatValue::Opaque`] layout consumed by [`crate::MatEnum`].
pub(super) fn build_enum_value(class_name: String, names: Vec<String>) -> MatValue {
    let name_cells = names.into_iter().map(MatValue::String).collect();
    MatValue::Opaque {
        fields: vec![
            (
                String::from("class_name"),
                MatValue::String(class_name.clone()),
            ),
            (String::from("names"), MatValue::Cell(name_cells)),
        ],
        class_name,
    }
}

/// Parses an MCOS variable's `uint32` metadata array into its object IDs and class ID.
///
/// # Errors
///
/// Returns [`MatError::Format`] if the rank or a dimension exceeds `usize::MAX`, or
/// [`MatError::Custom`] if `data` has a wrong magic word, overflows the object count, or does not
/// match the length implied by its header.
pub(super) fn parse_opaque_metadata(data: &[u32]) -> Result<OpaqueMeta, MatError> {
    if data.len() < 3 {
        return Err(MatError::Custom(format!(
            "opaque metadata too short: {} words",
            data.len()
        )));
    }
    if data[0] != MCOS_MAGIC_NUMBER {
        return Err(MatError::Custom(format!(
            "opaque metadata magic mismatch: {:#x}",
            data[0]
        )));
    }
    let ndims = reader::usize_from_u32(data[1])?;
    let dims_end = 2usize
        .checked_add(ndims)
        .ok_or_else(|| MatError::Custom(String::from("opaque metadata ndims overflow")))?;
    let min_len = dims_end
        .checked_add(1)
        .ok_or_else(|| MatError::Custom(String::from("opaque metadata ndims overflow")))?;
    if data.len() < min_len {
        return Err(MatError::Custom(String::from(
            "opaque metadata truncated before object ids",
        )));
    }
    let num_objects = checked_product(&data[2..dims_end])?;
    let ids_end = dims_end
        .checked_add(num_objects)
        .ok_or_else(|| MatError::Custom(String::from("opaque metadata object count overflow")))?;
    let expected_len = ids_end
        .checked_add(1)
        .ok_or_else(|| MatError::Custom(String::from("opaque metadata object count overflow")))?;
    if data.len() != expected_len {
        return Err(MatError::Custom(format!(
            "opaque metadata length {} does not match header (expected {expected_len})",
            data.len(),
        )));
    }
    Ok(OpaqueMeta {
        object_ids: data[dims_end..ids_end].to_vec(),
        class_id: ClassId::new(data[ids_end]),
    })
}

/// Returns the raw `MATLAB_class` string attribute if present.
pub(super) fn raw_matlab_class(attrs: &BTreeMap<String, AttrValue>) -> Option<String> {
    attrs
        .get("MATLAB_class")
        .and_then(AttrValue::as_str)
        .map(String::from)
}

/// Returns the non-zero `MATLAB_object_decode` attribute value if present.
pub(super) fn matlab_object_decode(attrs: &BTreeMap<String, AttrValue>) -> Option<i64> {
    let v = attrs.get("MATLAB_object_decode")?.as_i64()?;
    (v != 0).then_some(v)
}

/// Returns `true` if `decode` selects MCOS opaque decoding (`3`).
pub(super) fn is_mcos_decode(decode: i64) -> bool {
    decode == i64::from(MATLAB_OBJECT_DECODE_OPAQUE)
}

/// Returns `true` if `class` and `decode` identify a MATLAB `string` object.
pub(super) fn is_string_class(class: &str, decode: i64) -> bool {
    is_mcos_decode(decode) && class == MATLAB_CLASS_STRING
}

fn parse_names(blob: &[u8], region: Range<usize>, num: usize) -> Result<Vec<String>, MatError> {
    let region = blob
        .get(region)
        .ok_or_else(|| MatError::Custom(String::from("FileWrapper name heap out of range")))?;
    let mut names = Vec::with_capacity(num.min(region.len()));
    let mut iter = region.split(|&b| b == 0);
    for _ in 0..num {
        let bytes = iter.next().ok_or_else(|| {
            MatError::Custom(String::from(
                "FileWrapper name heap ended before all names were read",
            ))
        })?;
        names.push(String::from_utf8_lossy(bytes).into_owned());
    }
    Ok(names)
}

fn parse_class_table(blob: &[u8], region: Range<usize>) -> Result<Vec<ClassEntry>, MatError> {
    Ok(records::<CLASS_ENTRY_WORDS>(region_bytes(blob, region)?)
        .map(|[namespace, name, _, _]| ClassEntry {
            namespace: NameIndex::new(namespace),
            name: NameIndex::new(name),
        })
        .collect())
}

fn parse_object_table(blob: &[u8], region: Range<usize>) -> Result<Vec<ObjectRecord>, MatError> {
    Ok(records::<OBJECT_ENTRY_WORDS>(region_bytes(blob, region)?)
        .map(
            |[class_id, _, _, saveobj_id, normalobj_id, _]| ObjectRecord {
                class_id: ClassId::new(class_id),
                properties: PropertyBlockId::new(saveobj_id)
                    .map(PropertyBlockRef::Saveobj)
                    .or_else(|| PropertyBlockId::new(normalobj_id).map(PropertyBlockRef::Normal)),
            },
        )
        .collect())
}

fn parse_property_blocks(blob: &[u8], region: Range<usize>) -> Result<Vec<PropBlock>, MatError> {
    let mut blocks = Vec::new();
    let mut pos = region.start;
    while pos + 4 <= region.end {
        let nprops = reader::usize_from_u32(read_u32(blob, pos)?)?;
        pos += 4;
        let triples_bytes = nprops
            .checked_mul(PROP_TRIPLE_WORDS * 4)
            .ok_or_else(|| MatError::Custom(String::from("MCOS property block size overflow")))?;
        let triples_end = pos
            .checked_add(triples_bytes)
            .ok_or_else(|| MatError::Custom(String::from("MCOS property block size overflow")))?;
        if triples_end > region.end {
            return Err(MatError::Custom(String::from(
                "MCOS property block overruns its region",
            )));
        }
        let props = records::<PROP_TRIPLE_WORDS>(region_bytes(blob, pos..triples_end)?)
            .map(|[name, field_type, value]| Triple {
                name: NameIndex::new(name),
                value: TripleValue::parse(field_type, value),
            })
            .collect();
        blocks.push(PropBlock { props });
        pos = triples_end.next_multiple_of(8);
    }
    Ok(blocks)
}

fn region_bytes(blob: &[u8], region: Range<usize>) -> Result<&[u8], MatError> {
    blob.get(region.clone())
        .ok_or_else(|| MatError::Custom(format!("FileWrapper region {region:?} out of range")))
}

fn records<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u32; N]> {
    let (words, _) = bytes.as_chunks::<4>();
    let (records, _) = words.as_chunks::<N>();
    records.iter().map(|record| record.map(u32::from_le_bytes))
}

fn read_u32(blob: &[u8], off: usize) -> Result<u32, MatError> {
    let bytes = off
        .checked_add(4)
        .and_then(|end| blob.get(off..end))
        .ok_or_else(|| MatError::Custom(format!("FileWrapper read past end at byte {off}")))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn decode_table(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    if let Some(MatValue::Struct(inner)) = take_field(&mut fields, "any") {
        fields = inner;
    }
    let columns = match take_field(&mut fields, "data") {
        Some(MatValue::Cell(cols)) => cols,
        Some(other) => vec![other],
        None => Vec::new(),
    };
    let names = field_strings(&mut fields, &["varnames", "varNames"]);
    let row_names = take_field(&mut fields, "rownames").map(cell_of_strings);
    let num_rows = take_field(&mut fields, "nrows");
    keyed_table(class_name, columns, &names, row_names, num_rows, None)
}

fn decode_timetable(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    if let Some(MatValue::Struct(inner)) = take_field(&mut fields, "any") {
        fields = inner;
    }
    let columns = match take_field(&mut fields, "data") {
        Some(MatValue::Cell(cols)) => cols,
        Some(other) => vec![other],
        None => Vec::new(),
    };
    let names = field_strings(&mut fields, &["varNames", "varnames"]);
    let row_times = take_field(&mut fields, "rowTimes");
    let num_rows = take_field(&mut fields, "numRows").or_else(|| take_field(&mut fields, "nrows"));
    let row_times = row_times.map(|rt| expand_row_times(rt, num_rows.as_ref()));
    keyed_table(class_name, columns, &names, None, num_rows, row_times)
}

/// Expands a regular timetable's `rowTimes` descriptor (`origin` with `sampleRate` or `stepSize`)
/// into explicit `datetime` or `duration` arrays, returning `row_times` unchanged otherwise.
fn expand_row_times(row_times: MatValue, num_rows: Option<&MatValue>) -> MatValue {
    let (MatValue::Struct(desc), Some(MatValue::Scalar(count))) = (&row_times, num_rows) else {
        return row_times;
    };
    let field = |name: &str| desc.iter().find(|(f, _)| f == name).map(|(_, v)| v);
    let first = |value: Option<&MatValue>, class: &str, prop: &str| match value {
        Some(MatValue::Opaque { class_name, fields }) if class_name == class => {
            fields.iter().find_map(|(f, v)| match v {
                MatValue::Vec1D(NumVec::F64(x)) if f == prop => x.first().copied(),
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
                | MatValue::Vec1D(_) => None,
            })
        }
        Some(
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
            | MatValue::Vec1D(_),
        )
        | None => None,
    };
    let set = |fields: &mut Vec<(String, MatValue)>, name: &str, values: Vec<f64>| {
        if let Some((_, v)) = fields.iter_mut().find(|(f, _)| f == name) {
            *v = MatValue::Vec1D(NumVec::F64(values));
        }
    };
    let Some(n) = count.to_integer::<usize>() else {
        return row_times;
    };
    let offsets: Vec<f64> = match (field("specifiedAsRate"), field("sampleRate")) {
        (Some(MatValue::Scalar(ScalarNum::Bool(true))), Some(MatValue::Scalar(fs))) => {
            let fs = scalar_to_f64(*fs);
            #[expect(
                clippy::cast_precision_loss,
                reason = "row indices of an in-memory timetable fit within f64 mantissa precision"
            )]
            (0..n).map(|k| k as f64 * 1000.0 / fs).collect()
        }
        (Some(MatValue::Scalar(ScalarNum::Bool(false))), _) => {
            let Some(step) = first(field("stepSize"), "duration", "millis") else {
                return row_times;
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "row indices of an in-memory timetable fit within f64 mantissa precision"
            )]
            (0..n).map(|k| k as f64 * step).collect()
        }
        _ => return row_times,
    };
    let origin = field("origin");
    let Some(MatValue::Opaque { class_name, fields }) = origin else {
        return row_times;
    };
    let mut fields = fields.clone();
    if let Some(hi) = first(origin, "datetime", "millis_utc") {
        let lo = first(origin, "datetime", "sub_ms").unwrap_or(0.0);
        let (millis, sub): (Vec<f64>, Vec<f64>) = offsets
            .iter()
            .map(|&t| {
                let sum = hi + t;
                let b = sum - hi;
                let err = (hi - (sum - b)) + (t - b) + lo;
                let high = sum + err;
                (high, err - (high - sum))
            })
            .unzip();
        set(&mut fields, "millis_utc", millis);
        set(&mut fields, "sub_ms", sub);
    } else if class_name == "duration" {
        let start = first(origin, "duration", "millis").unwrap_or(0.0);
        set(
            &mut fields,
            "millis",
            offsets.iter().map(|t| start + t).collect(),
        );
    } else {
        return row_times;
    }
    MatValue::Opaque {
        class_name: class_name.clone(),
        fields,
    }
}

fn keyed_table(
    class_name: String,
    columns: Vec<MatValue>,
    names: &[String],
    row_names: Option<MatValue>,
    num_rows: Option<MatValue>,
    row_times: Option<MatValue>,
) -> MatValue {
    let mut out: Vec<(String, MatValue)> = Vec::with_capacity(columns.len() + 1);
    for (i, col) in columns.into_iter().enumerate() {
        let name = names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("Var{}", i + 1));
        out.push((name, col));
    }
    let mut meta: Vec<(String, MatValue)> = Vec::new();
    if let Some(rn) = row_names {
        meta.push((String::from("row_names"), rn));
    }
    if let Some(rt) = row_times {
        meta.push((String::from("row_times"), rt));
    }
    if let Some(nr) = num_rows {
        meta.push((String::from("num_rows"), nr));
    }
    out.push((String::from(TABLE_META_KEY), MatValue::Struct(meta)));
    MatValue::Opaque {
        class_name,
        fields: out,
    }
}

fn field_strings(fields: &mut Vec<(String, MatValue)>, candidates: &[&str]) -> Vec<String> {
    for name in candidates {
        if let Some(value) = take_field(fields, name) {
            return matvalue_strings(value);
        }
    }
    Vec::new()
}

fn cell_of_strings(value: MatValue) -> MatValue {
    MatValue::Cell(
        matvalue_strings(value)
            .into_iter()
            .map(MatValue::String)
            .collect(),
    )
}

fn matvalue_strings(value: MatValue) -> Vec<String> {
    match value {
        MatValue::String(s) => vec![s],
        MatValue::Cell(elems) => elems
            .into_iter()
            .map(|e| match e {
                MatValue::String(s) => s,
                MatValue::Cell(_)
                | MatValue::ComplexMatrix { .. }
                | MatValue::ComplexScalar(_)
                | MatValue::ComplexVec1D(_)
                | MatValue::EmptyStructArray
                | MatValue::Matrix { .. }
                | MatValue::Opaque { .. }
                | MatValue::Scalar(_)
                | MatValue::Struct(_)
                | MatValue::StructArray { .. }
                | MatValue::Vec1D(_) => String::new(),
            })
            .collect(),
        MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Matrix { .. }
        | MatValue::Opaque { .. }
        | MatValue::Scalar(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }
        | MatValue::Vec1D(_) => Vec::new(),
    }
}

fn decode_string_object(mut fields: Vec<(String, MatValue)>) -> Result<MatValue, MatError> {
    let payload =
        take_field(&mut fields, "any").or_else(|| fields.into_iter().next().map(|(_, v)| v));
    let Some(value) = payload else {
        return Ok(MatValue::String(String::new()));
    };
    let units = matvalue_to_u64(value)?;
    let values = decode_string_saveobj(&units)?;
    Ok(match <[String; 1]>::try_from(values) {
        Ok([single]) => MatValue::String(single),
        Err(values) => MatValue::Cell(values.into_iter().map(MatValue::String).collect()),
    })
}

fn matvalue_to_u64(value: MatValue) -> Result<Vec<u64>, MatError> {
    match value {
        MatValue::Vec1D(NumVec::U64(v))
        | MatValue::Matrix {
            vec: NumVec::U64(v),
            ..
        } => Ok(v),
        MatValue::Scalar(ScalarNum::U64(v)) => Ok(vec![v]),
        other @ (MatValue::Cell(_)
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
        | MatValue::Vec1D(_)) => Err(MatError::Custom(format!(
            "string object payload is not a uint64 array (got {})",
            other.kind()
        ))),
    }
}

fn decode_datetime(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    let pairs = match take_field(&mut fields, "data") {
        Some(data) => complex_pairs(data, "datetime `data`")?,
        None => Vec::new(),
    };
    let (millis_utc, sub_ms): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();

    let mut out = vec![
        (
            String::from("millis_utc"),
            MatValue::Vec1D(NumVec::F64(millis_utc)),
        ),
        (String::from("sub_ms"), MatValue::Vec1D(NumVec::F64(sub_ms))),
    ];
    if let Some(tz) = take_field(&mut fields, "tz").or_else(|| take_field(&mut fields, "tmz")) {
        out.push((String::from("tz"), string_or_empty(tz)));
    }
    if let Some(fmt) = take_field(&mut fields, "fmt") {
        out.push((String::from("fmt"), string_or_empty(fmt)));
    }
    Ok(MatValue::Opaque {
        class_name,
        fields: out,
    })
}

fn decode_duration(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    let millis = match take_field(&mut fields, "millis") {
        Some(millis) => numeric_f64_vec(millis, "duration `millis`")?,
        None => Vec::new(),
    };
    let mut out = vec![(String::from("millis"), MatValue::Vec1D(NumVec::F64(millis)))];
    if let Some(fmt) = take_field(&mut fields, "fmt") {
        out.push((String::from("fmt"), string_or_empty(fmt)));
    }
    Ok(MatValue::Opaque {
        class_name,
        fields: out,
    })
}

fn decode_categorical(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    let codes = take_field(&mut fields, "codes")
        .map(flatten_to_1d)
        .unwrap_or_else(|| MatValue::Vec1D(NumVec::U32(Vec::new())));
    let categories = take_field(&mut fields, "categoryNames")
        .or_else(|| take_field(&mut fields, "categories"))
        .unwrap_or_else(|| MatValue::Cell(Vec::new()));
    let is_ordinal =
        take_field(&mut fields, "isOrdinal").unwrap_or(MatValue::Scalar(ScalarNum::Bool(false)));
    let is_protected =
        take_field(&mut fields, "isProtected").unwrap_or(MatValue::Scalar(ScalarNum::Bool(false)));

    MatValue::Opaque {
        class_name,
        fields: vec![
            (String::from("codes"), codes),
            (String::from("categories"), categories),
            (String::from("is_ordinal"), is_ordinal),
            (String::from("is_protected"), is_protected),
        ],
    }
}

/// Re-keys a `containers.Map` object from its `serialization.{keys, values}` struct into direct
/// key-value fields when keys are unique and match the value count, keeping `serialization`
/// intact otherwise.
fn decode_containermap(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    let Some(MatValue::Struct(mut ser)) = take_field(&mut fields, "serialization") else {
        return MatValue::Opaque { class_name, fields };
    };
    let (keys_raw, values_raw) =
        match (take_field(&mut ser, "keys"), take_field(&mut ser, "values")) {
            (Some(k), Some(v)) => (k, v),
            (k, v) => return containermap_lossless(class_name, fields, ser, k, v),
        };

    let key_strings = map_key_strings(&keys_raw);
    if key_strings.len() != value_split_count(&values_raw) || has_duplicate_key(&key_strings) {
        return containermap_lossless(class_name, fields, ser, Some(keys_raw), Some(values_raw));
    }

    let entries = key_strings
        .into_iter()
        .zip(map_values(values_raw))
        .collect();
    MatValue::Opaque {
        class_name,
        fields: entries,
    }
}

fn containermap_lossless(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
    mut ser: Vec<(String, MatValue)>,
    keys: Option<MatValue>,
    values: Option<MatValue>,
) -> MatValue {
    if let Some(k) = keys {
        ser.push((String::from("keys"), k));
    }
    if let Some(v) = values {
        ser.push((String::from("values"), v));
    }
    fields.push((String::from("serialization"), MatValue::Struct(ser)));
    MatValue::Opaque { class_name, fields }
}

fn map_key_strings(value: &MatValue) -> Vec<String> {
    match value {
        MatValue::String(s) => vec![s.clone()],
        MatValue::Scalar(s) => vec![scalar_key_string(s)],
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => numvec_key_strings(v),
        MatValue::Cell(elems) => elems
            .iter()
            .map(|e| match e {
                MatValue::String(s) => s.clone(),
                MatValue::Scalar(s) => scalar_key_string(s),
                MatValue::Cell(_)
                | MatValue::ComplexMatrix { .. }
                | MatValue::ComplexScalar(_)
                | MatValue::ComplexVec1D(_)
                | MatValue::EmptyStructArray
                | MatValue::Matrix { .. }
                | MatValue::Opaque { .. }
                | MatValue::Struct(_)
                | MatValue::StructArray { .. }
                | MatValue::Vec1D(_) => String::new(),
            })
            .collect(),
        MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::Struct(_)
        | MatValue::StructArray { .. } => Vec::new(),
    }
}

fn value_split_count(value: &MatValue) -> usize {
    match value {
        MatValue::Cell(elems) => elems.len(),
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => v.len(),
        MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::Scalar(_)
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. } => 1,
    }
}

fn has_duplicate_key(keys: &[String]) -> bool {
    let mut seen = BTreeSet::new();
    !keys.iter().all(|k| seen.insert(k.as_str()))
}

fn map_values(value: MatValue) -> Vec<MatValue> {
    match value {
        MatValue::Cell(elems) => elems,
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => numvec_to_scalars(v),
        other @ (MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::Scalar(_)
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }) => vec![other],
    }
}

fn scalar_key_string(s: &ScalarNum) -> String {
    match s {
        ScalarNum::F64(x) => format!("{x}"),
        ScalarNum::F32(x) => format!("{x}"),
        ScalarNum::I64(x) => x.to_string(),
        ScalarNum::I32(x) => x.to_string(),
        ScalarNum::I16(x) => x.to_string(),
        ScalarNum::I8(x) => x.to_string(),
        ScalarNum::U64(x) => x.to_string(),
        ScalarNum::U32(x) => x.to_string(),
        ScalarNum::U16(x) => x.to_string(),
        ScalarNum::U8(x) => x.to_string(),
        ScalarNum::Bool(b) => u8::from(*b).to_string(),
    }
}

fn numvec_key_strings(v: &NumVec) -> Vec<String> {
    match v {
        NumVec::F64(xs) => xs.iter().map(|x| format!("{x}")).collect(),
        NumVec::F32(xs) => xs.iter().map(|x| format!("{x}")).collect(),
        NumVec::I64(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::I32(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::I16(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::I8(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::U64(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::U32(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::U16(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::U8(xs) => xs.iter().map(ToString::to_string).collect(),
        NumVec::Bool(xs) => xs.iter().map(|b| u8::from(*b).to_string()).collect(),
    }
}

fn numvec_to_scalars(v: NumVec) -> Vec<MatValue> {
    v.into_scalars().map(MatValue::Scalar).collect()
}

fn take_field(fields: &mut Vec<(String, MatValue)>, name: &str) -> Option<MatValue> {
    let pos = fields.iter().position(|(n, _)| n == name)?;
    Some(fields.remove(pos).1)
}

fn string_or_empty(value: MatValue) -> MatValue {
    match value {
        MatValue::String(_) => value,
        MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Matrix { .. }
        | MatValue::Opaque { .. }
        | MatValue::Scalar(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }
        | MatValue::Vec1D(_) => MatValue::String(String::new()),
    }
}

fn numeric_f64_vec(value: MatValue, what: &str) -> Result<Vec<f64>, MatError> {
    match value {
        MatValue::Scalar(s) => Ok(vec![scalar_to_f64(s)]),
        MatValue::Vec1D(v) => Ok(numvec_to_f64(v)),
        MatValue::Matrix { vec, .. } => Ok(numvec_to_f64(vec)),
        other @ (MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }) => Err(MatError::Custom(format!(
            "expected a real numeric array for {what}, got {}",
            other.kind()
        ))),
    }
}

fn complex_pairs(value: MatValue, what: &str) -> Result<Vec<(f64, f64)>, MatError> {
    Ok(match value {
        MatValue::ComplexScalar(ComplexNum::F64(re, im)) => vec![(re, im)],
        MatValue::ComplexScalar(ComplexNum::F32(re, im)) => {
            vec![(f64::from(re), f64::from(im))]
        }
        MatValue::ComplexVec1D(ComplexVec::F64(pairs))
        | MatValue::ComplexMatrix {
            pairs: ComplexVec::F64(pairs),
            ..
        } => pairs,
        MatValue::ComplexVec1D(ComplexVec::F32(pairs))
        | MatValue::ComplexMatrix {
            pairs: ComplexVec::F32(pairs),
            ..
        } => pairs
            .into_iter()
            .map(|(r, i)| (f64::from(r), f64::from(i)))
            .collect(),
        MatValue::Scalar(s) => vec![(scalar_to_f64(s), 0.0)],
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => {
            numvec_to_f64(v).into_iter().map(|r| (r, 0.0)).collect()
        }
        other @ (MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }) => {
            return Err(MatError::Custom(format!(
                "expected a complex double array for {what}, got {}",
                other.kind()
            )));
        }
    })
}

fn flatten_to_1d(value: MatValue) -> MatValue {
    match value {
        MatValue::Matrix { vec, .. } => MatValue::Vec1D(vec),
        MatValue::Scalar(s) => MatValue::Vec1D(NumVec::from_single(s)),
        other @ (MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Opaque { .. }
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }
        | MatValue::Vec1D(_)) => other,
    }
}

fn numvec_to_f64(v: NumVec) -> Vec<f64> {
    match v {
        NumVec::F64(x) => x,
        NumVec::F32(x) => x.into_iter().map(f64::from).collect(),
        #[expect(
            clippy::cast_precision_loss,
            reason = "MATLAB represents MCOS numeric vectors as f64"
        )]
        NumVec::I64(x) => x.into_iter().map(|v| v as f64).collect(),
        NumVec::I32(x) => x.into_iter().map(f64::from).collect(),
        NumVec::I16(x) => x.into_iter().map(f64::from).collect(),
        NumVec::I8(x) => x.into_iter().map(f64::from).collect(),
        #[expect(
            clippy::cast_precision_loss,
            reason = "MATLAB represents MCOS numeric vectors as f64"
        )]
        NumVec::U64(x) => x.into_iter().map(|v| v as f64).collect(),
        NumVec::U32(x) => x.into_iter().map(f64::from).collect(),
        NumVec::U16(x) => x.into_iter().map(f64::from).collect(),
        NumVec::U8(x) => x.into_iter().map(f64::from).collect(),
        NumVec::Bool(x) => x.into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect(),
    }
}

fn scalar_to_f64(s: ScalarNum) -> f64 {
    match s {
        ScalarNum::F64(x) => x,
        ScalarNum::F32(x) => f64::from(x),
        #[expect(
            clippy::cast_precision_loss,
            reason = "MATLAB represents MCOS numeric scalars as f64"
        )]
        ScalarNum::I64(x) => x as f64,
        ScalarNum::I32(x) => f64::from(x),
        ScalarNum::I16(x) => f64::from(x),
        ScalarNum::I8(x) => f64::from(x),
        #[expect(
            clippy::cast_precision_loss,
            reason = "MATLAB represents MCOS numeric scalars as f64"
        )]
        ScalarNum::U64(x) => x as f64,
        ScalarNum::U32(x) => f64::from(x),
        ScalarNum::U16(x) => f64::from(x),
        ScalarNum::U8(x) => f64::from(x),
        ScalarNum::Bool(b) => {
            if b {
                1.0
            } else {
                0.0
            }
        }
    }
}

fn decode_string_saveobj(payload: &[u64]) -> Result<Vec<String>, MatError> {
    if payload.len() < 2 {
        return Err(MatError::Custom(String::from(
            "string saveobj payload too short",
        )));
    }
    if payload[0] != MATLAB_STRING_SAVEOBJ_VERSION {
        return Err(MatError::Custom(format!(
            "unsupported string saveobj version: {}",
            payload[0]
        )));
    }
    let ndims = reader::usize_from_u64(payload[1])?;
    let dims_end = 2usize
        .checked_add(ndims)
        .ok_or_else(|| MatError::Custom(String::from("string saveobj ndims overflow")))?;
    if payload.len() < dims_end {
        return Err(MatError::Custom(String::from(
            "string saveobj truncated before lengths",
        )));
    }
    let count = checked_product_u64(&payload[2..dims_end])?;
    let lens_end = dims_end
        .checked_add(count)
        .ok_or_else(|| MatError::Custom(String::from("string saveobj count overflow")))?;
    if payload.len() < lens_end {
        return Err(MatError::Custom(String::from(
            "string saveobj truncated before code units",
        )));
    }
    let lens = &payload[dims_end..lens_end];

    let mut total_units: usize = 0;
    for &len in lens {
        if len != u64::MAX {
            total_units = total_units
                .checked_add(reader::usize_from_u64(len)?)
                .ok_or_else(|| {
                    MatError::Custom(String::from("string saveobj unit count overflow"))
                })?;
        }
    }

    let words = &payload[lens_end..];
    if words.len() < total_units.div_ceil(4) {
        return Err(MatError::Custom(String::from(
            "string saveobj code-unit data is shorter than the declared lengths",
        )));
    }

    let mut units: Vec<u16> = Vec::with_capacity(total_units);
    'words: for &word in words {
        for shift in [0u32, 16, 32, 48] {
            if units.len() == total_units {
                break 'words;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "extracting one packed 16-bit UTF-16 code unit from a 64-bit word"
            )]
            units.push((word >> shift) as u16);
        }
    }

    let mut strings = Vec::with_capacity(lens.len());
    let mut pos = 0usize;
    for &len in lens {
        if len == u64::MAX {
            strings.push(String::new());
            continue;
        }
        let len = reader::usize_from_u64(len)?;
        let slice = &units[pos..pos + len];
        pos += len;
        strings.push(utf16::decode_utf16(slice)?);
    }
    Ok(strings)
}

fn checked_product(values: &[u32]) -> Result<usize, MatError> {
    let mut acc = 1usize;
    for &v in values {
        acc = acc
            .checked_mul(reader::usize_from_u32(v)?)
            .ok_or_else(|| MatError::Custom(String::from("opaque dimension product overflow")))?;
    }
    Ok(acc)
}

fn checked_product_u64(values: &[u64]) -> Result<usize, MatError> {
    let mut acc = 1usize;
    for &v in values {
        acc = acc.checked_mul(reader::usize_from_u64(v)?).ok_or_else(|| {
            MatError::Custom(String::from("string saveobj dimension product overflow"))
        })?;
    }
    Ok(acc)
}

/// Leading `#subsystem#/MCOS` cells reserved for the `FileWrapper__` blob and canonical empty
/// entry.
const MCOS_RESERVED_CELL_PREFIX: usize = 2;
/// Number of region-end byte offsets in the `FileWrapper__` header.
const FILEWRAPPER_NUM_OFFSETS: usize = 8;
const FILEWRAPPER_HEADER_WORDS: usize = 2 + FILEWRAPPER_NUM_OFFSETS;
const FILEWRAPPER_HEADER_LEN: usize = FILEWRAPPER_HEADER_WORDS * 4;
const CLASS_ENTRY_WORDS: usize = 4;
const OBJECT_ENTRY_WORDS: usize = 6;
const PROP_TRIPLE_WORDS: usize = 3;
const FIELD_TYPE_NAME: u32 = 0;
const FIELD_TYPE_HEAP: u32 = 1;
const FIELD_TYPE_INLINE: u32 = 2;

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use rstest::rstest;

    use super::*;
    use crate::string_object;

    #[test]
    fn parses_production_string_filewrapper_blob() {
        let blob = string_object::build_string_filewrapper_metadata(1);
        let fw = FileWrapper::parse(&blob).unwrap();

        assert_eq!(fw.names, vec![String::from("any"), String::from("string")]);

        assert_eq!(fw.classes.len(), 2);
        assert_eq!(fw.classes[1].namespace, None);
        assert_eq!(fw.classes[1].name, NameIndex::new(2));

        assert_eq!(fw.objects.len(), 2);
        assert_eq!(fw.objects[1].class_id, ClassId::new(1));
        assert_eq!(
            fw.objects[1].properties,
            PropertyBlockId::new(1).map(PropertyBlockRef::Saveobj)
        );

        assert_eq!(fw.saveobj_blocks.len(), 2);
        let block = &fw.saveobj_blocks[1];
        assert_eq!(block.props.len(), 1);
        assert_eq!(block.props[0].value, TripleValue::Heap(HeapIndex(0)));
    }

    #[test]
    fn parses_string_filewrapper_blob_with_zero_trailing_offsets() {
        let mut blob = string_object::build_string_filewrapper_metadata(1);
        let Some([.., dynamic_properties_end, _, _]) =
            records::<FILEWRAPPER_HEADER_WORDS>(&blob).next()
        else {
            panic!("the production blob has a header");
        };
        blob.truncate(reader::usize_from_u32(dynamic_properties_end).unwrap());
        blob[FILEWRAPPER_HEADER_LEN - 2 * 4..FILEWRAPPER_HEADER_LEN].fill(0);
        let fw = FileWrapper::parse(&blob).unwrap();

        assert_eq!(fw.names, vec![String::from("any"), String::from("string")]);
        assert_eq!(fw.classes.len(), 2);
        assert_eq!(fw.classes[1].name, NameIndex::new(2));
        assert_eq!(fw.objects.len(), 2);
        assert_eq!(fw.objects[1].class_id, ClassId::new(1));
        assert_eq!(
            fw.objects[1].properties,
            PropertyBlockId::new(1).map(PropertyBlockRef::Saveobj)
        );
        assert_eq!(fw.saveobj_blocks.len(), 2);
        assert_eq!(fw.saveobj_blocks[1].props.len(), 1);
        assert_eq!(
            fw.saveobj_blocks[1].props[0].value,
            TripleValue::Heap(HeapIndex(0))
        );
    }

    #[test]
    fn parses_multi_object_production_blob() {
        let blob = string_object::build_string_filewrapper_metadata(3);
        let fw = FileWrapper::parse(&blob).unwrap();
        assert_eq!(fw.objects.len(), 4);
        for id in 1..=3u32 {
            assert_eq!(fw.objects[id as usize].class_id, ClassId::new(1));
            assert_eq!(
                fw.objects[id as usize].properties,
                PropertyBlockId::new(id).map(PropertyBlockRef::Saveobj)
            );
        }
        assert_eq!(fw.saveobj_blocks.len(), 4);
        for id in 1..=3u32 {
            let block = &fw.saveobj_blocks[id as usize];
            assert_eq!(block.props[0].value, TripleValue::Heap(HeapIndex(id - 1)));
        }
    }

    #[test]
    fn rejects_short_blob() {
        let err = FileWrapper::parse(&[0u8; 8]).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "FileWrapper blob too short: 8 bytes (need at least 40)"
        );
    }

    #[test]
    fn class_id_zero_is_out_of_range_in_an_empty_class_table() {
        let mcos = Mcos {
            cells: Vec::new(),
            wrapper: FileWrapper {
                names: Vec::new(),
                classes: Vec::new(),
                objects: Vec::new(),
                saveobj_blocks: Vec::new(),
                normal_blocks: Vec::new(),
            },
        };
        let err = mcos.class_name(None).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, "MCOS class id 0 out of range");
    }

    #[test]
    fn inline_to_scalar_maps_zero_and_one_to_bool_and_larger_to_u32() {
        assert!(matches!(inline_to_scalar(0), ScalarNum::Bool(false)));
        assert!(matches!(inline_to_scalar(1), ScalarNum::Bool(true)));
        assert!(matches!(inline_to_scalar(7), ScalarNum::U32(7)));
    }

    #[test]
    fn parse_opaque_metadata_extracts_ids_and_class() {
        let meta = [MCOS_MAGIC_NUMBER, 2, 1, 1, 4, 2];
        let parsed = parse_opaque_metadata(&meta).unwrap();
        assert_eq!(parsed.object_ids, vec![4]);
        assert_eq!(parsed.class_id, ClassId::new(2));
    }

    #[test]
    fn parse_opaque_metadata_rejects_bad_magic() {
        let meta = [0x1234_5678, 2, 1, 1, 1, 1];
        let err = parse_opaque_metadata(&meta).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, "opaque metadata magic mismatch: 0x12345678");
    }

    fn str_cell(items: &[&str]) -> MatValue {
        MatValue::Cell(
            items
                .iter()
                .map(|s| MatValue::String(String::from(*s)))
                .collect(),
        )
    }

    fn f64_cell(items: &[f64]) -> MatValue {
        MatValue::Cell(
            items
                .iter()
                .map(|x| MatValue::Scalar(ScalarNum::F64(*x)))
                .collect(),
        )
    }

    fn serialization(keys: MatValue, values: MatValue) -> Vec<(String, MatValue)> {
        vec![(
            String::from("serialization"),
            MatValue::Struct(vec![
                (String::from("keys"), keys),
                (String::from("values"), values),
            ]),
        )]
    }

    #[test]
    fn containermap_rekeys_to_key_value_fields() {
        let v = decode_containermap(
            String::from("containers.Map"),
            serialization(str_cell(&["a", "b"]), f64_cell(&[1.0, 2.0])),
        );
        let MatValue::Opaque { fields, .. } = v else {
            panic!("expected re-keyed opaque, got {}", v.kind());
        };
        let names: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert!(!names.contains(&"serialization"));
    }

    #[test]
    fn containermap_falls_back_losslessly_on_count_mismatch() {
        let v = decode_containermap(
            String::from("containers.Map"),
            serialization(str_cell(&["a", "b"]), f64_cell(&[1.0])),
        );
        let MatValue::Opaque { fields, .. } = v else {
            panic!("expected lossless opaque, got {}", v.kind());
        };
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].0, "serialization");
    }

    #[test]
    fn containermap_falls_back_losslessly_on_duplicate_keys() {
        let v = decode_containermap(
            String::from("containers.Map"),
            serialization(f64_cell(&[1.0, 1.0]), str_cell(&["x", "y"])),
        );
        let MatValue::Opaque { fields, .. } = v else {
            panic!("expected lossless opaque, got {}", v.kind());
        };
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].0, "serialization");
    }

    #[rstest]
    #[case::fraction(2.5)]
    #[case::negative(-1.0)]
    #[case::nan(f64::NAN)]
    #[case::infinity(f64::INFINITY)]
    fn row_times_stay_a_descriptor_for_an_invalid_row_count(#[case] count: f64) {
        let descriptor = MatValue::Struct(vec![
            (
                String::from("origin"),
                MatValue::Opaque {
                    class_name: String::from("duration"),
                    fields: vec![(
                        String::from("millis"),
                        MatValue::Vec1D(NumVec::F64(vec![0.0])),
                    )],
                },
            ),
            (
                String::from("sampleRate"),
                MatValue::Scalar(ScalarNum::F64(1.0)),
            ),
            (
                String::from("specifiedAsRate"),
                MatValue::Scalar(ScalarNum::Bool(true)),
            ),
        ]);
        assert_eq!(
            expand_row_times(
                descriptor.clone(),
                Some(&MatValue::Scalar(ScalarNum::F64(count)))
            ),
            descriptor
        );
    }

    // Expected bits from MATLAB `timetable(zeros(3,1), 'SampleRate', 3, 'StartTime', datetime(2026,1,15,8,0,0.1234567))`.
    #[test]
    fn sample_rate_row_times_match_matlab_bits() {
        let f = |bits: u64| MatValue::Vec1D(NumVec::F64(vec![f64::from_bits(bits)]));
        let origin = MatValue::Opaque {
            class_name: String::from("datetime"),
            fields: vec![
                (String::from("millis_utc"), f(0x4279_bc0a_b247_b74f)),
                (String::from("sub_ms"), f(0xbf16_d5cf_aad0_0000)),
            ],
        };
        let desc = MatValue::Struct(vec![
            (String::from("origin"), origin),
            (
                String::from("sampleRate"),
                MatValue::Scalar(ScalarNum::F64(3.0)),
            ),
            (
                String::from("specifiedAsRate"),
                MatValue::Scalar(ScalarNum::Bool(true)),
            ),
        ]);
        let MatValue::Opaque { fields, .. } =
            expand_row_times(desc, Some(&MatValue::Scalar(ScalarNum::F64(3.0))))
        else {
            panic!("row times were not expanded");
        };
        let bits = |name: &str| {
            let value = &fields.iter().find(|(f, _)| f == name).unwrap().1;
            let MatValue::Vec1D(NumVec::F64(x)) = value else {
                panic!("unexpected {}", value.kind());
            };
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(
            bits("millis_utc"),
            [
                0x4279_bc0a_b247_b74f,
                0x4279_bc0a_b25c_8ca4,
                0x4279_bc0a_b271_61f9
            ]
        );
        assert_eq!(
            bits("sub_ms"),
            [
                0xbf16_d5cf_aad0_0000,
                0xbed8_07a5_5900_0000,
                0x3f13_d4da_ffb0_0000
            ]
        );
    }
}
