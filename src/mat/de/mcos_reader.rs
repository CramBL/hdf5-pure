//! Reader for MATLAB's MCOS opaque-object subsystem (`#subsystem#`).
//!
//! MATLAB stores its non-builtin classes — the modern `string`, plus
//! `datetime`, `duration`, `categorical`, `table`, `containers.Map`, … — as
//! `mxOPAQUE_CLASS` objects (`MATLAB_object_decode = 3`). The object's data does
//! not live on its own dataset; instead the dataset carries a small `uint32`
//! metadata array that names one or more *object ids*, and the actual property
//! data is interned in the hidden `#subsystem#/MCOS` store.
//!
//! # The `#subsystem#/MCOS` store
//!
//! `#subsystem#/MCOS` is a `FileWrapper__` object-reference dataset; dereferenced
//! it yields a cell array laid out as
//! `[metadata blob, canonical empty, <property-value heap…>, <trailing shared
//! cells>]`. The two leading cells are reserved ([`MCOS_RESERVED_CELL_PREFIX`]),
//! which is the source of the `+2` heap offset below.
//!
//! Cell 0 is a `uint8` **FileWrapper metadata blob** describing every opaque
//! object in the file. Its byte layout (little-endian `u32` throughout,
//! cross-validated against the `matio`, `MatFileHandler`, and `foreverallama`
//! parsers, and against this crate's own writer):
//!
//! - bytes `0..4`   `version` (2..=4; this crate writes 4)
//! - bytes `4..8`   `num_strings` — count of names in the heap
//! - bytes `8..40`  eight `u32` **region offsets** (byte offsets from blob start)
//! - bytes `40..`   the **name heap**: `num_strings` NUL-terminated names
//!   (1-based indices; index 0 means "absent")
//!
//! followed by five region tables delimited by the offsets, in this order:
//!
//! | region | range | meaning |
//! |--------|-------|---------|
//! | names  | `40 .. offsets[0]` | name heap |
//! | R1     | `offsets[0] .. offsets[1]` | **class table** (`namespace_idx, name_idx, 0, 0` per class) |
//! | R2     | `offsets[1] .. offsets[2]` | **type-1 / "saveobj" property table** |
//! | R3     | `offsets[2] .. offsets[3]` | **object table** (`class_id, 0, 0, saveobj_id, normalobj_id, dep_id`) |
//! | R4     | `offsets[3] .. offsets[4]` | **type-2 / "normal" property table** |
//! | R5     | `offsets[4] .. offsets[5]` | dynamic-property table (unused here) |
//!
//! The class and object tables carry a leading reserved entry (ids are 1-based).
//! Each property table is a sequence of blocks `[nprops, (name_idx, field_type,
//! value)…]` padded to an 8-byte boundary; an object reaches its block via the
//! `saveobj_id` (R2) or `normalobj_id` (R4) from its object record. A property's
//! `field_type` selects how `value` is read: `0` → a name-heap index (an
//! enumeration-member/string name), `1` → a 0-based index into the property
//! heap (resolved as cell `value + 2`), `2` → an inline integer/logical.
//!
//! # What this module decodes
//!
//! The modern `string` class keeps a dedicated decoder (its `saveobj` payload is
//! a self-describing `uint64` blob). `datetime`, `duration`, and `categorical`
//! are decoded from their resolved properties. Every other opaque class is
//! surfaced losslessly as [`MatValue::Opaque`] (class name plus raw properties)
//! rather than misread or refused outright.

use alloc::collections::BTreeMap;
use core::num::NonZeroU32;
use core::ops::Range;

use hdf5_pure_format::__private::Narrow;

use crate::AttrValue;
use crate::DType;
use crate::Dataset;
use crate::File;
use crate::Object;
use crate::mat::error::MatError;
use crate::mat::string_object::{
    MATLAB_CLASS_STRING, MATLAB_OBJECT_DECODE_OPAQUE, MATLAB_STRING_SAVEOBJ_VERSION,
    MCOS_MAGIC_NUMBER,
};
use crate::mat::value::{ComplexNum, ComplexVec, MatValue, NumVec, ScalarNum};

/// Number of reserved cells at the front of the `#subsystem#/MCOS` cell array
/// before the property-value heap: the `FileWrapper__` metadata blob (cell 0)
/// and the canonical-empty placeholder (cell 1). A `field_type == 1` property
/// whose stored value is the 0-based heap index `v` therefore lives at cell
/// `MCOS_RESERVED_CELL_PREFIX + v`.
const MCOS_RESERVED_CELL_PREFIX: usize = 2;

/// `u32` words of the fixed FileWrapper blob header before the name heap
/// begins: `(version, num_strings, region offsets…)`.
const FILEWRAPPER_HEADER_WORDS: usize = 2 + FILEWRAPPER_NUM_OFFSETS;

/// Length of the fixed FileWrapper blob header in bytes.
const FILEWRAPPER_HEADER_LEN: usize = FILEWRAPPER_HEADER_WORDS * 4;

/// Number of `u32` region offsets in the FileWrapper header (bytes 8..40).
const FILEWRAPPER_NUM_OFFSETS: usize = 8;

/// `u32` words per class-table entry: `(namespace_idx, name_idx, reserved,
/// reserved)`.
const CLASS_ENTRY_WORDS: usize = 4;

/// `u32` words per object-table entry: `(class_id, reserved, reserved,
/// saveobj_id, normalobj_id, dependency_id)`.
const OBJECT_ENTRY_WORDS: usize = 6;

/// `u32` words per property triple: `(name_idx, field_type, value)`.
const PROP_TRIPLE_WORDS: usize = 3;

/// `field_type` selecting a name-heap index (an enumeration-member or string
/// name): `value` is a 1-based index into the name heap.
const FIELD_TYPE_NAME: u32 = 0;
/// `field_type` selecting a property-heap cell: `value` is a 0-based index into
/// the property-value heap (resolved as cell `value + 2`).
const FIELD_TYPE_HEAP: u32 = 1;
/// `field_type` selecting an inline literal: `value` is an integer/logical
/// stored directly in the triple.
const FIELD_TYPE_INLINE: u32 = 2;

/// The parsed `#subsystem#/MCOS` opaque-object store for one file.
///
/// Holds the dereferenced MCOS cell array (the property-value heap) and the
/// parsed [`FileWrapper`] metadata. Opaque parent datasets index into it by
/// object id. Parsed once per file and shared across every opaque dataset read.
pub(crate) struct Mcos {
    cells: Vec<Object>,
    wrapper: FileWrapper,
}

/// The parsed FileWrapper metadata blob (cell 0 of the MCOS store).
struct FileWrapper {
    /// Name heap; `names[i]` is 1-based name index `i + 1`.
    names: Vec<String>,
    /// Class table; index 0 is the reserved leading entry, so a 1-based
    /// `class_id` indexes directly.
    classes: Vec<ClassEntry>,
    /// Object table; index 0 is the reserved leading entry, so a 1-based
    /// `object_id` indexes directly.
    objects: Vec<ObjectRecord>,
    /// Type-1 ("saveobj") property blocks; block 0 is the reserved leading
    /// block, so a 1-based `saveobj_id` indexes directly.
    saveobj_blocks: Vec<PropBlock>,
    /// Type-2 ("normal") property blocks; block 0 is the reserved leading
    /// block, so a 1-based `normalobj_id` indexes directly.
    normal_blocks: Vec<PropBlock>,
}

/// One class-table entry: a package/namespace name and the class name.
struct ClassEntry {
    namespace: Option<NameIndex>,
    name: Option<NameIndex>,
}

/// One object-table entry.
struct ObjectRecord {
    class_id: Option<ClassId>,
    /// The block that holds the object's properties, `None` for an object
    /// without any.
    properties: Option<PropertyBlockRef>,
    #[expect(
        dead_code,
        reason = "dependency_id (R5 dynamic-property link) is parsed for completeness; \
                  the decoded value classes do not use dynamic properties yet"
    )]
    dependency_id: u32,
}

/// One property block: the property triples for a single object.
struct PropBlock {
    props: Vec<Triple>,
}

/// One property triple: the property name and its typed value reference.
struct Triple {
    name: Option<NameIndex>,
    value: TripleValue,
}

/// A property block of one of the two property tables, the `saveobj_id` or
/// the `normalobj_id` of an object record.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PropertyBlockRef {
    /// A block of the type-2 ("normal") table.
    Normal(PropertyBlockId),
    /// A block of the type-1 ("saveobj") table.
    Saveobj(PropertyBlockId),
}

/// The value of a property triple, as its `field_type` selects.
#[derive(Clone, Copy, Debug, PartialEq)]
enum TripleValue {
    /// `field_type` 1: an index into the property-value heap.
    Heap(HeapIndex),
    /// `field_type` 2: an integer or logical stored in the triple.
    Inline(u32),
    /// `field_type` 0: a name-heap string, such as an enumeration member.
    Name(Option<NameIndex>),
    /// A `field_type` this reader does not decode. Reading a property that has
    /// it is an error.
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

/// A 1-based index into the name heap.
///
/// MATLAB writes index 0 for an absent name, which [`NameIndex::new`] parses
/// as `None`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NameIndex(NonZeroU32);

impl NameIndex {
    pub(crate) fn new(index: u32) -> Option<Self> {
        NonZeroU32::new(index).map(Self)
    }
}

/// A 1-based class id, the position of an entry in the class table.
///
/// Id 0 is the reserved leading entry, which [`ClassId::new`] parses as
/// `None`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClassId(NonZeroU32);

impl ClassId {
    pub(crate) fn new(id: u32) -> Option<Self> {
        NonZeroU32::new(id).map(Self)
    }
}

/// A 1-based object id, the position of an entry in the object table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ObjectId(NonZeroU32);

impl ObjectId {
    /// Parses an object id that opaque metadata refers to. Id 0 is the
    /// reserved leading entry, which no object refers to, and is an error.
    pub(crate) fn parse(id: u32) -> Result<Self, MatError> {
        NonZeroU32::new(id).map(Self).ok_or_else(|| {
            MatError::Custom("opaque object id 0 is invalid (ids are 1-based)".into())
        })
    }
}

/// A 1-based property block id, the position of a block in its property
/// table. Id 0 is the reserved leading block, and an object record holds it
/// for a table the object has no block in.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PropertyBlockId(NonZeroU32);

impl PropertyBlockId {
    fn new(id: u32) -> Option<Self> {
        NonZeroU32::new(id).map(Self)
    }
}

/// A 0-based index into the property-value heap, which starts after the
/// reserved cells of the MCOS store. [`Mcos::heap_object`] resolves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HeapIndex(u32);

/// A property resolved to its name and a reference to its value.
pub(crate) struct PropRef {
    pub(crate) name: String,
    pub(crate) value: PropValue,
}

/// How a resolved property's value is reached.
pub(crate) enum PropValue {
    /// A property-heap value (resolve via [`Mcos::heap_object`]).
    Heap(HeapIndex),
    /// An inline integer/logical literal.
    Inline(u32),
    /// A name-heap string (enumeration member / string property).
    Name(String),
}

impl Mcos {
    /// Parse the `#subsystem#/MCOS` store, or `Ok(None)` if the file has no
    /// `#subsystem#` group (a file with no opaque objects).
    pub(crate) fn parse(file: &File) -> Result<Option<Self>, MatError> {
        let subsystem = match file.group("#subsystem#") {
            Ok(g) => g,
            // No subsystem group: the file holds no opaque objects.
            Err(_) => return Ok(None),
        };
        let mcos = subsystem.dataset("MCOS").map_err(MatError::Hdf5)?;
        let cells = mcos.dereference().map_err(MatError::Hdf5)?;

        // Cell 0 is the FileWrapper metadata blob (a uint8 array).
        let blob = match cells.first() {
            Some(Object::Dataset(d)) => d.read_u8().map_err(MatError::Hdf5)?,
            Some(Object::Group(_)) => {
                return Err(MatError::Custom(
                    "#subsystem#/MCOS cell 0 is a group; expected the FileWrapper metadata blob"
                        .into(),
                ));
            }
            Some(_) => {
                return Err(MatError::Custom(
                    "#subsystem#/MCOS cell 0 is not a dataset; expected the FileWrapper metadata \
                     blob"
                        .into(),
                ));
            }
            None => {
                return Err(MatError::Custom(
                    "#subsystem#/MCOS store is empty; expected at least the FileWrapper blob"
                        .into(),
                ));
            }
        };
        let wrapper = FileWrapper::parse(&blob)?;
        Ok(Some(Self { cells, wrapper }))
    }

    /// The full class name for a class id (e.g. `"datetime"`,
    /// `"containers.Map"`). `None`, class id 0, looks up the reserved leading
    /// entry of the class table.
    pub(crate) fn class_name(&self, class_id: Option<ClassId>) -> Result<String, MatError> {
        let class_id = class_id.map_or(0, |ClassId(class_id)| class_id.get());
        let entry = self
            .wrapper
            .classes
            .get(class_id.to_usize()?)
            .ok_or_else(|| MatError::Custom(format!("MCOS class id {class_id} out of range")))?;
        let name = self.name(entry.name)?;
        if entry.namespace.is_some() {
            Ok(format!("{}.{name}", self.name(entry.namespace)?))
        } else {
            Ok(name)
        }
    }

    /// The class name of an object, resolved through its object record's
    /// `class_id`.
    pub(crate) fn object_class_name(&self, object_id: ObjectId) -> Result<String, MatError> {
        self.class_name(self.object_record(object_id)?.class_id)
    }

    /// Resolve every property of an object to its name and value reference, in
    /// declaration order. Picks the type-1 (`saveobj`) or type-2 (`normal`)
    /// block as the object record dictates.
    pub(crate) fn properties(&self, object_id: ObjectId) -> Result<Vec<PropRef>, MatError> {
        let record = self.object_record(object_id)?;
        let (blocks, PropertyBlockId(block_id)) = match record.properties {
            Some(PropertyBlockRef::Normal(block_id)) => (&self.wrapper.normal_blocks, block_id),
            Some(PropertyBlockRef::Saveobj(block_id)) => (&self.wrapper.saveobj_blocks, block_id),
            None => return Ok(Vec::new()),
        };
        let block = blocks.get(block_id.get().to_usize()?).ok_or_else(|| {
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

    /// The property-heap cell for a `field_type == 1` heap value.
    pub(crate) fn heap_object(&self, HeapIndex(value): HeapIndex) -> Result<&Object, MatError> {
        let idx = MCOS_RESERVED_CELL_PREFIX
            .checked_add(value.to_usize()?)
            .ok_or_else(|| MatError::Custom("MCOS heap index overflow".into()))?;
        self.cells.get(idx).ok_or_else(|| {
            MatError::Custom(format!(
                "MCOS heap value {value} maps to cell {idx}, but the store has {} cells",
                self.cells.len()
            ))
        })
    }

    /// The object record for an object id.
    fn object_record(&self, ObjectId(object_id): ObjectId) -> Result<&ObjectRecord, MatError> {
        self.wrapper
            .objects
            .get(object_id.get().to_usize()?)
            .ok_or_else(|| {
                MatError::Custom(format!(
                    "MCOS object id {object_id} out of range ({} objects)",
                    self.wrapper.objects.len().saturating_sub(1)
                ))
            })
    }

    /// Look up a name-heap index. `None`, MATLAB's index 0 for an absent name,
    /// resolves to the empty string.
    pub(crate) fn name(&self, index: Option<NameIndex>) -> Result<String, MatError> {
        let Some(NameIndex(index)) = index else {
            return Ok(String::new());
        };
        self.wrapper
            .names
            .get((index.get() - 1).to_usize()?)
            .cloned()
            .ok_or_else(|| MatError::Custom(format!("MCOS name index {index} out of range")))
    }

    /// Decode a `MATLAB_class = "string"` opaque dataset.
    ///
    /// `string` keeps a dedicated path: its `saveobj` payload is a
    /// self-describing `uint64` blob in the property heap rather than a set of
    /// named properties, so this path decodes it directly.
    pub(crate) fn decode_string(&self, ds: &Dataset) -> Result<MatValue, MatError> {
        let metadata = ds.read_u32().map_err(MatError::Hdf5)?;
        let object_ids = parse_opaque_metadata(&metadata)?.object_ids;

        // A single object can encode a string array, and a dataset can name
        // several objects; collect every decoded value.
        let mut values: Vec<String> = Vec::new();
        for object_id in object_ids {
            let payload = self.saveobj_payload(ObjectId::parse(object_id)?)?;
            values.extend(decode_string_saveobj(&payload)?);
        }

        // A single value becomes a scalar `String`; zero values (empty `0×0
        // string`) or a genuine string array become a cell of strings.
        Ok(match values.len() {
            1 => MatValue::String(values.pop().expect("len checked")),
            _ => MatValue::Cell(values.into_iter().map(MatValue::String).collect()),
        })
    }

    /// Read the saveobj `uint64` payload of a string object.
    ///
    /// A string object has one saveobj property, which refers to the heap cell
    /// that holds the payload. The heap also holds the properties of other
    /// objects, so the cell does not follow from the object id.
    fn saveobj_payload(&self, object_id: ObjectId) -> Result<Vec<u64>, MatError> {
        let props = self.properties(object_id)?;
        let Some(&PropValue::Heap(index)) = props.first().map(|prop| &prop.value) else {
            return Err(MatError::Custom(format!(
                "MCOS string object {} has no saveobj heap property",
                object_id.0
            )));
        };
        match self.heap_object(index)? {
            Object::Dataset(d) => {
                // The saveobj payload is always a `uint64` array. Refuse any
                // other datatype rather than letting `read_u64` widen a narrower
                // or floating-point cell into `u64`.
                let dtype = d.dtype().map_err(MatError::Hdf5)?;
                if dtype != DType::U64 {
                    return Err(MatError::Custom(format!(
                        "MCOS saveobj heap value {} has datatype {dtype}; expected uint64",
                        index.0
                    )));
                }
                d.read_u64().map_err(MatError::Hdf5)
            }
            Object::Group(_) => Err(MatError::Custom(format!(
                "MCOS saveobj heap value {} is a group; expected a dataset",
                index.0
            ))),
            _ => Err(MatError::Custom(format!(
                "MCOS saveobj heap value {} is not a dataset",
                index.0
            ))),
        }
    }
}

impl FileWrapper {
    /// Parse the FileWrapper metadata blob (cell 0 of the MCOS store).
    fn parse(blob: &[u8]) -> Result<Self, MatError> {
        // The version is not gated: the region layout is self-describing via
        // the offsets, so a 2..=4 version parses uniformly.
        let Some([_version, num_strings, offsets @ ..]) =
            records::<FILEWRAPPER_HEADER_WORDS>(blob).next()
        else {
            return Err(MatError::Custom(format!(
                "FileWrapper blob too short: {} bytes (need at least {FILEWRAPPER_HEADER_LEN})",
                blob.len()
            )));
        };
        let num_strings = num_strings.to_usize()?;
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

/// The byte ranges of the five regions this reader decodes, in the order they
/// follow the FileWrapper header.
///
/// [`Regions::parse`] carves them from the header's region offsets. Every range
/// lies inside the blob, the name heap starts after the header, and each region
/// starts where the one before it ends. The dynamic-property table and the two
/// regions after it are not decoded.
struct Regions {
    names: Range<usize>,
    classes: Range<usize>,
    saveobj_properties: Range<usize>,
    objects: Range<usize>,
    normal_properties: Range<usize>,
}

impl Regions {
    /// Carves the regions from the eight region offsets of the header. Each
    /// offset is the byte position, from the start of the blob, where a region
    /// ends and the next one starts.
    fn parse(blob_len: usize, offsets: [u32; FILEWRAPPER_NUM_OFFSETS]) -> Result<Self, MatError> {
        let mut ends = [0usize; FILEWRAPPER_NUM_OFFSETS];
        for (i, (end, offset)) in ends.iter_mut().zip(offsets).enumerate() {
            let offset = offset.to_usize()?;
            if offset > blob_len {
                return Err(MatError::Custom(format!(
                    "FileWrapper region offset {i} = {offset} exceeds blob length {blob_len}"
                )));
            }
            *end = offset;
        }
        // The last three offsets close the dynamic-property table and the two
        // regions after it, which this reader does not decode. MATLAB R2022b
        // writes the last two as zero, so the order is checked for the decoded ones.
        let [decoded @ .., _, _, _] = ends;
        let [names_end, classes_end, saveobj_end, objects_end, normal_end] = decoded;
        if names_end < FILEWRAPPER_HEADER_LEN {
            return Err(MatError::Custom(
                "FileWrapper name-heap offset overlaps the header".into(),
            ));
        }
        if !decoded.is_sorted() {
            return Err(MatError::Custom(
                "FileWrapper region offsets are not non-decreasing".into(),
            ));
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

/// Parse `num` NUL-terminated names from the name-heap region.
fn parse_names(blob: &[u8], region: Range<usize>, num: usize) -> Result<Vec<String>, MatError> {
    let region = blob
        .get(region)
        .ok_or_else(|| MatError::Custom("FileWrapper name heap out of range".into()))?;
    let mut names = Vec::with_capacity(num);
    let mut iter = region.split(|&b| b == 0);
    for _ in 0..num {
        let bytes = iter.next().ok_or_else(|| {
            MatError::Custom("FileWrapper name heap ended before all names were read".into())
        })?;
        // Names are ASCII identifiers; decode lossily rather than fail the whole
        // read on an unexpected byte.
        names.push(String::from_utf8_lossy(bytes).into_owned());
    }
    Ok(names)
}

/// Parse the class table. The leading reserved entry is kept as `classes[0]` so
/// a 1-based `class_id` indexes directly.
fn parse_class_table(blob: &[u8], region: Range<usize>) -> Result<Vec<ClassEntry>, MatError> {
    Ok(records::<CLASS_ENTRY_WORDS>(region_bytes(blob, region)?)
        .map(|[namespace, name, _, _]| ClassEntry {
            namespace: NameIndex::new(namespace),
            name: NameIndex::new(name),
        })
        .collect())
}

/// Parse the object table. The leading reserved entry is kept as `objects[0]` so
/// a 1-based `object_id` indexes directly.
fn parse_object_table(blob: &[u8], region: Range<usize>) -> Result<Vec<ObjectRecord>, MatError> {
    Ok(records::<OBJECT_ENTRY_WORDS>(region_bytes(blob, region)?)
        .map(
            |[class_id, _, _, saveobj_id, normalobj_id, dependency_id]| ObjectRecord {
                class_id: ClassId::new(class_id),
                // MATLAB sets one of the two block ids. The `saveobj` block
                // takes precedence over a normal block.
                properties: PropertyBlockId::new(saveobj_id)
                    .map(PropertyBlockRef::Saveobj)
                    .or_else(|| PropertyBlockId::new(normalobj_id).map(PropertyBlockRef::Normal)),
                dependency_id,
            },
        )
        .collect())
}

/// Parse a property-table region into blocks. Each block is `[nprops,
/// (name_idx, field_type, value)…]` padded to an 8-byte boundary; the region
/// opens with a reserved empty block (kept as block 0).
fn parse_property_blocks(blob: &[u8], region: Range<usize>) -> Result<Vec<PropBlock>, MatError> {
    let mut blocks = Vec::new();
    let mut pos = region.start;
    while pos + 4 <= region.end {
        let nprops = read_u32(blob, pos)?.to_usize()?;
        pos += 4;
        let triples_bytes = nprops
            .checked_mul(PROP_TRIPLE_WORDS * 4)
            .ok_or_else(|| MatError::Custom("MCOS property block size overflow".into()))?;
        let triples_end = pos
            .checked_add(triples_bytes)
            .ok_or_else(|| MatError::Custom("MCOS property block size overflow".into()))?;
        if triples_end > region.end {
            return Err(MatError::Custom(
                "MCOS property block overruns its region".into(),
            ));
        }
        let props = records::<PROP_TRIPLE_WORDS>(region_bytes(blob, pos..triples_end)?)
            .map(|[name, field_type, value]| Triple {
                name: NameIndex::new(name),
                value: TripleValue::parse(field_type, value),
            })
            .collect();
        blocks.push(PropBlock { props });
        // Pad to the next 8-byte boundary (absolute offset in the blob).
        pos = triples_end.next_multiple_of(8);
    }
    Ok(blocks)
}

/// The bytes of a region that [`Regions::parse`] placed inside the blob.
fn region_bytes(blob: &[u8], region: Range<usize>) -> Result<&[u8], MatError> {
    blob.get(region.clone())
        .ok_or_else(|| MatError::Custom(format!("FileWrapper region {region:?} out of range")))
}

/// Split `bytes` into records of `N` little-endian `u32` words. A partial
/// record at the end is left out.
fn records<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u32; N]> {
    let (words, _) = bytes.as_chunks::<4>();
    let (records, _) = words.as_chunks::<N>();
    records.iter().map(|record| record.map(u32::from_le_bytes))
}

/// Read a little-endian `u32` at byte offset `off`, bounds-checked.
fn read_u32(blob: &[u8], off: usize) -> Result<u32, MatError> {
    let bytes = blob
        .get(off..off + 4)
        .ok_or_else(|| MatError::Custom(format!("FileWrapper read past end at byte {off}")))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Turn an inline `field_type == 2` literal into a scalar: `0`/`1` are MATLAB
/// logicals, anything else a `uint32`.
pub(crate) fn inline_to_scalar(value: u32) -> ScalarNum {
    if value <= 1 {
        ScalarNum::Bool(value != 0)
    } else {
        ScalarNum::U32(value)
    }
}

/// Finish an opaque object given its class name and resolved properties:
/// dispatch to a typed decoder, or fall back to a lossless [`MatValue::Opaque`].
pub(crate) fn decode_object_fields(
    class_name: String,
    fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    match class_name.as_str() {
        "string" => decode_string_object(fields),
        "datetime" => decode_datetime(class_name, fields),
        "duration" => decode_duration(class_name, fields),
        "categorical" => decode_categorical(class_name, fields),
        "table" => Ok(decode_table(class_name, fields)),
        "timetable" => Ok(decode_timetable(class_name, fields)),
        "containers.Map" => Ok(decode_containermap(class_name, fields)),
        // Every other opaque class (`dictionary`, user classdefs, …) is surfaced
        // losslessly with its raw properties.
        _ => Ok(MatValue::Opaque { class_name, fields }),
    }
}

/// Build the decoded value for an MCOS enumeration array from its resolved
/// class name and per-element member names.
///
/// The result is a [`MatValue::Opaque`] carrying `class_name` and a `names` cell
/// of strings, so it deserializes into [`MatEnum`](crate::mat::MatEnum) (or any
/// struct with those fields) directly. The reader detects and assembles the
/// enumeration instance itself (it is stored as a group of metadata datasets,
/// not as a heap property set), so this is kept separate from
/// [`decode_object_fields`].
pub(crate) fn build_enum_value(class_name: String, names: Vec<String>) -> MatValue {
    let name_cells = names.into_iter().map(MatValue::String).collect();
    MatValue::Opaque {
        fields: vec![
            (
                "class_name".to_owned(),
                MatValue::String(class_name.clone()),
            ),
            ("names".to_owned(), MatValue::Cell(name_cells)),
        ],
        class_name,
    }
}

/// The reserved property name under which a decoded `table` / `timetable`
/// carries its row metadata (row names or row times, and the row count).
///
/// Collision-safety rests on the full reserved string being one no real table
/// would use, not on the leading `@` (MATLAB *can* produce `@`-prefixed
/// variable names under `VariableNamingRule='preserve'`); the key is only ever
/// matched exactly, never by prefix. The deserializer filters this entry out of
/// every ordinary struct/map target, so only [`MatTable`](crate::mat::MatTable)
/// / [`MatTimetable`](crate::mat::MatTimetable) observe it.
pub(crate) const TABLE_META_KEY: &str = "@__hdf5_pure_table_meta__";

/// Re-key a decoded `table` so each column is addressable by its MATLAB
/// variable name.
///
/// A `table` object resolves to the properties `data` (a cell of column
/// values), `varnames` (the variable names), `rownames`, `nrows`, plus shape
/// and `props` metadata. This pairs each `data` column with its name, so the
/// table deserializes straight into a struct whose fields are the columns (and
/// feeds the public [`MatTable`](crate::mat::MatTable) view). Row names and the
/// row count are attached under [`TABLE_META_KEY`].
fn decode_table(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    // A timetable wraps its payload in a single `any` struct; a table exposes
    // its properties directly. Unwrap defensively so both layouts work.
    if let Some(MatValue::Struct(inner)) = take_field(&mut fields, "any") {
        fields = inner;
    }
    let columns = match take_field(&mut fields, "data") {
        Some(MatValue::Cell(cols)) => cols,
        // A single-column table may surface the column directly.
        Some(other) => vec![other],
        None => Vec::new(),
    };
    let names = field_strings(&mut fields, &["varnames", "varNames"]);
    // Normalize row names to a cell of strings (a single row name can arrive as
    // a bare string), mirroring how variable names are flattened.
    let row_names = take_field(&mut fields, "rownames").map(cell_of_strings);
    let num_rows = take_field(&mut fields, "nrows");
    keyed_table(class_name, columns, &names, row_names, num_rows, None)
}

/// Re-key a decoded `timetable` like [`decode_table`], additionally carrying the
/// row-time vector (a `datetime` / `duration` column) under [`TABLE_META_KEY`].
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

/// Expand the row times of a timetable built from a sample rate or time step.
///
/// MATLAB stores them as a struct of `origin` (a `datetime` or `duration`),
/// `specifiedAsRate`, `sampleRate` and `stepSize` (a `duration`). Row `k` lies
/// `k * 1000 / sampleRate` or `k * stepSize` milliseconds after `origin`, in
/// the order MATLAB computes it. For a `datetime` the sum is a double-double
/// like MATLAB's, normalized so `millis_utc` and `sub_ms` match its high and
/// low parts. Anything else, such as a `calendarDuration` step, is returned
/// unchanged.
fn expand_row_times(row_times: MatValue, num_rows: Option<&MatValue>) -> MatValue {
    let (MatValue::Struct(desc), Some(MatValue::Scalar(n))) = (&row_times, num_rows) else {
        return row_times;
    };
    let field = |name: &str| desc.iter().find(|(f, _)| f == name).map(|(_, v)| v);
    // The first element of a property of a decoded `datetime` / `duration`.
    let first = |value: Option<&MatValue>, class: &str, prop: &str| match value {
        Some(MatValue::Opaque { class_name, fields }) if class_name == class => {
            fields.iter().find_map(|(f, v)| match v {
                MatValue::Vec1D(NumVec::F64(x)) if f == prop => x.first().copied(),
                _ => None,
            })
        }
        _ => None,
    };
    let set = |fields: &mut Vec<(String, MatValue)>, name: &str, values: Vec<f64>| {
        if let Some((_, v)) = fields.iter_mut().find(|(f, _)| f == name) {
            *v = MatValue::Vec1D(NumVec::F64(values));
        }
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the row count is a whole number that MATLAB stores as a double"
    )]
    let n = scalar_to_f64(n.clone()) as usize;
    let offsets: Vec<f64> = match (field("specifiedAsRate"), field("sampleRate")) {
        (Some(MatValue::Scalar(ScalarNum::Bool(true))), Some(MatValue::Scalar(fs))) => {
            let fs = scalar_to_f64(fs.clone());
            (0..n).map(|k| k as f64 * 1000.0 / fs).collect()
        }
        (Some(MatValue::Scalar(ScalarNum::Bool(false))), _) => {
            match first(field("stepSize"), "duration", "millis") {
                Some(step) => (0..n).map(|k| k as f64 * step).collect(),
                None => return row_times,
            }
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
        // A start of 0 can be stored without a value, MATLAB reads it as 0.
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

/// Build the column-keyed opaque value shared by [`decode_table`] and
/// [`decode_timetable`].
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
        // Fall back to MATLAB's own default name when a name is missing.
        let name = names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("Var{}", i + 1));
        out.push((name, col));
    }
    let mut meta: Vec<(String, MatValue)> = Vec::new();
    if let Some(rn) = row_names {
        meta.push(("row_names".to_owned(), rn));
    }
    if let Some(rt) = row_times {
        meta.push(("row_times".to_owned(), rt));
    }
    if let Some(nr) = num_rows {
        meta.push(("num_rows".to_owned(), nr));
    }
    out.push((TABLE_META_KEY.to_owned(), MatValue::Struct(meta)));
    MatValue::Opaque {
        class_name,
        fields: out,
    }
}

/// Resolve a cell-of-strings property (trying each candidate name) to a list of
/// strings, used for `varnames` / `rownames`.
fn field_strings(fields: &mut Vec<(String, MatValue)>, candidates: &[&str]) -> Vec<String> {
    for name in candidates {
        if let Some(value) = take_field(fields, name) {
            return matvalue_strings(value);
        }
    }
    Vec::new()
}

/// Normalize a string-bearing property to a `cell` of strings, so a single
/// row/variable name (stored as a bare string) still deserializes as a list.
fn cell_of_strings(value: MatValue) -> MatValue {
    MatValue::Cell(
        matvalue_strings(value)
            .into_iter()
            .map(MatValue::String)
            .collect(),
    )
}

/// Flatten a string-bearing property — a `cell` of strings, a single string, or
/// an empty value — into a `Vec<String>`.
fn matvalue_strings(value: MatValue) -> Vec<String> {
    match value {
        MatValue::String(s) => vec![s],
        MatValue::Cell(elems) => elems
            .into_iter()
            .map(|e| match e {
                MatValue::String(s) => s,
                _ => String::new(),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Decode a nested `string` object from its resolved properties.
///
/// Unlike a top-level `string` dataset (decoded directly from the parent
/// dataset's metadata by [`Mcos::decode_string`]), a `string` reached as a
/// nested object — e.g. a `string` column inside a table's `data` cell — arrives
/// here as a property set: a single property (named `any`) carrying the
/// self-describing `uint64` saveobj payload. Decode that payload the same way.
fn decode_string_object(mut fields: Vec<(String, MatValue)>) -> Result<MatValue, MatError> {
    // The saveobj payload is the object's sole property; prefer the canonical
    // `any` name but fall back to the first property for resilience.
    let payload =
        take_field(&mut fields, "any").or_else(|| fields.into_iter().next().map(|(_, v)| v));
    let units = match payload {
        Some(value) => matvalue_to_u64(value)?,
        // A propertyless `string` object is the empty string.
        None => return Ok(MatValue::String(String::new())),
    };
    let mut values = decode_string_saveobj(&units)?;
    Ok(match values.len() {
        1 => MatValue::String(values.pop().expect("len checked")),
        _ => MatValue::Cell(values.into_iter().map(MatValue::String).collect()),
    })
}

/// Extract the backing `uint64` payload of a `string` object's saveobj
/// property. The payload is always stored as a `uint64` array.
fn matvalue_to_u64(value: MatValue) -> Result<Vec<u64>, MatError> {
    match value {
        MatValue::Vec1D(NumVec::U64(v)) => Ok(v),
        MatValue::Matrix {
            vec: NumVec::U64(v),
            ..
        } => Ok(v),
        MatValue::Scalar(ScalarNum::U64(v)) => Ok(vec![v]),
        other => Err(MatError::Custom(format!(
            "string object payload is not a uint64 array (got {})",
            other.kind()
        ))),
    }
}

/// Decode a `datetime` object. Its `data` property is a complex `double` whose
/// real part is milliseconds since the Unix epoch (1970-01-01 UTC) and whose
/// imaginary part is a sub-millisecond correction. Both halves are surfaced raw
/// and losslessly (`millis_utc`, `sub_ms`); `tz`/`fmt` are display metadata.
fn decode_datetime(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    // An empty `datetime` (e.g. `NaT(0,0)` or a zero-row timetable's row-times)
    // can be stored with no `data` property; decode that as an empty datetime
    // rather than aborting the whole-file read.
    let pairs = match take_field(&mut fields, "data") {
        Some(data) => complex_pairs(data, "datetime `data`")?,
        None => Vec::new(),
    };
    // Split the (real, imag) pairs into parallel vectors in a single pass.
    let (millis_utc, sub_ms): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();

    let mut out = vec![
        (
            "millis_utc".to_owned(),
            MatValue::Vec1D(NumVec::F64(millis_utc)),
        ),
        ("sub_ms".to_owned(), MatValue::Vec1D(NumVec::F64(sub_ms))),
    ];
    // `tz` is sometimes named `tmz`; carry whichever is present.
    if let Some(tz) = take_field(&mut fields, "tz").or_else(|| take_field(&mut fields, "tmz")) {
        out.push(("tz".to_owned(), string_or_empty(tz)));
    }
    if let Some(fmt) = take_field(&mut fields, "fmt") {
        out.push(("fmt".to_owned(), string_or_empty(fmt)));
    }
    Ok(MatValue::Opaque {
        class_name,
        fields: out,
    })
}

/// Decode a `duration` object. Its `millis` property is a real `double` in
/// milliseconds; `fmt` is a display unit.
fn decode_duration(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    // An empty or default-constructed `duration` (e.g. `duration.empty` or a
    // zero-row timetable's row-times) is stored by MATLAB with no `millis`
    // property at all; decode that as an empty duration rather than erroring,
    // which would otherwise abort the whole-file read.
    let millis = match take_field(&mut fields, "millis") {
        Some(millis) => numeric_f64_vec(millis, "duration `millis`")?,
        None => Vec::new(),
    };
    let mut out = vec![("millis".to_owned(), MatValue::Vec1D(NumVec::F64(millis)))];
    if let Some(fmt) = take_field(&mut fields, "fmt") {
        out.push(("fmt".to_owned(), string_or_empty(fmt)));
    }
    Ok(MatValue::Opaque {
        class_name,
        fields: out,
    })
}

/// Decode a `categorical` object: integer `codes` (1-based, `0` =
/// `<undefined>`), the `categoryNames` cell, and the inline `isOrdinal` /
/// `isProtected` logicals.
fn decode_categorical(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
) -> Result<MatValue, MatError> {
    // An empty or fully-default categorical (e.g. `categorical({})`) is stored
    // by MATLAB with *no* properties at all, so `codes` can be legitimately
    // absent. Decode that as an empty categorical (empty codes, no categories)
    // rather than erroring, which would otherwise abort the whole-file read.
    let codes = take_field(&mut fields, "codes")
        .map(flatten_to_1d)
        .unwrap_or_else(|| MatValue::Vec1D(NumVec::U32(Vec::new())));
    let categories = take_field(&mut fields, "categoryNames")
        .or_else(|| take_field(&mut fields, "categories"))
        .unwrap_or(MatValue::Cell(Vec::new()));
    let is_ordinal =
        take_field(&mut fields, "isOrdinal").unwrap_or(MatValue::Scalar(ScalarNum::Bool(false)));
    let is_protected =
        take_field(&mut fields, "isProtected").unwrap_or(MatValue::Scalar(ScalarNum::Bool(false)));

    Ok(MatValue::Opaque {
        class_name,
        fields: vec![
            ("codes".to_owned(), codes),
            ("categories".to_owned(), categories),
            ("is_ordinal".to_owned(), is_ordinal),
            ("is_protected".to_owned(), is_protected),
        ],
    })
}

/// Re-key a decoded `containers.Map` so it deserializes straight into a Rust map.
///
/// A `containers.Map` object resolves to a single `serialization` property: a
/// struct holding parallel `keys` and `values` (plus `keyType` / `valueType` /
/// `uniformity` metadata). This pairs each key with its value, presenting the
/// map as a `key -> value` field set so it deserializes directly into a
/// `HashMap<String, V>` / `BTreeMap<String, V>` or a matching struct.
///
/// Keys are presented as strings: `char` / `string` keys verbatim, numeric keys
/// formatted (`1.0 -> "1"`, `1.5 -> "1.5"`). The MATLAB key/value *type*
/// metadata is not surfaced; the Rust type a value deserializes into is the
/// type information that matters. An object without the expected `serialization`
/// struct falls back to the lossless raw property map.
fn decode_containermap(class_name: String, mut fields: Vec<(String, MatValue)>) -> MatValue {
    let mut ser = match take_field(&mut fields, "serialization") {
        Some(MatValue::Struct(inner)) => inner,
        // No serialization struct: surface whatever properties exist losslessly.
        _ => return MatValue::Opaque { class_name, fields },
    };
    let (keys_raw, values_raw) =
        match (take_field(&mut ser, "keys"), take_field(&mut ser, "values")) {
            (Some(k), Some(v)) => (k, v),
            // A serialization struct missing `keys` or `values` is malformed;
            // surface the raw properties rather than emit a half/empty map.
            (k, v) => return containermap_lossless(class_name, fields, ser, k, v),
        };

    let key_strings = map_key_strings(&keys_raw);
    // A well-formed `containers.Map` stores `values` as a cell with exactly one
    // element per key, and its keys are unique (and so stringify uniquely). If
    // either invariant fails — a count mismatch, or two keys that collide once
    // stringified — pairing would silently drop entries, so surface the raw
    // properties losslessly instead.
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

/// Surface a `containers.Map` losslessly as its raw `serialization` struct when
/// it cannot be safely re-keyed, restoring any `keys` / `values` already taken.
fn containermap_lossless(
    class_name: String,
    mut fields: Vec<(String, MatValue)>,
    mut ser: Vec<(String, MatValue)>,
    keys: Option<MatValue>,
    values: Option<MatValue>,
) -> MatValue {
    if let Some(k) = keys {
        ser.push(("keys".to_owned(), k));
    }
    if let Some(v) = values {
        ser.push(("values".to_owned(), v));
    }
    fields.push(("serialization".to_owned(), MatValue::Struct(ser)));
    MatValue::Opaque { class_name, fields }
}

/// Flatten a `containers.Map` `keys` property to one string per key. `char` /
/// `string` keys pass through; numeric keys are formatted (an integer-valued
/// `double` as `"1"`, not `"1.0"`).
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
                _ => String::new(),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Count how many per-key values [`map_values`] will produce for a `values`
/// property, without consuming it — used to verify the key/value counts match
/// before pairing.
fn value_split_count(value: &MatValue) -> usize {
    match value {
        MatValue::Cell(elems) => elems.len(),
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => v.len(),
        // A single scalar / string / other shape is one value.
        _ => 1,
    }
}

/// Whether any key string repeats (distinct MATLAB keys that collide once
/// stringified), which would otherwise silently drop a map entry.
fn has_duplicate_key(keys: &[String]) -> bool {
    let mut seen = std::collections::HashSet::with_capacity(keys.len());
    !keys.iter().all(|k| seen.insert(k))
}

/// Split a `containers.Map` `values` property into one [`MatValue`] per key.
///
/// Uniform scalar values are stored as a single numeric row (one scalar per
/// key); heterogeneous or non-scalar values are stored as a cell (one element
/// per key). Both forms yield a per-key value list with its element class
/// preserved, so each value deserializes into the user's chosen type.
fn map_values(value: MatValue) -> Vec<MatValue> {
    match value {
        MatValue::Cell(elems) => elems,
        MatValue::Vec1D(v) | MatValue::Matrix { vec: v, .. } => numvec_to_scalars(v),
        // A single scalar / string value belongs to a single key.
        other @ (MatValue::Scalar(_) | MatValue::String(_)) => vec![other],
        // An unexpected shape is one value rather than a silent panic.
        other => vec![other],
    }
}

/// Format one numeric scalar as a `containers.Map` key string.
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

/// Format each element of a numeric vector as a key string.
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

/// Split a numeric vector into one scalar [`MatValue`] per element, preserving
/// each element's class.
fn numvec_to_scalars(v: NumVec) -> Vec<MatValue> {
    match v {
        NumVec::F64(xs) => xs.into_iter().map(|x| scalar(ScalarNum::F64(x))).collect(),
        NumVec::F32(xs) => xs.into_iter().map(|x| scalar(ScalarNum::F32(x))).collect(),
        NumVec::I64(xs) => xs.into_iter().map(|x| scalar(ScalarNum::I64(x))).collect(),
        NumVec::I32(xs) => xs.into_iter().map(|x| scalar(ScalarNum::I32(x))).collect(),
        NumVec::I16(xs) => xs.into_iter().map(|x| scalar(ScalarNum::I16(x))).collect(),
        NumVec::I8(xs) => xs.into_iter().map(|x| scalar(ScalarNum::I8(x))).collect(),
        NumVec::U64(xs) => xs.into_iter().map(|x| scalar(ScalarNum::U64(x))).collect(),
        NumVec::U32(xs) => xs.into_iter().map(|x| scalar(ScalarNum::U32(x))).collect(),
        NumVec::U16(xs) => xs.into_iter().map(|x| scalar(ScalarNum::U16(x))).collect(),
        NumVec::U8(xs) => xs.into_iter().map(|x| scalar(ScalarNum::U8(x))).collect(),
        NumVec::Bool(xs) => xs.into_iter().map(|b| scalar(ScalarNum::Bool(b))).collect(),
    }
}

/// Wrap a scalar in a [`MatValue::Scalar`].
fn scalar(s: ScalarNum) -> MatValue {
    MatValue::Scalar(s)
}

/// Remove and return the first field named `name`, if present.
fn take_field(fields: &mut Vec<(String, MatValue)>, name: &str) -> Option<MatValue> {
    let pos = fields.iter().position(|(n, _)| n == name)?;
    Some(fields.remove(pos).1)
}

/// Coerce a decoded property to a `String` (empty if it is not a char string).
fn string_or_empty(value: MatValue) -> MatValue {
    match value {
        MatValue::String(_) => value,
        _ => MatValue::String(String::new()),
    }
}

/// Flatten a real numeric property into a `Vec<f64>`.
fn numeric_f64_vec(value: MatValue, what: &str) -> Result<Vec<f64>, MatError> {
    match value {
        MatValue::Scalar(s) => Ok(vec![scalar_to_f64(s)]),
        MatValue::Vec1D(v) => Ok(numvec_to_f64(v)),
        MatValue::Matrix { vec, .. } => Ok(numvec_to_f64(vec)),
        other => Err(MatError::Custom(format!(
            "expected a real numeric array for {what}, got {}",
            other.kind()
        ))),
    }
}

/// Flatten a complex (or real) numeric property into `(re, im)` pairs.
fn complex_pairs(value: MatValue, what: &str) -> Result<Vec<(f64, f64)>, MatError> {
    Ok(match value {
        // Float components only: MATLAB stores these properties as `double`,
        // and `single` widens to it losslessly. An integer-component complex
        // property is not one of these classes and falls through to the error
        // below rather than being converted into one.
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
        // A datetime with no sub-millisecond component may store `data` as a
        // plain real double; treat the imaginary part as zero.
        MatValue::Scalar(s) => vec![(scalar_to_f64(s), 0.0)],
        MatValue::Vec1D(v) => numvec_to_f64(v).into_iter().map(|r| (r, 0.0)).collect(),
        MatValue::Matrix { vec, .. } => numvec_to_f64(vec).into_iter().map(|r| (r, 0.0)).collect(),
        other => {
            return Err(MatError::Custom(format!(
                "expected a complex double array for {what}, got {}",
                other.kind()
            )));
        }
    })
}

/// Flatten a numeric property to a 1-D vector, preserving its integer width.
/// A 2-D categorical's `codes` matrix is already stored row-major, so its
/// backing vector is taken as-is; a scalar becomes a length-1 vector. Used so
/// `categorical` `codes` always surface as a flat 1-D array (matching how
/// `datetime`/`duration` arrays flatten), regardless of the source rank.
fn flatten_to_1d(value: MatValue) -> MatValue {
    match value {
        MatValue::Matrix { vec, .. } => MatValue::Vec1D(vec),
        MatValue::Scalar(s) => MatValue::Vec1D(scalar_to_numvec(s)),
        other => other,
    }
}

/// Wrap a numeric scalar in a length-1 [`NumVec`] of the same width.
fn scalar_to_numvec(s: ScalarNum) -> NumVec {
    match s {
        ScalarNum::F64(x) => NumVec::F64(vec![x]),
        ScalarNum::F32(x) => NumVec::F32(vec![x]),
        ScalarNum::I64(x) => NumVec::I64(vec![x]),
        ScalarNum::I32(x) => NumVec::I32(vec![x]),
        ScalarNum::I16(x) => NumVec::I16(vec![x]),
        ScalarNum::I8(x) => NumVec::I8(vec![x]),
        ScalarNum::U64(x) => NumVec::U64(vec![x]),
        ScalarNum::U32(x) => NumVec::U32(vec![x]),
        ScalarNum::U16(x) => NumVec::U16(vec![x]),
        ScalarNum::U8(x) => NumVec::U8(vec![x]),
        ScalarNum::Bool(b) => NumVec::Bool(vec![b]),
    }
}

fn numvec_to_f64(v: NumVec) -> Vec<f64> {
    match v {
        NumVec::F64(x) => x,
        NumVec::F32(x) => x.into_iter().map(f64::from).collect(),
        NumVec::I64(x) => x.into_iter().map(|v| v as f64).collect(),
        NumVec::I32(x) => x.into_iter().map(f64::from).collect(),
        NumVec::I16(x) => x.into_iter().map(f64::from).collect(),
        NumVec::I8(x) => x.into_iter().map(f64::from).collect(),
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
        ScalarNum::I64(x) => x as f64,
        ScalarNum::I32(x) => f64::from(x),
        ScalarNum::I16(x) => f64::from(x),
        ScalarNum::I8(x) => f64::from(x),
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

/// Metadata parsed from an opaque parent dataset's `uint32` array.
pub(crate) struct OpaqueMeta {
    pub(crate) object_ids: Vec<u32>,
    pub(crate) class_id: Option<ClassId>,
}

/// Parse an opaque parent dataset's `uint32` metadata array:
/// `[MAGIC, ndims, dims…, object_ids…, class_id]`.
pub(crate) fn parse_opaque_metadata(data: &[u32]) -> Result<OpaqueMeta, MatError> {
    // Minimum: MAGIC, ndims, (≥0 dims), (≥0 ids), class_id.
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
    let ndims = (data[1] as u64).to_usize()?;
    let dims_end = 2usize
        .checked_add(ndims)
        .ok_or_else(|| MatError::Custom("opaque metadata ndims overflow".into()))?;
    // Need the dims block plus at least the trailing class id.
    if data.len() < dims_end + 1 {
        return Err(MatError::Custom(
            "opaque metadata truncated before object ids".into(),
        ));
    }
    let num_objects = checked_product(&data[2..dims_end])?;
    let ids_end = dims_end
        .checked_add(num_objects)
        .ok_or_else(|| MatError::Custom("opaque metadata object count overflow".into()))?;
    // Exactly one trailing class id must follow the object ids.
    if data.len() != ids_end + 1 {
        return Err(MatError::Custom(format!(
            "opaque metadata length {} does not match header (expected {})",
            data.len(),
            ids_end + 1
        )));
    }
    Ok(OpaqueMeta {
        object_ids: data[dims_end..ids_end].to_vec(),
        class_id: ClassId::new(data[ids_end]),
    })
}

/// Decode a `string` saveobj payload into its string values.
///
/// Layout: `[VERSION, ndims, dims…, lens…, UTF-16 packed 4 units per u64]`.
/// A length of `u64::MAX` is MATLAB's `<missing>` sentinel (no code units),
/// decoded here as an empty string.
fn decode_string_saveobj(payload: &[u64]) -> Result<Vec<String>, MatError> {
    if payload.len() < 2 {
        return Err(MatError::Custom("string saveobj payload too short".into()));
    }
    if payload[0] != MATLAB_STRING_SAVEOBJ_VERSION {
        return Err(MatError::Custom(format!(
            "unsupported string saveobj version: {}",
            payload[0]
        )));
    }
    let ndims = payload[1].to_usize()?;
    let dims_end = 2usize
        .checked_add(ndims)
        .ok_or_else(|| MatError::Custom("string saveobj ndims overflow".into()))?;
    if payload.len() < dims_end {
        return Err(MatError::Custom(
            "string saveobj truncated before lengths".into(),
        ));
    }
    let count = checked_product_u64(&payload[2..dims_end])?;
    let lens_end = dims_end
        .checked_add(count)
        .ok_or_else(|| MatError::Custom("string saveobj count overflow".into()))?;
    if payload.len() < lens_end {
        return Err(MatError::Custom(
            "string saveobj truncated before code units".into(),
        ));
    }
    let lens = &payload[dims_end..lens_end];

    // Total UTF-16 code units across all (non-missing) strings.
    let mut total_units: usize = 0;
    for &len in lens {
        if len != u64::MAX {
            total_units = total_units
                .checked_add(len.to_usize()?)
                .ok_or_else(|| MatError::Custom("string saveobj unit count overflow".into()))?;
        }
    }

    // Unpack `total_units` code units from the packed u64 words (4 per word).
    let mut units: Vec<u16> = Vec::with_capacity(total_units);
    'words: for &word in &payload[lens_end..] {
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
    if units.len() < total_units {
        return Err(MatError::Custom(
            "string saveobj code-unit data is shorter than the declared lengths".into(),
        ));
    }

    let mut strings = Vec::with_capacity(lens.len());
    let mut pos = 0usize;
    for &len in lens {
        if len == u64::MAX {
            strings.push(String::new());
            continue;
        }
        let len = len.to_usize()?;
        let slice = &units[pos..pos + len];
        pos += len;
        let s = String::from_utf16(slice).map_err(|e| MatError::Utf16Decode(e.to_string()))?;
        strings.push(s);
    }
    Ok(strings)
}

/// Read the raw `MATLAB_class` attribute string without parsing it into a
/// builtin [`MatClass`](crate::mat::class::MatClass) (opaque class names such as
/// `string` are not builtin variants).
pub(crate) fn raw_matlab_class(attrs: &BTreeMap<String, AttrValue>) -> Option<String> {
    attrs
        .get("MATLAB_class")
        .and_then(AttrValue::as_str)
        .map(ToString::to_string)
}

/// `MATLAB_object_decode` value for a dataset, if present, normalized to `i64`.
/// A non-zero value marks an opaque object; `None`/`0` is an ordinary dataset.
pub(crate) fn matlab_object_decode(attrs: &BTreeMap<String, AttrValue>) -> Option<i64> {
    let v = attrs.get("MATLAB_object_decode")?.as_i64()?;
    (v != 0).then_some(v)
}

/// Whether a `MATLAB_object_decode` value marks an `mxOPAQUE_CLASS` (MCOS)
/// object — the only kind decoded here. `1` (function handle) and `2` (legacy
/// object) have different on-disk layouts and are not yet supported.
pub(crate) fn is_mcos_decode(decode: i64) -> bool {
    decode == i64::from(MATLAB_OBJECT_DECODE_OPAQUE)
}

/// `MATLAB_object_decode` value for the modern `string` class.
pub(crate) fn is_string_class(class: &str, decode: i64) -> bool {
    is_mcos_decode(decode) && class == MATLAB_CLASS_STRING
}

fn checked_product(values: &[u32]) -> Result<usize, MatError> {
    let mut acc = 1usize;
    for &v in values {
        acc = acc
            .checked_mul((v as u64).to_usize()?)
            .ok_or_else(|| MatError::Custom("opaque dimension product overflow".into()))?;
    }
    Ok(acc)
}

fn checked_product_u64(values: &[u64]) -> Result<usize, MatError> {
    let mut acc = 1usize;
    for &v in values {
        acc = acc
            .checked_mul(v.to_usize()?)
            .ok_or_else(|| MatError::Custom("string saveobj dimension product overflow".into()))?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::string_object;

    // The production string writer emits a FileWrapper blob that was
    // reverse-engineered from real MATLAB output, so parsing it validates the
    // parser against real-MATLAB-derived bytes (not against itself).
    #[test]
    fn parses_production_string_filewrapper_blob() {
        let blob = string_object::build_string_filewrapper_metadata(1);
        let fw = FileWrapper::parse(&blob).expect("production blob must parse");

        // Name heap: "any", "string".
        assert_eq!(fw.names, vec!["any".to_owned(), "string".to_owned()]);

        // One real class after the reserved leading entry: class 1 = "string".
        assert_eq!(fw.classes.len(), 2);
        assert_eq!(fw.classes[1].namespace, None);
        assert_eq!(fw.classes[1].name, NameIndex::new(2));

        // One real object after the reserved leading entry: class 1, stored in
        // the type-1 ("saveobj") segment.
        assert_eq!(fw.objects.len(), 2);
        assert_eq!(fw.objects[1].class_id, ClassId::new(1));
        assert_eq!(
            fw.objects[1].properties,
            PropertyBlockId::new(1).map(PropertyBlockRef::Saveobj)
        );

        // The saveobj property block points at heap value 0 (cell index 2).
        assert_eq!(fw.saveobj_blocks.len(), 2);
        let block = &fw.saveobj_blocks[1];
        assert_eq!(block.props.len(), 1);
        assert_eq!(block.props[0].value, TripleValue::Heap(HeapIndex(0)));
    }

    // MATLAB R2022b writes the last two of the eight region offsets as zero
    // and ends the blob after the dynamic-property region.
    #[test]
    fn parses_string_filewrapper_blob_with_zero_trailing_offsets() {
        let mut blob = string_object::build_string_filewrapper_metadata(1);
        let Some([.., dynamic_properties_end, _, _]) =
            records::<FILEWRAPPER_HEADER_WORDS>(&blob).next()
        else {
            panic!("the production blob has a header");
        };
        blob.truncate(dynamic_properties_end.to_usize().unwrap());
        // The last two region offsets are the last two `u32` words of the header.
        blob[FILEWRAPPER_HEADER_LEN - 2 * 4..FILEWRAPPER_HEADER_LEN].fill(0);
        let fw = FileWrapper::parse(&blob).expect("R2022b blob must parse");

        assert_eq!(fw.names, vec!["any".to_owned(), "string".to_owned()]);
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
        let fw = FileWrapper::parse(&blob).expect("production blob must parse");
        // Three objects after the reserved entry, each in the saveobj segment.
        assert_eq!(fw.objects.len(), 4);
        for id in 1..=3u32 {
            assert_eq!(fw.objects[id as usize].class_id, ClassId::new(1));
            assert_eq!(
                fw.objects[id as usize].properties,
                PropertyBlockId::new(id).map(PropertyBlockRef::Saveobj)
            );
        }
        // Each object's block points at heap value id-1 (cell id+1).
        assert_eq!(fw.saveobj_blocks.len(), 4);
        for id in 1..=3u32 {
            let block = &fw.saveobj_blocks[id as usize];
            assert_eq!(block.props[0].value, TripleValue::Heap(HeapIndex(id - 1)));
        }
    }

    #[test]
    fn rejects_short_blob() {
        let Err(err) = FileWrapper::parse(&[0u8; 8]) else {
            panic!("expected a short FileWrapper blob to be rejected");
        };
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "FileWrapper blob too short: 8 bytes (need at least 40)"
        );
    }

    // An empty class table has no reserved entry, so class id 0 is out of
    // range and the reader falls back to the dataset's `MATLAB_class`.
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
        let Err(MatError::Custom(message)) = mcos.class_name(None) else {
            panic!("expected class id 0 to be out of range");
        };
        assert_eq!(message, "MCOS class id 0 out of range");
    }

    #[test]
    fn inline_logical_and_integer() {
        assert!(matches!(inline_to_scalar(0), ScalarNum::Bool(false)));
        assert!(matches!(inline_to_scalar(1), ScalarNum::Bool(true)));
        assert!(matches!(inline_to_scalar(7), ScalarNum::U32(7)));
    }

    #[test]
    fn parse_opaque_metadata_extracts_ids_and_class() {
        // [MAGIC, ndims=2, dims=1×1, object_id=4, class_id=2]
        let meta = [MCOS_MAGIC_NUMBER, 2, 1, 1, 4, 2];
        let parsed = parse_opaque_metadata(&meta).unwrap();
        assert_eq!(parsed.object_ids, vec![4]);
        assert_eq!(parsed.class_id, ClassId::new(2));
    }

    #[test]
    fn parse_opaque_metadata_rejects_bad_magic() {
        let meta = [0x1234_5678, 2, 1, 1, 1, 1];
        let Err(MatError::Custom(message)) = parse_opaque_metadata(&meta) else {
            panic!("expected an opaque metadata magic mismatch");
        };
        assert_eq!(message, "opaque metadata magic mismatch: 0x12345678");
    }

    // --- containers.Map ---

    fn str_cell(items: &[&str]) -> MatValue {
        MatValue::Cell(
            items
                .iter()
                .map(|s| MatValue::String((*s).to_owned()))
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
            "serialization".to_owned(),
            MatValue::Struct(vec![
                ("keys".to_owned(), keys),
                ("values".to_owned(), values),
            ]),
        )]
    }

    #[test]
    fn containermap_rekeys_to_key_value_fields() {
        let v = decode_containermap(
            "containers.Map".to_owned(),
            serialization(str_cell(&["a", "b"]), f64_cell(&[1.0, 2.0])),
        );
        match v {
            MatValue::Opaque { fields, .. } => {
                let names: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
                assert_eq!(names, ["a", "b"]);
                // No leftover `serialization` wrapper on the happy path.
                assert!(!names.contains(&"serialization"));
            }
            other => panic!("expected re-keyed opaque, got {}", other.kind()),
        }
    }

    #[test]
    fn containermap_falls_back_losslessly_on_count_mismatch() {
        // Two keys but one value: surface the raw `serialization` rather than
        // silently dropping the unpaired key.
        let v = decode_containermap(
            "containers.Map".to_owned(),
            serialization(str_cell(&["a", "b"]), f64_cell(&[1.0])),
        );
        match v {
            MatValue::Opaque { fields, .. } => {
                assert_eq!(fields.len(), 1);
                assert_eq!(fields[0].0, "serialization");
            }
            other => panic!("expected lossless opaque, got {}", other.kind()),
        }
    }

    #[test]
    fn containermap_falls_back_losslessly_on_duplicate_keys() {
        // Distinct numeric keys 1.0 and 1.0 collide once stringified; rather than
        // drop one entry, surface the raw `serialization`.
        let v = decode_containermap(
            "containers.Map".to_owned(),
            serialization(f64_cell(&[1.0, 1.0]), str_cell(&["x", "y"])),
        );
        match v {
            MatValue::Opaque { fields, .. } => {
                assert_eq!(fields.len(), 1);
                assert_eq!(fields[0].0, "serialization");
            }
            other => panic!("expected lossless opaque, got {}", other.kind()),
        }
    }

    // Expected bits from MATLAB for `timetable(zeros(3,1), 'SampleRate', 3,
    // 'StartTime', datetime(2026,1,15,8,0,0.1234567))`. Row 2 needs the
    // normalized double-double sum.
    #[test]
    fn sample_rate_row_times_match_matlab_bits() {
        let f = |bits: u64| MatValue::Vec1D(NumVec::F64(vec![f64::from_bits(bits)]));
        let origin = MatValue::Opaque {
            class_name: "datetime".to_owned(),
            fields: vec![
                ("millis_utc".to_owned(), f(0x4279_bc0a_b247_b74f)),
                ("sub_ms".to_owned(), f(0xbf16_d5cf_aad0_0000)),
            ],
        };
        let desc = MatValue::Struct(vec![
            ("origin".to_owned(), origin),
            ("sampleRate".to_owned(), scalar(ScalarNum::F64(3.0))),
            ("specifiedAsRate".to_owned(), scalar(ScalarNum::Bool(true))),
        ]);
        let MatValue::Opaque { fields, .. } =
            expand_row_times(desc, Some(&scalar(ScalarNum::F64(3.0))))
        else {
            panic!("row times were not expanded");
        };
        let bits = |name: &str| match &fields.iter().find(|(f, _)| f == name).unwrap().1 {
            MatValue::Vec1D(NumVec::F64(x)) => x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            other => panic!("unexpected {}", other.kind()),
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
