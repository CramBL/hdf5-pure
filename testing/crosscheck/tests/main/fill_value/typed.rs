use core::fmt::Debug;
use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::{
    CharacterSet, DatasetBuilder, DatasetCreateProperties, Datatype, File, FileBuilder, FillTime,
    FixedAscii, H5Element, MaxExtent, RepackOptions, StringPadding, StringType,
};
use libhdf5::Datatype as NativeDatatype;
use libhdf5::Extent as NativeExtent;
use libhdf5::H5Type;
use libhdf5::ObjectReference as _;
use libhdf5::ObjectReference1;
use libhdf5::datatype::StringPadding as NativeStringPadding;
use libhdf5::plist::dataset_create::{
    DatasetCreate, FillTime as NativeFillTime, FillValue as NativeFillValue,
};
use libhdf5::types::{FixedAscii as NativeAscii, IntSize, TypeDescriptor, VarLenUnicode};
use libhdf5_sys::h5d;
use libhdf5_sys::h5p;
use libhdf5_sys::h5p::H5P_DEFAULT;
use libhdf5_sys::h5s::H5S_ALL;
use rstest::rstest;
use test_util_hdf5::dataset::AppendMode;
use test_util_hdf5::native::file;
use test_util_hdf5::session;

use crate::test_util::dataset as native_dataset;

#[rstest]
#[case::two_bytes_scalar_buffered_alloc(
    TypedElement::TwoBytes,
    Schema::Scalar,
    Creation::Buffered,
    false,
    FillTime::Alloc
)]
#[case::four_bytes_scalar_edit_if_set(
    TypedElement::FourBytes,
    Schema::Scalar,
    Creation::Edit,
    true,
    FillTime::IfSet
)]
#[case::ascii_scalar_streaming_never(
    TypedElement::Ascii,
    Schema::Scalar,
    Creation::Streaming,
    false,
    FillTime::Never
)]
#[case::two_bytes_contiguous_edit_if_set(
    TypedElement::TwoBytes,
    Schema::Contiguous,
    Creation::Edit,
    true,
    FillTime::IfSet
)]
#[case::four_bytes_contiguous_streaming_never(
    TypedElement::FourBytes,
    Schema::Contiguous,
    Creation::Streaming,
    false,
    FillTime::Never
)]
#[case::ascii_contiguous_buffered_alloc(
    TypedElement::Ascii,
    Schema::Contiguous,
    Creation::Buffered,
    true,
    FillTime::Alloc
)]
#[case::two_bytes_chunked_streaming_if_set(
    TypedElement::TwoBytes,
    Schema::Chunked,
    Creation::Streaming,
    false,
    FillTime::IfSet
)]
#[case::four_bytes_chunked_buffered_alloc(
    TypedElement::FourBytes,
    Schema::Chunked,
    Creation::Buffered,
    true,
    FillTime::Alloc
)]
#[case::ascii_chunked_edit_never(
    TypedElement::Ascii,
    Schema::Chunked,
    Creation::Edit,
    false,
    FillTime::Never
)]
#[case::two_bytes_filtered_buffered_never(
    TypedElement::TwoBytes,
    Schema::Filtered,
    Creation::Buffered,
    true,
    FillTime::Never
)]
#[case::four_bytes_filtered_edit_alloc(
    TypedElement::FourBytes,
    Schema::Filtered,
    Creation::Edit,
    false,
    FillTime::Alloc
)]
#[case::ascii_filtered_streaming_if_set(
    TypedElement::Ascii,
    Schema::Filtered,
    Creation::Streaming,
    true,
    FillTime::IfSet
)]
#[case::two_bytes_deferred_edit_alloc(
    TypedElement::TwoBytes,
    Schema::Deferred,
    Creation::Edit,
    false,
    FillTime::Alloc
)]
#[case::four_bytes_deferred_streaming_if_set(
    TypedElement::FourBytes,
    Schema::Deferred,
    Creation::Streaming,
    true,
    FillTime::IfSet
)]
#[case::ascii_deferred_buffered_never(
    TypedElement::Ascii,
    Schema::Deferred,
    Creation::Buffered,
    false,
    FillTime::Never
)]
#[case::two_bytes_allocated_streaming_never(
    TypedElement::TwoBytes,
    Schema::Allocated,
    Creation::Streaming,
    true,
    FillTime::Never
)]
#[case::four_bytes_allocated_buffered_alloc(
    TypedElement::FourBytes,
    Schema::Allocated,
    Creation::Buffered,
    false,
    FillTime::Alloc
)]
#[case::ascii_allocated_edit_if_set(
    TypedElement::Ascii,
    Schema::Allocated,
    Creation::Edit,
    true,
    FillTime::IfSet
)]
#[case::two_bytes_allocated_filtered_buffered_if_set(
    TypedElement::TwoBytes,
    Schema::AllocatedFiltered,
    Creation::Buffered,
    false,
    FillTime::IfSet
)]
#[case::four_bytes_allocated_filtered_edit_never(
    TypedElement::FourBytes,
    Schema::AllocatedFiltered,
    Creation::Edit,
    true,
    FillTime::Never
)]
#[case::ascii_allocated_filtered_streaming_alloc(
    TypedElement::Ascii,
    Schema::AllocatedFiltered,
    Creation::Streaming,
    false,
    FillTime::Alloc
)]
fn complete_typed_fills_preserve_metadata_and_unwritten_elements(
    #[case] element: TypedElement,
    #[case] schema: Schema,
    #[case] creation: Creation,
    #[case] properties: bool,
    #[case] fill_time: FillTime,
) {
    let case = FillCase {
        schema,
        creation,
        properties,
        fill_time,
    };
    match element {
        TypedElement::Ascii => assert_complete_typed_fill(
            FixedAscii::<4>::new(b"f\0x").unwrap(),
            NativeAscii::<4>::from_ascii(b"f\0x\0").unwrap(),
            &[b"a\0b\0", b"cd\0\0", b"wxyz"].map(|value| FixedAscii::<4>::new(value).unwrap()),
            &[b"a\0b\0", b"cd\0\0", b"wxyz"]
                .map(|value| NativeAscii::<4>::from_ascii(value).unwrap()),
            case,
        ),
        TypedElement::FourBytes => assert_complete_typed_fill(
            [255_u8, 0, 7, 128],
            [255_u8, 0, 7, 128],
            &[[1_u8, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            &[[1_u8, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            case,
        ),
        TypedElement::TwoBytes => assert_complete_typed_fill(
            [255_u8, 0],
            [255_u8, 0],
            &[[1_u8, 2], [3, 4], [5, 6]],
            &[[1_u8, 2], [3, 4], [5, 6]],
            case,
        ),
    }
}

fn assert_complete_typed_fill<T, N>(
    fill: T,
    native_fill: N,
    values: &[T],
    native_values: &[N],
    case: FillCase,
) where
    T: H5Element + Debug + PartialEq,
    N: H5Type + Copy,
{
    let FillCase {
        schema,
        creation,
        properties,
        fill_time,
    } = case;
    let directory = tempfile::tempdir().unwrap();
    let pure_path = directory.path().join("pure.h5");
    let native_path = directory.path().join("native.h5");
    let fill_bytes = T::fill_bytes(fill);
    let native_time = match fill_time {
        FillTime::Alloc => NativeFillTime::Alloc,
        FillTime::IfSet => NativeFillTime::IfSet,
        FillTime::Never => NativeFillTime::Never,
    };
    let native = file::libhdf5_create_v110(&native_path);
    let extents = if matches!(schema, Schema::Scalar) {
        libhdf5::Extents::from(())
    } else if schema.chunked() {
        libhdf5::Extents::from(NativeExtent::resizable(schema.elements()))
    } else {
        libhdf5::Extents::from(schema.elements())
    };
    let dataset = native_dataset::create_empty::<N>(&native, "values", extents, |properties| {
        properties.fill_value(native_fill).fill_time(native_time);
        if schema.chunked() {
            properties.chunk([4]);
        }
        if schema.filtered() {
            properties.fletcher32();
        }
    });
    if schema.allocated() {
        dataset.write_raw(native_values).unwrap();
    }
    drop(dataset);
    native.close().unwrap();
    creation.write(&pure_path, |dataset| {
        if schema.allocated() {
            dataset.with_data(values);
        } else {
            dataset.with_unallocated_storage_for::<T>(schema.dims());
        }
        if schema.chunked() {
            dataset
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
        }
        if schema.filtered() {
            dataset.with_fletcher32();
        }
        if properties {
            let mut settings = DatasetCreateProperties::new()
                .with_fill_value(fill)
                .with_fill_time(fill_time);
            if schema.chunked() {
                settings = settings.with_chunks(&[4]);
            }
            if schema.filtered() {
                settings = settings.with_fletcher32();
            }
            dataset.with_create_properties(settings);
        } else {
            dataset.with_fill_value(fill).with_fill_time(fill_time);
        }
    });
    let initial_bytes = if schema.allocated() {
        values
            .iter()
            .flat_map(|value| T::fill_bytes(*value))
            .collect::<Vec<_>>()
    } else {
        fill_bytes.repeat(schema.elements())
    };
    assert_native(
        &pure_path,
        &N::type_descriptor(),
        &fill_bytes,
        native_time,
        (fill_time != FillTime::Never).then_some(initial_bytes.as_slice()),
        schema.allocated(),
    );
    assert_native(
        &native_path,
        &N::type_descriptor(),
        &fill_bytes,
        native_time,
        (fill_time != FillTime::Never).then_some(initial_bytes.as_slice()),
        schema.allocated(),
    );
    let pure = File::open(&pure_path).unwrap();
    let dataset = pure.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), T::datatype().unwrap());
    assert_eq!(dataset.fill_value::<T>().unwrap(), Some(fill));
    assert_eq!(dataset.fill_time().unwrap(), fill_time);
    if fill_time != FillTime::Never {
        assert_eq!(dataset.read_raw().unwrap(), initial_bytes);
    }
    if !schema.allocated() && schema.chunked() {
        assert!(dataset.chunks().unwrap().is_empty());
    }
    drop(dataset);
    pure.close().unwrap();
    if matches!(schema, Schema::Deferred) {
        crate::unallocated_datasets::assert_deferred_layout(&pure_path, "values");
    }
    if !schema.chunked() || fill_time == FillTime::Never {
        return;
    }
    let before = std::fs::read(&pure_path).unwrap();
    let pure = session::open_rw(&pure_path).unwrap();
    let mut dataset = pure.dataset("values").unwrap();
    AppendMode::Staged
        .append::<T>(&pure, &mut dataset, &[])
        .unwrap();
    drop(dataset);
    pure.close().unwrap();
    assert_eq!(std::fs::read(&pure_path).unwrap(), before);
    if !schema.allocated() && !matches!(schema, Schema::Deferred) {
        extend_native(&pure_path, 8);
        let expected = fill_bytes.repeat(8);
        assert_native(
            &pure_path,
            &N::type_descriptor(),
            &fill_bytes,
            native_time,
            Some(&expected),
            false,
        );
        let pure = File::open(&pure_path).unwrap();
        let dataset = pure.dataset("values").unwrap();
        assert_eq!(dataset.read_raw().unwrap(), expected);
        drop(dataset);
        pure.close().unwrap();
        return;
    }
    let mut expected = initial_bytes;
    let mut initial_elements = schema.elements();
    if schema.allocated() {
        initial_elements = 4;
        extend_native(&pure_path, initial_elements);
        expected.extend(&fill_bytes);
        assert_native(
            &pure_path,
            &N::type_descriptor(),
            &fill_bytes,
            native_time,
            Some(&expected),
            true,
        );
    }
    let pure = session::open_rw(&pure_path).unwrap();
    let mut dataset = pure.dataset("values").unwrap();
    AppendMode::Staged
        .append(&pure, &mut dataset, &values[..2])
        .unwrap();
    drop(dataset);
    pure.close().unwrap();
    expected.extend(values[..2].iter().flat_map(|value| T::fill_bytes(*value)));
    let live_elements = initial_elements + 2;
    let extended_elements = live_elements.next_multiple_of(4);
    expected.extend(fill_bytes.repeat(extended_elements - live_elements));
    extend_native(&pure_path, extended_elements);
    assert_native(
        &pure_path,
        &N::type_descriptor(),
        &fill_bytes,
        native_time,
        Some(&expected),
        true,
    );
    let pure = File::open(&pure_path).unwrap();
    let dataset = pure.dataset("values").unwrap();
    assert_eq!(dataset.read_raw().unwrap(), expected);
    assert_eq!(dataset.fill_value::<T>().unwrap(), Some(fill));
    drop(dataset);
    pure.close().unwrap();
}

#[rstest]
#[case::space_ascii_contiguous_unallocated(StringPadding::SpacePad, CharacterSet::Ascii, NativeStringPadding::SpacePadded, *b"x   ", false, false)]
#[case::space_ascii_chunked_allocated(StringPadding::SpacePad, CharacterSet::Ascii, NativeStringPadding::SpacePadded, *b"x   ", true, true)]
#[case::terminated_ascii_contiguous_allocated(StringPadding::NullTerminate, CharacterSet::Ascii, NativeStringPadding::NullTerminated, *b"xy\0\0", false, true)]
#[case::terminated_ascii_chunked_unallocated(StringPadding::NullTerminate, CharacterSet::Ascii, NativeStringPadding::NullTerminated, *b"xy\0\0", true, false)]
#[case::nullpad_utf8_contiguous_unallocated(StringPadding::NullPad, CharacterSet::Utf8, NativeStringPadding::NullPadded, [0xc3, 0xa9, 0, b'x'], false, false)]
#[case::nullpad_utf8_chunked_allocated(StringPadding::NullPad, CharacterSet::Utf8, NativeStringPadding::NullPadded, [0xc3, 0xa9, 0, b'x'], true, true)]
#[case::space_utf8_contiguous_allocated(StringPadding::SpacePad, CharacterSet::Utf8, NativeStringPadding::SpacePadded, [0xc3, 0xa9, b' ', b' '], false, true)]
#[case::space_utf8_chunked_unallocated(StringPadding::SpacePad, CharacterSet::Utf8, NativeStringPadding::SpacePadded, [0xc3, 0xa9, b' ', b' '], true, false)]
#[case::terminated_utf8_contiguous_unallocated(StringPadding::NullTerminate, CharacterSet::Utf8, NativeStringPadding::NullTerminated, [0xc3, 0xa9, 0, 0], false, false)]
#[case::terminated_utf8_chunked_allocated(StringPadding::NullTerminate, CharacterSet::Utf8, NativeStringPadding::NullTerminated, [0xc3, 0xa9, 0, 0], true, true)]
fn repack_preserves_source_string_fill_bytes(
    #[case] padding: StringPadding,
    #[case] charset: CharacterSet,
    #[case] native_padding: NativeStringPadding,
    #[case] fill: [u8; 4],
    #[case] chunked: bool,
    #[case] allocated: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.h5");
    let destination = directory.path().join("repacked.h5");
    let native_descriptor = match charset {
        CharacterSet::Ascii => TypeDescriptor::FixedAscii(4),
        CharacterSet::Utf8 => TypeDescriptor::FixedUnicode(4),
    };
    let datatype = NativeDatatype::from_descriptor(&native_descriptor)
        .unwrap()
        .with_string_padding(native_padding)
        .unwrap();
    let properties = DatasetCreate::try_new().unwrap();
    libhdf5::sync::sync(|| {
        assert_eq!(
            // SAFETY: Both handles are live, and `fill` holds one four-byte string.
            unsafe { h5p::H5Pset_fill_value(properties.id(), datatype.id(), fill.as_ptr().cast()) },
            0
        );
    });
    let native = file::libhdf5_create_v110(&source);
    let mut builder = native
        .new_dataset_builder()
        .set_dcpl(&properties)
        .empty_as(&datatype)
        .shape(3);
    if chunked {
        builder = builder.chunk([2]).fletcher32();
    }
    let dataset = builder.create("values").unwrap();
    let stored = match padding {
        StringPadding::SpacePad => *b"v   ",
        StringPadding::NullPad | StringPadding::NullTerminate => *b"v\0\0\0",
    };
    let expected = if allocated {
        stored.repeat(3)
    } else {
        fill.repeat(3)
    };
    if allocated {
        libhdf5::sync::sync(|| {
            // SAFETY: The lock and live handles cover the call. The fixed string datatype has
            // no pointers, and `expected` holds three complete elements matching the extent.
            unsafe {
                assert_eq!(
                    h5d::H5Dwrite(
                        dataset.id(),
                        datatype.id(),
                        H5S_ALL,
                        H5S_ALL,
                        H5P_DEFAULT,
                        expected.as_ptr().cast()
                    ),
                    0
                );
            }
        });
    }
    drop(dataset);
    drop(builder);
    native.close().unwrap();
    hdf5_pure::repack(&source, &destination, &RepackOptions::default()).unwrap();
    let expected_datatype = Datatype::String(StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        padding,
        charset,
    ));
    assert_source_string(
        &source,
        &expected_datatype,
        native_padding,
        &native_descriptor,
        &fill,
        &expected,
        allocated,
    );
    assert_source_string(
        &destination,
        &expected_datatype,
        native_padding,
        &native_descriptor,
        &fill,
        &expected,
        allocated,
    );
}

#[rstest]
#[case::object_reference(create_reference_fill)]
#[case::variable_length(create_vlen_fill)]
fn repack_rejects_source_fills_with_file_references(#[case] create: fn(&libhdf5::File)) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.h5");
    let destination = directory.path().join("destination.h5");
    let native = file::libhdf5_create_v110(&source);
    create(&native);
    assert_eq!(
        native
            .dataset("values")
            .unwrap()
            .dcpl()
            .unwrap()
            .get_fill_value_defined()
            .unwrap(),
        NativeFillValue::UserDefined
    );
    native.close().unwrap();
    let error = hdf5_pure::repack(&source, &destination, &RepackOptions::default()).unwrap_err();
    test_util_hdf5::assertion::repack_unsupported(
        error,
        "dataset \"values\": a fill value on a variable-length or object-reference dataset cannot be repacked faithfully",
    );
    assert!(!destination.exists());
}

fn create_reference_fill(native: &libhdf5::File) {
    native.create_group("target").unwrap();
    let reference = ObjectReference1::create(native, "target").unwrap();
    let datatype = NativeDatatype::from_type::<ObjectReference1>().unwrap();
    let properties = DatasetCreate::try_new().unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The library lock and live handles cover the call. The reference's pointer
        // addresses one complete legacy object reference of the matching memory datatype.
        unsafe {
            assert_eq!(
                h5p::H5Pset_fill_value(properties.id(), datatype.id(), reference.ptr()),
                0
            );
        }
    });
    native
        .new_dataset_builder()
        .set_dcpl(&properties)
        .empty_as(&datatype)
        .shape(3)
        .create("values")
        .unwrap();
}

fn create_vlen_fill(native: &libhdf5::File) {
    native
        .new_dataset::<VarLenUnicode>()
        .shape(3)
        .fill_value("fill".parse::<VarLenUnicode>().unwrap())
        .create("values")
        .unwrap();
}

#[derive(Clone, Copy)]
enum TypedElement {
    Ascii,
    FourBytes,
    TwoBytes,
}

#[derive(Clone, Copy)]
struct FillCase {
    schema: Schema,
    creation: Creation,
    properties: bool,
    fill_time: FillTime,
}

#[derive(Clone, Copy)]
enum Creation {
    Buffered,
    Edit,
    Streaming,
}

impl Creation {
    fn write(self, path: &Path, configure: impl FnOnce(&mut DatasetBuilder)) {
        match self {
            Self::Buffered | Self::Streaming => {
                let mut builder = FileBuilder::new();
                configure(builder.create_dataset("values"));
                if matches!(self, Self::Buffered) {
                    std::fs::write(path, builder.finish().unwrap()).unwrap();
                } else {
                    builder.write(path).unwrap();
                }
            }
            Self::Edit => {
                FileBuilder::new().write(path).unwrap();
                let file = session::open_rw(path).unwrap();
                file.root().create_dataset("values", configure).unwrap();
                file.commit().unwrap();
                file.close().unwrap();
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Schema {
    Allocated,
    AllocatedFiltered,
    Chunked,
    Contiguous,
    Deferred,
    Filtered,
    Scalar,
}

impl Schema {
    fn allocated(self) -> bool {
        matches!(self, Self::Allocated | Self::AllocatedFiltered)
    }
    fn filtered(self) -> bool {
        matches!(self, Self::Filtered | Self::AllocatedFiltered)
    }
    fn chunked(self) -> bool {
        !matches!(self, Self::Contiguous | Self::Scalar)
    }
    fn dims(self) -> &'static [u64] {
        match self {
            Self::Scalar => &[],
            Self::Deferred => &[0],
            Self::Allocated
            | Self::AllocatedFiltered
            | Self::Chunked
            | Self::Contiguous
            | Self::Filtered => &[3],
        }
    }
    fn elements(self) -> usize {
        self.dims()
            .iter()
            .map(|value| usize::try_from(*value).unwrap())
            .product()
    }
}

fn assert_source_string(
    path: &Path,
    expected_datatype: &Datatype,
    native_padding: NativeStringPadding,
    native_descriptor: &TypeDescriptor,
    fill: &[u8],
    expected: &[u8],
    allocated: bool,
) {
    let native = libhdf5::File::open(path).unwrap();
    let dataset = native.dataset("values").unwrap();
    let dtype = dataset.dtype().unwrap();
    assert_eq!(dtype.string_padding().unwrap(), native_padding);
    assert_eq!(dtype.to_descriptor().unwrap(), *native_descriptor);
    assert_eq!(native_fill_bytes(&dataset), fill);
    assert_eq!(native_element_bytes(&dataset), expected);
    assert_eq!(dataset.storage_size() == 0, !allocated);
    drop(dtype);
    drop(dataset);
    native.close().unwrap();
    let pure = File::open(path).unwrap();
    let dataset = pure.dataset("values").unwrap();
    assert_eq!(&dataset.datatype().unwrap(), expected_datatype);
    assert_eq!(dataset.read_raw().unwrap(), expected);
    drop(dataset);
    pure.close().unwrap();
}

fn assert_native(
    path: &Path,
    datatype: &TypeDescriptor,
    fill: &[u8],
    fill_time: NativeFillTime,
    values: Option<&[u8]>,
    allocated: bool,
) {
    let native = libhdf5::File::open(path).unwrap();
    let dataset = native.dataset("values").unwrap();
    assert_eq!(dataset.dtype().unwrap().to_descriptor().unwrap(), *datatype);
    assert_eq!(dataset.dcpl().unwrap().get_fill_time().unwrap(), fill_time);
    assert_eq!(native_fill_bytes(&dataset), fill);
    if let Some(values) = values {
        assert_eq!(native_element_bytes(&dataset), values);
    }
    assert_eq!(dataset.storage_size() > 0, allocated);
    if !allocated {
        assert_eq!(dataset.offset(), None);
        if dataset.chunk().is_some() {
            assert_eq!(dataset.num_chunks(), Some(0));
        }
    }
    drop(dataset);
    native.close().unwrap();
}

fn extend_native(path: &Path, elements: usize) {
    let native = libhdf5::File::open_rw(path).unwrap();
    native
        .dataset("values")
        .unwrap()
        .resize([elements])
        .unwrap();
    native.close().unwrap();
}

fn native_fill_bytes(dataset: &libhdf5::Dataset) -> Vec<u8> {
    let datatype = fixed_datatype(dataset);
    let properties = dataset.dcpl().unwrap();
    let mut bytes = vec![0; datatype.size()];
    libhdf5::sync::sync(|| {
        // SAFETY: The lock and live handles cover the call. `bytes` has exactly one complete
        // element of the checked fixed datatype, which has no pointers or variable-length data.
        unsafe {
            assert_eq!(
                h5p::H5Pget_fill_value(properties.id(), datatype.id(), bytes.as_mut_ptr().cast()),
                0
            );
        }
    });
    bytes
}

fn native_element_bytes(dataset: &libhdf5::Dataset) -> Vec<u8> {
    let datatype = fixed_datatype(dataset);
    let mut bytes = vec![0; datatype.size().checked_mul(dataset.size()).unwrap()];
    libhdf5::sync::sync(|| {
        // SAFETY: The lock and live handles cover the call. The initialized buffer holds the
        // complete dataset in its checked fixed datatype, with no pointers or variable lengths.
        unsafe {
            assert_eq!(
                h5d::H5Dread(
                    dataset.id(),
                    datatype.id(),
                    H5S_ALL,
                    H5S_ALL,
                    H5P_DEFAULT,
                    bytes.as_mut_ptr().cast()
                ),
                0
            );
        }
    });
    bytes
}

fn fixed_datatype(dataset: &libhdf5::Dataset) -> NativeDatatype {
    let datatype = dataset.dtype().unwrap();
    let descriptor = datatype.to_descriptor().unwrap();
    let is_byte_array = matches!(&descriptor, TypeDescriptor::FixedArray(base, _) if **base == TypeDescriptor::Unsigned(IntSize::U1));
    assert!(
        is_byte_array
            || matches!(
                descriptor,
                TypeDescriptor::FixedAscii(_) | TypeDescriptor::FixedUnicode(_)
            ),
        "expected a fixed string or byte array, got {descriptor:?}"
    );
    datatype
}
