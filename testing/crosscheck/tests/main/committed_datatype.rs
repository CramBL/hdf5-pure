#![cfg(feature = "__libhdf5-1.10")]
//! Committed (`H5Tcommit`) datatypes, written by libhdf5 and read
//! back by hdf5-pure (issue #254).
//!
//! A committed datatype is stored in its own object header, and every object that
//! uses it stores a *reference* to that header in place of the type. Nothing in
//! the referring bytes says so — a version 2 reference to address `0x320` decodes
//! as a perfectly well-formed zero-width time datatype — so the only thing that
//! separates a reference from an encoding is a flag bit, and reading the bytes
//! without it returns the wrong type with no error anywhere.
//!
//! The read-side fixtures here are built through the C library's own
//! `H5Tcommit2`, so the type each object *should* report is the one the C library
//! reads back from the same file. The write side runs the other way: this crate
//! places the committed object and the C library is asked whether the type it
//! finds is committed, which is the question no pure-Rust round trip can answer
//! about itself.

use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::ArrayType;
use hdf5_pure::CharacterSet;
#[cfg(target_endian = "little")]
use hdf5_pure::CompoundMember;
#[cfg(target_endian = "little")]
use hdf5_pure::CompoundType;
#[cfg(target_endian = "little")]
use hdf5_pure::CompoundTypeBuilder;
use hdf5_pure::DatatypeByteOrder;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FixedPointType;
use hdf5_pure::StringPadding;
use hdf5_pure::StringType;
use hdf5_pure::UserblockSize;
use hdf5_pure::VariableLengthStringType;
use hdf5_pure::VariableLengthType;
use hdf5_pure::{AttrValue, Datatype, Error, File, FormatError, Object, RepackOptions};
#[cfg(target_endian = "little")]
use libhdf5::File as NativeFile;
use libhdf5::Location;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::attribute_create::CharEncoding;
use libhdf5::types::TypeDescriptor;
use libhdf5::types::VarLenUnicode;
use libhdf5::{ObjectReference1, ReferencedObject};
use rstest::rstest;

use test_util_hdf5::assertion;
use test_util_hdf5::native::file;
#[cfg(target_endian = "little")]
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

/// What a fixture puts in the file, so every assertion below names one constant
/// rather than repeating a literal the fixture could drift away from.
const ATTR_VALUE: i32 = 7;
const DATASET_VALUES: [i32; 3] = [10, 20, 30];
const USERBLOCK_SIZE: u64 = 512;

/// The i32 type every fixture commits, as this crate decodes it. Committing does
/// not change the encoding — only where it is stored — so the answer a resolved
/// reference must produce is exactly the answer an inline `H5T_STD_I32LE` gives.
fn committed_i32() -> Datatype {
    Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    )
}

/// Commit `dtype` in `loc` under `name`. Afterwards `dtype` itself is the
/// committed type.
fn commit_type(loc: &libhdf5::Group, name: &str, dtype: &libhdf5::Datatype) {
    loc.commit_datatype(name, dtype)
        .unwrap_or_else(|e| panic!("commit {name:?}: {e}"));
}

/// Create `name` in `loc` with element type `dtype`, holding `values`. `chunk`
/// makes it chunked and resizable. `None` is contiguous storage.
fn write_i32_dataset(
    loc: &libhdf5::Group,
    name: &str,
    dtype: &libhdf5::Datatype,
    chunk: Option<usize>,
    values: &[i32],
) {
    let builder = loc.new_dataset_builder().empty_as(dtype);
    let dataset = match chunk {
        Some(size) => builder
            .chunk([size])
            .shape(libhdf5::SimpleExtents::resizable([values.len()]))
            .create(name),
        None => builder.shape([values.len()]).create(name),
    }
    .unwrap_or_else(|e| panic!("create {name:?}: {e}"));
    dataset
        .write(values)
        .unwrap_or_else(|e| panic!("write {name:?}: {e}"));
}

/// What a fixture puts the committed `/mytype` to use for.
///
/// The two uses are separable on purpose. Repack refuses each of them in its own
/// place, and a fixture carrying both lets either refusal stand in for the other:
/// remove one and the file is still refused, by the other, with every test still
/// green.
#[derive(Clone, Copy, Default)]
struct Fixture {
    /// A `shared_attr` attribute on the root group and on `/data` whose datatype
    /// is the committed one.
    committed_attrs: bool,
    /// A `/typed` dataset whose *element* type is the committed one.
    committed_dataset: bool,
    /// Further committed attributes on the root, enough of them to push its
    /// attribute storage out of the object header and into a fractal heap — a
    /// separate decode path with the same defect.
    dense_attrs: usize,
}

/// Everything the committed type can be used for, which is what the read-side
/// tests want: one file exercising every path.
const EVERYTHING: Fixture = Fixture {
    committed_attrs: true,
    committed_dataset: true,
    dense_attrs: 0,
};

/// Write a file whose `/mytype` is a committed i32, put to the uses `fixture`
/// names. `/data` and the ordinary `plain` attribute beside each committed one
/// are always present.
fn write_committed_fixture(path: &Path, fixture: Fixture) {
    fill_committed_fixture(&file::libhdf5_create_v18(path), fixture);
}

/// The objects of [`write_committed_fixture`], in a file already created.
fn fill_committed_fixture(file: &libhdf5::File, fixture: Fixture) {
    let dtype = libhdf5::Datatype::from_type::<i32>().expect("transient i32 type");
    commit_type(file, "mytype", &dtype);

    // An ordinary dataset to hang attributes on.
    let data = file
        .new_dataset::<f64>()
        .shape([1])
        .create("data")
        .expect("create /data");
    data.write(&[1.0f64]).expect("write /data");

    let owners: [&Location; 2] = [file, &data];
    for owner in owners {
        if fixture.committed_attrs {
            write_attr(owner, "shared_attr", Some(&dtype), ATTR_VALUE);
        }
        // An ordinary attribute beside it: the C library abandons an object's
        // whole attribute list when one attribute fails to decode, so a healthy
        // neighbour is what makes that collateral damage visible.
        write_attr(owner, "plain", None, -ATTR_VALUE);
    }

    for i in 0..fixture.dense_attrs {
        write_attr(file, &format!("dense{i:02}"), Some(&dtype), i as i32);
    }

    if fixture.committed_dataset {
        // A dataset whose *element* type is the committed one.
        write_i32_dataset(file, "typed", &dtype, None, &DATASET_VALUES);
    }
}

/// Create a one-element i32 attribute on `owner`. `committed` names the
/// committed type when the attribute is to reference one. `None` uses a fresh
/// transient copy, whose encoding the C library stores inline in the message.
fn write_attr(owner: &Location, name: &str, committed: Option<&libhdf5::Datatype>, value: i32) {
    let builder = match committed {
        // ASCII, because the wrapper's attribute builder defaults to UTF-8.
        // `H5A__set_version` in `H5Aint.c` of HDF5 2.2.0 encodes version 3
        // whenever an attribute's declared character set is not ASCII, so the
        // default would lift the `Earliest`-bound fixture's message from
        // version 2 to version 3, and change the character set byte of the
        // `V18`-bound fixtures, whose low bound pins version 3 through
        // `H5O_attr_ver_bounds`.
        Some(dtype) => owner
            .new_attr_builder()
            .empty_as(dtype)
            .char_encoding(CharEncoding::Ascii),
        None => owner.new_attr::<i32>(),
    };
    builder
        .shape([1])
        .create(name)
        .unwrap_or_else(|e| panic!("create attribute {name}: {e}"))
        .write(&[value])
        .unwrap_or_else(|e| panic!("write attribute {name}: {e}"));
}

/// An attribute whose datatype is a committed one reports the type it names, on
/// the root group and on a dataset alike — and reports its value, which the
/// zero-width type the reference used to decode as made unreadable.
#[rstest]
#[cfg(target_endian = "little")]
fn a_committed_attribute_datatype_resolves_to_the_type_it_names(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.h5");
    write_committed_fixture(&path, EVERYTHING);

    let file = backend.open(&path).unwrap();
    for (owner, datatypes, attrs) in [
        (
            "root group",
            test_util_hdf5::attr::attr_datatypes_map(file.root().attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap()),
        ),
        (
            "/data",
            test_util_hdf5::attr::attr_datatypes_map(
                file.dataset("data").unwrap().attrs().unwrap(),
            ),
            test_util_hdf5::attr::attrs_map(file.dataset("data").unwrap().attrs().unwrap()),
        ),
    ] {
        assert_eq!(
            datatypes.get("shared_attr"),
            Some(&committed_i32()),
            "{owner}: a committed attribute datatype was not resolved"
        );
        assert_eq!(
            attrs.get("shared_attr"),
            Some(&AttrValue::I32Array(vec![ATTR_VALUE])),
            "{owner}: a committed attribute's value was dropped"
        );
        // The ordinary attribute beside it is unaffected. Both fixtures' attributes
        // share one rank-1 dataspace, so both arrive as arrays.
        assert_eq!(
            attrs.get("plain"),
            Some(&AttrValue::I32Array(vec![-ATTR_VALUE])),
            "{owner}: an inline attribute changed"
        );
    }
    file.close().unwrap();
}

/// A dataset whose element type is committed reads its elements. The old decode
/// produced a zero-width type, which is the one thing that cannot hold any data
/// at all.
#[rstest]
#[cfg(target_endian = "little")]
fn a_committed_dataset_datatype_resolves_and_its_data_reads(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.h5");
    write_committed_fixture(&path, EVERYTHING);

    let file = backend.open(&path).unwrap();
    let typed = file.dataset("typed").unwrap();
    assert_eq!(typed.datatype().unwrap(), committed_i32());
    assert_eq!(typed.read::<i32>().unwrap(), DATASET_VALUES);
    drop(typed);
    file.close().unwrap();
}

#[rstest]
#[case::zero_base(0, 0)]
#[case::userblock(512, 512)]
#[case::forward_relocated(0, 512)]
#[case::backward_relocated(512, 0)]
#[cfg(target_endian = "little")]
fn committed_datatypes_resolve_in_dense_attribute_storage(
    #[case] encoded_base: usize,
    #[case] effective_base: usize,
    #[values(3, 5_000)] elements: usize,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
) {
    const DENSE: usize = 40;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense.h5");
    let file = NativeFile::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V18, LibraryVersion::latest())
        })
        .with_fcpl(|properties| properties.userblock(encoded_base as u64))
        .create(&path)
        .unwrap();
    fill_committed_fixture(
        &file,
        Fixture {
            dense_attrs: DENSE,
            ..EVERYTHING
        },
    );
    let datatype = file.dataset("typed").unwrap().dtype().unwrap();
    let expected = vec![ATTR_VALUE; elements];
    let attribute = file
        .new_attr_builder()
        .empty_as(&datatype)
        .shape([elements])
        .create("large")
        .unwrap();
    attribute.write(&expected).unwrap();
    assert!(attribute.dtype().unwrap().is_committed());
    assert_eq!(attribute.read_raw::<i32>().unwrap(), expected);
    drop(attribute);
    drop(datatype);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        test_util::fractal_heap::huge_object_count(&bytes),
        u64::from(elements == 5_000)
    );
    let mut relocated = vec![0; effective_base];
    relocated.extend_from_slice(&bytes[encoded_base..]);
    std::fs::write(&path, relocated).unwrap();
    let file = backend.open(&path).unwrap();
    let datatypes = test_util_hdf5::attr::attr_datatypes_map(file.root().attrs().unwrap());
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert_eq!(datatypes.len(), DENSE + 3);
    assert_eq!(attrs.len(), DENSE + 3);
    assert_eq!(datatypes.get("large"), Some(&committed_i32()));
    assert_eq!(attrs.get("large"), Some(&AttrValue::I32Array(expected)));
    for i in 0..DENSE {
        let name = format!("dense{i:02}");
        assert_eq!(datatypes.get(&name), Some(&committed_i32()));
        assert_eq!(
            attrs.get(&name),
            Some(&AttrValue::I32Array(vec![i32::try_from(i).unwrap()]))
        );
    }
    assert_eq!(
        attrs.get("shared_attr"),
        Some(&AttrValue::I32Array(vec![ATTR_VALUE]))
    );
    assert_eq!(
        attrs.get("plain"),
        Some(&AttrValue::I32Array(vec![-ATTR_VALUE]))
    );
    file.close().unwrap();
}

/// An in-place edit of an object that carries a committed attribute leaves that
/// attribute alone and still succeeds.
///
/// The editor walks an object-header region with no file context, so it cannot
/// decode the committed attribute — but it does not need to. The reference stays
/// valid inside the same file, and identifying an attribute by name never needs
/// its datatype, so refusing the whole object because one of its neighbours is
/// committed would be a limit with no cause.
#[test]
#[cfg(target_endian = "little")]
fn an_edit_passes_over_a_committed_attribute_it_does_not_touch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.h5");
    write_committed_fixture(&path, EVERYTHING);

    {
        let file = session::open_rw(&path).unwrap();
        file.root().set_attr("added", AttrValue::I64(5)).unwrap();
        file.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    let attrs = test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap());
    assert_eq!(attrs.get("added"), Some(&AttrValue::I64(5)));
    assert_eq!(
        attrs.get("shared_attr"),
        Some(&AttrValue::I32Array(vec![ATTR_VALUE])),
        "the committed attribute did not survive an edit beside it"
    );
    assert_eq!(
        test_util_hdf5::attr::attr_datatypes_map(file.root().attrs().unwrap()).get("shared_attr"),
        Some(&committed_i32())
    );
    drop(file);

    // And the C library reads the result. This crate accepting its own output
    // proves nothing on its own: one bad attribute makes libhdf5 abandon an
    // object's whole attribute list, which is exactly the damage a rewrite of a
    // committed reference does and exactly what a pure-Rust round trip cannot see.
    let c_file = libhdf5::File::open(&path).expect("C library must open the edited file");
    let mut names = c_file.attr_names().expect("C library must list attributes");
    names.sort();
    assert_eq!(
        names,
        vec![
            "added".to_owned(),
            "plain".to_owned(),
            "shared_attr".to_owned()
        ]
    );
    assert_eq!(
        c_file
            .attr("shared_attr")
            .unwrap()
            .read_1d::<i32>()
            .unwrap()
            .to_vec(),
        vec![ATTR_VALUE]
    );
}

/// A cross-file copy of an object carrying a committed attribute is refused.
///
/// The copy moves the attribute's bytes verbatim, and those bytes are an address
/// in the *source* file — nothing in the destination is at it. The object-header
/// record's own shared flag does not report this: it describes the attribute
/// message, not the datatype field inside it, so the screen has to read the
/// attribute's flags byte to see it at all.
#[test]
fn a_cross_file_copy_refuses_a_committed_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("committed.h5");
    let dst_path = dir.path().join("dest.h5");
    write_committed_fixture(&src_path, EVERYTHING);
    FileBuilder::new().write(&dst_path).unwrap();

    let source = File::open(&src_path).unwrap();
    let dest = session::open_rw(&dst_path).unwrap();
    let err = dest
        .copy_from(&source, "data", "data")
        .expect_err("a committed attribute must not cross files");
    assertion::edit_unsupported(
        &err,
        "an attribute with a committed (shared) datatype cannot be copied to another file yet",
    );
}

/// An in-place append to a dataset whose element type is committed is refused.
///
/// The append engine walks the object header itself and sizes each element from
/// the datatype message's bytes. Those bytes are a reference, and they decode as
/// a zero-width type — so without reading the record's shared flag the engine
/// takes its geometry from a type the dataset does not have. A typed append then
/// fails with a misleading complaint that the element type does not match, and
/// [`Dataset::append_raw`], which has no type to compare against, would stride
/// through the data one byte per element. libhdf5 writes this shape for
/// `maxshape=(None,)` on a latest-format file.
#[test]
fn an_in_place_append_refuses_a_committed_element_type() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("appendable.h5");
    write_appendable_committed_fixture(&path);

    let file = session::open_rw(&path).unwrap();
    let mut typed = file.dataset("typed").unwrap();
    let err = typed
        .append(&[40i32])
        .expect_err("an append must not size its elements from a reference");
    assertion::append_in_place_unsupported(
        &err,
        "dataset has a committed (shared) datatype, dataspace, or filter pipeline",
    );
}

/// A latest-format file whose `/typed` is chunked, unlimited along its one
/// dimension, and typed by the committed `/mytype` — the extensible-array shape
/// this crate's in-place append engine maintains.
fn write_appendable_committed_fixture(path: &Path) {
    let file = file::libhdf5_create_v18(path);
    let dtype = libhdf5::Datatype::from_type::<i32>().expect("transient i32 type");
    commit_type(&file, "mytype", &dtype);
    write_i32_dataset(&file, "typed", &dtype, Some(4), &DATASET_VALUES);
}

/// The streaming backend reads a committed datatype through the same reference,
/// resolved by reading the target object header on demand rather than indexing a
/// slice. Two backends, one answer.
#[test]
#[cfg(target_endian = "little")]
fn the_streaming_backend_resolves_a_committed_datatype_too() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.h5");
    write_committed_fixture(&path, EVERYTHING);

    let file = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attr_datatypes_map(file.root().attrs().unwrap()).get("shared_attr"),
        Some(&committed_i32())
    );
    assert_eq!(
        file.dataset("typed").unwrap().datatype().unwrap(),
        committed_i32()
    );
    assert_eq!(
        file.dataset("typed").unwrap().read::<i32>().unwrap(),
        DATASET_VALUES
    );
}

/// Whether the C library calls the datatype of `path`'s dataset a committed one,
/// and the address of the object it names.
///
/// `H5Tcommitted` is the crosscheck that matters: this crate reading back its own
/// reference proves only that it agrees with itself, while the C library saying
/// "committed" means the file really carries the shared-message encoding a named
/// type is made of.
fn dataset_type_is_committed(file: &libhdf5::File, path: &str) -> bool {
    file.dataset(path)
        .unwrap_or_else(|e| panic!("open {path}: {e}"))
        .dtype()
        .expect("dataset datatype")
        .is_committed()
}

/// The same question for an attribute, which stores its reference in the
/// attribute message rather than in a header message record — a separate encoding
/// with a separate flag.
fn attr_type_is_committed(file: &libhdf5::File, owner: &str, attr: &str) -> bool {
    let owner: Location = if owner.is_empty() {
        (*file.group("/").expect("open root group")).clone()
    } else {
        (**file.dataset(owner).expect("open attribute owner")).clone()
    };
    owner
        .attr(attr)
        .unwrap_or_else(|e| panic!("open attribute {attr}: {e}"))
        .dtype()
        .expect("attribute datatype")
        .is_committed()
}

/// A repack carries every use of a committed type across as a use of the *same*
/// committed type, rather than inlining a copy of the encoding.
///
/// Inlining would read back correctly and still lose what makes the type named:
/// `h5dump` would stop printing `DATATYPE "/mytype"`, and objects that shared one
/// type would each declare their own. So the assertions are about identity — the
/// C library calling each type committed, and both users resolving to the one
/// object — not about the values alone. Before #254 this same call returned `Ok`
/// and produced a file libhdf5 could not read *any* attributes from.
#[test]
#[cfg(target_endian = "little")]
fn repack_reproduces_a_committed_datatype() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("committed.h5");
    let dst = dir.path().join("repacked.h5");
    write_committed_fixture(&src, EVERYTHING);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).expect("repack a committed datatype");

    // libhdf5's verdict on the output, taken before this crate's, because
    // it is the one that cannot be satisfied by agreeing with the writer.
    {
        let file = libhdf5::File::open(&dst).expect("C library opens the repacked file");
        assert!(
            dataset_type_is_committed(&file, "typed"),
            "the repacked dataset must still name a committed type, not carry an inline copy"
        );
        assert!(
            attr_type_is_committed(&file, "", "shared_attr"),
            "the repacked root attribute must still name a committed type"
        );
        assert!(
            attr_type_is_committed(&file, "data", "shared_attr"),
            "the repacked dataset attribute must still name a committed type"
        );
        assert!(
            !attr_type_is_committed(&file, "data", "plain"),
            "an attribute that was inline in the source must not become committed"
        );
        assert_eq!(
            file.dataset("typed")
                .unwrap()
                .read_1d::<i32>()
                .unwrap()
                .to_vec(),
            DATASET_VALUES.to_vec()
        );
    }

    // And the named object itself is back, holding the type it held.
    let out = File::open(&dst).expect("hdf5-pure opens the repacked file");
    assert_eq!(
        out.dataset("typed").unwrap().datatype().unwrap(),
        committed_i32()
    );
    let root_attr = test_util_hdf5::attr::attr_datatypes_map(out.root().attrs().unwrap());
    assert_eq!(root_attr.get("shared_attr"), Some(&committed_i32()));
    assert_eq!(
        test_util_hdf5::attr::attrs_map(out.root().attrs().unwrap()).get("shared_attr"),
        Some(&AttrValue::I32Array(vec![ATTR_VALUE]))
    );
}

#[test]
#[cfg(target_endian = "little")]
fn repack_reproduces_a_committed_datatype_in_a_file_with_a_userblock() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("committed.h5");
    let dst = dir.path().join("repacked.h5");
    fill_committed_fixture(
        &libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| p.userblock(USERBLOCK_SIZE))
            .create(&src)
            .unwrap(),
        EVERYTHING,
    );

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let file = libhdf5::File::open(&dst).unwrap();
    assert!(dataset_type_is_committed(&file, "typed"));
    assert!(attr_type_is_committed(&file, "", "shared_attr"));
    assert!(attr_type_is_committed(&file, "data", "shared_attr"));
    assert_eq!(
        file.dataset("typed")
            .unwrap()
            .read_1d::<i32>()
            .unwrap()
            .to_vec(),
        DATASET_VALUES.to_vec()
    );
}

#[test]
#[cfg(target_endian = "little")]
fn repack_keeps_committed_type_identity_when_names_decode_identically() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.h5");
    let destination = directory.path().join("repacked.h5");
    write_committed_fixture(&source, EVERYTHING);
    let native = libhdf5::File::open_rw(&source).unwrap();
    commit_type(
        &native,
        "x�",
        &libhdf5::Datatype::from_type::<i32>().unwrap(),
    );
    test_util_hdf5::native::dense_links::rename_link_bytes(&native, b"mytype", b"x\xff");
    native.close().unwrap();
    hdf5_pure::repack(&source, &destination, &RepackOptions::new()).unwrap();
    let native = libhdf5::File::open(&destination).unwrap();
    let dataset = native.dataset("typed").unwrap();
    let datatype = dataset.dtype().unwrap();
    assert!(datatype.is_committed());
    let identity = datatype.as_location().unwrap().loc_info().unwrap().token;
    assert_ne!(identity, native.loc_info_by_name("x�").unwrap().token);
    assert_eq!(
        native
            .attr("shared_attr")
            .unwrap()
            .dtype()
            .unwrap()
            .as_location()
            .unwrap()
            .loc_info()
            .unwrap()
            .token,
        identity
    );
    assert_eq!(
        native
            .dataset("data")
            .unwrap()
            .attr("shared_attr")
            .unwrap()
            .dtype()
            .unwrap()
            .as_location()
            .unwrap()
            .loc_info()
            .unwrap()
            .token,
        identity
    );
    assert_eq!(dataset.read_raw::<i32>().unwrap(), DATASET_VALUES);
    drop(datatype);
    drop(dataset);
    native.close().unwrap();
    directory.close().unwrap();
}

/// Two users of one committed type stay two users of *one* type across a repack.
///
/// This is the assertion an inline copy passes right up until it is asked: with
/// the encoding written into each user, every value still reads and every type
/// still compares equal, and the file has silently become one where the objects
/// no longer share anything. Address identity is what distinguishes them.
#[test]
#[cfg(target_endian = "little")]
fn users_of_one_committed_type_still_share_one_object() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("committed.h5");
    let dst = dir.path().join("repacked.h5");
    write_committed_fixture(&src, EVERYTHING);
    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).expect("repack");

    let out = File::open(&dst).unwrap();
    assert_eq!(
        out.root().named_datatypes().unwrap(),
        vec!["mytype".to_owned()],
        "the output must hold exactly one committed object"
    );
    // With one committed object in the file and the C library calling both users'
    // types committed, the two name that object: a committed type has nowhere
    // else to live.
    let file = libhdf5::File::open(&dst).unwrap();
    assert!(dataset_type_is_committed(&file, "typed"));
    assert!(attr_type_is_committed(&file, "data", "shared_attr"));
    assert_eq!(
        out.root().named_datatype("mytype").unwrap(),
        committed_i32()
    );
}

#[rstest]
#[case::c_written(write_c_committed_string_fixture)]
#[case::pure_written(write_pure_committed_string_fixture)]
fn a_committed_string_attribute_stays_committed_across_a_repack(#[case] write: fn(&Path)) {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("src.h5"), dir.path().join("dst.h5"));
    write(&src);
    assert!(attr_type_is_committed(
        &libhdf5::File::open(&src).unwrap(),
        "",
        "label"
    ));

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let file = libhdf5::File::open(&dst).unwrap();
    assert!(attr_type_is_committed(&file, "", "label"));
    assert_eq!(
        file.attr("label")
            .unwrap()
            .read_scalar::<VarLenUnicode>()
            .unwrap()
            .as_str(),
        "m/s"
    );
    let out = File::open(&dst).unwrap();
    assert_eq!(
        out.root().named_datatypes().unwrap(),
        vec!["strtype".to_owned()]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(out.root().attrs().unwrap()).get("label"),
        Some(&AttrValue::VarLenString("m/s".into()))
    );
}

#[test]
fn a_committed_char_sequence_attribute_on_a_dataset_stays_committed_across_a_repack() {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("src.h5"), dir.path().join("dst.h5"));
    let mut builder = FileBuilder::new();
    let char_sequence = Datatype::VariableLength(VariableLengthType::sequence(Datatype::String(
        StringType::new(
            const { NonZeroU32::new(1).unwrap() },
            StringPadding::NullTerminate,
            CharacterSet::Ascii,
        ),
    )));
    builder.commit_datatype("fields", char_sequence);
    builder
        .create_dataset("data")
        .with_data::<i32>(&[1])
        .set_attr_committed(
            "names",
            AttrValue::VarLenAsciiCharArray(vec!["a".into(), "bc".into()]),
            "fields",
        );
    builder.write(&src).unwrap();
    assert!(attr_type_is_committed(
        &libhdf5::File::open(&src).unwrap(),
        "data",
        "names"
    ));

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert!(attr_type_is_committed(
        &libhdf5::File::open(&dst).unwrap(),
        "data",
        "names"
    ));
    let out = File::open(&dst).unwrap();
    assert_eq!(
        out.root().named_datatypes().unwrap(),
        vec!["fields".to_owned()]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(out.dataset("data").unwrap().attrs().unwrap()).get("names"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            "a".into(),
            "bc".into()
        ]))
    );
}

/// Writes, through the C library, a root attribute `label` that holds "m/s" and whose datatype is
/// the variable-length UTF-8 string type committed at `/strtype`.
fn write_c_committed_string_fixture(path: &Path) {
    let file = libhdf5::File::create(path).unwrap();
    let dtype = libhdf5::Datatype::from_descriptor(&TypeDescriptor::VarLenUnicode).unwrap();
    file.commit_datatype("strtype", &dtype).unwrap();
    let value: VarLenUnicode = "m/s".parse().unwrap();
    file.new_attr_builder()
        .empty_as(&dtype)
        .shape(())
        .create("label")
        .unwrap()
        .write_scalar(&value)
        .unwrap();
}

/// Writes the attribute and the committed type of [`write_c_committed_string_fixture`] through
/// this crate.
fn write_pure_committed_string_fixture(path: &Path) {
    let mut builder = FileBuilder::new();
    let strtype = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::with_base_type(
            StringPadding::NullTerminate,
            CharacterSet::Utf8,
            Datatype::u8(),
        )
        .unwrap(),
    ));
    builder.commit_datatype("strtype", strtype);
    builder.set_attr_committed("label", AttrValue::VarLenString("m/s".into()), "strtype");
    builder.write(path).unwrap();
}

/// A committed type a repack *drops* is refused by name rather than left dangling.
///
/// Dropping the object while something still names it is the one way a repack can
/// produce a reference to nothing, so it is refused where the naming object is
/// still known. The unreferenced case is the control: with nothing naming it, the
/// same drop is an ordinary one.
#[rstest]
#[case::dataset(Fixture { committed_dataset: true, ..Fixture::default() }, Some(r#"dataset "typed": names the committed datatype "mytype", which this repack drops"#))]
#[case::attribute(Fixture { committed_attrs: true, ..Fixture::default() }, Some(r#"dataset "data" attribute "shared_attr": names the committed datatype "mytype", which this repack drops"#))]
#[case::unused(Fixture::default(), None)]
fn repack_refuses_dropping_a_committed_type_still_in_use(
    #[case] fixture: Fixture,
    #[case] expected: Option<&str>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("committed.h5");
    let dst = dir.path().join("repacked.h5");
    write_committed_fixture(&src, fixture);

    let result = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("mytype"));
    match expected {
        Some(reason) => {
            assertion::repack_unsupported(result.unwrap_err(), reason);
            assert!(!dst.exists());
        }
        None => {
            result.unwrap();
            let out = File::open(&dst).unwrap();
            assert!(out.root().named_datatypes().unwrap().is_empty());
            assert_eq!(out.dataset("data").unwrap().read::<f64>().unwrap(), [1.0]);
            out.close().unwrap();
            let native = libhdf5::File::open(&dst).unwrap();
            assert_eq!(
                native.dataset("data").unwrap().read_raw::<f64>().unwrap(),
                [1.0]
            );
            native.close().unwrap();
        }
    }
}

/// A file this crate writes with a committed datatype is one the C library calls
/// committed.
///
/// This is the direction no self-consistency check can cover: reading back our own
/// reference proves the two halves of this crate agree, not that the file carries
/// what HDF5 calls a named type. `H5Tcommitted` is the C library's own answer, and
/// it is false for an inline encoding no matter how correct the bytes are.
#[test]
fn a_committed_datatype_this_crate_writes_reads_back_as_committed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("written.h5");

    let mut builder = FileBuilder::new();
    builder.commit_datatype("mytype", committed_i32());
    builder.set_attr_committed("root_attr", AttrValue::I32(ATTR_VALUE), "mytype");
    builder
        .create_dataset("typed")
        .with_data::<i32>(&DATASET_VALUES)
        // Absolute, where every other test here names the type relatively. This
        // is the only coverage of the absolute spelling, which the writer stores
        // under the same key as the relative one, so the two spellings must not
        // be made uniform.
        .with_committed_datatype("/mytype")
        .set_attr_committed("shared_attr", AttrValue::I32(ATTR_VALUE), "mytype");
    builder.write(&path).expect("write a committed datatype");

    let file = libhdf5::File::open(&path).expect("C library opens the file");
    assert!(
        dataset_type_is_committed(&file, "typed"),
        "the dataset's element type must be a named type, not an inline copy"
    );
    assert!(
        attr_type_is_committed(&file, "typed", "shared_attr"),
        "the dataset attribute's type must be a named type"
    );
    assert!(
        attr_type_is_committed(&file, "", "root_attr"),
        "the root attribute's type must be a named type"
    );
    assert_eq!(
        file.dataset("typed")
            .unwrap()
            .read_1d::<i32>()
            .unwrap()
            .to_vec(),
        DATASET_VALUES.to_vec(),
        "naming the type must not disturb the element bytes"
    );
    // The type object is a real child of the root group, not a stranded header.
    assert_eq!(
        File::open(&path).unwrap().root().named_datatypes().unwrap(),
        vec!["mytype".to_owned()]
    );
}

/// The same file with version 1 object headers, which keep the reference count
/// in the header prefix and carry no Object Reference Count message. The
/// count is the one the C library reads back from its own file.
#[test]
fn a_version_1_header_reports_the_reference_count_the_c_library_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed_v1.h5");
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_bounds(LibraryVersion::Earliest, LibraryVersion::V18))
        .create(&path)
        .expect("create a file with version 1 object headers");
    fill_committed_fixture(&file, EVERYTHING);
    file.close().unwrap();

    let c_count = libhdf5::File::open(&path)
        .unwrap()
        .loc_info_by_name("mytype")
        .unwrap()
        .num_links;
    assert_eq!(c_count, 4, "one link, one dataset and two attributes");
    assert_eq!(
        File::open(&path)
            .unwrap()
            .root()
            .named_datatype_references("mytype")
            .unwrap(),
        u32::try_from(c_count).unwrap()
    );
}

/// The reference count this crate writes for a committed type is the one the C
/// library writes for the same file.
///
/// The count is hard links plus every message naming the type — `H5O_link`, once
/// per link and once per dataset or attribute created against it. Nothing
/// *reading* a file notices a wrong count; it decides what happens when the type
/// is later unlinked, and a count of 1 means the first unlink destroys a type
/// other objects are still using. So the C library's own number for an equivalent
/// file is the only available ground truth, and this test takes it from a file
/// `H5Tcommit2` wrote rather than from a constant.
#[test]
fn the_reference_count_matches_what_the_c_library_writes() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("committed.h5");
    write_committed_fixture(&src, EVERYTHING);

    // One hard link, one dataset element type, two attribute datatypes.
    let expected = File::open(&src)
        .unwrap()
        .root()
        .named_datatype_references("mytype")
        .unwrap();
    assert_eq!(
        expected, 4,
        "the fixture links the type once and names it three times"
    );

    // A repack of that file.
    let dst = dir.path().join("repacked.h5");
    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).expect("repack");
    assert_eq!(
        File::open(&dst)
            .unwrap()
            .root()
            .named_datatype_references("mytype")
            .unwrap(),
        expected,
        "a repack must carry the reference count, not reset it"
    );

    // And a file built from scratch with the same shape.
    let written = dir.path().join("written.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("mytype", committed_i32());
    builder.set_attr_committed("shared_attr", AttrValue::I32(ATTR_VALUE), "mytype");
    builder
        .create_dataset("typed")
        .with_data::<i32>(&DATASET_VALUES)
        .with_committed_datatype("mytype")
        .set_attr_committed("shared_attr", AttrValue::I32(ATTR_VALUE), "mytype");
    builder.write(&written).expect("write");
    assert_eq!(
        File::open(&written)
            .unwrap()
            .root()
            .named_datatype_references("mytype")
            .unwrap(),
        expected,
        "the writer must count the same uses the C library counts"
    );
}

/// A dataset or attribute naming a type it does not match is refused, rather than
/// written as a file whose element bytes and declared type disagree.
///
/// The committed encoding is the only one in the file, so a reader takes it: an
/// i32 dataset that named an f64 type would have its bytes read as doubles, half
/// as many of them, with nothing anywhere reporting a problem.
#[test]
fn a_dataset_naming_a_type_it_does_not_match_is_refused() {
    let mut builder = FileBuilder::new();
    builder.commit_datatype("mytype", Datatype::f64());
    builder
        .create_dataset("typed")
        .with_data::<i32>(&DATASET_VALUES)
        .with_committed_datatype("mytype");
    let error = builder.finish().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected CommittedDatatypeMismatch, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::CommittedDatatypeMismatch {
            path: "mytype".into(),
            user: r#"dataset "typed""#.into(),
        }
    );
}

/// A path that commits no datatype is refused too, for the same reason: the
/// reference would name nothing.
#[test]
fn a_dataset_naming_a_type_the_file_does_not_commit_is_refused() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("typed")
        .with_data::<i32>(&DATASET_VALUES)
        .with_committed_datatype("nosuchtype");
    let error = builder.finish().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected UnknownCommittedDatatype, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::UnknownCommittedDatatype("nosuchtype".into())
    );
}

/// Dropping the *group* a committed type lives in is refused where something
/// outside that group still names the type.
///
/// The drop set names the group, not the type, so a membership test on the type's
/// own path sees nothing dropped and lets the repack proceed to a dataset naming
/// an object the output does not contain. The whole subtree goes with a dropped
/// group, so the check has to look at ancestors too.
#[test]
fn repack_refuses_dropping_the_group_a_named_type_lives_in() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("nested.h5");
    let dst = dir.path().join("repacked.h5");

    {
        let file = file::libhdf5_create_v18(&src);
        let dtype = libhdf5::Datatype::from_type::<i32>().expect("transient i32 type");
        let group = file.create_group("types").expect("create /types");
        commit_type(&group, "mytype", &dtype);
        write_i32_dataset(&file, "typed", &dtype, None, &DATASET_VALUES);
    }

    let options = RepackOptions::new().drop_path("types");
    assertion::repack_unsupported(
        hdf5_pure::repack(&src, &dst, &options).unwrap_err(),
        r#"dataset "typed": names the committed datatype "types/mytype", which this repack drops"#,
    );
    assert!(!dst.exists());
}

/// An object reference *to* a committed datatype crosses a repack, pointing at
/// the type's new address.
///
/// A committed datatype is an object, so `H5Rcreate` can address one, and repack
/// resolves such a reference exactly as it resolves one to a dataset or group.
/// Before the named type object was reproduced there was nothing on the other end
/// to point at, and the reference was refused.
#[test]
fn an_object_reference_to_a_committed_type_survives_a_repack() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("refs.h5");
    let dst = dir.path().join("repacked.h5");
    write_committed_fixture(&src, EVERYTHING);

    // Add a reference dataset pointing at `/mytype`, through the safe API.
    {
        let file = libhdf5::File::open_rw(&src).expect("reopen fixture");
        let reference: ObjectReference1 = file
            .reference("mytype")
            .expect("reference the committed type");
        file.new_dataset::<ObjectReference1>()
            .shape([1])
            .create("refs")
            .expect("create /refs")
            .write(&[reference])
            .expect("write /refs");
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).expect("repack a reference to a type");

    let file = libhdf5::File::open(&dst).expect("C library opens the output");
    let refs = file
        .dataset("refs")
        .unwrap()
        .read_1d::<ObjectReference1>()
        .unwrap();
    let target = file
        .dereference(&refs[0])
        .expect("the reference must resolve in the output");
    assert!(
        matches!(target, ReferencedObject::Datatype(_)),
        "the reference must still point at the committed datatype, got {target:?}"
    );
}

#[rstest]
#[case::dataset(false)]
#[case::attribute(true)]
fn an_in_place_dataset_creation_shares_a_committed_datatype(#[case] attribute: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit.h5");

    let mut builder = FileBuilder::new();
    builder.commit_datatype("mytype", committed_i32());
    builder
        .create_dataset("seed")
        .with_data::<i32>(&DATASET_VALUES);
    builder.write(&path).expect("write the base file");

    let file = session::open_rw(&path).expect("open for editing");
    file.root()
        .create_dataset("added", |builder| {
            builder.with_data::<i32>(&DATASET_VALUES);
            if attribute {
                builder.set_attr_committed("a", AttrValue::I32(ATTR_VALUE), "mytype");
            } else {
                builder.with_committed_datatype("mytype");
            }
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(native.loc_info_by_name("mytype").unwrap().num_links, 2);
    let added = native.dataset("added").unwrap();
    assert_eq!(
        added.read_1d::<i32>().unwrap().as_slice(),
        Some(&DATASET_VALUES[..])
    );
    if attribute {
        let attr = added.attr("a").unwrap();
        assert!(attr.dtype().unwrap().is_committed());
        assert_eq!(attr.read_scalar::<i32>().unwrap(), ATTR_VALUE);
        drop(attr);
    } else {
        assert!(added.dtype().unwrap().is_committed());
    }
    drop(added);
    assert_eq!(
        native
            .dataset("seed")
            .unwrap()
            .read_1d::<i32>()
            .unwrap()
            .as_slice(),
        Some(&DATASET_VALUES[..])
    );
    native.close().unwrap();
    dir.close().unwrap();
}

/// What the C library calls a named datatype is what this crate's by-name
/// lookups accept, and nothing else (issue #364).
///
/// A dataset's object header carries a datatype message of its own — its element
/// type — so a lookup that went looking for a datatype message found one, and
/// `named_datatype` answered with it. `/typed` is the case that makes the wrong
/// answer indistinguishable from a right one: its element type *is* the
/// committed type, so both names produced the same value, and nothing in the
/// result said which object had been asked for.
///
/// The classification is taken from `H5O_get_info_by_name` rather than from a
/// list written here: it and the `H5O_obj_type` that `H5Topen` gates on bottom
/// out in the same `H5O__obj_class_real`. This crate and the reference library
/// must classify the same file the same way, and only one of them is ground
/// truth.
#[test]
#[cfg(target_endian = "little")]
fn only_what_the_c_library_calls_a_named_datatype_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.h5");
    write_committed_fixture(&path, EVERYTHING);
    // A group as well, so all three of the C library's object classes are
    // present: a check written as "is not a dataset" would let this one through.
    {
        let file = libhdf5::File::open_rw(&path).expect("reopen fixture");
        file.create_group("g").expect("create /g");
    }

    let c_file = libhdf5::File::open(&path).expect("libhdf5 opens the fixture");
    let names = c_file.member_names().expect("root members");
    let ours = File::open(&path).expect("hdf5-pure opens the fixture");
    let root = ours.root();

    let (mut named, mut kinds) = (Vec::new(), Vec::new());
    for name in &names {
        let c_says = c_file.loc_type_by_name(name).expect("C library classifies");
        kinds.push(c_says);
        let got = root.named_datatype(name);
        if c_says == libhdf5::LocationType::NamedDatatype {
            named.push(name.clone());
            assert_eq!(
                got.expect("a committed type must read"),
                committed_i32(),
                "{name} is a named datatype to the C library"
            );
            assert_eq!(root.named_datatype_references(name).unwrap(), 4);
        } else {
            assert!(
                matches!(&got, Err(Error::NotANamedDatatype(p)) if p == name),
                "{name} is {c_says:?} to the C library, and answered {got:?}"
            );
            let error = root.named_datatype_references(name).unwrap_err();
            let Error::NotANamedDatatype(path) = error else {
                panic!("expected NotANamedDatatype, got {error:?}");
            };
            assert_eq!(&path, name);
        }
    }

    // The fixture is only worth this much if it holds every class the C library
    // distinguishes: a check written as "is not a dataset" passes a file with no
    // group in it. And the listing has to agree with the per-name answers above.
    for kind in [
        libhdf5::LocationType::Dataset,
        libhdf5::LocationType::Group,
        libhdf5::LocationType::NamedDatatype,
    ] {
        assert!(kinds.contains(&kind), "the fixture holds no {kind:?}");
    }
    assert_eq!(named, ["mytype"]);
    assert_eq!(root.named_datatypes().unwrap(), named);
}

#[rstest]
#[case::managed(3, false, 0)]
#[case::huge(5_000, true, 1)]
#[case::multiple_collections(65_536, false, 1)]
fn dense_attributes_resolve_committed_and_global_heap_references_through_relocation(
    #[case] count: usize,
    #[case] page: bool,
    #[case] huge_objects: u64,
) {
    let path = test_util::temp::temp_path("dense_references.h5");
    let strings: Vec<_> = (0..count).map(|i| format!("value_{i}")).collect();
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(4096).unwrap());
    if page {
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    }
    builder.commit_datatype(
        "text",
        Datatype::VariableLength(VariableLengthType::string(
            StringPadding::NullTerminate,
            CharacterSet::Utf8,
        )),
    );
    builder.set_attr_committed(
        "labels",
        AttrValue::VarLenStringArray(strings.clone()),
        "text",
    );
    for i in 0..8 {
        builder.set_attr(&format!("a{i}"), AttrValue::I64(i));
    }
    let group = builder.create_group("g");
    group.set_attr_committed(
        "labels",
        AttrValue::VarLenStringArray(strings.clone()),
        "text",
    );
    for i in 0..8 {
        group.set_attr(&format!("a{i}"), AttrValue::I64(i));
    }
    let dataset = builder.create_dataset("d");
    dataset.with_data::<i32>(&DATASET_VALUES);
    dataset.set_attr_committed(
        "labels",
        AttrValue::VarLenStringArray(strings.clone()),
        "text",
    );
    for i in 0..8 {
        dataset.set_attr(&format!("a{i}"), AttrValue::I64(i));
    }
    builder.write(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(test_util::fractal_heap::header_offsets(&bytes).len(), 3);
    assert_eq!(
        test_util::fractal_heap::huge_object_counts(&bytes),
        vec![huge_objects; 3]
    );
    {
        let rust = File::open(&path).unwrap();
        for attrs in [
            test_util_hdf5::attr::attrs_map(rust.root().attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(rust.group("g").unwrap().attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(rust.dataset("d").unwrap().attrs().unwrap()),
        ] {
            assert_eq!(attrs.len(), 9);
            assert_eq!(
                attrs["labels"],
                AttrValue::VarLenStringArray(strings.clone())
            );
        }
    }
    {
        let c = libhdf5::File::open(&path).unwrap();
        let group = c.group("g").unwrap();
        let dataset = c.dataset("d").unwrap();
        let locations: [&Location; 3] = [&c, &group, &dataset];
        for location in locations {
            let attr = location.attr("labels").unwrap();
            assert!(attr.dtype().unwrap().is_committed());
            let actual: Vec<_> = attr
                .read_raw::<VarLenUnicode>()
                .unwrap()
                .iter()
                .map(|value| value.as_str().to_owned())
                .collect();
            assert_eq!(actual, strings);
            assert_eq!(location.attr_names().unwrap().len(), 9);
        }
    }
    {
        let session = session::open_rw(&path).unwrap();
        session
            .root()
            .set_attr("added", AttrValue::VarLenString("resolved".into()))
            .unwrap();
        session
            .group("g")
            .unwrap()
            .set_attr("added", AttrValue::VarLenString("resolved".into()))
            .unwrap();
        session
            .dataset("d")
            .unwrap()
            .set_attr("added", AttrValue::VarLenString("resolved".into()))
            .unwrap();
        session.commit().unwrap();
        session.copy("g", "copied").unwrap();
        session.commit().unwrap();
    }
    let c = libhdf5::File::open(&path).unwrap();
    let group = c.group("g").unwrap();
    let copied = c.group("copied").unwrap();
    let dataset = c.dataset("d").unwrap();
    let locations: [&Location; 4] = [&c, &group, &dataset, &copied];
    for location in locations {
        assert_eq!(location.attr_names().unwrap().len(), 10);
        let attr = location.attr("labels").unwrap();
        assert!(attr.dtype().unwrap().is_committed());
        let actual: Vec<_> = attr
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .iter()
            .map(|value| value.as_str().to_owned())
            .collect();
        assert_eq!(actual, strings);
        assert_eq!(
            location
                .attr("added")
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
                .as_str(),
            "resolved"
        );
    }
}

#[rstest]
#[case::pure_writer(false)]
#[case::native_writer(true)]
#[cfg(target_endian = "little")]
fn nested_committed_datatypes_preserve_metadata_through_repack(
    #[case] native_writer: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("nested.h5");
    let output_path = directory.path().join("nested-repacked.h5");
    let datatype = nested_record_type();
    let values = [
        NestedRecord {
            values: [[1, 2], [3, 4]],
            tail: 5,
        },
        NestedRecord {
            values: [[6, 7], [8, 9]],
            tail: 10,
        },
    ];
    let expected_data: Vec<_> = (1i32..=10).flat_map(i32::to_le_bytes).collect();
    if native_writer {
        let native = file::libhdf5_create_v18(&source_path);
        let dtype = libhdf5::Datatype::from_type::<NestedRecord>().unwrap();
        native.commit_datatype("record", &dtype).unwrap();
        native
            .new_dataset_builder()
            .empty_as(&dtype)
            .shape([2])
            .create("typed")
            .unwrap()
            .write_raw(&values)
            .unwrap();
        native
            .new_dataset_builder()
            .with_data(&values)
            .create("inline")
            .unwrap();
        native
            .new_attr::<NestedRecord>()
            .create("inline")
            .unwrap()
            .write_scalar(&values[0])
            .unwrap();
        drop(dtype);
        native.close().unwrap();
    } else {
        let mut builder = FileBuilder::new();
        builder.commit_datatype("record", datatype.clone());
        builder
            .create_dataset("typed")
            .with_raw_data(datatype.clone(), expected_data.clone(), 2)
            .with_committed_datatype("record");
        builder
            .create_dataset("inline")
            .with_raw_data(datatype.clone(), expected_data.clone(), 2);
        builder.write(&source_path).unwrap();
    }
    let source = backend.open(&source_path).unwrap();
    assert_eq!(source.root().named_datatype("record").unwrap(), datatype);
    let canonical = nested_record_bytes();
    for name in ["typed", "inline"] {
        let dataset = source.dataset(name).unwrap();
        assert_eq!(dataset.datatype().unwrap(), datatype);
        assert_eq!(dataset.read_raw().unwrap(), expected_data);
        assert_eq!(
            hdf5_pure_format::__private::serialize_datatype(&dataset.datatype().unwrap()).unwrap(),
            canonical
        );
    }
    if native_writer {
        assert_eq!(
            test_util_hdf5::attr::attr_datatypes_map(source.root().attrs().unwrap()).get("inline"),
            Some(&datatype)
        );
    }
    hdf5_pure::repack_to_path(&source, &output_path, &RepackOptions::new()).unwrap();
    source.close().unwrap();
    let output = backend.open(&output_path).unwrap();
    assert_eq!(output.root().named_datatype("record").unwrap(), datatype);
    for name in ["typed", "inline"] {
        let dataset = output.dataset(name).unwrap();
        assert_eq!(dataset.datatype().unwrap(), datatype);
        assert_eq!(dataset.read_raw().unwrap(), expected_data);
        assert_eq!(
            hdf5_pure_format::__private::serialize_datatype(&dataset.datatype().unwrap()).unwrap(),
            canonical
        );
    }
    output.close().unwrap();
    for path in [&source_path, &output_path] {
        let native = libhdf5::File::open(path).unwrap();
        let expected_type = libhdf5::Datatype::from_type::<NestedRecord>()
            .unwrap()
            .to_descriptor()
            .unwrap();
        for name in ["typed", "inline"] {
            let dataset = native.dataset(name).unwrap();
            let dtype = dataset.dtype().unwrap();
            assert_eq!(dtype.is_committed(), name == "typed");
            assert_eq!(dtype.to_descriptor().unwrap(), expected_type);
            assert_eq!(dataset.read_raw::<NestedRecord>().unwrap(), values);
        }
        if native_writer {
            let attribute = native.attr("inline").unwrap();
            assert!(!attribute.dtype().unwrap().is_committed());
            assert_eq!(
                attribute.dtype().unwrap().to_descriptor().unwrap(),
                expected_type
            );
            assert_eq!(attribute.read_scalar::<NestedRecord>().unwrap(), values[0]);
        }
        native.close().unwrap();
    }
}

#[test]
#[cfg(target_endian = "little")]
fn nested_committed_datatype_mismatch_reports_the_dataset() {
    let mut builder = FileBuilder::new();
    builder.commit_datatype("record", nested_record_type());
    let Datatype::Compound(compound) = nested_record_type() else {
        panic!("expected compound fixture");
    };
    let mut members = compound.members().to_vec();
    let tail_name = members[1].name().clone();
    let tail_offset = members[1].byte_offset();
    members[1] = CompoundMember::new(tail_name, tail_offset, Datatype::u32());
    let mismatched = Datatype::Compound(CompoundType::new(compound.size(), members).unwrap());
    builder
        .create_dataset("typed")
        .with_raw_data(mismatched, vec![0; 20], 1)
        .with_committed_datatype("record");
    let error = builder.finish().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected CommittedDatatypeMismatch, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::CommittedDatatypeMismatch {
            path: "record".into(),
            user: "dataset \"typed\"".into(),
        }
    );
}

#[test]
fn libhdf5_committed_datatype_object_reference_and_object_open_match() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed-ref-open.h5");
    write_committed_fixture(&path, EVERYTHING);

    {
        let file = libhdf5::File::open_rw(&path).unwrap();
        file.create_group("sub").unwrap();
        let group_ref: ObjectReference1 = file.reference("sub").unwrap();
        let dataset_ref: ObjectReference1 = file.reference("typed").unwrap();
        let type_ref: ObjectReference1 = file.reference("mytype").unwrap();
        file.new_dataset::<ObjectReference1>()
            .shape([3])
            .create("all_refs")
            .unwrap()
            .write(&[group_ref, dataset_ref, type_ref])
            .unwrap();
        file.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    let expected_type = Datatype::FixedPoint(
        FixedPointType::new(
            4,
            if cfg!(target_endian = "big") {
                DatatypeByteOrder::BigEndian
            } else {
                DatatypeByteOrder::LittleEndian
            },
            true,
            0,
            32,
        )
        .unwrap(),
    );

    let dereferenced = pure.dataset("all_refs").unwrap().dereference().unwrap();
    assert_eq!(dereferenced.len(), 3);
    assert!(matches!(dereferenced[0], Object::Group(_)));
    let Object::Dataset(deref_ds) = &dereferenced[1] else {
        panic!("expected Dataset at index 1, got {:?}", dereferenced[1]);
    };
    assert_eq!(deref_ds.read::<i32>().unwrap(), DATASET_VALUES);
    let Object::NamedDatatype(deref_type) = &dereferenced[2] else {
        panic!(
            "expected NamedDatatype at index 2, got {:?}",
            dereferenced[2]
        );
    };
    assert_eq!(*deref_type, expected_type);

    assert!(matches!(pure.object("sub").unwrap(), Object::Group(_)));
    let Object::Dataset(opened_ds) = pure.object("typed").unwrap() else {
        panic!("expected Dataset from File::object");
    };
    assert_eq!(opened_ds.read::<i32>().unwrap(), DATASET_VALUES);
    let Object::NamedDatatype(opened_type) = pure.object("mytype").unwrap() else {
        panic!("expected NamedDatatype from File::object");
    };
    assert_eq!(opened_type, expected_type);
    let Object::NamedDatatype(from_root) = pure.root().object("mytype").unwrap() else {
        panic!("expected NamedDatatype from Group::object");
    };
    assert_eq!(from_root, expected_type);

    drop(opened_ds);
    drop(dereferenced);
    pure.close().unwrap();
    dir.close().unwrap();
}

#[derive(libhdf5::H5Type, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[cfg(target_endian = "little")]
struct NestedRecord {
    values: [[i32; 2]; 2],
    tail: i32,
}

#[cfg(target_endian = "little")]
fn nested_record_type() -> Datatype {
    let inner = Datatype::Array(ArrayType::new(Datatype::i32(), vec![2]).unwrap());
    CompoundTypeBuilder::with_size(const { NonZeroU32::new(20).unwrap() })
        .field(
            "values",
            0,
            Datatype::Array(ArrayType::new(inner, vec![2]).unwrap()),
        )
        .field("tail", 16, Datatype::i32())
        .build()
        .unwrap()
        .into()
}

#[cfg(target_endian = "little")]
fn nested_record_bytes() -> Vec<u8> {
    use test_util::datatype;
    use test_util::datatype::Class;

    let mut bytes = datatype::header(Class::COMPOUND, 3, [2, 0, 0], 20);
    bytes.extend_from_slice(b"values\0\0");
    bytes.extend(datatype::header(Class::ARRAY, 3, [0; 3], 16));
    bytes.extend_from_slice(&[1, 2, 0, 0, 0]);
    bytes.extend(datatype::header(Class::ARRAY, 3, [0; 3], 8));
    bytes.extend_from_slice(&[1, 2, 0, 0, 0]);
    let mut integer = datatype::header(Class::FIXED_POINT, 1, [8, 0, 0], 4);
    integer.extend_from_slice(&[0, 0, 32, 0]);
    bytes.extend_from_slice(&integer);
    bytes.extend_from_slice(b"tail\0\x10");
    bytes.extend(integer);
    bytes
}
