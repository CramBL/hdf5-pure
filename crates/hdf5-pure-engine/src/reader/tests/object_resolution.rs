use ::test_util;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use rstest::rstest;

use super::super::*;
use crate::FileBuilder;
use crate::source::PhysicalBytes;

// -----------------------------------------------------------------------
// Opening an object as the wrong kind (issue #352)
// -----------------------------------------------------------------------

/// Builds a root dataset and a group with a dataset child.
fn nested_dataset_bytes() -> Vec<u8> {
    let mut b = FileBuilder::new();
    b.create_dataset("plain").with_data::<i32>(&[1]);
    let g = b.create_group("g");
    g.create_dataset("inner").with_data::<i32>(&[2]);
    b.finish().unwrap()
}

#[test]
fn opening_a_dataset_as_a_group_is_refused() {
    let file = File::from_bytes(nested_dataset_bytes()).unwrap();
    let nested = file.group("g").unwrap();

    for (label, named, got) in [
        ("File::group", "plain", file.group("plain")),
        ("Group::group", "plain", file.root().group("plain")),
        ("File::group nested", "g/inner", file.group("g/inner")),
        (
            "Group::group from a subgroup",
            "g/inner",
            nested.group("inner"),
        ),
    ] {
        assert!(
            matches!(&got, Err(Error::NotAGroup(p)) if p == named),
            "{label} answered {:?}",
            got.map(|_| "a group")
        );
    }

    // Error paths use normalized object names.
    assert!(matches!(file.group("/plain/"), Err(Error::NotAGroup(ref p)) if p == "plain"));

    // A name that resolves to nothing stays distinct from one that resolves
    // to the wrong kind: the second reports what is there.
    assert!(matches!(
        file.group("absent"),
        Err(Error::Format(FormatError::PathNotFound(ref path))) if path == "absent"
    ));
    assert!(matches!(
        file.root().group("absent"),
        Err(Error::Format(FormatError::PathNotFound(ref path))) if path == "absent"
    ));

    // And a real group still opens, by either form.
    assert_eq!(file.group("g").unwrap().datasets().unwrap(), ["inner"]);
    assert_eq!(
        file.root().group("g").unwrap().datasets().unwrap(),
        ["inner"]
    );
}

// The independent image uses legacy symbol-table groups.
#[test]
fn a_symbol_table_group_still_opens_by_name() {
    let file = File::from_bytes(test_util::legacy::two_groups()).unwrap();

    // `group1` contains `values`, while its sibling contains `temps`.
    for lookup in [file.group("group1"), file.root().group("group1")] {
        assert_eq!(lookup.unwrap().datasets().unwrap(), ["values"]);
    }
}

#[test]
fn opening_a_named_datatype_as_a_group_is_refused() {
    let mut b = FileBuilder::new();
    b.commit_datatype("mytype", Datatype::i32());
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    assert_eq!(file.root().named_datatypes().unwrap(), vec!["mytype"]);
    assert!(matches!(file.group("mytype"), Err(Error::NotAGroup(ref path)) if path == "mytype"));
    assert!(matches!(
        file.root().group("mytype"),
        Err(Error::NotAGroup(ref path)) if path == "mytype"
    ));
}

// -----------------------------------------------------------------------
// Opening something else as a named datatype (issue #364)
// -----------------------------------------------------------------------

/// Builds a synthetic header with message types from `types` and empty message bodies.
fn header_of(types: &[MessageType]) -> ObjectHeader {
    ObjectHeader {
        version: ObjectHeaderVersion::Two,
        prefix: Some(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS),
        messages: types
            .iter()
            .map(|&msg_type| HeaderMessage {
                msg_type,
                size: 0,
                flags: MessageFlags::NONE,
                creation_order: None,
                data: Vec::new(),
            })
            .collect(),
        reference_count: None,
        flags: 0,
        access_time: None,
        modification_time: None,
        change_time: None,
        birth_time: None,
    }
}

// Mixed and empty headers exercise the object-kind predicate directly.
#[test]
fn a_committed_datatype_is_a_datatype_that_is_neither_dataset_nor_group() {
    for (label, types, expected) in [
        ("a committed datatype", &[MessageType::DATATYPE][..], true),
        (
            "a dataset, whose element type is a datatype message too",
            &[MessageType::DATATYPE, MessageType::DATA_LAYOUT],
            false,
        ),
        (
            "a group with a link table",
            &[MessageType::LINK_INFO],
            false,
        ),
        (
            "a group with a symbol table",
            &[MessageType::SYMBOL_TABLE],
            false,
        ),
        (
            "a group carrying a datatype",
            &[MessageType::LINK_INFO, MessageType::DATATYPE],
            false,
        ),
        (
            "a header with no datatype at all",
            &[MessageType::DATASPACE],
            false,
        ),
    ] {
        assert_eq!(header_of(types).is_named_datatype(), expected, "{label}");
    }
}

#[test]
fn a_child_that_is_not_a_committed_datatype_is_refused_by_name() {
    let mut b = FileBuilder::new();
    b.commit_datatype("mytype", Datatype::i32());
    b.create_dataset("typed")
        .with_data::<i32>(&[1, 2, 3])
        .with_committed_datatype("mytype");
    b.create_dataset("plain").with_data::<f64>(&[1.0]);
    b.create_group("g");
    let file = File::from_bytes(b.finish().unwrap()).unwrap();
    let root = file.root();

    assert_eq!(root.named_datatypes().unwrap(), ["mytype"]);

    // Both entry points reject plain datasets, datasets using the committed type, and groups.
    for name in ["typed", "plain", "g"] {
        let got = root.named_datatype(name);
        assert!(
            matches!(&got, Err(Error::NotANamedDatatype(p)) if p == name),
            "named_datatype({name:?}) answered {got:?}"
        );
        let got = root.named_datatype_references(name);
        assert!(
            matches!(&got, Err(Error::NotANamedDatatype(p)) if p == name),
            "named_datatype_references({name:?}) answered {got:?}"
        );
    }

    // A name that reaches nothing stays distinct from one that reaches the
    // wrong kind, as it is for `group` and `dataset`.
    assert!(matches!(
        root.named_datatype("absent"),
        Err(Error::Format(FormatError::PathNotFound(ref path))) if path == "absent"
    ));
    assert!(matches!(
        root.named_datatype_references("absent"),
        Err(Error::Format(FormatError::PathNotFound(ref path))) if path == "absent"
    ));

    // A committed type remains readable through both entry points.
    assert_eq!(root.named_datatype("mytype").unwrap(), Datatype::i32());
    assert_eq!(root.named_datatype_references("mytype").unwrap(), 2);
}

// -----------------------------------------------------------------------
// Resolving a path *through* something that is not a group (issue #365)
// -----------------------------------------------------------------------

// Errors report the complete prefix through the first non-group component.
#[rstest]
#[case::plain_group("plain/sub", "plain", PathLookup::Group)]
#[case::plain_dataset("plain/sub", "plain", PathLookup::Dataset)]
#[case::nested_group("g/inner/deeper", "g/inner", PathLookup::Group)]
#[case::nested_dataset("g/inner/deeper", "g/inner", PathLookup::Dataset)]
fn a_path_through_a_non_group_reports_the_object_that_stopped_it(
    #[case] asked: &str,
    #[case] stopper: &str,
    #[case] lookup: PathLookup,
) {
    let file = File::from_bytes(nested_dataset_bytes()).unwrap();
    let result = match lookup {
        PathLookup::Dataset => file.dataset(asked).map(|_| ()),
        PathLookup::Group => file.group(asked).map(|_| ()),
    };
    assert!(
        matches!(&result, Err(Error::NotAGroup(path)) if path == stopper),
        "{asked:?}: {result:?}"
    );

    assert!(matches!(
        file.group("absent/sub"),
        Err(Error::Format(FormatError::PathNotFound(ref p))) if p == "absent"
    ));

    // Empty components are dropped before the walk, so the object is named
    // the same way however the path was spelled.
    assert!(matches!(
        file.group("/plain//sub/"),
        Err(Error::NotAGroup(ref p)) if p == "plain"
    ));

    // The name reaches a caller that only prints the error, too.
    let printed = file
        .group("g/inner/deeper")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert_eq!(printed, "not a group: \"g/inner\"");

    assert_eq!(file.dataset("g/inner").unwrap().read::<i32>().unwrap(), [2]);

    // A committed datatype is neither a dataset nor a group, so it separates
    // "is not a group" from "is a dataset" for an intermediate component the
    // way it does for a final one.
    let mut b = FileBuilder::new();
    b.commit_datatype("mytype", Datatype::i32());
    let typed = File::from_bytes(b.finish().unwrap()).unwrap();
    assert!(matches!(
        typed.group("mytype/sub"),
        Err(Error::NotAGroup(ref p)) if p == "mytype"
    ));
}

enum PathLookup {
    Dataset,
    Group,
}

#[test]
fn the_streaming_walk_names_the_object_that_stopped_it_too() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested.h5");
    std::fs::write(&path, nested_dataset_bytes()).unwrap();

    let file = File::open(&path).unwrap();
    for (asked, stopper) in [("plain/sub", "plain"), ("g/inner/deeper", "g/inner")] {
        let got = file.group(asked).map(|_| ());
        assert!(
            matches!(&got, Err(Error::NotAGroup(p)) if p == stopper),
            "group({asked:?}) answered {got:?}"
        );
    }
    assert!(matches!(
        file.group("absent/sub"),
        Err(Error::Format(FormatError::PathNotFound(ref p))) if p == "absent"
    ));
    assert_eq!(file.dataset("g/inner").unwrap().read::<i32>().unwrap(), [2]);
    // Before the directory goes: an open file blocks its removal on Windows.
    drop(file);
}

#[test]
fn a_root_that_is_not_a_group_reports_an_empty_path() {
    let mut bytes = nested_dataset_bytes();
    let LocatedSuperblock {
        address,
        superblock: mut sb,
        ..
    } = superblock::read(bytes.as_slice()).unwrap();
    let sig = usize::try_from(address.get()).unwrap();
    assert_eq!(sb.base_address(), BaseAddress::ZERO);
    let addresses = AddressMap::from_effective_base(sb.base_address());
    let root = addresses
        .to_stored(PhysicalAddress::new(
            group_v2::resolve_read_path_any_from_bytes(
                PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
                AccessMode::ReadOnly,
                &sb,
                FormatWidths {
                    offsets: sb.offset_size(),
                    lengths: sb.length_size(),
                },
                &ObjectPath::parse("plain").unwrap(),
            )
            .unwrap(),
        ))
        .unwrap();
    sb.set_root_group_address(root);
    let rewritten = hdf5_pure_format::__private::write::Superblock::new(&sb)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[sig..sig + rewritten.len()].copy_from_slice(&rewritten);

    let file = File::from_bytes(bytes).unwrap();
    let got = file.root().dataset("anything").map(|_| ());
    assert!(
        matches!(&got, Err(Error::NotAGroup(p)) if p.is_empty()),
        "a root that is not a group must refuse, got {got:?}"
    );
    let properties = file.create_properties();
    assert!(
        matches!(&properties, Err(Error::NotAGroup(p)) if p.is_empty()),
        "expected NotAGroup with empty path from create_properties, got {properties:?}"
    );
}

// Adding the nonzero base to the rewritten child address overflows `u64`.
#[test]
fn group_child_address_base_overflow_is_rejected() {
    const UB: u64 = 512;
    const TARGET: u64 = u64::MAX - 1;
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(UB).unwrap());
    let child = b.create_group("child");
    child.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
    let mut bytes = b.finish().unwrap();

    // Baseline: the file reads and the subgroup is listed.
    let file = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(file.root().groups().unwrap(), vec!["child".to_owned()]);

    // Rewrite the child's stored object-header address to HADDR_UNDEF. It is
    // stored base-relative (absolute minus the userblock base) and, for this
    // single-child file, appears exactly once in the bytes. The link lives in
    // the root object header's chunk-0.
    let stored = file
        .root()
        .group("child")
        .unwrap()
        .header_address()
        .unwrap()
        - UB;
    let needle = stored.to_le_bytes();
    let matches: Vec<usize> = bytes
        .windows(8)
        .enumerate()
        .filter(|(_, w)| *w == needle)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "stored child address {stored:#x} was not uniquely locatable: {matches:?}"
    );
    bytes[matches[0]..matches[0] + 8].copy_from_slice(&TARGET.to_le_bytes());

    // Refresh the checksum so address conversion checks the edited link field.
    {
        let root_addr = file.root().header_address().unwrap() as usize;
        assert_eq!(&bytes[root_addr..root_addr + 4], b"OHDR");
        let flags = bytes[root_addr + 5];
        let mut pos = root_addr + 6;
        if flags & 0x20 != 0 {
            pos += 16;
        }
        if flags & 0x10 != 0 {
            pos += 4;
        }
        let width = 1usize << (flags & 0x03);
        let chunk0 = (0..width).fold(0usize, |acc, i| {
            acc | ((bytes[pos + i] as usize) << (8 * i))
        });
        pos += width;
        let chunk0_end = pos + chunk0;
        assert!(
            matches[0] < chunk0_end,
            "patched link address is outside the root header's chunk-0"
        );
        let cs = hdf5_pure_format::__private::jenkins_lookup3(&bytes[root_addr..chunk0_end]);
        bytes[chunk0_end..chunk0_end + 4].copy_from_slice(&cs.to_le_bytes());
    }

    let file = File::from_bytes(bytes).unwrap();
    match file.root().groups() {
        Err(Error::Format(FormatError::OffsetOverflow { offset, length })) => {
            assert_eq!(offset, TARGET);
            assert_eq!(length, UB);
        }
        other => panic!("expected group-child address overflow, got {other:?}"),
    }
}
