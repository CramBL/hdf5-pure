//! Guards the `#[non_exhaustive]` seals on the public API against silent removal.
//!
//! Adding a variant or field to a public type is a breaking change unless the
//! type is sealed, so a seal deleted by accident is a break that surfaces only
//! at release time. Nothing else in the suite notices: an exhaustive match and a
//! struct literal both keep compiling when a seal *appears*, so ordinary tests
//! are blind in the direction that matters.
//!
//! Two mechanisms, because Rust only offers a positive test for one of them.
//!
//! **Enums** are checked semantically, by `#![deny(unreachable_patterns)]` plus a
//! match that names every variant *and* a `_` arm. That arm is reachable only
//! while the enum is sealed; delete the seal and the `_` becomes unreachable and
//! this file fails to compile. Adding a variant later needs no change here — the
//! `_` simply keeps covering it — so the guard costs nothing to carry.
//!
//! **Sealed enum *variants*** have no equivalent positive signal (a pattern needs
//! `..` while the seal is present, and a redundant `..` is not linted), so their
//! seals are asserted against the source text instead. Crude, but it fails loudly
//! on deletion, which is the whole job.
//!
//! `compile_fail` doctests were the obvious alternative and are a trap: rustdoc
//! ignores the `E0004`-style error-code pin, so such a test passes when the
//! snippet fails for *any* reason — including a rename that stops it exercising
//! the seal at all. It would rot into a vacuous pass with no signal.
//!
//! `Error`, `FormatError`, and the introspection types from #149/#150 are sealed
//! but not listed here: their variant sets are large and were sealed before this
//! convention was written down. Extend the enum guard if they ever need it.

#![deny(unreachable_patterns)]

#[expect(
    deprecated,
    reason = "guards the non_exhaustive seal on deprecated DType for compatibility"
)]
use hdf5_pure::DType;
use hdf5_pure::{
    AttrValue, Datatype, FreeSpaceManagerRole, LibVer, Object, ReferenceKind, SyncPolicy, TimeType,
};

/// Every sealed enum, matched over its full variant set plus a `_` arm. This
/// compiles only while each one is `#[non_exhaustive]`.
#[test]
fn sealed_enums_still_require_a_wildcard_arm() {
    fn libver(v: LibVer) {
        match v {
            LibVer::Earliest
            | LibVer::V18
            | LibVer::V110
            | LibVer::V112
            | LibVer::V114
            | LibVer::V200 => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn datatype(d: &Datatype) {
        match d {
            Datatype::FixedPoint(..)
            | Datatype::FloatingPoint(..)
            | Datatype::Time(..)
            | Datatype::String(..)
            | Datatype::BitField(..)
            | Datatype::Opaque(..)
            | Datatype::Compound(..)
            | Datatype::Reference(..)
            | Datatype::Enumeration(_)
            | Datatype::VariableLength(_)
            | Datatype::Array(..)
            | Datatype::Complex(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn sync_policy(p: SyncPolicy) {
        match p {
            SyncPolicy::Always | SyncPolicy::OnClose => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn reference_kind(r: &ReferenceKind) {
        match r {
            ReferenceKind::Object | ReferenceKind::DatasetRegion => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn attr_value(a: &AttrValue) {
        match a {
            AttrValue::F32(_)
            | AttrValue::F32Array(_)
            | AttrValue::F64(_)
            | AttrValue::F64Array(_)
            | AttrValue::I8(_)
            | AttrValue::I8Array(_)
            | AttrValue::I16(_)
            | AttrValue::I16Array(_)
            | AttrValue::I32(_)
            | AttrValue::I32Array(_)
            | AttrValue::I64(_)
            | AttrValue::I64Array(_)
            | AttrValue::U8(_)
            | AttrValue::U8Array(_)
            | AttrValue::U16(_)
            | AttrValue::U16Array(_)
            | AttrValue::U32(_)
            | AttrValue::U32Array(_)
            | AttrValue::U64(_)
            | AttrValue::U64Array(_)
            | AttrValue::String(_)
            | AttrValue::StringSized { .. }
            | AttrValue::StringArray(_)
            | AttrValue::StringArraySized { .. }
            | AttrValue::AsciiString(_)
            | AttrValue::AsciiStringSized { .. }
            | AttrValue::AsciiStringArray(_)
            | AttrValue::AsciiStringArraySized { .. }
            | AttrValue::VarLenAsciiCharArray(_)
            | AttrValue::VarLenString(_)
            | AttrValue::VarLenStringArray(_)
            | AttrValue::VarLenAsciiString(_)
            | AttrValue::VarLenAsciiStringArray(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    #[expect(
        deprecated,
        reason = "guards the non_exhaustive seal on deprecated DType for compatibility"
    )]
    fn dtype(d: &DType) {
        match d {
            DType::F32
            | DType::F64
            | DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::U8
            | DType::U16
            | DType::U32
            | DType::U64
            | DType::String
            | DType::Compound(_)
            | DType::Enum(_)
            | DType::Array(_, _)
            | DType::VariableLengthString
            | DType::ObjectReference
            | DType::Other(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn object(o: &Object) {
        match o {
            Object::Group(_) | Object::Dataset(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn free_space_manager_role(role: FreeSpaceManagerRole) {
        match role {
            FreeSpaceManagerRole::FsmAggr
            | FreeSpaceManagerRole::PageLargeGeneric
            | FreeSpaceManagerRole::PageSmallMetadata
            | FreeSpaceManagerRole::PageSmallRawData
            | FreeSpaceManagerRole::Unknown => {}
            _ => panic!("unlisted variant"),
        }
    }

    // Referenced so a rename cannot leave the guards above silently unused.
    libver(LibVer::LATEST);
    sync_policy(SyncPolicy::Always);
    reference_kind(&ReferenceKind::Object);
    attr_value(&AttrValue::I32(1));
    #[expect(
        deprecated,
        reason = "references deprecated DType so its seal guard cannot become unused"
    )]
    dtype(&DType::F64);
    datatype(&Datatype::Time(
        TimeType::new(8, hdf5_pure::DatatypeByteOrder::LittleEndian, 64).unwrap(),
    ));
    let _: fn(&Object) = object;
    free_space_manager_role(FreeSpaceManagerRole::FsmAggr);
}

#[cfg(feature = "provenance")]
#[test]
fn sealed_verify_result_still_requires_a_wildcard_arm() {
    use hdf5_pure::VerifyResult;
    fn verify(v: &VerifyResult) {
        match v {
            VerifyResult::Ok | VerifyResult::Mismatch { .. } | VerifyResult::NoHash => {}
            _ => panic!("unlisted variant"),
        }
    }
    verify(&VerifyResult::Ok);
}

/// Whether the declaration `decl` in `file` carries `#[non_exhaustive]` among
/// the attributes and doc comments directly above it.
///
/// Panics if `decl` is not in the file at all: a guard that quietly finds
/// nothing is a guard that stopped checking.
fn sealed_in_source(file: &str, decl: &str) -> bool {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(root.join(file))
        .unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
    let (before, _) = src
        .split_once(decl)
        .unwrap_or_else(|| panic!("{file} no longer declares `{decl}` — update this guard"));
    before
        .lines()
        .rev()
        .take_while(|l| {
            let t = l.trim();
            t.starts_with('#') || t.starts_with("///") || t.starts_with("//")
        })
        .any(|l| l.trim() == "#[non_exhaustive]")
}

#[test]
fn file_space_info_fields_stay_private() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(root.join("crates/hdf5-pure-core/src/file_space_info.rs"))
        .expect("cannot read crates/hdf5-pure-core/src/file_space_info.rs");
    let struct_block = extract_top_level_block(&src, "pub struct FileSpaceInfo {")
        .expect("pub struct FileSpaceInfo block missing");
    assert!(
        !struct_block.iter().any(|line| line.contains("pub ")),
        "FileSpaceInfo fields must remain private"
    );
}

/// The sealed *variants*: their seal is what stops an [`AttrValue`] being written
/// by hand past the checked constructor that is supposed to be the only way to
/// build one (issue #359). Lose it and a caller can declare a width too small for
/// the value beside it, which the infallible write path has no way to reject.
///
/// Asserted against the source text because a pattern needs `..` while the seal
/// is present, and keeps compiling with a redundant `..` once it is gone, so
/// nothing here can test it positively.
#[test]
fn sealed_variants_keep_their_attribute() {
    // Named so a rename breaks the build here rather than silently skipping the
    // assertion below.
    fn _live(v: &AttrValue) -> Option<u32> {
        let (AttrValue::AsciiStringSized { width, .. }
        | AttrValue::AsciiStringArraySized { width, .. }
        | AttrValue::StringSized { width, .. }
        | AttrValue::StringArraySized { width, .. }) = v
        else {
            return None;
        };
        Some(width.get())
    }

    let file = "crates/hdf5-pure-core/src/attr_value/value.rs";
    for decl in [
        "    StringSized {",
        "    StringArraySized {",
        "    AsciiStringSized {",
        "    AsciiStringArraySized {",
    ] {
        assert!(
            sealed_in_source(file, decl),
            "`{decl}` in {file} lost its #[non_exhaustive]: a caller can now build \
             one past `AttrValue::ascii_string_sized` and its siblings, which is where a value \
             too long for its declared width is rejected. Restore the attribute."
        );
    }
}

#[test]
fn sealed_address_trait_keeps_private_supertrait() {
    fn _live<A: hdf5_pure::Address>(address: A) -> Option<u64> {
        address.distance_from(address)
    }
    assert_eq!(_live(hdf5_pure::PhysicalAddress::new(0)), Some(0));

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(root.join("crates/hdf5-pure-core/src/address.rs"))
        .expect("cannot read crates/hdf5-pure-core/src/address.rs");
    assert!(
        extract_top_level_block(&src, "pub trait Address: sealed::AddressRepresentation {")
            .is_some(),
        "Address must stay bounded by its private sealed::AddressRepresentation supertrait"
    );
    assert!(
        extract_top_level_block(&src, "mod sealed {").is_some(),
        "Address's sealing module must remain private"
    );
}

#[test]
fn superblock_fields_and_internal_status_items_stay_private() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let core_lib = std::fs::read_to_string(root.join("crates/hdf5-pure-core/src/lib.rs"))
        .expect("cannot read crates/hdf5-pure-core/src/lib.rs");
    let facade_lib =
        std::fs::read_to_string(root.join("src/lib.rs")).expect("cannot read src/lib.rs");
    assert!(
        !core_lib.contains("pub use superblock::SuperblockStatus;"),
        "SuperblockStatus must not be re-exported from hdf5-pure-core root"
    );
    assert!(
        !facade_lib.contains("pub use hdf5_pure_core::SuperblockStatus;"),
        "SuperblockStatus must not be re-exported from hdf5-pure root"
    );

    let superblock_src =
        std::fs::read_to_string(root.join("crates/hdf5-pure-core/src/superblock.rs"))
            .expect("cannot read crates/hdf5-pure-core/src/superblock.rs");
    let struct_superblock = extract_top_level_block(&superblock_src, "pub struct Superblock {")
        .expect("pub struct Superblock block missing");
    assert!(
        !struct_superblock.iter().any(|line| line.contains("pub ")),
        "Superblock fields must remain private"
    );
    let impl_superblock = extract_top_level_block(&superblock_src, "impl Superblock {")
        .expect("impl Superblock block missing");
    for forbidden in ["fn set_version", "fn set_consistency_flags", "fn status("] {
        assert!(
            !impl_superblock.iter().any(|line| line.contains(forbidden)),
            "impl Superblock must not publicly expose `{forbidden}`"
        );
    }

    let impl_flags = extract_top_level_block(&superblock_src, "impl SuperblockStatusFlags {")
        .expect("impl SuperblockStatusFlags block missing");
    for forbidden in ["fn write_marked", "fn swmr_write_marked"] {
        assert!(
            !impl_flags.iter().any(|line| line.contains(forbidden)),
            "impl SuperblockStatusFlags must not publicly expose `{forbidden}`"
        );
    }
}

#[test]
fn extract_top_level_block_matches_lf_and_crlf_identically() {
    let lf = "mod first {\n    fn inner() {\n    }\n}\n\npub mod exposed {\n    const Y: u8 = 2;\n}\n\npub struct Target {\n    field: u32,\n}\n\nmod tail {\n    const X: u8 = 1;\n}";
    let crlf = lf.replace('\n', "\r\n");

    for (header, expected) in [
        ("mod first {", Some(vec!["    fn inner() {", "    }"])),
        ("pub struct Target {", Some(vec!["    field: u32,"])),
        ("mod tail {", Some(vec!["    const X: u8 = 1;"])),
        ("mod exposed {", None),
        ("fn inner() {", None),
        ("pub struct Missing {", None),
    ] {
        assert_eq!(extract_top_level_block(lf, header), expected);
        assert_eq!(extract_top_level_block(&crlf, header), expected);
    }

    let unclosed_lf = "pub struct Unclosed {\n    field: u32,\n";
    let unclosed_crlf = unclosed_lf.replace('\n', "\r\n");
    assert_eq!(
        extract_top_level_block(unclosed_lf, "pub struct Unclosed {"),
        None
    );
    assert_eq!(
        extract_top_level_block(&unclosed_crlf, "pub struct Unclosed {"),
        None
    );
}

fn extract_top_level_block<'a>(source: &'a str, header: &str) -> Option<Vec<&'a str>> {
    let mut lines = source.lines();
    lines.find(|&line| line == header)?;
    let mut body = Vec::new();
    for line in lines {
        if line == "}" {
            return Some(body);
        }
        body.push(line);
    }
    None
}
