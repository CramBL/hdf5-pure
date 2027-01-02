extern crate alloc;

use alloc::format;
use alloc::string::ToString as _;
use alloc::vec;
use core::hash::{Hash as _, Hasher as _};
use std::collections::hash_map::DefaultHasher;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::{
    CharacterSet, ExternalLink, FormatError, IterationOrder, LinkName, LinkTarget, SoftLink,
    UserDefinedLink, UserLinkKind,
};
use rstest::rstest;

#[rstest]
#[case::ascii("dataset")]
#[case::parent_dots("..")]
#[case::utf8("température")]
#[case::space("a b")]
fn link_name_accepts_valid_utf8_components(#[case] raw: &str) {
    let name = LinkName::new(raw).unwrap();
    assert_eq!(name.as_bytes(), raw.as_bytes());
    assert_eq!(name.as_ref(), raw.as_bytes());
    assert_eq!(name.as_str(), Ok(raw));
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::slash("/")]
#[case::contains_slash("a/b")]
#[case::nul("\0")]
#[case::contains_nul("a\0b")]
fn link_name_rejects_invalid_utf8_components(#[case] raw: &str) {
    assert_eq!(
        LinkName::new(raw).unwrap_err(),
        FormatError::InvalidLinkName(raw.into())
    );
}

#[rstest]
#[case::empty(b"")]
#[case::dot(b".")]
#[case::slash(b"/")]
#[case::non_utf8_with_slash(b"\xff/a")]
#[case::non_utf8_with_nul(b"\xff\x00a")]
fn link_name_from_bytes_rejects_invalid_wire_components(#[case] raw: &[u8]) {
    assert_eq!(
        core_private::link_name_from_bytes(raw).unwrap_err(),
        FormatError::InvalidLinkNameBytes(raw.to_vec())
    );
}

#[test]
fn link_name_preserves_non_utf8_bytes_ordering_and_hashing() {
    let ascii = LinkName::new("alpha").unwrap();
    let raw = core_private::link_name_from_bytes(b"a\xffb").unwrap();
    assert_eq!(raw.as_bytes(), b"a\xffb");
    assert_eq!(raw.as_ref(), b"a\xffb");
    let err = raw.as_str().unwrap_err();
    assert_eq!(err.valid_up_to(), 1);
    assert_eq!(err.error_len(), Some(1));
    assert!(ascii < raw);

    let mut left = DefaultHasher::new();
    raw.hash(&mut left);
    let mut right = DefaultHasher::new();
    raw.clone().hash(&mut right);
    assert_eq!(left.finish(), right.finish());
}

#[test]
fn link_name_display_and_debug_escape_and_truncate() {
    let control = LinkName::new("a\nb\tc").unwrap();
    assert_eq!(control.to_string(), "a\\nb\\tc");
    assert_eq!(format!("{control:?}"), "\"a\\nb\\tc\"");

    let non_utf8 = core_private::link_name_from_bytes(b"x\xff\"\\y").unwrap();
    assert_eq!(non_utf8.to_string(), "x\\xff\\\"\\\\y");
    assert_eq!(format!("{non_utf8:?}"), "\"x\\xff\\\"\\\\y\"");

    let long_raw = "n".repeat(100);
    let long = LinkName::new(&long_raw).unwrap();
    let displayed = long.to_string();
    assert_eq!(displayed.chars().count(), 65);
    assert!(displayed.ends_with('…'));
    assert_eq!(format!("{long:?}"), format!("\"{long_raw}\""));
}

#[rstest]
#[case::absolute("/group/data")]
#[case::relative("child")]
#[case::dot(".")]
#[case::root("/")]
#[case::unnormalized("a//b/")]
#[case::parent_syntax("../other")]
#[case::utf8("/données/α")]
fn soft_link_preserves_target_verbatim(#[case] target: &str) {
    let link = SoftLink::new(target).unwrap();
    assert_eq!(link.as_bytes(), target.as_bytes());
    assert_eq!(link.as_str(), Ok(target));
    assert_eq!(link.to_string(), target);
    assert_eq!(format!("{link:?}"), format!("SoftLink({target:?})"));
}

#[rstest]
#[case::empty("")]
#[case::only_nul("\0")]
#[case::embedded_nul("/a\0b")]
fn soft_link_rejects_empty_and_nul_targets(#[case] target: &str) {
    assert_eq!(
        SoftLink::new(target).unwrap_err(),
        FormatError::InvalidLinkTarget
    );
}

#[test]
fn soft_link_enforces_u16_max_length_bound() {
    let at_limit = "a".repeat(usize::from(u16::MAX));
    let link = SoftLink::new(&at_limit).unwrap();
    assert_eq!(link.as_bytes().len(), usize::from(u16::MAX));

    let over_limit = "a".repeat(usize::from(u16::MAX) + 1);
    assert_eq!(
        SoftLink::new(&over_limit).unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(u16::MAX) + 1,
            length_size: 2,
        }
    );
}

#[test]
fn soft_link_from_bytes_preserves_non_utf8_and_formats_escaped() {
    let link = core_private::soft_link_from_bytes(b"/\xff/target").unwrap();
    assert_eq!(link.as_bytes(), b"/\xff/target");
    let err = link.as_str().unwrap_err();
    assert_eq!(err.valid_up_to(), 1);
    assert_eq!(err.error_len(), Some(1));
    assert_eq!(link.to_string(), "/\\xff/target");
    assert_eq!(format!("{link:?}"), "SoftLink(\"/\\xff/target\")");
}

#[test]
fn external_link_accepts_valid_parts_and_enforces_encoded_length_bound() {
    let link = ExternalLink::new("other.h5", "/group/data").unwrap();
    assert_eq!(link.filename_bytes(), b"other.h5");
    assert_eq!(link.filename(), Ok("other.h5"));
    assert_eq!(link.object_path_bytes(), b"/group/data");
    assert_eq!(link.object_path(), Ok("/group/data"));
    assert_eq!(link.to_string(), "other.h5:/group/data");
    assert_eq!(
        format!("{link:?}"),
        "ExternalLink { filename: \"other.h5\", object_path: \"/group/data\" }"
    );

    let max_filename = "f".repeat(usize::from(u16::MAX) - 4);
    let at_limit = ExternalLink::new(&max_filename, "o").unwrap();
    assert_eq!(at_limit.filename_bytes().len(), usize::from(u16::MAX) - 4);
    assert_eq!(at_limit.object_path_bytes(), b"o");

    let over_filename = "f".repeat(usize::from(u16::MAX) - 3);
    assert_eq!(
        ExternalLink::new(&over_filename, "o").unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(u16::MAX) + 1,
            length_size: 2,
        }
    );
}

#[rstest]
#[case::empty_filename("", "/data")]
#[case::empty_object_path("other.h5", "")]
#[case::nul_in_filename("a\0b.h5", "/data")]
#[case::nul_in_object_path("other.h5", "/a\0b")]
fn external_link_rejects_empty_or_nul_parts(#[case] filename: &str, #[case] object_path: &str) {
    assert_eq!(
        ExternalLink::new(filename, object_path).unwrap_err(),
        FormatError::InvalidLinkTarget
    );
}

#[test]
fn external_link_from_bytes_preserves_non_utf8_parts_and_formats_escaped() {
    let link = core_private::external_link_from_bytes(b"\xff.h5", b"/\xfe").unwrap();
    assert_eq!(link.filename_bytes(), b"\xff.h5");
    assert_eq!(link.object_path_bytes(), b"/\xfe");
    let filename_err = link.filename().unwrap_err();
    assert_eq!(filename_err.valid_up_to(), 0);
    assert_eq!(filename_err.error_len(), Some(1));
    let object_path_err = link.object_path().unwrap_err();
    assert_eq!(object_path_err.valid_up_to(), 1);
    assert_eq!(object_path_err.error_len(), Some(1));
    assert_eq!(link.to_string(), "\\xff.h5:/\\xfe");
    assert_eq!(
        format!("{link:?}"),
        "ExternalLink { filename: \"\\xff.h5\", object_path: \"/\\xfe\" }"
    );
}

#[test]
fn user_link_kind_validates_the_full_u8_range() {
    assert_eq!(UserLinkKind::MIN, 65);
    for raw in 0..=u8::MAX {
        if raw < UserLinkKind::MIN {
            assert_eq!(
                UserLinkKind::new(raw).unwrap_err(),
                FormatError::InvalidLinkType(raw)
            );
            assert_eq!(
                UserLinkKind::try_from(raw).unwrap_err(),
                FormatError::InvalidLinkType(raw)
            );
        } else {
            let kind = UserLinkKind::new(raw).unwrap();
            assert_eq!(UserLinkKind::try_from(raw), Ok(kind));
            assert_eq!(kind.get(), raw);
            assert_eq!(u8::from(kind), raw);
            assert_eq!(kind.to_string(), raw.to_string());
        }
    }

    let first = UserLinkKind::new(65).unwrap();
    let last = UserLinkKind::new(255).unwrap();
    assert!(first < last);
    let mut left = DefaultHasher::new();
    first.hash(&mut left);
    let mut right = DefaultHasher::new();
    first.hash(&mut right);
    assert_eq!(left.finish(), right.finish());
}

#[test]
fn user_defined_link_preserves_opaque_bytes_and_enforces_u16_max_bound() {
    let kind = UserLinkKind::new(65).unwrap();
    let empty = UserDefinedLink::new(kind, b"").unwrap();
    assert_eq!(empty.kind(), kind);
    assert_eq!(empty.as_bytes(), b"");

    let binary = UserDefinedLink::new(kind, b"\x00\xff\x00").unwrap();
    assert_eq!(binary.kind(), kind);
    assert_eq!(binary.as_bytes(), b"\x00\xff\x00");
    assert_eq!(
        format!("{binary:?}"),
        "UserDefinedLink { kind: UserLinkKind(65), bytes: [0, 255, 0] }"
    );

    let at_limit = vec![0xab; usize::from(u16::MAX)];
    let max_link = UserDefinedLink::new(UserLinkKind::new(255).unwrap(), &at_limit).unwrap();
    assert_eq!(max_link.kind().get(), 255);
    assert_eq!(max_link.as_bytes().len(), usize::from(u16::MAX));

    let over_limit = vec![0xab; usize::from(u16::MAX) + 1];
    assert_eq!(
        UserDefinedLink::new(kind, &over_limit).unwrap_err(),
        FormatError::LengthTooLarge {
            length: u64::from(u16::MAX) + 1,
            length_size: 2,
        }
    );
}

#[test]
fn link_accessors_and_into_methods_return_stored_fields() {
    let name = LinkName::new("alias").unwrap();
    let target = LinkTarget::Soft(SoftLink::new("/target").unwrap());
    let link =
        core_private::link_from_parts(name.clone(), target.clone(), Some(7), CharacterSet::Utf8);

    assert_eq!(link.name(), &name);
    assert_eq!(link.target(), &target);
    assert_eq!(link.creation_order(), Some(7));
    assert_eq!(link.charset(), CharacterSet::Utf8);
    assert_eq!(link.clone().into_name(), name);
    assert_eq!(link.into_target(), target);
}

#[test]
fn iteration_order_defaults_to_native_and_hashes_consistently() {
    assert_eq!(IterationOrder::default(), IterationOrder::Native);
    for order in [
        IterationOrder::CreationOrder,
        IterationOrder::Name,
        IterationOrder::Native,
    ] {
        let copied = order;
        assert_eq!(order, copied);
        let mut left = DefaultHasher::new();
        order.hash(&mut left);
        let mut right = DefaultHasher::new();
        copied.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }
}
