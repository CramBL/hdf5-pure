#![cfg(feature = "libhdf5")]

use std::fs;
use std::path::Path;

use hdf5_pure::{AttrValue, File, SuperblockVersion};
use hdf5_pure_format::__private::{AccessMode, FormatWidths};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::{
    AddressMap, ImageFormat, ObjectPath, PhysicalView, superblock,
};
use libhdf5::plist::dataset_create::Layout as NativeLayout;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::__private::c_object;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

fn resolve_header_address(path: &Path, object_path: &str) -> u64 {
    let bytes = fs::read(path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let parsed = ObjectPath::parse(object_path).unwrap();
    let widths = FormatWidths::from_sizes(
        located.superblock.offset_size().get(),
        located.superblock.length_size().get(),
    )
    .unwrap();
    let format = ImageFormat::new(
        widths,
        AddressMap::from_effective_base(located.superblock.base_address()),
    );
    group_v2::resolve_path_any(
        PhysicalView::with_format(bytes.as_slice(), format),
        AccessMode::ReadOnly,
        &located.superblock,
        &parsed,
    )
    .unwrap()
}

#[test]
fn libhdf5_earliest_v1_attributes_and_contiguous_compact_overwrites_keep_addresses_fixed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_v1_edits.h5");

    {
        let native = file::libhdf5_create_earliest(&path);
        let sub = native.create_group("sub").unwrap();
        let f64_le = ByteOrder::LittleEndian.f64_datatype();
        let i32_le = ByteOrder::LittleEndian.i32_datatype();

        let contig = native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .shape([4])
            .create("contig")
            .unwrap();
        contig.write_raw(&[1.5_f64, 2.5, 3.5, 4.5]).unwrap();
        contig
            .new_attr::<i32>()
            .shape(())
            .create("remove_me")
            .unwrap()
            .write_scalar(&7_i32)
            .unwrap();
        drop(contig);

        let compact = native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([3])
            .layout(NativeLayout::Compact)
            .create("compact")
            .unwrap();
        compact.write_raw(&[10_i32, 20, 30]).unwrap();
        drop(compact);

        let nested = sub
            .new_dataset_builder()
            .empty_as(&f64_le)
            .shape([3])
            .create("nested_contig")
            .unwrap();
        drop(nested);
        drop(sub);
        native.close().unwrap();
    }

    let root_before = {
        let pure = File::open(&path).unwrap();
        assert_eq!(pure.superblock().version(), SuperblockVersion::Zero);
        let root_addr = pure.superblock().root_group_address();
        pure.close().unwrap();
        root_addr
    };
    let sub_before = resolve_header_address(&path, "sub");
    let contig_before = resolve_header_address(&path, "contig");
    let compact_before = resolve_header_address(&path, "compact");
    let nested_before = resolve_header_address(&path, "sub/nested_contig");

    {
        let session = session::open_rw(&path).unwrap();
        session
            .root()
            .set_attr("root_note", AttrValue::String("edited_root".into()))
            .unwrap();
        session
            .group("sub")
            .unwrap()
            .set_attr("group_note", AttrValue::I32(123))
            .unwrap();

        let mut contig = session.dataset("contig").unwrap();
        contig.remove_attr("remove_me").unwrap();
        for index in 0..10_i32 {
            contig
                .set_attr(
                    &format!("attr_{index:02}"),
                    AttrValue::String(format!("value_{index:02}_inline_v1")),
                )
                .unwrap();
        }
        contig
            .write_staged(|b| {
                b.with_data::<f64>(&[11.25, 22.5, 33.75, 44.0]);
            })
            .unwrap();
        drop(contig);

        session
            .dataset("compact")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[100, 200, 300]);
            })
            .unwrap();
        session
            .dataset("sub/nested_contig")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0]);
            })
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "sub"), sub_before);
    assert_eq!(resolve_header_address(&path, "contig"), contig_before);
    assert_eq!(resolve_header_address(&path, "compact"), compact_before);
    assert_eq!(
        resolve_header_address(&path, "sub/nested_contig"),
        nested_before
    );
    {
        let pure = File::open(&path).unwrap();
        assert_eq!(pure.superblock().version(), SuperblockVersion::Zero);
        assert_eq!(pure.superblock().root_group_address(), root_before);
        assert_eq!(
            pure.root().attrs().unwrap().get("root_note"),
            Some(&AttrValue::String("edited_root".into()))
        );
        assert_eq!(
            pure.group("sub")
                .unwrap()
                .attrs()
                .unwrap()
                .get("group_note"),
            Some(&AttrValue::I32(123))
        );
        let contig = pure.dataset("contig").unwrap();
        assert_eq!(contig.read::<f64>().unwrap(), [11.25, 22.5, 33.75, 44.0]);
        let contig_attrs = contig.attrs().unwrap();
        assert!(!contig_attrs.contains_key("remove_me"));
        for index in 0..10_i32 {
            assert_eq!(
                contig_attrs.get(&format!("attr_{index:02}")),
                Some(&AttrValue::String(format!("value_{index:02}_inline_v1")))
            );
        }
        drop(contig);
        assert_eq!(
            pure.dataset("compact").unwrap().read::<i32>().unwrap(),
            [100, 200, 300]
        );
        assert_eq!(
            pure.dataset("sub/nested_contig")
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [1.0, 2.0, 3.0]
        );
        pure.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        let contig = native.dataset("contig").unwrap();
        assert_eq!(
            contig.read_raw::<f64>().unwrap(),
            [11.25, 22.5, 33.75, 44.0]
        );
        absence::assert_libhdf5_absent(&contig.attr("remove_me").unwrap_err(), "remove_me");
        for index in 0..10_i32 {
            assert_eq!(
                contig
                    .attr(&format!("attr_{index:02}"))
                    .unwrap()
                    .read_scalar::<libhdf5::types::FixedUnicode<32>>()
                    .unwrap()
                    .as_str(),
                format!("value_{index:02}_inline_v1")
            );
        }
        contig.write_raw(&[55.0_f64, 66.0, 77.0, 88.0]).unwrap();
        contig
            .new_attr::<i32>()
            .shape(())
            .create("from_libhdf5")
            .unwrap()
            .write_scalar(&999_i32)
            .unwrap();
        drop(contig);

        let compact = native.dataset("compact").unwrap();
        assert_eq!(compact.read_raw::<i32>().unwrap(), [100, 200, 300]);
        drop(compact);

        let sub = native.group("sub").unwrap();
        assert_eq!(
            sub.attr("group_note")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            123
        );
        sub.new_attr::<i32>()
            .shape(())
            .create("sub_libhdf5")
            .unwrap()
            .write_scalar(&456_i32)
            .unwrap();
        let nested = sub.dataset("nested_contig").unwrap();
        assert_eq!(nested.read_raw::<f64>().unwrap(), [1.0, 2.0, 3.0]);
        drop(nested);
        drop(sub);
        native.close().unwrap();
    }

    let verified = File::open(&path).unwrap();
    assert_eq!(
        verified.dataset("contig").unwrap().read::<f64>().unwrap(),
        [55.0, 66.0, 77.0, 88.0]
    );
    assert_eq!(
        verified
            .dataset("contig")
            .unwrap()
            .attrs()
            .unwrap()
            .get("from_libhdf5"),
        Some(&AttrValue::I32(999))
    );
    assert_eq!(
        verified
            .group("sub")
            .unwrap()
            .attrs()
            .unwrap()
            .get("sub_libhdf5"),
        Some(&AttrValue::I32(456))
    );
    verified.close().unwrap();
}

#[cfg(feature = "__libhdf5-1.10")]
#[test]
fn libhdf5_earliest_v1_chunked_deflate_overwrite_and_staged_immediate_buffered_appends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earliest_v1_chunked_and_append.h5");

    let (chunked_before, ext_before) = {
        let native = file::libhdf5_create_earliest(&path);
        let sub = native.create_group("sub").unwrap();
        let f64_le = ByteOrder::LittleEndian.f64_datatype();
        let i32_le = ByteOrder::LittleEndian.i32_datatype();

        let chunked = native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .shape([8])
            .chunk([4])
            .deflate(4)
            .create("chunked")
            .unwrap();
        chunked
            .write_raw(&[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap();
        drop(chunked);

        let ext = sub
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape((4..,))
            .chunk([4])
            .create("ext")
            .unwrap();
        ext.write_raw(&[1_i32, 2, 3, 4]).unwrap();
        drop(ext);
        drop(sub);

        let chunked_addr = c_object::header_address(&native, "chunked");
        let ext_addr = c_object::header_address(&native, "sub/ext");
        native.close().unwrap();
        (chunked_addr, ext_addr)
    };

    {
        let session = session::open_rw(&path).unwrap();
        session
            .dataset("chunked")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
            })
            .unwrap();
        session
            .dataset("sub/ext")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[5, 6]);
            })
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(resolve_header_address(&path, "chunked"), chunked_before);
    assert_eq!(resolve_header_address(&path, "sub/ext"), ext_before);

    {
        let session = session::open_rw(&path).unwrap();
        session
            .dataset("chunked")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[100.5, 200.25, 300.125, 400.75, 500.5, 600.25, 700.5, 800.75]);
            })
            .unwrap();
        session.commit().unwrap();

        session
            .dataset("sub/ext")
            .unwrap()
            .append(&[7_i32, 8])
            .unwrap();

        let mut ext = session.dataset("sub/ext").unwrap();
        for index in 0..8_i32 {
            ext.set_attr(
                &format!("split_attr_{index}"),
                AttrValue::String(format!("payload_{index}_forces_v1_header_split")),
            )
            .unwrap();
        }
        drop(ext);
        session.commit().unwrap();

        session
            .dataset("sub/ext")
            .unwrap()
            .append(&[9_i32, 10])
            .unwrap();

        let mut appender = session
            .dataset("sub/ext")
            .unwrap()
            .into_buffered_appender()
            .unwrap();
        appender.append(&[11_i32, 12, 13, 14]).unwrap();
        appender.finish().unwrap();
        session.close().unwrap();
    }

    {
        let pure = File::open(&path).unwrap();
        assert_eq!(
            pure.dataset("chunked").unwrap().read::<f64>().unwrap(),
            [100.5, 200.25, 300.125, 400.75, 500.5, 600.25, 700.5, 800.75]
        );
        assert_eq!(
            pure.dataset("sub/ext").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        );
        pure.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "chunked"), chunked_before);
        assert_eq!(c_object::header_address(&native, "sub/ext"), ext_before);
        let chunked = native.dataset("chunked").unwrap();
        assert_eq!(
            chunked.read_raw::<f64>().unwrap(),
            [100.5, 200.25, 300.125, 400.75, 500.5, 600.25, 700.5, 800.75]
        );
        drop(chunked);

        let ext = native.dataset("sub/ext").unwrap();
        assert_eq!(
            ext.read_raw::<i32>().unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        );
        ext.new_attr::<i32>()
            .shape(())
            .create("native_after_append")
            .unwrap()
            .write_scalar(&777_i32)
            .unwrap();
        drop(ext);
        native.close().unwrap();
    }

    let verified = File::open(&path).unwrap();
    assert_eq!(
        verified
            .dataset("sub/ext")
            .unwrap()
            .attrs()
            .unwrap()
            .get("native_after_append"),
        Some(&AttrValue::I32(777))
    );
    verified.close().unwrap();
}
