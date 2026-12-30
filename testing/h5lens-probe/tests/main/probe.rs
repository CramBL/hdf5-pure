use std::fs;
use std::process::Command;

use hdf5_pure::{AttrValue, FileBuilder};
use serde_json::{Value, json};
use tempfile::TempDir;

#[test]
fn cli_manifest_reports_schema_version_and_contents() {
    let dir = TempDir::new().unwrap();
    let sample = dir.path().join("sample.h5");
    let mut builder = FileBuilder::new();
    builder.set_attr("title", AttrValue::String("demo".into()));
    builder.set_attr("count", AttrValue::I32(-7));
    builder.set_attr("scale", AttrValue::F64(2.5));
    builder
        .create_dataset("nums")
        .with_data(&[10i32, 20, 30, 40])
        .with_shape(&[2, 2])
        .set_attr("u", AttrValue::U16(9));
    builder
        .create_dataset("vlen")
        .with_vlen_strings(&["alpha", "", "gamma"]);
    let mut group = builder.create_group("nested");
    group.create_dataset("sub").with_data(&[1.25f32, -0.5]);
    builder.add_group(group.finish());
    builder.write(&sample).unwrap();

    let output = Command::new(PROBE_BIN)
        .arg("--manifest")
        .arg(&sample)
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.status);
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.lines().count(), 1);
    let report: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(
        report["ok"]["summary"],
        json!({"groups": 2, "datasets": 3, "attributes": 4, "bytes_read": 34, "truncated": false})
    );
    let manifest = &report["ok"]["manifest"];
    assert_eq!(manifest["groups"], json!(["/", "/nested"]));
    assert_eq!(
        manifest["datasets"]["/nums"],
        json!({
            "shape": [2, 2], "datatype_class": "fixed_point", "element_size": 4,
            "logical_bytes": 16,
            "content": {"kind": "raw", "len": 16, "digest": "17c18b8e748463855cd82e26a1a41485"}
        })
    );
    assert_eq!(
        manifest["datasets"]["/vlen"]["content"],
        json!({"kind": "vlen_strings", "values": ["alpha", "", "gamma"]})
    );
    assert_eq!(
        manifest["attributes"],
        json!({
            "/": {
                "count": {
                    "shape": [], "datatype_class": "fixed_point",
                    "value": {"kind": "signed", "values": [-7]},
                },
                "scale": {
                    "shape": [], "datatype_class": "floating_point",
                    "value": {"kind": "float_bits", "values": [2.5f64.to_bits()]},
                },
                "title": {
                    "shape": [], "datatype_class": "string",
                    "value": {"kind": "strings", "values": ["demo"]},
                },
            },
            "/nums": {
                "u": {
                    "shape": [], "datatype_class": "fixed_point",
                    "value": {"kind": "unsigned", "values": [9]},
                },
            },
        })
    );
}

#[test]
fn cli_reports_open_error_on_non_hdf5_bytes() {
    let dir = TempDir::new().unwrap();
    let corrupt = dir.path().join("corrupt.h5");
    fs::write(&corrupt, b"not an hdf5 file").unwrap();

    let output = Command::new(PROBE_BIN).arg(&corrupt).output().unwrap();
    assert!(output.status.success(), "{:?}", output.status);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(
        report["open_error"],
        "HDF5 format error: HDF5 signature not found at any valid offset"
    );
}

const PROBE_BIN: &str = env!("CARGO_BIN_EXE_h5lens-probe");
