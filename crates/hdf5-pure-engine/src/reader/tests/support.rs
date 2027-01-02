use super::super::*;

/// Returns metadata, value, and error observations as comparable text.
pub(super) fn read_everything(file: &File) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!("root groups: {:?}", file.root().groups()));
    out.push(format!("root datasets: {:?}", file.root().datasets()));
    out.push(format!(
        "root attrs: {:?}",
        format_attrs(file.root().attrs())
    ));

    for path in [
        "plain",
        "g/nested",
        "many_attrs",
        "missing",
        "g/missing",
        "plain/nope",
    ] {
        match file.dataset(path) {
            Ok(ds) => {
                out.push(format!("{path}: shape {:?}", ds.shape()));
                out.push(format!("{path}: attrs {:?}", format_attrs(ds.attrs())));
                out.push(format!("{path}: all {:?}", ds.read::<i32>()));
                out.push(format!("{path}: rows {:?}", ds.read_rows::<i32>(1..3)));
                out.push(format!("{path}: raw rows {:?}", ds.read_raw_rows(0..1)));
            }
            Err(e) => out.push(format!("{path}: error {e}")),
        }
    }
    out
}

/// Formats attribute values in name order and preserves read errors.
pub(super) fn format_attrs(attrs: Result<Attrs, Error>) -> Vec<String> {
    match attrs.and_then(collect_attrs) {
        Ok(map) => map.iter().map(|(k, val)| format!("{k}={val:?}")).collect(),
        Err(e) => vec![format!("error {e}")],
    }
}
