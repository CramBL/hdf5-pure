extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Display;
use core::hint;
use core::num::NonZeroU64;
use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::io;
use std::path::Path;
use std::process::ExitCode;

use hdf5_pure::{
    Attribute, ChunkCacheConfig, Dataset, Dataspace, Datatype, Error, File, FileAccessProperties,
    Group, Hyperslab, Layout, MetadataCacheConfig, OffsetWidth, ReferenceKind, VariableLengthType,
    VlenStringReadOptions,
};

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    run_cli(
        env::args_os().skip(1),
        &DEFAULT_LIMITS,
        &mut stdout,
        &mut stderr,
    )
}

fn run_cli(
    args: impl IntoIterator<Item = OsString>,
    limits: &ProbeLimits,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
) -> ExitCode {
    let mut args = args.into_iter();
    let Some(path_arg) = args.next() else {
        writeln!(stderr, "usage: corpus_probe <file.h5>").ok();
        return ExitCode::from(USAGE_EXIT_CODE);
    };
    if args.next().is_some() {
        writeln!(stderr, "usage: corpus_probe <file.h5>").ok();
        return ExitCode::from(USAGE_EXIT_CODE);
    }

    let file_path = Path::new(&path_arg);
    let outcome = probe_file(file_path, limits);
    let line = format_summary_line(file_path, &outcome);
    writeln!(stdout, "{line}").ok();
    ExitCode::SUCCESS
}

#[derive(Clone, Copy, Debug)]
struct ProbeLimits {
    max_depth: usize,
    max_groups: usize,
    max_datasets: usize,
    max_named_datatypes_per_group: usize,
    max_attrs_per_object: usize,
    max_attr_bytes: u64,
    max_dataset_read_bytes: u64,
    max_region_read_bytes: u64,
    max_total_read_bytes: u64,
    max_vlen_elements: usize,
    max_deref_elements: u64,
    metadata_cache_bytes: usize,
    chunk_cache_slots: usize,
    chunk_cache_bytes: usize,
}

#[derive(Debug, Default, Eq, PartialEq)]
struct ProbeStats {
    groups: usize,
    datasets: usize,
    attributes: usize,
    named_datatypes: usize,
    read_bytes: u64,
    errors: usize,
    first_error: Option<String>,
}

impl ProbeStats {
    fn record_result<T, E: Display>(
        &mut self,
        target: &str,
        operation: &str,
        result: Result<T, E>,
    ) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(err) => {
                self.errors += 1;
                if self.first_error.is_none() {
                    self.first_error = Some(format!("{target}:{operation}:{err}"));
                }
                None
            }
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
enum ProbeOutcome {
    OpenError(String),
    Walked(ProbeStats),
}

struct PrefixRegion {
    hyperslab: Hyperslab,
    planned_bytes: u64,
}

fn probe_file(file_path: &Path, limits: &ProbeLimits) -> ProbeOutcome {
    let options = FileAccessProperties::new()
        .with_metadata_cache(MetadataCacheConfig::new(limits.metadata_cache_bytes))
        .with_chunk_cache(ChunkCacheConfig::from_h5p_cache(
            limits.chunk_cache_slots,
            limits.chunk_cache_bytes,
        ));
    let file = match File::open_with_options(file_path, options) {
        Ok(file) => file,
        Err(err) => return ProbeOutcome::OpenError(format!("{err}")),
    };
    ProbeOutcome::Walked(walk_file(&file, limits))
}

fn walk_file(file: &File, limits: &ProbeLimits) -> ProbeStats {
    let mut stats = ProbeStats::default();
    let superblock = file.superblock();
    let offset_width = superblock.offset_size();
    hint::black_box((
        superblock.version(),
        superblock.length_size(),
        superblock.base_address(),
        superblock.eof_address(),
        superblock.root_group_address(),
        superblock.consistency_flags(),
    ));
    stats.record_result("file", "file_space_settings", file.file_space_settings());
    stats.record_result("file", "file_space_info", file.file_space_info());
    stats.record_result(
        "file",
        "persisted_free_sections",
        file.persisted_free_sections(),
    );
    match file.reusable_free_sections() {
        Ok(sections) => {
            hint::black_box(sections);
        }
        Err(Error::ReadOnly) => {}
        Err(err) => {
            stats.record_result::<(), _>("file", "reusable_free_sections", Err(err));
        }
    }

    let mut visited_groups = HashSet::new();
    let mut visited_datasets = HashSet::new();
    let mut stack = Vec::new();
    if limits.max_groups > 0 {
        let root_path = String::from("/");
        visited_groups.insert(root_path.clone());
        stack.push((root_path, 0usize, file.root()));
    }

    while let Some((group_path, depth, group)) = stack.pop() {
        stats.groups += 1;
        inspect_group_attributes(&group, &group_path, offset_width, limits, &mut stats);
        inspect_named_datatypes(&group, &group_path, limits, &mut stats);
        inspect_group_datasets(
            &group,
            &group_path,
            offset_width,
            limits,
            &mut visited_datasets,
            &mut stats,
        );
        if depth >= limits.max_depth || visited_groups.len() >= limits.max_groups {
            continue;
        }
        let Some(subgroups) = stats.record_result(&group_path, "iter_groups", group.iter_groups())
        else {
            continue;
        };
        let remaining_groups = limits.max_groups.saturating_sub(visited_groups.len());
        let mut pending = Vec::new();
        for (group_name, child_group) in subgroups {
            if pending.len() >= remaining_groups {
                break;
            }
            let child_path = join_object_path(&group_path, &group_name);
            if visited_groups.insert(child_path.clone()) {
                pending.push((child_path, depth + 1, child_group));
            }
        }
        while let Some(entry) = pending.pop() {
            stack.push(entry);
        }
    }

    stats
}

fn inspect_group_attributes(
    group: &Group,
    group_path: &str,
    offset_width: OffsetWidth,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    let Some(attr_datatypes) =
        stats.record_result(group_path, "attr_datatypes", group.attr_datatypes())
    else {
        return;
    };
    for attr_name in attr_datatypes.keys().take(limits.max_attrs_per_object) {
        let attr_target = format!("{group_path}@{attr_name}");
        if let Some(Some(attribute)) =
            stats.record_result(&attr_target, "attr", group.attr(attr_name))
        {
            inspect_attribute(&attribute, &attr_target, offset_width, limits, stats);
        }
    }
}

fn inspect_named_datatypes(
    group: &Group,
    group_path: &str,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    let Some(type_names) =
        stats.record_result(group_path, "named_datatypes", group.named_datatypes())
    else {
        return;
    };
    for type_name in type_names
        .into_iter()
        .take(limits.max_named_datatypes_per_group)
    {
        stats.named_datatypes += 1;
        let type_path = join_object_path(group_path, &type_name);
        stats.record_result(
            &type_path,
            "named_datatype",
            group.named_datatype(&type_name),
        );
        stats.record_result(
            &type_path,
            "named_datatype_references",
            group.named_datatype_references(&type_name),
        );
    }
}

fn inspect_group_datasets(
    group: &Group,
    group_path: &str,
    offset_width: OffsetWidth,
    limits: &ProbeLimits,
    visited_datasets: &mut HashSet<String>,
    stats: &mut ProbeStats,
) {
    if stats.datasets >= limits.max_datasets {
        return;
    }
    let Some(datasets) = stats.record_result(group_path, "iter_datasets", group.iter_datasets())
    else {
        return;
    };
    for (dataset_name, dataset) in datasets {
        if stats.datasets >= limits.max_datasets {
            break;
        }
        let dataset_path = join_object_path(group_path, &dataset_name);
        if !visited_datasets.insert(dataset_path.clone()) {
            continue;
        }
        inspect_dataset(&dataset, &dataset_path, offset_width, limits, stats);
    }
}

fn inspect_dataset(
    dataset: &Dataset,
    dataset_path: &str,
    offset_width: OffsetWidth,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    stats.datasets += 1;
    inspect_dataset_attributes(dataset, dataset_path, offset_width, limits, stats);

    let shape = stats.record_result(dataset_path, "shape", dataset.shape());
    stats.record_result(dataset_path, "maxshape", dataset.maxshape());
    let datatype = stats.record_result(dataset_path, "datatype", dataset.datatype());
    let element_size = stats.record_result(dataset_path, "element_size", dataset.element_size());
    let layout = stats.record_result(dataset_path, "layout", dataset.layout());
    stats.record_result(dataset_path, "chunk_shape", dataset.chunk_shape());
    stats.record_result(dataset_path, "chunk_index", dataset.chunk_index());
    stats.record_result(dataset_path, "filters", dataset.filters());
    stats.record_result(dataset_path, "filter_pipeline", dataset.filter_pipeline());
    stats.record_result(dataset_path, "fill_time", dataset.fill_time());
    if dataset.is_chunked() || matches!(layout, Some(Layout::Chunked { .. })) {
        stats.record_result(dataset_path, "chunks", dataset.chunks());
    }

    let (Some(shape), Some(datatype), Some(element_size)) = (shape, datatype, element_size) else {
        return;
    };

    let remaining_bytes = limits.max_total_read_bytes.saturating_sub(stats.read_bytes);
    let element_count = checked_element_count(&shape);
    let total_bytes = element_count.and_then(|count| count.checked_mul(element_size));

    if let (Some(count), Some(bytes)) = (element_count, total_bytes)
        && bytes <= limits.max_dataset_read_bytes
        && bytes <= remaining_bytes
    {
        if let Some(raw) = stats.record_result(dataset_path, "read_raw", dataset.read_raw()) {
            let actual_bytes = u64::try_from(raw.len()).unwrap_or(u64::MAX);
            stats.read_bytes = stats.read_bytes.saturating_add(bytes.max(actual_bytes));
        } else {
            stats.read_bytes = stats.read_bytes.saturating_add(bytes);
        }
        read_typed_dataset(dataset, dataset_path, &datatype, count, limits, stats);
    } else if let Some(region) = bounded_prefix_region(
        &shape,
        element_size,
        limits.max_region_read_bytes.min(remaining_bytes),
    ) {
        if let Some(raw) = stats.record_result(
            dataset_path,
            "read_raw_region",
            dataset.read_raw_region(region.hyperslab),
        ) {
            let actual_bytes = u64::try_from(raw.len()).unwrap_or(u64::MAX);
            stats.read_bytes = stats
                .read_bytes
                .saturating_add(region.planned_bytes.max(actual_bytes));
        } else {
            stats.read_bytes = stats.read_bytes.saturating_add(region.planned_bytes);
        }
    }
}

fn inspect_dataset_attributes(
    dataset: &Dataset,
    dataset_path: &str,
    offset_width: OffsetWidth,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    let Some(attr_datatypes) =
        stats.record_result(dataset_path, "attr_datatypes", dataset.attr_datatypes())
    else {
        return;
    };
    for attr_name in attr_datatypes.keys().take(limits.max_attrs_per_object) {
        let attr_target = format!("{dataset_path}@{attr_name}");
        if let Some(Some(attribute)) =
            stats.record_result(&attr_target, "attr", dataset.attr(attr_name))
        {
            inspect_attribute(&attribute, &attr_target, offset_width, limits, stats);
        }
    }
}

fn inspect_attribute(
    attribute: &Attribute,
    attr_target: &str,
    offset_width: OffsetWidth,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    stats.attributes += 1;
    let Some(byte_size) =
        checked_attribute_byte_size(attribute.dataspace(), attribute.datatype(), offset_width)
    else {
        return;
    };
    if byte_size <= limits.max_attr_bytes {
        stats.record_result(attr_target, "attr_value", attribute.value());
    }
}

fn read_typed_dataset(
    dataset: &Dataset,
    dataset_path: &str,
    datatype: &Datatype,
    element_count: u64,
    limits: &ProbeLimits,
    stats: &mut ProbeStats,
) {
    match datatype {
        Datatype::FloatingPoint(floating_point) => {
            if floating_point.size().get() == 4 {
                stats.record_result(dataset_path, "read_f32", dataset.read::<f32>());
            } else {
                stats.record_result(dataset_path, "read_f64", dataset.read::<f64>());
            }
        }
        Datatype::FixedPoint(fixed_point) => match (fixed_point.signed(), fixed_point.size().get())
        {
            (true, 1) => {
                stats.record_result(dataset_path, "read_i8", dataset.read::<i8>());
            }
            (true, 2) => {
                stats.record_result(dataset_path, "read_i16", dataset.read::<i16>());
            }
            (true, 4) => {
                stats.record_result(dataset_path, "read_i32", dataset.read::<i32>());
            }
            (true, _) => {
                stats.record_result(dataset_path, "read_i64", dataset.read::<i64>());
            }
            (false, 1) => {
                stats.record_result(dataset_path, "read_u8", dataset.read::<u8>());
            }
            (false, 2) => {
                stats.record_result(dataset_path, "read_u16", dataset.read::<u16>());
            }
            (false, 4) => {
                stats.record_result(dataset_path, "read_u32", dataset.read::<u32>());
            }
            (false, _) => {
                stats.record_result(dataset_path, "read_u64", dataset.read::<u64>());
            }
        },
        Datatype::String(_) => {
            stats.record_result(dataset_path, "read_string", dataset.read_string());
        }
        Datatype::VariableLength(VariableLengthType::String(_)) => {
            let remaining = limits.max_total_read_bytes.saturating_sub(stats.read_bytes);
            let payload_cap =
                usize::try_from(limits.max_dataset_read_bytes.min(remaining)).unwrap_or(usize::MAX);
            let options = VlenStringReadOptions::new()
                .with_max_elements(limits.max_vlen_elements)
                .with_max_payload_bytes(payload_cap);
            if let Some(strings) = stats.record_result(
                dataset_path,
                "read_vlen_strings",
                dataset.read_vlen_strings(options),
            ) {
                let payload_bytes = strings
                    .iter()
                    .map(|value| u64::try_from(value.len()).unwrap_or(u64::MAX))
                    .fold(0u64, u64::saturating_add);
                stats.read_bytes = stats.read_bytes.saturating_add(payload_bytes);
            }
        }
        Datatype::Reference(reference) => {
            if reference.kind() == ReferenceKind::Object
                && element_count <= limits.max_deref_elements
            {
                stats.record_result(dataset_path, "dereference", dataset.dereference());
            }
        }
        Datatype::Time(_)
        | Datatype::BitField(_)
        | Datatype::Opaque(_)
        | Datatype::Compound(_)
        | Datatype::Enumeration(_)
        | Datatype::VariableLength(VariableLengthType::Sequence(_))
        | Datatype::Array(_)
        | Datatype::Complex(_)
        | _ => {}
    }
}

fn checked_attribute_byte_size(
    dataspace: &Dataspace,
    datatype: &Datatype,
    offset_width: OffsetWidth,
) -> Option<u64> {
    let element_count = dataspace.num_elements().ok()?;
    let stored_size = datatype.stored_size(offset_width).ok()?;
    element_count.checked_mul(NonZeroU64::from(stored_size).get())
}

fn checked_element_count(shape: &[u64]) -> Option<u64> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1u64, |product, &extent| product.checked_mul(extent))
}

fn bounded_prefix_region(
    shape: &[u64],
    element_size: u64,
    byte_budget: u64,
) -> Option<PrefixRegion> {
    if shape.is_empty()
        || shape.len() > MAX_REGION_RANK
        || shape.contains(&0)
        || element_size == 0
        || byte_budget == 0
    {
        return None;
    }
    let max_elements = byte_budget / element_size;
    if max_elements == 0 {
        return None;
    }
    let start = vec![0u64; shape.len()];
    let mut count = vec![1u64; shape.len()];
    let (last_count, last_extent) = count.last_mut().zip(shape.last())?;
    let axis_count = (*last_extent).min(max_elements);
    *last_count = axis_count;
    let planned_bytes = axis_count.checked_mul(element_size)?;
    Some(PrefixRegion {
        hyperslab: Hyperslab::starting_at(&start).with_count(&count),
        planned_bytes,
    })
}

fn join_object_path(parent: &str, child_name: &str) -> String {
    if parent == "/" {
        format!("/{child_name}")
    } else {
        format!("{parent}/{child_name}")
    }
}

fn format_summary_line(file_path: &Path, outcome: &ProbeOutcome) -> String {
    let path_text = file_path.to_string_lossy();
    let clean_path = sanitize_field(&path_text, MAX_PATH_CHARS);
    match outcome {
        ProbeOutcome::OpenError(err) => {
            let clean_err = sanitize_field(err, MAX_ERROR_CHARS);
            format!("err:open\t{clean_path}\t{clean_err}")
        }
        ProbeOutcome::Walked(stats) => {
            if stats.errors == 0 {
                format!(
                    "ok\t{clean_path}\tgroups={}\tdatasets={}\tattrs={}\tnamed_types={}\tread_bytes={}",
                    stats.groups,
                    stats.datasets,
                    stats.attributes,
                    stats.named_datatypes,
                    stats.read_bytes
                )
            } else {
                let first_error =
                    sanitize_field(stats.first_error.as_deref().unwrap_or(""), MAX_ERROR_CHARS);
                format!(
                    "err:walk\t{clean_path}\tgroups={}\tdatasets={}\tattrs={}\tnamed_types={}\tread_bytes={}\terrors={}\tfirst_error={first_error}",
                    stats.groups,
                    stats.datasets,
                    stats.attributes,
                    stats.named_datatypes,
                    stats.read_bytes,
                    stats.errors
                )
            }
        }
    }
}

fn sanitize_field(value: &str, max_chars: usize) -> String {
    let mut sanitized = String::with_capacity(value.len().min(max_chars));
    let mut written = 0usize;
    for ch in value.chars() {
        if written >= max_chars {
            break;
        }
        if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
            for escaped in ch.escape_default() {
                if written >= max_chars {
                    break;
                }
                sanitized.push(escaped);
                written += 1;
            }
        } else {
            sanitized.push(ch);
            written += 1;
        }
    }
    sanitized
}

const USAGE_EXIT_CODE: u8 = 2;
const MAX_REGION_RANK: usize = 32;
const MAX_PATH_CHARS: usize = 1024;
const MAX_ERROR_CHARS: usize = 256;

const DEFAULT_LIMITS: ProbeLimits = ProbeLimits {
    max_depth: 32,
    max_groups: 256,
    max_datasets: 256,
    max_named_datatypes_per_group: 128,
    max_attrs_per_object: 64,
    max_attr_bytes: 64 * 1024,
    max_dataset_read_bytes: 1024 * 1024,
    max_region_read_bytes: 64 * 1024,
    max_total_read_bytes: 8 * 1024 * 1024,
    max_vlen_elements: 4096,
    max_deref_elements: 64,
    metadata_cache_bytes: 8 * 1024 * 1024,
    chunk_cache_slots: 16,
    chunk_cache_bytes: 4 * 1024 * 1024,
};

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use hdf5_pure::{AttrValue, CharacterSet, FileBuilder, StringPadding, StringType};

    use super::*;

    #[test]
    fn cli_rejects_missing_or_extra_arguments_with_usage_exit_code() {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let missing = run_cli(
            Vec::<OsString>::new(),
            &DEFAULT_LIMITS,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(missing, ExitCode::from(USAGE_EXIT_CODE));
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "usage: corpus_probe <file.h5>\n"
        );

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let extra = run_cli(
            [OsString::from("a.h5"), OsString::from("b.h5")],
            &DEFAULT_LIMITS,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(extra, ExitCode::from(USAGE_EXIT_CODE));
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "usage: corpus_probe <file.h5>\n"
        );
    }

    #[test]
    fn cli_returns_success_for_valid_and_corrupt_files_with_sanitized_single_line() {
        let dir = tempfile::tempdir().unwrap();
        let valid_path = dir.path().join("valid.h5");
        let mut builder = FileBuilder::new();
        builder.set_attr("title", AttrValue::String("probe".into()));
        builder.create_dataset("values").with_data(&[1i32, 2, 3]);
        builder.write(&valid_path).unwrap();

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = run_cli(
            [valid_path.as_os_str().to_os_string()],
            &DEFAULT_LIMITS,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(stderr.is_empty());
        let line = String::from_utf8(stdout).unwrap();
        assert_eq!(line.lines().count(), 1);
        assert!(line.starts_with("ok\t"), "unexpected line: {line:?}");

        let corrupt_path = dir.path().join("corrupt.h5");
        std::fs::write(&corrupt_path, b"not an hdf5 file").unwrap();

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = run_cli(
            [corrupt_path.as_os_str().to_os_string()],
            &DEFAULT_LIMITS,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(stderr.is_empty());
        let line = String::from_utf8(stdout).unwrap();
        assert_eq!(line.lines().count(), 1);
        assert!(line.starts_with("err:open\t"), "unexpected line: {line:?}");
    }

    #[test]
    fn sanitize_field_escapes_control_characters_and_tabs() {
        let raw = "dir/a\tb\nc\rd\0e\x1bf\u{2028}g\u{2029}h";
        let sanitized = sanitize_field(raw, MAX_PATH_CHARS);
        assert!(!sanitized.chars().any(char::is_control));
        assert!(!sanitized.contains('\t'));
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('\u{2028}'));
        assert!(!sanitized.contains('\u{2029}'));
        assert_eq!(sanitized, r"dir/a\tb\nc\rd\u{0}e\u{1b}f\u{2028}g\u{2029}h");

        let truncated = sanitize_field("abcdef", 4);
        assert_eq!(truncated, "abcd");
    }

    #[test]
    fn checked_size_helpers_prevent_overflow_and_bound_prefix_regions() {
        assert_eq!(checked_element_count(&[]), Some(1));
        assert_eq!(checked_element_count(&[u64::MAX, 0]), Some(0));
        assert_eq!(checked_element_count(&[u64::MAX, 2]), None);

        let huge_space = Dataspace::simple(vec![u64::MAX / 2, 4], None).unwrap();
        assert_eq!(
            checked_attribute_byte_size(&huge_space, &Datatype::u64(), OffsetWidth::Eight),
            None
        );

        let exact_overflow_space = Dataspace::simple(vec![u64::MAX / 4 + 1], None).unwrap();
        assert_eq!(
            checked_attribute_byte_size(
                &exact_overflow_space,
                &Datatype::u64(),
                OffsetWidth::Eight
            ),
            None
        );

        let fixed_str = Datatype::String(StringType::new(
            NonZeroU32::new(8).unwrap(),
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ));
        let small_space = Dataspace::simple(vec![3, 2], None).unwrap();
        assert_eq!(
            checked_attribute_byte_size(&small_space, &fixed_str, OffsetWidth::Eight),
            Some(48)
        );

        let region = bounded_prefix_region(&[10, 100], 8, 64).unwrap();
        assert_eq!(region.planned_bytes, 64);
        assert_eq!(
            region.hyperslab,
            Hyperslab::starting_at(&[0, 0]).with_count(&[1, 8])
        );

        assert!(bounded_prefix_region(&[], 8, 64).is_none());
        assert!(bounded_prefix_region(&[10, 0], 8, 64).is_none());
        assert!(bounded_prefix_region(&[1u64; 33], 8, 64).is_none());
        assert!(bounded_prefix_region(&[10], 16, 8).is_none());
    }

    #[test]
    fn traversal_enforces_depth_group_dataset_attribute_and_read_caps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bounded.h5");
        let mut builder = FileBuilder::new();
        builder.set_attr("a1", AttrValue::I64(1));
        builder.set_attr("a2", AttrValue::I64(2));
        builder.set_attr("a3", AttrValue::I64(3));
        builder.create_dataset("d1").with_data(&[10u8; 64]);
        builder.create_dataset("d2").with_data(&[20u8; 64]);
        builder.create_dataset("d3").with_data(&[30u8; 64]);
        builder
            .create_group_with("g1", |g1| {
                g1.create_group_with("g2", |g2| {
                    g2.create_group_with("g3", |g3| {
                        g3.create_dataset("deep").with_data(&[1u8; 8]);
                        Ok(())
                    })?;
                    Ok(())
                })?;
                Ok(())
            })
            .unwrap();
        builder.write(&path).unwrap();

        let limits = ProbeLimits {
            max_depth: 1,
            max_groups: 2,
            max_datasets: 2,
            max_attrs_per_object: 2,
            max_attr_bytes: 16,
            max_dataset_read_bytes: 32,
            max_region_read_bytes: 16,
            max_total_read_bytes: 24,
            ..DEFAULT_LIMITS
        };

        let ProbeOutcome::Walked(stats) = probe_file(&path, &limits) else {
            panic!("expected Walked outcome");
        };
        assert_eq!(stats.errors, 0);
        assert_eq!(stats.groups, 2);
        assert_eq!(stats.datasets, 2);
        assert_eq!(stats.attributes, 2);
        assert_eq!(stats.read_bytes, 24);
    }

    #[test]
    fn corrupt_sibling_dataset_records_walk_error_and_continues_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial_corrupt.h5");
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("a_bad")
            .with_data(&[1.0f64, 2.0, 3.0, 4.0])
            .with_chunks(&[2])
            .with_fletcher32();
        builder.create_dataset("b_good").with_data(&[5i32, 6, 7, 8]);
        let mut bytes = builder.finish().unwrap();

        let opened = File::from_bytes(bytes.clone()).unwrap();
        let bad_chunks = opened.dataset("a_bad").unwrap().chunks().unwrap();
        let chunk_offset = usize::try_from(bad_chunks[0].address().get()).unwrap();
        bytes[chunk_offset] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        let ProbeOutcome::Walked(stats) = probe_file(&path, &DEFAULT_LIMITS) else {
            panic!("expected Walked outcome");
        };
        assert_eq!(stats.datasets, 2);
        assert_eq!(stats.errors, 2);
        let first_error = stats.first_error.as_deref().unwrap();
        assert!(
            first_error.starts_with("/a_bad:read_raw:"),
            "unexpected first error: {first_error:?}"
        );
        assert_eq!(stats.read_bytes, 48);

        let summary = format_summary_line(&path, &ProbeOutcome::Walked(stats));
        assert_eq!(summary.lines().count(), 1);
        assert!(
            summary.starts_with("err:walk\t"),
            "unexpected summary: {summary:?}"
        );
    }

    #[test]
    fn traversal_bounds_large_dataset_prefix_reads_and_vlen_strings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large_and_vlen.h5");
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("large")
            .with_data(&[1u8; 128])
            .with_shape(&[4, 32]);
        builder
            .create_group_with("target", |group| {
                group
                    .create_dataset("vlen")
                    .with_vlen_strings(&["alpha", "beta"]);
                Ok(())
            })
            .unwrap();
        builder.write(&path).unwrap();

        let limits = ProbeLimits {
            max_dataset_read_bytes: 32,
            max_region_read_bytes: 16,
            max_total_read_bytes: 64,
            ..DEFAULT_LIMITS
        };
        let ProbeOutcome::Walked(stats) = probe_file(&path, &limits) else {
            panic!("expected Walked outcome");
        };
        assert_eq!(stats.errors, 0);
        assert_eq!(stats.groups, 2);
        assert_eq!(stats.datasets, 2);
        assert!(stats.read_bytes <= limits.max_total_read_bytes);
    }
}
