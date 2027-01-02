#![no_main]

use hdf5_pure::{Dataset, Datatype, File, Group, NumericKind};
use libfuzzer_sys::fuzz_target;

const MAX_GROUP_DEPTH: usize = 3;
const MAX_CHILDREN_PER_GROUP: usize = 16;
const MAX_ATTRIBUTES_PER_OBJECT: usize = 64;
const MAX_READ_ELEMENTS: u64 = 64;
/// Upper bound on the bytes a single exercised read may materialize. The element
/// count alone does not bound the allocation: a crafted datatype can declare a
/// per-element size of billions of bytes (a fixed-length string element, say), so
/// a few elements still multiply into a multi-gigabyte buffer and an out-of-memory
/// abort (issue #185). Gating on `element_count * element_size` keeps the target
/// exercising the decode paths on small data instead of re-discovering allocation
/// limits.
const MAX_READ_BYTES: u64 = 1 << 20; // 1 MiB

fuzz_target!(|data: &[u8]| {
    if let Ok(file) = File::from_bytes(data.to_vec()) {
        std::hint::black_box(file.superblock());
        exercise_group(&file, &file.root(), "", 0);
    }
});

fn exercise_group(file: &File, group: &Group, path: &str, depth: usize) {
    exercise_attrs(group.attrs());

    if let Ok(datasets) = group.datasets() {
        for name in datasets.iter().take(MAX_CHILDREN_PER_GROUP) {
            if let Ok(dataset) = group.dataset(name) {
                exercise_dataset(&dataset);
            }

            let full_path = child_path(path, name);
            if let Ok(dataset) = file.dataset(&full_path) {
                exercise_dataset(&dataset);
            }
        }
    }

    if depth >= MAX_GROUP_DEPTH {
        return;
    }

    if let Ok(groups) = group.groups() {
        for name in groups.iter().take(MAX_CHILDREN_PER_GROUP) {
            if let Ok(child) = group.group(name) {
                let full_path = child_path(path, name);
                exercise_group(file, &child, &full_path, depth + 1);
            }
        }
    }
}

fn exercise_dataset(dataset: &Dataset) {
    let shape = dataset.shape();
    let datatype = dataset.datatype();
    exercise_attrs(dataset.attrs());
    std::hint::black_box(dataset.chunk_cache_stats());

    let Ok(shape) = shape else {
        return;
    };
    let Ok(datatype) = datatype else {
        return;
    };

    let element_count = shape
        .iter()
        .copied()
        .try_fold(1u64, |acc, dim| acc.checked_mul(dim));
    let Some(element_count @ 0..=MAX_READ_ELEMENTS) = element_count else {
        return;
    };

    // Bound the read by its byte size, not just its element count: the datatype's
    // on-disk element size is attacker-controlled, so a tiny element count can
    // still declare a huge allocation.
    let Ok(element_size) = dataset.element_size() else {
        return;
    };
    if element_count
        .checked_mul(element_size)
        .is_none_or(|bytes| bytes > MAX_READ_BYTES)
    {
        return;
    }

    if let Some(kind) = datatype.numeric_kind() {
        match kind {
            NumericKind::F32 => {
                dataset.read::<f32>().ok();
            }
            NumericKind::F64 => {
                dataset.read::<f64>().ok();
            }
            NumericKind::I8 => {
                dataset.read::<i8>().ok();
            }
            NumericKind::I16 => {
                dataset.read::<i16>().ok();
            }
            NumericKind::I32 => {
                dataset.read::<i32>().ok();
            }
            NumericKind::I64 => {
                dataset.read::<i64>().ok();
            }
            NumericKind::U8 => {
                dataset.read::<u8>().ok();
            }
            NumericKind::U16 => {
                dataset.read::<u16>().ok();
            }
            NumericKind::U32 => {
                dataset.read::<u32>().ok();
            }
            NumericKind::U64 => {
                dataset.read::<u64>().ok();
            }
        }
    } else if matches!(datatype, Datatype::String(_)) {
        dataset.read_string().ok();
    }
}

fn exercise_attrs(attrs: Result<hdf5_pure::Attrs, hdf5_pure::Error>) {
    if let Ok(attrs) = attrs {
        for attr in attrs.take(MAX_ATTRIBUTES_PER_OBJECT) {
            if let Ok(attr) = attr {
                attr.value().ok();
            }
        }
    }
}

fn child_path(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}/{name}")
    }
}
