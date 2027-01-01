use alloc::borrow::ToOwned as _;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;
use std::collections::HashSet;
use std::path::Path;

use hdf5_pure::{
    AttrValue, Attribute, CompoundMember, Dataset, Datatype, Error, File, FormatError,
    VariableLengthType, VlenStringReadOptions,
};

use crate::manifest::{
    self, AttributeEntry, AttributeManifestValue, DatasetContent, DatasetEntry, DatatypeClass,
    Manifest, ProbeReport, ProbeSummary, SkipReason,
};

pub(crate) fn probe_file(path: &Path, limits: ProbeLimits, mode: ProbeMode) -> ProbeReport {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) => return ProbeReport::OpenError(error.to_string()),
    };
    let mut state = WalkState {
        limits,
        summary: ProbeSummary::default(),
        manifest: match mode {
            ProbeMode::SummaryOnly => None,
            ProbeMode::WithManifest => Some(Manifest::default()),
        },
    };
    match state.walk(&file) {
        Ok(()) => ProbeReport::Ok {
            summary: state.summary,
            manifest: state.manifest,
        },
        Err(error) => ProbeReport::WalkError(error.to_string()),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProbeMode {
    SummaryOnly,
    WithManifest,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProbeLimits {
    max_depth: usize,
    max_groups: usize,
    max_datasets: usize,
    max_attributes_per_object: usize,
    max_dataset_bytes: u64,
    max_total_bytes: u64,
    max_vlen_elements: usize,
}

impl Default for ProbeLimits {
    fn default() -> Self {
        Self {
            max_depth: 128,
            max_groups: 2048,
            max_datasets: 2048,
            max_attributes_per_object: 256,
            max_dataset_bytes: 16 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_vlen_elements: 1_000_000,
        }
    }
}

struct WalkState {
    limits: ProbeLimits,
    summary: ProbeSummary,
    manifest: Option<Manifest>,
}

impl WalkState {
    fn walk(&mut self, file: &File) -> Result<(), Error> {
        let mut visited = HashSet::from(["/".to_owned()]);
        let mut stack = vec![("/".to_owned(), file.root(), 0usize)];
        while let Some((path, group, depth)) = stack.pop() {
            if self.summary.groups >= self.limits.max_groups {
                self.summary.truncated = true;
                break;
            }
            self.summary.groups += 1;
            if let Some(manifest) = &mut self.manifest {
                manifest.groups.insert(path.clone());
            }
            self.collect_attributes(&path, &group.attr_datatypes()?, |attr_name| {
                group.attr(attr_name)
            })?;
            for datatype_name in group.named_datatypes()? {
                drop(group.named_datatype(&datatype_name)?);
            }

            let mut datasets: Vec<_> = group.iter_datasets()?.collect();
            datasets.sort_by(|left, right| left.0.cmp(&right.0));
            for (dataset_name, dataset) in datasets {
                let dpath = join_object_path(&path, &dataset_name);
                if !visited.insert(dpath.clone()) {
                    continue;
                }
                if self.summary.datasets >= self.limits.max_datasets {
                    self.summary.truncated = true;
                    break;
                }
                self.summary.datasets += 1;
                self.collect_dataset(&dpath, &dataset)?;
            }

            if depth >= self.limits.max_depth {
                self.summary.truncated |= !group.groups()?.is_empty();
                continue;
            }
            let mut subgroups: Vec<_> = group.iter_groups()?.collect();
            subgroups.sort_by(|left, right| right.0.cmp(&left.0));
            for (group_name, subgroup) in subgroups {
                let child = join_object_path(&path, &group_name);
                if visited.insert(child.clone()) {
                    stack.push((child, subgroup, depth + 1));
                }
            }
        }
        if let Some(manifest) = &mut self.manifest {
            manifest.truncated = self.summary.truncated;
        }
        Ok(())
    }

    fn collect_attributes(
        &mut self,
        path: &str,
        datatypes: &BTreeMap<String, Datatype>,
        mut open_attr: impl FnMut(&str) -> Result<Option<Attribute>, Error>,
    ) -> Result<(), Error> {
        let mut entries = self.manifest.is_some().then(BTreeMap::new);
        for (index, attr_name) in datatypes.keys().enumerate() {
            if index >= self.limits.max_attributes_per_object {
                self.summary.truncated = true;
                break;
            }
            if let Some(attr) = open_attr(attr_name)? {
                let dtype = attr.datatype();
                let value = match attr.value() {
                    Ok(decoded) => entries
                        .is_some()
                        .then(|| convert_attribute_value(dtype, &decoded))
                        .transpose()?,
                    Err(Error::AttributeDatatypeUnsupported { .. }) => {
                        entries.is_some().then_some(AttributeManifestValue::Opaque)
                    }
                    Err(error) => return Err(error),
                };
                if let (Some(entries), Some(value)) = (&mut entries, value) {
                    entries.insert(
                        attr_name.clone(),
                        AttributeEntry {
                            shape: attr.dataspace().dimensions().to_vec(),
                            datatype_class: classify_datatype(dtype),
                            value,
                        },
                    );
                }
                self.summary.attributes += 1;
            }
        }
        if let (Some(manifest), Some(entries)) = (&mut self.manifest, entries)
            && !entries.is_empty()
        {
            manifest.attributes.insert(path.to_owned(), entries);
        }
        Ok(())
    }

    fn collect_dataset(&mut self, path: &str, dataset: &Dataset) -> Result<(), Error> {
        let (shape, dtype, stored_size) = (
            dataset.shape()?,
            dataset.datatype()?,
            dataset.element_size()?,
        );
        drop((
            dataset.layout()?,
            dataset.filters()?,
            dataset.chunk_shape()?,
            dataset.maxshape()?,
        ));
        self.collect_attributes(path, &dataset.attr_datatypes()?, |attr_name| {
            dataset.attr(attr_name)
        })?;

        let is_vlen_str = matches!(
            &dtype,
            Datatype::VariableLength(VariableLengthType::String(_))
        );
        let has_vlen = contains_variable_length(&dtype);
        let (logical_bytes, content) = if is_vlen_str {
            (None, self.read_vlen_strings(dataset)?)
        } else {
            self.read_dataset_bytes(dataset, &shape, stored_size, has_vlen)?
        };
        if let Some(manifest) = &mut self.manifest {
            manifest.datasets.insert(
                path.to_owned(),
                DatasetEntry {
                    shape,
                    datatype_class: classify_datatype(&dtype),
                    element_size: (!has_vlen).then_some(stored_size),
                    logical_bytes,
                    content,
                },
            );
        }
        Ok(())
    }

    fn read_vlen_strings(&mut self, dataset: &Dataset) -> Result<DatasetContent, Error> {
        let remaining = self
            .limits
            .max_total_bytes
            .saturating_sub(self.summary.bytes_read);
        let cap =
            usize::try_from(self.limits.max_dataset_bytes.min(remaining)).unwrap_or(usize::MAX);
        let opts = VlenStringReadOptions::new()
            .with_max_payload_bytes(cap)
            .with_max_elements(self.limits.max_vlen_elements);
        Ok(match dataset.read_vlen_strings(opts) {
            Ok(values) => {
                let bytes: u64 = values.iter().map(|string| string.len() as u64).sum();
                self.summary.bytes_read = self.summary.bytes_read.saturating_add(bytes);
                let retained = if self.manifest.is_some() {
                    values
                } else {
                    Vec::new()
                };
                DatasetContent::VlenStrings { values: retained }
            }
            Err(Error::Format(
                FormatError::VariableLengthByteLimitExceeded { .. }
                | FormatError::VariableLengthElementLimitExceeded { .. },
            )) => DatasetContent::Skipped {
                reason: SkipReason::ExceedsReadCap,
            },
            Err(error) => return Err(error),
        })
    }

    fn read_dataset_bytes(
        &mut self,
        dataset: &Dataset,
        shape: &[u64],
        stored_size: u64,
        has_vlen: bool,
    ) -> Result<(Option<u64>, DatasetContent), Error> {
        let mut computed = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .and_then(|count| count.checked_mul(stored_size));
        let exceeds = |bytes| {
            bytes > self.limits.max_dataset_bytes
                || self.summary.bytes_read.saturating_add(bytes) > self.limits.max_total_bytes
        };
        if shape.is_empty() && computed.is_some_and(exceeds) {
            match dataset.read_raw_rows(1..1) {
                Ok(_) => {}
                Err(Error::Format(FormatError::RegionOutOfBounds { extent: 0, .. })) => {
                    computed = Some(0);
                }
                Err(error) => return Err(error),
            }
        }
        if has_vlen {
            if computed.is_none_or(|bytes| bytes <= self.limits.max_dataset_bytes) {
                drop(dataset.read_raw()?);
            }
            return Ok((
                None,
                DatasetContent::Skipped {
                    reason: SkipReason::VlenSequence,
                },
            ));
        }
        if computed.is_some_and(exceeds) {
            return Ok((
                computed,
                DatasetContent::Skipped {
                    reason: SkipReason::ExceedsReadCap,
                },
            ));
        }
        let raw = dataset.read_raw()?;
        let len = raw.len() as u64;
        self.summary.bytes_read = self.summary.bytes_read.saturating_add(len);
        let digest = if self.manifest.is_some() {
            manifest::fnv1a_128_hex(&raw)
        } else {
            String::new()
        };
        Ok((Some(len), DatasetContent::Raw { len, digest }))
    }
}

fn convert_attribute_value(
    datatype: &Datatype,
    value: &AttrValue,
) -> Result<AttributeManifestValue, Error> {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "Datatype is non_exhaustive and only primitive numeric and string classes are compared by value"
    )]
    Ok(match datatype {
        Datatype::FixedPoint(fp) if matches!(fp.size().get(), 1 | 2 | 4 | 8) => {
            if fp.signed() {
                value.to_i64s()?.map_or(
                    AttributeManifestValue::Opaque,
                    AttributeManifestValue::Signed,
                )
            } else {
                value.to_u64s()?.map_or(
                    AttributeManifestValue::Opaque,
                    AttributeManifestValue::Unsigned,
                )
            }
        }
        Datatype::FloatingPoint(_) => {
            value
                .to_f64s()?
                .map_or(AttributeManifestValue::Opaque, |floats| {
                    AttributeManifestValue::FloatBits(
                        floats
                            .into_iter()
                            .map(manifest::canonical_f64_bits)
                            .collect(),
                    )
                })
        }
        Datatype::String(_) | Datatype::VariableLength(VariableLengthType::String(_)) => value
            .as_strings()
            .map_or(AttributeManifestValue::Opaque, |strings| {
                AttributeManifestValue::Strings(strings.to_vec())
            }),
        _ => AttributeManifestValue::Opaque,
    })
}

fn classify_datatype(datatype: &Datatype) -> DatatypeClass {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "Datatype is non_exhaustive and unknown future classes map to DatatypeClass::Unknown"
    )]
    match datatype {
        Datatype::FixedPoint(_) => DatatypeClass::FixedPoint,
        Datatype::FloatingPoint(_) => DatatypeClass::FloatingPoint,
        Datatype::Time(_) => DatatypeClass::Time,
        Datatype::String(_) => DatatypeClass::String,
        Datatype::BitField(_) => DatatypeClass::Bitfield,
        Datatype::Opaque(_) => DatatypeClass::Opaque,
        Datatype::Compound(_) => DatatypeClass::Compound,
        Datatype::Reference(_) => DatatypeClass::Reference,
        Datatype::Enumeration(_) => DatatypeClass::Enumeration,
        Datatype::VariableLength(VariableLengthType::String(_)) => DatatypeClass::VlenString,
        Datatype::VariableLength(VariableLengthType::Sequence(_)) => DatatypeClass::Vlen,
        Datatype::Array(_) => DatatypeClass::Array,
        Datatype::Complex(_) => DatatypeClass::Complex,
        _ => DatatypeClass::Unknown,
    }
}

fn contains_variable_length(datatype: &Datatype) -> bool {
    let mut stack = vec![datatype];
    while let Some(current) = stack.pop() {
        #[expect(
            clippy::wildcard_enum_match_arm,
            reason = "Datatype is non_exhaustive and only compound, array, and vlen types can contain vlen"
        )]
        match current {
            Datatype::VariableLength(_) => return true,
            Datatype::Array(array) => stack.push(array.base_type()),
            Datatype::Compound(compound) => {
                stack.extend(compound.members().iter().map(CompoundMember::datatype));
            }
            _ => {}
        }
    }
    false
}

fn join_object_path(parent: &str, child: &str) -> String {
    if parent == "/" {
        format!("/{child}")
    } else {
        format!("{parent}/{child}")
    }
}

#[cfg(test)]
mod tests {
    use alloc::borrow::ToOwned as _;
    use alloc::collections::BTreeSet;

    use hdf5_pure::{AttrValue, FileBuilder};
    use tempfile::TempDir;

    use super::{ProbeLimits, ProbeMode};
    use crate::manifest::{DatasetContent, ProbeReport, SkipReason};

    #[test]
    fn probe_file_truncates_when_limits_are_exceeded() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("bounded.h5");
        let mut builder = FileBuilder::new();
        builder.set_attr("a", AttrValue::I32(1));
        builder.set_attr("b", AttrValue::I32(2));
        builder
            .create_dataset("nums")
            .with_data(&[10i32, 20, 30, 40])
            .with_shape(&[2, 2]);
        let group = builder.create_group("nested");
        group.create_dataset("sub").with_data(&[1.25f32, -0.5]);
        builder.write(&path).unwrap();

        let limits = ProbeLimits {
            max_depth: 0,
            max_attributes_per_object: 1,
            max_dataset_bytes: 8,
            ..ProbeLimits::default()
        };
        let ProbeReport::Ok {
            summary,
            manifest: Some(manifest),
        } = super::probe_file(&path, limits, ProbeMode::WithManifest)
        else {
            panic!("expected ProbeReport::Ok with manifest");
        };
        assert!(summary.truncated && manifest.truncated);
        assert_eq!(manifest.groups, BTreeSet::from(["/".to_owned()]));
        assert_eq!(manifest.attributes["/"].len(), 1);
        assert_eq!(
            manifest.datasets["/nums"].content,
            DatasetContent::Skipped {
                reason: SkipReason::ExceedsReadCap,
            }
        );
    }
}
