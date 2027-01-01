use alloc::borrow::ToOwned as _;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::LinkTarget;
use hdf5_pure_core::SoftLink;
use hdf5_pure_data::__private as data;
use hdf5_pure_format::__private::AttributeMessage;

use super::{
    AttrSpec, AttributeSpecs, ChildLinkCounts, ChildLinkOrder, CommittedDatatype, DatasetBuilder,
    DatasetBuilderExt as _, GroupBuilder, GroupBuilderExt as _,
};
use crate::LinkPhaseChange;
use crate::creation_order::CreationOrder;
use crate::error::FormatError;
use crate::object_path::ObjectTarget;

#[derive(Default)]
pub(crate) struct GroupContents {
    pub(crate) link_phase_change: LinkPhaseChange,
    pub(crate) link_creation_order: CreationOrder,
    pub(crate) datasets: Vec<DatasetBuilder>,
    pub(crate) sub_groups: Vec<GroupBuilder>,
    pub(crate) attrs: AttributeSpecs,
    pub(crate) committed: Vec<CommittedDatatype>,
    pub(crate) extras: Option<Box<GroupLinkExtras>>,
}

impl GroupContents {
    pub(crate) fn set_link_phase_change(&mut self, policy: LinkPhaseChange) {
        self.link_phase_change = policy;
    }

    pub(crate) fn set_link_creation_order(&mut self, order: CreationOrder) {
        self.link_creation_order = order;
    }

    #[expect(
        clippy::unwrap_used,
        reason = "the vector holds the dataset just pushed"
    )]
    pub(crate) fn create_dataset(&mut self, name: &str) -> &mut DatasetBuilder {
        let counts = self.child_counts();
        if self.extras.is_some() || counts.committed > 0 || counts.groups > 0 || counts.symbolic > 0
        {
            self.extras
                .get_or_insert_with(Box::default)
                .link_order
                .record_dataset(counts);
        }
        self.datasets.push(DatasetBuilder::new(name));
        self.datasets.last_mut().unwrap()
    }

    #[expect(clippy::unwrap_used, reason = "the vector holds the group just pushed")]
    pub(crate) fn create_group(&mut self, name: &str) -> &mut GroupBuilder {
        self.add_group(GroupBuilder::new(name));
        self.sub_groups.last_mut().unwrap()
    }

    pub(crate) fn create_group_with(
        &mut self,
        name: &str,
        configure: impl FnOnce(&mut GroupBuilder),
    ) {
        let group = GroupBuilder::build_with(name, configure);
        self.add_group(group);
    }

    pub(crate) fn add_group(&mut self, group: GroupBuilder) {
        let counts = self.child_counts();
        if let Some(extras) = &mut self.extras {
            extras.link_order.record_group(counts);
        }
        self.sub_groups.push(group);
    }

    pub(crate) fn commit_datatype(&mut self, name: &str, datatype: Datatype) {
        let counts = self.child_counts();
        if self.extras.is_some() || counts.groups > 0 || counts.symbolic > 0 {
            self.extras
                .get_or_insert_with(Box::default)
                .link_order
                .record_committed(counts);
        }
        self.committed.push(CommittedDatatype {
            name: name.to_owned(),
            datatype,
        });
    }

    pub(crate) fn create_soft_link(&mut self, name: &str, target: SoftLink) {
        self.push_symbolic_link(name, StagedSymbolicTarget::Soft(target));
    }

    pub(crate) fn create_external_link(&mut self, name: &str, target: ExternalLink) {
        self.push_symbolic_link(name, StagedSymbolicTarget::External(target));
    }

    pub(crate) fn set_attr(&mut self, name: &str, value: AttrValue) {
        self.attrs.insert(name.to_owned(), AttrSpec::Value(value));
    }

    pub(crate) fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) {
        self.attrs
            .insert(name.to_owned(), super::committed_attr_spec(value, path));
    }

    pub(crate) fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) {
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::Verbatim {
                message,
                committed_datatype_target,
            },
        );
    }

    pub(crate) fn set_attr_var_len_verbatim(
        &mut self,
        mut message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError> {
        message.raw_data = data::vl_string_reference_bytes(&strings)?;
        self.attrs.insert(
            message.name.clone(),
            AttrSpec::VerbatimVarLen {
                message,
                strings,
                committed_datatype_target,
            },
        );
        Ok(())
    }

    pub(crate) fn format_debug_fields(&self, debug: &mut fmt::DebugStruct<'_, '_>) {
        debug
            .field("datasets", &self.datasets.len())
            .field("groups", &self.sub_groups.len())
            .field("named_datatypes", &self.committed.len())
            .field("attributes", &self.attrs.len());
    }

    fn push_symbolic_link(&mut self, name: &str, target: StagedSymbolicTarget) {
        let extras = self.extras.get_or_insert_with(Box::default);
        extras
            .link_order
            .record_symbolic(extras.symbolic_links.len());
        extras.symbolic_links.push(StagedSymbolicLink {
            name: name.to_owned(),
            target,
        });
    }

    fn child_counts(&self) -> ChildLinkCounts {
        ChildLinkCounts {
            datasets: self.datasets.len(),
            committed: self.committed.len(),
            groups: self.sub_groups.len(),
            symbolic: self
                .extras
                .as_deref()
                .map_or(0, |extras| extras.symbolic_links.len()),
        }
    }
}

#[derive(Default)]
pub(crate) struct GroupLinkExtras {
    pub(crate) link_order: ChildLinkOrder,
    pub(crate) symbolic_links: Vec<StagedSymbolicLink>,
}

pub(crate) struct StagedSymbolicLink {
    pub(crate) name: String,
    pub(crate) target: StagedSymbolicTarget,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum StagedSymbolicTarget {
    External(ExternalLink),
    Soft(SoftLink),
}

impl StagedSymbolicTarget {
    pub(crate) fn to_link_target(&self) -> LinkTarget {
        match self {
            Self::External(link) => LinkTarget::External(link.clone()),
            Self::Soft(link) => LinkTarget::Soft(link.clone()),
        }
    }
}
