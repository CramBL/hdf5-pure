use alloc::borrow::ToOwned as _;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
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
    pub(crate) link_order: ChildLinkOrder,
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
        self.link_order.record_dataset(ChildLinkCounts {
            datasets: self.datasets.len(),
            committed: self.committed.len(),
            groups: self.sub_groups.len(),
        });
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
        self.link_order.record_group(self.sub_groups.len());
        self.sub_groups.push(group);
    }

    pub(crate) fn commit_datatype(&mut self, name: &str, datatype: Datatype) {
        self.link_order.record_committed(ChildLinkCounts {
            datasets: self.datasets.len(),
            committed: self.committed.len(),
            groups: self.sub_groups.len(),
        });
        self.committed.push(CommittedDatatype {
            name: name.to_owned(),
            datatype,
        });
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
}
