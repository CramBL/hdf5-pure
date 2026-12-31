use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::{NonZeroU64, NonZeroUsize};

use hdf5_pure_core::{CharacterSet, Datatype, FormatError, LengthWidth};
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use rstest::rstest;

use crate::chunked_write::StorageAllocation;
use crate::dataset_request::{PreparedDataset, PreparedElements, PreparedStorage};
use crate::type_builders::test_util::UnreadProvider;
use crate::type_builders::{
    self, ContiguousProductionPlan, DatasetBuilder, DatasetBuilderExt as _, DatasetContents,
};

#[rstest]
fn the_first_storage_call_sets_the_contents(
    #[values(false, true)] datatype_first: bool,
    #[values(
        StagingCall::Declaration,
        StagingCall::ElementData,
        StagingCall::EncodedChunks,
        StagingCall::Producer
    )]
    call: StagingCall,
) {
    let mut builder = DatasetBuilder::new("values");
    if datatype_first {
        #[expect(
            deprecated,
            reason = "verifies deprecated DatasetBuilder::with_dtype before a storage call"
        )]
        builder.with_dtype(Datatype::f64());
    }
    call.stage(&mut builder);
    assert_eq!(staged_call(builder), Ok(call));
}

#[rstest]
#[case::declaration(StagingCall::InvalidDeclaration, DECLARATION_ERROR)]
#[case::element_data(StagingCall::InvalidElementData, ELEMENT_DATA_ERROR)]
#[case::producer(StagingCall::InvalidProducer, PRODUCER_ERROR)]
fn an_invalid_call_reports_its_error(
    #[case] call: StagingCall,
    #[case] expected: FormatError,
    #[values(false, true)] datatype_first: bool,
) {
    let mut builder = DatasetBuilder::new("values");
    if datatype_first {
        #[expect(
            deprecated,
            reason = "verifies deprecated DatasetBuilder::with_dtype before a storage call"
        )]
        builder.with_dtype(Datatype::f64());
    }
    call.stage(&mut builder);
    assert_eq!(staged_call(builder), Err(expected));
}

#[rstest]
#[case::data_after_data(
    StagingCall::ElementData,
    StagingCall::ElementData,
    Ok(StagingCall::ElementData)
)]
#[case::data_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::ElementData,
    Ok(StagingCall::ElementData)
)]
#[case::invalid_data_after_data(
    StagingCall::ElementData,
    StagingCall::InvalidElementData,
    Err(ELEMENT_DATA_ERROR)
)]
#[case::declaration_after_declaration(
    StagingCall::Declaration,
    StagingCall::Declaration,
    Ok(StagingCall::Declaration)
)]
#[case::declaration_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::Declaration,
    Ok(StagingCall::Declaration)
)]
#[case::invalid_declaration_after_declaration(
    StagingCall::Declaration,
    StagingCall::InvalidDeclaration,
    Err(DECLARATION_ERROR)
)]
#[case::invalid_declaration_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::InvalidDeclaration,
    Err(DECLARATION_ERROR)
)]
fn element_data_and_declarations_replace_contents_of_their_own_kind(
    #[case] first: StagingCall,
    #[case] second: StagingCall,
    #[case] expected: Result<StagingCall, FormatError>,
) {
    let mut builder = DatasetBuilder::new("values");
    first.stage(&mut builder);
    second.stage(&mut builder);
    assert_eq!(staged_call(builder), expected);
}

#[test]
fn invalid_element_data_replaces_the_error_of_earlier_element_data() {
    let mut builder = DatasetBuilder::new("values");
    builder.with_data::<[u8; 0]>(&[[]]);
    StagingCall::InvalidElementData.stage(&mut builder);
    assert_eq!(staged_call(builder), Err(ELEMENT_DATA_ERROR));
}

#[rstest]
#[case::declaration_after_data(StagingCall::ElementData, StagingCall::Declaration)]
#[case::chunks_after_data(StagingCall::ElementData, StagingCall::EncodedChunks)]
#[case::producer_after_data(StagingCall::ElementData, StagingCall::Producer)]
#[case::invalid_producer_after_data(StagingCall::ElementData, StagingCall::InvalidProducer)]
#[case::data_after_declaration(StagingCall::Declaration, StagingCall::ElementData)]
#[case::chunks_after_declaration(StagingCall::Declaration, StagingCall::EncodedChunks)]
#[case::producer_after_declaration(StagingCall::Declaration, StagingCall::Producer)]
#[case::invalid_producer_after_declaration(StagingCall::Declaration, StagingCall::InvalidProducer)]
#[case::declaration_after_chunks(StagingCall::EncodedChunks, StagingCall::Declaration)]
#[case::data_after_chunks(StagingCall::EncodedChunks, StagingCall::ElementData)]
#[case::chunks_after_chunks(StagingCall::EncodedChunks, StagingCall::EncodedChunks)]
#[case::producer_after_chunks(StagingCall::EncodedChunks, StagingCall::Producer)]
#[case::invalid_producer_after_chunks(StagingCall::EncodedChunks, StagingCall::InvalidProducer)]
#[case::declaration_after_producer(StagingCall::Producer, StagingCall::Declaration)]
#[case::data_after_producer(StagingCall::Producer, StagingCall::ElementData)]
#[case::chunks_after_producer(StagingCall::Producer, StagingCall::EncodedChunks)]
#[case::producer_after_producer(StagingCall::Producer, StagingCall::Producer)]
#[case::invalid_producer_after_producer(StagingCall::Producer, StagingCall::InvalidProducer)]
fn valid_calls_conflict_across_kinds_and_between_encoded_chunks(
    #[case] first: StagingCall,
    #[case] second: StagingCall,
) {
    let mut builder = DatasetBuilder::new("values");
    first.stage(&mut builder);
    second.stage(&mut builder);
    assert_eq!(
        staged_call(builder),
        Err(FormatError::ConflictingDatasetStorage)
    );
}

#[rstest]
#[case::invalid_declaration_after_data(
    StagingCall::ElementData,
    StagingCall::InvalidDeclaration,
    DECLARATION_ERROR
)]
#[case::invalid_data_after_declaration(
    StagingCall::Declaration,
    StagingCall::InvalidElementData,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_declaration_after_chunks(
    StagingCall::EncodedChunks,
    StagingCall::InvalidDeclaration,
    DECLARATION_ERROR
)]
#[case::invalid_data_after_chunks(
    StagingCall::EncodedChunks,
    StagingCall::InvalidElementData,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_declaration_after_producer(
    StagingCall::Producer,
    StagingCall::InvalidDeclaration,
    DECLARATION_ERROR
)]
#[case::invalid_data_after_producer(
    StagingCall::Producer,
    StagingCall::InvalidElementData,
    ELEMENT_DATA_ERROR
)]
#[case::declaration_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::Declaration,
    ELEMENT_DATA_ERROR
)]
#[case::chunks_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::EncodedChunks,
    ELEMENT_DATA_ERROR
)]
#[case::producer_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::Producer,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_producer_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::InvalidProducer,
    ELEMENT_DATA_ERROR
)]
#[case::data_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::ElementData,
    DECLARATION_ERROR
)]
#[case::chunks_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::EncodedChunks,
    DECLARATION_ERROR
)]
#[case::producer_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::Producer,
    DECLARATION_ERROR
)]
#[case::invalid_producer_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::InvalidProducer,
    DECLARATION_ERROR
)]
#[case::invalid_declaration_after_invalid_data(
    StagingCall::InvalidElementData,
    StagingCall::InvalidDeclaration,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_data_after_invalid_declaration(
    StagingCall::InvalidDeclaration,
    StagingCall::InvalidElementData,
    DECLARATION_ERROR
)]
#[case::declaration_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::Declaration,
    PRODUCER_ERROR
)]
#[case::data_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::ElementData,
    PRODUCER_ERROR
)]
#[case::chunks_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::EncodedChunks,
    PRODUCER_ERROR
)]
#[case::producer_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::Producer,
    PRODUCER_ERROR
)]
#[case::invalid_declaration_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::InvalidDeclaration,
    PRODUCER_ERROR
)]
#[case::invalid_data_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::InvalidElementData,
    PRODUCER_ERROR
)]
#[case::invalid_producer_after_invalid_producer(
    StagingCall::InvalidProducer,
    StagingCall::InvalidProducer,
    PRODUCER_ERROR
)]
fn calls_of_other_kinds_report_the_first_error_of_an_invalid_call(
    #[case] first: StagingCall,
    #[case] second: StagingCall,
    #[case] expected: FormatError,
) {
    let mut builder = DatasetBuilder::new("values");
    first.stage(&mut builder);
    second.stage(&mut builder);
    assert_eq!(staged_call(builder), Err(expected));
}

#[rstest]
#[case::conflict(
    StagingCall::ElementData,
    StagingCall::Declaration,
    FormatError::ConflictingDatasetStorage
)]
#[case::invalid_declaration(
    StagingCall::ElementData,
    StagingCall::InvalidDeclaration,
    DECLARATION_ERROR
)]
#[case::invalid_element_data(
    StagingCall::Declaration,
    StagingCall::InvalidElementData,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_element_data_after_producer(
    StagingCall::Producer,
    StagingCall::InvalidElementData,
    ELEMENT_DATA_ERROR
)]
#[case::producer_after_invalid_element_data(
    StagingCall::InvalidElementData,
    StagingCall::Producer,
    ELEMENT_DATA_ERROR
)]
#[case::invalid_producer(StagingCall::InvalidProducer, StagingCall::ElementData, PRODUCER_ERROR)]
#[case::two_invalid_calls(
    StagingCall::InvalidElementData,
    StagingCall::InvalidDeclaration,
    ELEMENT_DATA_ERROR
)]
fn the_error_of_two_kinds_of_calls_remains_after_a_later_call(
    #[case] first: StagingCall,
    #[case] second: StagingCall,
    #[case] expected: FormatError,
    #[values(
        StagingCall::Declaration,
        StagingCall::InvalidDeclaration,
        StagingCall::ElementData,
        StagingCall::InvalidElementData,
        StagingCall::EncodedChunks,
        StagingCall::Producer,
        StagingCall::InvalidProducer
    )]
    third: StagingCall,
    #[values(false, true)] sets_datatype: bool,
) {
    let mut builder = DatasetBuilder::new("values");
    first.stage(&mut builder);
    second.stage(&mut builder);
    if sets_datatype {
        #[expect(
            deprecated,
            reason = "verifies deprecated DatasetBuilder::with_dtype after conflicting calls"
        )]
        builder.with_dtype(Datatype::u8());
    }
    third.stage(&mut builder);
    assert_eq!(staged_call(builder), Err(expected));
}

#[test]
fn a_conflict_is_reported_after_an_unsuitable_string_datatype() {
    let mut builder = DatasetBuilder::new("values");
    builder.with_vlen_strings(&["a"]);
    StagingCall::Declaration.stage(&mut builder);
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after conflicting calls"
    )]
    builder.with_dtype(Datatype::u8());
    assert_eq!(
        staged_call(builder),
        Err(FormatError::ConflictingDatasetStorage)
    );
}

#[test]
fn a_rejected_string_datatype_is_reported_after_a_declaration() {
    let mut builder = DatasetBuilder::new("values");
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
    )]
    builder.with_vlen_strings(&["a"]).with_dtype(Datatype::u8());
    StagingCall::Declaration.stage(&mut builder);
    assert_eq!(
        staged_call(builder),
        Err(FormatError::DatasetVariableLengthDatatypeMismatch {
            datatype: Box::new(Datatype::u8())
        })
    );
}

#[rstest]
#[case::declaration(StagingCall::Declaration, Ok(StagingCall::Declaration))]
#[case::invalid_declaration(StagingCall::InvalidDeclaration, Err(DECLARATION_ERROR))]
#[case::element_data(StagingCall::ElementData, Ok(StagingCall::ElementData))]
#[case::invalid_element_data(StagingCall::InvalidElementData, Err(ELEMENT_DATA_ERROR))]
#[case::encoded_chunks(StagingCall::EncodedChunks, Ok(StagingCall::EncodedChunks))]
#[case::producer(StagingCall::Producer, Ok(StagingCall::Producer))]
#[case::invalid_producer(StagingCall::InvalidProducer, Err(PRODUCER_ERROR))]
fn a_rejected_planned_producer_leaves_the_contents_unchanged(
    #[case] first: StagingCall,
    #[case] expected: Result<StagingCall, FormatError>,
) {
    let mut builder = DatasetBuilder::new("values");
    first.stage(&mut builder);
    let plan = ContiguousProductionPlan::new(Datatype::u8(), &[1], NonZeroU64::MIN).unwrap();
    assert_eq!(
        builder
            .with_planned_data_producer(plan, Box::new(UnreadProvider))
            .map(|_| ()),
        Err(FormatError::ConflictingDatasetStorage)
    );
    assert_eq!(staged_call(builder), expected);
}

#[test]
fn a_producer_after_a_conflict_is_rejected() {
    let mut builder = DatasetBuilder::new("values");
    StagingCall::ElementData.stage(&mut builder);
    StagingCall::Declaration.stage(&mut builder);
    StagingCall::Producer.stage(&mut builder);
    assert_eq!(
        staged_call(builder),
        Err(FormatError::ConflictingDatasetStorage)
    );
}

#[test]
fn a_datatype_and_an_empty_shape_prepare_an_empty_element_buffer() {
    let mut builder = DatasetBuilder::new("values");
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype with an empty shape"
    )]
    builder.with_dtype(Datatype::u8()).with_shape(&[0]);
    let storage = PreparedDataset::parse(LengthWidth::Eight, builder)
        .unwrap()
        .into_whole_file()
        .unwrap()
        .storage;
    assert_eq!(storage.allocation(), StorageAllocation::Allocated);
    assert_eq!(storage.element_buffer(), Some(&Vec::new()));
    assert!(storage.elements_resolved());
}

#[test]
fn a_datatype_after_a_declaration_replaces_the_declared_datatype() {
    let mut builder = DatasetBuilder::new("values");
    StagingCall::Declaration.stage(&mut builder);
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after a declaration"
    )]
    builder.with_dtype(Datatype::u16());
    assert_eq!(builder.staged_datatype(), Some(&Datatype::u16()));
    assert_eq!(staged_call(builder), Ok(StagingCall::Declaration));
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StagingCall {
    Declaration,
    ElementData,
    EncodedChunks,
    InvalidDeclaration,
    InvalidElementData,
    InvalidProducer,
    Producer,
}

impl StagingCall {
    fn stage(self, builder: &mut DatasetBuilder) {
        match self {
            Self::Declaration => builder.with_unallocated_storage(Datatype::u8(), &[1]),
            Self::ElementData => builder.with_data::<u8>(&[7]),
            Self::EncodedChunks => builder.with_raw_chunks_lazy(
                Datatype::u8(),
                &[1],
                None,
                &[1],
                NonZeroUsize::MIN,
                ChunkedLayoutFlags::new(0),
                None,
                Vec::new(),
                Box::new(UnreadProvider),
            ),
            Self::InvalidDeclaration => builder.with_unallocated_storage_for::<[u8; 0]>(&[1]),
            Self::InvalidElementData => builder.with_array_data(Datatype::u8(), &[], Vec::new(), 1),
            Self::InvalidProducer => builder.with_data_producer(
                type_builders::make_vlen_string_type(CharacterSet::Utf8),
                &[1],
                NonZeroU64::MIN,
                Box::new(UnreadProvider),
            ),
            Self::Producer => builder.with_data_producer(
                Datatype::u8(),
                &[1],
                NonZeroU64::MIN,
                Box::new(UnreadProvider),
            ),
        };
    }
}

pub(super) fn staged_elements(builder: &DatasetBuilder) -> &PreparedElements {
    let Some(DatasetContents::Staged {
        storage: PreparedStorage::Elements(elements),
        ..
    }) = &builder.contents
    else {
        panic!("expected staged elements");
    };
    elements
}

fn staged_call(builder: DatasetBuilder) -> Result<StagingCall, FormatError> {
    let dataset = PreparedDataset::parse(LengthWidth::Eight, builder)?.into_whole_file()?;
    Ok(match dataset.storage {
        PreparedStorage::Chunks(_) => StagingCall::EncodedChunks,
        PreparedStorage::Elements(PreparedElements::Bytes(_)) => StagingCall::ElementData,
        PreparedStorage::Elements(PreparedElements::Unallocated) => StagingCall::Declaration,
        PreparedStorage::Produced(_) => StagingCall::Producer,
    })
}

const DECLARATION_ERROR: FormatError = FormatError::ZeroSizedDatatype { class: 10 };

const ELEMENT_DATA_ERROR: FormatError = FormatError::InvalidArrayRank { rank: 0 };

const PRODUCER_ERROR: FormatError = FormatError::DatasetProducerDatatypeUnsupported;
