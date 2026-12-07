//! Checked contiguous dataset data producers and block emission.

use alloc::boxed::Box;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use core::num::{NonZeroU64, NonZeroUsize};
use core::panic::AssertUnwindSafe;

#[cfg(feature = "std")]
use crate::chunked_write::StorageAllocation;
use crate::chunked_write::{ByteSink, ChunkProvider};
#[cfg(feature = "std")]
use crate::convert::Narrow;
#[cfg(feature = "std")]
use crate::datatype::Datatype;
use crate::error::FormatError;
use crate::file_emission::EmissionError;
#[cfg(feature = "std")]
use crate::file_writer::{MAX_DATASET_RANK, UNLIMITED_DIMENSION};
#[cfg(feature = "std")]
use crate::width::OffsetWidth;

#[cfg(feature = "std")]
use super::DatasetBuilder;

/// Supplies raw element bytes for a contiguous dataset on demand, one block at a time.
///
/// Pass an implementation to [`DatasetBuilder::with_data_producer`] to stream a contiguous
/// dataset without buffering all of its elements in memory. Paired with
/// [`FileBuilder::finish_to`](crate::FileBuilder::finish_to) or
/// [`FileBuilder::write`](crate::FileBuilder::write), the writer emits the dataset in bounded
/// memory.
///
/// The writer plans file layout from the dataset's datatype and shape alone and invokes
/// [`block_bytes`](Self::block_bytes) only during file emission, once per block in ascending
/// index order. For an empty dataset, the writer never calls `block_bytes`.
#[cfg(feature = "std")]
pub trait DatasetDataProducer: Send + Sync {
    /// Appends the raw element bytes for `block` to `out`.
    ///
    /// The writer clears `out` before each call and reuses the same buffer across blocks.
    /// Implementations must append [`block.byte_len()`](DatasetBlock::byte_len) bytes in
    /// row-major (C) order, encoded for the dataset's declared [`Datatype`]. If the appended byte
    /// count differs, the writer rejects the block with [`FormatError::DataSizeMismatch`] and
    /// stops emission.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the producer cannot supply the block, which stops file
    /// emission.
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError>;
}

/// Coordinates and byte size of one block requested from a [`DatasetDataProducer`].
///
/// The writer passes a `DatasetBlock` to [`DatasetDataProducer::block_bytes`] for each block in
/// ascending index order.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DatasetBlock {
    index: usize,
    first_element: u64,
    element_count: u64,
    element_size: usize,
    byte_len: usize,
}

#[cfg(feature = "std")]
impl DatasetBlock {
    /// Returns the zero-based index of this block.
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Returns the zero-based linear index of the first element in this block.
    pub const fn first_element(&self) -> u64 {
        self.first_element
    }

    /// Returns the number of elements in this block.
    ///
    /// The final block may contain fewer elements than earlier blocks.
    pub const fn element_count(&self) -> u64 {
        self.element_count
    }

    /// Returns the stored size in bytes of one element.
    pub const fn element_size(&self) -> usize {
        self.element_size
    }

    /// Returns the exact number of bytes to append for this block.
    ///
    /// This equals the product of [`element_count`](Self::element_count) and
    /// [`element_size`](Self::element_size).
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

#[cfg(feature = "std")]
impl DatasetBuilder {
    /// Stages a contiguous dataset whose raw element bytes are generated on demand by `producer`.
    ///
    /// Sets the dataset's `datatype` and `shape` and partitions the linear element sequence into
    /// blocks of up to `block_elements` elements. During file emission, the writer invokes
    /// [`DatasetDataProducer::block_bytes`] once per block in ascending index order and writes
    /// the returned bytes directly into the dataset's contiguous storage region. The resulting
    /// file is byte-for-byte identical to staging the same elements in memory.
    ///
    /// Do not change the dataset's datatype or shape or configure chunking, filters, a maximum
    /// shape, or an element checksum after staging a producer. File finalization rejects those
    /// combinations before opening the output sink or invoking `producer`.
    ///
    /// # Errors
    ///
    /// - Returns [`FormatError::ConflictingDatasetStorage`] if element data, raw chunks, another
    ///   producer, variable-length string staging, reference targets, or unallocated storage is
    ///   already configured on this builder.
    /// - Returns [`FormatError::DatasetProducerRequiresContiguousStorage`] if chunking, filters,
    ///   partial-edge filtering, or a maximum shape is configured.
    /// - Returns [`FormatError::DatasetProducerProvenanceUnsupported`] if an element checksum is
    ///   configured.
    /// - Returns [`FormatError::DatasetProducerDatatypeUnsupported`] if `datatype` contains a
    ///   variable-length or reference element at any depth.
    /// - Returns [`FormatError::ZeroSizedDatatype`] or another datatype size error if `datatype`
    ///   has an invalid stored size.
    /// - Returns [`FormatError::DatasetRankUnsupported`] if `shape` exceeds the supported maximum
    ///   rank, or [`FormatError::DatasetDimensionUnlimited`] if `shape` contains [`u64::MAX`].
    /// - Returns [`FormatError::DatasetSizeOverflow`] if the dataset extent or a block's byte
    ///   length overflows `u64`, or [`FormatError::ValueTooLargeForPlatform`] if the
    ///   element size, block count, or block byte length exceeds `usize::MAX`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroU64;
    ///
    /// use hdf5_pure::{
    ///     DatasetBlock, DatasetDataProducer, File, FileBuilder, FormatError, make_i32_type,
    /// };
    ///
    /// struct SequenceProducer;
    ///
    /// impl DatasetDataProducer for SequenceProducer {
    ///     fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
    ///         let start = block.first_element();
    ///         for offset in 0..block.element_count() {
    ///             let value = (start + offset) as i32;
    ///             out.extend_from_slice(&value.to_le_bytes());
    ///         }
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("values").with_data_producer(
    ///     make_i32_type(),
    ///     &[5],
    ///     NonZeroU64::new(2).unwrap(),
    ///     Box::new(SequenceProducer),
    /// )?;
    ///
    /// let mut bytes = Vec::new();
    /// builder.finish_to(&mut bytes)?;
    /// let file = File::from_bytes(bytes)?;
    /// assert_eq!(file.dataset("values")?.read_i32()?, [0, 1, 2, 3, 4]);
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    pub fn with_data_producer(
        &mut self,
        datatype: Datatype,
        shape: &[u64],
        block_elements: NonZeroU64,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&mut Self, FormatError> {
        if self.data.is_some()
            || self.raw_chunks.is_some()
            || self.produced.is_some()
            || self.allocation == StorageAllocation::Unallocated
            || self.vl_string_staging.is_some()
            || self.reference_targets.is_some()
        {
            return Err(FormatError::ConflictingDatasetStorage);
        }
        if self.chunk_options.is_chunked()
            || self.chunk_options.partial_edge_filtering.is_some()
            || self.maxshape.is_some()
        {
            return Err(FormatError::DatasetProducerRequiresContiguousStorage);
        }
        #[cfg(feature = "provenance")]
        if self.provenance.is_some() {
            return Err(FormatError::DatasetProducerProvenanceUnsupported);
        }
        let plan = ContiguousProductionPlan::new(datatype, shape, block_elements)?;
        self.datatype = Some(plan.datatype().clone());
        self.shape = Some(plan.shape().to_vec());
        self.produced = Some(ProducedPayload::planned(plan, producer));
        Ok(self)
    }
}

/// Precomputed block geometry for a producer-backed contiguous dataset.
#[cfg(feature = "std")]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ContiguousProductionPlan {
    datatype: Datatype,
    shape: Vec<u64>,
    element_size: NonZeroUsize,
    total_bytes: u64,
    block_count: usize,
    block_elements: u64,
    last_block_elements: u64,
    block_bytes: usize,
    last_block_bytes: usize,
}

#[cfg(feature = "std")]
impl ContiguousProductionPlan {
    pub(crate) fn new(
        datatype: Datatype,
        shape: &[u64],
        block_elements: NonZeroU64,
    ) -> Result<Self, FormatError> {
        if hdf5_pure_format::__private::datatype_holds_file_address(&datatype) {
            return Err(FormatError::DatasetProducerDatatypeUnsupported);
        }
        let element_size =
            hdf5_pure_format::__private::stored_element_size_usize(&datatype, OffsetWidth::Eight)?;
        if shape.len() > usize::from(MAX_DATASET_RANK) {
            return Err(FormatError::DatasetRankUnsupported {
                rank: shape.len(),
                maximum: MAX_DATASET_RANK,
            });
        }
        if let Some(dimension) = shape.iter().position(|&size| size == UNLIMITED_DIMENSION) {
            return Err(FormatError::DatasetDimensionUnlimited { dimension });
        }
        let element_size_u64 = element_size.get().to_u64();
        let (total_elements, total_bytes) = if shape.contains(&0) {
            (0, 0)
        } else {
            let mut total_elements = 1u64;
            let mut total_bytes = element_size_u64;
            for &dimension in shape {
                total_bytes =
                    total_bytes
                        .checked_mul(dimension)
                        .ok_or(FormatError::DatasetSizeOverflow {
                            size: total_bytes,
                            dimension,
                        })?;
                total_elements *= dimension;
            }
            (total_elements, total_bytes)
        };
        let (
            block_count,
            effective_block_elements,
            last_block_elements,
            block_bytes,
            last_block_bytes,
        ) = if total_elements == 0 {
            (0, 0, 0, 0, 0)
        } else {
            let effective_block_elements = block_elements.get().min(total_elements);
            let block_count = total_elements.div_ceil(effective_block_elements);
            let block_count = block_count.narrow::<usize>()?;
            let last_block_elements =
                total_elements - (block_count.to_u64() - 1) * effective_block_elements;
            let block_bytes = effective_block_elements
                .checked_mul(element_size_u64)
                .ok_or(FormatError::DatasetSizeOverflow {
                    size: element_size_u64,
                    dimension: effective_block_elements,
                })?
                .narrow::<usize>()?;
            let last_block_bytes = last_block_elements
                .checked_mul(element_size_u64)
                .ok_or(FormatError::DatasetSizeOverflow {
                    size: element_size_u64,
                    dimension: last_block_elements,
                })?
                .narrow::<usize>()?;
            (
                block_count,
                effective_block_elements,
                last_block_elements,
                block_bytes,
                last_block_bytes,
            )
        };
        Ok(Self {
            datatype,
            shape: shape.to_vec(),
            element_size,
            total_bytes,
            block_count,
            block_elements: effective_block_elements,
            last_block_elements,
            block_bytes,
            last_block_bytes,
        })
    }

    pub(crate) fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    pub(crate) fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub(crate) fn block_count(&self) -> usize {
        self.block_count
    }

    pub(crate) fn block(&self, index: usize) -> Option<DatasetBlock> {
        if index >= self.block_count {
            return None;
        }
        let (element_count, byte_len) = if index == self.block_count - 1 {
            (self.last_block_elements, self.last_block_bytes)
        } else {
            (self.block_elements, self.block_bytes)
        };
        Some(DatasetBlock {
            index,
            first_element: self.block_elements * index.to_u64(),
            element_count,
            element_size: self.element_size.get(),
            byte_len,
        })
    }
}

/// Staged producer payload for a contiguous dataset whose element bytes are emitted on demand.
pub(crate) struct ProducedPayload {
    source: ProducedSource,
}

impl ProducedPayload {
    pub(crate) fn raw_blocks(
        total_bytes: u64,
        block_bytes: u64,
        provider: Box<dyn ChunkProvider>,
    ) -> Self {
        Self {
            source: ProducedSource::RawBlocks {
                total_bytes,
                block_bytes,
                provider: AssertUnwindSafe(provider),
            },
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn planned(
        plan: ContiguousProductionPlan,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Self {
        Self {
            source: ProducedSource::Planned {
                plan: Box::new(plan),
                producer: AssertUnwindSafe(producer),
            },
        }
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        match &self.source {
            ProducedSource::RawBlocks { total_bytes, .. } => *total_bytes,
            #[cfg(feature = "std")]
            ProducedSource::Planned { plan, .. } => plan.total_bytes(),
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn plan(&self) -> Option<&ContiguousProductionPlan> {
        match &self.source {
            ProducedSource::RawBlocks { .. } => None,
            ProducedSource::Planned { plan, .. } => Some(plan),
        }
    }

    pub(crate) fn emit<S: ByteSink>(&self, sink: &mut S) -> Result<(), EmissionError<S::Error>> {
        match &self.source {
            ProducedSource::RawBlocks {
                total_bytes,
                block_bytes,
                provider,
            } => emit_raw_blocks(sink, provider.0.as_ref(), *total_bytes, *block_bytes),
            #[cfg(feature = "std")]
            ProducedSource::Planned { plan, producer } => {
                emit_planned_data(sink, plan, producer.0.as_ref())
            }
        }
    }
}

enum ProducedSource {
    #[cfg(feature = "std")]
    Planned {
        plan: Box<ContiguousProductionPlan>,
        producer: AssertUnwindSafe<Box<dyn DatasetDataProducer>>,
    },
    RawBlocks {
        total_bytes: u64,
        block_bytes: u64,
        provider: AssertUnwindSafe<Box<dyn ChunkProvider>>,
    },
}

/// Writes a contiguous region from a raw-block [`ChunkProvider`] using one reusable buffer.
fn emit_raw_blocks<S: ByteSink>(
    sink: &mut S,
    provider: &dyn ChunkProvider,
    total_bytes: u64,
    block_bytes: u64,
) -> Result<(), EmissionError<S::Error>> {
    if block_bytes == 0 && total_bytes > 0 {
        return Err(FormatError::SerializationError(
            "a produced dataset declared a zero-length block".into(),
        )
        .into());
    }
    let mut block = Vec::new();
    let mut written = 0u64;
    let mut index = 0usize;
    while written < total_bytes {
        let expected = block_bytes.min(total_bytes - written);
        block.clear();
        provider.chunk_bytes(index, &mut block)?;
        if block.len() as u64 != expected {
            return Err(FormatError::SerializationError(
                "a produced dataset's block does not match its planned size".into(),
            )
            .into());
        }
        sink.put(&block).map_err(EmissionError::Sink)?;
        written += expected;
        index += 1;
    }
    Ok(())
}

/// Writes a contiguous dataset from a [`DatasetDataProducer`] using one reusable buffer.
#[cfg(feature = "std")]
fn emit_planned_data<S: ByteSink>(
    sink: &mut S,
    plan: &ContiguousProductionPlan,
    producer: &dyn DatasetDataProducer,
) -> Result<(), EmissionError<S::Error>> {
    let mut buffer = Vec::new();
    for index in 0..plan.block_count() {
        let block = plan.block(index).ok_or_else(|| {
            FormatError::Internal("a planned dataset block index is out of bounds".into())
        })?;
        buffer.clear();
        producer.block_bytes(block, &mut buffer)?;
        if buffer.len() != block.byte_len() {
            return Err(FormatError::DataSizeMismatch {
                expected: block.byte_len(),
                actual: buffer.len(),
            }
            .into());
        }
        sink.put(&buffer).map_err(EmissionError::Sink)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "std")]
    use core::num::NonZeroU64;

    #[cfg(feature = "std")]
    use crate::VariableLengthType;
    #[cfg(feature = "std")]
    use crate::datatype::{CharacterSet, Datatype, ReferenceType, StringPadding};
    #[cfg(feature = "std")]
    use crate::error::FormatError;
    #[cfg(feature = "std")]
    use crate::file_writer::{MAX_DATASET_RANK, UNLIMITED_DIMENSION};
    #[cfg(feature = "std")]
    use crate::type_builders::{self, CompoundTypeBuilder};

    #[cfg(feature = "std")]
    use super::ContiguousProductionPlan;

    #[cfg(feature = "std")]
    #[test]
    fn plan_derives_empty_scalar_exact_and_partial_final_blocks() {
        let empty = ContiguousProductionPlan::new(
            type_builders::make_f64_type(),
            &[4, 0],
            NonZeroU64::new(3).unwrap(),
        )
        .unwrap();
        assert_eq!(empty.total_bytes(), 0);
        assert_eq!(empty.block_count(), 0);
        assert_eq!(empty.block(0), None);

        let scalar = ContiguousProductionPlan::new(
            type_builders::make_i32_type(),
            &[],
            NonZeroU64::new(8).unwrap(),
        )
        .unwrap();
        assert_eq!(scalar.total_bytes(), 4);
        assert_eq!(scalar.block_count(), 1);
        let block = scalar.block(0).unwrap();
        assert_eq!(block.index(), 0);
        assert_eq!(block.first_element(), 0);
        assert_eq!(block.element_count(), 1);
        assert_eq!(block.element_size(), 4);
        assert_eq!(block.byte_len(), 4);
        assert_eq!(scalar.block(1), None);

        let exact = ContiguousProductionPlan::new(
            type_builders::make_i32_type(),
            &[2, 3],
            NonZeroU64::new(2).unwrap(),
        )
        .unwrap();
        assert_eq!(exact.total_bytes(), 24);
        assert_eq!(exact.block_count(), 3);
        for index in 0..3 {
            let block = exact.block(index).unwrap();
            assert_eq!(block.index(), index);
            assert_eq!(block.first_element(), (index * 2) as u64);
            assert_eq!(block.element_count(), 2);
            assert_eq!(block.element_size(), 4);
            assert_eq!(block.byte_len(), 8);
        }
        assert_eq!(exact.block(3), None);

        let partial = ContiguousProductionPlan::new(
            type_builders::make_f64_type(),
            &[7],
            NonZeroU64::new(3).unwrap(),
        )
        .unwrap();
        assert_eq!(partial.total_bytes(), 56);
        assert_eq!(partial.block_count(), 3);
        assert_eq!(partial.block(0).unwrap().first_element(), 0);
        assert_eq!(partial.block(0).unwrap().element_count(), 3);
        assert_eq!(partial.block(0).unwrap().byte_len(), 24);
        assert_eq!(partial.block(1).unwrap().first_element(), 3);
        assert_eq!(partial.block(1).unwrap().element_count(), 3);
        assert_eq!(partial.block(1).unwrap().byte_len(), 24);
        assert_eq!(partial.block(2).unwrap().first_element(), 6);
        assert_eq!(partial.block(2).unwrap().element_count(), 1);
        assert_eq!(partial.block(2).unwrap().byte_len(), 8);
        assert_eq!(partial.block(3), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn plan_rejects_variable_length_and_reference_datatypes_at_any_depth() {
        let vl_string = type_builders::make_vlen_string_type(CharacterSet::Utf8);
        let vl_seq =
            Datatype::VariableLength(VariableLengthType::sequence(type_builders::make_i32_type()));
        let obj_ref = type_builders::make_object_reference_type();
        let region_ref = Datatype::Reference {
            size: 12,
            ref_type: ReferenceType::DatasetRegion,
        };
        let compound_vl = CompoundTypeBuilder::new()
            .i32_field("id")
            .field("label", vl_string.clone())
            .build()
            .unwrap();
        let compound_ref = CompoundTypeBuilder::new()
            .i32_field("id")
            .field("target", obj_ref.clone())
            .build()
            .unwrap();
        let array_of_compound_vl = Datatype::Array {
            base_type: Box::new(compound_vl.clone()),
            dimensions: vec![2],
        };
        let array_of_ref = Datatype::Array {
            base_type: Box::new(region_ref.clone()),
            dimensions: vec![3],
        };

        for datatype in [
            vl_string,
            vl_seq,
            obj_ref,
            region_ref,
            compound_vl,
            compound_ref,
            array_of_compound_vl,
            array_of_ref,
        ] {
            assert_eq!(
                ContiguousProductionPlan::new(datatype, &[4], NonZeroU64::new(2).unwrap())
                    .unwrap_err(),
                FormatError::DatasetProducerDatatypeUnsupported
            );
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn plan_rejects_zero_sized_datatypes_and_invalid_shapes() {
        let zero_string = Datatype::String {
            size: 0,
            padding: StringPadding::NullPad,
            charset: CharacterSet::Ascii,
        };
        assert_eq!(
            ContiguousProductionPlan::new(zero_string, &[1], NonZeroU64::new(1).unwrap())
                .unwrap_err(),
            FormatError::ZeroSizedDatatype { class: 3 }
        );

        let zero_array = Datatype::Array {
            base_type: Box::new(type_builders::make_u8_type()),
            dimensions: vec![0],
        };
        assert_eq!(
            ContiguousProductionPlan::new(zero_array, &[1], NonZeroU64::new(1).unwrap())
                .unwrap_err(),
            FormatError::ZeroSizedDatatype { class: 10 }
        );

        let over_rank = vec![1u64; usize::from(MAX_DATASET_RANK) + 1];
        assert_eq!(
            ContiguousProductionPlan::new(
                type_builders::make_u8_type(),
                &over_rank,
                NonZeroU64::new(1).unwrap(),
            )
            .unwrap_err(),
            FormatError::DatasetRankUnsupported {
                rank: usize::from(MAX_DATASET_RANK) + 1,
                maximum: MAX_DATASET_RANK,
            }
        );

        assert_eq!(
            ContiguousProductionPlan::new(
                type_builders::make_u8_type(),
                &[2, UNLIMITED_DIMENSION],
                NonZeroU64::new(1).unwrap()
            )
            .unwrap_err(),
            FormatError::DatasetDimensionUnlimited { dimension: 1 }
        );

        assert_eq!(
            ContiguousProductionPlan::new(
                type_builders::make_f64_type(),
                &[u64::MAX / 4],
                NonZeroU64::new(1).unwrap()
            )
            .unwrap_err(),
            FormatError::DatasetSizeOverflow {
                size: 8,
                dimension: u64::MAX / 4,
            }
        );
    }
}
