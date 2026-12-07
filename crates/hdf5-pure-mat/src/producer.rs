//! Block-by-block dataset generation for [`MatBuilder::write_blocks`].
//!
//! [`DataProducer`] supplies raw little-endian element bytes one [`Block`] at a
//! time during file serialization, avoiding full-array buffering for large
//! datasets. [`Blocking`] describes how a shape and [`BlockElement`] type are
//! partitioned into blocks targeting 1 MiB each.
//!
//! [`MatBuilder::write_blocks`]: crate::MatBuilder::write_blocks

use std::sync::{Arc, Mutex, PoisonError};

use hdf5_pure::{
    CompoundTypeBuilder, DatasetBlock, DatasetDataProducer, Datatype, Error as Hdf5Error,
    FormatError,
};

use crate::class::MatClass;
use crate::error::MatError;

const TARGET_BLOCK_BYTES: u64 = 1 << 20;

/// A contiguous range of elements requested from a [`DataProducer`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Block {
    /// Zero-based index of this block within the dataset.
    pub index: usize,
    /// Zero-based linear index of the first element in this block, in MATLAB
    /// column-major order.
    pub first_element: u64,
    /// Number of elements in this block.
    pub elements: u64,
    /// Encoded size of one element in bytes.
    pub element_size: usize,
}

impl Block {
    /// Returns the expected byte length of this block, saturating at
    /// [`usize::MAX`] on overflow.
    pub fn len(&self) -> usize {
        usize::try_from(self.elements)
            .ok()
            .and_then(|n| n.checked_mul(self.element_size))
            .unwrap_or(usize::MAX)
    }

    /// Returns `true` if this block contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
}

/// Supplies raw dataset bytes one [`Block`] at a time during serialization.
///
/// Pass an implementation to
/// [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) to stream a
/// contiguous dataset without buffering the entire array in memory. The writer
/// calls [`block_bytes`](Self::block_bytes) once per block in ascending index
/// order during finalization.
///
/// # Examples
///
/// ```
/// use hdf5_pure::File;
/// use hdf5_pure_mat::{Block, DataProducer, MatBuilder, MatError, Options};
///
/// struct Ramp;
///
/// impl DataProducer for Ramp {
///     fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
///         for i in 0..block.elements {
///             let value = (block.first_element + i) as f64;
///             out.extend_from_slice(&value.to_le_bytes());
///         }
///         Ok(())
///     }
/// }
///
/// let mut builder = MatBuilder::new(Options::default());
/// builder.write_blocks::<f64>("ramp", &[2, 3], Box::new(Ramp))?;
/// let bytes = builder.finish()?;
///
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(file.dataset("ramp")?.read_f64()?, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait DataProducer: Send + Sync {
    /// Appends the little-endian bytes for `block` to `out`.
    ///
    /// The writer clears `out` before each call. Implementations must append
    /// `block.len()` bytes in MATLAB column-major order. Complex pairs
    /// (`(T, T)`) use interleaved real then imaginary components.
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if generating the block fails. The writer also
    /// rejects the block with [`MatError::BlockSizeMismatch`] if `out.len()`
    /// differs from `block.len()`.
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError>;
}

/// Partitioning of a dataset into contiguous [`Block`]s.
///
/// Describes the exact sequence of blocks that
/// [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) requests for a
/// given [`BlockElement`] type and MATLAB shape.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Blocking {
    /// Total number of blocks, or `0` for an empty dataset.
    pub block_count: usize,
    /// Number of elements in every block except possibly the last.
    pub block_elements: u64,
    /// Number of elements in the final block.
    pub last_block_elements: u64,
    /// Encoded size of one element in bytes.
    pub element_size: usize,
}

impl Blocking {
    /// Plans the block layout for a dataset of element type `T` and MATLAB
    /// shape `matlab_dims`.
    ///
    /// Targets 1 MiB per block, clamped to at least one element and at most the
    /// total element count. Produces zero blocks when `matlab_dims` contains a
    /// zero dimension.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Hdf5`] wrapping
    /// [`FormatError::ValueTooLargeForPlatform`] if the total byte size, block
    /// byte size, or block count exceeds `usize::MAX`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_mat::Blocking;
    ///
    /// let plan = Blocking::plan::<f64>(&[4, 50_000])?;
    /// assert_eq!(plan.total_len(), 4 * 50_000 * 8);
    /// assert!(plan.block_count > 1);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    pub fn plan<T: BlockElement>(matlab_dims: &[usize]) -> Result<Blocking, MatError> {
        plan_blocking(total_elements(matlab_dims), T::ELEMENT_SIZE)
    }

    /// Returns the [`Block`] descriptor for `index`.
    ///
    /// Returns an empty block (`elements == 0`) if `index >= self.block_count`.
    pub fn block(&self, index: usize) -> Block {
        let elements = if index >= self.block_count {
            0
        } else if index == self.block_count - 1 {
            self.last_block_elements
        } else {
            self.block_elements
        };
        Block {
            index,
            first_element: self.block_elements.saturating_mul(index as u64),
            elements,
            element_size: self.element_size,
        }
    }

    /// Returns the expected byte length of block `index`, or `0` if `index` is
    /// out of bounds.
    pub fn block_len(&self, index: usize) -> usize {
        self.block(index).len()
    }

    /// Returns the total byte length across all blocks, saturating at
    /// [`u64::MAX`] on overflow.
    pub fn total_len(&self) -> u64 {
        if self.block_count == 0 {
            return 0;
        }
        self.block_elements
            .saturating_mul(self.block_count as u64 - 1)
            .saturating_add(self.last_block_elements)
            .saturating_mul(self.element_size as u64)
    }
}

pub(crate) fn total_elements(matlab_dims: &[usize]) -> u64 {
    matlab_dims
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
        .unwrap_or(u64::MAX)
}

pub(crate) fn plan_blocking(total: u64, element_size: usize) -> Result<Blocking, MatError> {
    if total == 0 || element_size == 0 {
        return Ok(Blocking {
            block_count: 0,
            block_elements: 0,
            last_block_elements: 0,
            element_size,
        });
    }

    let total_bytes = total
        .checked_mul(element_size as u64)
        .filter(|&bytes| usize::try_from(bytes).is_ok())
        .ok_or_else(|| too_large(total.saturating_mul(element_size as u64)))?;

    let per_block = (TARGET_BLOCK_BYTES / element_size as u64).clamp(1, total);
    let block_count = total.div_ceil(per_block);
    let last = total - (block_count - 1) * per_block;

    let block_bytes = per_block * element_size as u64;
    if usize::try_from(block_bytes).is_err() {
        return Err(too_large(block_bytes));
    }
    debug_assert!(total_bytes >= block_bytes);

    let block_count = usize::try_from(block_count)
        .ok()
        .ok_or_else(|| too_large(block_count))?;

    Ok(Blocking {
        block_count,
        block_elements: per_block,
        last_block_elements: last,
        element_size,
    })
}

fn too_large(value: u64) -> MatError {
    MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
        value,
        target: "usize",
    }))
}

pub(crate) struct ProducerChunks {
    pub(crate) producer: Box<dyn DataProducer>,
    pub(crate) error: Arc<Mutex<Option<MatError>>>,
}

impl ProducerChunks {
    fn fail(&self, error: MatError) -> FormatError {
        let mut slot = self.error.lock().unwrap_or_else(PoisonError::into_inner);
        slot.get_or_insert(error);
        FormatError::SerializationError("a dataset's block producer failed".into())
    }
}

impl DatasetDataProducer for ProducerChunks {
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
        let mat_block = Block {
            index: block.index(),
            first_element: block.first_element(),
            elements: block.element_count(),
            element_size: block.element_size(),
        };
        let expected = block.byte_len();
        if let Err(e) = self.producer.block_bytes(mat_block, out) {
            return Err(self.fail(e));
        }
        if out.len() != expected {
            return Err(self.fail(MatError::BlockSizeMismatch {
                block: block.index(),
                expected,
                actual: out.len(),
            }));
        }
        Ok(())
    }
}

mod sealed {
    #[expect(
        unnameable_types,
        reason = "the supertrait that seals `BlockElement` has no path outside the crate, so no other crate implements `BlockElement`"
    )]
    pub trait Sealed {}
}

/// Sealed trait mapping a Rust element type to its MATLAB class and HDF5
/// datatype for [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks).
///
/// Implemented for the real numeric primitives (`f64`, `f32`, `i8`, `i16`,
/// `i32`, `i64`, `u8`, `u16`, `u32`, `u64`), their complex pairs `(T, T)`, and
/// `bool` (MATLAB `logical`).
pub trait BlockElement: sealed::Sealed {
    /// MATLAB class written to the `MATLAB_class` attribute.
    const CLASS: MatClass;
    /// Encoded size of one element in bytes.
    const ELEMENT_SIZE: usize;
    /// Value for the `MATLAB_int_decode` attribute, when required by the class.
    const INT_DECODE: Option<i32> = None;
    /// Returns the HDF5 [`Datatype`] used to store elements of this type.
    fn datatype() -> Datatype;
}

macro_rules! block_elements {
    ($($ty:ty => $class:ident, $make:path),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl BlockElement for $ty {
                const CLASS: MatClass = MatClass::$class;
                const ELEMENT_SIZE: usize = size_of::<$ty>();
                fn datatype() -> Datatype {
                    $make()
                }
            }

            impl sealed::Sealed for ($ty, $ty) {}
            impl BlockElement for ($ty, $ty) {
                const CLASS: MatClass = MatClass::$class;
                const ELEMENT_SIZE: usize = 2 * size_of::<$ty>();
                fn datatype() -> Datatype {
                    CompoundTypeBuilder::new()
                        .field("real", $make())
                        .field("imag", $make())
                        .build()
                        .expect("two fields of a nonzero-width component")
                }
            }
        )*
    };
}

block_elements! {
    f64 => Double, hdf5_pure::make_f64_type,
    f32 => Single, hdf5_pure::make_f32_type,
    i8  => Int8,   hdf5_pure::make_i8_type,
    i16 => Int16,  hdf5_pure::make_i16_type,
    i32 => Int32,  hdf5_pure::make_i32_type,
    i64 => Int64,  hdf5_pure::make_i64_type,
    u8  => UInt8,  hdf5_pure::make_u8_type,
    u16 => UInt16, hdf5_pure::make_u16_type,
    u32 => UInt32, hdf5_pure::make_u32_type,
    u64 => UInt64, hdf5_pure::make_u64_type,
}

impl sealed::Sealed for bool {}
impl BlockElement for bool {
    const CLASS: MatClass = MatClass::Logical;
    const ELEMENT_SIZE: usize = 1;
    const INT_DECODE: Option<i32> = Some(1);
    fn datatype() -> Datatype {
        hdf5_pure::make_u8_type()
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{RefUnwindSafe, UnwindSafe};

    use super::*;

    #[test]
    fn blocks_partition_the_dataset() {
        let b = plan_blocking(3_000_000, 8).unwrap();
        assert_eq!(b.block_elements, 131_072);
        assert!(b.block_count > 1, "the fixture must span several blocks");

        let total: usize = (0..b.block_count).map(|i| b.block_len(i)).sum();
        assert_eq!(total as u64, 3_000_000 * 8);
        assert_eq!(total as u64, b.total_len());
        for i in 0..b.block_count - 1 {
            assert_eq!(b.block_len(i), 131_072 * 8);
        }
        assert!(b.last_block_elements < b.block_elements);
        assert_eq!(b.block_len(b.block_count), 0, "no block past the last");
    }

    #[test]
    fn element_wider_than_target_becomes_one_element_block() {
        let huge = (TARGET_BLOCK_BYTES + 8) as usize;
        let b = plan_blocking(3, huge).unwrap();
        assert_eq!(b.block_elements, 1);
        assert_eq!(b.block_count, 3);
        assert_eq!(b.block_len(0), huge);
    }

    #[test]
    fn dataset_smaller_than_block_is_one_full_block() {
        let b = plan_blocking(8, 8).unwrap();
        assert_eq!(b.block_count, 1);
        assert_eq!(b.block_elements, 8);
        assert_eq!(b.last_block_elements, 8);
        assert_eq!(b.block_len(0), 64);
        assert_eq!(b.total_len(), 64);
    }

    #[test]
    fn empty_shape_plans_no_blocks() {
        let b = plan_blocking(total_elements(&[0, 0]), 8).unwrap();
        assert_eq!(b.block_count, 0);
        assert_eq!(b.block_len(0), 0);
        assert_eq!(b.total_len(), 0);
    }

    #[test]
    fn rejects_shape_whose_bytes_overflow() {
        let err = plan_blocking(u64::MAX, 8).unwrap_err();
        assert!(
            matches!(
                err,
                MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
                    value: u64::MAX,
                    target: "usize"
                }))
            ),
            "{err:?}"
        );

        let max_elements = (usize::MAX as u64) / 8;
        let b = plan_blocking(max_elements, 8).unwrap();
        assert_eq!(b.total_len(), max_elements * 8);
        assert_eq!(usize::try_from(b.total_len()).unwrap(), usize::MAX - 7);
        let err = plan_blocking(max_elements + 1, 8).unwrap_err();
        assert!(
            matches!(
                err,
                MatError::Hdf5(Hdf5Error::Format(
                    FormatError::ValueTooLargeForPlatform {
                        value,
                        target: "usize"
                    }
                )) if value == (max_elements + 1).saturating_mul(8)
            ),
            "{err:?}"
        );

        assert_eq!(
            total_elements(&[usize::MAX, usize::MAX, usize::MAX]),
            u64::MAX
        );
        let err = Blocking::plan::<f64>(&[usize::MAX, usize::MAX, usize::MAX]).unwrap_err();
        assert!(
            matches!(
                err,
                MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
                    value: u64::MAX,
                    target: "usize"
                }))
            ),
            "{err:?}"
        );
    }

    #[test]
    fn complex_pair_counts_both_components() {
        assert_eq!(<(i16, i16) as BlockElement>::ELEMENT_SIZE, 4);
        assert_eq!(<(i16, i16) as BlockElement>::CLASS, MatClass::Int16);
        let b = Blocking::plan::<(i16, i16)>(&[2, 10]).unwrap();
        assert_eq!(b.element_size, 4);
        assert_eq!(b.total_len(), 2 * 10 * 4);
    }

    #[test]
    fn mat_builder_keeps_its_auto_traits() {
        fn assert_auto_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
        assert_auto_traits::<crate::MatBuilder>();
    }

    #[test]
    fn blocks_tile_dataset_without_gap_or_overlap() {
        let b = plan_blocking(3_000_000, 8).unwrap();
        let mut expected_start = 0u64;
        for i in 0..b.block_count {
            let block = b.block(i);
            assert_eq!(block.index, i);
            assert_eq!(
                block.first_element,
                expected_start,
                "block {i} must start where block {} ended",
                i.wrapping_sub(1)
            );
            assert!(!block.is_empty());
            assert_eq!(block.len(), block.elements as usize * 8);
            expected_start += block.elements;
        }
        assert_eq!(
            expected_start, 3_000_000,
            "the blocks together must cover the whole dataset"
        );
        assert!(b.block(b.block_count).is_empty());
        assert_eq!(b.block(b.block_count).len(), 0);
    }

    #[test]
    fn modified_blocking_saturates_without_panicking() {
        let planned = plan_blocking(10, 8).unwrap();
        assert_eq!(planned.block_len(usize::MAX), 0);
        assert_eq!(planned.block_len(planned.block_count), 0);
        assert!(planned.block(usize::MAX).is_empty());

        let mut modified = planned;
        modified.block_count = 3;
        modified.block_elements = u64::MAX / 2;
        modified.last_block_elements = u64::MAX;
        assert_eq!(modified.total_len(), u64::MAX);
        assert_eq!(modified.block_len(0), usize::MAX);
    }

    #[test]
    fn logical_is_a_byte_with_decode_flag() {
        assert_eq!(<bool as BlockElement>::ELEMENT_SIZE, 1);
        assert_eq!(<bool as BlockElement>::INT_DECODE, Some(1));
        assert_eq!(<f64 as BlockElement>::INT_DECODE, None);
    }
}
