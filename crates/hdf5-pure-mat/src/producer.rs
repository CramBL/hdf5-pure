//! On-demand block production for contiguous MAT v7.3 datasets.
//!
//! A [`DataProducer`] supplies raw little-endian element bytes in MATLAB's column-major linear
//! order one block at a time during file emission. Paired with
//! [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) and `MatBuilder::finish_to` or
//! `MatBuilder::write`, the writer emits a large uncompressed dataset in bounded memory.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

use hdf5_pure_core::CompoundMember;
use hdf5_pure_core::CompoundType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::FormatError;
use hdf5_pure_engine::DatasetBlock;
use hdf5_pure_engine::DatasetDataProducer;
use hdf5_pure_engine::Error as Hdf5Error;

use crate::class::MatClass;
use crate::error::MatError;

/// Coordinates and element size of one block requested from a [`DataProducer`].
///
/// The writer passes a `Block` to [`DataProducer::block_bytes`] for each block in ascending index
/// order. Implementations append [`Block::len`] raw little-endian bytes in MATLAB's column-major
/// linear order.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Block {
    /// Zero-based index of this block.
    pub index: usize,
    /// Zero-based linear index of the first element in this block, in MATLAB's column-major order.
    pub first_element: u64,
    /// Number of elements in this block.
    ///
    /// The final block may contain fewer elements than earlier blocks.
    pub elements: u64,
    /// Stored size in bytes of one element.
    ///
    /// Complex pairs include both components.
    pub element_size: usize,
}

impl Block {
    /// Returns the exact number of bytes to append for this block.
    ///
    /// Computes `elements * element_size`, saturating at [`usize::MAX`] on overflow.
    pub fn len(&self) -> usize {
        usize::try_from(self.elements)
            .ok()
            .and_then(|count| count.checked_mul(self.element_size))
            .unwrap_or(usize::MAX)
    }

    /// Returns `true` if this block contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
}

/// Supplies raw, uncompressed element bytes for a contiguous MAT v7.3 dataset one block at a time.
///
/// Pass a boxed implementation to [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) to
/// stream a dataset without buffering all of its elements in memory. The writer plans file layout
/// from the element type and MATLAB dimensions alone, then calls [`block_bytes`](Self::block_bytes)
/// once per block in ascending index order during file emission. For an empty dataset, the writer
/// emits a MATLAB empty marker and does not call `block_bytes`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::{Block, DataProducer, MatBuilder, MatError, Options};
///
/// struct SequenceProducer;
///
/// impl DataProducer for SequenceProducer {
///     fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
///         for offset in 0..block.elements {
///             let value = (block.first_element + offset) as f64;
///             out.extend_from_slice(&value.to_le_bytes());
///         }
///         Ok(())
///     }
/// }
///
/// let mut builder = MatBuilder::new(Options::default());
/// builder.write_blocks::<f64>("values", &[2, 3], Box::new(SequenceProducer))?;
/// let bytes = builder.finish()?;
///
/// let file = File::from_bytes(bytes)?;
/// assert_eq!(
///     file.dataset("values")?.read::<f64>()?,
///     vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
/// );
/// # Ok::<(), MatError>(())
/// ```
pub trait DataProducer: Send + Sync {
    /// Appends the raw little-endian element bytes for `block` to `out`.
    ///
    /// The writer clears `out` before each call and reuses the same buffer across blocks.
    /// Implementations must append [`block.len()`](Block::len) bytes in MATLAB's column-major
    /// linear order (the first dimension varies fastest). If the appended byte count differs,
    /// finalization fails with [`MatError::BlockSizeMismatch`].
    ///
    /// # Errors
    ///
    /// Returns a [`MatError`] if the producer cannot supply the block. File emission stops and
    /// [`MatBuilder::finish`](crate::MatBuilder::finish), `MatBuilder::finish_to`, or
    /// `MatBuilder::write` returns that error.
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError>;
}

/// Block partition computed for a producer-backed dataset.
///
/// [`Blocking::plan`] computes the same partition that
/// [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) uses, so callers can size buffers
/// or report progress before staging a dataset.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Blocking {
    /// Number of blocks in the partition (`0..block_count`).
    ///
    /// Equals `0` for an empty dataset.
    pub block_count: usize,
    /// Number of elements in every block before the last.
    pub block_elements: u64,
    /// Number of elements in the final block.
    ///
    /// Equals `block_elements` when the dataset divides evenly.
    pub last_block_elements: u64,
    /// Stored size in bytes of one element.
    ///
    /// Complex pairs include both components.
    pub element_size: usize,
}

impl Blocking {
    /// Computes the block partition for a dataset with element type `T` and MATLAB dimensions
    /// `matlab_dims`.
    ///
    /// Targets 1 MiB per block in whole elements. Treats `&[]` as one scalar element, and returns a
    /// zero-block partition if any dimension is `0`.
    ///
    /// # Errors
    ///
    /// Returns [`MatError::Hdf5`] containing [`FormatError::ValueTooLargeForPlatform`] if the
    /// dataset's total byte length, a block's byte length, or the block count exceeds [`usize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_mat::Blocking;
    ///
    /// let blocking = Blocking::plan::<f64>(&[2, 5])?;
    /// assert_eq!(blocking.block_count, 1);
    /// assert_eq!(blocking.block_len(0), 80);
    /// assert_eq!(blocking.total_len(), 80);
    /// # Ok::<(), hdf5_pure_mat::MatError>(())
    /// ```
    pub fn plan<T: BlockElement>(matlab_dims: &[usize]) -> Result<Self, MatError> {
        plan_blocking(total_elements(matlab_dims), T::ELEMENT_SIZE)
    }

    /// Returns the [`Block`] descriptor at zero-based `index`.
    ///
    /// Returns an empty block (`elements == 0`) if `index >= self.block_count`. Saturates
    /// `first_element` at [`u64::MAX`] on overflow.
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

    /// Returns the byte length of block `index`, or `0` if `index >= self.block_count`.
    pub fn block_len(&self, index: usize) -> usize {
        self.block(index).len()
    }

    /// Returns the total byte length of all elements in the partition.
    ///
    /// Saturates at [`u64::MAX`] on overflow.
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

/// Fixed-width MATLAB element types supported by
/// [`MatBuilder::write_blocks`](crate::MatBuilder::write_blocks) and [`Blocking::plan`].
///
/// Implemented for real numeric scalars (`f64`, `f32`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`,
/// `u32`, `u64`), complex `(real, imag)` pairs of each numeric scalar, and `bool` (stored as
/// 1-byte `logical` with `MATLAB_int_decode = 1`).
///
/// This trait is sealed and cannot be implemented outside this crate.
pub trait BlockElement: sealed::Sealed {
    /// Value written to the dataset's `MATLAB_class` attribute.
    const CLASS: MatClass;
    /// Stored size in bytes of one element.
    const ELEMENT_SIZE: usize;
    /// Optional `MATLAB_int_decode` attribute value (`Some(1)` for `bool`, `None` for numeric
    /// types).
    const INT_DECODE: Option<i32> = None;

    /// Returns the HDF5 [`Datatype`] describing one element.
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
                    complex_pair_datatype($make())
                }
            }
        )*
    };
}

block_elements! {
    f64 => Double, Datatype::f64,
    f32 => Single, Datatype::f32,
    i8  => Int8,   Datatype::i8,
    i16 => Int16,  Datatype::i16,
    i32 => Int32,  Datatype::i32,
    i64 => Int64,  Datatype::i64,
    u8  => UInt8,  Datatype::u8,
    u16 => UInt16, Datatype::u16,
    u32 => UInt32, Datatype::u32,
    u64 => UInt64, Datatype::u64,
}

impl sealed::Sealed for bool {}
impl BlockElement for bool {
    const CLASS: MatClass = MatClass::Logical;
    const ELEMENT_SIZE: usize = 1;
    const INT_DECODE: Option<i32> = Some(1);

    fn datatype() -> Datatype {
        Datatype::u8()
    }
}

/// Lock-free single-slot stash that preserves the first [`MatError`] from a [`DataProducer`]
/// across the engine's [`FormatError`] boundary.
pub(crate) struct ProducerErrorSlot {
    error: AtomicPtr<MatError>,
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<MatError>();
};

impl ProducerErrorSlot {
    pub(crate) fn new() -> Self {
        Self {
            error: AtomicPtr::new(ptr::null_mut()),
        }
    }

    pub(crate) fn record_first(&self, error: MatError) {
        if !self.error.load(Ordering::Acquire).is_null() {
            return;
        }
        let boxed = Box::into_raw(Box::new(error));
        if self
            .error
            .compare_exchange(ptr::null_mut(), boxed, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[expect(
                unsafe_code,
                reason = "reclaims the unshared Box allocation after a losing compare-exchange"
            )]
            // SAFETY: `boxed` came from `Box::into_raw` above and the failed exchange did not
            // publish it to another owner.
            drop(unsafe { Box::from_raw(boxed) });
        }
    }

    pub(crate) fn take(&self) -> Option<MatError> {
        let raw = self.error.swap(ptr::null_mut(), Ordering::AcqRel);
        if raw.is_null() {
            return None;
        }
        #[expect(
            unsafe_code,
            reason = "takes ownership of the stored Box allocation after an atomic swap"
        )]
        // SAFETY: `raw` is a non-null pointer produced by `Box::into_raw` in `record_first`,
        // `MatError` is `Send`, and `swap` with `Ordering::AcqRel` transfers sole ownership to
        // this call.
        Some(*unsafe { Box::from_raw(raw) })
    }
}

impl Drop for ProducerErrorSlot {
    fn drop(&mut self) {
        let raw = *self.error.get_mut();
        if !raw.is_null() {
            #[expect(
                unsafe_code,
                reason = "reclaims the stored Box allocation when the error slot drops"
            )]
            // SAFETY: `&mut self` guarantees exclusive access on drop, `MatError` is `Send`, and
            // `raw` is a stored pointer produced by `Box::into_raw` in `record_first`.
            drop(unsafe { Box::from_raw(raw) });
        }
    }
}

/// Adapts a [`DataProducer`] to [`DatasetDataProducer`], checking each block's byte length and
/// recording the first [`MatError`] in `error`.
pub(crate) struct ProducerChunks {
    pub(crate) producer: Box<dyn DataProducer>,
    pub(crate) error: Arc<ProducerErrorSlot>,
}

impl ProducerChunks {
    fn fail(&self, error: MatError) -> FormatError {
        self.error.record_first(error);
        FormatError::SerializationError(String::from("a dataset's block producer failed"))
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
        if let Err(error) = self.producer.block_bytes(mat_block, out) {
            return Err(self.fail(error));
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

/// Computes the saturating element count for `matlab_dims`, treating `&[]` as `1`.
pub(crate) fn total_elements(matlab_dims: &[usize]) -> u64 {
    matlab_dims
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim as u64))
        .unwrap_or(u64::MAX)
}

/// Partitions `total` elements of `element_size` bytes into blocks targeting
/// [`TARGET_BLOCK_BYTES`].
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
        .ok_or_else(|| platform_limit_error(total.saturating_mul(element_size as u64)))?;

    let per_block = (TARGET_BLOCK_BYTES / element_size as u64).clamp(1, total);
    let block_count = total.div_ceil(per_block);
    let last = total - (block_count - 1) * per_block;

    let block_bytes = per_block * element_size as u64;
    if usize::try_from(block_bytes).is_err() {
        return Err(platform_limit_error(block_bytes));
    }
    debug_assert!(total_bytes >= block_bytes);

    let Ok(block_count) = usize::try_from(block_count) else {
        return Err(platform_limit_error(block_count));
    };

    Ok(Blocking {
        block_count,
        block_elements: per_block,
        last_block_elements: last,
        element_size,
    })
}

#[expect(
    clippy::expect_used,
    reason = "complex_pair_datatype is called with 1..=8-byte numeric components so two disjoint fields at 0 and width always form a valid compound"
)]
fn complex_pair_datatype(component: Datatype) -> Datatype {
    let width = component
        .fixed_size()
        .expect("complex component is fixed-size")
        .get();
    let size = NonZeroU32::new(width * 2).expect("component size is nonzero");
    Datatype::Compound(
        CompoundType::new(
            size,
            vec![
                CompoundMember::new(DatatypeMemberName::from(c"real"), 0, component.clone()),
                CompoundMember::new(
                    DatatypeMemberName::from(c"imag"),
                    u64::from(width),
                    component,
                ),
            ],
        )
        .expect("real and imag fields are distinct and disjoint within twice the component width"),
    )
}

fn platform_limit_error(value: u64) -> MatError {
    MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
        value,
        target: "usize",
    }))
}

mod sealed {
    #[expect(
        unnameable_types,
        reason = "the supertrait that seals `BlockElement` has no path outside the crate, so no other crate implements `BlockElement`"
    )]
    pub trait Sealed {}
}

/// Target block size in bytes (1 MiB).
const TARGET_BLOCK_BYTES: u64 = 1 << 20;

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::sync::Arc;
    use core::panic::{RefUnwindSafe, UnwindSafe};

    use super::*;
    use crate::builder::MatBuilder;

    #[test]
    fn blocks_partition_dataset() {
        let blocking = plan_blocking(3_000_000, 8).unwrap();
        assert_eq!(blocking.block_elements, 131_072);
        assert!(blocking.block_count > 1);

        let total: usize = (0..blocking.block_count)
            .map(|index| blocking.block_len(index))
            .sum();
        assert_eq!(total as u64, 3_000_000 * 8);
        assert_eq!(total as u64, blocking.total_len());
        for index in 0..blocking.block_count - 1 {
            assert_eq!(blocking.block_len(index), 131_072 * 8);
        }
        assert!(blocking.last_block_elements < blocking.block_elements);
        assert_eq!(blocking.block_len(blocking.block_count), 0);
    }

    #[test]
    fn element_wider_than_target_forms_single_element_block() {
        let huge = (TARGET_BLOCK_BYTES + 8) as usize;
        let blocking = plan_blocking(3, huge).unwrap();
        assert_eq!(blocking.block_elements, 1);
        assert_eq!(blocking.block_count, 3);
        assert_eq!(blocking.block_len(0), huge);
    }

    #[test]
    fn dataset_smaller_than_block_forms_one_full_block() {
        let blocking = plan_blocking(8, 8).unwrap();
        assert_eq!(blocking.block_count, 1);
        assert_eq!(blocking.block_elements, 8);
        assert_eq!(blocking.last_block_elements, 8);
        assert_eq!(blocking.block_len(0), 64);
        assert_eq!(blocking.total_len(), 64);
    }

    #[test]
    fn empty_shape_plans_zero_blocks() {
        let blocking = plan_blocking(total_elements(&[0, 0]), 8).unwrap();
        assert_eq!(blocking.block_count, 0);
        assert_eq!(blocking.block_len(0), 0);
        assert_eq!(blocking.total_len(), 0);
    }

    #[test]
    fn plan_blocking_rejects_overflowing_byte_size() {
        let err = plan_blocking(u64::MAX, 8).unwrap_err();
        assert!(
            matches!(
                err,
                MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
                    value: u64::MAX,
                    target: "usize",
                }))
            ),
            "{err:?}"
        );

        let max_elements = (usize::MAX as u64) / 8;
        let blocking = plan_blocking(max_elements, 8).unwrap();
        assert_eq!(blocking.total_len(), max_elements * 8);
        assert_eq!(
            usize::try_from(blocking.total_len()).unwrap(),
            usize::MAX - 7
        );

        let err = plan_blocking(max_elements + 1, 8).unwrap_err();
        assert!(
            matches!(
                err,
                MatError::Hdf5(Hdf5Error::Format(FormatError::ValueTooLargeForPlatform {
                    value,
                    target: "usize",
                })) if value == (max_elements + 1).saturating_mul(8)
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
                    target: "usize",
                }))
            ),
            "{err:?}"
        );
    }

    #[test]
    fn complex_pair_counts_both_components() {
        assert_eq!(<(i16, i16) as BlockElement>::ELEMENT_SIZE, 4);
        assert_eq!(<(i16, i16) as BlockElement>::CLASS, MatClass::Int16);
        let blocking = Blocking::plan::<(i16, i16)>(&[2, 10]).unwrap();
        assert_eq!(blocking.element_size, 4);
        assert_eq!(blocking.total_len(), 2 * 10 * 4);
    }

    #[test]
    fn mat_builder_implements_send_sync_and_unwind_safe() {
        fn assert_auto_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
        fn assert_send_sync<T: Send + Sync>() {}
        assert_auto_traits::<MatBuilder>();
        assert_send_sync::<ProducerChunks>();
    }

    #[test]
    fn blocks_tile_dataset_without_gap_or_overlap() {
        let blocking = plan_blocking(3_000_000, 8).unwrap();
        let mut expected_start = 0u64;
        for index in 0..blocking.block_count {
            let block = blocking.block(index);
            assert_eq!(block.index, index);
            assert_eq!(block.first_element, expected_start);
            assert!(!block.is_empty());
            assert_eq!(block.len(), block.elements as usize * 8);
            expected_start += block.elements;
        }
        assert_eq!(expected_start, 3_000_000);
        assert!(blocking.block(blocking.block_count).is_empty());
        assert_eq!(blocking.block(blocking.block_count).len(), 0);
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
    fn logical_block_element_has_byte_width_and_decode_flag() {
        assert_eq!(<bool as BlockElement>::ELEMENT_SIZE, 1);
        assert_eq!(<bool as BlockElement>::INT_DECODE, Some(1));
        assert_eq!(<f64 as BlockElement>::INT_DECODE, None);
    }

    #[test]
    fn error_slot_keeps_first_error_and_reuses_after_take() {
        let slot = ProducerErrorSlot::new();
        assert!(slot.take().is_none());

        slot.record_first(MatError::Custom(String::from("first")));
        slot.record_first(MatError::Custom(String::from("second")));

        let err = slot.take().expect("slot holds first error");
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, "first");
        assert!(slot.take().is_none());

        slot.record_first(MatError::Custom(String::from("third")));
        let err = slot.take().expect("slot accepts a new error after take");
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, "third");
    }

    #[test]
    fn error_slot_drops_stored_error_without_leaking() {
        let slot = ProducerErrorSlot::new();
        slot.record_first(MatError::Custom(String::from("stored")));
        drop(slot);
    }

    #[test]
    fn error_slot_records_exactly_one_error_under_concurrent_writes() {
        let slot = Arc::new(ProducerErrorSlot::new());
        let mut handles = Vec::new();
        for thread_index in 0..4 {
            let shared = Arc::clone(&slot);
            handles.push(std::thread::spawn(move || {
                shared.record_first(MatError::Custom(alloc::format!("thread-{thread_index}")));
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let err = slot.take().expect("one thread published its error");
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert!(message.starts_with("thread-"), "unexpected {message:?}");
        assert!(slot.take().is_none());
    }
}
