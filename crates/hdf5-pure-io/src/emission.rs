//! Address-ordered output from sorted reservation iterators.

use alloc::format;
use core::fmt;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;

use crate::byte_writer::ByteWriter;

/// Merges reservation sources while retaining one pending reservation from each.
///
/// The caller supplies each source in ascending physical-address order. [`Emission::emit`] pads
/// gaps between reservations with zeros and calls a callback to write each reservation's bytes.
pub struct Emission<'a, T, const N: usize> {
    sources: [&'a mut dyn Iterator<Item = Result<Reservation<T>, FormatError>>; N],
}

impl<'a, T, const N: usize> Emission<'a, T, N> {
    /// Borrows the sorted sources for one emission.
    pub fn new(
        sources: [&'a mut dyn Iterator<Item = Result<Reservation<T>, FormatError>>; N],
    ) -> Self {
        Self { sources }
    }

    /// Writes reservations in physical-address order and pads the output to `eof`.
    ///
    /// Calls `emit` once per reservation, with `writer` positioned at its start. The callback
    /// must write exactly the reserved length. Errors can leave partially written output.
    ///
    /// # Errors
    ///
    /// Returns [`EmissionError::Format`] with [`FormatError::Internal`] if a reservation precedes
    /// the writer's position, extends past `eof`, or differs in length from the callback's output,
    /// or if output begins past `eof`. Propagates source errors as [`EmissionError::Format`],
    /// writer errors as [`EmissionError::Writer`], and callback errors unchanged.
    pub fn emit<W: ByteWriter>(
        self,
        writer: &mut W,
        eof: PhysicalAddress,
        mut emit: impl FnMut(&mut W, T) -> Result<(), EmissionError<W::Error>>,
    ) -> Result<(), EmissionError<W::Error>> {
        if writer.position() > eof {
            return Err(
                FormatError::Internal("output begins beyond the end of the file".into()).into(),
            );
        }
        let Self { mut sources } = self;
        let mut heads: [Option<Reservation<T>>; N] = core::array::from_fn(|_| None);
        for (head, source) in heads.iter_mut().zip(sources.iter_mut()) {
            *head = source.next().transpose()?;
        }
        while let Some(index) = heads
            .iter()
            .enumerate()
            .filter_map(|(i, head)| head.as_ref().map(|head| (i, head.range.start())))
            .min_by_key(|&(_, address)| address)
            .map(|(i, _)| i)
        {
            let Some(Reservation { range, value }) = heads[index].take() else {
                return Err(
                    FormatError::Internal("the selected output source is empty".into()).into(),
                );
            };
            if range.start() < writer.position() || range.end() > eof {
                return Err(FormatError::Internal(
                    "output reservations overlap or extend beyond the file".into(),
                )
                .into());
            }
            Self::pad_to(writer, range.start())?;
            emit(writer, value)?;
            if writer.position() != range.end() {
                return Err(FormatError::Internal(format!(
                    "output reservation ends at {}, but emission ends at {}",
                    range.end().get(),
                    writer.position().get(),
                ))
                .into());
            }
            heads[index] = sources[index].next().transpose()?;
        }
        Self::pad_to(writer, eof)
    }

    fn pad_to<W: ByteWriter>(
        writer: &mut W,
        end: PhysicalAddress,
    ) -> Result<(), EmissionError<W::Error>> {
        while let Some(length) = writer.remaining_to(end)?.nonzero() {
            writer
                .put_zeros(length.length().min(ByteLength::new(65_536)).to_usize()?)
                .map_err(EmissionError::Writer)?;
        }
        Ok(())
    }
}

impl<T, const N: usize> fmt::Debug for Emission<'_, T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Emission").finish_non_exhaustive()
    }
}

/// A failure during output planning, serialization, or writing.
///
/// Format failures include capacity errors from [`ByteWriter::reserve`]. Writer failures hold the
/// original error from [`ByteWriter::put`] or [`ByteWriter::put_zeros`].
#[derive(Debug, Eq, PartialEq)]
pub enum EmissionError<E> {
    /// A planning or serialization failure.
    Format(FormatError),
    /// A failure to write output bytes or padding.
    Writer(E),
}

impl EmissionError<FormatError> {
    /// Extracts the [`FormatError`] when the writer error type is [`FormatError`].
    pub fn into_format(self) -> FormatError {
        match self {
            Self::Format(error) | Self::Writer(error) => error,
        }
    }
}

impl<E> From<FormatError> for EmissionError<E> {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

/// Associates an output value with its checked physical output range.
#[derive(Debug)]
pub struct Reservation<T> {
    range: FileRange,
    value: T,
}

impl<T> Reservation<T> {
    /// Resolves `address` through `base` to describe the physical output range for `value`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the physical start or end exceeds [`u64::MAX`].
    pub fn new(
        base: BaseAddress,
        address: RelativeAddress,
        length: ByteLength,
        value: T,
    ) -> Result<Self, FormatError> {
        let start = base.resolve(address)?;
        Ok(Self {
            range: FileRange::new(start, length.get())?,
            value,
        })
    }

    /// Returns the resolved physical start address of the reservation.
    pub fn start(&self) -> PhysicalAddress {
        self.range.start()
    }

    /// Consumes the reservation and returns its physical range and associated value.
    pub fn into_parts(self) -> (FileRange, T) {
        let Self { range, value } = self;
        (range, value)
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::Emission;
    use super::EmissionError;
    use super::Reservation;
    use crate::byte_writer::ByteWriter;

    #[rstest]
    #[case::base_zero(0)]
    #[case::userblock(512)]
    fn reservation_sources_merge_in_address_order(#[case] base: u64) {
        let base = BaseAddress::new(base);
        let mut first = [
            Reservation::new(
                base,
                RelativeAddress::new(7),
                ByteLength::new(2),
                b"cd".as_slice(),
            ),
            Reservation::new(
                base,
                RelativeAddress::new(10),
                ByteLength::new(1),
                b"e".as_slice(),
            ),
        ]
        .into_iter();
        let mut second = core::iter::once(Reservation::new(
            base,
            RelativeAddress::new(2),
            ByteLength::new(3),
            b"abc".as_slice(),
        ));
        let mut writer = vec![0xAB; base.get() as usize];
        Emission::new([&mut first, &mut second])
            .emit(
                &mut writer,
                PhysicalAddress::new(base.get() + 12),
                |writer, bytes| writer.put(bytes).map_err(EmissionError::Writer),
            )
            .unwrap();
        let mut expected = vec![0xAB; base.get() as usize];
        expected.extend_from_slice(b"\0\0abc\0\0cd\0e\0");
        assert_eq!(writer, expected);
    }

    #[rstest]
    #[case::overlap(0, 3, 5, 7, 1, 8, 8)]
    #[case::before_cursor(4, 3, 1, 7, 1, 8, 4)]
    #[case::beyond_eof(0, 3, 1, 7, 2, 8, 4)]
    #[case::unordered_source(0, 5, 1, 3, 1, 8, 6)]
    fn inconsistent_reservations_are_rejected(
        #[case] position: u64,
        #[case] first: u64,
        #[case] length: u64,
        #[case] second: u64,
        #[case] second_length: u64,
        #[case] eof: u64,
        #[case] final_position: u64,
    ) {
        let base = BaseAddress::new(0);
        let mut source = [
            Reservation::new(
                base,
                RelativeAddress::new(first),
                ByteLength::new(length),
                length,
            ),
            Reservation::new(
                base,
                RelativeAddress::new(second),
                ByteLength::new(second_length),
                second_length,
            ),
        ]
        .into_iter();
        let mut writer = CountingWriter {
            position,
            ..CountingWriter::default()
        };
        let error = Emission::new([&mut source])
            .emit(&mut writer, PhysicalAddress::new(eof), |writer, length| {
                writer
                    .put_zeros(usize::try_from(length).unwrap())
                    .map_err(EmissionError::Writer)
            })
            .unwrap_err();
        assert_eq!(
            error,
            EmissionError::Format(FormatError::Internal(
                "output reservations overlap or extend beyond the file".into()
            ))
        );
        assert_eq!(writer.position, final_position);
    }

    #[rstest]
    #[case::base_overflow(u64::MAX, 1, 0, 1, u64::MAX)]
    #[case::end_overflow(0, u64::MAX, 1, u64::MAX, 1)]
    fn overflowing_reservations_are_rejected(
        #[case] base: u64,
        #[case] start: u64,
        #[case] length: u64,
        #[case] offset: u64,
        #[case] overflow_length: u64,
    ) {
        let mut source = core::iter::once(Reservation::new(
            BaseAddress::new(base),
            RelativeAddress::new(start),
            ByteLength::new(length),
            (),
        ));
        let error = Emission::new([&mut source])
            .emit(&mut Vec::new(), PhysicalAddress::new(u64::MAX), |_, ()| {
                Err(FormatError::Internal("unexpected output reservation".into()).into())
            })
            .unwrap_err();
        assert_eq!(
            error,
            FormatError::OffsetOverflow {
                offset,
                length: overflow_length
            }
            .into()
        );
    }

    #[rstest]
    #[case::short(b"x".as_slice(), 4)]
    #[case::long(b"xyz".as_slice(), 6)]
    fn emission_must_fill_its_reservation(#[case] bytes: &[u8], #[case] actual_end: u64) {
        let mut source = core::iter::once(Reservation::new(
            BaseAddress::new(0),
            RelativeAddress::new(3),
            ByteLength::new(2),
            bytes,
        ));
        let error = Emission::new([&mut source])
            .emit(&mut Vec::new(), PhysicalAddress::new(5), |writer, bytes| {
                writer.put(bytes).map_err(EmissionError::Writer)
            })
            .unwrap_err();
        assert_eq!(
            error,
            FormatError::Internal(format!(
                "output reservation ends at 5, but emission ends at {actual_end}"
            ))
            .into()
        );
    }

    #[test]
    fn positions_above_four_gibibytes_use_bounded_gaps() {
        let start = (1u64 << 32) + 3;
        let mut source = core::iter::once(Reservation::new(
            BaseAddress::new(512),
            RelativeAddress::new(start),
            ByteLength::new(1),
            b"x".as_slice(),
        ));
        let mut writer = CountingWriter::default();
        Emission::new([&mut source])
            .emit(
                &mut writer,
                PhysicalAddress::new(start + 515),
                |writer, bytes| writer.put(bytes).map_err(EmissionError::Writer),
            )
            .unwrap();
        assert_eq!(writer.position, start + 515);
        assert_eq!(writer.writes, [(start + 512, 1)]);
        assert_eq!(writer.largest_gap, 65_536);
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::padding(0, 3)]
    #[case::at_eof(3, 3)]
    fn empty_sources_preserve_the_end(#[case] position: u64, #[case] eof: u64) {
        let mut source = core::iter::empty();
        let mut writer = CountingWriter {
            position,
            ..CountingWriter::default()
        };
        Emission::new([&mut source])
            .emit(&mut writer, PhysicalAddress::new(eof), |_, ()| {
                Err(FormatError::Internal("unexpected output reservation".into()).into())
            })
            .unwrap();
        assert_eq!(writer.position, eof);
        assert_eq!(writer.writes, []);
    }

    #[rstest]
    #[case::no_sources(0)]
    #[case::before_cursor(3)]
    fn an_end_before_the_cursor_is_rejected(#[case] position: u64) {
        let mut writer = CountingWriter {
            position: position + 1,
            ..CountingWriter::default()
        };
        let error = Emission::new([])
            .emit(&mut writer, PhysicalAddress::new(position), |_, ()| Ok(()))
            .unwrap_err();
        assert_eq!(
            error,
            EmissionError::Format(FormatError::Internal(
                "output begins beyond the end of the file".into()
            ))
        );
    }

    #[test]
    fn callback_errors_stop_before_later_reservations() {
        let mut source = [
            Reservation::new(
                BaseAddress::new(0),
                RelativeAddress::new(3),
                ByteLength::new(1),
                1,
            ),
            Reservation::new(
                BaseAddress::new(0),
                RelativeAddress::new(5),
                ByteLength::new(1),
                2,
            ),
        ]
        .into_iter();
        let mut calls = Vec::new();
        let mut writer = CountingWriter::default();
        let expected = FormatError::SerializationError("source failed".into());
        let error = Emission::new([&mut source])
            .emit(&mut writer, PhysicalAddress::new(6), |_, index| {
                calls.push(index);
                Err(expected.clone().into())
            })
            .unwrap_err();
        assert_eq!(error, EmissionError::Format(expected));
        assert_eq!(calls, [1]);
        assert_eq!(writer.position, 3);
    }

    #[rstest]
    #[case::padding(1, 0, 0, 0)]
    #[case::payload(0, 0, 0, 1)]
    #[case::trailing_padding(0, 1, 1, 1)]
    fn writer_errors_stop_emission(
        #[case] start: u64,
        #[case] accepted: usize,
        #[case] position: u64,
        #[case] expected_calls: usize,
    ) {
        let mut source = core::iter::once(Reservation::new(
            BaseAddress::new(0),
            RelativeAddress::new(start),
            ByteLength::new(1),
            b"x".as_slice(),
        ));
        let mut calls = 0;
        let error = Emission::new([&mut source])
            .emit(
                &mut FailingWriter {
                    accepted,
                    position: 0,
                },
                PhysicalAddress::new(start + 2),
                |writer, bytes| {
                    calls += 1;
                    writer.put(bytes).map_err(EmissionError::Writer)
                },
            )
            .unwrap_err();
        assert_eq!(error, EmissionError::Writer(WriterFailure { position }));
        assert_eq!(calls, expected_calls);
    }

    #[test]
    fn reservation_start_and_into_parts_preserve_resolved_range_and_value() {
        let reservation = Reservation::new(
            BaseAddress::new(512),
            RelativeAddress::new(64),
            ByteLength::new(16),
            b"payload",
        )
        .unwrap();
        assert_eq!(reservation.start(), PhysicalAddress::new(576));
        assert_eq!(
            reservation.into_parts(),
            (
                FileRange::new(PhysicalAddress::new(576), 16).unwrap(),
                b"payload"
            )
        );
    }

    #[test]
    fn emission_error_into_format_extracts_both_variants() {
        let format_err = FormatError::Internal("format failure".into());
        assert_eq!(
            EmissionError::Format(format_err.clone()).into_format(),
            format_err
        );

        let writer_err = FormatError::OffsetOverflow {
            offset: 10,
            length: 20,
        };
        assert_eq!(
            EmissionError::Writer(writer_err.clone()).into_format(),
            writer_err
        );
    }

    #[derive(Debug, Eq, PartialEq)]
    struct WriterFailure {
        position: u64,
    }

    struct FailingWriter {
        accepted: usize,
        position: u64,
    }

    impl FailingWriter {
        fn accept(&mut self, length: usize) -> Result<(), WriterFailure> {
            if self.accepted == 0 {
                return Err(WriterFailure {
                    position: self.position,
                });
            }
            self.accepted -= 1;
            self.position += length as u64;
            Ok(())
        }
    }

    impl ByteWriter for FailingWriter {
        type Error = WriterFailure;

        fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
            self.accept(bytes.len())
        }

        fn put_zeros(&mut self, length: usize) -> Result<(), Self::Error> {
            self.accept(length)
        }

        fn position(&self) -> PhysicalAddress {
            PhysicalAddress::new(self.position)
        }
    }

    #[derive(Default)]
    struct CountingWriter {
        position: u64,
        largest_gap: usize,
        writes: Vec<(u64, usize)>,
    }

    impl ByteWriter for CountingWriter {
        type Error = FormatError;
        fn put(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
            self.writes.push((self.position, bytes.len()));
            self.position += bytes.len() as u64;
            Ok(())
        }

        fn put_zeros(&mut self, length: usize) -> Result<(), FormatError> {
            self.largest_gap = self.largest_gap.max(length);
            self.position += length as u64;
            Ok(())
        }

        fn position(&self) -> PhysicalAddress {
            PhysicalAddress::new(self.position)
        }
    }
}
