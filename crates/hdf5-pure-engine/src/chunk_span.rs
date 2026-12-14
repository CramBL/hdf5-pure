//! Coalesced reads of adjacent chunks, re-exported from `hdf5-pure-io`.

pub(crate) use hdf5_pure_io::__private::ChunkSpanReader;

#[cfg(test)]
mod tests {
    use alloc::vec;
    #[cfg(feature = "std")]
    use std::io::Cursor;

    use hdf5_pure_core::__private::{BaseAddressExt, ReadAt, RelativeAddressExt};
    use hdf5_pure_core::{BaseAddress, RelativeAddress};
    use hdf5_pure_metadata::__private::{AddressMap, ImageBounds};
    use rstest::rstest;

    use super::ChunkSpanReader;
    #[cfg(feature = "std")]
    use crate::source::ReadSeekSource;
    use crate::source::{self, BytesSource, PhysicalBytes};

    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn span_reads_use_the_opened_images_effective_base(
        #[case] encoded_base: u64,
        #[case] effective_base: u64,
    ) {
        let mut data = vec![0; effective_base as usize + 8];
        data[effective_base as usize..].copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
        let context = ImageBounds::reconcile(
            BaseAddress::new(encoded_base),
            encoded_base + 8,
            effective_base,
        )
        .unwrap();
        let addresses: AddressMap = context.address_map();
        assert_span_bytes(&PhysicalBytes::new(&data, addresses).stored().unwrap());
        let raw = BytesSource::new(&data);
        assert_span_bytes(&source::stored_view(&raw, addresses));
        #[cfg(feature = "std")]
        {
            let raw = ReadSeekSource::new(Cursor::new(&data)).unwrap();
            assert_span_bytes(&source::stored_view(&raw, addresses));
        }
    }

    fn assert_span_bytes(source: &impl ReadAt<RelativeAddress>) {
        let mut reader = ChunkSpanReader::new([
            (RelativeAddress::new(0), 4u32),
            (RelativeAddress::new(4), 4),
        ])
        .unwrap();
        assert_eq!(
            reader
                .chunk_bytes(source, RelativeAddress::new(0), 4)
                .unwrap(),
            &[9, 8, 7, 6]
        );
        assert_eq!(
            reader
                .chunk_bytes(source, RelativeAddress::new(4), 4)
                .unwrap(),
            &[5, 4, 3, 2]
        );
    }
}
