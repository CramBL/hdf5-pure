//! Reads shared-message tables, index records, and heap message bodies.

#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::SharedMessageTableMessage;
#[cfg(test)]
pub use hdf5_pure_format::__private::SohmIndexHeader;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::SohmLocation;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::SohmRecord;
pub use hdf5_pure_format::__private::SohmTable;
pub(crate) use hdf5_pure_metadata::__private::sohm::read_heap_message;
pub(crate) use hdf5_pure_metadata::__private::sohm::read_heap_message_from_source;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_metadata::__private::sohm::read_index_records_from_source;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::sohm::read_table_from_source;

#[cfg(all(test, feature = "std"))]
mod tests {
    use hdf5_pure_core::__private::ReadAt;
    use hdf5_pure_format::__private::SohmIndexKind;
    use rstest::rstest;
    use test_util::sohm;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::AddressMap;
    use crate::address::BaseAddress;
    use crate::address::BaseAddressExt;
    use crate::address::StoredAddress;
    use crate::address::StoredAddressExt;
    use crate::error::FormatError;
    use crate::message_type::MessageType;
    use crate::source::BytesSource;
    use crate::source::MetadataCacheConfig;
    use crate::source::MetadataCachingSource;
    use crate::source::Source;
    use crate::source::SourceReader;
    use crate::width::OffsetWidth;

    #[rstest]
    #[case::borrowed(false)]
    #[case::owned(true)]
    fn shared_tables_preserve_metadata_ranges_owners_and_cache_admission(
        #[case] owned: bool,
        #[values(0, 512)] base: usize,
    ) {
        let index = sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 1 << MessageType::DATATYPE.to_u16(),
            min_message_size: 1,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            index_address: Some(128),
            heap_address: Some(256),
        };
        let encoded = sohm::table(&[index], Widths::EIGHT);
        let mut image = vec![0; base + 64];
        image.extend_from_slice(&encoded);
        let borrowed = BytesSource::new(&image);
        let allocating = AllocatingSource {
            bytes: &image,
            origin: 37,
        };
        let source: &dyn Source = if owned { &allocating } else { &borrowed };
        let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(1024));
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let stored = SourceReader::stored_view(&cached, addresses);
        let message = SharedMessageTableMessage {
            table_address: StoredAddress::new(64),
            index_count: 1,
        };
        let expected = SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: index.message_type_flags,
                min_message_size: 1,
                list_max: 50,
                btree_min: 40,
                message_count: 2,
                kind: SohmIndexKind::List,
                index_address: Some(StoredAddress::new(128)),
                heap_address: Some(StoredAddress::new(256)),
            }],
        };
        assert_eq!(
            read_table_from_source(&stored, &message, OffsetWidth::Eight).unwrap(),
            expected
        );
        assert_eq!(
            read_table_from_source(&stored, &message, OffsetWidth::Eight).unwrap(),
            expected
        );
        let stats = cached.metadata_cache_stats().unwrap();
        assert_eq!(
            (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
            if owned {
                (1, 1, 1, encoded.len())
            } else {
                (0, 2, 0, 0)
            },
        );
        let metadata = stored
            .read_metadata(message.table_address, encoded.len())
            .unwrap();
        assert_eq!(metadata.as_ref(), encoded);
        assert_eq!(
            metadata.offset(),
            (base + 64) as u64 + if owned { 37 } else { 0 }
        );
        assert_eq!(metadata.shared().is_some(), owned);
        if !owned {
            assert_eq!(metadata.as_ptr(), image[base + 64..].as_ptr());
        }
        let retained = metadata.shared();
        drop(metadata);
        drop(cached);
        if let Some(retained) = retained {
            assert_eq!(retained.as_ref(), encoded);
            assert_eq!(retained.offset(), (base + 64 + 37) as u64);
        }
    }

    struct AllocatingSource<'a> {
        bytes: &'a [u8],
        origin: u64,
    }

    impl Source for AllocatingSource<'_> {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }
        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(self.origin)
        }
        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
            BytesSource::new(self.bytes).read_at(offset, buffer)
        }
    }
}
