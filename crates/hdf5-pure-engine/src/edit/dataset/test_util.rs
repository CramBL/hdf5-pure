use core::num::NonZeroUsize;

use hdf5_pure_core::Datatype;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_data::__private::FillPattern;

use super::FlatDataset;
use crate::chunked_write;
use crate::chunked_write::CompressedChunkSet;
use crate::dataset_request::PreparedFill;
use crate::file_writer;
use crate::object_path::PathComponentBuf;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};

pub(in crate::edit) mod lifecycle;

#[derive(Clone, Copy)]
pub(in crate::edit) enum Creation {
    Extensible(usize),
    Fixed(usize),
    FixedSparse,
    Pending,
    Rotated(u64),
    Unallocated,
}

impl Creation {
    pub(in crate::edit) fn configure(self, builder: &mut DatasetBuilder, filtered: bool) {
        if matches!(self, Self::Unallocated) {
            builder
                .with_unallocated_storage(Datatype::i32(), &[8])
                .with_fill_value(-7_i32);
        } else {
            builder.with_data::<i32>(&self.initial());
        }
        match self {
            Self::Extensible(_) | Self::Pending | Self::Unallocated => {
                builder
                    .with_chunks(&[4])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            }
            Self::Fixed(_) => {
                builder.with_chunks(&[4]);
            }
            Self::FixedSparse => {
                builder
                    .with_chunks(&[4])
                    .with_maxshape(&[MaxExtent::fixed(320).unwrap()]);
            }
            Self::Rotated(maximum) => {
                builder
                    .with_shape(&[2, 2])
                    .with_chunks(&[1, 1])
                    .with_maxshape(&[MaxExtent::fixed(maximum).unwrap(), MaxExtent::unlimited()]);
            }
        }
        if filtered {
            builder.with_deflate(DeflateLevel::Six);
        }
    }

    pub(in crate::edit) fn expected(self) -> Vec<i32> {
        if matches!(self, Self::Pending) {
            return (1..=8).collect();
        }
        self.initial()
    }

    pub(in crate::edit) fn coordinates(self) -> Vec<Vec<u64>> {
        match self {
            Self::Extensible(count) | Self::Fixed(count) => (0..count)
                .map(|index| vec![u64::try_from(index * 4).unwrap()])
                .collect(),
            Self::FixedSparse => (0..40).map(|index| vec![index * 4]).collect(),
            Self::Pending => vec![vec![0], vec![4]],
            Self::Unallocated => Vec::new(),
            Self::Rotated(_) => vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]],
        }
    }

    fn initial(self) -> Vec<i32> {
        match self {
            Self::Extensible(count) | Self::Fixed(count) => (0..count * 4)
                .map(|index| i32::try_from(index / 16 % 7).unwrap())
                .collect(),
            Self::FixedSparse => Self::Fixed(40).initial(),
            Self::Pending => (1..=4).collect(),
            Self::Unallocated => vec![-7; 8],
            Self::Rotated(_) => vec![11, 12, 13, 14],
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::edit) enum CreationBase {
    Userblock,
    Zero,
}

impl CreationBase {
    pub(in crate::edit) fn base(self) -> u64 {
        match self {
            Self::Userblock => 8_192,
            Self::Zero => 0,
        }
    }
}

pub(super) fn prepared(creation: Creation, filtered: bool) -> CompressedChunkSet {
    let mut builder = DatasetBuilder::new("d");
    creation.configure(&mut builder, filtered);
    let FlatDataset {
        name: _,
        dt,
        ds,
        storage,
        extent: _,
        attrs: _,
        chunk_options,
        maxshape,
        deferred_targets: _,
        dense_attrs: _,
        fill,
        fill_time,
        #[cfg(feature = "provenance")]
            provenance: _,
    } = super::flatten_dataset(
        file_writer::WIDTHS,
        builder,
        PathComponentBuf::new("d").unwrap(),
    )
    .unwrap();
    let dimensions = chunk_options.resolve_chunk_dims(ds.dimensions());
    let context = hdf5_pure_data::__private::chunk_context_from_datatype(
        &dimensions,
        &dt,
        OffsetWidth::Eight,
    )
    .unwrap();
    let element = NonZeroUsize::new(usize::try_from(context.element_size.get()).unwrap()).unwrap();
    chunked_write::compress_chunks(
        file_writer::WIDTHS,
        storage.raw(),
        ds.dimensions(),
        context,
        &chunk_options,
        maxshape.as_deref(),
        FillPattern::from_value(fill.as_ref().map(PreparedFill::as_bytes), element),
        fill_time,
        storage.allocation(),
    )
    .unwrap()
}
