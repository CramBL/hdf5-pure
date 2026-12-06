//! Chunk-origin window for pruning version 1 chunk B-tree traversals.

pub(crate) use hdf5_pure_metadata::__private::chunk_window::ChunkWindow;

use crate::data_geometry::ChunkedExtentGeometry;
use crate::error::FormatError;
use crate::read_region::ReadRegion;

/// Builds the chunk-origin window covering `region` for `geometry`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidChunkGeometry`] if the chunk rank in `geometry` differs from the
/// dataspace rank, `region` is empty, or any chunk dimension is zero.
pub(crate) fn from_region(
    region: &ReadRegion<'_>,
    geometry: ChunkedExtentGeometry<'_>,
) -> Result<ChunkWindow, FormatError> {
    let chunk_dims = geometry.chunk_dims();
    let rank = region.spec().dataspace().dimensions().len();
    if chunk_dims.len() != rank {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk dimensions must have the same rank as the dataset shape",
        ));
    }
    if region.is_empty() {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk window requires a nonempty region",
        ));
    }
    ChunkWindow::from_axis_ranges(
        region.axes().map(|axis| axis.start()..axis.end()),
        chunk_dims,
    )
}

#[cfg(test)]
mod tests {
    use super::ChunkWindow;
    use crate::convert;
    use crate::data_geometry::ChunkedExtentGeometry;
    use crate::data_layout::DataLayout;
    use crate::dataspace::Dataspace;
    use crate::error::FormatError;
    use crate::fill_value::FillPattern;
    use crate::read_region::ReadRegion;
    use crate::read_spec::RawReadSpec;
    use crate::type_builders;

    fn make_region_window(
        shape: &[u64],
        start: &[u64],
        count: &[u64],
        chunk_dims: &[u64],
    ) -> Result<ChunkWindow, FormatError> {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let dataspace = if shape.is_empty() {
            Dataspace::scalar()
        } else {
            Dataspace::simple(shape.to_vec(), None).unwrap()
        };
        let datatype = type_builders::make_u8_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
        let region = ReadRegion::parse(spec, start, count).unwrap();
        let geometry_ds = if chunk_dims.len() == shape.len() {
            shape
        } else {
            chunk_dims
        };
        let geometry = ChunkedExtentGeometry::for_test(chunk_dims, geometry_ds, convert::nz(1))?;
        super::from_region(&region, geometry)
    }

    #[test]
    fn from_region_rejects_rank_mismatch() {
        let err = make_region_window(&[10, 10], &[0, 0], &[2, 2], &[4]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry(
                "chunk dimensions must have the same rank as the dataset shape"
            )
        );
    }

    #[test]
    fn from_region_rejects_empty_region() {
        let err = make_region_window(&[10, 10], &[0, 0], &[0, 2], &[4, 4]).unwrap_err();
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry("chunk window requires a nonempty region")
        );
    }

    #[test]
    fn from_region_matches_from_axis_ranges() {
        let from_region = make_region_window(&[20, 20], &[10, 6], &[3, 7], &[2, 6]).unwrap();
        let from_ranges = ChunkWindow::from_axis_ranges([10..13, 6..13], &[2, 6]).unwrap();
        assert_eq!(from_region, from_ranges);
    }
}
