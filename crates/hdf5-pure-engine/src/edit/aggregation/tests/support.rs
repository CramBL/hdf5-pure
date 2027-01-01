use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::{ReservationRequest, SessionSpace};

use super::super::{AggregateSpace, AllocationClass, Placement, WriteEngine};
use crate::error::Error;

impl AggregateSpace {
    pub(in crate::edit) fn reserve(
        &mut self,
        addresses: AddressMap,
        space: &mut SessionSpace,
        size: NonZeroByteLength,
        class: AllocationClass,
    ) -> Result<Placement, Error> {
        self.reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(size, class),
            |eoa, released| {
                if let Some((post, _)) = space.flat_post_free(eoa, [released])? {
                    space.adopt_flat_post_free(post);
                    Ok(true)
                } else {
                    Ok(false)
                }
            },
        )
    }
}

impl WriteEngine {
    pub(in crate::edit) fn reserve_aggregated(
        &mut self,
        len: u64,
        class: AllocationClass,
    ) -> Result<Option<Placement>, Error> {
        let (Some(aggregation), Some(size)) =
            (self.aggregation.as_mut(), NonZeroByteLength::new(len))
        else {
            return Ok(None);
        };
        aggregation
            .reserve(self.context.address_map(), &mut self.space, size, class)
            .map(Some)
    }
}
