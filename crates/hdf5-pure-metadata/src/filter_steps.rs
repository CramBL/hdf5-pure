use hdf5_pure_format::__private::FilterDescription;
use hdf5_pure_format::__private::FilterPipeline;

/// Adapts a [`FilterPipeline`]'s stored filter descriptions to
/// [`FilterSteps`](hdf5_pure_filter::__private::FilterSteps).
#[derive(Debug)]
pub struct FilterStepsRef<'a>(&'a [FilterDescription]);

impl<'a> FilterStepsRef<'a> {
    /// Borrows the filter descriptions stored in `pipeline`.
    pub fn new(pipeline: &'a FilterPipeline) -> Self {
        Self(pipeline.filters())
    }
}

impl hdf5_pure_filter::__private::FilterSteps for FilterStepsRef<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn id(&self, index: usize) -> u16 {
        self.0[index].filter_id
    }

    fn flags(&self, index: usize) -> u16 {
        self.0[index].flags
    }

    fn client_data(&self, index: usize) -> &[u32] {
        &self.0[index].client_data
    }

    fn name(&self, index: usize) -> Option<&str> {
        self.0[index].name.as_deref()
    }
}
