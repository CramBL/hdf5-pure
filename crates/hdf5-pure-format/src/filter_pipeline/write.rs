//! Checked encoder for Filter Pipeline messages.

use alloc::vec;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use hdf5_pure_core::__private::FILTER_COUNT_MAX;

use super::pipeline::{
    self, CLIENT_DATA_VALUE_SIZE, FIELD_LENGTH_MAX, FilterDescription, FilterPipelineError,
    PipelineVersion, VERSION_ONE_RESERVED_SIZE,
};
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;

/// A borrowed pipeline with checked fields and an exact encoded size.
///
/// The writer can reuse it to encode the message body into a destination slice or an owned
/// buffer. Preparation borrows the filter descriptions and allocates no storage.
#[derive(Debug)]
pub struct FilterPipeline<'a> {
    pub(super) version: PipelineVersion,
    pub(super) filters: &'a [FilterDescription],
    pub(super) encoded_len: u32,
}

impl<'a> FilterPipeline<'a> {
    /// Checks and borrows filter descriptions for repeated encoding in the selected version.
    ///
    /// Checks the version and filter count first. For each filter in order, checks its flags,
    /// name, stored name length, and client data count. The stored name length includes the
    /// terminator and any version 1 name padding.
    ///
    /// # Errors
    ///
    /// Returns [`FilterPipelineError::Format`] for an unsupported version or a flag bit set
    /// in positions 8 through 15. Returns [`FilterPipelineError::FieldTooLarge`] if the filter
    /// count exceeds 32, or if the stored name length or client data count exceeds [`u16::MAX`].
    /// Returns [`FilterPipelineError::InvalidName`] for a name containing non-ASCII characters
    /// or a null byte, or for a name supplied for a version 2 filter with an ID below 256.
    pub fn new(version: u8, filters: &'a [FilterDescription]) -> Result<Self, FilterPipelineError> {
        let version = PipelineVersion::try_from(version)?;
        pipeline::check_field_length("filter count", filters.len(), FILTER_COUNT_MAX)?;
        let mut encoded_len = version.header_len();
        for filter in filters {
            pipeline::check_filter_flags(filter.filter_id, filter.flags)?;
            if let Some(name) = &filter.name {
                if !version.stores_name_length(filter.filter_id) {
                    return Err(FilterPipelineError::InvalidName {
                        filter_id: filter.filter_id,
                        reason: "predefined filters have no name field in version 2",
                    });
                }
                if !name.is_ascii() || name.as_bytes().contains(&0) {
                    return Err(FilterPipelineError::InvalidName {
                        filter_id: filter.filter_id,
                        reason: "name must be ASCII without null bytes",
                    });
                }
            }
            let name_length = version.name_length(filter.name.as_deref());
            pipeline::check_field_length("filter name length", name_length, FIELD_LENGTH_MAX)?;
            pipeline::check_field_length(
                "client data count",
                filter.client_data.len(),
                FIELD_LENGTH_MAX,
            )?;
            encoded_len +=
                version.record_len(filter.filter_id, name_length, filter.client_data.len());
        }
        Ok(Self {
            version,
            filters,
            encoded_len: pipeline::retain_extent(encoded_len),
        })
    }

    /// Borrows the checked descriptions of `pipeline` for encoding using its retained size.
    pub fn from_pipeline(pipeline: &'a pipeline::FilterPipeline) -> Self {
        Self {
            version: pipeline.version,
            filters: &pipeline.filters,
            encoded_len: pipeline.encoded_len,
        }
    }

    /// Returns the exact message-body size, including name alignment and client data padding.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Writes the body at the start of `output` and returns the number of bytes written.
    ///
    /// Leaves bytes beyond the body unchanged and allocates no storage.
    ///
    /// # Errors
    ///
    /// Returns [`FilterPipelineOutputTooSmall`] if `output` is shorter than
    /// [`Self::encoded_size`]. Leaves the destination unchanged on error.
    ///
    /// # Examples
    ///
    /// Writes a named version 2 filter into a buffer with one extra byte.
    ///
    /// ```
    /// use hdf5_pure_format::__private::write;
    /// use hdf5_pure_format::__private::{
    ///     FILTER_PIPELINE_VERSION_TWO, FilterDescription, FilterPipelineError,
    /// };
    ///
    /// let filters = [FilterDescription {
    ///     filter_id: 300,
    ///     name: Some("odd".into()),
    ///     flags: 0x83,
    ///     client_data: vec![7],
    /// }];
    /// let pipeline = write::FilterPipeline::new(FILTER_PIPELINE_VERSION_TWO, &filters)?;
    /// let mut output = [0xa5; 19];
    /// assert_eq!(pipeline.write_into(&mut output), Ok(pipeline.encoded_size()));
    /// assert_eq!(&output, b"\x02\x01\x2c\x01\x04\x00\x83\x00\x01\x00odd\0\x07\0\0\0\xa5");
    /// # Ok::<(), FilterPipelineError>(())
    /// ```
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FilterPipelineOutputTooSmall> {
        self.encode_into(output)
    }

    /// Encodes the body using a single allocation of [`Self::encoded_size`] bytes.
    #[expect(
        clippy::same_name_method,
        reason = "returns Vec<u8> infallibly, whereas Encode::to_bytes returns Result<Vec<u8>, FormatError>"
    )]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        self.write_body(&mut bytes);
        bytes
    }

    /// Writes the encoded message at the start of `body`, leaving unused bytes unchanged.
    ///
    /// # Panics
    ///
    /// Panics if `body` is shorter than [`Self::encoded_size`].
    fn write_body(&self, body: &mut [u8]) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the parsed or prepared filter count is at most 32"
        )]
        let count = self.filters.len() as u8;
        let mut body = write_field(body, &[self.version.byte(), count]);
        if self.version == PipelineVersion::One {
            let (reserved, tail) = body.split_at_mut(VERSION_ONE_RESERVED_SIZE);
            reserved.fill(0);
            body = tail;
        }
        for FilterDescription {
            filter_id,
            name,
            flags,
            client_data,
        } in self.filters
        {
            body = write_field(body, &filter_id.to_le_bytes());
            let name_length = self.version.name_length(name.as_deref());
            if self.version.stores_name_length(*filter_id) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the parsed or prepared name length for this version fits the u16 field"
                )]
                let stored = name_length as u16;
                body = write_field(body, &stored.to_le_bytes());
            }
            body = write_field(body, &flags.to_le_bytes());
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the parsed or prepared client count fits the u16 field"
            )]
            let count = client_data.len() as u16;
            body = write_field(body, &count.to_le_bytes());
            if let Some(name) = name {
                let (field, tail) = body.split_at_mut(name_length);
                write_field(field, name.as_bytes()).fill(0);
                body = tail;
            }
            let (fields, tail) = body.split_at_mut(client_data.len() * CLIENT_DATA_VALUE_SIZE);
            let (words, _) = fields.as_chunks_mut::<CLIENT_DATA_VALUE_SIZE>();
            for (word, value) in words.iter_mut().zip(client_data) {
                *word = value.to_le_bytes();
            }
            let (padding, tail) = tail.split_at_mut(self.version.client_padding(client_data.len()));
            padding.fill(0);
            body = tail;
        }
    }
}

impl Encode for FilterPipeline<'_> {
    type Error = FilterPipelineOutputTooSmall;

    fn encoded_len(&self) -> usize {
        self.encoded_len as usize
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let body = output
            .get_mut(..required)
            .ok_or(FilterPipelineOutputTooSmall {
                required,
                available,
            })?;
        self.write_body(body);
        Ok(required)
    }
}

impl Sealed for FilterPipeline<'_> {}

/// The destination is shorter than the encoded Filter Pipeline body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FilterPipelineOutputTooSmall {
    /// The exact number of bytes needed for the body.
    pub required: usize,
    /// The length of the supplied destination in bytes.
    pub available: usize,
}

impl fmt::Display for FilterPipelineOutputTooSmall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "filter pipeline requires {} output bytes, available {}",
            self.required, self.available
        )
    }
}

impl Error for FilterPipelineOutputTooSmall {}

impl From<FilterPipelineOutputTooSmall> for FormatError {
    /// Reports a short destination as [`FormatError::UnexpectedEof`], preserving both lengths.
    fn from(error: FilterPipelineOutputTooSmall) -> Self {
        Self::UnexpectedEof {
            expected: error.required,
            available: error.available,
        }
    }
}

fn write_field<'a>(output: &'a mut [u8], value: &[u8]) -> &'a mut [u8] {
    let (field, rest) = output.split_at_mut(value.len());
    field.copy_from_slice(value);
    rest
}
