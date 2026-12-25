use core::fmt;

use super::BorrowedBody;
use crate::message_type::MessageType;

/// Selects the message bodies to copy into the parsed object header.
///
/// The parser follows continuation records regardless of which messages the filter keeps.
pub enum MessageFilter<'f> {
    /// Keeps every message offered to the filter.
    All,
    /// Keeps a message when the predicate returns `true` for its type and body.
    ///
    /// The predicate receives each body as a [`BodyOrigin::ObjectHeaderRecord`] of the header's
    /// version, with any bytes the record allocates after the message.
    ///
    /// [`BodyOrigin::ObjectHeaderRecord`]: super::BodyOrigin::ObjectHeaderRecord
    Only(&'f mut dyn FnMut(MessageType, BorrowedBody<'_>) -> bool),
}

impl MessageFilter<'_> {
    /// Returns `true` if this filter keeps a message with `msg_type` and `body`.
    pub fn keeps(&mut self, msg_type: MessageType, body: BorrowedBody<'_>) -> bool {
        match self {
            MessageFilter::All => true,
            MessageFilter::Only(f) => f(msg_type, body),
        }
    }

    /// Returns `true` if this filter is [`MessageFilter::All`].
    pub fn keeps_all(&self) -> bool {
        matches!(self, MessageFilter::All)
    }
}

impl fmt::Debug for MessageFilter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::All => "All",
            Self::Only(_) => "Only(..)",
        })
    }
}
