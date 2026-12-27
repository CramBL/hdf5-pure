#![no_std]

extern crate alloc;

mod fail_rule;
mod read_at;

pub use self::fail_rule::FailRule;
pub use self::read_at::{
    FailingReadAt, NonResidentBytes, ObservedReadAt, OriginReadAt, UnreachableReadAt,
};
