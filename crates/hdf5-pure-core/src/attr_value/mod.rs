//! Attribute value representations and width validation.

mod value;

#[cfg(test)]
mod tests;

pub use self::value::AttrValue;
pub use self::value::attr_var_len_strings;
pub use self::value::checked_fixed_width;
