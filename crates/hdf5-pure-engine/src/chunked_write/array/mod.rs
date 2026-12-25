//! Address-independent block measurement and emission for chunk arrays.

mod measure;

pub(crate) use self::measure::ArrayMeasure;

#[cfg(test)]
mod tests;
