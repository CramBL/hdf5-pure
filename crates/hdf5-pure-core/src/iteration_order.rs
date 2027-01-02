//! Traversal order options for iterating HDF5 collections.

/// The traversal order for iterating an HDF5 collection.
///
/// Pass a variant to a collection iteration method, such as `hdf5_pure::Group::links_in_order` or
/// `hdf5_pure::Group::attrs_in_order`, to select the traversal order. The default is
/// [`Self::Native`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::IterationOrder;
///
/// assert_eq!(IterationOrder::default(), IterationOrder::Native);
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum IterationOrder {
    /// Entry creation order, by ascending creation-order index.
    CreationOrder,
    /// Lexicographical order by raw entry name bytes for links, and by decoded name string for
    /// attributes.
    Name,
    /// Native on-disk storage order.
    #[default]
    Native,
}
