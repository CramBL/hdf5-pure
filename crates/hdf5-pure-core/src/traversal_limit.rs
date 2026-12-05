use core::fmt;

/// The count that bounds a traversal of an object graph.
///
/// A copy reads the objects its source reaches through hard links, up to a limit on the objects
/// and another on the hard links. A repack reads the objects of its source the same way, and also
/// limits how deep it nests the groups it writes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TraversalLimit {
    /// The depth of the deepest group a repack writes, in links from the root group.
    Depth,
    /// The number of hard links the traversal reads, each link counted.
    Links,
    /// The number of objects the traversal reads, each object counted once however many links
    /// target it.
    Objects,
}

impl fmt::Display for TraversalLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Depth => "levels of nested groups",
            Self::Links => "hard links",
            Self::Objects => "objects",
        })
    }
}
