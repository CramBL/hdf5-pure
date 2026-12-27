/// The widths a file's superblock gives its offset and length fields, which
/// every structure below the superblock encodes its addresses and sizes in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Widths {
    pub offset: usize,
    pub length: usize,
}

impl Widths {
    pub const fn new(offset: usize, length: usize) -> Self {
        Self { offset, length }
    }

    /// Eight bytes each: what this workspace's writer emits, and what the
    /// reference library writes unless a creation property says otherwise.
    pub const EIGHT: Self = Self::new(8, 8);

    /// Four bytes each, the width a file written for a 32-bit address space
    /// carries.
    pub const FOUR: Self = Self::new(4, 4);

    pub const TWO: Self = Self::new(2, 2);

    pub const ALL: [Self; 9] = [
        Self::TWO,
        Self::new(2, 4),
        Self::new(2, 8),
        Self::new(4, 2),
        Self::FOUR,
        Self::new(4, 8),
        Self::new(8, 2),
        Self::new(8, 4),
        Self::EIGHT,
    ];

    pub const STANDARD: [Self; 4] = [Self::FOUR, Self::new(4, 8), Self::new(8, 4), Self::EIGHT];

    pub const SYMMETRIC: [Self; 3] = [Self::TWO, Self::FOUR, Self::EIGHT];
}

#[cfg(test)]
mod tests {
    use crate::widths::Widths;

    #[test]
    fn width_grids_cover_their_expected_combinations() {
        assert_eq!(Widths::TWO, Widths::new(2, 2));
        assert_eq!(
            Widths::SYMMETRIC,
            [Widths::TWO, Widths::FOUR, Widths::EIGHT]
        );
        assert_eq!(
            Widths::STANDARD,
            [
                Widths::new(4, 4),
                Widths::new(4, 8),
                Widths::new(8, 4),
                Widths::new(8, 8),
            ]
        );
        let expected_all: Vec<Widths> = [2, 4, 8]
            .into_iter()
            .flat_map(|offset| {
                [2, 4, 8]
                    .into_iter()
                    .map(move |length| Widths::new(offset, length))
            })
            .collect();
        assert_eq!(Widths::ALL.as_slice(), expected_all.as_slice());
    }
}
