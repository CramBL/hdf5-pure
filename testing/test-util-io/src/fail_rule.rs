#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailRule {
    After(usize),
    Always,
    AtOffset(u64),
    Attempt(usize),
    ExactRange(u64, usize),
}

impl FailRule {
    pub(crate) fn matches(self, attempt: usize, offset: u64, len: usize) -> bool {
        match self {
            Self::After(count) => attempt >= count,
            Self::Always => true,
            Self::AtOffset(expected) => offset == expected,
            Self::Attempt(expected) => attempt == expected,
            Self::ExactRange(expected, length) => offset == expected && len == length,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FailRule;

    #[test]
    fn rules_match_attempt_offset_and_length() {
        assert!(FailRule::Always.matches(0, 0, 0));
        assert!(!FailRule::After(2).matches(1, 0, 0));
        assert!(FailRule::After(2).matches(2, 0, 0));
        assert!(FailRule::After(2).matches(3, 0, 0));
        assert!(!FailRule::Attempt(2).matches(1, 0, 0));
        assert!(FailRule::Attempt(2).matches(2, 0, 0));
        assert!(!FailRule::Attempt(2).matches(3, 0, 0));
        assert!(FailRule::AtOffset(7).matches(0, 7, 3));
        assert!(!FailRule::AtOffset(7).matches(0, 8, 3));
        assert!(FailRule::ExactRange(7, 3).matches(0, 7, 3));
        assert!(!FailRule::ExactRange(7, 3).matches(0, 8, 3));
        assert!(!FailRule::ExactRange(7, 3).matches(0, 7, 4));
    }
}
