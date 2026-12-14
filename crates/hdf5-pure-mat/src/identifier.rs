//! MATLAB identifier validation, sanitization, and collision resolution.
//!
//! A valid MATLAB variable or struct field name is 1 to [`MATLAB_NAME_MAX`] ASCII bytes, begins
//! with an ASCII letter, contains only ASCII letters, digits, and `_` after the first byte, and is
//! not a keyword in [`MATLAB_KEYWORDS`].

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;

use crate::error::MatError;

/// Maximum byte length of a MATLAB identifier.
pub(crate) const MATLAB_NAME_MAX: usize = 2048;

/// Reserved MATLAB keywords in ascending lexicographical order for binary search.
pub(crate) const MATLAB_KEYWORDS: &[&str] = &[
    "break",
    "case",
    "catch",
    "classdef",
    "continue",
    "else",
    "elseif",
    "end",
    "events",
    "for",
    "function",
    "global",
    "if",
    "methods",
    "otherwise",
    "parfor",
    "persistent",
    "properties",
    "return",
    "spmd",
    "switch",
    "try",
    "while",
];

/// Returns `true` if `identifier` is a valid MATLAB variable or struct field name.
pub(crate) fn is_valid_name(identifier: &str) -> bool {
    if identifier.is_empty() || identifier.len() > MATLAB_NAME_MAX || is_keyword(identifier) {
        return false;
    }
    let mut chars = identifier.chars();
    match chars.next() {
        Some(ch) if ch.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// Returns `true` if `identifier` is a reserved MATLAB keyword.
pub(crate) fn is_keyword(identifier: &str) -> bool {
    MATLAB_KEYWORDS.binary_search(&identifier).is_ok()
}

/// Rewrites `identifier` into a valid MATLAB identifier.
///
/// Inserts `'x'` at the start if the first character is not an ASCII letter (keeping an ASCII
/// digit or `'_'` after `'x'`, and replacing any other character with `'_'`), replaces later
/// invalid characters with `'_'`, maps an empty input to `"x"`, appends `'_'` to reserved
/// keywords, and truncates to [`MATLAB_NAME_MAX`] bytes.
pub(crate) fn sanitize_name(identifier: &str) -> String {
    let mut out = String::new();
    for (idx, ch) in identifier.chars().enumerate() {
        let valid = if idx == 0 {
            ch.is_ascii_alphabetic()
        } else {
            ch.is_ascii_alphanumeric() || ch == '_'
        };
        if valid {
            out.push(ch);
        } else if idx == 0 {
            out.push('x');
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push('x');
    }
    if is_keyword(&out) {
        out.push('_');
    }
    if out.len() > MATLAB_NAME_MAX {
        out.truncate(MATLAB_NAME_MAX);
    }
    out
}

/// Appends a numeric suffix (`_1`, `_2`, ...) to `candidate` until it is absent from `used`.
///
/// Truncates the base name on a UTF-8 character boundary when needed so the result fits within
/// [`MATLAB_NAME_MAX`] bytes.
///
/// # Errors
///
/// Returns [`MatError::Custom`] if no unused name is found within [`MAX_DEDUPE_ATTEMPTS`] tries.
pub(crate) fn dedupe_name(
    mut candidate: String,
    used: &BTreeSet<String>,
) -> Result<String, MatError> {
    if !used.contains(&candidate) {
        return Ok(candidate);
    }
    let base = candidate.clone();
    for suffix in 1..=MAX_DEDUPE_ATTEMPTS {
        let suffix_str = format!("_{suffix}");
        let max_base_len = MATLAB_NAME_MAX.saturating_sub(suffix_str.len());
        if max_base_len == 0 {
            let tail_len = MATLAB_NAME_MAX.saturating_sub(1);
            let start = suffix_str.len().saturating_sub(tail_len);
            candidate.clear();
            candidate.push('x');
            if let Some(tail) = suffix_str.get(start..) {
                candidate.push_str(tail);
            }
        } else {
            let prefix = truncate_to_char_boundary(&base, max_base_len);
            candidate.clear();
            candidate.push_str(prefix);
            candidate.push_str(&suffix_str);
        }
        if !used.contains(&candidate) {
            return Ok(candidate);
        }
    }
    Err(MatError::Custom(format!(
        "dedupe_name: exceeded {MAX_DEDUPE_ATTEMPTS} attempts for base name {base:?}"
    )))
}

fn truncate_to_char_boundary(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 {
        if let Some(prefix) = value.get(..end) {
            return prefix;
        }
        end -= 1;
    }
    ""
}

/// Maximum suffix attempts before [`dedupe_name`] returns an error.
const MAX_DEDUPE_ATTEMPTS: usize = 1_000_000;

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeSet;
    use alloc::string::String;

    use super::*;

    #[test]
    fn keywords_table_is_strictly_sorted() {
        assert!(MATLAB_KEYWORDS.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn valid_names_pass() {
        assert!(is_valid_name("foo"));
        assert!(is_valid_name("foo_bar"));
        assert!(is_valid_name("a1"));
        assert!(is_valid_name("ABC"));
    }

    #[test]
    fn invalid_names_are_rejected() {
        assert!(!is_valid_name(""));
        assert!(!is_valid_name("1foo"));
        assert!(!is_valid_name("foo bar"));
        assert!(!is_valid_name("foo-bar"));
        assert!(!is_valid_name("end"));
        assert!(!is_valid_name("for"));
        assert!(!is_valid_name(&"a".repeat(MATLAB_NAME_MAX + 1)));
    }

    #[test]
    fn sanitize_rewrites_invalid_characters_and_keywords() {
        assert_eq!(sanitize_name("1 bad"), "x1_bad");
        assert_eq!(sanitize_name(""), "x");
        assert_eq!(sanitize_name("foo bar"), "foo_bar");
        assert_eq!(sanitize_name("end"), "end_");
        assert_eq!(
            sanitize_name(&"a".repeat(MATLAB_NAME_MAX + 10)).len(),
            MATLAB_NAME_MAX
        );
    }

    #[test]
    fn dedupe_appends_numeric_suffix_and_respects_length_limit() {
        let mut used = BTreeSet::new();
        assert_eq!(dedupe_name(String::from("foo"), &used).unwrap(), "foo");
        used.insert(String::from("foo"));
        assert_eq!(dedupe_name(String::from("foo"), &used).unwrap(), "foo_1");
        used.insert(String::from("foo_1"));
        assert_eq!(dedupe_name(String::from("foo"), &used).unwrap(), "foo_2");

        let max_len_name = "a".repeat(MATLAB_NAME_MAX);
        used.insert(max_len_name.clone());
        let deduped = dedupe_name(max_len_name, &used).unwrap();
        assert_eq!(deduped.len(), MATLAB_NAME_MAX);
        assert!(deduped.ends_with("_1"));

        let prefix = "a".repeat(MATLAB_NAME_MAX - 3);
        let mut multibyte_name = prefix.clone();
        multibyte_name.push('\u{2603}');
        assert_eq!(multibyte_name.len(), MATLAB_NAME_MAX);
        used.insert(multibyte_name.clone());
        let deduped_utf8 = dedupe_name(multibyte_name, &used).unwrap();
        assert_eq!(deduped_utf8, format!("{prefix}_1"));
        assert!(deduped_utf8.len() <= MATLAB_NAME_MAX);
    }
}
