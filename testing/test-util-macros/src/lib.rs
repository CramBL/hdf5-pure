//! Attribute macros that gate test items on the `libhdf5` capabilities enabled in
//! `test-util-hdf5`.

extern crate proc_macro;

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

/// Includes the annotated item when the helper's HDF5 1.10 capability is enabled.
///
/// The helper's `__libhdf5-1.10` feature is enabled for HDF5 1.10 or later. The item is omitted
/// when it is disabled. The invoking crate can use this attribute without defining an HDF5
/// release feature of its own.
#[proc_macro_attribute]
pub fn hdf5_1_10_tests(attr: TokenStream, item: TokenStream) -> TokenStream {
    gate(&attr, item, cfg!(feature = "__libhdf5-1.10"))
}

/// Includes the annotated item when only the helper's HDF5 1.10 release tier is enabled.
///
/// The item is included when `__libhdf5-1.10` is enabled and `__libhdf5-1.12` is disabled.
/// The invoking crate can use this attribute without defining a release feature of its own.
#[proc_macro_attribute]
pub fn hdf5_1_10_series_tests(attr: TokenStream, item: TokenStream) -> TokenStream {
    gate(
        &attr,
        item,
        cfg!(all(
            feature = "__libhdf5-1.10",
            not(feature = "__libhdf5-1.12")
        )),
    )
}

/// Includes the annotated item when the helper's HDF5 1.12 capability is enabled.
///
/// The helper's `__libhdf5-1.12` feature is enabled for HDF5 1.12 or later. The item is omitted
/// when it is disabled. The invoking crate can use this attribute without defining an HDF5
/// release feature of its own.
#[proc_macro_attribute]
pub fn hdf5_1_12_tests(attr: TokenStream, item: TokenStream) -> TokenStream {
    gate(&attr, item, cfg!(feature = "__libhdf5-1.12"))
}

/// Includes the annotated item when the helper's `__libhdf5-bundled` feature is enabled.
///
/// The invoking crate can use this attribute without defining a matching feature of its own.
#[proc_macro_attribute]
pub fn hdf5_bundled_tests(attr: TokenStream, item: TokenStream) -> TokenStream {
    gate(&attr, item, cfg!(feature = "__libhdf5-bundled"))
}

fn gate(attr: &TokenStream, item: TokenStream, enabled: bool) -> TokenStream {
    if !attr.is_empty() {
        return reject_arguments();
    }
    if enabled { item } else { TokenStream::new() }
}

fn reject_arguments() -> TokenStream {
    let message = TokenStream::from(TokenTree::Literal(Literal::string(
        "capability test attributes take no arguments",
    )));
    TokenStream::from_iter([
        TokenTree::Ident(Ident::new("compile_error", Span::call_site())),
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        TokenTree::Group(Group::new(Delimiter::Parenthesis, message)),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ])
}
