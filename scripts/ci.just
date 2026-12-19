# The recipes GitHub Actions runs, each delegating to the generic recipe in the root `justfile`.

CI_TEST_PROFILE := "test-optimized"

# Rust formatting, as the lint job checks it.
ci-fmt-check: fmt-check

# Clippy with the facade's full-public features, as the lint job runs it.
ci-clippy: clippy-full

# The release-mode check with the facade's full-public features, as the lint job runs it.
ci-check-release: check-release

# The published crates' documentation, as the lint job builds it.
ci-doc: doc

# Every example of every workspace package, as the lint job runs them.
ci-examples: examples

# Pairwise Clippy over the facade's public features, as the feature-topology job runs it.
ci-clippy-feature-powerset: clippy-feature-powerset

# Clippy over the feature combinations that stay `no_std` on bare metal, as the feature-topology job runs it.
ci-clippy-no-std-feature-powerset: clippy-no-std-feature-powerset

# The pinned nightly the docs.rs job installs.
ci-nightly: nightly

# The published documentation as docs.rs builds it.
ci-docs-rs: docs-rs

# The `default` matrix entries' tests, over every workspace crate but the crosschecks.
ci-test CARGO_PROFILE: (test WORKSPACE "--cargo-profile" CARGO_PROFILE "--profile" "ci")

# The `full` matrix entries' tests, over the same crates with the facade's full-public features.
ci-test-full CARGO_PROFILE: (test WORKSPACE_FULL "--cargo-profile" CARGO_PROFILE "--profile" "ci")

# The `default` matrix entries' tests under the extended nextest profile.
ci-test-extended CARGO_PROFILE: (test WORKSPACE "--cargo-profile" CARGO_PROFILE "--profile" "extended")

# The `full` matrix entries' tests under the extended nextest profile.
ci-test-extended-full CARGO_PROFILE: (test WORKSPACE_FULL "--cargo-profile" CARGO_PROFILE "--profile" "extended")

# The `default` matrix entries' doctests.
ci-doctest CARGO_PROFILE: (doctest WORKSPACE "--profile" CARGO_PROFILE)

# The `full` matrix entries' doctests.
ci-doctest-full CARGO_PROFILE: (doctest-full WORKSPACE_FULL "--profile" CARGO_PROFILE)

ci-essentials: fmt-check clippy-full doc (test-full WORKSPACE_FULL "--cargo-profile" CI_TEST_PROFILE) (doctest-full WORKSPACE_FULL "--profile" CI_TEST_PROFILE)

# Broad local validation gate. GitHub Actions additionally runs CI-specific matrix and cross-target checks.
ci-local: nightly ci-essentials clippy-feature-powerset clippy-no-std-feature-powerset docs-rs check-release examples portability::default hygiene::default python::default prose::default api::default soundness::default (interop::default CI_TEST_PROFILE) (test WORKSPACE "--cargo-profile" CI_TEST_PROFILE) (doctest WORKSPACE "--profile" CI_TEST_PROFILE)

alias cie := ci-essentials
alias cil := ci-local
