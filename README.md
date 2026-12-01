# Deco - A CLI and Native GUI for Image Deconvolution

The goal of this project is to provide GUI and CLI frontends for the [deconvolution](https://github.com/pbkx/deconvolution) Rust library.

# Packaging

[cargo-packager](https://crates.io/crates/cargo-packager) is used to generate platform-specific application bundles.

Install with

    cargo install cargo-packager --locked

Then run

    cargo packager --release

to create a release bundle.
