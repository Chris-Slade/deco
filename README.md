# Deco - A CLI and Native GUI for Image Deconvolution

The goal of this project is to provide GUI and CLI frontends for the [deconvolution](https://github.com/pbkx/deconvolution) Rust library, which provides various methods for restoring blurry images. The GUI currently supports Wiener, Richardson-Lucy, and RL-TV, with more to follow.

![Deco Screenshot](screenshots/defocus.png)

# Packaging

[cargo-packager](https://crates.io/crates/cargo-packager) is used to generate platform-specific application bundles.

Install with

    cargo install cargo-packager --locked

Then run

    cargo packager --release

to create a release bundle.

# Dependency Checks

[cargo-deny](https://crates.io/crates/cargo-deny) is used to enforce dependency requirements.

Install with

    cargo install cargo-deny --locked

Then run

    cargo deny check licenses bans

to check dependencies.

# CI/CD

Workflows are in the standard place under `.github/`. Actions are locked with [gh actions-lock](https://github.com/github/gh-actions-lock/) and linted with [Zizmor](https://docs.zizmor.sh/).
