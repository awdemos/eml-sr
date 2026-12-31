# eml-sr

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

Fits small expression trees built from a single operator, `exp(x) - ln(y)`, to a set of data points using gradient descent. Written in Rust on top of [Candle](https://github.com/huggingface/candle), a machine learning library for Rust.

## What it does

Symbolic regression means finding a mathematical expression that matches a set of input/output pairs, rather than fitting fixed coefficients to a chosen shape. This crate searches over trees of one operator:

```text
eml(x, y) = exp(x) - ln(y)
```

- Every internal node applies that single binary operator.
- Each node input is a learnable mixture, weighted by a softmax (a function that turns a vector of numbers into non-negative weights that sum to 1), over three sources: the constant `1`, the input variable `x`, and the output of a child sub-tree.
- The mixture weights and node parameters are optimized with AdamW, an optimizer variant of Adam that applies weight decay separately from the gradient step. The loss is MSE (mean squared error) between the tree output and the target values.
- After training, the soft mixture weights are snapped to one-hot values, meaning each input keeps only its single largest weight. This step is called hardening; it turns the differentiable tree into a plain symbolic expression that can be printed.

Because the whole tree is differentiable, the search is gradient based rather than a random search over expression strings.

## Scope

The implementation uses real-valued arithmetic only. There are no complex intermediates, so no trigonometric functions are produced.

## Prerequisites

A Rust toolchain new enough for Cargo edition 2024 (see `edition` in `Cargo.toml`). The default device is the CPU; no GPU feature is enabled by default.

## Quick start

Run one of the example programs, each of which fits a tree to a known target function and prints the recovered expression:

```bash
cargo run --example recover_exp
cargo run --example recover_e_minus_log
cargo run --example recover_constant
```

There is also a command line tool driven by a CSV file of data points:

```bash
cargo run --bin eml-sr-cli -- --help
```

The help output lists the subcommands, flags, and expected input format for your version of the crate.

## Use as a library

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
eml-sr = "0.1"
```

The public API is in `src/lib.rs`, and the generated documentation is published at <https://docs.rs/eml-sr>. The three example programs under `examples/` are the most direct way to see how the training entry points are called.

## Project layout

```text
src/
  lib.rs             public API
  tree.rs            EML tree, parameter layout, forward evaluation
  params.rs          parameter counts and initialization
  train.rs           AdamW training loop and hardening
  expr.rs            hardened expression AST, simplification, display
  error.rs           crate error types
  bin/
    eml-sr-cli.rs    CSV-driven command line tool
examples/
  recover_exp.rs
  recover_e_minus_log.rs
  recover_constant.rs
tests/
  recovery.rs        integration tests for fit quality
```

## Tests

```bash
cargo test
```

The integration tests in `tests/recovery.rs` check that the trainable tree fits several shallow EML targets with low MSE. Recovery of the exact expression from a random initialization is probabilistic, so results vary between runs.

## License

MIT OR Apache-2.0
