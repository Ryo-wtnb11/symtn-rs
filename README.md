# symtn

[![CI](https://github.com/Ryo-wtnb11/symtn-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ryo-wtnb11/symtn-rs/actions/workflows/ci.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Ryo-wtnb11/symtn-rs/badges/badge.json)](https://github.com/Ryo-wtnb11/symtn-rs/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Ryo-wtnb11/symtn-rs/graph/badge.svg)](https://codecov.io/gh/Ryo-wtnb11/symtn-rs)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Symmetric tensors in Rust, following TensorKit.jl's conventions.

A `Tensor` is a map from its domain to its codomain, `codomain <- domain`. A
tensor without a domain is the same type built with an empty side:
`Tensor::zeros(engine, [&v, &w], [])?`. TensorKit has two names for these,
`TensorMap` and `Tensor`.

symtn provides graded spaces, tensors, transformations, contraction and
factorization. Applications compose these primitives into algorithms such as
DMRG, TDVP and PEPS.

symtn does not provide:

- application algorithms or schedules; DMRG, TDVP and PEPS are composed by the
  application;
- dense kernels of its own (Tenferro executes them) or elementary symbol
  tables (fusion-symbols supplies them);
- an einsum-string parser; `contract!` and `Network` take labels;
- static-rank tensor types; tensor rank is a runtime value;
- a silent Host fallback for a device operation; an unsupported placement is a
  compile-time bound or a typed error.

Design-level differences from TensorKit are runtime tensor rank, caller-owned
engines passed to every operation, explicit Host/CUDA placement, and separate
symbol (fusion-symbols) and dense (Tenferro) layers; reduced-block execution
also draws on QSpace. See [differences from TensorKit](docs/tensorkit-differences.md).

## Status and installation

symtn is under active development; the public API is not yet stable. Ordinary
applications use the `symtn` crate. Add
`symtn-network` for labeled tensor networks and network planning. To depend
on the repository:

```toml
[dependencies]
symtn = { git = "https://github.com/Ryo-wtnb11/symtn-rs" }
symtn-network = { git = "https://github.com/Ryo-wtnb11/symtn-rs" }
```

The default features are `cpu-faer`, the Host backend, and `cgc-gen`, which
provides SU(N) for N ≥ 3 and the other Lie groups. To leave out `cgc-gen`, set
`default-features = false, features = ["cpu-faer"]` on both crates; such a group
then returns a typed error (see the [crate guide](symtn/README.md)).

## Example

Truncate the SVD of a U(1)-symmetric matrix to two singular values and check
that the reported error is the residual norm.

```rust
use symtn::sector::{charge, U1};
use symtn::{CpuEngine, Error, GradedSpace, Tensor, Truncation};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 3)])?;
    let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 4)?;
    let (svd, info) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    let approximation = svd.u.compose(engine, &svd.s)?.compose(engine, &svd.vh)?;
    let residual = a.sub(engine, &approximation)?.norm(engine)?;
    assert!((residual - info.error).abs() < 1e-12);
    Ok(())
}
```

`contract` contracts any legs of two tensors whose symmetry braids like bosons
or fermions. For anyons use `planar_contract`, which accepts contractions
without leg crossings; the [contract example](symtn/examples/contract.rs) shows
both.

## Documentation

- [Crate guide and runnable examples](symtn/README.md#examples).
- [Labeled contraction example](symtn-network/examples/contract.rs).
- [Design and contracts](docs/README.md): ownership, providers, storage,
  backends and numerical testing.
- [Contributor rules](AGENTS.md).

## Acknowledgments

symtn builds on [TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl) and [QSpace](https://bitbucket.org/qspace4u/). We thank their authors and contributors.

See [provenance and references](symtn/references.md) for detailed source correspondences.

## Citation

**If you use symtn in research, please cite TensorKit and QSpace.** This requests scholarly credit for the work on which
symtn builds; it does not add a condition to the software license.

- **TensorKit:** Lukas Devos and Jutho Haegeman, *TensorKit.jl: A Julia package
  for large-scale tensor computations, with a hint of category theory* (2025),
  [doi:10.48550/arXiv.2508.10076](https://doi.org/10.48550/arXiv.2508.10076).
  See TensorKit's [official citation metadata](https://github.com/QuantumKitHub/TensorKit.jl/blob/main/CITATION.cff)
  for its preferred citation and software record.
- **QSpace:** Andreas Weichselbaum, *QSpace — An open-source tensor library for
  Abelian and non-Abelian symmetries*, SciPost Physics Codebases **40** (2024),
  [doi:10.21468/SciPostPhysCodeb.40](https://doi.org/10.21468/SciPostPhysCodeb.40).
  When using QSpace directly, also cite the release used, following the
  [QSpace publication's citation guidance](https://scipost.org/SciPostPhysCodeb.40).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
