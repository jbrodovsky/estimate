# Contributing to estimate

Thanks for your interest in **estimate**. This guide covers how to set up, what the code has to
look like, and what a pull request needs before it can merge.

Before starting on anything large, read the [README](README.md), especially the thesis, the
[scope and non-goals](README.md#scope-and-non-goals), and the design principles. Some work is
outside v1 scope on purpose, such as smoothers, factor graphs, parameter learning and
domain-specific models. If you want to propose something like that, or change a public trait,
open an issue first so we can agree on the shape before you write the code.

## Ways to contribute

- **Report a bug**, using the bug report issue form. A reachable panic in library code is always
  a bug.
- **Propose a feature or filter**, using the feature request form. Equations are welcome.
- **Improve the docs**: the rustdoc, or the user guide in [`docs/`](docs/).
- **Add a worked example** from a new domain. Examples that reuse the same traits are the best
  demonstration of the thesis.
- **Send a pull request** for an open issue.

For security vulnerabilities, follow [SECURITY.md](SECURITY.md) and don't open a public issue.

## Setup

Only the first two are needed to work on the library. `just doctor` lists which of these you have
and installs nothing.

| Tool | Needed for | Install |
| ---- | ---------- | ------- |
| [rustup](https://rustup.rs) | everything | from its site |
| [just](https://github.com/casey/just) | the recipes in the [`justfile`](justfile) | `cargo install just` |
| [uv](https://docs.astral.sh/uv/) | the user guide: `just user-guide`, `just serve` | from its site |
| [cargo-tarpaulin](https://github.com/xd009642/tarpaulin) | `just coverage` | `cargo install cargo-tarpaulin` |
| [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) | `just deny`, `just audit` | `cargo install cargo-deny` |
| [cargo-semver-checks](https://github.com/obi1kenobi/cargo-semver-checks) | `just semver` | `cargo install cargo-semver-checks` |
| GNU `size` | firmware sizes in `just bare-metal` | binutils, for example `apt install binutils` |
| [QEMU](https://www.qemu.org) | `just qemu`, the battery firmware on an emulated Cortex-M4F | `apt install --no-install-recommends qemu-system-arm` |
| [Renode](https://renode.io) 1.17 | `just renode`, the battery monitor on an emulated board and sensor | the `linux-portable` archive from its [releases](https://github.com/renode/renode/releases), then put it on the `PATH` or name it in `RENODE` |
| [probe-rs](https://probe.rs) | flashing the battery monitor to a real board; no check needs it | [its guide](https://probe.rs/docs/getting-started/installation) |

- **Toolchain:** it is pinned in [`rust-toolchain.toml`](rust-toolchain.toml). The first `cargo`
  command in the repo installs the pinned version, its components (clippy, rustfmt, rust-src) and
  the `thumbv7em-none-eabihf` target. Use it: pedantic and nursery lints change between releases,
  so any other version will disagree with CI.
- **User guide:** `just serve` previews it at <http://localhost:8000/estimate/>.

## Before you open a pull request

Run the full CI suite locally:

```bash
just ci
```

`just ci` mirrors [`.github/workflows/ci.yml`](.github/workflows/ci.yml) job for job, and adds the
semver check that every pull request gets:

| Recipe       | Checks                                                                 |
| ------------ | ---------------------------------------------------------------------- |
| `fmt`        | `rustfmt` formatting (fix with `just fmt-fix`)                         |
| `deny`       | cargo-deny: no GPL, LGPL or AGPL, crates.io sources only ([`deny.toml`](deny.toml)) |
| `clippy`     | clippy on every crate and target, with every warning an error          |
| `test`       | unit tests, property tests and doctests                                |
| `examples`   | every example with a short horizon; fails if NEES/NIS leave their bounds |
| `coverage`   | line coverage of the core with cargo-tarpaulin, at least 90%           |
| `rustdoc`    | `cargo doc` with every rustdoc lint denied                             |
| `doc-lint`   | `cargo xtask doc-lint`: every public item follows the doc template     |
| `user-guide` | strict MkDocs build of the user guide                                  |
| `bare-metal` | the core and the two battery firmwares are linted and built for `thumbv7em-none-eabihf`, so any `std` use in the core fails |
| `qemu`       | the battery firmware runs under QEMU and matches the same code on the host |
| `renode`     | the battery monitor runs under Renode, matches the host, survives a silent sensor and restarts when it hangs |
| `semver`     | cargo-semver-checks: no undeclared breaking change since the latest release (from [`semver.yml`](.github/workflows/semver.yml)) |

Every warning is an error, both locally and in CI. Run `just` with no arguments to list all
recipes, so you can run one job at a time.

## Test coverage

`just coverage` (CI job `coverage`) measures line coverage of the `estimate` crate with
cargo-tarpaulin and fails below 90%. Settings live in [`tarpaulin.toml`](tarpaulin.toml).

- **What it counts:** unit tests, property tests and the integration tests in `estimate/tests/`.
- **What it doesn't:** doctests. Tarpaulin measures them only on nightly, and the toolchain is
  pinned to stable. A line exercised only by a doctest shows as uncovered; add a unit test only
  if the branch matters, such as an error path or the unchanged-on-`Err` contract.
- **Reading the report:** open `target/coverage/tarpaulin-report.html` (in CI, download the
  `coverage-report` artifact). Red lines never ran. Most gaps worth closing are `FilterError`
  branches.
- **Exclusions** need a real reason and a comment, in the same spirit as lint relaxations. Don't
  exclude code to reach the number.

## Code rules

[AGENTS.md](AGENTS.md) holds the full rules, and it is the source of truth. In short:

- **Code reads like the equations.** Put the equation in a doc comment above the code that
  implements it. Name variables after the quantity they represent, not the symbol: `state`, not
  `x`; `covariance`, not `p`.
- **No panics in library code.** Don't use `unwrap`, `expect`, `panic!`, `todo!`,
  `unimplemented!` or `[]` indexing. Return a `FilterError` instead. Tests are exempt.
- **No `unsafe`.** It is forbidden workspace-wide.
- **The core is `no_std` and never allocates.** It has no Cargo features, and every dimension is known
  at compile time.
- **Lints are relaxed only in `[workspace.lints]`** in [`Cargo.toml`](Cargo.toml), with a
  comment giving the reason. Never use `#[allow]` at a call site.
- **Prefer larger single-file modules** (`foo.rs`). Move to a `foo/` directory only when several
  submodules are clearly coming.
- **Keep the MSRV in sync.** If the toolchain changes, `rust-toolchain.toml`, `rust-version` in
  `Cargo.toml` and `msrv` in `clippy.toml` all change together. Raising the MSRV is a breaking
  change.

### Documentation

Every public item follows the doc-comment template in
[AGENTS.md § Doc comments](AGENTS.md#doc-comments): a summary line, `# Arguments`, `# Returns`,
`# Errors`, then a runnable `# Examples` block that asserts something. Equations are KaTeX
(`$...$` inline, ` ```math ` blocks for display). `cargo xtask doc-lint` enforces the structure.
Never use ` ```ignore ` doctests.

### Public traits and design decisions

Read [docs/design.md](docs/design.md) before changing a public trait, and record any new design
decision there in the same pull request.

### Verification

Correctness is verified, not claimed. A new filter merges only with statistical evidence that it
is consistent, following the README's
[verification strategy](README.md#verification-strategy):

- **Analytic ground truth:** on linear-Gaussian problems, the filter matches the KF to numerical
  tolerance.
- **Monte Carlo consistency:** NEES and NIS tests against $\chi^2$ bounds.
- **Manifold properties:** `proptest` checks of the $\boxplus$/$\boxminus$ axioms, and of
  analytic against finite-difference Jacobians, for every new manifold.

## Pull requests

- Keep each pull request to one logical change, and explain *why* it is needed as well as what
  it changes.
- Add an entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any user-visible
  change.
- Fill in the checklist in the pull request template.

## Versioning

`estimate` follows [Semantic Versioning](https://semver.org/). The `Semver` workflow runs
[cargo-semver-checks](https://github.com/obi1kenobi/cargo-semver-checks) on every pull request
against the latest release on crates.io, so an accidental breaking change fails CI.

Two dependencies are part of the public API. States, covariances and Jacobians are nalgebra types, and
models that draw samples take a `rand_core::Rng`; `estimate` re-exports both crates. Moving to a
semver-incompatible release of either is therefore a breaking change for `estimate`, and
cargo-semver-checks does not notice it. The same workflow checks crates.io weekly and opens an issue when
such a release is out. nalgebra, rand_core and `estimate` are 0.x, and `estimate` stays 0.x at least until
those two are not.

### What a release may change

A patch release (0.x.**y**) never breaks code that compiles, and only fixes bugs or adds things. A minor
release (0.**x**.0) may break it. Every such change is listed in the changelog under **Breaking**, with what to
write instead. A change that is only a nicer name isn't worth a break on its own.

These can change in any release, so don't depend on them:

- **Last digits.** Results stay the same within rounding, not bit for bit. The same build on the same target
  does give the same bits for the same input.
- **Random draws.** The number and order of the draws that a filter takes from its generator. A seeded run is
  reproducible with one version, not across versions.
- **Which error.** An input that fails may fail with a more fitting `FilterError`. New variants may appear, as in
  every enum marked `#[non_exhaustive]`.
- **`Debug` output** and the text of error messages.
- **Size and speed** of a filter.

Raising the minimum Rust version takes a minor release.

## Releasing

The [`Publish`](.github/workflows/publish.yml) workflow uploads `estimate` to crates.io. Nothing is
published from a desktop.

1. In a pull request, set the new version in `Cargo.toml` and `CITATION.cff`, run `cargo check` so
   that `Cargo.lock` follows, and move the `## [Unreleased]` entries in `CHANGELOG.md` under
   `## [x.y.z] - date`. Release `estimate` before any crate that needs the new version, such as `orientate`.
2. Merge it, and wait for CI on `main`. To check the package first, run the `Publish` workflow by
   hand from the Actions tab; that never uploads.
3. Create a GitHub release with the new tag `vx.y.z` on `main`, or push the tag.
4. The workflow runs CI and a dry run, and checks that the tag, the manifest and the changelog agree.
   Then it waits: approve the `release` environment in the workflow run, and it publishes.

A version on crates.io can be yanked but never replaced, so fix a bad release with a new one.

## Code of conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed under the
[MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE) licenses, without any additional terms or
conditions.
