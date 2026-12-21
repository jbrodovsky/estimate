# Local mirror of .github/workflows/ci.yml. `just ci` runs every CI job; keep the two in sync.
#
# The toolchain comes from rust-toolchain.toml, exactly as in CI, so lints match.

# Same flags as the CI `env:` block: any rustc, clippy or rustdoc warning fails. RUSTDOCFLAGS
# replaces `build.rustdocflags` in .cargo/config.toml, so the KaTeX header is repeated here.
export RUSTFLAGS := "-D warnings"
export RUSTDOCFLAGS := "-D warnings --html-in-header estimate/katex-header.html"

# List recipes.
default:
    @just --list

# Which developer tools are installed, and what each missing one is for. Installs nothing.
doctor:
    #!/usr/bin/env bash
    set -u
    missing=0
    check() { # command, need, used for, install
        if command -v "$1" > /dev/null; then
            printf 'found    %-16s %s\n' "$1" "$3"
        else
            printf 'missing  %-16s %s (%s)\n         %-16s install: %s\n' "$1" "$3" "$2" "" "$4"
            if [ "$2" = "needed" ]; then missing=1; fi
        fi
    }
    check cargo needed "everything" "https://rustup.rs"
    check uv "for the docs" "just user-guide, just serve" "https://docs.astral.sh/uv/"
    check cargo-tarpaulin "for coverage" "just coverage" "cargo install cargo-tarpaulin"
    check size "for firmware" "just bare-metal" "your system's binutils package"
    check qemu-system-arm "for firmware" "just qemu" "apt install qemu-system-arm"
    check "${RENODE:-renode}" "for firmware" "just renode" "the linux-portable archive from https://github.com/renode/renode/releases"
    check probe-rs "only to flash a board" "running the battery monitor on hardware" "https://probe.rs/docs/getting-started/installation"
    exit "$missing"

# Every CI job, in order.
ci: fmt clippy test examples coverage rustdoc doc-lint user-guide bare-metal qemu renode

# rustfmt: check formatting.
fmt:
    cargo fmt --all --check

# Apply formatting (not a CI job; the fix for a failing `fmt`).
fmt-fix:
    cargo fmt --all

# clippy: the full feature matrix.
clippy: clippy-default clippy-no-std clippy-no-std-alloc clippy-no-std-libm

# clippy (default)
[private]
clippy-default:
    cargo clippy --workspace --all-targets

# clippy (no_std)
[private]
clippy-no-std:
    cargo clippy --workspace --exclude estimate-examples --all-targets --no-default-features

# clippy (no_std + alloc)
[private]
clippy-no-std-alloc:
    cargo clippy --workspace --exclude estimate-examples --all-targets --no-default-features --features alloc

# clippy (no_std + libm)
[private]
clippy-no-std-libm:
    cargo clippy --workspace --exclude estimate-examples --all-targets --no-default-features --features libm

# test (unit tests, property tests and doctests)
test:
    cargo test --workspace

# examples: every example with a short horizon; each fails if its NEES/NIS leave their bounds.
examples:
    for file in estimate-examples/examples/*.rs; do cargo run -p estimate-examples --example "$(basename "$file" .rs)" -- --runs 10 --steps 100 || exit 1; done

# coverage: unit and property tests of the core, gated at 90% (tarpaulin.toml). Report in
# target/coverage/tarpaulin-report.html. Needs `cargo install cargo-tarpaulin`.
coverage:
    CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo tarpaulin --config tarpaulin.toml

# rustdoc
rustdoc:
    cargo doc --workspace --no-deps

# doc comments: every public item follows the template in AGENTS.md ("Doc comments").
doc-lint:
    cargo xtask doc-lint

# user guide (mkdocs), strict build.
user-guide:
    uvx --with-requirements docs/requirements.txt mkdocs build --strict

# Not a CI job. Opening site/index.html directly doesn't work: the pages link to directories, which
# only a server turns into pages. `just serve 8123` picks another port.
# Serve the user guide at http://localhost:8000/estimate/, rebuilding on save.
serve port="8000":
    uvx --with-requirements docs/requirements.txt mkdocs serve --livereload --dev-addr localhost:{{port}} --watch estimate --watch estimate-examples

# bare metal (thumbv7em-none-eabihf): any std use in the core fails to link. Then the two battery
# firmwares: clippy for the target (the workspace clippy only sees their host builds), build, footprint.
bare-metal:
    cargo build -p estimate --no-default-features --features libm --target thumbv7em-none-eabihf
    cargo clippy -p estimate-battery-firmware --target thumbv7em-none-eabihf
    cargo build --profile firmware -p estimate-battery-firmware --target thumbv7em-none-eabihf
    size -A target/thumbv7em-none-eabihf/firmware/estimate-battery-firmware
    cargo clippy -p estimate-battery-monitor --target thumbv7em-none-eabihf
    cargo build --profile firmware -p estimate-battery-monitor --target thumbv7em-none-eabihf
    size -A target/thumbv7em-none-eabihf/firmware/estimate-battery-monitor

# Not a CI job: the battery firmware's footprint with each estimator built alone, for the table in
# docs/examples/battery.md. Rebuilds the full firmware last, so that `just qemu` runs all four.
firmware-footprint:
    for filter in ekf ukf aging-ekf aging-ukf; do ESTIMATE_BATTERY_FILTER=$filter cargo build --profile firmware -p estimate-battery-firmware --target thumbv7em-none-eabihf && echo "$filter:" && size -A target/thumbv7em-none-eabihf/firmware/estimate-battery-firmware | grep -E '^[.](vector_table|text|rodata|data|bss) ' || exit 1; done
    cargo build --profile firmware -p estimate-battery-firmware --target thumbv7em-none-eabihf

# The battery firmware under QEMU (Cortex-M4F, `-icount` so its cycle report counts instructions),
# compared with the same code on the host. Needs `qemu-system-arm`.
qemu: bare-metal
    timeout 300 qemu-system-arm -machine mps2-an386 -nographic -semihosting-config enable=on,target=native -icount shift=0 -kernel target/thumbv7em-none-eabihf/firmware/estimate-battery-firmware > target/battery-qemu.txt
    cat target/battery-qemu.txt
    cargo run --release -p estimate-battery-firmware -- --compare target/battery-qemu.txt

# The battery monitor's firmware image in Renode, on an emulated board and sensor: the whole recorded
# drive against the host, a sensor that stops answering, and the watchdog. Needs `renode` 1.17, on
# the PATH or named by RENODE.
renode:
    cargo build --profile firmware -p estimate-battery-monitor --target thumbv7em-none-eabihf
    estimate-examples/battery-monitor/renode/test.sh
