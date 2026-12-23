#!/bin/sh
# pparse test entry point (Justfile: `just pparse-test`, `just pparse-test-full`).
#
#   tools/test.sh          fast: builds, Rust tests (without the truncation sweep), Python tests without the
#                          two-host, truncation, XML and replay sweeps, bundle reproducibility
#   tools/test.sh --full   everything: also the Rust truncation sweep (debug build; 40+ minutes), the Python
#                          truncation sweep, the two-host runs (native + wasm, both hosts), the XML tests (both
#                          writers and readers, xmllint validation), the replay test, and the release-mode
#                          million-node XML memory test
#
# Needs: cargo (offline), the wasm32v1-none target (`rustup target add wasm32v1-none`), python3, xmllint for
# the schema checks (skipped without it). wasmtime-py is optional: without it the Python host skips WASM.
set -eu
cd "$(dirname "$0")/.."
full=0
[ "${1:-}" = "--full" ] && full=1
step() { printf '\n== %s\n' "$*"; }

step "build: host and plugins (native release), plugins (wasm)"
(cd rust && cargo build --offline --release --workspace 2>&1 | tail -n 2)
(cd rust && cargo build --offline --release --target wasm32v1-none \
    -p pparse-plugin-json -p pparse-plugin-safetensors -p pparse-plugin-deflate -p pparse-plugin-gzip -p pparse-plugin-tar \
    -p pparse-plugin-zip -p pparse-plugin-pickle -p pparse-plugin-pytorch -p pparse-plugin-flatbuffers \
    -p pparse-plugin-safetensors_index -p pparse-plugin-conformance 2>&1 | tail -n 2)

step "rust tests"
if [ $full = 1 ]; then
    (cd rust && cargo test --offline --workspace)
    (cd rust && cargo test --offline --release -p pparse-xml --test memory)
else
    (cd rust && cargo test --offline --workspace -- --skip every_prefix_of_every_fixture)
fi

step "schema bundles are reproducible"
python3 tools/bundles/make_bundles.py --check

step "python tests"
cd python
if [ $full = 1 ]; then
    PYTHONPATH=. python3 -m unittest discover -s tests -t .
else
    mods=$(ls tests/test_*.py | sed 's#tests/##; s#\.py$##' | grep -v -E '^test_(two_host|truncation|xml|index_replay)$' | sed 's#^#tests.#')
    PYTHONPATH=. python3 -m unittest $mods
fi
