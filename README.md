# pparse

This directory contains the pparse implementation. Install its Python package in a virtual environment separate from the existing pparse distribution.

- `spec/` holds specifications, CDDL and shared test vectors.
- `c/include/` holds the C interface.
- `rust/` holds the Cargo workspace, with `plugins/` and `codecs/` for future crates.
- `python/thirdparty/pparse/` holds the Python host and SDK.
- `fixtures/` holds small fixtures and their generators.

Run these from the repository root (the checked-in runner uses Python,
PyYAML and Jinja2):

- `./packages/ppnxt/do pparse-build` and `./packages/ppnxt/do pparse-test`: the Cargo workspace;
- `./packages/ppnxt/do pparse-validate`: CDDL validation of every spec example (container, see `spec/README.md`);
- `./packages/ppnxt/do pparse-wasm-profile`: the WASM profile check (container, see `spec/wasm-profile.md`).

## Building and testing

```sh
just pparse-test         # fast: build (native + wasm), Rust tests, bundle check, Python tests (about 1-2 minutes warm)
just pparse-test-full    # adds the truncation sweeps (Rust one is 40+ minutes in debug), two-host runs, XML, replay
just ppnxt-bundles       # regenerate bundles/*.pparse-bundle from schemas/ (needs flatc)
just ppnxt-fuzz inflate 60
```

Both are `packages/ppnxt/tools/test.sh [--full]`. Requirements: cargo (offline vendored crates), the
`wasm32v1-none` target (`rustup target add wasm32v1-none`), python3, `xmllint` (schema checks; skipped without
it), nightly cargo-fuzz for the fuzz targets. wasmtime-py is optional: without it the Python host skips WASM
plugins (the Rust host runs them with wasmi). Python tests load the *release* plugins, so rebuild them
(`cargo build --release`, and the wasm build in `tools/test.sh`) after changing a plugin; stale `.so` files
give confusing failures. Do not run two test runs at once: they rebuild and overwrite the same libraries.

A format built on another one is recognised by its own look at the file (`pytorch` over `zip`,
`safetensors_index` over `json`: spec/identification.md, "The probe step"); `--parser NAME` overrides the choice.

`pparse get UNIPATH` opens one object and loads only what the path goes through (`spec/unipath.md`):

```sh
pparse get 'weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/a'          # its tree
pparse get 'model.safetensors.index.json#ns+safetensors-index:/b' --bytes > b.bin           # from its shard
```

In Python: `Resolver(driver, open_file).get(path)` in `thirdparty/pparse/unipath.py`.

XML: `pparse parse FILE --dump xml [--fidelity index|values|resume]`, `pparse xml DUMP.bin` and
`pparse xml DOC.xml` on both hosts; schema `spec/pparse-2.xsd`.
