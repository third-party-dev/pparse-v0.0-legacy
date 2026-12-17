# MLIR bytecode lab

Lab tools for MLIR bytecode (`.mlirbc`). Neither script is imported by pparse
or by its unit tests. See
[FORMAT-mlir.md](../../../docs/formats/FORMAT-mlir.md) for the byte layout and
the evidence.

| File | Purpose |
| --- | --- |
| `generate.py` | Writes small `.mlirbc` samples, at bytecode versions 0 to 6 and the writer default, with an oracle JSON per sample. Also writes one StableHLO portable artifact from `jax.export`. |
| `walk.py` | Stdlib-only walker, independent of pparse. It decodes the container and every section and checks that each span tiles. |
| `observations.json` | Facts derived by `walk.py` from the 49 generated samples and 3 public samples: sections, counts, resource blobs and dense data extents. Use them as test vectors. |
| `samples/` | Generated output. It is not committed (`samples/.gitignore`). |

## Producing samples

Verified on Python 3.14 with CPU `jax`/`jaxlib` 0.12.1. The bundled MLIR is
`MLIR24.0.0git`, and the StableHLO producer string is `StableHLO_v1.22.0`.
JAX's MLIR Python bindings write the bytecode with
`Operation.write_bytecode(file, desired_version=N)`. `flatbuffers` is needed
only for `Exported.serialize()`.

```sh
scratch=$(mktemp -d)
python3 -m venv "$scratch/venv"
"$scratch/venv/bin/pip" install jax flatbuffers      # CPU wheels
"$scratch/venv/bin/python" -I generate.py samples
python3 -I walk.py samples/*.mlirbc > "$scratch/walk.json"
```

`generate.py` puts the generator's absolute path in the location attributes
of `jax_export.vhlo.mlirbc`. Do not publish that file.

## Unit-test fixtures

`generate.py --fixtures DIR` writes the committed fixtures in
`tests/data/mlir/`. These are 10 small modules at chosen versions, plus
`vhlo.mlirbc`, a StableHLO portable artifact written with
`stablehlo.serialize_portable_artifact_str`. All location filenames are `-`
or made up. It also writes `oracle.json`, which holds each fixture's sha256,
its op list (name, depth, operand, result and region counts, result types,
attribute names) and MLIR's generic text. Check that the output contains no
local paths before committing it:

```sh
"$scratch/venv/bin/python" -I generate.py --fixtures ../../data/mlir
grep -c "$HOME" ../../data/mlir/*      # expect 0 everywhere
```

MLIR keeps resource keys per process, so in fixtures written after the first
one, `weight0` is stored as `weight0_2`. The parser reports the key as stored.

`tests/unit/test_mlir_parser.py` compares the parser with `observations.json`
for every lab sample present in `samples/`. Those tests skip when the samples
are absent or their sha256 differs.

## Public samples

These are downloaded from GitHub issue attachments that Netron's
`test/models.json` lists. They are not committed. Each one goes in its own
empty directory and is read with `python3 -I`.

| File | Zip URL | sha256 of the `.mlirbc` |
| --- | --- | --- |
| `model.mlirbc` (418011 B, v6, `MLIR19.0.0git`, torch-mlir/IREE) | https://github.com/user-attachments/files/17179955/model.mlirbc.zip | `d33f22c623f3810942b0f4a468817f93cd677ae6e05ba6859e05d71ee1496533` |
| `resnet50.mlirbc` (148459 B, v6, `MLIR19.0.0git`, IREE linalg/hal) | https://github.com/user-attachments/files/24273184/resnet50.mlirbc.zip | `caaf8318eda7a4beb89a053db16a762e00bf540621d110d39080d7bac0988aa6` |
| `squeezenet.mlirbc` (5001310 B, v1, `MLIR18.0.0git`, TOSA) | https://github.com/user-attachments/files/24284768/squeezenet.mlir.zip | `f701271587d5afa65fcb277363bf8e58e986fa5cf90469e090d67e6ceb4f6c30` |

The squeezenet zip also holds the text form (`squeezenet.mlir`, sha256
`e36e3e9a…2531`) and a `.tflite` file.
